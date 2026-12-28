#pragma once
// NaiZi CSA2 Flash Attention (Decode, GQA16/32 Prefill, SP4 MXFP8 wo_a, Tree-B Commit)
//============================================================================
__global__ void csa2_flash_attn_kernel(
    const __nv_bfloat16* __restrict__ q_bf16,
    const __nv_bfloat16* __restrict__ kv_win_cur,
    const __nv_bfloat16* __restrict__ win_ring,
    const int32_t* __restrict__ kv_page_table,
    const uint8_t* __restrict__ pool_ckv_q,
    const uint8_t* __restrict__ pool_ckv_sf,
    const int32_t* __restrict__ topk_idxs,
    const float* __restrict__ attn_sink,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    const float* __restrict__ inv_freqs,
    __nv_bfloat16* __restrict__ out_bf16,
    const CsaTreeState* __restrict__ tree,
    int M, int H_local, int layer_id, int num_layers,
    int kv_src_idx, int max_comp_len, int max_pages, int ratio, int index_topk, int swa_window, int swa_min_pos
) {
    const int h = blockIdx.x;
    const int m = blockIdx.y;
    if (h >= H_local || m >= M) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int d_base  = lane * 16;

    const int slot = slot_ids[m];
    const int pos  = positions[m];
    const bool tree_on = (tree != nullptr && tree->active != 0 && m < 16);
    const uint32_t mask_m = tree_on ? tree->mask[m] : 0xFFFFFFFFu;
    const int b_flag = tree_on ? tree->b_idx[m] : -1;
    const float scale = rsqrtf(static_cast<float>(kHeadDim));

    const __nv_bfloat16* q_ptr = q_bf16 + (static_cast<size_t>(m) * H_local + h) * kHeadDim + d_base;
    float q_reg[16];
    float o_reg[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        q_reg[i] = __bfloat162float(q_ptr[i]) * scale;
        o_reg[i] = 0.0f;
    }

    __shared__ int s_win_m_map[kSwaWin];
    const int win_start = min(pos, max(swa_min_pos, pos - swa_window + 1));
    const int win_len   = pos - win_start + 1;

    if (threadIdx.x < win_len) {
        const int p = win_start + threadIdx.x;
        int found = -1;
        int guess = m - (pos - p);
        if (!tree_on && guess >= 0 && guess <= m && slot_ids[guess] == slot && positions[guess] == p) {
            found = guess;
        } else if (slot_ids[0] == slot && p < positions[0]) {
            found = -1;
        } else {
            for (int j = m; j >= 0; --j) {
                if (tree_on && j < 16 && (((mask_m >> j) & 1u) == 0u)) continue;
                if (slot_ids[j] == slot && positions[j] == p) {
                    found = j;
                    break;
                }
            }
        }
        s_win_m_map[threadIdx.x] = found;
    }
    __syncthreads();

    const int comp_avail = (ratio > 0 && pool_ckv_q != nullptr && topk_idxs != nullptr)
        ? min((pos + 1) / ratio, index_topk) : 0;
    const int total_keys = win_len + comp_avail;

    const __nv_bfloat16* ring_base = win_ring + ((static_cast<size_t>(slot) * num_layers + layer_id) * kSwaWin) * kHeadDim;
    const int32_t* tk_row = (topk_idxs != nullptr) ? (topk_idxs + static_cast<size_t>(m) * index_topk) : nullptr;

    float m_w = -1e30f;
    float l_w = 0.0f;

    for (int ki = warp_id; ki < total_keys; ki += 8) {
        float kv_reg[16];
        if (ki < win_len) {
            const __nv_bfloat16* kv_ptr;
            int in_m = s_win_m_map[ki];
            if (in_m >= 0) {
                kv_ptr = kv_win_cur + static_cast<size_t>(in_m) * kHeadDim;
            } else {
                int p = win_start + ki;
                kv_ptr = ring_base + static_cast<size_t>(p & (kSwaWin - 1)) * kHeadDim;
            }
            const float4* kp4 = reinterpret_cast<const float4*>(kv_ptr + d_base);
            float4 v0 = __ldg(kp4 + 0);
            float4 v1 = __ldg(kp4 + 1);
            const __nv_bfloat162* bp0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
            const __nv_bfloat162* bp1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f0 = __bfloat1622float2(bp0[j]);
                kv_reg[2 * j]         = f0.x;
                kv_reg[2 * j + 1]     = f0.y;
                float2 f1 = __bfloat1622float2(bp1[j]);
                kv_reg[8 + 2 * j]     = f1.x;
                kv_reg[8 + 2 * j + 1] = f1.y;
            }
        } else {
            int c_idx = tk_row[ki - win_len];
            if (c_idx < 0) continue;
            int b_hit = -1;
            if (b_flag >= 0) {
                const int bi_lo = (b_flag < 3) ? 0 : ((b_flag < 5) ? 3 : 5);
                #pragma unroll
                for (int bi = 0; bi < kTreeMaxB; ++bi) {
                    if (bi >= bi_lo && bi <= b_flag && tree->b_cpos[kv_src_idx][bi] == c_idx) b_hit = bi;
                }
            }
            if (b_hit >= 0) {
                const size_t bent = static_cast<size_t>(kv_src_idx) * kTreeMaxB + b_hit;
                csa_load_paged_comp_kv_16(tree->ckv_q, tree->ckv_sf, bent, lane, kv_reg);
            } else {
                const size_t entry = csa_paged_entry(kv_page_table, slot, kv_src_idx, max_pages, c_idx);
                csa_load_paged_comp_kv_16(pool_ckv_q, pool_ckv_sf, entry, lane, kv_reg);
            }
        }

        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) dot = fmaf(q_reg[i], kv_reg[i], dot);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);

        float m_new = fmaxf(m_w, dot);
        float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
        float beta  = expf(dot - m_new);
        l_w = l_w * alpha + beta;
        m_w = m_new;
        #pragma unroll
        for (int i = 0; i < 16; ++i) o_reg[i] = fmaf(o_reg[i], alpha, beta * kv_reg[i]);
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_o[8][kHeadDim];

    if (lane == 0) {
        s_m[warp_id] = m_w;
        s_l[warp_id] = l_w;
    }
    #pragma unroll
    for (int i = 0; i < 16; ++i) s_o[warp_id][d_base + i] = o_reg[i];
    __syncthreads();

    if (warp_id == 0) {
        float mg = -1e30f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) mg = fmaxf(mg, s_m[w]);

        float lg = 0.0f;
        float w_scale[8];
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            float sc = (s_l[w] > 0.0f) ? expf(s_m[w] - mg) : 0.0f;
            w_scale[w] = sc;
            lg += s_l[w] * sc;
        }
        lg += expf(attn_sink[h] - mg);
        const float inv_l = 1.0f / lg;

        float final_o[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) sum = fmaf(s_o[w][d_base + i], w_scale[w], sum);
            final_o[i] = sum * inv_l;
        }

        if (d_base >= (kHeadDim - 64)) {
            const int rope_pair_base = (d_base - (kHeadDim - 64)) >> 1;
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                float s, c;
                csa_sincos_exact_f32(pos, __ldg(inv_freqs + rope_pair_base + p), &s, &c);
                float x0 = final_o[2 * p];
                float x1 = final_o[2 * p + 1];
                final_o[2 * p]     = x0 * c + x1 * s;
                final_o[2 * p + 1] = -x0 * s + x1 * c;
            }
        }

        __nv_bfloat16* o_ptr = out_bf16 + (static_cast<size_t>(m) * H_local + h) * kHeadDim + d_base;
        #pragma unroll
        for (int i = 0; i < 16; ++i) o_ptr[i] = __float2bfloat16(final_o[i]);
    }
}

//============================================================================
//4b. Prefill Shared-KV GQA-16 CSA2 Fused Tile Attention (M > 16, H_local == 16):
//    1 block per query m, 16 warps (512 threads) = ALL 16 Q heads share
//    s_kv[8][512] (8 KB SMEM) -> 16x LESS HBM2e KV bandwidth during prefill!
//============================================================================

//============================================================================
//5b. Blackwell BF16 Tensor Core GQA-16 Fused Tile Attention (M > 16!)
//    Computes BOTH Q[16,512] x K[16,512]^T AND P[16,16] x V[16,512] on
//    Blackwell BF16 Tensor Cores (mma.m16n8k16.f32.bf16) with 0 bank conflicts
//    (stride 520 bf16) and register-local tail-64 inverse RoPE on warp 7!
//    -> 6-10x faster CSA2 Attention across all 24 compressed layers (4K-32K)!
//============================================================================
__global__ __launch_bounds__(256, 2)
void csa2_flash_attn_prefill_tc_gqa16_kernel(
    const __nv_bfloat16* __restrict__ q_bf16,       //[M, H_local, 512]
    const __nv_bfloat16* __restrict__ kv_win_cur,   //[M, 512]
    const __nv_bfloat16* __restrict__ win_ring,     //[max_slots, num_layers, 128, 512]
    const int32_t* __restrict__ kv_page_table,
    const uint8_t* __restrict__ pool_ckv_q,
    const uint8_t* __restrict__ pool_ckv_sf,
    const int32_t* __restrict__ topk_idxs,          //[M, index_topk]
    const float* __restrict__ attn_sink,            //[H_local]
    const int32_t* __restrict__ slot_ids,           //[M]
    const int32_t* __restrict__ positions,          //[M]
    const float* __restrict__ inv_freqs,            //[32]
    __nv_bfloat16* __restrict__ out_bf16,           //[M, H_local, 512]
    const CsaTreeState* __restrict__ tree,
    int M, int H_local, int layer_id, int num_layers,
    int kv_src_idx, int max_comp_len, int max_pages, int ratio, int index_topk, int swa_window, int swa_min_pos,
    int fuse_q_rope = 0
) {
    const int m      = blockIdx.x;
    const int h_base = blockIdx.y * 16;
    if (m >= M || h_base >= H_local) return;

    const int tid  = threadIdx.x; //0..255 (8 warps)
    const int wid  = tid >> 5;    //0..7
    const int lane = tid & 31;    //0..31
    const int gid  = lane >> 2;   //0..7
    const int tid4 = lane & 3;    //0..3

    const int slot = slot_ids[m];
    const int pos  = positions[m];
    const bool tree_on = (tree != nullptr && tree->active != 0 && m < 16);
    const uint32_t mask_m = tree_on ? tree->mask[m] : 0xFFFFFFFFu;
    const int b_flag = tree_on ? tree->b_idx[m] : -1;
    const float scale = rsqrtf(static_cast<float>(kHeadDim));

    constexpr int kStr = 520; //16-byte aligned (1040B) & 0 bank conflicts for both QxK^T and PxV!
    __shared__ __align__(16) __nv_bfloat16 s_q[16][kStr];
    __shared__ __align__(16) __nv_bfloat16 s_kv[16][kStr];
    __shared__ float s_scores[8][16][16];
    __shared__ __align__(16) __nv_bfloat16 s_p[16][16];
    __shared__ float s_m[16];
    __shared__ float s_l[16];
    __shared__ float s_alpha[16];
    __shared__ int s_win_m_map[kSwaWin];
    __shared__ uint8_t s_valid[16];

    {
        const int ld_d8 = (tid & 63) << 3;
        const int ld_r0 = tid >> 6;
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            int hr = pass * 4 + ld_r0;
            *reinterpret_cast<float4*>(&s_q[hr][ld_d8]) = __ldg(
                reinterpret_cast<const float4*>(
                    q_bf16 + (static_cast<size_t>(m) * H_local + h_base + hr) * kHeadDim + ld_d8));
        }
    }
    if (fuse_q_rope) {
        __syncthreads();
        const int pair = tid & 31;
        const int h0 = tid >> 5;
        float s_r, c_r;
        csa_sincos_exact_f32(pos, __ldg(inv_freqs + pair), &s_r, &c_r);
        #pragma unroll
        for (int hp = 0; hp < 2; ++hp) {
            __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(&s_q[h0 + hp * 8][kHeadDim - 64 + pair * 2]);
            const float2 v = __bfloat1622float2(*p2);
            *p2 = __floats2bfloat162_rn(v.x * c_r - v.y * s_r, v.x * s_r + v.y * c_r);
        }
    }

    if (tid < 16) {
        s_m[tid] = attn_sink[h_base + tid];
        s_l[tid] = 1.0f;
    }
    const int win_start = min(pos, max(swa_min_pos, pos - swa_window + 1));
    const int win_len   = pos - win_start + 1;
    if (tid < win_len) {
        const int p = win_start + tid;
        int found = -1;
        int guess = m - (pos - p);
        if (!tree_on && guess >= 0 && guess <= m && slot_ids[guess] == slot && positions[guess] == p) {
            found = guess;
        } else if (slot_ids[0] == slot && p < positions[0]) {
            found = -1;
        } else {
            for (int j = m; j >= 0; --j) {
                if (tree_on && j < 16 && (((mask_m >> j) & 1u) == 0u)) continue;
                if (slot_ids[j] == slot && positions[j] == p) {
                    found = j;
                    break;
                }
            }
        }
        s_win_m_map[tid] = found;
    }
    __syncthreads();

    const int comp_avail = (ratio > 0 && pool_ckv_q != nullptr && topk_idxs != nullptr)
        ? min((pos + 1) / ratio, index_topk) : 0;
    const int total_keys = win_len + comp_avail;

    const __nv_bfloat16* ring_base = win_ring + ((static_cast<size_t>(slot) * num_layers + layer_id) * kSwaWin) * kHeadDim;
    const int32_t* tk_row = (topk_idxs != nullptr) ? (topk_idxs + static_cast<size_t>(m) * index_topk) : nullptr;

    float o[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        o[nt][0] = 0.0f; o[nt][1] = 0.0f; o[nt][2] = 0.0f; o[nt][3] = 0.0f;
    }

    const int k_start = wid * 64;
    const int n_start = wid * 64;
    const int d16_lane = lane * 16;

    for (int k0 = 0; k0 < total_keys; k0 += 16) {
        const int rem = min(16, total_keys - k0);

        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int j = pass * 8 + wid;
            if (j < rem) {
                const int ki = k0 + j;
                if (ki < win_len) {
                    int in_m = s_win_m_map[ki];
                    const __nv_bfloat16* kv_ptr = (in_m >= 0)
                        ? (kv_win_cur + static_cast<size_t>(in_m) * kHeadDim)
                        : (ring_base + static_cast<size_t>((win_start + ki) & (kSwaWin - 1)) * kHeadDim);
                    const float4* kp4 = reinterpret_cast<const float4*>(kv_ptr + d16_lane);
                    *reinterpret_cast<float4*>(&s_kv[j][d16_lane])     = __ldg(kp4 + 0);
                    *reinterpret_cast<float4*>(&s_kv[j][d16_lane + 8]) = __ldg(kp4 + 1);
                    if (lane == 0) s_valid[j] = 1u;
                } else {
                    int c_idx = tk_row[ki - win_len];
                    if (c_idx >= 0) {
                        float kv_f[16];
                        int b_hit = -1;
                        if (b_flag >= 0) {
                            const int bi_lo = (b_flag < 3) ? 0 : ((b_flag < 5) ? 3 : 5);
                            #pragma unroll
                            for (int bi = 0; bi < kTreeMaxB; ++bi) {
                                if (bi >= bi_lo && bi <= b_flag && tree->b_cpos[kv_src_idx][bi] == c_idx) b_hit = bi;
                            }
                        }
                        if (b_hit >= 0) {
                            const size_t bent = static_cast<size_t>(kv_src_idx) * kTreeMaxB + b_hit;
                            csa_load_paged_comp_kv_16(tree->ckv_q, tree->ckv_sf, bent, lane, kv_f);
                        } else {
                            const size_t entry = csa_paged_entry(kv_page_table, slot, kv_src_idx, max_pages, c_idx);
                            csa_load_paged_comp_kv_16(pool_ckv_q, pool_ckv_sf, entry, lane, kv_f);
                        }
                        __nv_bfloat162 b2[8];
                        #pragma unroll
                        for (int ii = 0; ii < 8; ++ii) b2[ii] = __floats2bfloat162_rn(kv_f[2 * ii], kv_f[2 * ii + 1]);
                        *reinterpret_cast<float4*>(&s_kv[j][d16_lane])     = reinterpret_cast<const float4*>(b2)[0];
                        *reinterpret_cast<float4*>(&s_kv[j][d16_lane + 8]) = reinterpret_cast<const float4*>(b2)[1];
                        if (lane == 0) s_valid[j] = 1u;
                    } else {
                        *reinterpret_cast<float4*>(&s_kv[j][d16_lane])     = make_float4(0, 0, 0, 0);
                        *reinterpret_cast<float4*>(&s_kv[j][d16_lane + 8]) = make_float4(0, 0, 0, 0);
                        if (lane == 0) s_valid[j] = 0u;
                    }
                }
            } else {
                *reinterpret_cast<float4*>(&s_kv[j][d16_lane])     = make_float4(0, 0, 0, 0);
                *reinterpret_cast<float4*>(&s_kv[j][d16_lane + 8]) = make_float4(0, 0, 0, 0);
                if (lane == 0) s_valid[j] = 0u;
            }
        }
        __syncthreads();

        float s0_0 = 0.0f, s0_1 = 0.0f, s0_2 = 0.0f, s0_3 = 0.0f;
        float s1_0 = 0.0f, s1_1 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k_off = k_start + (ks << 4);
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[gid][k_off + tid4 * 2]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[gid + 8][k_off + tid4 * 2]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[gid][k_off + tid4 * 2 + 8]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[gid + 8][k_off + tid4 * 2 + 8]);

            uint32_t b00 = *reinterpret_cast<const uint32_t*>(&s_kv[gid][k_off + tid4 * 2]);
            uint32_t b01 = *reinterpret_cast<const uint32_t*>(&s_kv[gid][k_off + tid4 * 2 + 8]);
            mma_m16n8k16_f32_bf16(s0_0, s0_1, s0_2, s0_3, a0, a1, a2, a3, b00, b01);

            if (rem > 8) {
                uint32_t b10 = *reinterpret_cast<const uint32_t*>(&s_kv[8 + gid][k_off + tid4 * 2]);
                uint32_t b11 = *reinterpret_cast<const uint32_t*>(&s_kv[8 + gid][k_off + tid4 * 2 + 8]);
                mma_m16n8k16_f32_bf16(s1_0, s1_1, s1_2, s1_3, a0, a1, a2, a3, b10, b11);
            }
        }
        s_scores[wid][gid][tid4 * 2]         = s0_0;
        s_scores[wid][gid][tid4 * 2 + 1]     = s0_1;
        s_scores[wid][gid + 8][tid4 * 2]     = s0_2;
        s_scores[wid][gid + 8][tid4 * 2 + 1] = s0_3;
        s_scores[wid][gid][8 + tid4 * 2]         = s1_0;
        s_scores[wid][gid][8 + tid4 * 2 + 1]     = s1_1;
        s_scores[wid][gid + 8][8 + tid4 * 2]     = s1_2;
        s_scores[wid][gid + 8][8 + tid4 * 2 + 1] = s1_3;
        __syncthreads();

        {
            const int h_sub = tid >> 4;
            const int j     = tid & 15;
            float dot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) dot += s_scores[w][h_sub][j];
            dot *= scale;
            const bool valid = (j < rem) && (s_valid[j] != 0u);
            const float masked = valid ? dot : -1e30f;

            float tile_max = masked;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                tile_max = fmaxf(tile_max, __shfl_xor_sync(0xFFFFFFFFu, tile_max, off, 16));
            }
            const float m_old = s_m[h_sub];
            const float m_new = fmaxf(m_old, tile_max);
            const float alpha = __expf(m_old - m_new);
            const float p_val = valid ? __expf(dot - m_new) : 0.0f;
            s_p[h_sub][j] = __float2bfloat16(p_val);

            float p_sum = p_val;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                p_sum += __shfl_xor_sync(0xFFFFFFFFu, p_sum, off, 16);
            }
            if (j == 0) {
                s_m[h_sub] = m_new;
                s_l[h_sub] = fmaf(s_l[h_sub], alpha, p_sum);
                s_alpha[h_sub] = alpha;
            }
        }
        __syncthreads();

        {
            const float alpha0 = s_alpha[gid];
            const float alpha1 = s_alpha[gid + 8];
            const uint32_t p0 = *reinterpret_cast<const uint32_t*>(&s_p[gid][tid4 * 2]);
            const uint32_t p1 = *reinterpret_cast<const uint32_t*>(&s_p[gid + 8][tid4 * 2]);
            const uint32_t p2 = *reinterpret_cast<const uint32_t*>(&s_p[gid][tid4 * 2 + 8]);
            const uint32_t p3 = *reinterpret_cast<const uint32_t*>(&s_p[gid + 8][tid4 * 2 + 8]);
            const int k_row0 = tid4 * 2;
            const int k_row1 = tid4 * 2 + 8;

            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                o[nt][0] *= alpha0; o[nt][1] *= alpha0;
                o[nt][2] *= alpha1; o[nt][3] *= alpha1;

                const int n_col = n_start + nt * 8 + gid;
                __nv_bfloat162 bv0 = __halves2bfloat162(s_kv[k_row0][n_col], s_kv[k_row0 + 1][n_col]);
                __nv_bfloat162 bv1 = (rem > 8)
                    ? __halves2bfloat162(s_kv[k_row1][n_col], s_kv[k_row1 + 1][n_col])
                    : __halves2bfloat162(__float2bfloat16(0.0f), __float2bfloat16(0.0f));
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&bv0);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&bv1);
                mma_m16n8k16_f32_bf16(o[nt][0], o[nt][1], o[nt][2], o[nt][3], p0, p1, p2, p3, b0, b1);
            }
        }
        __syncthreads();
    }

    const float inv_l0 = 1.0f / s_l[gid];
    const float inv_l1 = 1.0f / s_l[gid + 8];
    __nv_bfloat16* out_row0 = out_bf16 + (static_cast<size_t>(m) * H_local + h_base + gid) * kHeadDim;
    __nv_bfloat16* out_row1 = out_bf16 + (static_cast<size_t>(m) * H_local + h_base + gid + 8) * kHeadDim;

    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        float r0 = o[nt][0] * inv_l0;
        float r1 = o[nt][1] * inv_l0;
        float r2 = o[nt][2] * inv_l1;
        float r3 = o[nt][3] * inv_l1;

        if (wid == 7) {
            const int rope_pair = nt * 4 + tid4;
            float s, c;
            csa_sincos_exact_f32(pos, __ldg(inv_freqs + rope_pair), &s, &c);
            float nr0 = r0 * c + r1 * s;
            float nr1 = -r0 * s + r1 * c;
            float nr2 = r2 * c + r3 * s;
            float nr3 = -r2 * s + r3 * c;
            r0 = nr0; r1 = nr1; r2 = nr2; r3 = nr3;
        }

        const int col = n_start + nt * 8 + tid4 * 2;
        *reinterpret_cast<__nv_bfloat162*>(out_row0 + col) = __floats2bfloat162_rn(r0, r1);
        *reinterpret_cast<__nv_bfloat162*>(out_row1 + col) = __floats2bfloat162_rn(r2, r3);
    }
}

// 4/8-Way Split-K GQA-16 FlashDecoding for M <= 16 (supports H_local=16 TP4 and H_local=32 TP2 -> 16..48 CTAs on 48 SMs!)
static float* g_csa_sk4_o  = nullptr; // [16, 4, 32, 512] == [8, 8, 32, 512] float = 8 MiB
static float* g_csa_sk4_ml = nullptr; // [16, 4, 32, 2]   == [8, 8, 32, 2]   float = 16 KiB

template <int SPLITS>
__global__ __launch_bounds__(256, 2)
void csa2_flash_attn_splitk_gqa16_kernel(
    const __nv_bfloat16* __restrict__ q_bf16,
    const __nv_bfloat16* __restrict__ kv_win_cur,
    const __nv_bfloat16* __restrict__ win_ring,
    const int32_t* __restrict__ kv_page_table,
    const uint8_t* __restrict__ pool_ckv_q,
    const uint8_t* __restrict__ pool_ckv_sf,
    const int32_t* __restrict__ topk_idxs,
    const float* __restrict__ attn_sink,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    const float* __restrict__ inv_freqs,
    float* __restrict__ sk_o,
    float* __restrict__ sk_ml,
    const CsaTreeState* __restrict__ tree,
    int M, int H_local, int layer_id, int num_layers,
    int kv_src_idx, int max_comp_len, int max_pages, int ratio, int index_topk, int swa_window, int swa_min_pos,
    int fuse_q_rope = 0
) {
    const int m  = blockIdx.x;
    const int sp = blockIdx.y; // 0..SPLITS-1
    const int hg = blockIdx.z; // 0..H_local/16 - 1
    const int h_base = hg * 16;
    if (m >= M || sp >= SPLITS || h_base >= H_local) return;
    csa_pdl_wait();

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int tid4 = lane & 3;

    const int slot = slot_ids[m];
    const int pos  = positions[m];
    const bool tree_on = (tree != nullptr && tree->active != 0 && m < 16);
    const uint32_t mask_m = tree_on ? tree->mask[m] : 0xFFFFFFFFu;
    const int b_flag = tree_on ? tree->b_idx[m] : -1;
    const float scale = rsqrtf(static_cast<float>(kHeadDim));

    constexpr int kStr = 520;
    __shared__ __align__(16) __nv_bfloat16 s_q[16][kStr];
    __shared__ __align__(16) __nv_bfloat16 s_kv[16][kStr];
    __shared__ float s_scores[8][16][16];
    __shared__ __align__(16) __nv_bfloat16 s_p[16][16];
    __shared__ float s_m[16];
    __shared__ float s_l[16];
    __shared__ float s_alpha[16];
    __shared__ int s_win_m_map[kSwaWin];
    __shared__ uint8_t s_valid[16];

    {
        const int ld_d8 = (tid & 63) << 3;
        const int ld_r0 = tid >> 6;
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            int hr = pass * 4 + ld_r0;
            *reinterpret_cast<float4*>(&s_q[hr][ld_d8]) = __ldg(
                reinterpret_cast<const float4*>(
                    q_bf16 + (static_cast<size_t>(m) * H_local + h_base + hr) * kHeadDim + ld_d8));
        }
    }
    if (fuse_q_rope) {
        __syncthreads();
        const int pair = tid & 31;
        const int h0 = tid >> 5;
        float s_r, c_r;
        csa_sincos_exact_f32(pos, __ldg(inv_freqs + pair), &s_r, &c_r);
        #pragma unroll
        for (int hp = 0; hp < 2; ++hp) {
            __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(&s_q[h0 + hp * 8][kHeadDim - 64 + pair * 2]);
            const float2 v = __bfloat1622float2(*p2);
            *p2 = __floats2bfloat162_rn(v.x * c_r - v.y * s_r, v.x * s_r + v.y * c_r);
        }
    }

    if (tid < 16) {
        s_m[tid] = (sp == 0) ? attn_sink[h_base + tid] : -1e30f;
        s_l[tid] = (sp == 0) ? 1.0f : 0.0f;
    }
    const int win_start = min(pos, max(swa_min_pos, pos - swa_window + 1));
    const int win_len   = pos - win_start + 1;
    if (tid < win_len) {
        const int p = win_start + tid;
        int found = -1;
        int guess = m - (pos - p);
        if (!tree_on && guess >= 0 && guess <= m && slot_ids[guess] == slot && positions[guess] == p) {
            found = guess;
        } else if (slot_ids[0] == slot && p < positions[0]) {
            found = -1;
        } else {
            for (int j = m; j >= 0; --j) {
                if (tree_on && j < 16 && (((mask_m >> j) & 1u) == 0u)) continue;
                if (slot_ids[j] == slot && positions[j] == p) { found = j; break; }
            }
        }
        s_win_m_map[tid] = found;
    }
    __syncthreads();

    const int comp_avail = (ratio > 0 && pool_ckv_q != nullptr && topk_idxs != nullptr)
        ? min((pos + 1) / ratio, index_topk) : 0;
    const int total_keys = win_len + comp_avail;

    const __nv_bfloat16* ring_base = win_ring + ((static_cast<size_t>(slot) * num_layers + layer_id) * kSwaWin) * kHeadDim;
    const int32_t* tk_row = (topk_idxs != nullptr) ? (topk_idxs + static_cast<size_t>(m) * index_topk) : nullptr;

    float o[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        o[nt][0] = 0.0f; o[nt][1] = 0.0f; o[nt][2] = 0.0f; o[nt][3] = 0.0f;
    }

    const int k_start = wid * 64;
    const int n_start = wid * 64;
    const int d16_lane = lane * 16;

    for (int k0 = sp * 16; k0 < total_keys; k0 += SPLITS * 16) {
        const int rem = min(16, total_keys - k0);
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int j = pass * 8 + wid;
            if (j < rem) {
                const int ki = k0 + j;
                if (ki < win_len) {
                    int in_m = s_win_m_map[ki];
                    const __nv_bfloat16* kv_ptr = (in_m >= 0)
                        ? (kv_win_cur + static_cast<size_t>(in_m) * kHeadDim)
                        : (ring_base + static_cast<size_t>((win_start + ki) & (kSwaWin - 1)) * kHeadDim);
                    const float4* kp4 = reinterpret_cast<const float4*>(kv_ptr + d16_lane);
                    *reinterpret_cast<float4*>(&s_kv[j][d16_lane])     = __ldg(kp4 + 0);
                    *reinterpret_cast<float4*>(&s_kv[j][d16_lane + 8]) = __ldg(kp4 + 1);
                    if (lane == 0) s_valid[j] = 1u;
                } else {
                    int c_idx = tk_row[ki - win_len];
                    if (c_idx >= 0) {
                        float kv_f[16];
                        int b_hit = -1;
                        if (b_flag >= 0) {
                            const int bi_lo = (b_flag < 3) ? 0 : ((b_flag < 5) ? 3 : 5);
                            #pragma unroll
                            for (int bi = 0; bi < kTreeMaxB; ++bi) {
                                if (bi >= bi_lo && bi <= b_flag && tree->b_cpos[kv_src_idx][bi] == c_idx) b_hit = bi;
                            }
                        }
                        if (b_hit >= 0) {
                            const size_t bent = static_cast<size_t>(kv_src_idx) * kTreeMaxB + b_hit;
                            csa_load_paged_comp_kv_16(tree->ckv_q, tree->ckv_sf, bent, lane, kv_f);
                        } else {
                            const size_t entry = csa_paged_entry(kv_page_table, slot, kv_src_idx, max_pages, c_idx);
                            csa_load_paged_comp_kv_16(pool_ckv_q, pool_ckv_sf, entry, lane, kv_f);
                        }
                        __nv_bfloat162 b2[8];
                        #pragma unroll
                        for (int ii = 0; ii < 8; ++ii) b2[ii] = __floats2bfloat162_rn(kv_f[2 * ii], kv_f[2 * ii + 1]);
                        *reinterpret_cast<float4*>(&s_kv[j][d16_lane])     = reinterpret_cast<const float4*>(b2)[0];
                        *reinterpret_cast<float4*>(&s_kv[j][d16_lane + 8]) = reinterpret_cast<const float4*>(b2)[1];
                        if (lane == 0) s_valid[j] = 1u;
                    } else {
                        *reinterpret_cast<float4*>(&s_kv[j][d16_lane])     = make_float4(0, 0, 0, 0);
                        *reinterpret_cast<float4*>(&s_kv[j][d16_lane + 8]) = make_float4(0, 0, 0, 0);
                        if (lane == 0) s_valid[j] = 0u;
                    }
                }
            } else {
                *reinterpret_cast<float4*>(&s_kv[j][d16_lane])     = make_float4(0, 0, 0, 0);
                *reinterpret_cast<float4*>(&s_kv[j][d16_lane + 8]) = make_float4(0, 0, 0, 0);
                if (lane == 0) s_valid[j] = 0u;
            }
        }
        __syncthreads();

        float s0_0 = 0.0f, s0_1 = 0.0f, s0_2 = 0.0f, s0_3 = 0.0f;
        float s1_0 = 0.0f, s1_1 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k_off = k_start + (ks << 4);
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[gid][k_off + tid4 * 2]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[gid + 8][k_off + tid4 * 2]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[gid][k_off + tid4 * 2 + 8]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[gid + 8][k_off + tid4 * 2 + 8]);
            uint32_t b00 = *reinterpret_cast<const uint32_t*>(&s_kv[gid][k_off + tid4 * 2]);
            uint32_t b01 = *reinterpret_cast<const uint32_t*>(&s_kv[gid][k_off + tid4 * 2 + 8]);
            mma_m16n8k16_f32_bf16(s0_0, s0_1, s0_2, s0_3, a0, a1, a2, a3, b00, b01);
            if (rem > 8) {
                uint32_t b10 = *reinterpret_cast<const uint32_t*>(&s_kv[8 + gid][k_off + tid4 * 2]);
                uint32_t b11 = *reinterpret_cast<const uint32_t*>(&s_kv[8 + gid][k_off + tid4 * 2 + 8]);
                mma_m16n8k16_f32_bf16(s1_0, s1_1, s1_2, s1_3, a0, a1, a2, a3, b10, b11);
            }
        }
        s_scores[wid][gid][tid4 * 2]             = s0_0;
        s_scores[wid][gid][tid4 * 2 + 1]         = s0_1;
        s_scores[wid][gid + 8][tid4 * 2]         = s0_2;
        s_scores[wid][gid + 8][tid4 * 2 + 1]     = s0_3;
        s_scores[wid][gid][8 + tid4 * 2]         = s1_0;
        s_scores[wid][gid][8 + tid4 * 2 + 1]     = s1_1;
        s_scores[wid][gid + 8][8 + tid4 * 2]     = s1_2;
        s_scores[wid][gid + 8][8 + tid4 * 2 + 1] = s1_3;
        __syncthreads();

        {
            const int h_sub = tid >> 4;
            const int j     = tid & 15;
            float dot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) dot += s_scores[w][h_sub][j];
            dot *= scale;
            const bool valid = (j < rem) && (s_valid[j] != 0u);
            const float masked = valid ? dot : -1e30f;

            float tile_max = masked;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                tile_max = fmaxf(tile_max, __shfl_xor_sync(0xFFFFFFFFu, tile_max, off, 16));
            }
            const float m_old = s_m[h_sub];
            const float m_new = fmaxf(m_old, tile_max);
            const float alpha = (m_old <= -1e25f) ? 0.0f : __expf(m_old - m_new);
            const float p_val = valid ? __expf(dot - m_new) : 0.0f;
            s_p[h_sub][j] = __float2bfloat16(p_val);

            float p_sum = p_val;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                p_sum += __shfl_xor_sync(0xFFFFFFFFu, p_sum, off, 16);
            }
            if (j == 0) {
                s_m[h_sub] = m_new;
                s_l[h_sub] = fmaf(s_l[h_sub], alpha, p_sum);
                s_alpha[h_sub] = alpha;
            }
        }
        __syncthreads();

        {
            const float alpha0 = s_alpha[gid];
            const float alpha1 = s_alpha[gid + 8];
            const uint32_t p0 = *reinterpret_cast<const uint32_t*>(&s_p[gid][tid4 * 2]);
            const uint32_t p1 = *reinterpret_cast<const uint32_t*>(&s_p[gid + 8][tid4 * 2]);
            const uint32_t p2 = *reinterpret_cast<const uint32_t*>(&s_p[gid][tid4 * 2 + 8]);
            const uint32_t p3 = *reinterpret_cast<const uint32_t*>(&s_p[gid + 8][tid4 * 2 + 8]);
            const int k_row0 = tid4 * 2;
            const int k_row1 = tid4 * 2 + 8;

            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                o[nt][0] *= alpha0; o[nt][1] *= alpha0;
                o[nt][2] *= alpha1; o[nt][3] *= alpha1;
                const int n_col = n_start + nt * 8 + gid;
                __nv_bfloat162 bv0 = __halves2bfloat162(s_kv[k_row0][n_col], s_kv[k_row0 + 1][n_col]);
                __nv_bfloat162 bv1 = (rem > 8)
                    ? __halves2bfloat162(s_kv[k_row1][n_col], s_kv[k_row1 + 1][n_col])
                    : __halves2bfloat162(__float2bfloat16(0.0f), __float2bfloat16(0.0f));
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&bv0);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&bv1);
                mma_m16n8k16_f32_bf16(o[nt][0], o[nt][1], o[nt][2], o[nt][3], p0, p1, p2, p3, b0, b1);
            }
        }
        __syncthreads();
    }

    float* o_dst0 = sk_o + (static_cast<size_t>(m * SPLITS + sp) * H_local + h_base + gid) * kHeadDim;
    float* o_dst1 = sk_o + (static_cast<size_t>(m * SPLITS + sp) * H_local + h_base + gid + 8) * kHeadDim;
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int col = n_start + nt * 8 + tid4 * 2;
        *reinterpret_cast<float2*>(o_dst0 + col) = make_float2(o[nt][0], o[nt][1]);
        *reinterpret_cast<float2*>(o_dst1 + col) = make_float2(o[nt][2], o[nt][3]);
    }
    if (tid < 16) {
        float* ml_p = sk_ml + (static_cast<size_t>(m * SPLITS + sp) * H_local + h_base + tid) * 2;
        ml_p[0] = s_m[tid];
        ml_p[1] = s_l[tid];
    }
    __syncthreads();
    csa_pdl_launch();
}

template <int SPLITS>
__global__ __launch_bounds__(256)
void csa2_flash_attn_splitk_reduce_gqa16_kernel(
    const float* __restrict__ sk_o,
    const float* __restrict__ sk_ml,
    const int32_t* __restrict__ positions,
    const float* __restrict__ inv_freqs,
    __nv_bfloat16* __restrict__ out_bf16,
    int M, int H_local
) {
    const int m = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x; // 0..255 -> pair (2*tid, 2*tid+1)
    if (m >= M || h >= H_local) return;
    csa_pdl_wait();

    float ms[SPLITS], ls[SPLITS];
    float m_max = -1e30f;
    #pragma unroll
    for (int sp = 0; sp < SPLITS; ++sp) {
        const float* ml = sk_ml + (static_cast<size_t>(m * SPLITS + sp) * H_local + h) * 2;
        ms[sp] = ml[0];
        ls[sp] = ml[1];
        m_max = fmaxf(m_max, ms[sp]);
    }
    float ws[SPLITS];
    float l_tot = 0.0f;
    #pragma unroll
    for (int sp = 0; sp < SPLITS; ++sp) {
        ws[sp] = (ls[sp] > 0.0f) ? __expf(ms[sp] - m_max) : 0.0f;
        l_tot = fmaf(ls[sp], ws[sp], l_tot);
    }
    const float inv_l = 1.0f / fmaxf(l_tot, 1e-20f);

    float r0 = 0.0f, r1 = 0.0f;
    #pragma unroll
    for (int sp = 0; sp < SPLITS; ++sp) {
        if (ws[sp] > 0.0f) {
            float2 v = *reinterpret_cast<const float2*>(sk_o + (static_cast<size_t>(m * SPLITS + sp) * H_local + h) * kHeadDim + tid * 2);
            r0 = fmaf(v.x, ws[sp], r0);
            r1 = fmaf(v.y, ws[sp], r1);
        }
    }
    r0 *= inv_l;
    r1 *= inv_l;

    if (tid >= 224) {
        const int pos = positions[m];
        float s, c;
        csa_sincos_exact_f32(pos, __ldg(inv_freqs + (tid - 224)), &s, &c);
        float nr0 = r0 * c + r1 * s;
        float nr1 = -r0 * s + r1 * c;
        r0 = nr0; r1 = nr1;
    }
    *reinterpret_cast<__nv_bfloat162*>(
        out_bf16 + (static_cast<size_t>(m) * H_local + h) * kHeadDim + tid * 2
    ) = __floats2bfloat162_rn(r0, r1);
    csa_pdl_launch();
}

//============================================================================
//5c. / Fused Tile Attention Full-MXFP8 QK^T + PV (K_tile=32, 2 CTAs/SM!)
//    Pre-Quantized FP8 KV Pool + cp.async 16B DMA:
//      Quantizes kv_win_cur + win_ring ONCE per layer (0.04 ms) and comp_kv ONCE
//      per kv_src (L2/L8/L14/L20, 0.02-0.12 ms) -> eliminates 104M redundant
//      BF16->FP8 quantizations & halves KV memory bandwidth (1024B -> 512B/key)!
//============================================================================
struct CsaKvF8Scratch {
    uint8_t* d_win_f8  = nullptr;
    uint8_t* d_win_sf  = nullptr;
    uint8_t* d_ring_f8 = nullptr;
    uint8_t* d_ring_sf = nullptr;
    uint8_t* d_comp_f8 = nullptr;
    uint8_t* d_comp_sf = nullptr;
    int32_t* d_meta    = nullptr; //[0]=slot0, [1]=all_same, [2]=comp_rows
    int win_cap  = 0;
    int comp_cap = 0;
    int last_kv_src = -1;
    int last_layer  = -1;
    int last_M      = -1;

    cudaError_t ensure(int M, int max_comp_len) {
        if (!d_meta) {
            cudaError_t e = cudaMalloc(&d_meta, 16);
            if (e != cudaSuccess) return e;
        }
        if (!d_ring_f8) {
            cudaError_t e = cudaMalloc(&d_ring_f8, static_cast<size_t>(kSwaWin) * kHeadDim);
            if (e != cudaSuccess) return e;
            e = cudaMalloc(&d_ring_sf, kSwaWin);
            if (e != cudaSuccess) return e;
        }
        if (M > win_cap) {
            if (d_win_f8) cudaFree(d_win_f8);
            if (d_win_sf) cudaFree(d_win_sf);
            int cap = (M < 8192) ? 8192 : M;
            cudaError_t e = cudaMalloc(&d_win_f8, static_cast<size_t>(cap) * kHeadDim);
            if (e != cudaSuccess) return e;
            e = cudaMalloc(&d_win_sf, cap);
            if (e != cudaSuccess) return e;
            win_cap = cap;
        }
        int comp_need = (max_comp_len > kMaxPreQuantComp) ? kMaxPreQuantComp : max_comp_len;
        if (comp_need > comp_cap) {
            if (d_comp_f8) cudaFree(d_comp_f8);
            if (d_comp_sf) cudaFree(d_comp_sf);
            cudaError_t e = cudaMalloc(&d_comp_f8, static_cast<size_t>(comp_need) * kHeadDim);
            if (e != cudaSuccess) return e;
            e = cudaMalloc(&d_comp_sf, comp_need);
            if (e != cudaSuccess) return e;
            comp_cap = comp_need;
        }
        return cudaSuccess;
    }
};

static CsaKvF8Scratch g_kv_f8;

__device__ __forceinline__ uint64_t csa_l2_evict_last_policy() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
    return pol;
#else
    return 0ull;
#endif
}
__device__ __forceinline__ void csa_cp_async_16b(void* smem_ptr, const void* glob_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(glob_ptr));
}
__device__ __forceinline__ void csa_cp_async_el_16b(void* smem_ptr, const void* glob_ptr, uint64_t pol) {
    // Avoid sm_121a odd-UR LDGSTS hazard from cp.async .L2::cache_hint
    (void)pol;
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(glob_ptr));
}
__device__ __forceinline__ void csa_ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1) : "r"(addr));
}
__device__ __forceinline__ void csa_ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void csa_ldmatrix_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void csa_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
__device__ __forceinline__ void csa_cp_async_wait0() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}
__device__ __forceinline__ void csa_cp_async_wait1() {
    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
}

__device__ __forceinline__ void csa_quant_one_row_512_warp(
    const __nv_bfloat16* __restrict__ src_row,
    uint8_t* __restrict__ dst_f8_row,
    uint8_t* __restrict__ dst_sf,
    int lane,
    int swz_mask = 0
) {
    const int d16 = lane * 16;
    const float4* kp4 = reinterpret_cast<const float4*>(src_row + d16);
    const float4 v0 = __ldg(kp4 + 0);
    const float4 v1 = __ldg(kp4 + 1);
    const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
    const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
    float f[16];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fa = __bfloat1622float2(b0[i]);
        float2 fb = __bfloat1622float2(b1[i]);
        f[2 * i]         = fa.x; f[2 * i + 1]     = fa.y;
        f[8 + 2 * i]     = fb.x; f[8 + 2 * i + 1] = fb.y;
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(fa.x), fabsf(fa.y)), fmaxf(fabsf(fb.x), fabsf(fb.y))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const uint32_t sf = csa_f32_to_ue8m0(amax * (1.0f / 448.0f));
    const float inv_s = __uint_as_float((254u - sf) << 23);
    uint16_t p[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) p[i] = csa_f32x2_to_e4m3x2(f[2 * i] * inv_s, f[2 * i + 1] * inv_s);
    *reinterpret_cast<uint4*>(dst_f8_row + ((lane ^ swz_mask) << 4)) = *reinterpret_cast<const uint4*>(p);
    if (lane == 0) *dst_sf = static_cast<uint8_t>(sf);
}

__global__ __launch_bounds__(256)
void csa2_quant_win_ring_meta_f8_kernel(
    const __nv_bfloat16* __restrict__ kv_win_cur,
    const __nv_bfloat16* __restrict__ win_ring,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    uint8_t* __restrict__ win_f8,
    uint8_t* __restrict__ win_sf,
    uint8_t* __restrict__ ring_f8,
    uint8_t* __restrict__ ring_sf,
    int32_t* __restrict__ meta,
    int M, int layer_id, int num_layers, int ratio, int max_comp_len
) {
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    //Block 0 computes meta = {slot0, all_same, comp_rows} in ~1 us!
    if (blockIdx.x == 0) {
        const int slot0 = slot_ids[0];
        int same = (slot0 >= 0) ? 1 : 0;
        int max_p = 0;
        for (int i = tid; i < M; i += 256) {
            if (slot_ids[i] != slot0) same = 0;
            int p = positions[i];
            if (p > max_p) max_p = p;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            same  &= __shfl_xor_sync(0xFFFFFFFFu, same, off);
            max_p  = max(max_p, __shfl_xor_sync(0xFFFFFFFFu, max_p, off));
        }
        __shared__ int sm_same[8], sm_maxp[8];
        if (lane == 0) { sm_same[wid] = same; sm_maxp[wid] = max_p; }
        __syncthreads();
        if (tid == 0) {
            int fs = 1, fm = 0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) { fs &= sm_same[w]; if (sm_maxp[w] > fm) fm = sm_maxp[w]; }
            meta[0] = slot0;
            meta[1] = fs;
            meta[2] = (ratio > 0) ? min((fm + 1) / ratio, max_comp_len) : 0;
        }
    }

    const int total_rows = M + kSwaWin;
    const int slot0 = max(0, slot_ids[0]);
    const __nv_bfloat16* ring_base = win_ring + ((static_cast<size_t>(slot0) * num_layers + layer_id) * kSwaWin) * kHeadDim;
    const int g_warp = blockIdx.x * 8 + wid;
    const int stride = gridDim.x * 8;
    for (int r = g_warp; r < total_rows; r += stride) {
        if (r < M) {
            csa_quant_one_row_512_warp(kv_win_cur + static_cast<size_t>(r) * kHeadDim, win_f8 + static_cast<size_t>(r) * kHeadDim, win_sf + r, lane);
        } else {
            int rr = r - M;
            csa_quant_one_row_512_warp(ring_base + static_cast<size_t>(rr) * kHeadDim, ring_f8 + static_cast<size_t>(rr) * kHeadDim, ring_sf + rr, lane);
        }
    }
}

__global__ __launch_bounds__(256)
void csa2_quant_comp_kv_f8_kernel(
    const int32_t* __restrict__ kv_page_table,
    const uint8_t* __restrict__ pool_ckv_q,
    const uint8_t* __restrict__ pool_ckv_sf,
    const int32_t* __restrict__ meta,
    uint8_t* __restrict__ comp_f8,
    uint8_t* __restrict__ comp_sf,
    int kv_src_idx, int max_pages
) {
    if (meta[1] == 0) return;
    const int comp_rows = meta[2];
    if (comp_rows <= 0 || comp_rows > kMaxPreQuantComp) return;
    const int slot0 = meta[0];
    const int wid    = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int g_warp = blockIdx.x * 8 + wid;
    const int stride = gridDim.x * 8;
    for (int r = g_warp; r < comp_rows; r += stride) {
        const size_t entry = csa_paged_entry(kv_page_table, slot0, kv_src_idx, max_pages, r);
        const uint32_t sf = csa_dequant_paged_comp_kv_to_f8_warp(
            pool_ckv_q, pool_ckv_sf, entry, comp_f8 + static_cast<size_t>(r) * kHeadDim, lane
        );
        if (lane == 0) comp_sf[r] = static_cast<uint8_t>(sf);
    }
}

__global__ __launch_bounds__(256, 2)
void csa2_flash_attn_prefill_tc_gqa32_kernel(
    const __nv_bfloat16* __restrict__ q_bf16,
    const __nv_bfloat16* __restrict__ kv_win_cur,
    const __nv_bfloat16* __restrict__ win_ring,
    const int32_t* __restrict__ kv_page_table,
    const uint8_t* __restrict__ pool_ckv_q,
    const uint8_t* __restrict__ pool_ckv_sf,
    const uint8_t* __restrict__ win_f8,
    const uint8_t* __restrict__ win_sf,
    const uint8_t* __restrict__ ring_f8,
    const uint8_t* __restrict__ ring_sf,
    const uint8_t* __restrict__ comp_f8,
    const uint8_t* __restrict__ comp_sf,
    const int32_t* __restrict__ kv_meta,
    const int32_t* __restrict__ topk_idxs,
    const float* __restrict__ attn_sink,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    const float* __restrict__ inv_freqs,
    __nv_bfloat16* __restrict__ out_bf16,
    const CsaTreeState* __restrict__ tree,
    int M, int H_local, int layer_id, int num_layers,
    int kv_src_idx, int max_comp_len, int max_pages, int ratio, int index_topk, int swa_window, int swa_min_pos,
    int fuse_q_rope = 0
) {
    const int m = blockIdx.x;
    const int h_base = blockIdx.y * 32;
    if (m >= M || h_base >= H_local) return;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int tid4 = lane & 3;

    const int slot = slot_ids[m];
    const int pos  = positions[m];
    const bool tree_on = (tree != nullptr && tree->active != 0 && m < 16);
    const uint32_t mask_m = tree_on ? tree->mask[m] : 0xFFFFFFFFu;
    const int b_flag = tree_on ? tree->b_idx[m] : -1;
    constexpr float kLog2E = 1.4426950408889634f;
    const float scale = rsqrtf(static_cast<float>(kHeadDim)) * kLog2E;

    constexpr int kStrF8 = 528; //132 words = 4 mod 32 -> 0 bank conflicts!
    extern __shared__ uint8_t dyn_smem[];
    //Dynamic SMEM layout (47,808 B = 46.69 KB; + 928 B static = 47.59 KB -> 2 CTAs/SM on 100 KB sm_121a!):
    //  s_q_f8[32][528]   (16,896 B)
    //  s_kv_f8[32][528]  (16,896 B, 32 keys x 512 dims in MXFP8 E4M3!)
    //  s_scores[8][16][16] (8,192 B)
    //  s_dot[32][32]     ( 4,096 B)
    //  s_p_f8[2][16][32] ( 1,024 B)
    //  s_q_sf[32][16]    (   512 B)
    //  s_k_scale[32]     (   128 B)
    //  s_k_sf[32]        (    32 B)
    //  s_p_sf[32]        (    32 B)
    uint8_t (*s_q_f8)[kStrF8]   = reinterpret_cast<uint8_t (*)[kStrF8]>(dyn_smem);
    uint8_t (*s_kv_f8)[kStrF8]  = reinterpret_cast<uint8_t (*)[kStrF8]>(dyn_smem + 32 * kStrF8);
    float (*s_scores)[16][16]   = reinterpret_cast<float (*)[16][16]>(dyn_smem + 64 * kStrF8);
    float (*s_dot)[32]          = reinterpret_cast<float (*)[32]>(dyn_smem + 64 * kStrF8 + 8192);
    uint8_t (*s_p_f8)[16][32]   = reinterpret_cast<uint8_t (*)[16][32]>(dyn_smem + 64 * kStrF8 + 8192 + 4096);
    uint8_t (*s_q_sf)[16]       = reinterpret_cast<uint8_t (*)[16]>(dyn_smem + 64 * kStrF8 + 8192 + 4096 + 1024);
    float* s_k_scale            = reinterpret_cast<float*>(dyn_smem + 64 * kStrF8 + 8192 + 4096 + 1024 + 512);
    uint8_t* s_k_sf             = dyn_smem + 64 * kStrF8 + 8192 + 4096 + 1024 + 512 + 128;
    uint8_t* s_p_sf             = s_k_sf + 32;

    __shared__ float s_m[32];
    __shared__ float s_l[32];
    __shared__ float s_alpha[32];
    __shared__ float s_sin[32];
    __shared__ float s_cos[32];
    __shared__ int s_win_m_map[kSwaWin];
    __shared__ uint8_t s_valid[32];

    if (tid < 32) {
        s_m[tid] = attn_sink[h_base + tid] * kLog2E;
        s_l[tid] = 1.0f;
        csa_sincos_exact_f32(pos, __ldg(inv_freqs + tid), &s_sin[tid], &s_cos[tid]);
    }
    if (fuse_q_rope) __syncthreads();

    //Load Q[32, 512] BF16 (+ optional fused tail-64 Q-RoPE!) -> Block-32 MXFP8 E4M3 + UE8M0
    {
        const int grp = tid >> 2;
        const int sub = tid & 3;
        #pragma unroll
        for (int blk = grp; blk < 512; blk += 64) {
            const int hr = blk >> 4;
            const int kb = blk & 15;
            float4 v4 = __ldg(reinterpret_cast<const float4*>(
                q_bf16 + (static_cast<size_t>(m) * H_local + h_base + hr) * kHeadDim + kb * 32 + sub * 8));
            if (fuse_q_rope && kb >= 14) {
                __nv_bfloat162* bp = reinterpret_cast<__nv_bfloat162*>(&v4);
                const int pair_base = ((kb - 14) * 32 + sub * 8) >> 1;
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    float2 fv = __bfloat1622float2(bp[p]);
                    const float sv = s_sin[pair_base + p], cv = s_cos[pair_base + p];
                    bp[p] = __floats2bfloat162_rn(fv.x * cv - fv.y * sv, fv.x * sv + fv.y * cv);
                }
            }
            uint32_t sf;
            uint2 q8 = csa_quant_bf16x8_to_e4m3(v4, sf);
            *reinterpret_cast<uint2*>(&s_q_f8[hr][kb * 32 + sub * 8]) = q8;
            if (sub == 0) s_q_sf[hr][kb] = static_cast<uint8_t>(sf);
        }
    }
    const int win_start = min(pos, max(swa_min_pos, pos - swa_window + 1));
    const int win_len   = pos - win_start + 1;
    if (tid < win_len) {
        const int p = win_start + tid;
        int found = -1;
        int guess = m - (pos - p);
        if (!tree_on && guess >= 0 && guess <= m && slot_ids[guess] == slot && positions[guess] == p) {
            found = guess;
        } else if (slot_ids[0] == slot && p < positions[0]) {
            found = -1;
        } else {
            for (int j = m; j >= 0; --j) {
                if (tree_on && j < 16 && (((mask_m >> j) & 1u) == 0u)) continue;
                if (slot_ids[j] == slot && positions[j] == p) { found = j; break; }
            }
        }
        s_win_m_map[tid] = found;
    }
    __syncthreads();

    const int comp_avail = (ratio > 0 && pool_ckv_q != nullptr && topk_idxs != nullptr)
        ? min((pos + 1) / ratio, index_topk) : 0;
    const int total_keys = win_len + comp_avail;

    const __nv_bfloat16* ring_base = win_ring + ((static_cast<size_t>(slot) * num_layers + layer_id) * kSwaWin) * kHeadDim;
    const int32_t* tk_row = (topk_idxs != nullptr) ? (topk_idxs + static_cast<size_t>(m) * index_topk) : nullptr;

    float o[2][8][4];
    #pragma unroll
    for (int hg = 0; hg < 2; ++hg)
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            o[hg][nt][0] = 0.0f; o[hg][nt][1] = 0.0f; o[hg][nt][2] = 0.0f; o[hg][nt][3] = 0.0f;
        }

    const int k_start = wid * 64;
    const int kb_base = wid * 2;
    const int n_start = wid * 64;
    const int d16_lane = lane * 16;
    const bool use_prequant_win = (win_f8 != nullptr && kv_meta != nullptr && kv_meta[1] != 0 && slot == kv_meta[0]);
    const bool use_prequant_comp = (use_prequant_win && comp_f8 != nullptr && kv_meta[2] <= kMaxPreQuantComp);

    for (int k0 = 0; k0 < total_keys; k0 += 32) {
        const int rem = min(32, total_keys - k0);

        //1. Load 32 KV vectors into s_kv_f8: Pre-quantized FP8 cp.async DMA when <=32K, or direct 288B Paged FP4 up to 1M ctx!
        if (use_prequant_win) {
            #pragma unroll
            for (int pass = 0; pass < 4; ++pass) {
                const int j = pass * 8 + wid;
                if (j < rem) {
                    const int ki = k0 + j;
                    if (ki < win_len) {
                        int in_m = s_win_m_map[ki];
                        const uint8_t* f8_ptr;
                        uint8_t sf_val;
                        if (in_m >= 0) {
                            f8_ptr = win_f8 + static_cast<size_t>(in_m) * kHeadDim;
                            sf_val = __ldg(win_sf + in_m);
                        } else {
                            int r_idx = (win_start + ki) & (kSwaWin - 1);
                            f8_ptr = ring_f8 + static_cast<size_t>(r_idx) * kHeadDim;
                            sf_val = __ldg(ring_sf + r_idx);
                        }
                        csa_cp_async_16b(&s_kv_f8[j][d16_lane], f8_ptr + d16_lane);
                        if (lane == 0) { s_k_sf[j] = sf_val; s_k_scale[j] = __uint_as_float(static_cast<uint32_t>(sf_val) << 23); s_valid[j] = 1u; }
                    } else {
                        int c_idx = tk_row[ki - win_len];
                        if (c_idx >= 0) {
                            if (use_prequant_comp) {
                                csa_cp_async_16b(&s_kv_f8[j][d16_lane], comp_f8 + static_cast<size_t>(c_idx) * kHeadDim + d16_lane);
                                if (lane == 0) {
                                    uint8_t sf_val = __ldg(comp_sf + c_idx);
                                    s_k_sf[j] = sf_val; s_k_scale[j] = __uint_as_float(static_cast<uint32_t>(sf_val) << 23); s_valid[j] = 1u;
                                }
                            } else {
                                const size_t entry = csa_paged_entry(kv_page_table, slot, kv_src_idx, max_pages, c_idx);
                                const uint32_t sf = csa_dequant_paged_comp_kv_to_f8_warp(pool_ckv_q, pool_ckv_sf, entry, &s_kv_f8[j][0], lane);
                                if (lane == 0) { s_k_sf[j] = static_cast<uint8_t>(sf); s_k_scale[j] = __uint_as_float(sf << 23); s_valid[j] = 1u; }
                            }
                        } else {
                            *reinterpret_cast<uint4*>(&s_kv_f8[j][d16_lane]) = make_uint4(0u, 0u, 0u, 0u);
                            if (lane == 0) { s_k_sf[j] = 127u; s_k_scale[j] = 1.0f; s_valid[j] = 0u; }
                        }
                    }
                } else {
                    *reinterpret_cast<uint4*>(&s_kv_f8[j][d16_lane]) = make_uint4(0u, 0u, 0u, 0u);
                    if (lane == 0) { s_k_sf[j] = 127u; s_k_scale[j] = 1.0f; s_valid[j] = 0u; }
                }
            }
            csa_cp_async_commit();
            csa_cp_async_wait0();
            __syncthreads();
        } else {
            #pragma unroll
            for (int pass = 0; pass < 4; ++pass) {
                const int j = pass * 8 + wid;
                if (j < rem) {
                    const int ki = k0 + j;
                    if (ki < win_len) {
                        int in_m = s_win_m_map[ki];
                        const __nv_bfloat16* kv_ptr = (in_m >= 0)
                            ? (kv_win_cur + static_cast<size_t>(in_m) * kHeadDim)
                            : (ring_base + static_cast<size_t>((win_start + ki) & (kSwaWin - 1)) * kHeadDim);
                        uint8_t sf_out = 127u;
                        csa_quant_one_row_512_warp(kv_ptr, &s_kv_f8[j][0], &sf_out, lane);
                        if (lane == 0) { s_k_sf[j] = sf_out; s_k_scale[j] = __uint_as_float(static_cast<uint32_t>(sf_out) << 23); s_valid[j] = 1u; }
                    } else {
                        int c_idx = tk_row[ki - win_len];
                        if (c_idx >= 0) {
                            int b_hit = -1;
                            if (b_flag >= 0) {
                                #pragma unroll
                                for (int bi = 0; bi < kTreeMaxB; ++bi) {
                                    if (bi <= b_flag && tree->b_cpos[kv_src_idx][bi] == c_idx) b_hit = bi;
                                }
                            }
                            uint32_t sf;
                            if (b_hit >= 0) {
                                const size_t bent = static_cast<size_t>(kv_src_idx) * kTreeMaxB + b_hit;
                                sf = csa_dequant_paged_comp_kv_to_f8_warp(tree->ckv_q, tree->ckv_sf, bent, &s_kv_f8[j][0], lane);
                            } else {
                                const size_t entry = csa_paged_entry(kv_page_table, slot, kv_src_idx, max_pages, c_idx);
                                sf = csa_dequant_paged_comp_kv_to_f8_warp(pool_ckv_q, pool_ckv_sf, entry, &s_kv_f8[j][0], lane);
                            }
                            if (lane == 0) { s_k_sf[j] = static_cast<uint8_t>(sf); s_k_scale[j] = __uint_as_float(sf << 23); s_valid[j] = 1u; }
                        } else {
                            *reinterpret_cast<uint4*>(&s_kv_f8[j][d16_lane]) = make_uint4(0u, 0u, 0u, 0u);
                            if (lane == 0) { s_k_sf[j] = 127u; s_k_scale[j] = 1.0f; s_valid[j] = 0u; }
                        }
                    }
                } else {
                    *reinterpret_cast<uint4*>(&s_kv_f8[j][d16_lane]) = make_uint4(0u, 0u, 0u, 0u);
                    if (lane == 0) { s_k_sf[j] = 127u; s_k_scale[j] = 1.0f; s_valid[j] = 0u; }
                }
            }
            __syncthreads();
        }

        //2. Compute Q[32,512] x K[32,512]^T in 2 key-halves (kh=0: 0..15, kh=1: 16..31) via m16n8k32 MXFP8!
        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            const int j_base = kh * 16;
            const int rem_h  = rem - j_base;
            if (rem_h <= 0) {
                if (tid < 256) {
                    //Fill s_dot[0..31][16..31] with -1e30f
                    s_dot[tid >> 4][16 + (tid & 15)] = -1e30f;
                    s_dot[16 + (tid >> 4)][16 + (tid & 15)] = -1e30f;
                }
                __syncthreads();
                continue;
            }
            float s0[2][4] = {{0,0,0,0}, {0,0,0,0}};
            float s1[2][4] = {{0,0,0,0}, {0,0,0,0}};
            const uint32_t sfb0 = static_cast<uint32_t>(s_k_sf[j_base + gid]);
            const uint32_t sfb1 = (rem_h > 8) ? static_cast<uint32_t>(s_k_sf[j_base + 8 + gid]) : 127u;
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int k_off = k_start + (ks << 5);
                const int kb    = kb_base + ks;
                const uint32_t b00 = *reinterpret_cast<const uint32_t*>(&s_kv_f8[j_base + gid][k_off + tid4 * 4]);
                const uint32_t b01 = *reinterpret_cast<const uint32_t*>(&s_kv_f8[j_base + gid][k_off + 16 + tid4 * 4]);
                uint32_t b10 = 0, b11 = 0;
                if (rem_h > 8) {
                    b10 = *reinterpret_cast<const uint32_t*>(&s_kv_f8[j_base + 8 + gid][k_off + tid4 * 4]);
                    b11 = *reinterpret_cast<const uint32_t*>(&s_kv_f8[j_base + 8 + gid][k_off + 16 + tid4 * 4]);
                }
                #pragma unroll
                for (int hg = 0; hg < 2; ++hg) {
                    const int h0 = hg * 16 + gid;
                    const uint32_t a0  = *reinterpret_cast<const uint32_t*>(&s_q_f8[h0][k_off + tid4 * 4]);
                    const uint32_t a1  = *reinterpret_cast<const uint32_t*>(&s_q_f8[h0 + 8][k_off + tid4 * 4]);
                    const uint32_t a2  = *reinterpret_cast<const uint32_t*>(&s_q_f8[h0][k_off + 16 + tid4 * 4]);
                    const uint32_t a3  = *reinterpret_cast<const uint32_t*>(&s_q_f8[h0 + 8][k_off + 16 + tid4 * 4]);
                    const uint32_t sfa = (tid4 == 0)
                        ? static_cast<uint32_t>(s_q_sf[h0][kb])
                        : static_cast<uint32_t>(s_q_sf[h0 + 8][kb]);
                    mma_m16n8k32_f32_e4m3_ue8m0(s0[hg][0], s0[hg][1], s0[hg][2], s0[hg][3], a0, a1, a2, a3, b00, b01, sfa, sfb0);
                    if (rem_h > 8) {
                        mma_m16n8k32_f32_e4m3_ue8m0(s1[hg][0], s1[hg][1], s1[hg][2], s1[hg][3], a0, a1, a2, a3, b10, b11, sfa, sfb1);
                    }
                }
            }
            #pragma unroll
            for (int hg = 0; hg < 2; ++hg) {
                if (hg == 1) __syncthreads();
                s_scores[wid][gid][tid4 * 2]         = s0[hg][0];
                s_scores[wid][gid][tid4 * 2 + 1]     = s0[hg][1];
                s_scores[wid][gid + 8][tid4 * 2]     = s0[hg][2];
                s_scores[wid][gid + 8][tid4 * 2 + 1] = s0[hg][3];
                s_scores[wid][gid][8 + tid4 * 2]         = s1[hg][0];
                s_scores[wid][gid][8 + tid4 * 2 + 1]     = s1[hg][1];
                s_scores[wid][gid + 8][8 + tid4 * 2]     = s1[hg][2];
                s_scores[wid][gid + 8][8 + tid4 * 2 + 1] = s1[hg][3];
                __syncthreads();

                const int h_sub = tid >> 4;
                const int j_sub = tid & 15;
                float dot = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) dot += s_scores[w][h_sub][j_sub];
                s_dot[hg * 16 + h_sub][j_base + j_sub] = dot * scale;
            }
            if (kh == 0) __syncthreads();
        }
        __syncthreads();

        //3. Single 32-key Online Softmax + FA3 v_scale-folded P->MXFP8 quantization (1 warp = 1 head, 4 passes!)
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int h_idx = pass * 8 + wid;
            const int j     = lane; //0..31
            const bool valid = (j < rem) && (s_valid[j] != 0u);
            const float dot  = s_dot[h_idx][j];
            const float masked = valid ? dot : -1e30f;

            float tile_max = masked;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) tile_max = fmaxf(tile_max, __shfl_xor_sync(0xFFFFFFFFu, tile_max, off));

            const float m_old = s_m[h_idx];
            const float m_new = fmaxf(m_old, tile_max);
            const float alpha = exp2f(m_old - m_new);
            const float p_val = valid ? exp2f(dot - m_new) : 0.0f;

            float p_sum = p_val;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) p_sum += __shfl_xor_sync(0xFFFFFFFFu, p_sum, off);

            //Fold v_scale[j] directly into p_val -> quantize P_tilde[h, 0..31] to MXFP8 E4M3!
            const float p_tilde = p_val * s_k_scale[j];
            float p_amax = p_tilde;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) p_amax = fmaxf(p_amax, __shfl_xor_sync(0xFFFFFFFFu, p_amax, off));
            const uint32_t psf = csa_f32_to_ue8m0(p_amax * (1.0f / 448.0f));
            const float inv_ps = __uint_as_float((254u - psf) << 23);
            const uint8_t q_p  = static_cast<uint8_t>(csa_f32x2_to_e4m3x2(p_tilde * inv_ps, 0.0f) & 0xFFu);
            s_p_f8[h_idx >> 4][h_idx & 15][j] = q_p;

            if (j == 0) {
                s_m[h_idx]     = m_new;
                s_l[h_idx]     = fmaf(s_l[h_idx], alpha, p_sum);
                s_alpha[h_idx] = alpha;
                s_p_sf[h_idx]  = static_cast<uint8_t>(psf);
            }
        }
        __syncthreads();

        //4. Compute P_tilde[32,32] x V_e4m3[32,512] via Blackwell m16n8k32 MXFP8
        //   Blackwell broadcast LDS.U8 V-load (1-cycle same-word broadcast, 0 SHFL/PRMT ALU!) + alpha==1 skip!
        {
            const float al0[2] = { s_alpha[gid],     s_alpha[16 + gid] };
            const float al1[2] = { s_alpha[gid + 8], s_alpha[16 + gid + 8] };
            const bool need_sc0 = (__any_sync(0xFFFFFFFFu, al0[0] != 1.0f || al1[0] != 1.0f) != 0);
            const bool need_sc1 = (__any_sync(0xFFFFFFFFu, al0[1] != 1.0f || al1[1] != 1.0f) != 0);
            uint32_t p0[2], p1[2], p2[2], p3[2], sfa[2];
            #pragma unroll
            for (int hg = 0; hg < 2; ++hg) {
                p0[hg]  = *reinterpret_cast<const uint32_t*>(&s_p_f8[hg][gid][tid4 * 4]);
                p1[hg]  = *reinterpret_cast<const uint32_t*>(&s_p_f8[hg][gid + 8][tid4 * 4]);
                p2[hg]  = *reinterpret_cast<const uint32_t*>(&s_p_f8[hg][gid][16 + tid4 * 4]);
                p3[hg]  = *reinterpret_cast<const uint32_t*>(&s_p_f8[hg][gid + 8][16 + tid4 * 4]);
                sfa[hg] = (tid4 == 0)
                    ? static_cast<uint32_t>(s_p_sf[hg * 16 + gid])
                    : static_cast<uint32_t>(s_p_sf[hg * 16 + gid + 8]);
            }
            const int k_row0 = tid4 * 4;
            const int k_row1 = 16 + tid4 * 4;

            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int n_col = n_start + nt * 8 + gid;
                const uint32_t b0 = static_cast<uint32_t>(s_kv_f8[k_row0 + 0][n_col])
                                  | (static_cast<uint32_t>(s_kv_f8[k_row0 + 1][n_col]) << 8)
                                  | (static_cast<uint32_t>(s_kv_f8[k_row0 + 2][n_col]) << 16)
                                  | (static_cast<uint32_t>(s_kv_f8[k_row0 + 3][n_col]) << 24);
                const uint32_t b1 = static_cast<uint32_t>(s_kv_f8[k_row1 + 0][n_col])
                                  | (static_cast<uint32_t>(s_kv_f8[k_row1 + 1][n_col]) << 8)
                                  | (static_cast<uint32_t>(s_kv_f8[k_row1 + 2][n_col]) << 16)
                                  | (static_cast<uint32_t>(s_kv_f8[k_row1 + 3][n_col]) << 24);
                if (need_sc0) {
                    o[0][nt][0] *= al0[0]; o[0][nt][1] *= al0[0];
                    o[0][nt][2] *= al1[0]; o[0][nt][3] *= al1[0];
                }
                mma_m16n8k32_f32_e4m3_ue8m0(o[0][nt][0], o[0][nt][1], o[0][nt][2], o[0][nt][3], p0[0], p1[0], p2[0], p3[0], b0, b1, sfa[0], 127u);
                if (need_sc1) {
                    o[1][nt][0] *= al0[1]; o[1][nt][1] *= al0[1];
                    o[1][nt][2] *= al1[1]; o[1][nt][3] *= al1[1];
                }
                mma_m16n8k32_f32_e4m3_ue8m0(o[1][nt][0], o[1][nt][1], o[1][nt][2], o[1][nt][3], p0[1], p1[1], p2[1], p3[1], b0, b1, sfa[1], 127u);
            }
        }
        __syncthreads();
    }

    const float fpos = static_cast<float>(pos);
    #pragma unroll
    for (int hg = 0; hg < 2; ++hg) {
        const float inv_l0 = 1.0f / s_l[hg * 16 + gid];
        const float inv_l1 = 1.0f / s_l[hg * 16 + gid + 8];
        __nv_bfloat16* out_row0 = out_bf16 + (static_cast<size_t>(m) * H_local + h_base + hg * 16 + gid) * kHeadDim;
        __nv_bfloat16* out_row1 = out_bf16 + (static_cast<size_t>(m) * H_local + h_base + hg * 16 + gid + 8) * kHeadDim;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            float r0 = o[hg][nt][0] * inv_l0;
            float r1 = o[hg][nt][1] * inv_l0;
            float r2 = o[hg][nt][2] * inv_l1;
            float r3 = o[hg][nt][3] * inv_l1;
            if (wid == 7) {
                const int rope_pair = nt * 4 + tid4;
                const float s = s_sin[rope_pair], c = s_cos[rope_pair];
                float nr0 = r0 * c + r1 * s, nr1 = -r0 * s + r1 * c;
                float nr2 = r2 * c + r3 * s, nr3 = -r2 * s + r3 * c;
                r0 = nr0; r1 = nr1; r2 = nr2; r3 = nr3;
            }
            const int col = n_start + nt * 8 + tid4 * 2;
            *reinterpret_cast<__nv_bfloat162*>(out_row0 + col) = __floats2bfloat162_rn(r0, r1);
            *reinterpret_cast<__nv_bfloat162*>(out_row1 + col) = __floats2bfloat162_rn(r2, r3);
        }
    }
}

__device__ __forceinline__ size_t csa_sf_swizzle_idx(int r, int kb, int k_blk_pad) {
    const int k_tiles = k_blk_pad >> 2;
    const int r_tile  = r >> 7;
    const int r_rem   = r & 127;
    const int k_tile  = kb >> 2;
    const int k_rem   = kb & 3;
    const int sub_r   = r_rem & 31;
    const int sub_g   = r_rem >> 5;
    return (static_cast<size_t>(r_tile) * k_tiles + k_tile) * 512 + sub_r * 16 + sub_g * 4 + k_rem;
}


__device__ __forceinline__ void csa_st_cs_u32(void* addr, uint32_t val) {
    asm volatile("st.global.cs.u32 [%0], %1;" :: "l"(addr), "r"(val) : "memory");
}

__device__ __forceinline__ void csa_st_cs_u8(void* addr, uint8_t val) {
    uint32_t v = val;
    asm volatile("st.global.cs.u8 [%0], %1;" :: "l"(addr), "r"(v) : "memory");
}


// SP4 Zero-Sdot Register-Softmax 64-Head FlashAttn (2 CTAs/SM, STACK:0, 2x4 QK + ldmatrix.x4.trans PV + Fused Q-RoPE)
// -> Direct cuBLASLt 128x4-swizzled Block-32 MXFP8 wo_a input (deletes 512 MiB/L BF16 roundtrip + 8x quant launches!)
template <bool FAST_PREQUANT>
__global__ __launch_bounds__(256, 2)
void csa2_flash_attn_sp4_mxfp8_woa_kernel(
    const __nv_bfloat16* __restrict__ q_bf16,       //[M, 64, 512]
    const __nv_bfloat16* __restrict__ win_ring,
    const int32_t* __restrict__ kv_page_table,
    const uint8_t* __restrict__ pool_ckv_q,
    const uint8_t* __restrict__ pool_ckv_sf,
    const uint8_t* __restrict__ win_f8, const uint8_t* __restrict__ win_sf,
    const uint8_t* __restrict__ ring_f8, const uint8_t* __restrict__ ring_sf,
    const uint8_t* __restrict__ comp_f8, const uint8_t* __restrict__ comp_sf,
    const int32_t* __restrict__ kv_meta,
    const int32_t* __restrict__ topk_idxs, const float* __restrict__ attn_sink,
    const int32_t* __restrict__ slot_ids, const int32_t* __restrict__ positions,
    const float* __restrict__ inv_freqs,
    uint8_t* __restrict__ woa_q_base,               //[8, M, 4096] E4M3
    uint8_t* __restrict__ woa_sf_base,              //[8, m_pad, 128] swizzled UE8M0
    int M, int m_pad, int layer_id, int num_layers, int kv_src_idx, int max_pages, int ratio, int index_topk,
    int swa_window, int swa_min_pos, int fuse_q_rope
) {
    // Co-resident 2-half grid: blockIdx.x in {0,1} (heads 0..31 & 32..63) sit on the SAME SM for 100% L2 KV hit!
    const int half_id = static_cast<int>(blockIdx.x);
    const int m       = static_cast<int>(blockIdx.y);
    if (m >= M) return;
    const int h_base = half_id * 32;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3;

    const int slot = slot_ids[m], pos = positions[m];
    constexpr float kLog2E = 1.4426950408889634f;
    const float scale = rsqrtf(static_cast<float>(kHeadDim)) * kLog2E;
    constexpr int kStrF8 = 512;

    extern __shared__ uint8_t dyn_smem[];
    uint8_t (*s_q_f8)[kStrF8]   = reinterpret_cast<uint8_t (*)[kStrF8]>(dyn_smem);                      // 16,384 B
    uint8_t (*s_kv_f8)[kStrF8]  = reinterpret_cast<uint8_t (*)[kStrF8]>(dyn_smem + 16384);              // 16,384 B
    uint8_t (*s_p_f8)[16][32]   = reinterpret_cast<uint8_t (*)[16][32]>(dyn_smem + 32768);              //  1,024 B
    float   (*s_w0)[4]          = reinterpret_cast<float   (*)[4]>(dyn_smem + 33792);                   //    512 B (max)
    float   (*s_w1)[4]          = reinterpret_cast<float   (*)[4]>(dyn_smem + 34304);                   //    512 B (sum)
    float   (*s_w2)[4]          = reinterpret_cast<float   (*)[4]>(dyn_smem + 34816);                   //    512 B (amax)
    uint8_t (*s_q_sf)[16]       = reinterpret_cast<uint8_t (*)[16]>(dyn_smem + 35328);                  //    512 B
    uint8_t* s_k_sf             = dyn_smem + 35840;                                                      //     32 B
    uint8_t* s_p_sf             = dyn_smem + 35872;                                                      //     32 B
    __shared__ float s_m[32], s_l[32], s_alpha[32];
    __shared__ float s_sin[32], s_cos[32];
    __shared__ int s_win_m_map[kSwaWin];
    __shared__ uint8_t s_valid[32];

    if (tid < 32) {
        s_m[tid] = attn_sink[h_base + tid] * kLog2E;
        s_l[tid] = 1.0f;
        csa_sincos_exact_f32(pos, __ldg(inv_freqs + tid), &s_sin[tid], &s_cos[tid]);
    }
    const bool valid_slot = (slot >= 0);
    const int win_start = min(pos, max(swa_min_pos, pos - swa_window + 1));
    const int win_len   = valid_slot ? (pos - win_start + 1) : 0;
    if (tid < win_len) {
        const int p = win_start + tid, guess = m - (pos - p);
        int found = -1;
        if (guess >= 0 && guess <= m && slot_ids[guess] == slot && positions[guess] == p) found = guess;
        else if (slot_ids[0] == slot && p < positions[0]) found = -1;
        else { for (int j = m; j >= 0; --j) if (slot_ids[j] == slot && positions[j] == p) { found = j; break; } }
        s_win_m_map[tid] = found;
    }
    __syncthreads();

    // Load Q[32, 512]: either direct cp.async MXFP8 (fuse_q_rope & 4, Q-RoPE already fused in wq_b!)
    // or BF16 (+ fused tail-64 Q-RoPE!) -> XOR-swizzled Block-32 MXFP8
    if ((fuse_q_rope & 4) != 0) {
        const uint8_t* q_f8_in = reinterpret_cast<const uint8_t*>(q_bf16);
        const uint8_t* q_sf_in = q_f8_in + static_cast<size_t>(M) * 32768u;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int idx = tid + p * 256;
            const int hr  = idx >> 5;
            const int c16 = idx & 31;
            const int swz = (c16 ^ (hr & 7)) << 4;
            uint32_t smem_dst = static_cast<uint32_t>(__cvta_generic_to_shared(&s_q_f8[hr][swz]));
            const void* g_src = q_f8_in + (static_cast<size_t>(m) * 64 + h_base + hr) * 512u + (c16 << 4);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_dst), "l"(g_src));
        }
        const int sf_hr = tid >> 3;
        const int sf_b2 = (tid & 7) << 1;
        *reinterpret_cast<uint16_t*>(&s_q_sf[sf_hr][sf_b2]) = __ldg(reinterpret_cast<const uint16_t*>(
            q_sf_in + (static_cast<size_t>(m) * 64 + h_base + sf_hr) * 16u + sf_b2));
        csa_cp_async_commit();
        csa_cp_async_wait0();
    } else {
        const int grp = tid >> 2, sub = tid & 3;
        #pragma unroll
        for (int blk = grp; blk < 512; blk += 64) {
            const int hr = blk >> 4, kb = blk & 15;
            float4 v4 = __ldg(reinterpret_cast<const float4*>(
                q_bf16 + (static_cast<size_t>(m) * 64 + h_base + hr) * kHeadDim + kb * 32 + sub * 8));
            if ((fuse_q_rope & 1) && kb >= 14) {
                __nv_bfloat162* bp = reinterpret_cast<__nv_bfloat162*>(&v4);
                const int pair_base = ((kb - 14) * 32 + sub * 8) >> 1;
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    float2 fv = __bfloat1622float2(bp[p]);
                    const float sv = s_sin[pair_base + p], cv = s_cos[pair_base + p];
                    bp[p] = __floats2bfloat162_rn(fv.x * cv - fv.y * sv, fv.x * sv + fv.y * cv);
                }
            }
            uint32_t sf;
            uint2 q8 = csa_quant_bf16x8_to_e4m3(v4, sf);
            const int c16_q = (kb << 1) + (sub >> 1);
            const int swz_q_off = ((c16_q ^ (hr & 7)) << 4) + ((sub & 1) << 3);
            *reinterpret_cast<uint2*>(&s_q_f8[hr][swz_q_off]) = q8;
            if (sub == 0) s_q_sf[hr][kb] = static_cast<uint8_t>(sf);
        }
    }
    __syncthreads();

    const int comp_avail = (valid_slot && ratio > 0 && pool_ckv_q != nullptr && topk_idxs != nullptr) ? min((pos + 1) / ratio, index_topk) : 0;
    const int total_keys = win_len + comp_avail;
    const int32_t* tk_row = (topk_idxs != nullptr) ? (topk_idxs + static_cast<size_t>(m) * index_topk) : nullptr;
    const bool use_pq_ring = FAST_PREQUANT ? true : (valid_slot && kv_meta != nullptr && kv_meta[1] != 0 && slot == kv_meta[0]);
    const bool use_pq_comp = FAST_PREQUANT ? true : (use_pq_ring && comp_f8 != nullptr && kv_meta[2] <= kMaxPreQuantComp);
    const __nv_bfloat16* slot_ring_base = (FAST_PREQUANT || !valid_slot) ? nullptr : (win_ring + ((static_cast<size_t>(slot) * num_layers + layer_id) * kSwaWin) * kHeadDim);

    float o[2][8][4];
    #pragma unroll
    for (int hg = 0; hg < 2; ++hg)
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) o[hg][nt][0] = o[hg][nt][1] = o[hg][nt][2] = o[hg][nt][3] = 0.0f;

    // 2(hg: 16 heads) x 4(kg: 8 keys) QK layout -> ZERO split-K, ZERO s_dot, 3.35x faster RegSoftmax!
    const int qk_hg  = wid >> 2;
    const int qk_kg  = wid & 3;
    const int qk_h0  = qk_hg * 16 + gid;
    const int qk_h1  = qk_h0 + 8;
    const int qk_j0  = qk_kg * 8;
    const int qk_sf_h = (tid4 == 0) ? qk_h0 : qk_h1;

    const int n_start = wid * 64, d16_lane = lane * 16;
    const uint64_t kv_el_pol = csa_l2_evict_last_policy();
    const int q_ld_r   = qk_hg * 16 + (lane & 15);
    const int q_ld_c1  = lane >> 4;
    const int q_ld_swz = q_ld_r & 7;
    const int k_ld_r   = qk_j0 + (lane & 7);
    const int k_ld_c1  = (lane >> 3) & 1;
    const int k_ld_swz = k_ld_r & 7;
    const int v_ld_swz = lane & 7;
    const int j_col    = qk_j0 + tid4 * 2;

    for (int k0 = 0; k0 < total_keys; k0 += 32) {
        const int rem = min(32, total_keys - k0);
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int j = pass * 8 + wid;
            const int swz_j = j & 7;
            const int dst_swz = (lane ^ swz_j) << 4;
            if (j < rem) {
                const int ki = k0 + j;
                if (ki < win_len) {
                    const int in_m = s_win_m_map[ki];
                    if (in_m >= 0) {
                        csa_cp_async_el_16b(&s_kv_f8[j][dst_swz], win_f8 + static_cast<size_t>(in_m) * kHeadDim + d16_lane, kv_el_pol);
                        if (lane == 0) { s_k_sf[j] = __ldg(win_sf + in_m); s_valid[j] = 1u; }
                    } else {
                        const int r_idx = (win_start + ki) & (kSwaWin - 1);
                        if constexpr (FAST_PREQUANT) {
                            csa_cp_async_el_16b(&s_kv_f8[j][dst_swz], ring_f8 + static_cast<size_t>(r_idx) * kHeadDim + d16_lane, kv_el_pol);
                            if (lane == 0) { s_k_sf[j] = __ldg(ring_sf + r_idx); s_valid[j] = 1u; }
                        } else if (use_pq_ring) {
                            csa_cp_async_el_16b(&s_kv_f8[j][dst_swz], ring_f8 + static_cast<size_t>(r_idx) * kHeadDim + d16_lane, kv_el_pol);
                            if (lane == 0) { s_k_sf[j] = __ldg(ring_sf + r_idx); s_valid[j] = 1u; }
                        } else {
                            uint8_t sf_out = 127u;
                            csa_quant_one_row_512_warp(slot_ring_base + static_cast<size_t>(r_idx) * kHeadDim, &s_kv_f8[j][0], &sf_out, lane, swz_j);
                            if (lane == 0) { s_k_sf[j] = sf_out; s_valid[j] = 1u; }
                        }
                    }
                } else {
                    const int c_idx = __ldg(tk_row + (ki - win_len));
                    if (c_idx >= 0) {
                        if constexpr (FAST_PREQUANT) {
                            csa_cp_async_el_16b(&s_kv_f8[j][dst_swz], comp_f8 + static_cast<size_t>(c_idx) * kHeadDim + d16_lane, kv_el_pol);
                            if (lane == 0) { s_k_sf[j] = __ldg(comp_sf + c_idx); s_valid[j] = 1u; }
                        } else if (use_pq_comp) {
                            csa_cp_async_el_16b(&s_kv_f8[j][dst_swz], comp_f8 + static_cast<size_t>(c_idx) * kHeadDim + d16_lane, kv_el_pol);
                            if (lane == 0) { s_k_sf[j] = __ldg(comp_sf + c_idx); s_valid[j] = 1u; }
                        } else {
                            const size_t entry = csa_paged_entry(kv_page_table, slot, kv_src_idx, max_pages, c_idx);
                            const uint32_t sf = csa_dequant_paged_comp_kv_to_f8_warp(pool_ckv_q, pool_ckv_sf, entry, &s_kv_f8[j][0], lane, swz_j);
                            if (lane == 0) { s_k_sf[j] = static_cast<uint8_t>(sf); s_valid[j] = 1u; }
                        }
                    } else {
                        *reinterpret_cast<uint4*>(&s_kv_f8[j][dst_swz]) = make_uint4(0u, 0u, 0u, 0u);
                        if (lane == 0) { s_k_sf[j] = 127u; s_valid[j] = 0u; }
                    }
                }
            } else {
                *reinterpret_cast<uint4*>(&s_kv_f8[j][dst_swz]) = make_uint4(0u, 0u, 0u, 0u);
                if (lane == 0) { s_k_sf[j] = 127u; s_valid[j] = 0u; }
            }
        }
        csa_cp_async_commit();
        csa_cp_async_wait0();
        __syncthreads();

        // 1. QK: 2(hg) x 4(kg) ZERO split-K -> direct register s0..s3!
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        if (qk_j0 < rem) {
            const uint32_t sfb = static_cast<uint32_t>(s_k_sf[qk_j0 + gid]);
            #pragma unroll
            for (int ks = 0; ks < 16; ++ks) {
                const int c16 = ks << 1;
                uint32_t a0, a1, a2, a3, b0, b1;
                csa_ldmatrix_x4(a0, a1, a2, a3, &s_q_f8[q_ld_r][((c16 + q_ld_c1) ^ q_ld_swz) << 4]);
                csa_ldmatrix_x2(b0, b1, &s_kv_f8[k_ld_r][((c16 + k_ld_c1) ^ k_ld_swz) << 4]);
                const uint32_t sfa = static_cast<uint32_t>(s_q_sf[qk_sf_h][ks]);
                mma_m16n8k32_f32_e4m3_ue8m0(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1, sfa, sfb);
            }
        }

        // 2. Register-Resident Softmax (ZERO s_dot, 2x fewer exp2f, 5x fewer shfls, 0-conflict uint16_t s_p!)
        const bool v0 = (j_col < rem) && (s_valid[j_col] != 0u);
        const bool v1 = (j_col + 1 < rem) && (s_valid[j_col + 1] != 0u);
        const float d0 = v0 ? (s0 * scale) : -1e30f;
        const float d1 = v1 ? (s1 * scale) : -1e30f;
        const float d2 = v0 ? (s2 * scale) : -1e30f;
        const float d3 = v1 ? (s3 * scale) : -1e30f;
        float mx0 = fmaxf(d0, d1), mx1 = fmaxf(d2, d3);
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 2));
        if (tid4 == 0) { s_w0[qk_h0][qk_kg] = mx0; s_w0[qk_h1][qk_kg] = mx1; }
        __syncthreads();

        const float mo0 = s_m[qk_h0], mo1 = s_m[qk_h1];
        const float tmx0 = fmaxf(fmaxf(s_w0[qk_h0][0], s_w0[qk_h0][1]), fmaxf(s_w0[qk_h0][2], s_w0[qk_h0][3]));
        const float tmx1 = fmaxf(fmaxf(s_w0[qk_h1][0], s_w0[qk_h1][1]), fmaxf(s_w0[qk_h1][2], s_w0[qk_h1][3]));
        const float mn0 = fmaxf(mo0, tmx0), mn1 = fmaxf(mo1, tmx1);
        const float pv0 = v0 ? exp2f(d0 - mn0) : 0.0f;
        const float pv1 = v1 ? exp2f(d1 - mn0) : 0.0f;
        const float pv2 = v0 ? exp2f(d2 - mn1) : 0.0f;
        const float pv3 = v1 ? exp2f(d3 - mn1) : 0.0f;

        const float ksc0 = __uint_as_float(static_cast<uint32_t>(s_k_sf[j_col])     << 23);
        const float ksc1 = __uint_as_float(static_cast<uint32_t>(s_k_sf[j_col + 1]) << 23);
        const float pt0 = pv0 * ksc0, pt1 = pv1 * ksc1;
        const float pt2 = pv2 * ksc0, pt3 = pv3 * ksc1;

        float ps0 = pv0 + pv1, ps1 = pv2 + pv3;
        float pa0 = fmaxf(pt0, pt1), pa1 = fmaxf(pt2, pt3);
        ps0 += __shfl_xor_sync(0xFFFFFFFFu, ps0, 1); ps0 += __shfl_xor_sync(0xFFFFFFFFu, ps0, 2);
        ps1 += __shfl_xor_sync(0xFFFFFFFFu, ps1, 1); ps1 += __shfl_xor_sync(0xFFFFFFFFu, ps1, 2);
        pa0 = fmaxf(pa0, __shfl_xor_sync(0xFFFFFFFFu, pa0, 1)); pa0 = fmaxf(pa0, __shfl_xor_sync(0xFFFFFFFFu, pa0, 2));
        pa1 = fmaxf(pa1, __shfl_xor_sync(0xFFFFFFFFu, pa1, 1)); pa1 = fmaxf(pa1, __shfl_xor_sync(0xFFFFFFFFu, pa1, 2));
        if (tid4 == 0) {
            s_w1[qk_h0][qk_kg] = ps0; s_w1[qk_h1][qk_kg] = ps1;
            s_w2[qk_h0][qk_kg] = pa0; s_w2[qk_h1][qk_kg] = pa1;
        }
        __syncthreads();

        const float am0 = fmaxf(fmaxf(s_w2[qk_h0][0], s_w2[qk_h0][1]), fmaxf(s_w2[qk_h0][2], s_w2[qk_h0][3]));
        const float am1 = fmaxf(fmaxf(s_w2[qk_h1][0], s_w2[qk_h1][1]), fmaxf(s_w2[qk_h1][2], s_w2[qk_h1][3]));
        const uint32_t psf0 = csa_f32_to_ue8m0(am0 * (1.0f / 448.0f));
        const uint32_t psf1 = csa_f32_to_ue8m0(am1 * (1.0f / 448.0f));
        const float ips0 = __uint_as_float((254u - psf0) << 23);
        const float ips1 = __uint_as_float((254u - psf1) << 23);
        *reinterpret_cast<uint16_t*>(&s_p_f8[qk_hg][gid][j_col])     = csa_f32x2_to_e4m3x2(pt0 * ips0, pt1 * ips0);
        *reinterpret_cast<uint16_t*>(&s_p_f8[qk_hg][gid + 8][j_col]) = csa_f32x2_to_e4m3x2(pt2 * ips1, pt3 * ips1);
        if (qk_kg == 0 && tid4 == 0) {
            const float sum0 = (s_w1[qk_h0][0] + s_w1[qk_h0][1]) + (s_w1[qk_h0][2] + s_w1[qk_h0][3]);
            const float sum1 = (s_w1[qk_h1][0] + s_w1[qk_h1][1]) + (s_w1[qk_h1][2] + s_w1[qk_h1][3]);
            const float al0  = (mn0 > mo0) ? exp2f(mo0 - mn0) : 1.0f;
            const float al1  = (mn1 > mo1) ? exp2f(mo1 - mn1) : 1.0f;
            s_m[qk_h0] = mn0; s_l[qk_h0] = fmaf(s_l[qk_h0], al0, sum0); s_alpha[qk_h0] = al0; s_p_sf[qk_h0] = static_cast<uint8_t>(psf0);
            s_m[qk_h1] = mn1; s_l[qk_h1] = fmaf(s_l[qk_h1], al1, sum1); s_alpha[qk_h1] = al1; s_p_sf[qk_h1] = static_cast<uint8_t>(psf1);
        }
        __syncthreads();

        // 3. PV: Zero-Shuffle ldmatrix.x4.trans!
        {
            const float al0[2] = { s_alpha[gid], s_alpha[16 + gid] };
            const float al1[2] = { s_alpha[gid + 8], s_alpha[16 + gid + 8] };
            const bool need_sc0 = (__any_sync(0xFFFFFFFFu, al0[0] != 1.0f || al1[0] != 1.0f) != 0);
            const bool need_sc1 = (__any_sync(0xFFFFFFFFu, al0[1] != 1.0f || al1[1] != 1.0f) != 0);
            uint32_t p0[2], p1[2], p2[2], p3[2], sfa[2];
            #pragma unroll
            for (int hg = 0; hg < 2; ++hg) {
                const uint16_t* pr0 = reinterpret_cast<const uint16_t*>(&s_p_f8[hg][gid][0]);
                const uint16_t* pr1 = reinterpret_cast<const uint16_t*>(&s_p_f8[hg][gid + 8][0]);
                p0[hg] = static_cast<uint32_t>(pr0[tid4])     | (static_cast<uint32_t>(pr0[4 + tid4])  << 16);
                p1[hg] = static_cast<uint32_t>(pr1[tid4])     | (static_cast<uint32_t>(pr1[4 + tid4])  << 16);
                p2[hg] = static_cast<uint32_t>(pr0[8 + tid4]) | (static_cast<uint32_t>(pr0[12 + tid4]) << 16);
                p3[hg] = static_cast<uint32_t>(pr1[8 + tid4]) | (static_cast<uint32_t>(pr1[12 + tid4]) << 16);
                sfa[hg] = (tid4 == 0) ? static_cast<uint32_t>(s_p_sf[hg*16+gid]) : static_cast<uint32_t>(s_p_sf[hg*16+gid+8]);
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int ne = ni << 1, no = ne + 1;
                const int c16 = (wid << 2) + ni;
                uint32_t m0, m1, m2, m3;
                csa_ldmatrix_x4_trans(m0, m1, m2, m3, &s_kv_f8[lane][(c16 ^ v_ld_swz) << 4]);
                const uint32_t be0 = __byte_perm(m0, m1, 0x6420u);
                const uint32_t be1 = __byte_perm(m2, m3, 0x6420u);
                const uint32_t bo0 = __byte_perm(m0, m1, 0x7531u);
                const uint32_t bo1 = __byte_perm(m2, m3, 0x7531u);
                if (need_sc0) {
                    o[0][ne][0]*=al0[0]; o[0][ne][1]*=al0[0]; o[0][ne][2]*=al1[0]; o[0][ne][3]*=al1[0];
                    o[0][no][0]*=al0[0]; o[0][no][1]*=al0[0]; o[0][no][2]*=al1[0]; o[0][no][3]*=al1[0];
                }
                mma_m16n8k32_f32_e4m3_ue8m0(o[0][ne][0],o[0][ne][1],o[0][ne][2],o[0][ne][3],p0[0],p1[0],p2[0],p3[0],be0,be1,sfa[0],127u);
                mma_m16n8k32_f32_e4m3_ue8m0(o[0][no][0],o[0][no][1],o[0][no][2],o[0][no][3],p0[0],p1[0],p2[0],p3[0],bo0,bo1,sfa[0],127u);
                if (need_sc1) {
                    o[1][ne][0]*=al0[1]; o[1][ne][1]*=al0[1]; o[1][ne][2]*=al1[1]; o[1][ne][3]*=al1[1];
                    o[1][no][0]*=al0[1]; o[1][no][1]*=al0[1]; o[1][no][2]*=al1[1]; o[1][no][3]*=al1[1];
                }
                mma_m16n8k32_f32_e4m3_ue8m0(o[1][ne][0],o[1][ne][1],o[1][ne][2],o[1][ne][3],p0[1],p1[1],p2[1],p3[1],be0,be1,sfa[1],127u);
                mma_m16n8k32_f32_e4m3_ue8m0(o[1][no][0],o[1][no][1],o[1][no][2],o[1][no][3],p0[1],p1[1],p2[1],p3[1],bo0,bo1,sfa[1],127u);
            }
        }
        __syncthreads();
    }

    // FUSED EPILOGUE: De-interleave + Tail-64 Inverse RoPE -> Bank-Conflict-Free Padded BF16 -> Direct 128x4 MXFP8!
    // 32 x 520 BF16 = 33,280 B <= 35,904 B dyn_smem (+16B row padding removes 8-way SMEM bank conflicts!)
    __nv_bfloat16 (*s_out)[520] = reinterpret_cast<__nv_bfloat16 (*)[520]>(dyn_smem);
    #pragma unroll
    for (int hg = 0; hg < 2; ++hg) {
        const float inv_l0 = __frcp_rn(s_l[hg*16+gid]), inv_l1 = __frcp_rn(s_l[hg*16+gid+8]);
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int ne = ni << 1, no = ne + 1;
            float e0 = o[hg][ne][0]*inv_l0, o0 = o[hg][no][0]*inv_l0;
            float e1 = o[hg][ne][1]*inv_l0, o1 = o[hg][no][1]*inv_l0;
            float e2 = o[hg][ne][2]*inv_l1, o2 = o[hg][no][2]*inv_l1;
            float e3 = o[hg][ne][3]*inv_l1, o3 = o[hg][no][3]*inv_l1;
            if (wid == 7) {
                const int rp0 = ni * 8 + tid4 * 2;
                const int rp1 = rp0 + 1;
                const float sv0 = s_sin[rp0], cv0 = s_cos[rp0];
                const float sv1 = s_sin[rp1], cv1 = s_cos[rp1];
                float te0 = e0*cv0 + o0*sv0, to0 = -e0*sv0 + o0*cv0;
                float te1 = e1*cv1 + o1*sv1, to1 = -e1*sv1 + o1*cv1;
                float te2 = e2*cv0 + o2*sv0, to2 = -e2*sv0 + o2*cv0;
                float te3 = e3*cv1 + o3*sv1, to3 = -e3*sv1 + o3*cv1;
                e0=te0; o0=to0; e1=te1; o1=to1; e2=te2; o2=to2; e3=te3; o3=to3;
            }
            const int col0 = n_start + ni * 16 + tid4 * 4;
            *reinterpret_cast<__nv_bfloat162*>(&s_out[hg*16+gid][col0])       = __floats2bfloat162_rn(e0, o0);
            *reinterpret_cast<__nv_bfloat162*>(&s_out[hg*16+gid][col0 + 2])   = __floats2bfloat162_rn(e1, o1);
            *reinterpret_cast<__nv_bfloat162*>(&s_out[hg*16+gid+8][col0])     = __floats2bfloat162_rn(e2, o2);
            *reinterpret_cast<__nv_bfloat162*>(&s_out[hg*16+gid+8][col0 + 2]) = __floats2bfloat162_rn(e3, o3);
        }
    }
    __syncthreads();

    // 32 heads x 512 dims = 512 blocks of 32 elements -> 4 groups of 8 heads (K_g=4096, k_blk_pad=128)!
    // 256 threads = 64 groups of 4 threads (8 elements/thread = 1x 8B st.global.cs.v2.u32 store!).
    const size_t q_g_stride  = static_cast<size_t>(M) * 4096;
    const size_t sf_g_stride = static_cast<size_t>(m_pad) * 128;
    const int grp = tid >> 2;
    const int sub = tid & 3;
    #pragma unroll
    for (int blk = grp; blk < 512; blk += 64) {
        const int hr = blk >> 4;           // 0..31 within this half
        const int kb_h = blk & 15;         // 0..15 within head (512/32)
        const int g = half_id * 4 + (hr >> 3); // 0..7 global o_group!
        const int h_in_g = hr & 7;         // 0..7 head within group
        const int kb_g = (h_in_g << 4) + kb_h; // 0..127 block-32 within K_g=4096!
        const int col_g = (kb_g << 5) + (sub << 3);
        const float4 v4 = *reinterpret_cast<const float4*>(&s_out[hr][(kb_h << 5) + (sub << 3)]);
        uint32_t sf;
        uint2 q8 = csa_quant_bf16x8_to_e4m3(v4, sf);
        uint8_t* dst_q = woa_q_base + static_cast<size_t>(g) * q_g_stride + static_cast<size_t>(m) * 4096 + col_g;
        asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};" :: "l"(dst_q), "r"(q8.x), "r"(q8.y) : "memory");
        if (sub == 0) {
            csa_st_cs_u8(&woa_sf_base[static_cast<size_t>(g) * sf_g_stride + csa_sf_swizzle_idx(m, kb_g, 128)], static_cast<uint8_t>(sf));
        }
    }
}

// 1-CTA 64-Head 512-Thread 2-Stage Double-Buffered FlashAttn + Direct MXFP8 Q + Swizzled MXFP8 wo_a Epilogue!
// Halves DRAM K/V gather traffic at >= 64K context (comp_f8 > 24 MiB L2) and hides 100% of KV latency behind QK+PV!
__device__ __forceinline__ float csa_fast_ex2(float x) {
    float r;
    asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

// 1-CTA 64-Head 512-Thread 64-Key 2xQ-Reuse CSA2 FlashAttn (74,240 B dyn SMEM -> 1 CTA/SM, -28.4 ms/chunk!)
// Halves s_q_f8 ldmatrix.x4 loads, halves barriers (100 -> 50), halves o*=al rescalings, uses ex2.approx.ftz.f32!
// 3x32-Key Ring-Buffered 64-Head 2xQ-Reuse CSA2 + 16B st.cs.v4 Epilogue (REG:117 STACK:0 LOCAL:0)!
__device__ __forceinline__ void csa2_issue_32_keys_ring(
    uint8_t (*s_kv)[32][512], uint8_t (*s_k_sf)[32], uint8_t (*s_valid)[32],
    int slot_idx, int k0, int total_keys, int win_len, int win_start,
    const int* s_win_m_map, const int32_t* tk_row,
    const uint8_t* win_f8, const uint8_t* win_sf,
    const uint8_t* ring_f8, const uint8_t* ring_sf,
    const uint8_t* comp_f8, const uint8_t* comp_sf,
    int wid, int lane, int d16_lane, uint64_t kv_el_pol
) {
    const int rem = min(32, total_keys - k0);
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int j = pass * 16 + wid;
        const int dst_swz = (lane ^ (j & 7)) << 4;
        if (j < rem) {
            const int ki = k0 + j;
            if (ki < win_len) {
                const int in_m = s_win_m_map[ki];
                if (in_m >= 0) {
                    csa_cp_async_el_16b(&s_kv[slot_idx][j][dst_swz], win_f8 + static_cast<size_t>(in_m) * kHeadDim + d16_lane, kv_el_pol);
                    if (lane == 0) { s_k_sf[slot_idx][j] = __ldg(win_sf + in_m); s_valid[slot_idx][j] = 1u; }
                } else {
                    const int r_idx = (win_start + ki) & (kSwaWin - 1);
                    csa_cp_async_el_16b(&s_kv[slot_idx][j][dst_swz], ring_f8 + static_cast<size_t>(r_idx) * kHeadDim + d16_lane, kv_el_pol);
                    if (lane == 0) { s_k_sf[slot_idx][j] = __ldg(ring_sf + r_idx); s_valid[slot_idx][j] = 1u; }
                }
            } else {
                const int c_idx = __ldg(tk_row + (ki - win_len));
                if (c_idx >= 0) {
                    csa_cp_async_el_16b(&s_kv[slot_idx][j][dst_swz], comp_f8 + static_cast<size_t>(c_idx) * kHeadDim + d16_lane, kv_el_pol);
                    if (lane == 0) { s_k_sf[slot_idx][j] = __ldg(comp_sf + c_idx); s_valid[slot_idx][j] = 1u; }
                } else {
                    *reinterpret_cast<uint4*>(&s_kv[slot_idx][j][dst_swz]) = make_uint4(0u, 0u, 0u, 0u);
                    if (lane == 0) { s_k_sf[slot_idx][j] = 127u; s_valid[slot_idx][j] = 0u; }
                }
            }
        } else {
            *reinterpret_cast<uint4*>(&s_kv[slot_idx][j][dst_swz]) = make_uint4(0u, 0u, 0u, 0u);
            if (lane == 0) { s_k_sf[slot_idx][j] = 127u; s_valid[slot_idx][j] = 0u; }
        }
    }
    csa_cp_async_commit();
}

__global__ __launch_bounds__(512, 1)
void csa2_flash_attn_sp4_64h_db_mxfp8_woa_kernel(
    const uint8_t* __restrict__ q_f8_in,            // [M, 64, 512] E4M3 (pre-RoPE'd by wq_b!)
    const uint8_t* __restrict__ win_f8, const uint8_t* __restrict__ win_sf,
    const uint8_t* __restrict__ ring_f8, const uint8_t* __restrict__ ring_sf,
    const uint8_t* __restrict__ comp_f8, const uint8_t* __restrict__ comp_sf,
    const int32_t* __restrict__ topk_idxs, const float* __restrict__ attn_sink,
    const int32_t* __restrict__ slot_ids, const int32_t* __restrict__ positions,
    const float* __restrict__ inv_freqs,
    uint8_t* __restrict__ woa_q_base,               // [8, M, 4096] E4M3
    uint8_t* __restrict__ woa_sf_base,              // [8, m_pad, 128] swizzled UE8M0
    int M, int m_pad, int ratio, int index_topk, int swa_window, int swa_min_pos
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3;

    const int slot = slot_ids[m], pos = positions[m];
    constexpr float kLog2E = 1.4426950408889634f;
    const float scale = rsqrtf(static_cast<float>(kHeadDim)) * kLog2E;

    extern __shared__ uint8_t dyn_smem[];
    // 32,768 (Q) + 49,152 (3x32 KV ring) + 4,096 (P) + 3,072 (w0..2) + 1,024 (q_sf) + 320 (meta) = 90,432 B
    uint8_t (*s_q_f8)[512]      = reinterpret_cast<uint8_t (*)[512]>(dyn_smem);
    uint8_t (*s_kv_f8)[32][512] = reinterpret_cast<uint8_t (*)[32][512]>(dyn_smem + 32768);
    uint8_t (*s_p_f8)[16][64]   = reinterpret_cast<uint8_t (*)[16][64]>(dyn_smem + 81920);
    float   (*s_w0)[4]          = reinterpret_cast<float   (*)[4]>(dyn_smem + 86016);
    float   (*s_w1)[4]          = reinterpret_cast<float   (*)[4]>(dyn_smem + 87040);
    float   (*s_w2)[4]          = reinterpret_cast<float   (*)[4]>(dyn_smem + 88064);
    uint8_t (*s_q_sf)[16]       = reinterpret_cast<uint8_t (*)[16]>(dyn_smem + 89088);
    uint8_t (*s_k_sf)[32]       = reinterpret_cast<uint8_t (*)[32]>(dyn_smem + 90112);
    uint8_t (*s_valid)[32]      = reinterpret_cast<uint8_t (*)[32]>(dyn_smem + 90208);
    uint8_t (*s_p_sf)[2]        = reinterpret_cast<uint8_t (*)[2]>(dyn_smem + 90304);
    __shared__ float s_m[64], s_l[64], s_alpha[64];
    __shared__ float s_sin[32], s_cos[32];
    __shared__ int s_win_m_map[kSwaWin];

    if (tid < 64) {
        s_m[tid] = attn_sink[tid] * kLog2E;
        s_l[tid] = 1.0f;
    }
    if (tid < 32) {
        csa_sincos_exact_f32(pos, __ldg(inv_freqs + tid), &s_sin[tid], &s_cos[tid]);
    }
    const bool valid_slot = (slot >= 0);
    const int win_start = min(pos, max(swa_min_pos, pos - swa_window + 1));
    const int win_len   = valid_slot ? (pos - win_start + 1) : 0;
    if (tid < win_len) {
        const int p = win_start + tid, guess = m - (pos - p);
        int found = -1;
        if (guess >= 0 && guess <= m && slot_ids[guess] == slot && positions[guess] == p) found = guess;
        else if (slot_ids[0] == slot && p < positions[0]) found = -1;
        else { for (int j = m; j >= 0; --j) if (slot_ids[j] == slot && positions[j] == p) { found = j; break; } }
        s_win_m_map[tid] = found;
    }

    const uint8_t* q_sf_in = q_f8_in + static_cast<size_t>(M) * 32768u;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int idx = tid + p * 512, hr = idx >> 5, c16 = idx & 31, swz = (c16 ^ (hr & 7)) << 4;
        uint32_t smem_dst = static_cast<uint32_t>(__cvta_generic_to_shared(&s_q_f8[hr][swz]));
        const void* g_src = q_f8_in + (static_cast<size_t>(m) * 64 + hr) * 512u + (c16 << 4);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_dst), "l"(g_src));
    }
    const int sf_hr = tid >> 3, sf_b2 = (tid & 7) << 1;
    *reinterpret_cast<uint16_t*>(&s_q_sf[sf_hr][sf_b2]) = __ldg(reinterpret_cast<const uint16_t*>(
        q_sf_in + (static_cast<size_t>(m) * 64 + sf_hr) * 16u + sf_b2));
    csa_cp_async_commit();

    const int comp_avail = (ratio > 0 && comp_f8 != nullptr && topk_idxs != nullptr) ? min((pos + 1) / ratio, index_topk) : 0;
    const int total_keys = win_len + comp_avail;
    const int32_t* tk_row = (topk_idxs != nullptr) ? (topk_idxs + static_cast<size_t>(m) * index_topk) : nullptr;
    const uint64_t kv_el_pol = csa_l2_evict_last_policy();
    const int d16_lane = lane * 16;

    __syncthreads();
    if (total_keys > 0)  csa2_issue_32_keys_ring(s_kv_f8, s_k_sf, s_valid, 0, 0,  total_keys, win_len, win_start, s_win_m_map, tk_row, win_f8, win_sf, ring_f8, ring_sf, comp_f8, comp_sf, wid, lane, d16_lane, kv_el_pol);
    if (total_keys > 32) csa2_issue_32_keys_ring(s_kv_f8, s_k_sf, s_valid, 1, 32, total_keys, win_len, win_start, s_win_m_map, tk_row, win_f8, win_sf, ring_f8, ring_sf, comp_f8, comp_sf, wid, lane, d16_lane, kv_el_pol);

    float o[2][8][4];
    #pragma unroll
    for (int hg = 0; hg < 2; ++hg)
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) { o[hg][nt][0] = 0.0f; o[hg][nt][1] = 0.0f; o[hg][nt][2] = 0.0f; o[hg][nt][3] = 0.0f; }

    const int qk_hg = wid >> 2, qk_kg = wid & 3;
    const int qk_half = qk_kg >> 1;
    const int qk_j_in32 = (qk_kg & 1) * 16;
    const int qk_j0 = qk_kg * 16;
    const int qk_h0 = qk_hg * 16 + gid, qk_h1 = qk_h0 + 8;
    const int qk_sf_h = (tid4 == 0) ? qk_h0 : qk_h1;
    const int q_ld_r = qk_hg * 16 + (lane & 15), q_ld_c1 = lane >> 4, q_ld_swz = q_ld_r & 7;
    const int k_ld_r0 = qk_j_in32 + (lane & 7) + ((lane >> 4) << 3), k_ld_c1 = (lane >> 3) & 1, k_ld_swz = k_ld_r0 & 7;
    const int v_ld_swz = lane & 7;
    const int j_col0 = qk_j0 + tid4 * 2, j_col1 = j_col0 + 8;
    const int j_in32_0 = qk_j_in32 + tid4 * 2, j_in32_1 = j_in32_0 + 8;
    const int pv_half = wid >> 3, pv_d = wid & 7, pv_hb = pv_half * 32;

    int sl0 = 0, sl1 = 1, sl_pf = 2;
    for (int k0 = 0; k0 < total_keys; k0 += 64) {
        const int rem = min(64, total_keys - k0);
        const bool has_next0 = (k0 + 64 < total_keys);
        const bool has_next1 = (k0 + 96 < total_keys);

        if (has_next0) {
            csa2_issue_32_keys_ring(s_kv_f8, s_k_sf, s_valid, sl_pf, k0 + 64, total_keys, win_len, win_start, s_win_m_map, tk_row, win_f8, win_sf, ring_f8, ring_sf, comp_f8, comp_sf, wid, lane, d16_lane, kv_el_pol);
            csa_cp_async_wait1();
        } else {
            csa_cp_async_wait0();
        }
        __syncthreads();

        const int my_sl = (qk_half == 0) ? sl0 : sl1;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        if (qk_j0 < rem) {
            const uint32_t sfb0 = static_cast<uint32_t>(s_k_sf[my_sl][qk_j_in32 + gid]);
            const uint32_t sfb1 = static_cast<uint32_t>(s_k_sf[my_sl][qk_j_in32 + 8 + gid]);
            #pragma unroll
            for (int ks = 0; ks < 16; ++ks) {
                const int c16 = ks << 1;
                uint32_t a0, a1, a2, a3, b00, b01, b10, b11;
                csa_ldmatrix_x4(a0, a1, a2, a3, &s_q_f8[q_ld_r][((c16 + q_ld_c1) ^ q_ld_swz) << 4]);
                csa_ldmatrix_x4(b00, b01, b10, b11, &s_kv_f8[my_sl][k_ld_r0][((c16 + k_ld_c1) ^ k_ld_swz) << 4]);
                const uint32_t sfa = static_cast<uint32_t>(s_q_sf[qk_sf_h][ks]);
                mma_m16n8k32_f32_e4m3_ue8m0(s0, s1, s2, s3, a0, a1, a2, a3, b00, b01, sfa, sfb0);
                mma_m16n8k32_f32_e4m3_ue8m0(t0, t1, t2, t3, a0, a1, a2, a3, b10, b11, sfa, sfb1);
            }
        }

        const bool v0 = (j_col0 < rem)     && (s_valid[my_sl][j_in32_0]     != 0u);
        const bool v1 = (j_col0 + 1 < rem) && (s_valid[my_sl][j_in32_0 + 1] != 0u);
        const bool v2 = (j_col1 < rem)     && (s_valid[my_sl][j_in32_1]     != 0u);
        const bool v3 = (j_col1 + 1 < rem) && (s_valid[my_sl][j_in32_1 + 1] != 0u);
        const float d0 = v0 ? (s0 * scale) : -1e30f;
        const float d1 = v1 ? (s1 * scale) : -1e30f;
        const float d2 = v0 ? (s2 * scale) : -1e30f;
        const float d3 = v1 ? (s3 * scale) : -1e30f;
        const float e0 = v2 ? (t0 * scale) : -1e30f;
        const float e1 = v3 ? (t1 * scale) : -1e30f;
        const float e2 = v2 ? (t2 * scale) : -1e30f;
        const float e3 = v3 ? (t3 * scale) : -1e30f;
        float mx0 = fmaxf(fmaxf(d0, d1), fmaxf(e0, e1));
        float mx1 = fmaxf(fmaxf(d2, d3), fmaxf(e2, e3));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 2));
        if (tid4 == 0) { s_w0[qk_h0][qk_kg] = mx0; s_w0[qk_h1][qk_kg] = mx1; }
        __syncthreads();

        const float mo0 = s_m[qk_h0], mo1 = s_m[qk_h1];
        const float tmx0 = fmaxf(fmaxf(s_w0[qk_h0][0], s_w0[qk_h0][1]), fmaxf(s_w0[qk_h0][2], s_w0[qk_h0][3]));
        const float tmx1 = fmaxf(fmaxf(s_w0[qk_h1][0], s_w0[qk_h1][1]), fmaxf(s_w0[qk_h1][2], s_w0[qk_h1][3]));
        const float mn0 = fmaxf(mo0, tmx0), mn1 = fmaxf(mo1, tmx1);
        const float pv0 = v0 ? csa_fast_ex2(d0 - mn0) : 0.0f;
        const float pv1 = v1 ? csa_fast_ex2(d1 - mn0) : 0.0f;
        const float pv2 = v0 ? csa_fast_ex2(d2 - mn1) : 0.0f;
        const float pv3 = v1 ? csa_fast_ex2(d3 - mn1) : 0.0f;
        const float qv0 = v2 ? csa_fast_ex2(e0 - mn0) : 0.0f;
        const float qv1 = v3 ? csa_fast_ex2(e1 - mn0) : 0.0f;
        const float qv2 = v2 ? csa_fast_ex2(e2 - mn1) : 0.0f;
        const float qv3 = v3 ? csa_fast_ex2(e3 - mn1) : 0.0f;

        const float ksc0 = __uint_as_float(static_cast<uint32_t>(s_k_sf[my_sl][j_in32_0])     << 23);
        const float ksc1 = __uint_as_float(static_cast<uint32_t>(s_k_sf[my_sl][j_in32_0 + 1]) << 23);
        const float ksc2 = __uint_as_float(static_cast<uint32_t>(s_k_sf[my_sl][j_in32_1])     << 23);
        const float ksc3 = __uint_as_float(static_cast<uint32_t>(s_k_sf[my_sl][j_in32_1 + 1]) << 23);
        const float pt0 = pv0 * ksc0, pt1 = pv1 * ksc1, pt2 = pv2 * ksc0, pt3 = pv3 * ksc1;
        const float qt0 = qv0 * ksc2, qt1 = qv1 * ksc3, qt2 = qv2 * ksc2, qt3 = qv3 * ksc3;

        float ps0 = (pv0 + pv1) + (qv0 + qv1);
        float ps1 = (pv2 + pv3) + (qv2 + qv3);
        float pa0 = fmaxf(fmaxf(pt0, pt1), fmaxf(qt0, qt1));
        float pa1 = fmaxf(fmaxf(pt2, pt3), fmaxf(qt2, qt3));
        ps0 += __shfl_xor_sync(0xFFFFFFFFu, ps0, 1); ps0 += __shfl_xor_sync(0xFFFFFFFFu, ps0, 2);
        ps1 += __shfl_xor_sync(0xFFFFFFFFu, ps1, 1); ps1 += __shfl_xor_sync(0xFFFFFFFFu, ps1, 2);
        pa0 = fmaxf(pa0, __shfl_xor_sync(0xFFFFFFFFu, pa0, 1)); pa0 = fmaxf(pa0, __shfl_xor_sync(0xFFFFFFFFu, pa0, 2));
        pa1 = fmaxf(pa1, __shfl_xor_sync(0xFFFFFFFFu, pa1, 1)); pa1 = fmaxf(pa1, __shfl_xor_sync(0xFFFFFFFFu, pa1, 2));
        if (tid4 == 0) {
            s_w1[qk_h0][qk_kg] = ps0; s_w1[qk_h1][qk_kg] = ps1;
            s_w2[qk_h0][qk_kg] = pa0; s_w2[qk_h1][qk_kg] = pa1;
        }
        __syncthreads();

        const int kh = qk_kg >> 1;
        const float am0 = fmaxf(s_w2[qk_h0][kh * 2], s_w2[qk_h0][kh * 2 + 1]);
        const float am1 = fmaxf(s_w2[qk_h1][kh * 2], s_w2[qk_h1][kh * 2 + 1]);
        const uint32_t psf0 = csa_f32_to_ue8m0(am0 * (1.0f / 448.0f));
        const uint32_t psf1 = csa_f32_to_ue8m0(am1 * (1.0f / 448.0f));
        const float ips0 = __uint_as_float((254u - psf0) << 23);
        const float ips1 = __uint_as_float((254u - psf1) << 23);
        *reinterpret_cast<uint16_t*>(&s_p_f8[qk_hg][gid][j_col0])     = csa_f32x2_to_e4m3x2(pt0 * ips0, pt1 * ips0);
        *reinterpret_cast<uint16_t*>(&s_p_f8[qk_hg][gid][j_col1])     = csa_f32x2_to_e4m3x2(qt0 * ips0, qt1 * ips0);
        *reinterpret_cast<uint16_t*>(&s_p_f8[qk_hg][gid + 8][j_col0]) = csa_f32x2_to_e4m3x2(pt2 * ips1, pt3 * ips1);
        *reinterpret_cast<uint16_t*>(&s_p_f8[qk_hg][gid + 8][j_col1]) = csa_f32x2_to_e4m3x2(qt2 * ips1, qt3 * ips1);
        if ((qk_kg & 1) == 0 && tid4 == 0) {
            s_p_sf[qk_h0][kh] = static_cast<uint8_t>(psf0);
            s_p_sf[qk_h1][kh] = static_cast<uint8_t>(psf1);
        }
        if (qk_kg == 0 && tid4 == 0) {
            const float sum0 = (s_w1[qk_h0][0] + s_w1[qk_h0][1]) + (s_w1[qk_h0][2] + s_w1[qk_h0][3]);
            const float sum1 = (s_w1[qk_h1][0] + s_w1[qk_h1][1]) + (s_w1[qk_h1][2] + s_w1[qk_h1][3]);
            const float al0  = (mn0 > mo0) ? csa_fast_ex2(mo0 - mn0) : 1.0f;
            const float al1  = (mn1 > mo1) ? csa_fast_ex2(mo1 - mn1) : 1.0f;
            s_m[qk_h0] = mn0; s_l[qk_h0] = fmaf(s_l[qk_h0], al0, sum0); s_alpha[qk_h0] = al0;
            s_m[qk_h1] = mn1; s_l[qk_h1] = fmaf(s_l[qk_h1], al1, sum1); s_alpha[qk_h1] = al1;
        }
        __syncthreads();

        {
            const float al0[2] = { s_alpha[pv_hb + gid], s_alpha[pv_hb + 16 + gid] };
            const float al1[2] = { s_alpha[pv_hb + gid + 8], s_alpha[pv_hb + 16 + gid + 8] };
            const bool need_sc0 = (__any_sync(0xFFFFFFFFu, al0[0] != 1.0f || al1[0] != 1.0f) != 0);
            const bool need_sc1 = (__any_sync(0xFFFFFFFFu, al0[1] != 1.0f || al1[1] != 1.0f) != 0);
            if (need_sc0) {
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    o[0][nt][0] *= al0[0]; o[0][nt][1] *= al0[0];
                    o[0][nt][2] *= al1[0]; o[0][nt][3] *= al1[0];
                }
            }
            if (need_sc1) {
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    o[1][nt][0] *= al0[1]; o[1][nt][1] *= al0[1];
                    o[1][nt][2] *= al1[1]; o[1][nt][3] *= al1[1];
                }
            }
            const int n_kh = (rem > 32) ? 2 : 1;
            #pragma unroll
            for (int kh2 = 0; kh2 < 2; ++kh2) {
                if (kh2 >= n_kh) break;
                const int pv_sl = (kh2 == 0) ? sl0 : sl1;
                uint32_t p0[2], p1[2], p2[2], p3[2], sfa[2];
                #pragma unroll
                for (int hg = 0; hg < 2; ++hg) {
                    const uint16_t* pr0 = reinterpret_cast<const uint16_t*>(&s_p_f8[pv_half * 2 + hg][gid][kh2 * 32]);
                    const uint16_t* pr1 = reinterpret_cast<const uint16_t*>(&s_p_f8[pv_half * 2 + hg][gid + 8][kh2 * 32]);
                    p0[hg] = static_cast<uint32_t>(pr0[tid4])     | (static_cast<uint32_t>(pr0[4 + tid4])  << 16);
                    p1[hg] = static_cast<uint32_t>(pr1[tid4])     | (static_cast<uint32_t>(pr1[4 + tid4])  << 16);
                    p2[hg] = static_cast<uint32_t>(pr0[8 + tid4]) | (static_cast<uint32_t>(pr0[12 + tid4]) << 16);
                    p3[hg] = static_cast<uint32_t>(pr1[8 + tid4]) | (static_cast<uint32_t>(pr1[12 + tid4]) << 16);
                    sfa[hg] = (tid4 == 0) ? static_cast<uint32_t>(s_p_sf[pv_hb + hg * 16 + gid][kh2])
                                          : static_cast<uint32_t>(s_p_sf[pv_hb + hg * 16 + gid + 8][kh2]);
                }
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int ne = ni << 1, no = ne + 1;
                    const int c16 = (pv_d << 2) + ni;
                    uint32_t m0, m1, m2, m3;
                    csa_ldmatrix_x4_trans(m0, m1, m2, m3, &s_kv_f8[pv_sl][lane][(c16 ^ v_ld_swz) << 4]);
                    const uint32_t be0 = __byte_perm(m0, m1, 0x6420u);
                    const uint32_t be1 = __byte_perm(m2, m3, 0x6420u);
                    const uint32_t bo0 = __byte_perm(m0, m1, 0x7531u);
                    const uint32_t bo1 = __byte_perm(m2, m3, 0x7531u);
                    mma_m16n8k32_f32_e4m3_ue8m0(o[0][ne][0],o[0][ne][1],o[0][ne][2],o[0][ne][3],p0[0],p1[0],p2[0],p3[0],be0,be1,sfa[0],127u);
                    mma_m16n8k32_f32_e4m3_ue8m0(o[0][no][0],o[0][no][1],o[0][no][2],o[0][no][3],p0[0],p1[0],p2[0],p3[0],bo0,bo1,sfa[0],127u);
                    mma_m16n8k32_f32_e4m3_ue8m0(o[1][ne][0],o[1][ne][1],o[1][ne][2],o[1][ne][3],p0[1],p1[1],p2[1],p3[1],be0,be1,sfa[1],127u);
                    mma_m16n8k32_f32_e4m3_ue8m0(o[1][no][0],o[1][no][1],o[1][no][2],o[1][no][3],p0[1],p1[1],p2[1],p3[1],bo0,bo1,sfa[1],127u);
                }
                if (kh2 == 0 && has_next1) {
                    __syncthreads();
                    csa2_issue_32_keys_ring(s_kv_f8, s_k_sf, s_valid, sl0, k0 + 96, total_keys, win_len, win_start, s_win_m_map, tk_row, win_f8, win_sf, ring_f8, ring_sf, comp_f8, comp_sf, wid, lane, d16_lane, kv_el_pol);
                }
            }
        }
        __syncthreads();
        const int old0 = sl0, old1 = sl1;
        sl0 = sl_pf;
        sl1 = old0;
        sl_pf = old1;
    }

    // FUSED EPILOGUE: 64 x 520 BF16 = 66,560 B <= 90,624 B dyn_smem -> 16B coalesced st.global.cs.v4.u32!
    __nv_bfloat16 (*s_out)[520] = reinterpret_cast<__nv_bfloat16 (*)[520]>(dyn_smem);
    const int n_start = pv_d * 64;
    #pragma unroll
    for (int hg = 0; hg < 2; ++hg) {
        const float inv_l0 = __frcp_rn(s_l[pv_hb + hg * 16 + gid]);
        const float inv_l1 = __frcp_rn(s_l[pv_hb + hg * 16 + gid + 8]);
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int ne = ni << 1, no = ne + 1;
            float e0 = o[hg][ne][0]*inv_l0, o0 = o[hg][no][0]*inv_l0;
            float e1 = o[hg][ne][1]*inv_l0, o1 = o[hg][no][1]*inv_l0;
            float e2 = o[hg][ne][2]*inv_l1, o2 = o[hg][no][2]*inv_l1;
            float e3 = o[hg][ne][3]*inv_l1, o3 = o[hg][no][3]*inv_l1;
            if (pv_d == 7) {
                const int rp0 = ni * 8 + tid4 * 2, rp1 = rp0 + 1;
                const float sv0 = s_sin[rp0], cv0 = s_cos[rp0];
                const float sv1 = s_sin[rp1], cv1 = s_cos[rp1];
                float te0 = e0*cv0 + o0*sv0, to0 = -e0*sv0 + o0*cv0;
                float te1 = e1*cv1 + o1*sv1, to1 = -e1*sv1 + o1*cv1;
                float te2 = e2*cv0 + o2*sv0, to2 = -e2*sv0 + o2*cv0;
                float te3 = e3*cv1 + o3*sv1, to3 = -e3*sv1 + o3*cv1;
                e0=te0; o0=to0; e1=te1; o1=to1; e2=te2; o2=to2; e3=te3; o3=to3;
            }
            const int col0 = n_start + ni * 16 + tid4 * 4;
            *reinterpret_cast<__nv_bfloat162*>(&s_out[pv_hb + hg*16 + gid][col0])       = __floats2bfloat162_rn(e0, o0);
            *reinterpret_cast<__nv_bfloat162*>(&s_out[pv_hb + hg*16 + gid][col0 + 2])   = __floats2bfloat162_rn(e1, o1);
            *reinterpret_cast<__nv_bfloat162*>(&s_out[pv_hb + hg*16 + gid + 8][col0])   = __floats2bfloat162_rn(e2, o2);
            *reinterpret_cast<__nv_bfloat162*>(&s_out[pv_hb + hg*16 + gid + 8][col0+2]) = __floats2bfloat162_rn(e3, o3);
        }
    }
    __syncthreads();

    const size_t q_g_stride  = static_cast<size_t>(M) * 4096;
    const size_t sf_g_stride = static_cast<size_t>(m_pad) * 128;
    const int grp = tid >> 1, half = tid & 1;
    #pragma unroll
    for (int blk = grp; blk < 1024; blk += 256) {
        const int hr = blk >> 4, kb_h = blk & 15, g = hr >> 3, h_in_g = hr & 7;
        const int kb_g = (h_in_g << 4) + kb_h, col_g = (kb_g << 5) + (half << 4);
        const float4* sp4 = reinterpret_cast<const float4*>(&s_out[hr][(kb_h << 5) + (half << 4)]);
        const float4 v0 = sp4[0], v1 = sp4[1];
        const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
        const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
        float f[16]; float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 p0 = __bfloat1622float2(b0[i]), p1 = __bfloat1622float2(b1[i]);
            f[2 * i] = p0.x; f[2 * i + 1] = p0.y;
            f[8 + 2 * i] = p1.x; f[8 + 2 * i + 1] = p1.y;
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(p0.x), fabsf(p0.y)), fmaxf(fabsf(p1.x), fabsf(p1.y))));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        const uint32_t sf = csa_f32_to_ue8m0(amax * (1.0f / 448.0f));
        const float inv = __uint_as_float((254u - sf) << 23);
        uint32_t ow[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint16_t lo = csa_f32x2_to_e4m3x2(f[4 * i] * inv, f[4 * i + 1] * inv);
            uint16_t hi = csa_f32x2_to_e4m3x2(f[4 * i + 2] * inv, f[4 * i + 3] * inv);
            ow[i] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
        }
        uint8_t* dst_q = woa_q_base + static_cast<size_t>(g) * q_g_stride + static_cast<size_t>(m) * 4096 + col_g;
        asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(dst_q), "r"(ow[0]), "r"(ow[1]), "r"(ow[2]), "r"(ow[3]) : "memory");
        if (half == 0) {
            csa_st_cs_u8(&woa_sf_base[static_cast<size_t>(g) * sf_g_stride + csa_sf_swizzle_idx(m, kb_g, 128)], static_cast<uint8_t>(sf));
        }
    }
}

__device__ __forceinline__ void csa_warp_had128_f4(float& v0, float& v1, float& v2, float& v3, int lane) {
    float a0 = v0 + v1;
    float a1 = v0 - v1;
    float a2 = v2 + v3;
    float a3 = v2 - v3;
    v0 = a0 + a2;
    v1 = a1 + a3;
    v2 = a0 - a2;
    v3 = a1 - a3;
    #pragma unroll
    for (int i = 1; i < 32; i <<= 1) {
        const float sign = (lane & i) ? -1.0f : 1.0f;
        v0 = fmaf(v0, sign, __shfl_xor_sync(0xffffffffu, v0, i));
        v1 = fmaf(v1, sign, __shfl_xor_sync(0xffffffffu, v1, i));
        v2 = fmaf(v2, sign, __shfl_xor_sync(0xffffffffu, v2, i));
        v3 = fmaf(v3, sign, __shfl_xor_sync(0xffffffffu, v3, i));
    }
}

// TP2 Zero-Sdot Register-Softmax 32-Head FlashAttn -> Fused EXL3 wo_a Pre-Hadamard + Direct 128x4 MXFP8 Epilogue
template <bool FAST_PREQUANT>
__global__ __launch_bounds__(256, 2)
void csa2_flash_attn_tp2_exl3_woa_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ q_bf16,
    const __nv_bfloat16* __restrict__ win_ring,
    const int32_t* __restrict__ kv_page_table,
    const uint8_t* __restrict__ pool_ckv_q,
    const uint8_t* __restrict__ pool_ckv_sf,
    const uint8_t* __restrict__ win_f8, const uint8_t* __restrict__ win_sf,
    const uint8_t* __restrict__ ring_f8, const uint8_t* __restrict__ ring_sf,
    const uint8_t* __restrict__ comp_f8, const uint8_t* __restrict__ comp_sf,
    const int32_t* __restrict__ kv_meta,
    const int32_t* __restrict__ topk_idxs, const float* __restrict__ attn_sink,
    const int32_t* __restrict__ slot_ids, const int32_t* __restrict__ positions,
    const float* __restrict__ inv_freqs,
    const __half* const* __restrict__ wo_a_suh_ptrs,
    uint8_t* __restrict__ woa_q_base,
    uint8_t* __restrict__ woa_sf_base,
    int M, int m_pad, int layer_id, int num_layers, int kv_src_idx, int max_pages, int ratio, int index_topk,
    int swa_window, int swa_min_pos, int fuse_q_rope
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3;

    const int slot = slot_ids[m], pos = positions[m];
    constexpr float kLog2E = 1.4426950408889634f;
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    const float scale = rsqrtf(static_cast<float>(kHeadDim)) * kLog2E;
    constexpr int kStrF8 = 512;

    extern __shared__ uint8_t dyn_smem[];
    uint8_t (*s_q_f8)[kStrF8]   = reinterpret_cast<uint8_t (*)[kStrF8]>(dyn_smem);
    uint8_t (*s_kv_f8)[kStrF8]  = reinterpret_cast<uint8_t (*)[kStrF8]>(dyn_smem + 16384);
    uint8_t (*s_p_f8)[16][32]   = reinterpret_cast<uint8_t (*)[16][32]>(dyn_smem + 32768);
    float   (*s_w0)[4]          = reinterpret_cast<float   (*)[4]>(dyn_smem + 33792);
    float   (*s_w1)[4]          = reinterpret_cast<float   (*)[4]>(dyn_smem + 34304);
    float   (*s_w2)[4]          = reinterpret_cast<float   (*)[4]>(dyn_smem + 34816);
    uint8_t (*s_q_sf)[16]       = reinterpret_cast<uint8_t (*)[16]>(dyn_smem + 35328);
    uint8_t* s_k_sf             = dyn_smem + 35840;
    uint8_t* s_p_sf             = dyn_smem + 35872;
    __shared__ float s_m[32], s_l[32], s_alpha[32];
    __shared__ float s_sin[32], s_cos[32];
    __shared__ int s_win_m_map[kSwaWin];
    __shared__ uint8_t s_valid[32];

    if (tid < 32) {
        s_m[tid] = attn_sink[tid] * kLog2E;
        s_l[tid] = 1.0f;
        constexpr double kInvTwoPi = 0.15915494309189533577;
        constexpr double kTwoPi    = 6.28318530717958647693;
        const double xd = static_cast<double>(pos) * static_cast<double>(__ldg(inv_freqs + tid));
        const float r   = static_cast<float>(xd - rint(xd * kInvTwoPi) * kTwoPi);
        __sincosf(r, &s_sin[tid], &s_cos[tid]);
    }
    const bool valid_slot = (slot >= 0);
    const int win_start = min(pos, max(swa_min_pos, pos - swa_window + 1));
    const int win_len   = valid_slot ? (pos - win_start + 1) : 0;
    if (tid < win_len) {
        const int p = win_start + tid, guess = m - (pos - p);
        int found = -1;
        if (guess >= 0 && guess <= m && slot_ids[guess] == slot && positions[guess] == p) found = guess;
        else if (slot_ids[0] == slot && p < positions[0]) found = -1;
        else { for (int j = m; j >= 0; --j) if (slot_ids[j] == slot && positions[j] == p) { found = j; break; } }
        s_win_m_map[tid] = found;
    }
    __syncthreads();

    {
        const int grp = tid >> 2, sub = tid & 3;
        #pragma unroll
        for (int blk = grp; blk < 512; blk += 64) {
            const int hr = blk >> 4, kb = blk & 15;
            float4 v4 = *reinterpret_cast<const float4*>(
                q_bf16 + (static_cast<size_t>(m) * 32 + hr) * kHeadDim + kb * 32 + sub * 8);
            if ((fuse_q_rope & 1) && kb >= 14) {
                __nv_bfloat162* bp = reinterpret_cast<__nv_bfloat162*>(&v4);
                const int pair_base = ((kb - 14) * 32 + sub * 8) >> 1;
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    float2 fv = __bfloat1622float2(bp[p]);
                    const float sv = s_sin[pair_base + p], cv = s_cos[pair_base + p];
                    bp[p] = __floats2bfloat162_rn(fv.x * cv - fv.y * sv, fv.x * sv + fv.y * cv);
                }
            }
            uint32_t sf;
            uint2 q8 = csa_quant_bf16x8_to_e4m3(v4, sf);
            const int c16_q = (kb << 1) + (sub >> 1);
            const int swz_q_off = ((c16_q ^ (hr & 7)) << 4) + ((sub & 1) << 3);
            *reinterpret_cast<uint2*>(&s_q_f8[hr][swz_q_off]) = q8;
            if (sub == 0) s_q_sf[hr][kb] = static_cast<uint8_t>(sf);
        }
    }
    __syncthreads();

    const int comp_avail = (valid_slot && ratio > 0 && pool_ckv_q != nullptr && topk_idxs != nullptr) ? min((pos + 1) / ratio, index_topk) : 0;
    const int total_keys = win_len + comp_avail;
    const int32_t* tk_row = (topk_idxs != nullptr) ? (topk_idxs + static_cast<size_t>(m) * index_topk) : nullptr;
    const bool use_pq_ring = FAST_PREQUANT ? true : (valid_slot && kv_meta != nullptr && kv_meta[1] != 0 && slot == kv_meta[0]);
    const bool use_pq_comp = FAST_PREQUANT ? true : (use_pq_ring && comp_f8 != nullptr && kv_meta[2] <= kMaxPreQuantComp);
    const __nv_bfloat16* slot_ring_base = (FAST_PREQUANT || !valid_slot) ? nullptr : (win_ring + ((static_cast<size_t>(slot) * num_layers + layer_id) * kSwaWin) * kHeadDim);

    float o[2][8][4];
    #pragma unroll
    for (int hg = 0; hg < 2; ++hg)
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) o[hg][nt][0] = o[hg][nt][1] = o[hg][nt][2] = o[hg][nt][3] = 0.0f;

    const int qk_hg  = wid >> 2;
    const int qk_kg  = wid & 3;
    const int qk_h0  = qk_hg * 16 + gid;
    const int qk_h1  = qk_h0 + 8;
    const int qk_j0  = qk_kg * 8;
    const int qk_sf_h = (tid4 == 0) ? qk_h0 : qk_h1;

    const int n_start = wid * 64, d16_lane = lane * 16;
    const uint64_t kv_el_pol = csa_l2_evict_last_policy();
    const int q_ld_r   = qk_hg * 16 + (lane & 15);
    const int q_ld_c1  = lane >> 4;
    const int q_ld_swz = q_ld_r & 7;
    const int k_ld_r   = qk_j0 + (lane & 7);
    const int k_ld_c1  = (lane >> 3) & 1;
    const int k_ld_swz = k_ld_r & 7;
    const int v_ld_swz = lane & 7;
    const int j_col    = qk_j0 + tid4 * 2;

    for (int k0 = 0; k0 < total_keys; k0 += 32) {
        const int rem = min(32, total_keys - k0);
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int j = pass * 8 + wid;
            const int swz_j = j & 7;
            const int dst_swz = (lane ^ swz_j) << 4;
            if (j < rem) {
                const int ki = k0 + j;
                if (ki < win_len) {
                    const int in_m = s_win_m_map[ki];
                    if (in_m >= 0) {
                        csa_cp_async_el_16b(&s_kv_f8[j][dst_swz], win_f8 + static_cast<size_t>(in_m) * kHeadDim + d16_lane, kv_el_pol);
                        if (lane == 0) { s_k_sf[j] = __ldg(win_sf + in_m); s_valid[j] = 1u; }
                    } else {
                        const int r_idx = (win_start + ki) & (kSwaWin - 1);
                        if constexpr (FAST_PREQUANT) {
                            csa_cp_async_el_16b(&s_kv_f8[j][dst_swz], ring_f8 + static_cast<size_t>(r_idx) * kHeadDim + d16_lane, kv_el_pol);
                            if (lane == 0) { s_k_sf[j] = __ldg(ring_sf + r_idx); s_valid[j] = 1u; }
                        } else if (use_pq_ring) {
                            csa_cp_async_el_16b(&s_kv_f8[j][dst_swz], ring_f8 + static_cast<size_t>(r_idx) * kHeadDim + d16_lane, kv_el_pol);
                            if (lane == 0) { s_k_sf[j] = __ldg(ring_sf + r_idx); s_valid[j] = 1u; }
                        } else {
                            uint8_t sf_out = 127u;
                            csa_quant_one_row_512_warp(slot_ring_base + static_cast<size_t>(r_idx) * kHeadDim, &s_kv_f8[j][0], &sf_out, lane, swz_j);
                            if (lane == 0) { s_k_sf[j] = sf_out; s_valid[j] = 1u; }
                        }
                    }
                } else {
                    const int c_idx = __ldg(tk_row + (ki - win_len));
                    if (c_idx >= 0) {
                        if constexpr (FAST_PREQUANT) {
                            csa_cp_async_el_16b(&s_kv_f8[j][dst_swz], comp_f8 + static_cast<size_t>(c_idx) * kHeadDim + d16_lane, kv_el_pol);
                            if (lane == 0) { s_k_sf[j] = __ldg(comp_sf + c_idx); s_valid[j] = 1u; }
                        } else if (use_pq_comp) {
                            csa_cp_async_el_16b(&s_kv_f8[j][dst_swz], comp_f8 + static_cast<size_t>(c_idx) * kHeadDim + d16_lane, kv_el_pol);
                            if (lane == 0) { s_k_sf[j] = __ldg(comp_sf + c_idx); s_valid[j] = 1u; }
                        } else {
                            const size_t entry = csa_paged_entry(kv_page_table, slot, kv_src_idx, max_pages, c_idx);
                            const uint32_t sf = csa_dequant_paged_comp_kv_to_f8_warp(pool_ckv_q, pool_ckv_sf, entry, &s_kv_f8[j][0], lane, swz_j);
                            if (lane == 0) { s_k_sf[j] = static_cast<uint8_t>(sf); s_valid[j] = 1u; }
                        }
                    } else {
                        *reinterpret_cast<uint4*>(&s_kv_f8[j][dst_swz]) = make_uint4(0u, 0u, 0u, 0u);
                        if (lane == 0) { s_k_sf[j] = 127u; s_valid[j] = 0u; }
                    }
                }
            } else {
                *reinterpret_cast<uint4*>(&s_kv_f8[j][dst_swz]) = make_uint4(0u, 0u, 0u, 0u);
                if (lane == 0) { s_k_sf[j] = 127u; s_valid[j] = 0u; }
            }
        }
        csa_cp_async_commit();
        csa_cp_async_wait0();
        __syncthreads();

        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        if (qk_j0 < rem) {
            const uint32_t sfb = static_cast<uint32_t>(s_k_sf[qk_j0 + gid]);
            #pragma unroll
            for (int ks = 0; ks < 16; ++ks) {
                const int c16 = ks << 1;
                uint32_t a0, a1, a2, a3, b0, b1;
                csa_ldmatrix_x4(a0, a1, a2, a3, &s_q_f8[q_ld_r][((c16 + q_ld_c1) ^ q_ld_swz) << 4]);
                csa_ldmatrix_x2(b0, b1, &s_kv_f8[k_ld_r][((c16 + k_ld_c1) ^ k_ld_swz) << 4]);
                const uint32_t sfa = static_cast<uint32_t>(s_q_sf[qk_sf_h][ks]);
                mma_m16n8k32_f32_e4m3_ue8m0(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1, sfa, sfb);
            }
        }

        const bool v0 = (j_col < rem) && (s_valid[j_col] != 0u);
        const bool v1 = (j_col + 1 < rem) && (s_valid[j_col + 1] != 0u);
        const float d0 = v0 ? (s0 * scale) : -1e30f;
        const float d1 = v1 ? (s1 * scale) : -1e30f;
        const float d2 = v0 ? (s2 * scale) : -1e30f;
        const float d3 = v1 ? (s3 * scale) : -1e30f;
        float mx0 = fmaxf(d0, d1), mx1 = fmaxf(d2, d3);
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 2));
        if (tid4 == 0) { s_w0[qk_h0][qk_kg] = mx0; s_w0[qk_h1][qk_kg] = mx1; }
        __syncthreads();

        const float mo0 = s_m[qk_h0], mo1 = s_m[qk_h1];
        const float tmx0 = fmaxf(fmaxf(s_w0[qk_h0][0], s_w0[qk_h0][1]), fmaxf(s_w0[qk_h0][2], s_w0[qk_h0][3]));
        const float tmx1 = fmaxf(fmaxf(s_w0[qk_h1][0], s_w0[qk_h1][1]), fmaxf(s_w0[qk_h1][2], s_w0[qk_h1][3]));
        const float mn0 = fmaxf(mo0, tmx0), mn1 = fmaxf(mo1, tmx1);
        const float pv0 = v0 ? exp2f(d0 - mn0) : 0.0f;
        const float pv1 = v1 ? exp2f(d1 - mn0) : 0.0f;
        const float pv2 = v0 ? exp2f(d2 - mn1) : 0.0f;
        const float pv3 = v1 ? exp2f(d3 - mn1) : 0.0f;

        const float ksc0 = __uint_as_float(static_cast<uint32_t>(s_k_sf[j_col])     << 23);
        const float ksc1 = __uint_as_float(static_cast<uint32_t>(s_k_sf[j_col + 1]) << 23);
        const float pt0 = pv0 * ksc0, pt1 = pv1 * ksc1;
        const float pt2 = pv2 * ksc0, pt3 = pv3 * ksc1;

        float ps0 = pv0 + pv1, ps1 = pv2 + pv3;
        float pa0 = fmaxf(pt0, pt1), pa1 = fmaxf(pt2, pt3);
        ps0 += __shfl_xor_sync(0xFFFFFFFFu, ps0, 1); ps0 += __shfl_xor_sync(0xFFFFFFFFu, ps0, 2);
        ps1 += __shfl_xor_sync(0xFFFFFFFFu, ps1, 1); ps1 += __shfl_xor_sync(0xFFFFFFFFu, ps1, 2);
        pa0 = fmaxf(pa0, __shfl_xor_sync(0xFFFFFFFFu, pa0, 1)); pa0 = fmaxf(pa0, __shfl_xor_sync(0xFFFFFFFFu, pa0, 2));
        pa1 = fmaxf(pa1, __shfl_xor_sync(0xFFFFFFFFu, pa1, 1)); pa1 = fmaxf(pa1, __shfl_xor_sync(0xFFFFFFFFu, pa1, 2));
        if (tid4 == 0) {
            s_w1[qk_h0][qk_kg] = ps0; s_w1[qk_h1][qk_kg] = ps1;
            s_w2[qk_h0][qk_kg] = pa0; s_w2[qk_h1][qk_kg] = pa1;
        }
        __syncthreads();

        const float am0 = fmaxf(fmaxf(s_w2[qk_h0][0], s_w2[qk_h0][1]), fmaxf(s_w2[qk_h0][2], s_w2[qk_h0][3]));
        const float am1 = fmaxf(fmaxf(s_w2[qk_h1][0], s_w2[qk_h1][1]), fmaxf(s_w2[qk_h1][2], s_w2[qk_h1][3]));
        const uint32_t psf0 = csa_f32_to_ue8m0(am0 * (1.0f / 448.0f));
        const uint32_t psf1 = csa_f32_to_ue8m0(am1 * (1.0f / 448.0f));
        const float ips0 = __uint_as_float((254u - psf0) << 23);
        const float ips1 = __uint_as_float((254u - psf1) << 23);
        *reinterpret_cast<uint16_t*>(&s_p_f8[qk_hg][gid][j_col])     = csa_f32x2_to_e4m3x2(pt0 * ips0, pt1 * ips0);
        *reinterpret_cast<uint16_t*>(&s_p_f8[qk_hg][gid + 8][j_col]) = csa_f32x2_to_e4m3x2(pt2 * ips1, pt3 * ips1);
        if (qk_kg == 0 && tid4 == 0) {
            const float sum0 = (s_w1[qk_h0][0] + s_w1[qk_h0][1]) + (s_w1[qk_h0][2] + s_w1[qk_h0][3]);
            const float sum1 = (s_w1[qk_h1][0] + s_w1[qk_h1][1]) + (s_w1[qk_h1][2] + s_w1[qk_h1][3]);
            const float al0  = (mn0 > mo0) ? exp2f(mo0 - mn0) : 1.0f;
            const float al1  = (mn1 > mo1) ? exp2f(mo1 - mn1) : 1.0f;
            s_m[qk_h0] = mn0; s_l[qk_h0] = fmaf(s_l[qk_h0], al0, sum0); s_alpha[qk_h0] = al0; s_p_sf[qk_h0] = static_cast<uint8_t>(psf0);
            s_m[qk_h1] = mn1; s_l[qk_h1] = fmaf(s_l[qk_h1], al1, sum1); s_alpha[qk_h1] = al1; s_p_sf[qk_h1] = static_cast<uint8_t>(psf1);
        }
        __syncthreads();

        {
            const float al0[2] = { s_alpha[gid], s_alpha[16 + gid] };
            const float al1[2] = { s_alpha[gid + 8], s_alpha[16 + gid + 8] };
            const bool need_sc0 = (__any_sync(0xFFFFFFFFu, al0[0] != 1.0f || al1[0] != 1.0f) != 0);
            const bool need_sc1 = (__any_sync(0xFFFFFFFFu, al0[1] != 1.0f || al1[1] != 1.0f) != 0);
            uint32_t p0[2], p1[2], p2[2], p3[2], sfa[2];
            #pragma unroll
            for (int hg = 0; hg < 2; ++hg) {
                const uint16_t* pr0 = reinterpret_cast<const uint16_t*>(&s_p_f8[hg][gid][0]);
                const uint16_t* pr1 = reinterpret_cast<const uint16_t*>(&s_p_f8[hg][gid + 8][0]);
                p0[hg] = static_cast<uint32_t>(pr0[tid4])     | (static_cast<uint32_t>(pr0[4 + tid4])  << 16);
                p1[hg] = static_cast<uint32_t>(pr1[tid4])     | (static_cast<uint32_t>(pr1[4 + tid4])  << 16);
                p2[hg] = static_cast<uint32_t>(pr0[8 + tid4]) | (static_cast<uint32_t>(pr0[12 + tid4]) << 16);
                p3[hg] = static_cast<uint32_t>(pr1[8 + tid4]) | (static_cast<uint32_t>(pr1[12 + tid4]) << 16);
                sfa[hg] = (tid4 == 0) ? static_cast<uint32_t>(s_p_sf[hg*16+gid]) : static_cast<uint32_t>(s_p_sf[hg*16+gid+8]);
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int ne = ni << 1, no = ne + 1;
                const int c16 = (wid << 2) + ni;
                uint32_t m0, m1, m2, m3;
                csa_ldmatrix_x4_trans(m0, m1, m2, m3, &s_kv_f8[lane][(c16 ^ v_ld_swz) << 4]);
                const uint32_t be0 = __byte_perm(m0, m1, 0x6420u);
                const uint32_t be1 = __byte_perm(m2, m3, 0x6420u);
                const uint32_t bo0 = __byte_perm(m0, m1, 0x7531u);
                const uint32_t bo1 = __byte_perm(m2, m3, 0x7531u);
                if (need_sc0) {
                    o[0][ne][0]*=al0[0]; o[0][ne][1]*=al0[0]; o[0][ne][2]*=al1[0]; o[0][ne][3]*=al1[0];
                    o[0][no][0]*=al0[0]; o[0][no][1]*=al0[0]; o[0][no][2]*=al1[0]; o[0][no][3]*=al1[0];
                }
                mma_m16n8k32_f32_e4m3_ue8m0(o[0][ne][0],o[0][ne][1],o[0][ne][2],o[0][ne][3],p0[0],p1[0],p2[0],p3[0],be0,be1,sfa[0],127u);
                mma_m16n8k32_f32_e4m3_ue8m0(o[0][no][0],o[0][no][1],o[0][no][2],o[0][no][3],p0[0],p1[0],p2[0],p3[0],bo0,bo1,sfa[0],127u);
                if (need_sc1) {
                    o[1][ne][0]*=al0[1]; o[1][ne][1]*=al0[1]; o[1][ne][2]*=al1[1]; o[1][ne][3]*=al1[1];
                    o[1][no][0]*=al0[1]; o[1][no][1]*=al0[1]; o[1][no][2]*=al1[1]; o[1][no][3]*=al1[1];
                }
                mma_m16n8k32_f32_e4m3_ue8m0(o[1][ne][0],o[1][ne][1],o[1][ne][2],o[1][ne][3],p0[1],p1[1],p2[1],p3[1],be0,be1,sfa[1],127u);
                mma_m16n8k32_f32_e4m3_ue8m0(o[1][no][0],o[1][no][1],o[1][no][2],o[1][no][3],p0[1],p1[1],p2[1],p3[1],bo0,bo1,sfa[1],127u);
            }
        }
        __syncthreads();
    }

    __nv_bfloat16 (*s_out)[520] = reinterpret_cast<__nv_bfloat16 (*)[520]>(dyn_smem);
    #pragma unroll
    for (int hg = 0; hg < 2; ++hg) {
        const float inv_l0 = __frcp_rn(s_l[hg*16+gid]), inv_l1 = __frcp_rn(s_l[hg*16+gid+8]);
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int ne = ni << 1, no = ne + 1;
            float e0 = o[hg][ne][0]*inv_l0, o0 = o[hg][no][0]*inv_l0;
            float e1 = o[hg][ne][1]*inv_l0, o1 = o[hg][no][1]*inv_l0;
            float e2 = o[hg][ne][2]*inv_l1, o2 = o[hg][no][2]*inv_l1;
            float e3 = o[hg][ne][3]*inv_l1, o3 = o[hg][no][3]*inv_l1;
            if (wid == 7) {
                const int rp0 = ni * 8 + tid4 * 2;
                const int rp1 = rp0 + 1;
                const float sv0 = s_sin[rp0], cv0 = s_cos[rp0];
                const float sv1 = s_sin[rp1], cv1 = s_cos[rp1];
                float te0 = e0*cv0 + o0*sv0, to0 = -e0*sv0 + o0*cv0;
                float te1 = e1*cv1 + o1*sv1, to1 = -e1*sv1 + o1*cv1;
                float te2 = e2*cv0 + o2*sv0, to2 = -e2*sv0 + o2*cv0;
                float te3 = e3*cv1 + o3*sv1, to3 = -e3*sv1 + o3*cv1;
                e0=te0; o0=to0; e1=te1; o1=to1; e2=te2; o2=to2; e3=te3; o3=to3;
            }
            const int col0 = n_start + ni * 16 + tid4 * 4;
            *reinterpret_cast<__nv_bfloat162*>(&s_out[hg*16+gid][col0])       = __floats2bfloat162_rn(e0, o0);
            *reinterpret_cast<__nv_bfloat162*>(&s_out[hg*16+gid][col0 + 2])   = __floats2bfloat162_rn(e1, o1);
            *reinterpret_cast<__nv_bfloat162*>(&s_out[hg*16+gid+8][col0])     = __floats2bfloat162_rn(e2, o2);
            *reinterpret_cast<__nv_bfloat162*>(&s_out[hg*16+gid+8][col0 + 2]) = __floats2bfloat162_rn(e3, o3);
        }
    }
    __syncthreads();

    const size_t q_g_stride  = static_cast<size_t>(M) * 4096u;
    const size_t sf_g_stride = static_cast<size_t>(m_pad) * 128u;
    #pragma unroll 1
    for (int ch = wid; ch < 128; ch += 8) {
        const int hr     = ch >> 2;
        const int c128_h = ch & 3;
        const int g      = hr >> 3;
        const int h_in_g = hr & 7;
        const int bk     = (h_in_g << 2) + c128_h;
        const int k_base = (bk << 7) + (lane << 2);

        const uint2 raw = *reinterpret_cast<const uint2*>(&s_out[hr][(c128_h << 7) + (lane << 2)]);
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        float v0 = f0.x, v1 = f0.y, v2 = f1.x, v3 = f1.y;
        const __half* suh = (wo_a_suh_ptrs != nullptr) ? wo_a_suh_ptrs[g] : nullptr;
        if (suh != nullptr) {
            const uint2 sraw = __ldg(reinterpret_cast<const uint2*>(suh + k_base));
            float2 s0 = __half22float2(*reinterpret_cast<const __half2*>(&sraw.x));
            float2 s1 = __half22float2(*reinterpret_cast<const __half2*>(&sraw.y));
            v0 *= s0.x; v1 *= s0.y; v2 *= s1.x; v3 *= s1.y;
        }
        csa_warp_had128_f4(v0, v1, v2, v3, lane);
        v0 *= kInvSqrt128; v1 *= kInvSqrt128; v2 *= kInvSqrt128; v3 *= kInvSqrt128;

        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        const uint32_t sf = csa_f32_to_ue8m0(fmaxf(amax * (1.0f / 448.0f), 1e-10f));
        const float inv_s = __uint_as_float((254u - sf) << 23);
        const uint32_t q4 = static_cast<uint32_t>(csa_f32x2_to_e4m3x2(v0 * inv_s, v1 * inv_s))
                          | (static_cast<uint32_t>(csa_f32x2_to_e4m3x2(v2 * inv_s, v3 * inv_s)) << 16);
        csa_st_cs_u32(woa_q_base + static_cast<size_t>(g) * q_g_stride + static_cast<size_t>(m) * 4096u + k_base, q4);
        if ((lane & 7) == 0) {
            csa_st_cs_u8(&woa_sf_base[static_cast<size_t>(g) * sf_g_stride + csa_sf_swizzle_idx(m, (bk << 2) + (lane >> 3), 128)], static_cast<uint8_t>(sf));
        }
    }
}

//Commit winning alt-branch (Branch-B b_offset=0 or Branch-C b_offset=3) KV in < 15 us!
__global__ void csa2_tree_b_commit_win_kernel(
    const CsaTreeState* __restrict__ tree,
    __nv_bfloat16* __restrict__ win_ring,
    int slot_id, int base_pos, int b_offset, int k_b_acc, int num_layers
) {
    const int bi = blockIdx.z;
    const int src_slot = b_offset + bi;
    const int layer = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (bi >= k_b_acc || src_slot < 0 || src_slot >= kTreeMaxB || layer >= num_layers || d >= kHeadDim) return;
    const int ridx = (base_pos + bi) & (kSwaWin - 1);
    const size_t src = (static_cast<size_t>(layer) * kTreeMaxB + src_slot) * kHeadDim + d;
    const size_t dst = (((static_cast<size_t>(slot_id) * num_layers + layer) * kSwaWin) + ridx) * kHeadDim + d;
    win_ring[dst] = tree->win_b[src];
}

__global__ void csa2_tree_b_commit_comp_kernel(
    const CsaTreeState* __restrict__ tree,
    const int32_t* __restrict__ kv_page_table,
    uint8_t* __restrict__ pool_ckv_q,
    uint8_t* __restrict__ pool_ckv_sf,
    uint8_t* __restrict__ pool_ik_q,
    uint8_t* __restrict__ pool_ik_sf,
    __nv_bfloat16* __restrict__ even_ring_ckv,
    __nv_bfloat16* __restrict__ even_ring_cgate,
    __nv_bfloat16* __restrict__ carry_ckv,
    __nv_bfloat16* __restrict__ carry_cgate,
    int slot_id, int max_slots, int max_pages, int b_offset, int k_b_acc, int new_len
) {
    const int kv_src = blockIdx.y; //0..3
    const int bi = blockIdx.x;     //0..k_b_acc-1
    const int src_slot = b_offset + bi;
    const int tid = threadIdx.x;   //0..255
    if (kv_src >= 4 || bi >= k_b_acc || src_slot < 0 || src_slot >= kTreeMaxB) return;

    const size_t bent = static_cast<size_t>(kv_src) * kTreeMaxB + src_slot;
    const int cpos = tree->b_cpos[kv_src][src_slot];
    if (cpos >= 0) {
        const size_t entry = csa_paged_entry(kv_page_table, slot_id, kv_src, max_pages, cpos);
        pool_ckv_q[entry * 256u + tid] = tree->ckv_q[bent * 256u + tid];
        if (tid < 32) pool_ckv_sf[entry * 32u + tid] = tree->ckv_sf[bent * 32u + tid];
        if (tid < 64) pool_ik_q[entry * 64u + tid]   = tree->ik_q[bent * 64u + tid];
        if (tid < 4)  pool_ik_sf[entry * 4u + tid]   = tree->ik_sf[bent * 4u + tid];
    }
    if (kv_src < 3) {
        const int epos = tree->even_pos[kv_src][src_slot];
        if (epos >= 0 && epos < new_len) {
            const int e_slot = (epos >> 1) & 15;
            const size_t src = bent * kHeadDim;
            const size_t rdst = (((static_cast<size_t>(kv_src) * max_slots + slot_id) * 16) + e_slot) * kHeadDim;
            for (int d = tid; d < kHeadDim; d += 256) {
                even_ring_ckv[rdst + d]   = tree->even_ckv[src + d];
                even_ring_cgate[rdst + d] = tree->even_cgate[src + d];
            }
            if ((new_len & 1) == 1 && epos == new_len - 1) {
                const size_t cdst = (static_cast<size_t>(kv_src) * max_slots + slot_id) * kHeadDim;
                for (int d = tid; d < kHeadDim; d += 256) {
                    carry_ckv[cdst + d]   = tree->even_ckv[src + d];
                    carry_cgate[cdst + d] = tree->even_cgate[src + d];
                }
            }
        }
    }
}

// Pure hardware L2 cache-only prefetch hint for sparse decode KV pages (`0-ULP / 0-bit diff`).
// Preloads selected `topk_idxs` physical `comp_kv` vectors (`256 B` E2M1 + `32 B` E4M3 scales = 3 cache lines)
// into GB10 L2 ahead of split-K sparse attention on long-context decode (`M <= 48`, `max_comp_len >= 8192`).
__device__ __forceinline__ void csa2_prefetch_l2_line(const void* p) {
    asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
}

__global__ __launch_bounds__(256, 2)
void csa2_kv_l2_prefetch_kernel(
    const int32_t* __restrict__ kv_page_table,
    const uint8_t* __restrict__ pool_ckv_q,
    const uint8_t* __restrict__ pool_ckv_sf,
    const int32_t* __restrict__ topk_idxs,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    int M, int kv_src_idx, int max_pages, int ratio, int index_topk, int swa_window
) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int pos = __ldg(positions + row);
    const int comp_limit = (pos >= swa_window) ? ((pos - swa_window) / ratio) : 0;
    if (comp_limit < 2048) return; // Only prefetch on long contexts (>= 4K+ tokens) where sparse pages miss L2
    const int slot = __ldg(slot_ids + row);
    if (slot < 0) return;
    const int32_t* pt = kv_page_table + (static_cast<size_t>(slot * 4 + kv_src_idx) * static_cast<size_t>(max_pages));
    const int32_t* row_topk = topk_idxs + static_cast<size_t>(row) * static_cast<size_t>(index_topk);
    const int n_sel = (index_topk < comp_limit) ? index_topk : comp_limit;
    for (int i = threadIdx.x; i < n_sel; i += 256) {
        const int cidx = __ldg(row_topk + i);
        if (cidx < 0 || cidx >= comp_limit) continue;
        const int pg = cidx >> 9;
        if (pg >= max_pages) continue;
        const int phys = __ldg(pt + pg);
        if (phys < 0) continue;
        const size_t entry = (static_cast<size_t>(phys) << 9) | static_cast<size_t>(cidx & 511);
        const uint8_t* q_ptr = pool_ckv_q + entry * 256u;
        const uint8_t* s_ptr = pool_ckv_sf + entry * 32u;
        csa2_prefetch_l2_line(q_ptr);
        csa2_prefetch_l2_line(q_ptr + 128);
        csa2_prefetch_l2_line(s_ptr);
    }
}

// 64-Head Pure BF16 SP4 FlashAttention with ldmatrix.x4 Q/K + ldmatrix.x4.trans V (1 CTA = 1 token x ALL 64 heads, 512T, 97.8 KB SMEM).
// 100% pure mma_m16n8k16_f32_bf16 for BOTH Q*K^T and P*V + FP32 online softmax + exact FP32 RoPE (zero E4M3 Q/K/V/P quantization).
// When EMIT_WOA_FP8=true, rounds exact O to BF16 in SMEM and emits 128x4-swizzled Block-32 MXFP8 input for checkpoint-native MXFP8 wo_a!
template <bool EMIT_WOA_FP8 = false>
__global__ __launch_bounds__(512, 1)
void csa2_flash_attn_sp4_64h_bf16_kernel(
    const __nv_bfloat16* __restrict__ q_bf16,       //[M, 64, 512]
    const __nv_bfloat16* __restrict__ kv_win_cur,   //[M, 512]
    const __nv_bfloat16* __restrict__ win_ring,     //[max_slots, num_layers, 128, 512]
    const int32_t* __restrict__ kv_page_table,
    const uint8_t* __restrict__ pool_ckv_q,
    const uint8_t* __restrict__ pool_ckv_sf,
    const int32_t* __restrict__ topk_idxs,          //[M, index_topk]
    const float* __restrict__ attn_sink,            //[64]
    const int32_t* __restrict__ slot_ids,           //[M]
    const int32_t* __restrict__ positions,          //[M]
    const float* __restrict__ inv_freqs,            //[32]
    __nv_bfloat16* __restrict__ out_bf16,           //[M, 64, 512] (when !EMIT_WOA_FP8)
    uint8_t* __restrict__ woa_q_base,               //[8, M, 4096] (when EMIT_WOA_FP8)
    uint8_t* __restrict__ woa_sf_base,              //[8, m_pad, 128] (when EMIT_WOA_FP8)
    int M, int m_pad, int layer_id, int num_layers,
    int kv_src_idx, int max_comp_len, int max_pages, int ratio, int index_topk, int swa_window, int swa_min_pos,
    int fuse_q_rope
) {
    const int m = blockIdx.x;
    if (m >= M) return;

    const int tid  = threadIdx.x;       // 0..511 (16 warps = 4 head-groups x 4 K/N-warps)
    const int wid  = tid >> 5;          // 0..15
    const int lane = tid & 31;          // 0..31
    const int hg   = wid >> 2;          // 0..3 (16 heads per group -> 64 heads total)
    const int kw   = wid & 3;           // 0..3 (128 dims per warp -> 512 dims total)
    const int gid  = lane >> 2;         // 0..7
    const int tid4 = lane & 3;          // 0..3

    const int slot = slot_ids[m];
    const int pos  = positions[m];
    constexpr float kLog2E = 1.4426950408889634f;
    const float scale = rsqrtf(static_cast<float>(kHeadDim)) * kLog2E;

    extern __shared__ uint8_t smem_raw[];
    __nv_bfloat16 (*s_q)[kHeadDim]        = reinterpret_cast<__nv_bfloat16 (*)[kHeadDim]>(smem_raw);               // 65,536 B
    __nv_bfloat16 (*s_kv)[kHeadDim]       = reinterpret_cast<__nv_bfloat16 (*)[kHeadDim]>(smem_raw + 65536);       // 16,384 B
    float (*s_scores)[3][16][16]          = reinterpret_cast<float (*)[3][16][16]>(smem_raw + 81920);              // 12,288 B
    __nv_bfloat16 (*s_p)[16]              = reinterpret_cast<__nv_bfloat16 (*)[16]>(smem_raw + 94208);             //  2,048 B
    float* s_m                            = reinterpret_cast<float*>(smem_raw + 96256);                            //    256 B
    float* s_l                            = reinterpret_cast<float*>(smem_raw + 96512);                            //    256 B
    float* s_alpha                        = reinterpret_cast<float*>(smem_raw + 96768);                            //    256 B
    float* s_sin                          = reinterpret_cast<float*>(smem_raw + 97024);                            //    128 B
    float* s_cos                          = reinterpret_cast<float*>(smem_raw + 97152);                            //    128 B
    int* s_win_m_map                      = reinterpret_cast<int*>(smem_raw + 97280);                              //    512 B
    uint8_t* s_valid                      = smem_raw + 97792;                                                      //     16 B

    auto sw = [](int row, int col) -> int {
        return (((col >> 3) ^ (row & 7)) << 3) | (col & 7);
    };

    if (tid < 32) {
        csa_sincos_exact_f32(pos, __ldg(inv_freqs + tid), &s_sin[tid], &s_cos[tid]);
    }
    if (tid < 64) {
        s_m[tid] = attn_sink[tid] * kLog2E;
        s_l[tid] = 1.0f;
    }

    // 1. Load all 64 Q heads [64, 512] BF16 into XOR-swizzled SMEM (8 passes x 8 rows x 64 float4)
    {
        const int ld_d8 = (tid & 63) << 3;
        const int ld_r0 = tid >> 6; // 0..7
        #pragma unroll
        for (int pass = 0; pass < 8; ++pass) {
            const int hr = pass * 8 + ld_r0;
            *reinterpret_cast<float4*>(&s_q[hr][sw(hr, ld_d8)]) = __ldg(
                reinterpret_cast<const float4*>(
                    q_bf16 + (static_cast<size_t>(m) * 64 + hr) * kHeadDim + ld_d8));
        }
    }
    if (fuse_q_rope) {
        __syncthreads();
        const int pair = tid & 31;
        const int h0   = tid >> 5; // 0..15
        const float s_r = s_sin[pair], c_r = s_cos[pair];
        const int col = kHeadDim - 64 + pair * 2;
        #pragma unroll
        for (int hp = 0; hp < 4; ++hp) {
            const int hr = h0 + hp * 16;
            __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(&s_q[hr][sw(hr, col)]);
            const float2 v = __bfloat1622float2(*p2);
            *p2 = __floats2bfloat162_rn(v.x * c_r - v.y * s_r, v.x * s_r + v.y * c_r);
        }
    }

    const int win_start = min(pos, max(swa_min_pos, pos - swa_window + 1));
    const int win_len   = pos - win_start + 1;
    if (tid < win_len) {
        const int p = win_start + tid;
        int found = -1;
        int guess = m - (pos - p);
        if (guess >= 0 && guess <= m && slot_ids[guess] == slot && positions[guess] == p) {
            found = guess;
        } else if (slot_ids[0] == slot && p < positions[0]) {
            found = -1;
        } else {
            for (int j = m; j >= 0; --j) {
                if (slot_ids[j] == slot && positions[j] == p) {
                    found = j;
                    break;
                }
            }
        }
        s_win_m_map[tid] = found;
    }
    __syncthreads();

    const int comp_avail = (ratio > 0 && pool_ckv_q != nullptr && topk_idxs != nullptr)
        ? min((pos + 1) / ratio, index_topk) : 0;
    const int total_keys = win_len + comp_avail;

    const __nv_bfloat16* ring_base = win_ring + ((static_cast<size_t>(slot) * num_layers + layer_id) * kSwaWin) * kHeadDim;
    const int32_t* tk_row = (topk_idxs != nullptr) ? (topk_idxs + static_cast<size_t>(m) * index_topk) : nullptr;

    float o[16][4];
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        o[nt][0] = 0.0f; o[nt][1] = 0.0f; o[nt][2] = 0.0f; o[nt][3] = 0.0f;
    }

    const int n_start    = kw * 128;
    const int c8_start   = kw * 16;
    const int d16_lane   = lane * 16;
    const int h_grp_base = hg * 16;
    const int hr0        = h_grp_base + gid;
    const int hr1        = hr0 + 8;

    // Precomputed ldmatrix lane indices (100% bank-conflict-free on 8-BF16 XOR-swizzled SMEM!)
    const int q_ld_r      = h_grp_base + (lane & 15);
    const int q_ld_c8_off = lane >> 4;
    const int q_ld_swz    = q_ld_r & 7;
    const int k_ld_r      = ((lane >> 4) << 3) | (lane & 7);
    const int k_ld_c8_off = (lane >> 3) & 1;
    const int k_ld_swz    = lane & 7;
    const int v_ld_r      = lane & 15;
    const int v_ld_c8_off = lane >> 4;
    const int v_ld_swz    = lane & 7;

    auto prefetch_kv_tile = [&](int k_base, float4& kv0, float4& kv1, uint8_t& vld) {
        const int rem_k = min(16, total_keys - k_base);
        const int j = wid;
        if (j < rem_k) {
            const int ki = k_base + j;
            if (ki < win_len) {
                const int in_m = s_win_m_map[ki];
                const __nv_bfloat16* kv_ptr = (in_m >= 0)
                    ? (kv_win_cur + static_cast<size_t>(in_m) * kHeadDim)
                    : (ring_base + static_cast<size_t>((win_start + ki) & (kSwaWin - 1)) * kHeadDim);
                const float4* kp4 = reinterpret_cast<const float4*>(kv_ptr + d16_lane);
                kv0 = __ldg(kp4 + 0);
                kv1 = __ldg(kp4 + 1);
                vld = 1u;
            } else {
                const int c_idx = tk_row[ki - win_len];
                if (c_idx >= 0) {
                    float kv_f[16];
                    const size_t entry = csa_paged_entry(kv_page_table, slot, kv_src_idx, max_pages, c_idx);
                    csa_load_paged_comp_kv_16(pool_ckv_q, pool_ckv_sf, entry, lane, kv_f);
                    __nv_bfloat162 b2[8];
                    #pragma unroll
                    for (int ii = 0; ii < 8; ++ii) b2[ii] = __floats2bfloat162_rn(kv_f[2 * ii], kv_f[2 * ii + 1]);
                    kv0 = reinterpret_cast<const float4*>(b2)[0];
                    kv1 = reinterpret_cast<const float4*>(b2)[1];
                    vld = 1u;
                } else {
                    kv0 = make_float4(0, 0, 0, 0);
                    kv1 = make_float4(0, 0, 0, 0);
                    vld = 0u;
                }
            }
        } else {
            kv0 = make_float4(0, 0, 0, 0);
            kv1 = make_float4(0, 0, 0, 0);
            vld = 0u;
        }
    };

    float4 cur_kv0 = make_float4(0, 0, 0, 0), cur_kv1 = make_float4(0, 0, 0, 0);
    uint8_t cur_vld = 0u;
    if (total_keys > 0) {
        prefetch_kv_tile(0, cur_kv0, cur_kv1, cur_vld);
    }

    for (int k0 = 0; k0 < total_keys; k0 += 16) {
        const int rem = min(16, total_keys - k0);

        // 2. Commit prefetched 16 KV rows into XOR-swizzled SMEM (1 warp per key, 4x less DRAM than gqa16)
        *reinterpret_cast<float4*>(&s_kv[wid][sw(wid, d16_lane)])     = cur_kv0;
        *reinterpret_cast<float4*>(&s_kv[wid][sw(wid, d16_lane + 8)]) = cur_kv1;
        if (lane == 0) s_valid[wid] = cur_vld;
        __syncthreads();

        // 3. Pure BF16 Q * K^T via bank-conflict-free ldmatrix.x4 + mma_m16n8k16_f32_bf16 (8 k16 steps/warp)
        float s0_0 = 0.0f, s0_1 = 0.0f, s0_2 = 0.0f, s0_3 = 0.0f;
        float s1_0 = 0.0f, s1_1 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int c8 = c8_start + (ks << 1);
            uint32_t a0, a1, a2, a3, b00, b01, b10, b11;
            csa_ldmatrix_x4(a0, a1, a2, a3, &s_q[q_ld_r][((c8 + q_ld_c8_off) ^ q_ld_swz) << 3]);
            csa_ldmatrix_x4(b00, b01, b10, b11, &s_kv[k_ld_r][((c8 + k_ld_c8_off) ^ k_ld_swz) << 3]);
            mma_m16n8k16_f32_bf16(s0_0, s0_1, s0_2, s0_3, a0, a1, a2, a3, b00, b01);
            if (rem > 8) {
                mma_m16n8k16_f32_bf16(s1_0, s1_1, s1_2, s1_3, a0, a1, a2, a3, b10, b11);
            }
        }
        if (kw > 0) {
            const int slot_w = kw - 1;
            s_scores[hg][slot_w][gid][tid4 * 2]             = s0_0;
            s_scores[hg][slot_w][gid][tid4 * 2 + 1]         = s0_1;
            s_scores[hg][slot_w][gid + 8][tid4 * 2]         = s0_2;
            s_scores[hg][slot_w][gid + 8][tid4 * 2 + 1]     = s0_3;
            s_scores[hg][slot_w][gid][8 + tid4 * 2]         = s1_0;
            s_scores[hg][slot_w][gid][8 + tid4 * 2 + 1]     = s1_1;
            s_scores[hg][slot_w][gid + 8][8 + tid4 * 2]     = s1_2;
            s_scores[hg][slot_w][gid + 8][8 + tid4 * 2 + 1] = s1_3;
        }
        __syncthreads();
        if (kw == 0) {
            const int c0 = tid4 * 2;
            const int c1 = c0 + 1;
            const int c8 = 8 + c0;
            const int c9 = c8 + 1;
            s_scores[hg][0][gid][c0]     = s0_0 + s_scores[hg][0][gid][c0]     + s_scores[hg][1][gid][c0]     + s_scores[hg][2][gid][c0];
            s_scores[hg][0][gid][c1]     = s0_1 + s_scores[hg][0][gid][c1]     + s_scores[hg][1][gid][c1]     + s_scores[hg][2][gid][c1];
            s_scores[hg][0][gid + 8][c0] = s0_2 + s_scores[hg][0][gid + 8][c0] + s_scores[hg][1][gid + 8][c0] + s_scores[hg][2][gid + 8][c0];
            s_scores[hg][0][gid + 8][c1] = s0_3 + s_scores[hg][0][gid + 8][c1] + s_scores[hg][1][gid + 8][c1] + s_scores[hg][2][gid + 8][c1];
            s_scores[hg][0][gid][c8]     = s1_0 + s_scores[hg][0][gid][c8]     + s_scores[hg][1][gid][c8]     + s_scores[hg][2][gid][c8];
            s_scores[hg][0][gid][c9]     = s1_1 + s_scores[hg][0][gid][c9]     + s_scores[hg][1][gid][c9]     + s_scores[hg][2][gid][c9];
            s_scores[hg][0][gid + 8][c8] = s1_2 + s_scores[hg][0][gid + 8][c8] + s_scores[hg][1][gid + 8][c8] + s_scores[hg][2][gid + 8][c8];
            s_scores[hg][0][gid + 8][c9] = s1_3 + s_scores[hg][0][gid + 8][c9] + s_scores[hg][1][gid + 8][c9] + s_scores[hg][2][gid + 8][c9];
        }
        __syncthreads();

        // 4. Online FP32 Softmax -> exact BF16 P[64, 16]
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int h_abs = pass * 32 + (tid >> 4);
            const int hg_s  = h_abs >> 4;
            const int h_sub = h_abs & 15;
            const int j     = tid & 15;
            const float dot = s_scores[hg_s][0][h_sub][j] * scale;
            const bool valid = (j < rem) && (s_valid[j] != 0u);
            const float masked = valid ? dot : -1e30f;

            float tile_max = masked;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                tile_max = fmaxf(tile_max, __shfl_xor_sync(0xFFFFFFFFu, tile_max, off, 16));
            }
            const float m_old = s_m[h_abs];
            const float m_new = fmaxf(m_old, tile_max);
            const float alpha = (m_new > m_old) ? exp2f(m_old - m_new) : 1.0f;
            const float p_val = valid ? exp2f(dot - m_new) : 0.0f;
            s_p[h_abs][j] = __float2bfloat16(p_val);

            float p_sum = p_val;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                p_sum += __shfl_xor_sync(0xFFFFFFFFu, p_sum, off, 16);
            }
            if (j == 0) {
                s_m[h_abs]     = m_new;
                s_l[h_abs]     = fmaf(s_l[h_abs], alpha, p_sum);
                s_alpha[h_abs] = alpha;
            }
        }
        __syncthreads();

        // 5. Pure BF16 P * V overlapped with 1-tile-ahead KV global prefetch into registers (0 extra SMEM!)
        {
            const float alpha0 = s_alpha[hr0];
            const float alpha1 = s_alpha[hr1];
            const bool need_sc = (__any_sync(0xFFFFFFFFu, alpha0 != 1.0f || alpha1 != 1.0f) != 0);
            const uint32_t p0 = *reinterpret_cast<const uint32_t*>(&s_p[hr0][tid4 * 2]);
            const uint32_t p1 = *reinterpret_cast<const uint32_t*>(&s_p[hr1][tid4 * 2]);
            const uint32_t p2 = *reinterpret_cast<const uint32_t*>(&s_p[hr0][tid4 * 2 + 8]);
            const uint32_t p3 = *reinterpret_cast<const uint32_t*>(&s_p[hr1][tid4 * 2 + 8]);

            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int nt0 = ni << 1;
                const int nt1 = nt0 + 1;
                const int c8  = c8_start + nt0;
                uint32_t b0_0, b1_0, b0_1, b1_1;
                csa_ldmatrix_x4_trans(b0_0, b1_0, b0_1, b1_1, &s_kv[v_ld_r][((c8 + v_ld_c8_off) ^ v_ld_swz) << 3]);
                if (need_sc) {
                    o[nt0][0] *= alpha0; o[nt0][1] *= alpha0;
                    o[nt0][2] *= alpha1; o[nt0][3] *= alpha1;
                    o[nt1][0] *= alpha0; o[nt1][1] *= alpha0;
                    o[nt1][2] *= alpha1; o[nt1][3] *= alpha1;
                }
                mma_m16n8k16_f32_bf16(o[nt0][0], o[nt0][1], o[nt0][2], o[nt0][3], p0, p1, p2, p3, b0_0, b1_0);
                mma_m16n8k16_f32_bf16(o[nt1][0], o[nt1][1], o[nt1][2], o[nt1][3], p0, p1, p2, p3, b0_1, b1_1);
            }
            if (k0 + 16 < total_keys) {
                prefetch_kv_tile(k0 + 16, cur_kv0, cur_kv1, cur_vld);
            }
            #pragma unroll
            for (int ni = 4; ni < 8; ++ni) {
                const int nt0 = ni << 1;
                const int nt1 = nt0 + 1;
                const int c8  = c8_start + nt0;
                uint32_t b0_0, b1_0, b0_1, b1_1;
                csa_ldmatrix_x4_trans(b0_0, b1_0, b0_1, b1_1, &s_kv[v_ld_r][((c8 + v_ld_c8_off) ^ v_ld_swz) << 3]);
                if (need_sc) {
                    o[nt0][0] *= alpha0; o[nt0][1] *= alpha0;
                    o[nt0][2] *= alpha1; o[nt0][3] *= alpha1;
                    o[nt1][0] *= alpha0; o[nt1][1] *= alpha0;
                    o[nt1][2] *= alpha1; o[nt1][3] *= alpha1;
                }
                mma_m16n8k16_f32_bf16(o[nt0][0], o[nt0][1], o[nt0][2], o[nt0][3], p0, p1, p2, p3, b0_0, b1_0);
                mma_m16n8k16_f32_bf16(o[nt1][0], o[nt1][1], o[nt1][2], o[nt1][3], p0, p1, p2, p3, b0_1, b1_1);
            }
        }
        __syncthreads();
    }

    const float inv_l0 = __frcp_rn(s_l[hr0]);
    const float inv_l1 = __frcp_rn(s_l[hr1]);
    if constexpr (EMIT_WOA_FP8) {
        // Round exact pure-BF16 attention output into bank-conflict-free s_out[64][520] (66,560 B < 96,256 B!)
        __nv_bfloat16 (*s_out)[520] = reinterpret_cast<__nv_bfloat16 (*)[520]>(smem_raw);
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            float r0 = o[nt][0] * inv_l0;
            float r1 = o[nt][1] * inv_l0;
            float r2 = o[nt][2] * inv_l1;
            float r3 = o[nt][3] * inv_l1;
            if (kw == 3 && nt >= 8) {
                const int rope_pair = (nt - 8) * 4 + tid4;
                const float s = s_sin[rope_pair], c = s_cos[rope_pair];
                float nr0 = r0 * c + r1 * s, nr1 = -r0 * s + r1 * c;
                float nr2 = r2 * c + r3 * s, nr3 = -r2 * s + r3 * c;
                r0 = nr0; r1 = nr1; r2 = nr2; r3 = nr3;
            }
            const int col = n_start + nt * 8 + tid4 * 2;
            *reinterpret_cast<__nv_bfloat162*>(&s_out[hr0][col]) = __floats2bfloat162_rn(r0, r1);
            *reinterpret_cast<__nv_bfloat162*>(&s_out[hr1][col]) = __floats2bfloat162_rn(r2, r3);
        }
        __syncthreads();
        // Exact Block-32 MXFP8 act_quant for checkpoint-native MXFP8 wo_a (64 heads x 16 blks = 1024 blks across 128 groups!)
        const size_t q_g_stride  = static_cast<size_t>(M) * 4096;
        const size_t sf_g_stride = static_cast<size_t>(m_pad) * 128;
        const int grp = tid >> 2;
        const int sub = tid & 3;
        #pragma unroll
        for (int blk = grp; blk < 1024; blk += 128) {
            const int hr    = blk >> 4;            // 0..63
            const int kb_h  = blk & 15;            // 0..15
            const int g     = hr >> 3;             // 0..7 global o_group
            const int h_g   = hr & 7;              // 0..7 head within group
            const int kb_g  = (h_g << 4) + kb_h;   // 0..127 block-32 within K_g=4096
            const int col_g = (kb_g << 5) + (sub << 3);
            const float4 v4 = *reinterpret_cast<const float4*>(&s_out[hr][(kb_h << 5) + (sub << 3)]);
            uint32_t sf;
            uint2 q8 = csa_quant_bf16x8_to_e4m3(v4, sf);
            uint8_t* dst_q = woa_q_base + static_cast<size_t>(g) * q_g_stride + static_cast<size_t>(m) * 4096 + col_g;
            asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};" :: "l"(dst_q), "r"(q8.x), "r"(q8.y) : "memory");
            if (sub == 0) {
                csa_st_cs_u8(&woa_sf_base[static_cast<size_t>(g) * sf_g_stride + csa_sf_swizzle_idx(m, kb_g, 128)], static_cast<uint8_t>(sf));
            }
        }
    } else {
        __nv_bfloat16* out_row0 = out_bf16 + (static_cast<size_t>(m) * 64 + hr0) * kHeadDim;
        __nv_bfloat16* out_row1 = out_bf16 + (static_cast<size_t>(m) * 64 + hr1) * kHeadDim;
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            float r0 = o[nt][0] * inv_l0;
            float r1 = o[nt][1] * inv_l0;
            float r2 = o[nt][2] * inv_l1;
            float r3 = o[nt][3] * inv_l1;
            if (kw == 3 && nt >= 8) {
                const int rope_pair = (nt - 8) * 4 + tid4;
                const float s = s_sin[rope_pair], c = s_cos[rope_pair];
                float nr0 = r0 * c + r1 * s, nr1 = -r0 * s + r1 * c;
                float nr2 = r2 * c + r3 * s, nr3 = -r2 * s + r3 * c;
                r0 = nr0; r1 = nr1; r2 = nr2; r3 = nr3;
            }
            const int col = n_start + nt * 8 + tid4 * 2;
            *reinterpret_cast<__nv_bfloat162*>(out_row0 + col) = __floats2bfloat162_rn(r0, r1);
            *reinterpret_cast<__nv_bfloat162*>(out_row1 + col) = __floats2bfloat162_rn(r2, r3);
        }
    }
}
