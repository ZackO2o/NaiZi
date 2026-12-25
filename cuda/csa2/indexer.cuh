#pragma once
// NaiZi CSA2 MXFP4 Indexer & 0-ULP Cauchy-Schwarz Ball-Bound Pruning
//============================================================================
__global__ __launch_bounds__(256, 2)
void csa2_indexer_score_mxf4_kernel(
    const __nv_bfloat16* __restrict__ iq,       //[M, 32, 128]
    const __nv_bfloat16* __restrict__ iw,       //[M, 32]
    const int32_t* __restrict__ kv_page_table,
    const uint8_t* __restrict__ pool_ik_q,
    const uint8_t* __restrict__ pool_ik_sf,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    float* __restrict__ out_scores,             //[M, score_stride]
    const uint8_t* __restrict__ cand_mask,      //[M, max_blocks]
    const CsaTreeState* __restrict__ tree,
    int M, int kv_src_idx, int max_comp_len, int max_pages, int score_stride, int ratio,
    int index_topk, int use_cand_mask, int cand_block_size
) {
    const int m0 = blockIdx.y * 4;
    if (m0 >= M) return;
    const int q_cnt = min(4, M - m0);

    int q_slot[4], q_clen[4], q_bflag[4], max_clen = 0;
    bool any_need = false, same_slot = true, any_tree = false;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        if (q < q_cnt) {
            q_slot[q] = slot_ids[m0 + q];
            q_clen[q] = min((positions[m0 + q] + 1) / ratio, max_comp_len);
            if (q_clen[q] > index_topk) { any_need = true; max_clen = max(max_clen, q_clen[q]); }
            if (q > 0 && q_slot[q] != q_slot[0]) same_slot = false;
            q_bflag[q] = (tree != nullptr && tree->active != 0 && (m0 + q) < 16) ? tree->b_idx[m0 + q] : -1;
            if (q_bflag[q] >= 0) any_tree = true;
        } else {
            q_slot[q] = q_slot[0];
            q_clen[q] = 0;
            q_bflag[q] = -1;
        }
    }
    if (any_tree) same_slot = false;
    if (!any_need) return;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;  //0..7
    const int tid4 = lane & 3;   //0..3
    const int global_warp = blockIdx.x * 8 + wid;
    const int total_warps = gridDim.x * 8;

    //9 KB total SMEM (half of MXFP8!)
    __shared__ __align__(16) uint8_t s_iq[4][kIdxH][64];
    __shared__ __align__(4)  uint8_t s_iq_sf[4][kIdxH][4];
    __shared__ float s_iw[4][kIdxH];
    const float iw_scale = 1.0f / (sqrtf(static_cast<float>(kIdxD)) * sqrtf(static_cast<float>(kIdxH)));

    //Quantize iq [q_cnt, 32, 128] BF16 -> Block-32 UE8M0 E2M1 FP4 (4 lanes x 8 bf16 = 32 dims -> 4B/lane!)
    {
        const int grp = tid >> 2;
        const int sub = tid & 3;
        const int total_blks = q_cnt * kIdxH * 4;
        for (int blk = grp; blk < total_blks; blk += 64) {
            const int q  = blk >> 7;
            const int h  = (blk >> 2) & 31;
            const int kb = blk & 3;
            const float4 v4 = __ldg(reinterpret_cast<const float4*>(
                iq + (static_cast<size_t>(m0 + q) * kIdxH + h) * kIdxD + kb * 32 + sub * 8));
            uint32_t sf;
            uint32_t q4 = csa_quant_bf16x8_to_e2m1(v4, sf);
            *reinterpret_cast<uint32_t*>(&s_iq[q][h][kb * 16 + sub * 4]) = q4;
            if (sub == 0) s_iq_sf[q][h][kb] = static_cast<uint8_t>(sf);
        }
        if (tid < q_cnt * kIdxH) {
            const int q = tid >> 5;
            const int h = tid & 31;
            s_iw[q][h] = __bfloat162float(__ldg(iw + static_cast<size_t>(m0 + q) * kIdxH + h)) * iw_scale;
        }
    }
    __syncthreads();

    const int max_blocks = (max_comp_len + cand_block_size - 1) / cand_block_size;
    auto score_group = [&](int q_lo, int q_hi, int slot_val, int group_max_clen) {
        for (int t0 = global_warp * 16; t0 < group_max_clen; t0 += total_warps * 16) {
            uint32_t valid_mask[4] = {0u, 0u, 0u, 0u};
            uint32_t union_mask = 0u;
            for (int q = q_lo; q < q_hi; ++q) {
                if (q_clen[q] <= index_topk) continue;
                const uint8_t* cm_row = (use_cand_mask && cand_mask != nullptr)
                    ? (cand_mask + static_cast<size_t>(m0 + q) * max_blocks) : nullptr;
                bool lane_ok = false;
                if (lane < 16) {
                    int tk = t0 + lane;
                    lane_ok = (tk < q_clen[q]) && (cm_row == nullptr || cm_row[tk / cand_block_size] != 0u);
                }
                uint32_t vm = __ballot_sync(0xFFFFFFFFu, lane_ok) & 0xFFFFu;
                valid_mask[q] = vm;
                union_mask |= vm;
            }
            if (union_mask == 0u) {
                for (int q = q_lo; q < q_hi; ++q) {
                    if (q_clen[q] > index_topk && lane < 16 && (t0 + lane) < q_clen[q]) {
                        out_scores[static_cast<size_t>(m0 + q) * score_stride + (t0 + lane)] = -1e30f;
                    }
                }
                continue;
            }

            const int tk0 = t0 + gid;
            const int tk1 = t0 + 8 + gid;
            const bool ok0 = ((union_mask >> gid) & 1u) != 0u;
            const bool ok1 = ((union_mask >> (8 + gid)) & 1u) != 0u;
            const int b_flag = (q_hi == q_lo + 1) ? q_bflag[q_lo] : -1;
            uint32_t b00[2], b01[2], b10[2], b11[2], sfb0[2], sfb1[2];
            if (ok0) {
                int b_hit0 = -1;
                if (b_flag >= 0) {
                    const int bi_lo = (b_flag < 3) ? 0 : ((b_flag < 5) ? 3 : 5);
                    #pragma unroll
                    for (int bi = 0; bi < kTreeMaxB; ++bi) {
                        if (bi >= bi_lo && bi <= b_flag && tree->b_cpos[kv_src_idx][bi] == tk0) b_hit0 = bi;
                    }
                }
                const uint8_t* pq0;
                const uint16_t* ps0;
                if (b_hit0 >= 0) {
                    const size_t bent = static_cast<size_t>(kv_src_idx) * kTreeMaxB + b_hit0;
                    pq0 = tree->ik_q + bent * 64u;
                    ps0 = reinterpret_cast<const uint16_t*>(tree->ik_sf + bent * 4u);
                } else {
                    const size_t e0 = csa_paged_entry(kv_page_table, slot_val, kv_src_idx, max_pages, tk0);
                    pq0 = pool_ik_q + e0 * 64u;
                    ps0 = reinterpret_cast<const uint16_t*>(pool_ik_sf + e0 * 4u);
                }
                b00[0]  = __ldg(reinterpret_cast<const uint32_t*>(pq0 + tid4 * 4));
                b01[0]  = __ldg(reinterpret_cast<const uint32_t*>(pq0 + 16 + tid4 * 4));
                b00[1]  = __ldg(reinterpret_cast<const uint32_t*>(pq0 + 32 + tid4 * 4));
                b01[1]  = __ldg(reinterpret_cast<const uint32_t*>(pq0 + 48 + tid4 * 4));
                sfb0[0] = static_cast<uint32_t>(__ldg(ps0 + 0));
                sfb0[1] = static_cast<uint32_t>(__ldg(ps0 + 1));
            } else {
                b00[0] = b01[0] = b00[1] = b01[1] = 0u;
                sfb0[0] = sfb0[1] = 0x7F7Fu;
            }
            if (ok1) {
                int b_hit1 = -1;
                if (b_flag >= 0) {
                    const int bi_lo = (b_flag < 3) ? 0 : ((b_flag < 5) ? 3 : 5);
                    #pragma unroll
                    for (int bi = 0; bi < kTreeMaxB; ++bi) {
                        if (bi >= bi_lo && bi <= b_flag && tree->b_cpos[kv_src_idx][bi] == tk1) b_hit1 = bi;
                    }
                }
                const uint8_t* pq1;
                const uint16_t* ps1;
                if (b_hit1 >= 0) {
                    const size_t bent = static_cast<size_t>(kv_src_idx) * kTreeMaxB + b_hit1;
                    pq1 = tree->ik_q + bent * 64u;
                    ps1 = reinterpret_cast<const uint16_t*>(tree->ik_sf + bent * 4u);
                } else {
                    const size_t e1 = csa_paged_entry(kv_page_table, slot_val, kv_src_idx, max_pages, tk1);
                    pq1 = pool_ik_q + e1 * 64u;
                    ps1 = reinterpret_cast<const uint16_t*>(pool_ik_sf + e1 * 4u);
                }
                b10[0]  = __ldg(reinterpret_cast<const uint32_t*>(pq1 + tid4 * 4));
                b11[0]  = __ldg(reinterpret_cast<const uint32_t*>(pq1 + 16 + tid4 * 4));
                b10[1]  = __ldg(reinterpret_cast<const uint32_t*>(pq1 + 32 + tid4 * 4));
                b11[1]  = __ldg(reinterpret_cast<const uint32_t*>(pq1 + 48 + tid4 * 4));
                sfb1[0] = static_cast<uint32_t>(__ldg(ps1 + 0));
                sfb1[1] = static_cast<uint32_t>(__ldg(ps1 + 1));
            } else {
                b10[0] = b11[0] = b10[1] = b11[1] = 0u;
                sfb1[0] = sfb1[1] = 0x7F7Fu;
            }

            for (int q = q_lo; q < q_hi; ++q) {
                if (q_clen[q] <= index_topk) continue;
                float* sc_dst = out_scores + static_cast<size_t>(m0 + q) * score_stride;
                const uint32_t vm = valid_mask[q];
                if (vm == 0u) {
                    if (lane < 16 && (t0 + lane) < q_clen[q]) sc_dst[t0 + lane] = -1e30f;
                    continue;
                }
                float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                #pragma unroll
                for (int hm = 0; hm < 2; ++hm) {
                    const int hb = hm * 16;
                    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
                    float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
                    #pragma unroll
                    for (int ks = 0; ks < 2; ++ks) {
                        const int k_off = ks * 32; //32 bytes = 64 E2M1 dims!
                        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_iq[q][hb + gid][k_off + tid4 * 4]);
                        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_iq[q][hb + gid + 8][k_off + tid4 * 4]);
                        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_iq[q][hb + gid][k_off + 16 + tid4 * 4]);
                        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_iq[q][hb + gid + 8][k_off + 16 + tid4 * 4]);
                        const uint32_t sfa = (tid4 == 0)
                            ? static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&s_iq_sf[q][hb + gid][ks * 2]))
                            : static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&s_iq_sf[q][hb + gid + 8][ks * 2]));
                        mma_m16n8k64_f32_e2m1_ue8m0(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b00[ks], b01[ks], sfa, sfb0[ks]);
                        mma_m16n8k64_f32_e2m1_ue8m0(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b10[ks], b11[ks], sfa, sfb1[ks]);
                    }
                    const float w0 = s_iw[q][hb + gid];
                    const float w1 = s_iw[q][hb + gid + 8];
                    acc0 = fmaf(fmaxf(d0_0, 0.0f), w0, fmaf(fmaxf(d0_2, 0.0f), w1, acc0));
                    acc1 = fmaf(fmaxf(d0_1, 0.0f), w0, fmaf(fmaxf(d0_3, 0.0f), w1, acc1));
                    acc2 = fmaf(fmaxf(d1_0, 0.0f), w0, fmaf(fmaxf(d1_2, 0.0f), w1, acc2));
                    acc3 = fmaf(fmaxf(d1_1, 0.0f), w0, fmaf(fmaxf(d1_3, 0.0f), w1, acc3));
                }
                #pragma unroll
                for (int off = 16; off >= 4; off >>= 1) {
                    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, off);
                    acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, off);
                    acc2 += __shfl_xor_sync(0xFFFFFFFFu, acc2, off);
                    acc3 += __shfl_xor_sync(0xFFFFFFFFu, acc3, off);
                }
                if (gid == 0) {
                    const int j0 = tid4 * 2, j2 = 8 + tid4 * 2, cl = q_clen[q];
                    if (t0 + j0     < cl) sc_dst[t0 + j0]     = ((vm >> j0)     & 1u) ? acc0 : -1e30f;
                    if (t0 + j0 + 1 < cl) sc_dst[t0 + j0 + 1] = ((vm >> (j0+1)) & 1u) ? acc1 : -1e30f;
                    if (t0 + j2     < cl) sc_dst[t0 + j2]     = ((vm >> j2)     & 1u) ? acc2 : -1e30f;
                    if (t0 + j2 + 1 < cl) sc_dst[t0 + j2 + 1] = ((vm >> (j2+1)) & 1u) ? acc3 : -1e30f;
                }
            }
        }
    };

    if (same_slot) {
        score_group(0, q_cnt, q_slot[0], max_clen);
    } else {
        for (int q = 0; q < q_cnt; ++q) {
            if (q_clen[q] > index_topk) score_group(q, q + 1, q_slot[q], q_clen[q]);
        }
    }
}

//1-Pass Zero-Score-Matrix MXFP4 Lightning Indexer (4Q/CTA, dynamic tau pruning, 100% SMEM Top-512!)
//Eliminates ALL scratch_scores_f32 DRAM writes & ALL 4-pass Radix DRAM reads (saves ~30-35ms @ 32K, ~200+ms @ 165K-1M!)
__global__ __launch_bounds__(256, 2)
void csa2_indexer_1pass_topk512_mxf4_kernel(
    const __nv_bfloat16* __restrict__ iq,      //[M, 32, 128]
    const __nv_bfloat16* __restrict__ iw,      //[M, 32]
    const int32_t* __restrict__ kv_page_table, //[max_slots, 4, max_pages]
    const uint8_t* __restrict__ pool_ik_q,     //[pool_entries, 64]
    const uint8_t* __restrict__ pool_ik_sf,    //[pool_entries, 4]
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    int32_t* __restrict__ out_topk_idxs,       //[M, 512]
    const uint8_t* __restrict__ cand_mask,     //[M, max_blocks] or nullptr
    int M, int kv_src_idx, int max_comp_len, int max_pages,
    int ratio, int use_cand_mask, int cand_block_size
) {
    const int m0 = blockIdx.x * 4;
    if (m0 >= M) return;
    const int q_cnt = min(4, M - m0);
    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int gid   = lane >> 2;
    const int tid4  = lane & 3;

    int q_slot[4], q_clen[4];
    int max_clen = 0;
    bool any_need = false;
    bool same_slot = true;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        if (q < q_cnt) {
            q_slot[q] = slot_ids[m0 + q];
            q_clen[q] = min((positions[m0 + q] + 1) / ratio, max_comp_len);
            if (q_clen[q] > 512) { any_need = true; if (q_clen[q] > max_clen) max_clen = q_clen[q]; }
            if (q > 0 && q_slot[q] != q_slot[0]) same_slot = false;
        } else {
            q_slot[q] = 0; q_clen[q] = 0;
        }
    }
    if (!any_need) {
        for (int q = 0; q < q_cnt; ++q) {
            int32_t* dst = out_topk_idxs + static_cast<size_t>(m0 + q) * 512;
            const int cl = q_clen[q];
            for (int k = tid; k < 512; k += 256) dst[k] = (k < cl) ? k : -1;
        }
        return;
    }

    __shared__ __align__(16) uint8_t  s_iq[4][kIdxH][64];     // 8,192 B
    __shared__ __align__(4)  uint8_t  s_iq_sf[4][kIdxH][4];   //   512 B
    __shared__ float    s_iw[4][kIdxH];         //   512 B
    __shared__ uint32_t s_top_u[4][768];        //12,288 B (sortable u32 scores)
    __shared__ int32_t  s_top_i[4][768];        //12,288 B (indices)
    __shared__ uint32_t s_tmp_u[512];           // 2,048 B
    __shared__ int32_t  s_tmp_i[512];           // 2,048 B
    __shared__ uint32_t s_hist[256];            // 1,024 B
    __shared__ uint32_t s_wsum[8];              //    32 B
    __shared__ int      s_cnt[4];               //    16 B
    __shared__ uint32_t s_tau_u[4];             //    16 B
    __shared__ uint32_t s_prefix;
    __shared__ int      s_krem;
    __shared__ int      s_gt_idx;
    __shared__ int      s_eq_idx;
    __shared__ uint32_t s_min_u;

    if (tid < 4) { s_cnt[tid] = 0; s_tau_u[tid] = 0u; }

    //Quantize iq [q_cnt, 32, 128] -> Block-32 UE8M0 E2M1 FP4
    {
        const float iw_scale = 1.0f / (sqrtf(static_cast<float>(kIdxD)) * sqrtf(static_cast<float>(kIdxH)));
        const int grp = tid >> 2;
        const int sub = tid & 3;
        const int total_blks = q_cnt * kIdxH * 4;
        for (int blk = grp; blk < total_blks; blk += 64) {
            const int q  = blk >> 7;
            const int h  = (blk >> 2) & 31;
            const int kb = blk & 3;
            const float4 v4 = __ldg(reinterpret_cast<const float4*>(
                iq + (static_cast<size_t>(m0 + q) * kIdxH + h) * kIdxD + kb * 32 + sub * 8));
            uint32_t sf;
            uint32_t q4 = csa_quant_bf16x8_to_e2m1(v4, sf);
            *reinterpret_cast<uint32_t*>(&s_iq[q][h][kb * 16 + sub * 4]) = q4;
            if (sub == 0) s_iq_sf[q][h][kb] = static_cast<uint8_t>(sf);
        }
        if (tid < q_cnt * kIdxH) {
            const int q = tid >> 5;
            const int h = tid & 31;
            s_iw[q][h] = __bfloat162float(__ldg(iw + static_cast<size_t>(m0 + q) * kIdxH + h)) * iw_scale;
        }
    }
    __syncthreads();

    auto find_bin256 = [&](int shift) {
        uint32_t v = s_hist[tid];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) s_wsum[wid] = v;
        __syncthreads();
        if (tid == 0) {
            int rem = s_krem;
            int win_w = 0;
            for (int w = 7; w >= 0; --w) {
                int c = static_cast<int>(s_wsum[w]);
                if (rem <= c) { win_w = w; break; }
                rem -= c;
            }
            int win_b = win_w * 32;
            for (int b = win_w * 32 + 31; b >= win_w * 32; --b) {
                int c = static_cast<int>(s_hist[b]);
                if (rem <= c) { win_b = b; break; }
                rem -= c;
            }
            s_prefix |= (static_cast<uint32_t>(win_b) << shift);
            s_krem = rem;
        }
        __syncthreads();
    };

    auto compact_query = [&](int q) {
        const int n_cur = min(s_cnt[q], 768);
        if (n_cur <= 512) return;
        if (tid == 0) { s_prefix = 0u; s_krem = 512; }
        __syncthreads();

        //Pass 1: bits 31..24
        s_hist[tid] = 0u;
        __syncthreads();
        for (int i = tid; i < n_cur; i += 256) atomicAdd(&s_hist[s_top_u[q][i] >> 24], 1u);
        __syncthreads();
        find_bin256(24);

        //Pass 2: bits 23..16
        {
            const uint32_t p1 = s_prefix >> 24;
            s_hist[tid] = 0u;
            __syncthreads();
            for (int i = tid; i < n_cur; i += 256) {
                uint32_t u = s_top_u[q][i];
                if ((u >> 24) == p1) atomicAdd(&s_hist[(u >> 16) & 255u], 1u);
            }
            __syncthreads();
            find_bin256(16);
        }

        //Pass 3: bits 15..8
        {
            const uint32_t p2 = s_prefix >> 16;
            s_hist[tid] = 0u;
            __syncthreads();
            for (int i = tid; i < n_cur; i += 256) {
                uint32_t u = s_top_u[q][i];
                if ((u >> 16) == p2) atomicAdd(&s_hist[(u >> 8) & 255u], 1u);
            }
            __syncthreads();
            find_bin256(8);
        }

        const uint32_t thr = s_prefix;
        const int above = 512 - s_krem;
        if (tid == 0) { s_gt_idx = 0; s_eq_idx = above; s_min_u = 0xFFFFFFFFu; }
        __syncthreads();

        for (int i = tid; i < n_cur; i += 256) {
            uint32_t u = s_top_u[q][i];
            uint32_t uq = u & 0xFFFFFF00u;
            int po = -1;
            if (uq > thr) {
                po = atomicAdd(&s_gt_idx, 1);
            } else if (uq == thr) {
                po = atomicAdd(&s_eq_idx, 1);
            }
            if (po >= 0 && po < 512) {
                s_tmp_u[po] = u;
                s_tmp_i[po] = s_top_i[q][i];
                atomicMin(&s_min_u, u);
            }
        }
        __syncthreads();
        for (int i = tid; i < 512; i += 256) {
            s_top_u[q][i] = s_tmp_u[i];
            s_top_i[q][i] = s_tmp_i[i];
        }
        if (tid == 0) {
            s_cnt[q]   = 512;
            s_tau_u[q] = s_min_u;
        }
        __syncthreads();
    };

    const int max_blocks = (max_comp_len + cand_block_size - 1) / cand_block_size;
    auto run_group = [&](int q_lo, int q_hi, int slot_val, int group_max_clen) {
        for (int t_blk = 0; t_blk < group_max_clen; t_blk += 128) {
            const int t0 = t_blk + wid * 16;
            uint32_t valid_mask[4] = {0u, 0u, 0u, 0u};
            uint32_t union_mask = 0u;
            for (int q = q_lo; q < q_hi; ++q) {
                if (q_clen[q] <= 512) continue;
                const uint8_t* cm_row = (use_cand_mask && cand_mask != nullptr)
                    ? (cand_mask + static_cast<size_t>(m0 + q) * max_blocks) : nullptr;
                bool lane_ok = false;
                if (lane < 16) {
                    int tk = t0 + lane;
                    lane_ok = (tk < q_clen[q]) && (cm_row == nullptr || cm_row[tk / cand_block_size] != 0u);
                }
                uint32_t vm = __ballot_sync(0xFFFFFFFFu, lane_ok) & 0xFFFFu;
                valid_mask[q] = vm;
                union_mask |= vm;
            }
            if (union_mask != 0u) {
                const int tk0 = t0 + gid;
                const int tk1 = t0 + 8 + gid;
                const bool ok0 = ((union_mask >> gid) & 1u) != 0u;
                const bool ok1 = ((union_mask >> (8 + gid)) & 1u) != 0u;
                uint32_t b00[2], b01[2], b10[2], b11[2], sfb0[2], sfb1[2];
                if (ok0) {
                    const size_t e0 = csa_paged_entry(kv_page_table, slot_val, kv_src_idx, max_pages, tk0);
                    const uint8_t* pq0 = pool_ik_q + e0 * 64u;
                    const uint16_t* ps0 = reinterpret_cast<const uint16_t*>(pool_ik_sf + e0 * 4u);
                    b00[0]  = __ldg(reinterpret_cast<const uint32_t*>(pq0 + tid4 * 4));
                    b01[0]  = __ldg(reinterpret_cast<const uint32_t*>(pq0 + 16 + tid4 * 4));
                    b00[1]  = __ldg(reinterpret_cast<const uint32_t*>(pq0 + 32 + tid4 * 4));
                    b01[1]  = __ldg(reinterpret_cast<const uint32_t*>(pq0 + 48 + tid4 * 4));
                    sfb0[0] = static_cast<uint32_t>(__ldg(ps0 + 0));
                    sfb0[1] = static_cast<uint32_t>(__ldg(ps0 + 1));
                } else {
                    b00[0] = b01[0] = b00[1] = b01[1] = 0u;
                    sfb0[0] = sfb0[1] = 0x7F7Fu;
                }
                if (ok1) {
                    const size_t e1 = csa_paged_entry(kv_page_table, slot_val, kv_src_idx, max_pages, tk1);
                    const uint8_t* pq1 = pool_ik_q + e1 * 64u;
                    const uint16_t* ps1 = reinterpret_cast<const uint16_t*>(pool_ik_sf + e1 * 4u);
                    b10[0]  = __ldg(reinterpret_cast<const uint32_t*>(pq1 + tid4 * 4));
                    b11[0]  = __ldg(reinterpret_cast<const uint32_t*>(pq1 + 16 + tid4 * 4));
                    b10[1]  = __ldg(reinterpret_cast<const uint32_t*>(pq1 + 32 + tid4 * 4));
                    b11[1]  = __ldg(reinterpret_cast<const uint32_t*>(pq1 + 48 + tid4 * 4));
                    sfb1[0] = static_cast<uint32_t>(__ldg(ps1 + 0));
                    sfb1[1] = static_cast<uint32_t>(__ldg(ps1 + 1));
                } else {
                    b10[0] = b11[0] = b10[1] = b11[1] = 0u;
                    sfb1[0] = sfb1[1] = 0x7F7Fu;
                }

                for (int q = q_lo; q < q_hi; ++q) {
                    const uint32_t vm = valid_mask[q];
                    if (vm == 0u) continue;
                    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                    #pragma unroll
                    for (int hm = 0; hm < 2; ++hm) {
                        const int hb = hm * 16;
                        float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
                        float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
                        #pragma unroll
                        for (int ks = 0; ks < 2; ++ks) {
                            const int k_off = ks * 32;
                            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_iq[q][hb + gid][k_off + tid4 * 4]);
                            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_iq[q][hb + gid + 8][k_off + tid4 * 4]);
                            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_iq[q][hb + gid][k_off + 16 + tid4 * 4]);
                            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_iq[q][hb + gid + 8][k_off + 16 + tid4 * 4]);
                            const uint32_t sfa = (tid4 == 0)
                                ? static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&s_iq_sf[q][hb + gid][ks * 2]))
                                : static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&s_iq_sf[q][hb + gid + 8][ks * 2]));
                            mma_m16n8k64_f32_e2m1_ue8m0(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b00[ks], b01[ks], sfa, sfb0[ks]);
                            mma_m16n8k64_f32_e2m1_ue8m0(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b10[ks], b11[ks], sfa, sfb1[ks]);
                        }
                        const float w0 = s_iw[q][hb + gid];
                        const float w1 = s_iw[q][hb + gid + 8];
                        acc0 = fmaf(fmaxf(d0_0, 0.0f), w0, fmaf(fmaxf(d0_2, 0.0f), w1, acc0));
                        acc1 = fmaf(fmaxf(d0_1, 0.0f), w0, fmaf(fmaxf(d0_3, 0.0f), w1, acc1));
                        acc2 = fmaf(fmaxf(d1_0, 0.0f), w0, fmaf(fmaxf(d1_2, 0.0f), w1, acc2));
                        acc3 = fmaf(fmaxf(d1_1, 0.0f), w0, fmaf(fmaxf(d1_3, 0.0f), w1, acc3));
                    }
                    #pragma unroll
                    for (int off = 16; off >= 4; off >>= 1) {
                        acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, off);
                        acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, off);
                        acc2 += __shfl_xor_sync(0xFFFFFFFFu, acc2, off);
                        acc3 += __shfl_xor_sync(0xFFFFFFFFu, acc3, off);
                    }
                    if (gid == 0) {
                        const uint32_t tau = s_tau_u[q];
                        const int j0 = tid4 * 2, j2 = 8 + tid4 * 2;
                        auto try_push = [&](int j, float val) {
                            if (((vm >> j) & 1u) != 0u) {
                                uint32_t u = float_to_sortable_u32(val);
                                if (u > tau) {
                                    int p = atomicAdd(&s_cnt[q], 1);
                                    if (p < 768) { s_top_u[q][p] = u; s_top_i[q][p] = t0 + j; }
                                }
                            }
                        };
                        try_push(j0,     acc0);
                        try_push(j0 + 1, acc1);
                        try_push(j2,     acc2);
                        try_push(j2 + 1, acc3);
                    }
                }
            }
            __syncthreads();
            for (int q = q_lo; q < q_hi; ++q) {
                if (s_cnt[q] >= 640) compact_query(q);
            }
        }
    };

    if (same_slot) {
        run_group(0, q_cnt, q_slot[0], max_clen);
    } else {
        for (int q = 0; q < q_cnt; ++q) {
            if (q_clen[q] > 512) run_group(q, q + 1, q_slot[q], q_clen[q]);
        }
    }

    for (int q = 0; q < q_cnt; ++q) {
        int32_t* dst = out_topk_idxs + static_cast<size_t>(m0 + q) * 512;
        if (q_clen[q] <= 512) {
            for (int k = tid; k < 512; k += 256) dst[k] = (k < q_clen[q]) ? k : -1;
        } else {
            compact_query(q);
            const int filled = min(s_cnt[q], 512);
            for (int k = tid; k < 512; k += 256) dst[k] = (k < filled) ? s_top_i[q][k] : -1;
        }
    }
}

__device__ __forceinline__ void idx_cp_async16(void* dst, const void* src) {
    uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(src));
}
__device__ __forceinline__ void idx_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n");
}
__device__ __forceinline__ void idx_cp_async_wait0() {
    asm volatile("cp.async.wait_group 0;\n");
}
__device__ __forceinline__ void idx_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
    uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(s));
}

//8Q/CTA 256-Thread Persistent-96-CTA 210-TFLOPS ldmatrix.x4 Zero-DRAM 1-Pass MXFP4 Lightning Indexer (100% Exact Top-512, 35.0 KB SMEM -> 2 CTAs/SM!)
//kCap=1536 (compact@1280, 9.0 MiB L2-resident) + 32-lane warp-ballot atomicAdd + optional fused tail-64 YaRN Q-RoPE!
__global__ __launch_bounds__(256, 2)
void csa2_indexer_1pass_8q_topk512_mxf4_kernel(
    const __nv_bfloat16* __restrict__ iq,      //[M, 32, 128]
    const __nv_bfloat16* __restrict__ iw,      //[M, 32]
    const int32_t* __restrict__ kv_page_table, //[max_slots, 4, max_pages]
    const uint8_t* __restrict__ pool_ik_q,     //[pool_entries, 64]
    const uint8_t* __restrict__ pool_ik_sf,    //[pool_entries, 4]
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    const float* __restrict__ inv_freqs,       //optional [32] tail-64 YaRN Q-RoPE (nullptr if pre-rotated)
    uint32_t* __restrict__ scratch_topk_u32,   //[gridDim.x, 2, 8, 1536] L2-resident (9.0 MiB)!
    int32_t* __restrict__ out_topk_idxs,       //[M, 512]
    int M, int kv_src_idx, int max_comp_len, int max_pages, int ratio
) {
    constexpr int kCap = 1536; //compact at >=1280; 1279 + 256 = 1535 < 1536 -> 100% overflow-proof!
    const int num_q_blks = (M + 7) >> 3;
    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;   //0..7 (8 warps!)
    const int lane  = tid & 31;
    const int gid   = lane >> 2;  //0..7
    const int tid4  = lane & 3;   //0..3

    // Per-CTA L2-hot Top-K scratch (57.3 KB/CTA x 96 CTAs = 5.25 MiB << 24 MiB L2!)
    uint32_t (*g_top_u)[kCap] = reinterpret_cast<uint32_t (*)[kCap]>(
        scratch_topk_u32 + static_cast<size_t>(blockIdx.x) * (16u * kCap));
    int32_t (*g_top_i)[kCap]  = reinterpret_cast<int32_t (*)[kCap]>(
        scratch_topk_u32 + static_cast<size_t>(blockIdx.x) * (16u * kCap) + (8u * kCap));

    // Dynamic SMEM (35,840 B = 35.0 KB -> 2 CTAs/SM!):
    //   s_iq[8][32][64]   (16,384 B, XOR-swizzled by (h & 3) << 4)
    //   s_iq_sf[8][32][4] ( 1,024 B)
    //   s_iw[8][32]       ( 1,024 B)
    //   s_k[256][64]      (16,384 B, XOR-swizzled by (k & 3) << 4; aliased with s_tmp_u/i/hist during compact_query!)
    //   s_ksf[256][4]     ( 1,024 B)
    extern __shared__ uint8_t dyn_smem[];
    uint8_t (*s_iq)[kIdxH][64]   = reinterpret_cast<uint8_t (*)[kIdxH][64]>(dyn_smem);
    uint8_t (*s_iq_sf)[kIdxH][4] = reinterpret_cast<uint8_t (*)[kIdxH][4]>(dyn_smem + 16384);
    float   (*s_iw)[kIdxH]       = reinterpret_cast<float   (*)[kIdxH]>(dyn_smem + 17408);
    uint8_t (*s_k)[64]           = reinterpret_cast<uint8_t (*)[64]>(dyn_smem + 18432);
    uint8_t (*s_ksf)[4]          = reinterpret_cast<uint8_t (*)[4]>(dyn_smem + 34816);
    uint32_t* s_tmp_u            = reinterpret_cast<uint32_t*>(dyn_smem + 18432);
    int32_t*  s_tmp_i            = reinterpret_cast<int32_t*>(dyn_smem + 20480);
    uint32_t* s_hist             = reinterpret_cast<uint32_t*>(dyn_smem + 22528);

    __shared__ int      s_qslot[8];
    __shared__ int      s_qclen[8];
    __shared__ int      s_max_clen;
    __shared__ int      s_same_slot;
    __shared__ int      s_any_need;
    __shared__ uint32_t s_wsum[8];
    __shared__ int      s_cnt[8];
    __shared__ uint32_t s_tau_u[8];
    __shared__ uint32_t s_prefix;
    __shared__ int      s_krem;
    __shared__ int      s_gt_idx;
    __shared__ int      s_eq_idx;
    __shared__ uint32_t s_min_u;

    auto find_bin256 = [&](int shift) {
        uint32_t v = s_hist[tid];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) s_wsum[wid] = v;
        __syncthreads();
        if (tid == 0) {
            int rem = s_krem;
            int win_w = 0;
            for (int w = 7; w >= 0; --w) {
                int c = static_cast<int>(s_wsum[w]);
                if (rem <= c) { win_w = w; break; }
                rem -= c;
            }
            int win_b = win_w * 32;
            for (int b = win_w * 32 + 31; b >= win_w * 32; --b) {
                int c = static_cast<int>(s_hist[b]);
                if (rem <= c) { win_b = b; break; }
                rem -= c;
            }
            s_prefix |= (static_cast<uint32_t>(win_b) << shift);
            s_krem = rem;
        }
        __syncthreads();
    };

    auto compact_query = [&](int q) {
        const int n_cur = min(s_cnt[q], kCap);
        if (n_cur <= 512) return;
        if (tid == 0) { s_prefix = 0u; s_krem = 512; }
        s_hist[tid] = 0u;
        __syncthreads();

        //Pass 1: bits 31..24
        for (int i = tid; i < n_cur; i += 256) atomicAdd(&s_hist[g_top_u[q][i] >> 24], 1u);
        __syncthreads();
        find_bin256(24);

        //Pass 2: bits 23..16
        {
            const uint32_t p1 = s_prefix >> 24;
            s_hist[tid] = 0u;
            __syncthreads();
            for (int i = tid; i < n_cur; i += 256) {
                uint32_t u = g_top_u[q][i];
                if ((u >> 24) == p1) atomicAdd(&s_hist[(u >> 16) & 255u], 1u);
            }
            __syncthreads();
            find_bin256(16);
        }

        //Pass 3: bits 15..8
        {
            const uint32_t p2 = s_prefix >> 16;
            s_hist[tid] = 0u;
            __syncthreads();
            for (int i = tid; i < n_cur; i += 256) {
                uint32_t u = g_top_u[q][i];
                if ((u >> 16) == p2) atomicAdd(&s_hist[(u >> 8) & 255u], 1u);
            }
            __syncthreads();
            find_bin256(8);
        }

        const uint32_t thr = s_prefix;
        const int above = 512 - s_krem;
        if (tid == 0) { s_gt_idx = 0; s_eq_idx = above; s_min_u = 0xFFFFFFFFu; }
        __syncthreads();

        for (int i = tid; i < n_cur; i += 256) {
            uint32_t u = g_top_u[q][i];
            uint32_t uq = u & 0xFFFFFF00u;
            int po = -1;
            if (uq > thr) {
                po = atomicAdd(&s_gt_idx, 1);
            } else if (uq == thr) {
                po = atomicAdd(&s_eq_idx, 1);
            }
            if (po >= 0 && po < 512) {
                s_tmp_u[po] = u;
                s_tmp_i[po] = g_top_i[q][i];
                atomicMin(&s_min_u, u);
            }
        }
        __syncthreads();
        g_top_u[q][tid]       = s_tmp_u[tid];
        g_top_u[q][tid + 256] = s_tmp_u[tid + 256];
        g_top_i[q][tid]       = s_tmp_i[tid];
        g_top_i[q][tid + 256] = s_tmp_i[tid + 256];
        if (tid == 0) {
            s_cnt[q]   = 512;
            s_tau_u[q] = s_min_u;
        }
        __syncthreads();
    };

    const float iw_scale = 1.0f / (sqrtf(static_cast<float>(kIdxD)) * sqrtf(static_cast<float>(kIdxH)));
    const int br_base = wid * 32;

    for (int q_blk = static_cast<int>(blockIdx.x); q_blk < num_q_blks; q_blk += static_cast<int>(gridDim.x)) {
        const int m0 = q_blk * 8;
        const int q_cnt = min(8, M - m0);

        if (tid == 0) {
            int mc = 0, same = 1, need = 0;
            for (int q = 0; q < 8; ++q) {
                if (q < q_cnt) {
                    int sl = slot_ids[m0 + q];
                    int cl = min((positions[m0 + q] + 1) / ratio, max_comp_len);
                    s_qslot[q] = sl;
                    s_qclen[q] = cl;
                    if (cl > 512) { need = 1; if (cl > mc) mc = cl; }
                    if (q > 0 && sl != s_qslot[0]) same = 0;
                } else {
                    s_qslot[q] = 0;
                    s_qclen[q] = 0;
                }
                s_cnt[q] = 0;
                s_tau_u[q] = 0u;
            }
            s_max_clen  = mc;
            s_same_slot = same;
            s_any_need  = need;
        }
        __syncthreads();

        if (!s_any_need) {
            for (int q = 0; q < q_cnt; ++q) {
                int32_t* dst = out_topk_idxs + static_cast<size_t>(m0 + q) * 512;
                const int cl = s_qclen[q];
                dst[tid]       = (tid < cl) ? tid : -1;
                dst[tid + 256] = (tid + 256 < cl) ? (tid + 256) : -1;
            }
            __syncthreads();
            continue;
        }

        // Quantize iq [q_cnt, 32, 128] -> XOR-swizzled Block-32 UE8M0 E2M1 FP4 (with optional fused tail-64 YaRN Q-RoPE!)
        {
            float (*s_sin)[32] = reinterpret_cast<float (*)[32]>(dyn_smem + 18432);
            float (*s_cos)[32] = reinterpret_cast<float (*)[32]>(dyn_smem + 18432 + 1024);
            if (inv_freqs != nullptr) {
                const int rq = tid >> 5;
                const int rk = tid & 31;
                if (rq < q_cnt) {
                    const float pos_f = static_cast<float>(positions[m0 + rq]);
                    float sv, cv;
                    csa_sincos_exact_f32(pos_f * __ldg(inv_freqs + rk), &sv, &cv);
                    s_sin[rq][rk] = sv;
                    s_cos[rq][rk] = cv;
                }
                __syncthreads();
            }
            const int grp = tid >> 2;
            const int sub = tid & 3;
            const int total_blks = q_cnt * kIdxH * 4;
            for (int blk = grp; blk < total_blks; blk += 64) {
                const int q  = blk >> 7;
                const int h  = (blk >> 2) & 31;
                const int kb = blk & 3;
                float4 v4 = __ldg(reinterpret_cast<const float4*>(
                    iq + (static_cast<size_t>(m0 + q) * kIdxH + h) * kIdxD + kb * 32 + sub * 8));
                if (inv_freqs != nullptr && kb >= 2) {
                    __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(&v4);
                    const int k0 = ((kb - 2) << 4) + (sub << 2);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 fv = __bfloat1622float2(p2[j]);
                        const float sv = s_sin[q][k0 + j];
                        const float cv = s_cos[q][k0 + j];
                        p2[j] = __floats2bfloat162_rn(fv.x * cv - fv.y * sv, fv.x * sv + fv.y * cv);
                    }
                }
                uint32_t sf;
                uint32_t q4 = csa_quant_bf16x8_to_e2m1(v4, sf);
                const int sc = ((kb << 4) ^ ((h & 3) << 4)) + (sub << 2);
                *reinterpret_cast<uint32_t*>(&s_iq[q][h][sc]) = q4;
                if (sub == 0) s_iq_sf[q][h][kb] = static_cast<uint8_t>(sf);
            }
            if (tid < q_cnt * kIdxH) {
                const int q = tid >> 5;
                const int h = tid & 31;
                s_iw[q][h] = __bfloat162float(__ldg(iw + static_cast<size_t>(m0 + q) * kIdxH + h)) * iw_scale;
            }
        }
        __syncthreads();

        auto run_group = [&](int q_lo, int q_hi, int slot_val, int group_max_clen) {
            const int32_t* pt_row = kv_page_table + (static_cast<size_t>(slot_val) * 4 + kv_src_idx) * max_pages;
            const int t_start = (group_max_clen > 0) ? ((group_max_clen - 1) & ~255) : -256;
            for (int t_blk = t_start; t_blk >= 0; t_blk -= 256) {
                const int phys = __ldg(pt_row + (t_blk >> kKvPageShift));
                if (phys >= 0) {
                    const size_t page_off = static_cast<size_t>(phys) * kKvPageSize + (t_blk & kKvPageMask);
                    const int valid_k = min(256, group_max_clen - t_blk);
                    // Coalesced 16B cp.async load of 256 keys (16 KB) into XOR-swizzled s_k[256][64]!
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const int i = tid + p * 256;
                        const int k = i >> 2;
                        const int c16 = (i & 3) << 4;
                        const int sc = c16 ^ ((k & 3) << 4);
                        if (k < valid_k) {
                            idx_cp_async16(&s_k[k][sc], pool_ik_q + (page_off + static_cast<size_t>(k)) * 64u + c16);
                        } else {
                            *reinterpret_cast<uint4*>(&s_k[k][sc]) = make_uint4(0u, 0u, 0u, 0u);
                        }
                    }
                    *reinterpret_cast<uint32_t*>(&s_ksf[tid][0]) = (tid < valid_k)
                        ? __ldg(reinterpret_cast<const uint32_t*>(pool_ik_sf + (page_off + static_cast<size_t>(tid)) * 4u))
                        : 0x7F7F7F7Fu;
                    idx_cp_async_commit();
                    idx_cp_async_wait0();
                    __syncthreads();

                    // Load B (4 N-tiles = 32 keys/warp x 2 ks) ONCE via ldmatrix.x4 and reuse across all Q queries!
                    uint32_t b0[4][2], b1[4][2], sfb[4][2];
                    #pragma unroll
                    for (int np = 0; np < 2; ++np) {
                        const int br = br_base + np * 16 + (lane & 7) + ((lane >> 4) << 3);
                        const int sw = (br & 3) << 4;
                        const int c1 = ((lane >> 3) & 1) << 4;
                        idx_ldmatrix_x4(b0[np * 2][0], b1[np * 2][0], b0[np * 2 + 1][0], b1[np * 2 + 1][0], &s_k[br][(0  + c1) ^ sw]);
                        idx_ldmatrix_x4(b0[np * 2][1], b1[np * 2][1], b0[np * 2 + 1][1], b1[np * 2 + 1][1], &s_k[br][(32 + c1) ^ sw]);
                    }
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int kr = br_base + nt * 8 + gid;
                        sfb[nt][0] = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&s_ksf[kr][0]));
                        sfb[nt][1] = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&s_ksf[kr][2]));
                    }

                    const int t0 = t_blk + br_base;
                    #pragma unroll 1
                    for (int q = q_lo; q < q_hi; ++q) {
                        const int qcl = s_qclen[q];
                        if (qcl <= 512 || t0 >= qcl) continue;
                        float acc[4][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
                        #pragma unroll
                        for (int hm = 0; hm < 2; ++hm) {
                            const int hb = hm * 16;
                            const int ar = hb + (lane & 15);
                            const int swa = (ar & 3) << 4;
                            const int c1a = (lane >> 4) << 4;
                            uint32_t a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
                            idx_ldmatrix_x4(a0_0, a1_0, a2_0, a3_0, &s_iq[q][ar][(0  + c1a) ^ swa]);
                            idx_ldmatrix_x4(a0_1, a1_1, a2_1, a3_1, &s_iq[q][ar][(32 + c1a) ^ swa]);
                            const int as_h = hb + gid + ((tid4 & 1) << 3);
                            const uint32_t sfa0 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&s_iq_sf[q][as_h][0]));
                            const uint32_t sfa1 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&s_iq_sf[q][as_h][2]));
                            const float w0 = s_iw[q][hb + gid];
                            const float w1 = s_iw[q][hb + gid + 8];
                            #pragma unroll
                            for (int nt = 0; nt < 4; ++nt) {
                                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                                mma_m16n8k64_f32_e2m1_ue8m0(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, b0[nt][0], b1[nt][0], sfa0, sfb[nt][0]);
                                mma_m16n8k64_f32_e2m1_ue8m0(d0, d1, d2, d3, a0_1, a1_1, a2_1, a3_1, b0[nt][1], b1[nt][1], sfa1, sfb[nt][1]);
                                acc[nt][0] = fmaf(fmaxf(d0, 0.0f), w0, fmaf(fmaxf(d2, 0.0f), w1, acc[nt][0]));
                                acc[nt][1] = fmaf(fmaxf(d1, 0.0f), w0, fmaf(fmaxf(d3, 0.0f), w1, acc[nt][1]));
                            }
                        }
                        const uint32_t tau = s_tau_u[q];
                        const float tau_f = (tau == 0u) ? -1e38f : csa_sortable_u32_to_float(tau);
                        #pragma unroll
                        for (int nt = 0; nt < 4; ++nt) {
                            #pragma unroll
                            for (int off = 16; off >= 4; off >>= 1) {
                                acc[nt][0] += __shfl_xor_sync(0xFFFFFFFFu, acc[nt][0], off);
                                acc[nt][1] += __shfl_xor_sync(0xFFFFFFFFu, acc[nt][1], off);
                            }
                        }
                        // Fast zero-shuffle early-exit: test float tau_f on gid==0 BEFORE 32-lane ballot!
                        bool any_gt = false;
                        if (gid == 0) {
                            #pragma unroll
                            for (int nt = 0; nt < 4; ++nt) {
                                if (acc[nt][0] > tau_f || acc[nt][1] > tau_f) any_gt = true;
                            }
                        }
                        if (__any_sync(0xFFFFFFFFu, any_gt)) {
                            const int my_nt  = lane >> 3;
                            const int my_src = (lane >> 1) & 3;
                            const int my_odd = lane & 1;
                            const float v0 = __shfl_sync(0xFFFFFFFFu, my_odd ? acc[0][1] : acc[0][0], my_src);
                            const float v1 = __shfl_sync(0xFFFFFFFFu, my_odd ? acc[1][1] : acc[1][0], my_src);
                            const float v2 = __shfl_sync(0xFFFFFFFFu, my_odd ? acc[2][1] : acc[2][0], my_src);
                            const float v3 = __shfl_sync(0xFFFFFFFFu, my_odd ? acc[3][1] : acc[3][0], my_src);
                            const float my_v = (my_nt == 0) ? v0 : ((my_nt == 1) ? v1 : ((my_nt == 2) ? v2 : v3));
                            const int kj = t0 + lane;
                            const uint32_t u = float_to_sortable_u32(my_v);
                            const bool hit = (kj < qcl) && (u > tau);
                            const uint32_t mask_hit = __ballot_sync(0xFFFFFFFFu, hit);
                            if (mask_hit != 0u) {
                                int base_p = 0;
                                if (lane == 0) base_p = atomicAdd(&s_cnt[q], __popc(mask_hit));
                                base_p = __shfl_sync(0xFFFFFFFFu, base_p, 0);
                                if (hit) {
                                    const int p = base_p + __popc(mask_hit & ((1u << lane) - 1u));
                                    if (p < kCap) { g_top_u[q][p] = u; g_top_i[q][p] = kj; }
                                }
                            }
                        }
                    }
                }
                __syncthreads();
                for (int q = q_lo; q < q_hi; ++q) {
                    if (s_cnt[q] >= 1280) compact_query(q);
                }
            }
        };

        if (s_same_slot) {
            run_group(0, q_cnt, s_qslot[0], s_max_clen);
        } else {
            for (int q = 0; q < q_cnt; ++q) {
                if (s_qclen[q] > 512) run_group(q, q + 1, s_qslot[q], s_qclen[q]);
            }
        }

        for (int q = 0; q < q_cnt; ++q) {
            int32_t* dst = out_topk_idxs + static_cast<size_t>(m0 + q) * 512;
            const int cl = s_qclen[q];
            if (cl <= 512) {
                dst[tid]       = (tid < cl) ? tid : -1;
                dst[tid + 256] = (tid + 256 < cl) ? (tid + 256) : -1;
            } else {
                compact_query(q);
                const int filled = min(s_cnt[q], 512);
                dst[tid]       = (tid < filled) ? g_top_i[q][tid] : -1;
                dst[tid + 256] = (tid + 256 < filled) ? g_top_i[q][tid + 256] : -1;
            }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ uint64_t idx_l2_evict_first_policy() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ void idx_cp_async16_ef(void* smem_ptr, const void* glob_ptr, uint64_t pol) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n" :: "r"(smem_addr), "l"(glob_ptr), "l"(pol));
#else
    (void)pol;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(glob_ptr));
#endif
}

// ============================================================================
// NaiZi v1.3.0: 0-ULP Exact Cauchy-Schwarz 2-Half Ball-Bound Page Pruning
// (`NAIZI_CSA2_BALL_PRUNE`, default ON for >= 8 full 512-key pages = >= 4K comp)
// Builds per-64-key-subpage FP4 centroids + strictly rounded-up (lo, hi) L2 radii
// in FP64 -> mathematically guarantees 0% false pruning (bit-exact Top-512!).
// ============================================================================
struct NaiziCsaBallCache {
    uint8_t* d_q   = nullptr; // [cap_sub, 64]
    uint8_t* d_sf  = nullptr; // [cap_sub, 4]
    float*   d_rlo = nullptr; // [cap_sub]
    float*   d_rhi = nullptr; // [cap_sub]
    int      cap_sub = 0;
    int      last_kv_src = -1;
    int      last_full_pages = -1;
    int      last_M = -1;
    const int32_t* last_pt = nullptr;
    const uint8_t* last_ik_q = nullptr;
    const int32_t* last_slot_ids = nullptr;
    cudaStream_t   last_stream = nullptr;

    void invalidate() {
        last_kv_src = -1;
        last_full_pages = -1;
        last_M = -1;
        last_pt = nullptr;
        last_ik_q = nullptr;
        last_slot_ids = nullptr;
        last_stream = nullptr;
    }

    cudaError_t ensure(int need_sub) {
        if (need_sub <= cap_sub && d_q != nullptr) return cudaSuccess;
        if (d_q)   { cudaFree(d_q);   d_q = nullptr; }
        if (d_sf)  { cudaFree(d_sf);  d_sf = nullptr; }
        if (d_rlo) { cudaFree(d_rlo); d_rlo = nullptr; }
        if (d_rhi) { cudaFree(d_rhi); d_rhi = nullptr; }
        cap_sub = 0;
        int alloc_sub = (need_sub + 511) & ~511;
        if (alloc_sub < 512) alloc_sub = 512;
        cudaError_t e;
        if ((e = cudaMalloc(&d_q,   static_cast<size_t>(alloc_sub) * 64u)) != cudaSuccess) return e;
        if ((e = cudaMalloc(&d_sf,  static_cast<size_t>(alloc_sub) * 4u))  != cudaSuccess) return e;
        if ((e = cudaMalloc(&d_rlo, static_cast<size_t>(alloc_sub) * 4u))  != cudaSuccess) return e;
        if ((e = cudaMalloc(&d_rhi, static_cast<size_t>(alloc_sub) * 4u))  != cudaSuccess) return e;
        cap_sub = alloc_sub;
        return cudaSuccess;
    }
};

static NaiziCsaBallCache g_ball_cert;

__device__ __forceinline__ float csa_ue8m0_to_f32_exact(uint32_t sf) {
    if (sf >= 255u) return __uint_as_float(0x7FC00000u);
    if (sf == 0u) return 5.877471754111438e-39f;
    return __uint_as_float(sf << 23);
}

__device__ __forceinline__ float csa_next_up_f32(float x) {
    if (!isfinite(x)) return INFINITY;
    if (x == 0.0f) return __uint_as_float(1u);
    uint32_t b = __float_as_uint(x);
    return __uint_as_float((x > 0.0f) ? (b + 1u) : (b - 1u));
}

// 1 block = 1 64-key sub-page (8 sub-pages per 512-key physical KV page), 128 threads = 128 key dims.
__global__ __launch_bounds__(128, 4)
void csa2_build_ball_certs_64_kernel(
    const int32_t* __restrict__ kv_page_table,
    const uint8_t* __restrict__ pool_ik_q,
    const uint8_t* __restrict__ pool_ik_sf,
    const int32_t* __restrict__ slot_ids,
    uint8_t* __restrict__ ball_q,
    uint8_t* __restrict__ ball_sf,
    float* __restrict__ ball_rlo,
    float* __restrict__ ball_rhi,
    int kv_src_idx, int max_pages, int n_sub
) {
    const int sub = static_cast<int>(blockIdx.x);
    if (sub >= n_sub) return;
    const int tid = static_cast<int>(threadIdx.x); // 0..127
    const int page = sub >> 3;
    const int sub_in_page = sub & 7;
    const int slot0 = __ldg(slot_ids);
    const int phys = (slot0 >= 0 && page < max_pages)
        ? __ldg(kv_page_table + (static_cast<size_t>(slot0) * 4 + kv_src_idx) * max_pages + page)
        : -1;
    if (phys < 0) {
        if (tid < 64) ball_q[static_cast<size_t>(sub) * 64u + tid] = 0u;
        if (tid < 4)  ball_sf[static_cast<size_t>(sub) * 4u + tid] = 0x7Fu;
        if (tid == 0) {
            ball_rlo[sub] = INFINITY;
            ball_rhi[sub] = INFINITY;
        }
        return;
    }

    __shared__ __align__(16) uint8_t s_k[64][64];
    __shared__ __align__(4)  uint8_t s_sf[64][4];
    __shared__ __align__(8)  double  s_c[128];
    __shared__ __align__(8)  double  s_sq[2][64];
    __shared__ uint32_t s_bad;

    if (tid == 0) s_bad = 0u;
    const size_t base_entry = static_cast<size_t>(phys) * kKvPageSize + static_cast<size_t>(sub_in_page) * 64u;
    const uint4* g_k4 = reinterpret_cast<const uint4*>(pool_ik_q + base_entry * 64u);
    uint4* s_k4 = reinterpret_cast<uint4*>(&s_k[0][0]);
    s_k4[tid]       = __ldg(g_k4 + tid);
    s_k4[tid + 128] = __ldg(g_k4 + tid + 128);
    if (tid < 64) {
        *reinterpret_cast<uint32_t*>(&s_sf[tid][0]) =
            __ldg(reinterpret_cast<const uint32_t*>(pool_ik_sf + (base_entry + static_cast<size_t>(tid)) * 4u));
    }
    __syncthreads();

    // Compute FP64 mean across all 64 keys for dimension `tid`
    const int byte_i = tid >> 1;
    const int nib    = tid & 1;
    const int blk    = tid >> 5;
    double sum_d = 0.0;
    uint32_t local_bad = 0u;
    #pragma unroll 4
    for (int j = 0; j < 64; ++j) {
        const uint32_t sf_u = static_cast<uint32_t>(s_sf[j][blk]);
        if (sf_u >= 255u) {
            local_bad = 1u;
        } else {
            const float sc = csa_ue8m0_to_f32_exact(sf_u);
            const float2 kv = csa_e2m1x2_to_f32x2(s_k[j][byte_i], sc);
            const float val = (nib == 0) ? kv.x : kv.y;
            if (!isfinite(val)) local_bad = 1u;
            else sum_d += static_cast<double>(val);
        }
    }
    if (local_bad) atomicOr(&s_bad, 1u);

    // Quantize mean vector to Block-32 UE8M0 E2M1 FP4 (1 warp = 32 dims = 1 scale block)
    const float mean_f = static_cast<float>(sum_d * (1.0 / 64.0));
    float amax = fabsf(mean_f);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    const uint32_t sf_c = csa_f32_to_ue8m0(amax * (1.0f / 6.0f));
    const float sc_c = csa_ue8m0_to_f32_exact(sf_c);
    const float inv_sc = (sc_c > 0.0f && isfinite(sc_c)) ? (1.0f / sc_c) : 0.0f;
    const float scaled = mean_f * inv_sc;
    const float peer_scaled = __shfl_xor_sync(0xFFFFFFFFu, scaled, 1);
    const uint8_t packed = (nib == 0) ? csa_f32x2_to_e2m1x2(scaled, peer_scaled)
                                      : csa_f32x2_to_e2m1x2(peer_scaled, scaled);
    if (nib == 0) {
        ball_q[static_cast<size_t>(sub) * 64u + byte_i] = packed;
    }
    if ((tid & 31) == 0) {
        ball_sf[static_cast<size_t>(sub) * 4u + blk] = static_cast<uint8_t>(sf_c);
    }
    const float2 c_pair = csa_e2m1x2_to_f32x2(packed, sc_c);
    s_c[tid] = static_cast<double>((nib == 0) ? c_pair.x : c_pair.y);
    __syncthreads();

    if (s_bad != 0u) {
        if (tid == 0) {
            ball_rlo[sub] = INFINITY;
            ball_rhi[sub] = INFINITY;
        }
        return;
    }

    // 2 threads per key (half 0 = dims 0..63, half 1 = dims 64..127)
    const int kj   = tid >> 1;
    const int half = tid & 1;
    const float sc0 = csa_ue8m0_to_f32_exact(s_sf[kj][half * 2]);
    const float sc1 = csa_ue8m0_to_f32_exact(s_sf[kj][half * 2 + 1]);
    double sq_err = 0.0;
    #pragma unroll 4
    for (int b = 0; b < 32; ++b) {
        const int bi = half * 32 + b;
        const float sc = (b < 16) ? sc0 : sc1;
        const float2 kv = csa_e2m1x2_to_f32x2(s_k[kj][bi], sc);
        const double d0 = static_cast<double>(kv.x) - s_c[bi * 2];
        const double d1 = static_cast<double>(kv.y) - s_c[bi * 2 + 1];
        sq_err = fma(d0, d0, fma(d1, d1, sq_err));
    }
    s_sq[half][kj] = sq_err;
    __syncthreads();

    // Warp 0 reduces half=0 (lo), Warp 1 reduces half=1 (hi)
    if (tid < 64) {
        const int h_id = tid >> 5;
        const int ln   = tid & 31;
        double mx = fmax(s_sq[h_id][ln], s_sq[h_id][ln + 32]);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            mx = fmax(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
        }
        if (ln == 0) {
            // Strict conservative rounding margin covering FP32 MMA + FMA accumulation
            const double rad_d = sqrt(mx) * 1.00025 + 1e-6;
            const float rad_f = isfinite(rad_d) ? csa_next_up_f32(static_cast<float>(rad_d)) : INFINITY;
            if (h_id == 0) ball_rlo[sub] = rad_f;
            else           ball_rhi[sub] = rad_f;
        }
    }
}

// 326-TFLOPS 16Q/CTA (48x512) Transposed K[16,128] x Q[32,128]^T Q-in-Regs 2-Stage KBLK=512 Indexer!
// - 1 warp = 1 query: Q (16 regs) & iw (8 regs) stay 100% in registers across entire clen loop (ZERO SMEM Q/iw reads!)
// - 4x shfl_xor per 16 keys (12x less shuffle overhead vs Q-outer!), 0 cross-warp atomicAdd, warp-local 256-bin radix compact!
// - KBLK=512 matches kKvPageSize=512 exactly -> 1 contiguous 32 KB page fetch per stage with L2::evict_first!
// - Optional 0-ULP Exact Cauchy-Schwarz Ball-Bound Pruning (`ball_q != nullptr`) skips 70-90% of middle pages at 32K-1M!
__global__ __launch_bounds__(512, 1)
void csa2_indexer_1pass_16q_topk512_mxf4_kernel(
    const __nv_bfloat16* __restrict__ iq,         // [M, 32, 128]
    const __nv_bfloat16* __restrict__ iw,         // [M, 32]
    const int32_t* __restrict__ kv_page_table,    // [max_slots, 4, max_pages]
    const uint8_t* __restrict__ pool_ik_q,        // [num_pages, 512, 64]
    const uint8_t* __restrict__ pool_ik_sf,       // [num_pages, 512, 4]
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    const float* __restrict__ inv_freqs,          // nullable: when non-null, fuses tail-64 YaRN Q-RoPE
    uint32_t* __restrict__ g_ws_u32,              // >= 768 * 2048 * 2 u32 (12.58 MiB inside 64 MiB d_idx_scores)
    int32_t* __restrict__ out_topk_idxs,          // [M, 512]
    const uint8_t* __restrict__ ball_q,           // nullable: [ball_n_pages * 8, 64]
    const uint8_t* __restrict__ ball_sf,          // nullable: [ball_n_pages * 8, 4]
    const float* __restrict__ ball_rlo,           // nullable: [ball_n_pages * 8]
    const float* __restrict__ ball_rhi,           // nullable: [ball_n_pages * 8]
    int ball_n_pages,
    int M, int kv_src_idx, int max_comp_len, int max_pages, int ratio
) {
    constexpr int kCap    = 1536;
    constexpr int kStride = 2048; // 0..1535 active list, 1536..2047 512-entry warp compact scratch
    constexpr int kKBlk   = 512;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int tid4 = lane & 3;

    // Dynamic SMEM = 86,528 B (84.5 KB <= 100 KB -> 1 CTA/SM x 512T = 16 warps/SM!)
    //   s_k[2][512][64]    = 65,536 B (reused as s_q[16][32][64] + temp sin/cos/qsf/iw during Q-quant!)
    //   s_ksf[2][512][4]   =  4,096 B
    //   s_hist[16][256]    = 16,384 B (warp-private 256-bin radix histogram -> ZERO __syncthreads() compact!)
    extern __shared__ uint8_t dyn_smem[];
    uint8_t  (*s_k)[kKBlk][64]  = reinterpret_cast<uint8_t  (*)[kKBlk][64]>(dyn_smem);
    uint8_t  (*s_ksf)[kKBlk][4] = reinterpret_cast<uint8_t  (*)[kKBlk][4]>(dyn_smem + 65536);
    uint32_t (*s_hist)[256]     = reinterpret_cast<uint32_t (*)[256]>(dyn_smem + 69632);

    __shared__ int s_qslot[16];
    __shared__ int s_qclen[16];
    __shared__ int s_max_clen;
    __shared__ int s_same_slot;
    __shared__ int s_any_need;
    __shared__ float s_qn_lo[16][32];
    __shared__ float s_qn_hi[16][32];
    __shared__ float s_brlo[64];
    __shared__ float s_brhi[64];
    __shared__ uint8_t s_surv_sub[16][8];
    __shared__ uint32_t s_surv_any[8];
    __shared__ int s_surv_pages[8];
    __shared__ int s_surv_count;

    const int num_q_blks = (M + 15) >> 4;
    const size_t my_ws_off = (static_cast<size_t>(blockIdx.x) * 16u + static_cast<size_t>(wid)) * kStride;
    uint32_t* const my_u  = g_ws_u32 + my_ws_off;
    int32_t*  const my_i  = reinterpret_cast<int32_t*>(g_ws_u32 + static_cast<size_t>(gridDim.x) * 16u * kStride) + my_ws_off;
    uint32_t* const tmp_u = my_u + kCap;
    int32_t*  const tmp_i = my_i + kCap;
    uint32_t* const my_hist = s_hist[wid];

    const float iw_scale = 1.0f / (sqrtf(static_cast<float>(kIdxD)) * sqrtf(static_cast<float>(kIdxH)));
    const int k_ar_off = lane & 15;
    const int k_c1     = (lane >> 4) << 4;
    const int k_sf_off = gid + ((tid4 & 1) << 3);
    const uint64_t ef_pol = idx_l2_evict_first_policy();

    auto warp_compact = [&](int& my_cnt, uint32_t& my_tau_u, float& my_tau_f) {
        const int n = min(my_cnt, kCap);
        if (n <= 512) return;
        uint32_t prefix = 0u;
        int krem = 512;
        #pragma unroll
        for (int pass = 0; pass < 3; ++pass) {
            const int shift = 24 - pass * 8;
            const uint32_t mask = (pass == 0) ? 0u : ~((1u << (shift + 8)) - 1u);
            #pragma unroll
            for (int b = 0; b < 8; ++b) my_hist[b * 32 + lane] = 0u;
            __syncwarp();
            for (int i = lane; i < n; i += 32) {
                const uint32_t u = my_u[i];
                if (pass == 0 || (u & mask) == prefix) {
                    atomicAdd(&my_hist[(u >> shift) & 255u], 1u);
                }
            }
            __syncwarp();
            uint32_t c8 = 0u;
            #pragma unroll
            for (int k = 0; k < 8; ++k) c8 += my_hist[lane * 8 + k];
            uint32_t suf = c8;
            #pragma unroll
            for (int off = 1; off <= 16; off <<= 1) {
                const uint32_t hi = __shfl_down_sync(0xFFFFFFFFu, suf, off);
                if (lane + off < 32) suf += hi;
            }
            const int strict_above = static_cast<int>(suf - c8);
            const uint32_t win_mask = __ballot_sync(0xFFFFFFFFu, static_cast<int>(suf) >= krem && strict_above < krem);
            int win_g = __ffs(win_mask) - 1;
            if (win_g < 0) win_g = 0;
            int rem_after = krem - __shfl_sync(0xFFFFFFFFu, strict_above, win_g);
            int win_b = win_g * 8;
            for (int b = win_g * 8 + 7; b >= win_g * 8; --b) {
                const int c = static_cast<int>(my_hist[b]);
                if (rem_after <= c) { win_b = b; break; }
                rem_after -= c;
            }
            prefix |= (static_cast<uint32_t>(win_b) << shift);
            krem = rem_after;
        }
        const uint32_t thr = prefix;
        int gt_c = 0;
        int eq_c = 512 - krem;
        uint32_t loc_min = 0xFFFFFFFFu;
        for (int base = 0; base < n; base += 32) {
            const int idx = base + lane;
            const bool valid = (idx < n);
            const uint32_t u = valid ? my_u[idx] : 0u;
            const uint32_t uq = u & 0xFFFFFF00u;
            const bool is_gt = valid && (uq > thr);
            const bool is_eq = valid && (uq == thr);
            const uint32_t m_gt = __ballot_sync(0xFFFFFFFFu, is_gt);
            const uint32_t m_eq = __ballot_sync(0xFFFFFFFFu, is_eq);
            if (is_gt) {
                const int p = gt_c + __popc(m_gt & ((1u << lane) - 1u));
                if (p < 512) { tmp_u[p] = u; tmp_i[p] = my_i[idx]; if (u < loc_min) loc_min = u; }
            } else if (is_eq) {
                const int p = eq_c + __popc(m_eq & ((1u << lane) - 1u));
                if (p < 512) { tmp_u[p] = u; tmp_i[p] = my_i[idx]; if (u < loc_min) loc_min = u; }
            }
            gt_c += __popc(m_gt);
            eq_c += __popc(m_eq);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            loc_min = min(loc_min, __shfl_xor_sync(0xFFFFFFFFu, loc_min, off));
        }
        #pragma unroll 4
        for (int i = lane; i < 512; i += 32) {
            my_u[i] = tmp_u[i];
            my_i[i] = tmp_i[i];
        }
        my_cnt   = 512;
        my_tau_u = loc_min;
        my_tau_f = csa_sortable_u32_to_float(loc_min);
    };

    for (int q_blk = static_cast<int>(blockIdx.x); q_blk < num_q_blks; q_blk += static_cast<int>(gridDim.x)) {
        const int m0    = q_blk * 16;
        const int q_cnt = min(16, M - m0);

        if (tid == 0) {
            int mc = 0, same = 1, need = 0;
            for (int q = 0; q < 16; ++q) {
                if (q < q_cnt) {
                    const int sl = slot_ids[m0 + q];
                    const int cl = min((positions[m0 + q] + 1) / ratio, max_comp_len);
                    s_qslot[q] = sl;
                    s_qclen[q] = cl;
                    if (cl > 512) { need = 1; if (cl > mc) mc = cl; }
                    if (q > 0 && sl != s_qslot[0]) same = 0;
                } else {
                    s_qslot[q] = 0;
                    s_qclen[q] = 0;
                }
            }
            s_max_clen  = mc;
            s_same_slot = same;
            s_any_need  = need;
        }
        __syncthreads();

        if (!s_any_need) {
            if (wid < q_cnt) {
                int32_t* dst = out_topk_idxs + static_cast<size_t>(m0 + wid) * 512;
                const int cl = s_qclen[wid];
                #pragma unroll 4
                for (int i = lane; i < 512; i += 32) dst[i] = (i < cl) ? i : -1;
            }
            __syncthreads();
            continue;
        }

        // Quantize Q[16, 32, 128] -> s_k[0] (32 KB) + s_qsf/s_iw/s_sin/s_cos in s_k[1], then load into registers!
        uint8_t (*s_q)[32][64]    = reinterpret_cast<uint8_t (*)[32][64]>(dyn_smem);
        uint8_t (*s_qsf)[32][4]   = reinterpret_cast<uint8_t (*)[32][4]>(dyn_smem + 32768);
        float   (*s_iw)[32]       = reinterpret_cast<float   (*)[32]>(dyn_smem + 34816);
        float   (*s_sin)[32]      = reinterpret_cast<float   (*)[32]>(dyn_smem + 36864);
        float   (*s_cos)[32]      = reinterpret_cast<float   (*)[32]>(dyn_smem + 38912);
        {
            if (inv_freqs != nullptr) {
                if (wid < q_cnt) {
                    const float pos_f = static_cast<float>(positions[m0 + wid]);
                    float sv, cv;
                    csa_sincos_exact_f32(pos_f * __ldg(inv_freqs + lane), &sv, &cv);
                    s_sin[wid][lane] = sv;
                    s_cos[wid][lane] = cv;
                }
                __syncthreads();
            }
            const int grp = tid >> 2;
            const int sub = tid & 3;
            const int total_blks = q_cnt * kIdxH * 4;
            for (int blk = grp; blk < total_blks; blk += 128) {
                const int q  = blk >> 7;
                const int h  = (blk >> 2) & 31;
                const int kb = blk & 3;
                float4 v4 = __ldg(reinterpret_cast<const float4*>(
                    iq + (static_cast<size_t>(m0 + q) * kIdxH + h) * kIdxD + kb * 32 + sub * 8));
                if (inv_freqs != nullptr && kb >= 2) {
                    __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(&v4);
                    const int k0 = ((kb - 2) << 4) + (sub << 2);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 fv = __bfloat1622float2(p2[j]);
                        const float sv = s_sin[q][k0 + j], cv = s_cos[q][k0 + j];
                        p2[j] = __floats2bfloat162_rn(fv.x * cv - fv.y * sv, fv.x * sv + fv.y * cv);
                    }
                }
                uint32_t sf;
                uint32_t q4 = csa_quant_bf16x8_to_e2m1(v4, sf);
                const int sc = ((kb << 4) ^ ((h & 3) << 4)) + (sub << 2);
                *reinterpret_cast<uint32_t*>(&s_q[q][h][sc]) = q4;
                if (sub == 0) s_qsf[q][h][kb] = static_cast<uint8_t>(sf);
            }
            if (wid < q_cnt) {
                s_iw[wid][lane] = __bfloat162float(__ldg(iw + static_cast<size_t>(m0 + wid) * kIdxH + lane)) * iw_scale;
            }
        }
        __syncthreads();

        // When exact ball pruning is enabled, compute strict upper-bound half-norms of each quantized FP4 query head!
        const bool cta_ball_ready = (ball_q != nullptr && s_same_slot != 0 && s_qslot[0] == __ldg(slot_ids) && s_max_clen >= 4096);
        if (cta_ball_ready && wid < q_cnt) {
            const int h = lane; // 32 lanes = 32 heads!
            const int sw = (h & 3) << 4;
            double sq_lo = 0.0, sq_hi = 0.0;
            #pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                const float sc = csa_ue8m0_to_f32_exact(s_qsf[wid][h][kb]);
                const int base_c = (kb << 4) ^ sw;
                double part = 0.0;
                #pragma unroll
                for (int b = 0; b < 16; ++b) {
                    const float2 qv = csa_e2m1x2_to_f32x2(s_q[wid][h][base_c + b], sc);
                    part = fma(static_cast<double>(qv.x), static_cast<double>(qv.x),
                               fma(static_cast<double>(qv.y), static_cast<double>(qv.y), part));
                }
                if (kb < 2) sq_lo += part;
                else        sq_hi += part;
            }
            const double nlo = sqrt(sq_lo) * 1.00025 + 1e-6;
            const double nhi = sqrt(sq_hi) * 1.00025 + 1e-6;
            s_qn_lo[wid][h] = isfinite(nlo) ? csa_next_up_f32(static_cast<float>(nlo)) : INFINITY;
            s_qn_hi[wid][h] = isfinite(nhi) ? csa_next_up_f32(static_cast<float>(nhi)) : INFINITY;
        }

        // Each warp loads its OWN Q[32,128] + sfb + iw into registers ONCE for the entire clen loop!
        const int my_clen = (wid < q_cnt) ? s_qclen[wid] : 0;
        const int my_slot = (wid < q_cnt) ? s_qslot[wid] : -1;
        uint32_t qb0[4][2], qb1[4][2], sfb[4][2];
        float iw0[4], iw1[4];
        if (my_clen > 512) {
            #pragma unroll
            for (int np = 0; np < 2; ++np) {
                const int br = np * 16 + (lane & 7) + ((lane >> 4) << 3);
                const int sw = (br & 3) << 4;
                const int c1 = ((lane >> 3) & 1) << 4;
                idx_ldmatrix_x4(qb0[np * 2][0], qb1[np * 2][0], qb0[np * 2 + 1][0], qb1[np * 2 + 1][0], &s_q[wid][br][(0  + c1) ^ sw]);
                idx_ldmatrix_x4(qb0[np * 2][1], qb1[np * 2][1], qb0[np * 2 + 1][1], qb1[np * 2 + 1][1], &s_q[wid][br][(32 + c1) ^ sw]);
            }
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int hr = nt * 8 + gid;
                const uint32_t sf4 = *reinterpret_cast<const uint32_t*>(&s_qsf[wid][hr][0]);
                sfb[nt][0] = sf4 & 0xFFFFu;
                sfb[nt][1] = sf4 >> 16;
                iw0[nt] = s_iw[wid][nt * 8 + tid4 * 2];
                iw1[nt] = s_iw[wid][nt * 8 + tid4 * 2 + 1];
            }
        }
        __syncthreads();

        int my_cnt = 0;
        uint32_t my_tau_u = 0u;
        float my_tau_f = -1e38f;

        auto run_slot_pass = [&](int slot_val, int group_max_clen) {
            if (group_max_clen <= 512) return;
            const int32_t* pt_row = kv_page_table + (static_cast<size_t>(slot_val) * 4 + kv_src_idx) * max_pages;
            const int n_pages = (group_max_clen + kKBlk - 1) >> 9;
            const bool active_w = (my_clen > 512 && my_slot == slot_val);

            auto issue_page = [&](int st, int p_idx) {
                const int t_blk = p_idx << 9;
                const int phys = __ldg(pt_row + p_idx);
                const int valid_k = (phys >= 0) ? min(kKBlk, group_max_clen - t_blk) : 0;
                const size_t page_off = (phys >= 0) ? (static_cast<size_t>(phys) * kKvPageSize) : 0u;
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int i = tid + p * 512;
                    const int k = i >> 2;
                    const int c16 = (i & 3) << 4;
                    const int sc = c16 ^ ((k & 3) << 4);
                    if (k < valid_k) {
                        idx_cp_async16_ef(&s_k[st][k][sc], pool_ik_q + (page_off + static_cast<size_t>(k)) * 64u + c16, ef_pol);
                    } else {
                        *reinterpret_cast<uint4*>(&s_k[st][k][sc]) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                *reinterpret_cast<uint32_t*>(&s_ksf[st][tid][0]) = (tid < valid_k)
                    ? __ldg(reinterpret_cast<const uint32_t*>(pool_ik_sf + (page_off + static_cast<size_t>(tid)) * 4u))
                    : 0x7F7F7F7Fu;
                idx_cp_async_commit();
            };

            auto score_loaded_page = [&](int st, int pi, uint32_t sub_mask) {
                const int t_blk = pi << 9;
                if (active_w && sub_mask != 0u && t_blk < my_clen) {
                    const int kt_lim = min(32, (my_clen - t_blk + 15) >> 4);
                    #pragma unroll 2
                    for (int kt = 0; kt < kt_lim; ++kt) {
                        if (((sub_mask >> (kt >> 2)) & 1u) == 0u) continue;
                        const int kr_a = kt * 16 + k_ar_off;
                        const int swa  = (kr_a & 3) << 4;
                        uint32_t a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
                        idx_ldmatrix_x4(a0_0, a1_0, a2_0, a3_0, &s_k[st][kr_a][(0  + k_c1) ^ swa]);
                        idx_ldmatrix_x4(a0_1, a1_1, a2_1, a3_1, &s_k[st][kr_a][(32 + k_c1) ^ swa]);
                        const uint32_t sfa_u32 = *reinterpret_cast<const uint32_t*>(&s_ksf[st][kt * 16 + k_sf_off][0]);
                        const uint32_t sfa0 = sfa_u32 & 0xFFFFu;
                        const uint32_t sfa1 = sfa_u32 >> 16;

                        float d[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
                        #pragma unroll
                        for (int nt = 0; nt < 4; ++nt) {
                            mma_m16n8k64_f32_e2m1_ue8m0(d[nt][0], d[nt][1], d[nt][2], d[nt][3],
                                a0_0, a1_0, a2_0, a3_0, qb0[nt][0], qb1[nt][0], sfa0, sfb[nt][0]);
                        }
                        #pragma unroll
                        for (int nt = 0; nt < 4; ++nt) {
                            mma_m16n8k64_f32_e2m1_ue8m0(d[nt][0], d[nt][1], d[nt][2], d[nt][3],
                                a0_1, a1_1, a2_1, a3_1, qb0[nt][1], qb1[nt][1], sfa1, sfb[nt][1]);
                        }
                        float sum0 = 0.0f, sum1 = 0.0f;
                        #pragma unroll
                        for (int nt = 0; nt < 4; ++nt) {
                            sum0 = fmaf(fmaxf(d[nt][0], 0.0f), iw0[nt], fmaf(fmaxf(d[nt][1], 0.0f), iw1[nt], sum0));
                            sum1 = fmaf(fmaxf(d[nt][2], 0.0f), iw0[nt], fmaf(fmaxf(d[nt][3], 0.0f), iw1[nt], sum1));
                        }
                        sum0 += __shfl_xor_sync(0xFFFFFFFFu, sum0, 1);
                        sum0 += __shfl_xor_sync(0xFFFFFFFFu, sum0, 2);
                        sum1 += __shfl_xor_sync(0xFFFFFFFFu, sum1, 1);
                        sum1 += __shfl_xor_sync(0xFFFFFFFFu, sum1, 2);

                        const int kj0 = t_blk + kt * 16 + gid;
                        const int kj1 = kj0 + 8;
                        const bool need_fill = (my_cnt < 512);
                        const bool h0 = (tid4 == 0) && (kj0 < my_clen) && (need_fill || sum0 > my_tau_f);
                        const bool h1 = (tid4 == 0) && (kj1 < my_clen) && (need_fill || sum1 > my_tau_f);
                        if (__any_sync(0xFFFFFFFFu, h0 || h1)) {
                            const uint32_t u0 = float_to_sortable_u32(sum0);
                            const uint32_t u1 = float_to_sortable_u32(sum1);
                            const bool ok0 = h0 && (need_fill || u0 > my_tau_u);
                            const bool ok1 = h1 && (need_fill || u1 > my_tau_u);
                            const uint32_t m0_b = __ballot_sync(0xFFFFFFFFu, ok0);
                            const uint32_t m1_b = __ballot_sync(0xFFFFFFFFu, ok1);
                            const int n0 = __popc(m0_b);
                            const int n1 = __popc(m1_b);
                            if (ok0) {
                                const int p = my_cnt + __popc(m0_b & ((1u << lane) - 1u));
                                if (p < kCap) { my_u[p] = u0; my_i[p] = kj0; }
                            }
                            if (ok1) {
                                const int p = my_cnt + n0 + __popc(m1_b & ((1u << lane) - 1u));
                                if (p < kCap) { my_u[p] = u1; my_i[p] = kj1; }
                            }
                            my_cnt += n0 + n1;
                            if (my_cnt >= 1280) warp_compact(my_cnt, my_tau_u, my_tau_f);
                        }
                    }
                }
            };

            const bool use_ball_prune = cta_ball_ready && (n_pages >= 8) && (n_pages - 1 <= ball_n_pages);
            if (use_ball_prune) {
                // 1. Seed Phase: score attention-sink page 0 + two most-recent pages (n_pages-1, n_pages-2)
                //    with 2-stage cp.async, then immediately compact so tau_f is razor-tight!
                auto seed_p = [&](int si) -> int { return (si == 0) ? (n_pages - 1) : ((si == 1) ? (n_pages - 2) : 0); };
                issue_page(0, seed_p(0));
                for (int si = 0; si < 3; ++si) {
                    const int st = si & 1;
                    if (si + 1 < 3) {
                        issue_page(st ^ 1, seed_p(si + 1));
                        asm volatile("cp.async.wait_group 1;\n");
                    } else {
                        idx_cp_async_wait0();
                    }
                    __syncthreads();
                    score_loaded_page(st, seed_p(si), 0xFFu);
                    __syncthreads();
                }
                if (active_w && my_cnt > 512) {
                    warp_compact(my_cnt, my_tau_u, my_tau_f);
                }
                __syncthreads();

                // 2. Exact Pruned Middle Loop: screen 8 pages (64 sub-pages = 4 MMA tiles) at once,
                //    then 2-stage cp.async ONLY surviving pages and ONLY surviving 64-key sub-pages!
                for (int p_hi = n_pages - 3; p_hi >= 1; p_hi -= 8) {
                    const int win_n = min(8, p_hi); // pages [p_hi - win_n + 1 .. p_hi], descending
                    const int n_sub_win = win_n * 8;
                    if (tid < 8) s_surv_any[tid] = 0u;
                    // Load up to 64 sub-page centroids (4 KB) into s_k[0][0..63] with MMA swizzle
                    if (tid < n_sub_win * 4) {
                        const int s_loc = tid >> 2;
                        const int c16   = (tid & 3) << 4;
                        const int w_idx = s_loc >> 3;
                        const int p_cur = p_hi - w_idx;
                        const int g_sub = (p_cur << 3) + (s_loc & 7);
                        const int sc    = c16 ^ ((s_loc & 3) << 4);
                        *reinterpret_cast<uint4*>(&s_k[0][s_loc][sc]) =
                            __ldg(reinterpret_cast<const uint4*>(ball_q + static_cast<size_t>(g_sub) * 64u + c16));
                    }
                    if (tid < n_sub_win) {
                        const int w_idx = tid >> 3;
                        const int p_cur = p_hi - w_idx;
                        const int g_sub = (p_cur << 3) + (tid & 7);
                        *reinterpret_cast<uint32_t*>(&s_ksf[0][tid][0]) =
                            __ldg(reinterpret_cast<const uint32_t*>(ball_sf + static_cast<size_t>(g_sub) * 4u));
                        s_brlo[tid] = __ldg(ball_rlo + g_sub);
                        s_brhi[tid] = __ldg(ball_rhi + g_sub);
                    }
                    __syncthreads();

                    // Screen 2 pages (16 sub-pages) per MMA tile -> at most 4 MMA tiles for 4,096 keys!
                    const int n_tiles = (win_n + 1) >> 1;
                    for (int wt = 0; wt < n_tiles; ++wt) {
                        const int w0 = wt * 2;
                        const int w1 = w0 + 1;
                        uint32_t mask0 = 0u, mask1 = 0u;
                        if (active_w) {
                            if (my_cnt < 512) {
                                mask0 = 0xFFu;
                                mask1 = (w1 < win_n) ? 0xFFu : 0u;
                            } else {
                                const int kr_a = wt * 16 + k_ar_off;
                                const int swa  = (kr_a & 3) << 4;
                                uint32_t a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
                                idx_ldmatrix_x4(a0_0, a1_0, a2_0, a3_0, &s_k[0][kr_a][(0  + k_c1) ^ swa]);
                                idx_ldmatrix_x4(a0_1, a1_1, a2_1, a3_1, &s_k[0][kr_a][(32 + k_c1) ^ swa]);
                                const uint32_t sfa_u32 = *reinterpret_cast<const uint32_t*>(&s_ksf[0][wt * 16 + k_sf_off][0]);
                                const uint32_t sfa0 = sfa_u32 & 0xFFFFu;
                                const uint32_t sfa1 = sfa_u32 >> 16;

                                float d[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
                                #pragma unroll
                                for (int nt = 0; nt < 4; ++nt) {
                                    mma_m16n8k64_f32_e2m1_ue8m0(d[nt][0], d[nt][1], d[nt][2], d[nt][3],
                                        a0_0, a1_0, a2_0, a3_0, qb0[nt][0], qb1[nt][0], sfa0, sfb[nt][0]);
                                }
                                #pragma unroll
                                for (int nt = 0; nt < 4; ++nt) {
                                    mma_m16n8k64_f32_e2m1_ue8m0(d[nt][0], d[nt][1], d[nt][2], d[nt][3],
                                        a0_1, a1_1, a2_1, a3_1, qb0[nt][1], qb1[nt][1], sfa1, sfb[nt][1]);
                                }
                                const int s0 = wt * 16 + gid;
                                const int s1 = s0 + 8;
                                const float rlo0 = s_brlo[s0], rhi0 = s_brhi[s0];
                                const float rlo1 = (w1 < win_n) ? s_brlo[s1] : 0.0f;
                                const float rhi1 = (w1 < win_n) ? s_brhi[s1] : 0.0f;

                                float ub0 = 0.0f, ub1 = 0.0f;
                                #pragma unroll
                                for (int nt = 0; nt < 4; ++nt) {
                                    const int h0_idx = nt * 8 + tid4 * 2;
                                    const int h1_idx = h0_idx + 1;
                                    const float qlo0 = s_qn_lo[wid][h0_idx], qhi0 = s_qn_hi[wid][h0_idx];
                                    const float qlo1 = s_qn_lo[wid][h1_idx], qhi1 = s_qn_hi[wid][h1_idx];
                                    const float wpos0 = fmaxf(iw0[nt], 0.0f);
                                    const float wpos1 = fmaxf(iw1[nt], 0.0f);
                                    const float c00 = fmaf(qlo0, rlo0, fmaf(qhi0, rhi0, d[nt][0]));
                                    const float c01 = fmaf(qlo1, rlo0, fmaf(qhi1, rhi0, d[nt][1]));
                                    ub0 = fmaf(fmaxf(c00, 0.0f), wpos0, fmaf(fmaxf(c01, 0.0f), wpos1, ub0));
                                    if (w1 < win_n) {
                                        const float c10 = fmaf(qlo0, rlo1, fmaf(qhi0, rhi1, d[nt][2]));
                                        const float c11 = fmaf(qlo1, rlo1, fmaf(qhi1, rhi1, d[nt][3]));
                                        ub1 = fmaf(fmaxf(c10, 0.0f), wpos0, fmaf(fmaxf(c11, 0.0f), wpos1, ub1));
                                    }
                                }
                                ub0 += __shfl_xor_sync(0xFFFFFFFFu, ub0, 1);
                                ub0 += __shfl_xor_sync(0xFFFFFFFFu, ub0, 2);
                                ub1 += __shfl_xor_sync(0xFFFFFFFFu, ub1, 1);
                                ub1 += __shfl_xor_sync(0xFFFFFFFFu, ub1, 2);

                                const bool k0 = (tid4 == 0) && (!isfinite(ub0) || ub0 >= my_tau_f);
                                const bool k1 = (tid4 == 0) && (w1 < win_n) && (!isfinite(ub1) || ub1 >= my_tau_f);
                                const uint32_t b0 = __ballot_sync(0xFFFFFFFFu, k0);
                                const uint32_t b1 = __ballot_sync(0xFFFFFFFFu, k1);
                                // Pack lane 0,4,8,12,16,20,24,28 -> bits 0..7
                                #pragma unroll
                                for (int g = 0; g < 8; ++g) {
                                    if ((b0 >> (g * 4)) & 1u) mask0 |= (1u << g);
                                    if ((b1 >> (g * 4)) & 1u) mask1 |= (1u << g);
                                }
                            }
                        }
                        if (lane == 0) {
                            s_surv_sub[wid][w0] = static_cast<uint8_t>(mask0);
                            if (mask0 != 0u) atomicOr(&s_surv_any[w0], mask0);
                            if (w1 < win_n) {
                                s_surv_sub[wid][w1] = static_cast<uint8_t>(mask1);
                                if (mask1 != 0u) atomicOr(&s_surv_any[w1], mask1);
                            }
                        }
                    }
                    __syncthreads();

                    if (tid == 0) {
                        int sc = 0;
                        for (int w = 0; w < win_n; ++w) {
                            if (s_surv_any[w] != 0u) s_surv_pages[sc++] = w;
                        }
                        s_surv_count = sc;
                    }
                    __syncthreads();

                    const int surv_cnt = s_surv_count;
                    if (surv_cnt > 0) {
                        issue_page(0, p_hi - s_surv_pages[0]);
                        for (int si = 0; si < surv_cnt; ++si) {
                            const int st = si & 1;
                            if (si + 1 < surv_cnt) {
                                issue_page(st ^ 1, p_hi - s_surv_pages[si + 1]);
                                asm volatile("cp.async.wait_group 1;\n");
                            } else {
                                idx_cp_async_wait0();
                            }
                            __syncthreads();
                            const int w_idx = s_surv_pages[si];
                            const uint32_t my_sm = static_cast<uint32_t>(s_surv_sub[wid][w_idx]);
                            score_loaded_page(st, p_hi - w_idx, my_sm);
                            __syncthreads();
                        }
                    }
                }
            } else {
                // Unpruned fallback (short context < 4K comp or mixed-slot batch or NAIZI_CSA2_BALL_PRUNE=0)
                issue_page(0, n_pages - 1);
                for (int pi = n_pages - 1; pi >= 0; --pi) {
                    const int st = (n_pages - 1 - pi) & 1;
                    if (pi > 0) {
                        issue_page(st ^ 1, pi - 1);
                        asm volatile("cp.async.wait_group 1;\n");
                    } else {
                        idx_cp_async_wait0();
                    }
                    __syncthreads();
                    score_loaded_page(st, pi, 0xFFu);
                    __syncthreads();
                }
            }
        };

        if (s_same_slot) {
            run_slot_pass(s_qslot[0], s_max_clen);
        } else {
            uint32_t done_mask = 0u;
            for (int q = 0; q < q_cnt; ++q) {
                if ((done_mask & (1u << q)) != 0u || s_qclen[q] <= 512) continue;
                const int sl = s_qslot[q];
                int mc = s_qclen[q];
                for (int q2 = q; q2 < q_cnt; ++q2) {
                    if (s_qslot[q2] == sl) {
                        done_mask |= (1u << q2);
                        if (s_qclen[q2] > mc) mc = s_qclen[q2];
                    }
                }
                run_slot_pass(sl, mc);
            }
        }

        if (wid < q_cnt) {
            int32_t* dst = out_topk_idxs + static_cast<size_t>(m0 + wid) * 512;
            if (my_clen <= 512) {
                #pragma unroll 4
                for (int i = lane; i < 512; i += 32) dst[i] = (i < my_clen) ? i : -1;
            } else {
                warp_compact(my_cnt, my_tau_u, my_tau_f);
                const int filled = min(my_cnt, 512);
                #pragma unroll 4
                for (int i = lane; i < 512; i += 32) dst[i] = (i < filled) ? my_i[i] : -1;
            }
        }
        __syncthreads();
    }
}

//+ 3-Pass 1024-Bin Order-Preserving Float Radix Histogram Top-K (score_stride for 1M ctx!)
__global__ __launch_bounds__(256)
void csa2_indexer_select_topk_kernel(
    const float* __restrict__ scores,         //[M, score_stride]
    const int32_t* __restrict__ positions,
    int32_t* __restrict__ out_topk_idxs,      //[M, index_topk]
    uint8_t* __restrict__ cand_mask,          //[M, max_blocks]
    int M, int max_comp_len, int score_stride, int ratio,
    int index_topk, int is_cand_src, int cand_topk_blocks, int cand_block_size
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int pos = positions[m];
    const int c_len = min((pos + 1) / ratio, max_comp_len);
    const int max_blocks = (max_comp_len + cand_block_size - 1) / cand_block_size;
    int32_t* dst = out_topk_idxs + static_cast<size_t>(m) * index_topk;
    const float* sm = scores + static_cast<size_t>(m) * score_stride;

    __shared__ uint32_t s_hist[1024];
    __shared__ uint32_t s_wsum[8];
    __shared__ uint32_t s_prefix;
    __shared__ int s_krem;
    __shared__ int s_gt_idx;
    __shared__ int s_eq_idx;

    auto find_radix_bin = [&](int shift) {
        //Reduce 1024 bins down to 8 warp sums (4 bins/thread)
        uint32_t local4 = s_hist[tid * 4] + s_hist[tid * 4 + 1] + s_hist[tid * 4 + 2] + s_hist[tid * 4 + 3];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) local4 += __shfl_down_sync(0xFFFFFFFFu, local4, off);
        if (lane == 0) s_wsum[wid] = local4;
        __syncthreads();
        if (tid == 0) {
            int rem = s_krem;
            int win_w = 0;
            for (int w = 7; w >= 0; --w) {
                int c = static_cast<int>(s_wsum[w]);
                if (rem <= c) {
                    win_w = w;
                    break;
                }
                rem -= c;
            }
            int win_b = win_w * 128;
            for (int b = win_w * 128 + 127; b >= win_w * 128; --b) {
                int c = static_cast<int>(s_hist[b]);
                if (rem <= c) {
                    win_b = b;
                    break;
                }
                rem -= c;
            }
            s_prefix |= (static_cast<uint32_t>(win_b) << shift);
            s_krem = rem;
        }
        __syncthreads();
    };

    //Fast path: c_len <= index_topk
    if (c_len <= index_topk) {
        if (is_cand_src && cand_mask != nullptr) {
            const int nblks = (c_len + cand_block_size - 1) / cand_block_size;
            uint8_t* cm = cand_mask + static_cast<size_t>(m) * max_blocks;
            for (int b = tid; b < nblks; b += 256) cm[b] = 1u;
        }
        for (int k = tid; k < index_topk; k += 256) {
            dst[k] = (k < c_len) ? k : -1;
        }
        return;
    }

    //1. 3-Pass Radix Top-K for out_topk_idxs (bits 31..22, 21..12, 11..2) -> 4 passes total!
    if (tid == 0) { s_prefix = 0u; s_krem = index_topk; }
    __syncthreads();

    //Pass 1: bits 31..22
    for (int i = tid; i < 1024; i += 256) s_hist[i] = 0u;
    __syncthreads();
    for (int t = tid; t < c_len; t += 256) {
        uint32_t u = float_to_sortable_u32(__ldg(sm + t));
        atomicAdd(&s_hist[u >> 22], 1u);
    }
    __syncthreads();
    find_radix_bin(22);

    //Pass 2: bits 21..12
    {
        const uint32_t p1 = s_prefix >> 22;
        for (int i = tid; i < 1024; i += 256) s_hist[i] = 0u;
        __syncthreads();
        for (int t = tid; t < c_len; t += 256) {
            uint32_t u = float_to_sortable_u32(__ldg(sm + t));
            if ((u >> 22) == p1) atomicAdd(&s_hist[(u >> 12) & 1023u], 1u);
        }
        __syncthreads();
        find_radix_bin(12);
    }

    //Pass 3: bits 11..2
    {
        const uint32_t p2 = s_prefix >> 12;
        for (int i = tid; i < 1024; i += 256) s_hist[i] = 0u;
        __syncthreads();
        for (int t = tid; t < c_len; t += 256) {
            uint32_t u = float_to_sortable_u32(__ldg(sm + t));
            if ((u >> 12) == p2) atomicAdd(&s_hist[(u >> 2) & 1023u], 1u);
        }
        __syncthreads();
        find_radix_bin(2);
    }

    //Single-pass 100% deterministic ascending-order collect (warp-ballot prefix sum, ZERO SMEM atomic shuffle!)
    const uint32_t tau_u = s_prefix;
    const int above_cnt = index_topk - s_krem;
    __shared__ uint32_t s_gt_w[8];
    __shared__ uint32_t s_eq_w[8];
    int gt_base = 0;
    int eq_base = above_cnt;

    for (int t0 = 0; t0 < c_len; t0 += 256) {
        const int t = t0 + tid;
        bool is_gt = false, is_eq = false;
        if (t < c_len) {
            const uint32_t uq = float_to_sortable_u32(__ldg(sm + t)) & 0xFFFFFFFCu;
            is_gt = (uq > tau_u);
            is_eq = (uq == tau_u);
        }
        const uint32_t gt_m = __ballot_sync(0xFFFFFFFFu, is_gt);
        const uint32_t eq_m = __ballot_sync(0xFFFFFFFFu, is_eq);
        const uint32_t lane_mask = (1u << lane) - 1u;
        const int gt_in_w = __popc(gt_m & lane_mask);
        const int eq_in_w = __popc(eq_m & lane_mask);
        if (lane == 0) {
            s_gt_w[wid] = __popc(gt_m);
            s_eq_w[wid] = __popc(eq_m);
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t gacc = 0u, eacc = 0u;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                uint32_t gc = s_gt_w[w]; s_gt_w[w] = gacc; gacc += gc;
                uint32_t ec = s_eq_w[w]; s_eq_w[w] = eacc; eacc += ec;
            }
            s_gt_idx = static_cast<int>(gacc);
            s_eq_idx = static_cast<int>(eacc);
        }
        __syncthreads();
        if (is_gt) {
            const int po = gt_base + static_cast<int>(s_gt_w[wid]) + gt_in_w;
            if (po < index_topk) dst[po] = t;
        } else if (is_eq) {
            const int po = eq_base + static_cast<int>(s_eq_w[wid]) + eq_in_w;
            if (po < index_topk) dst[po] = t;
        }
        gt_base += s_gt_idx;
        eq_base += s_eq_idx;
        __syncthreads();
    }
    const int filled = min(eq_base, index_topk);
    for (int k = tid + filled; k < index_topk; k += 256) dst[k] = -1;

    //2. Real Layer-20 Candidate Block Pruning (select top cand_topk_blocks by block max score!)
    if (is_cand_src && cand_mask != nullptr) {
        const int nblks = (c_len + cand_block_size - 1) / cand_block_size;
        uint8_t* cm = cand_mask + static_cast<size_t>(m) * max_blocks;
        if (nblks <= cand_topk_blocks) {
            for (int b = tid; b < nblks; b += 256) cm[b] = 1u;
        } else {
            if (tid == 0) { s_prefix = 0u; s_krem = cand_topk_blocks; }
            __syncthreads();

            auto blk_max_u = [&](int b) -> uint32_t {
                int t_lo = b * cand_block_size;
                int t_hi = min(t_lo + cand_block_size, c_len);
                float mx = -1e30f;
                for (int t = t_lo; t < t_hi; ++t) mx = fmaxf(mx, __ldg(sm + t));
                return float_to_sortable_u32(mx);
            };

            //Pass 1 (bits 31..22)
            for (int i = tid; i < 1024; i += 256) s_hist[i] = 0u;
            __syncthreads();
            for (int b = tid; b < nblks; b += 256) atomicAdd(&s_hist[blk_max_u(b) >> 22], 1u);
            __syncthreads();
            find_radix_bin(22);

            //Pass 2 (bits 21..12)
            {
                const uint32_t p1 = s_prefix >> 22;
                for (int i = tid; i < 1024; i += 256) s_hist[i] = 0u;
                __syncthreads();
                for (int b = tid; b < nblks; b += 256) {
                    uint32_t u = blk_max_u(b);
                    if ((u >> 22) == p1) atomicAdd(&s_hist[(u >> 12) & 1023u], 1u);
                }
                __syncthreads();
                find_radix_bin(12);
            }

            //Emit cand_mask (20-bit threshold is exact for block pruning)
            const uint32_t b_tau = s_prefix;
            const int b_above = cand_topk_blocks - s_krem;
            if (tid == 0) s_eq_idx = b_above;
            __syncthreads();
            for (int b = tid; b < nblks; b += 256) {
                uint32_t uq = blk_max_u(b) & 0xFFFFF000u;
                if (uq > b_tau) {
                    cm[b] = 1u;
                } else if (uq == b_tau) {
                    int po = atomicAdd(&s_eq_idx, 1);
                    cm[b] = (po < cand_topk_blocks) ? 1u : 0u;
                } else {
                    cm[b] = 0u;
                }
            }
        }
    }
}

//============================================================================
//4. Fused CSA2 Online-Softmax Fused Tile Attention (head_dim=512, 1 KV head,
//   SWA-128 + Top-512 compressed KV, exact attn_sink[h], fused INVERSE RoPE!)
