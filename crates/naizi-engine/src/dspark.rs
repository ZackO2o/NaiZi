//! 3-Layer D-Spark Speculative Drafter + Binary-Root Tree + Pre-Packed FP4 Markov-256 Emitter.

use crate::loader::FullModelGpuWeights;
use crate::scratch::GpuScratch;
use anyhow::Result;
use libc::c_void;
use naizi_core::ModelConfig;
use naizi_fabric::DualRailRdmaAllReduce;
use naizi_ffi::*;

pub(crate) fn emit_dspark_3layers_and_markov(
    w: &FullModelGpuWeights,
    s: &GpuScratch,
    rdma: Option<&DualRailRdmaAllReduce>,
    cfg: &ModelConfig,
    cublas: CublasHandle,
    stream: CudaStream,
    aux_stream: CudaStream,
    aux_start_ev: CudaEvent,
    aux_done_ev: CudaEvent,
    b: i32,
    blk: i32,
    k: i32,
    chain_mode: i32,
) -> Result<()> {
    let dsp = w.dspark.as_ref().ok_or_else(|| anyhow::anyhow!("DSpark weights not loaded"))?;
    let tc = &cfg.text_config;
    let m_d = b * blk;
    let h = tc.hidden_size as i32;
    let h_local = (tc.num_attention_heads / w.world_size) as i32;
    let g_local = (tc.o_groups / w.world_size) as i32;
    let sh_inter_local = (tc.moe_intermediate_size / w.world_size) as i32;
    let head_dim = tc.head_dim as i32;
    let rope_dim = tc.qk_rope_head_dim as i32;
    let freqs = w.inv_freqs_swa;

    let fuse_dspark = rdma.is_some() && m_d <= 192;
    let async_dspark_mhc = fuse_dspark && !aux_stream.is_null() && !aux_start_ev.is_null() && !aux_done_ev.is_null();
    static DSP_DRAFT_FP4: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let use_draft_fp4 = *DSP_DRAFT_FP4.get_or_init(|| {
        // Default exact native MXFP8 for D-Spark 3L drafter (verified +10-32% acceptance/tok/s vs 4-bit draft!)
        std::env::var("NAIZI_DSPARK_DRAFT_FP4").map(|v| v == "1").unwrap_or(false)
    });
    static PROF_DEC_DSP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let prof_on = w.rank == 0
        && *PROF_DEC_DSP.get_or_init(|| {
            std::env::var("NAIZI_PROFILE_DEC").map(|v| v == "1").unwrap_or(false)
        });
    let mut t_dsp = std::time::Instant::now();

    // SAFETY: All device pointers, stream handles, and dimensions are validated for the active CUDA context.
    unsafe {
        if prof_on {
            cuda_check(cudaStreamSynchronize(stream), "dsp prof start")?;
            t_dsp = std::time::Instant::now();
        }
        let mut h4_cur = s.d_h4_a;
        let mut h4_nxt = s.d_h4_b;
        let mut attn_pre_done = false;
        let mut final_norm_done = false;
        let mut aux_pending = false;
        cuda_check(
            naizi_expand_embed_mhc4_bf16(s.d_x_norm as *const c_void, h4_cur as *mut c_void, s.d_pre_mix, m_d, h, stream),
            "dspark_expand_mhc4",
        )?;

        for (ml_idx, lw) in dsp.layers.iter().enumerate() {
            if async_dspark_mhc && attn_pre_done {
                // Hide Attn Sinkhorn-20 on aux_stream behind DSpark QKV + BiDir Attn + Wo!
                cuda_check(cudaEventRecord(aux_start_ev, stream), "dsp rec aux_start attn")?;
                cuda_check(cudaStreamWaitEvent(aux_stream, aux_start_ev, 0), "dsp wait aux_start attn")?;
                cuda_check(
                    naizi_mhc_sinkhorn20_bf16(
                        cublas, h4_cur as *const c_void, lw.hc_attn_fn, lw.hc_attn_scale, lw.hc_attn_base,
                        s.d_mhc_mix_25, s.d_attn_pre, s.d_post_mix, s.d_comb_mix,
                        m_d, h, tc.rms_norm_eps, tc.hc_eps, tc.hc_sinkhorn_iters as i32, aux_stream,
                    ),
                    "dspark_mhc_attn_aux",
                )?;
                cuda_check(cudaEventRecord(aux_done_ev, aux_stream), "dsp rec aux_done attn")?;
                aux_pending = true;
            } else {
                cuda_check(
                    naizi_mhc_sinkhorn20_bf16(
                        cublas, h4_cur as *const c_void, lw.hc_attn_fn, lw.hc_attn_scale, lw.hc_attn_base,
                        s.d_mhc_mix_25, s.d_attn_pre, s.d_post_mix, s.d_comb_mix,
                        m_d, h, tc.rms_norm_eps, tc.hc_eps, tc.hc_sinkhorn_iters as i32, stream,
                    ),
                    "dspark_mhc_attn",
                )?;
            }
            if !attn_pre_done {
                cuda_check(
                    naizi_mhc_pre_collapse_rmsnorm_bf16(
                        h4_cur as *const c_void, s.d_pre_mix, lw.attn_norm as *const c_void,
                        s.d_x_norm as *mut c_void, m_d, h, tc.rms_norm_eps, stream,
                    ),
                    "dspark_mhc_attn_pre",
                )?;
            }
            attn_pre_done = false;

            let dspark_split_qkv = {
                static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                // DSpark 3L QKV is tiny (2.3 MB -> 9 us DRAM); skipping 3x 2-hop Ring-4 barriers saves ~180 us/draft!
                *ON.get_or_init(|| std::env::var("NAIZI_DSPARK_SPLIT_QKV").map(|v| v == "1").unwrap_or(false))
            };
            let dspark_split_max_m: i32 = {
                static MAX_M: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
                *MAX_M.get_or_init(|| {
                    std::env::var("NAIZI_TP4_SPLIT_QKV_MAX_M")
                        .ok()
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(12)
                })
            };
            let use_split4_qkv = dspark_split_qkv
                && w.world_size == 4
                && rdma.is_some()
                && m_d >= 1
                && m_d <= dspark_split_max_m
                && (lw.wq_a.n & 127) == 0
                && lw.wkv.n == 512
                && (lw.wq_a.k & 31) == 0;
            if use_split4_qkv {
                let (wqa, wkv, wqb) = (lw.wq_a, lw.wkv, lw.wq_b);
                let r = rdma.ok_or_else(|| anyhow::anyhow!("RDMA fabric required"))?;
                let n_qa_q = (wqa.n >> 2) as usize;
                let n_kv_q = (wkv.n >> 2) as usize;
                let k_u = wqa.k as usize;
                let wqa_sub = wqa.w.add(w.rank * n_qa_q * k_u);
                let sqa_sub = wqa.s.add(w.rank * (n_qa_q >> 5) * (k_u >> 5));
                let wkv_sub = wkv.w.add(w.rank * n_kv_q * k_u);
                let skv_sub = wkv.s.add(w.rank * (n_kv_q >> 5) * (k_u >> 5));
                let chunk_elems = (m_d as usize) * (n_qa_q + n_kv_q);
                let my_base = s.d_sub_out.add(w.rank * chunk_elems);
                let my_kv = my_base.add((m_d as usize) * n_qa_q);
                cuda_check(
                    naizi_mxfp8_fused_qkv_bf16(
                        s.d_x_norm as *const c_void,
                        wqa_sub, sqa_sub, n_qa_q as i32,
                        wkv_sub, skv_sub, n_kv_q as i32,
                        my_base as *mut c_void, my_kv as *mut c_void,
                        m_d, wqa.k, stream,
                    ),
                    "dspark_fused_qkv_tp4_split",
                )?;
                r.allgather_qkv_unpack_norm_rope_4rank(
                    my_base as *const c_void,
                    lw.q_norm as *const c_void,
                    lw.kv_norm as *const c_void,
                    s.d_positions, freqs,
                    s.d_qr as *mut c_void,
                    s.d_kv_win as *mut c_void,
                    m_d, wqa.n, tc.rms_norm_eps, stream,
                )?;
                if use_draft_fp4 {
                    cuda_check(
                        naizi_mxfp4_draft_linear_bf16(
                            s.d_qr as *const c_void, wqb.w, wqb.s,
                            s.d_q as *mut c_void, m_d, wqb.n, wqb.k, stream,
                        ),
                        "dspark_wq_b_mxfp4",
                    )?;
                } else {
                    cuda_check(
                        naizi_mxfp8_linear_bf16_ex(
                            s.d_qr as *const c_void, wqb.w, wqb.s,
                            s.d_q as *mut c_void, m_d, wqb.n, wqb.k, 0, 0, stream,
                        ),
                        "dspark_wq_b_mxfp8",
                    )?;
                }
                cuda_check(
                    naizi_apply_rope_yarn_bf16(s.d_q as *mut c_void, s.d_positions, freqs, m_d, h_local, head_dim, rope_dim, 0, stream),
                    "dspark_rope_q",
                )?;
                let save_off_rows: Option<usize> = if (chain_mode == 0 || chain_mode == 2) && b <= 4 {
                    Some(0)
                } else if chain_mode == 1 && b == 1 {
                    Some(blk as usize)
                } else if chain_mode == 3 && b == 1 {
                    Some((2 * blk) as usize)
                } else {
                    None
                };
                if let Some(off_r) = save_off_rows {
                    cuda_check(
                        cudaMemcpyAsync(
                            s.dspark_chain1_kv[ml_idx].add(off_r * (head_dim as usize)) as *mut c_void,
                            s.d_kv_win as *const c_void,
                            (m_d as usize) * (head_dim as usize) * 2,
                            CUDA_MEMCPY_DEVICE_TO_DEVICE,
                            stream,
                        ),
                        "dspark_save_chain1_kv",
                    )?;
                }
                let (chain1_ptr, h_local_enc) = if chain_mode == 1 && b <= 4 {
                    (s.dspark_chain1_kv[ml_idx] as *const c_void, h_local | (blk << 16))
                } else if chain_mode == 3 && b == 1 {
                    (s.dspark_chain1_kv[ml_idx] as *const c_void, h_local | ((2 * blk) << 16))
                } else if chain_mode == 4 && b == 1 {
                    (s.dspark_chain1_kv[ml_idx] as *const c_void, h_local | ((3 * blk) << 16))
                } else {
                    (std::ptr::null(), h_local)
                };
                cuda_check(
                    naizi_dspark_bidir_flash_attn_bf16(
                        s.d_q as *const c_void, s.dspark_win_kv[ml_idx] as *const c_void,
                        s.d_dspark_slot_ids, s.d_dspark_win_start, s.d_dspark_win_count,
                        chain1_ptr,
                        s.d_kv_win as *const c_void, lw.attn_sink, s.d_positions, freqs,
                        s.d_attn_out as *mut c_void, b, blk, h_local_enc, stream,
                    ),
                    "dspark_bidir_attn",
                )?;
            } else {
                let (wqa, wkv, wqb) = (lw.wq_a, lw.wkv, lw.wq_b);
                cuda_check(
                    naizi_mxfp8_fused_qkv_bf16(
                        s.d_x_norm as *const c_void,
                        wqa.w, wqa.s, wqa.n, wkv.w, wkv.s, wkv.n,
                        s.d_qr as *mut c_void, s.d_kv_win as *mut c_void,
                        m_d, wqa.k, stream,
                    ),
                    "dspark_fused_qkv_mxfp8",
                )?;
                cuda_check(
                    naizi_rmsnorm_bf16(s.d_qr as *const c_void, lw.q_norm as *const c_void, s.d_qr as *mut c_void, m_d, tc.q_lora_rank as i32, tc.rms_norm_eps, stream),
                    "dspark_q_norm_mxfp8",
                )?;
                if use_draft_fp4 {
                    cuda_check(
                        naizi_mxfp4_draft_linear_bf16(
                            s.d_qr as *const c_void, wqb.w, wqb.s,
                            s.d_q as *mut c_void, m_d, wqb.n, wqb.k, stream,
                        ),
                        "dspark_wq_b_mxfp4",
                    )?;
                } else {
                    cuda_check(
                        naizi_mxfp8_linear_bf16_ex(
                            s.d_qr as *const c_void, wqb.w, wqb.s,
                            s.d_q as *mut c_void, m_d, wqb.n, wqb.k, 0, 0, stream,
                        ),
                        "dspark_wq_b_mxfp8",
                    )?;
                }
                cuda_check(
                    naizi_apply_rope_yarn_bf16(s.d_q as *mut c_void, s.d_positions, freqs, m_d, h_local, head_dim, rope_dim, 0, stream),
                    "dspark_rope_q",
                )?;
                cuda_check(
                    naizi_dspark_kv_norm_rope_qdq_scatter_bf16(
                        s.d_kv_win as *mut c_void, lw.kv_norm as *const c_void,
                        s.d_positions, freqs, std::ptr::null(), std::ptr::null_mut(),
                        m_d, tc.rms_norm_eps, stream,
                    ),
                    "dspark_kv_prep",
                )?;
                let save_off_rows: Option<usize> = if (chain_mode == 0 || chain_mode == 2) && b <= 4 {
                    Some(0)
                } else if chain_mode == 1 && b == 1 {
                    Some(blk as usize)
                } else if chain_mode == 3 && b == 1 {
                    Some((2 * blk) as usize)
                } else {
                    None
                };
                if let Some(off_r) = save_off_rows {
                    cuda_check(
                        cudaMemcpyAsync(
                            s.dspark_chain1_kv[ml_idx].add(off_r * (head_dim as usize)) as *mut c_void,
                            s.d_kv_win as *const c_void,
                            (m_d as usize) * (head_dim as usize) * 2,
                            CUDA_MEMCPY_DEVICE_TO_DEVICE,
                            stream,
                        ),
                        "dspark_save_chain1_kv",
                    )?;
                }
                let (chain1_ptr, h_local_enc) = if chain_mode == 1 && b <= 4 {
                    (s.dspark_chain1_kv[ml_idx] as *const c_void, h_local | (blk << 16))
                } else if chain_mode == 3 && b == 1 {
                    (s.dspark_chain1_kv[ml_idx] as *const c_void, h_local | ((2 * blk) << 16))
                } else if chain_mode == 4 && b == 1 {
                    (s.dspark_chain1_kv[ml_idx] as *const c_void, h_local | ((3 * blk) << 16))
                } else {
                    (std::ptr::null(), h_local)
                };
                cuda_check(
                    naizi_dspark_bidir_flash_attn_bf16(
                        s.d_q as *const c_void, s.dspark_win_kv[ml_idx] as *const c_void,
                        s.d_dspark_slot_ids, s.d_dspark_win_start, s.d_dspark_win_count,
                        chain1_ptr,
                        s.d_kv_win as *const c_void, lw.attn_sink, s.d_positions, freqs,
                        s.d_attn_out as *mut c_void, b, blk, h_local_enc, stream,
                    ),
                    "dspark_bidir_attn",
                )?;
            }

            cuda_check(
                naizi_mxfp8_grouped_wo_a_bf16(
                    s.d_attn_out as *const c_void, lw.wo_a.w, lw.wo_a.s,
                    s.d_wo_mid as *mut c_void, m_d, g_local, lw.wo_a.k, lw.wo_a.n / g_local, stream,
                ),
                "dspark_wo_a_mxfp8",
            )?;
            if use_draft_fp4 {
                cuda_check(
                    naizi_mxfp4_draft_linear_bf16(
                        s.d_wo_mid as *const c_void, lw.wo_b.w, lw.wo_b.s,
                        s.d_attn_partial as *mut c_void, m_d, lw.wo_b.n, lw.wo_b.k, stream,
                    ),
                    "dspark_wo_b_mxfp4",
                )?;
            } else {
                cuda_check(
                    naizi_mxfp8_linear_bf16_ex(
                        s.d_wo_mid as *const c_void, lw.wo_b.w, lw.wo_b.s,
                        s.d_attn_partial as *mut c_void, m_d, lw.wo_b.n, lw.wo_b.k, 0, 0, stream,
                    ),
                    "dspark_wo_b_mxfp8",
                )?;
            }

            if let Some(r) = rdma {
                if aux_pending {
                    cuda_check(cudaStreamWaitEvent(stream, aux_done_ev, 0), "dsp wait aux")?;
                    aux_pending = false;
                }
                if fuse_dspark {
                    r.allreduce_mhc_post_and_pre_norm_small(
                        s.d_attn_partial as *const c_void, false,
                        h4_cur as *const c_void, s.d_post_mix, s.d_comb_mix,
                        s.d_attn_pre, lw.ffn_norm as *const c_void,
                        h4_nxt as *mut c_void, s.d_x_norm as *mut c_void,
                        m_d, h, tc.rms_norm_eps, stream,
                    )?;
                } else {
                    r.allreduce_mhc_post(
                        s.d_attn_partial as *const c_void, false,
                        h4_cur as *const c_void, s.d_post_mix, s.d_comb_mix,
                        h4_nxt as *mut c_void, s.d_sub_out as *mut c_void, m_d, h, stream,
                    )?;
                }
            } else {
                cuda_check(
                    naizi_mhc_post_combine_bf16(
                        h4_cur as *const c_void, s.d_attn_partial as *const c_void,
                        s.d_post_mix, s.d_comb_mix, h4_nxt as *mut c_void, m_d, h, stream,
                    ),
                    "dspark_mhc_attn_post",
                )?;
            }
            std::mem::swap(&mut h4_cur, &mut h4_nxt);

            //DSpark FFN (128 experts, top-3 with drafter-only lossless Top-P!)
            if async_dspark_mhc {
                // Hide FFN Sinkhorn-20 on aux_stream behind DSpark Router + Shared + 128-Expert MoE!
                cuda_check(cudaEventRecord(aux_start_ev, stream), "dsp rec aux_start ffn")?;
                cuda_check(cudaStreamWaitEvent(aux_stream, aux_start_ev, 0), "dsp wait aux_start ffn")?;
                cuda_check(
                    naizi_mhc_sinkhorn20_bf16(
                        cublas, h4_cur as *const c_void, lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base,
                        s.d_mhc_mix_25, s.d_pre_mix, s.d_post_mix, s.d_comb_mix,
                        m_d, h, tc.rms_norm_eps, tc.hc_eps, tc.hc_sinkhorn_iters as i32, aux_stream,
                    ),
                    "dspark_mhc_ffn_aux",
                )?;
                cuda_check(cudaEventRecord(aux_done_ev, aux_stream), "dsp rec aux_done ffn")?;
                aux_pending = true;
            } else {
                cuda_check(
                    naizi_mhc_sinkhorn20_bf16(
                        cublas, h4_cur as *const c_void, lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base,
                        s.d_mhc_mix_25, s.d_pre_mix, s.d_post_mix, s.d_comb_mix,
                        m_d, h, tc.rms_norm_eps, tc.hc_eps, tc.hc_sinkhorn_iters as i32, stream,
                    ),
                    "dspark_mhc_ffn",
                )?;
            }
            if !fuse_dspark {
                cuda_check(
                    naizi_mhc_pre_collapse_rmsnorm_bf16(
                        h4_cur as *const c_void, s.d_attn_pre, lw.ffn_norm as *const c_void,
                        s.d_x_norm as *mut c_void, m_d, h, tc.rms_norm_eps, stream,
                    ),
                    "dspark_mhc_ffn_pre",
                )?;
            }
            cuda_check(
                naizi_moe_router_sqrtsoftplus_topk6_vl(
                    cublas, s.d_x_norm as *const c_void, lw.gate_w_bf16 as *const c_void, lw.gate_bias_f32,
                    std::ptr::null(), std::ptr::null(),
                    s.d_router_logits, s.d_topk_ids, s.d_topk_wts,
                    m_d, h, tc.dspark_n_routed_experts as i32, tc.dspark_num_experts_per_tok as i32, tc.routed_scaling_factor, 4, stream,
                ),
                "dspark_router",
            )?;
            cuda_check(
                naizi_mxfp8_shared_mlp_to_f32(
                    s.d_x_norm as *const c_void,
                    lw.shared_w1.w, lw.shared_w1.s,
                    lw.shared_w3.w, lw.shared_w3.s,
                    lw.shared_w2.w, lw.shared_w2.s,
                    s.d_moe_accum_f32,
                    s.d_sh_gate as *mut c_void, s.d_sh_up as *mut c_void,
                    m_d, h, sh_inter_local, tc.swiglu_limit, stream,
                ),
                "dspark_shared_mxfp8",
            )?;
            let r_exp = &lw.routed;
            cuda_check(
                naizi_mxfp4_moe_ep_batched_forward(
                    s.d_x_norm as *const c_void, s.d_topk_ids, s.d_topk_wts,
                    r_exp.w1_ptrs, r_exp.s1_ptrs,
                    r_exp.w3_ptrs, r_exp.s3_ptrs,
                    r_exp.w2_ptrs, r_exp.s2_ptrs,
                    s.d_moe_accum_f32, s.d_moe_gate as *mut c_void, s.d_moe_group_scratch,
                    m_d, tc.dspark_num_experts_per_tok as i32, h, r_exp.inter,
                    r_exp.exp_start, r_exp.exp_count, tc.swiglu_limit, stream,
                ),
                "dspark_moe_mxfp4",
            )?;

            if let Some(r) = rdma {
                if aux_pending {
                    cuda_check(cudaStreamWaitEvent(stream, aux_done_ev, 0), "dsp wait aux")?;
                    aux_pending = false;
                }
                if fuse_dspark {
                    let next_norm_w = if ml_idx + 1 < dsp.layers.len() {
                        dsp.layers[ml_idx + 1].attn_norm
                    } else {
                        dsp.final_norm
                    };
                    r.allreduce_mhc_post_and_pre_norm_small(
                        s.d_moe_accum_f32 as *const c_void, true,
                        h4_cur as *const c_void, s.d_post_mix, s.d_comb_mix,
                        s.d_pre_mix, next_norm_w as *const c_void,
                        h4_nxt as *mut c_void, s.d_x_norm as *mut c_void,
                        m_d, h, tc.rms_norm_eps, stream,
                    )?;
                    std::mem::swap(&mut h4_cur, &mut h4_nxt);
                    if ml_idx + 1 < dsp.layers.len() {
                        attn_pre_done = true;
                    } else {
                        final_norm_done = true;
                    }
                } else {
                    r.allreduce_mhc_post(
                        s.d_moe_accum_f32 as *const c_void, true,
                        h4_cur as *const c_void, s.d_post_mix, s.d_comb_mix,
                        h4_nxt as *mut c_void, s.d_sub_out as *mut c_void, m_d, h, stream,
                    )?;
                    std::mem::swap(&mut h4_cur, &mut h4_nxt);
                }
            } else {
                cuda_check(
                    naizi_combine_f32_bf16_to_bf16(s.d_moe_accum_f32, std::ptr::null(), s.d_sub_out as *mut c_void, m_d * h, stream),
                    "dspark_f32_to_bf16",
                )?;
                cuda_check(
                    naizi_mhc_post_combine_bf16(
                        h4_cur as *const c_void, s.d_sub_out as *const c_void,
                        s.d_post_mix, s.d_comb_mix, h4_nxt as *mut c_void, m_d, h, stream,
                    ),
                    "dspark_mhc_ffn_post",
                )?;
                std::mem::swap(&mut h4_cur, &mut h4_nxt);
            }
        }

        if !final_norm_done {
            cuda_check(
                naizi_mhc_pre_collapse_rmsnorm_bf16(
                    h4_cur as *const c_void, s.d_pre_mix, dsp.final_norm as *const c_void,
                    s.d_x_norm as *mut c_void, m_d, h, tc.rms_norm_eps, stream,
                ),
                "dspark_final_norm",
            )?;
        }
        let compact_head = chain_mode != 2 && b >= 2 && k < blk;
        let (head_in_ptr, m_head, markov_blk_stride) = if compact_head {
            cuda_check(
                naizi_compact_blk_rows_bf16(
                    s.d_x_norm as *const c_void, s.d_attn_out as *mut c_void,
                    b, blk, k, h, stream,
                ),
                "dspark_compact_head_rows",
            )?;
            (s.d_attn_out as *const c_void, b * k, k)
        } else if chain_mode == 2 && b == 1 {
            (s.d_x_norm as *const c_void, k.clamp(3, m_d), blk)
        } else {
            (s.d_x_norm as *const c_void, m_d, blk)
        };
        let t_3l_ms = if prof_on {
            cuda_check(cudaStreamSynchronize(stream), "dsp prof 3l")?;
            t_dsp.elapsed().as_secs_f64() * 1000.0
        } else {
            0.0
        };
        emit_dspark_lm_head_and_markov(
            w, s, rdma, cublas, stream, head_in_ptr, m_head, markov_blk_stride, b, blk, k, h, chain_mode, prof_on, t_3l_ms,
        )?;
    }
    Ok(())
}

unsafe fn emit_dspark_lm_head_and_markov(
    w: &FullModelGpuWeights,
    s: &GpuScratch,
    rdma: Option<&DualRailRdmaAllReduce>,
    cublas: CublasHandle,
    stream: CudaStream,
    head_in_ptr: *const c_void,
    m_head: i32,
    markov_blk_stride: i32,
    b: i32,
    blk: i32,
    k: i32,
    h: i32,
    chain_mode: i32,
    prof_on: bool,
    t_3l_ms: f64,
) -> Result<()> {
    let mut t_hm = std::time::Instant::now();
    let dsp = w.dspark.as_ref().ok_or_else(|| anyhow::anyhow!("DSpark weights not loaded"))?;
    static DSP_HEAD_FP6: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let use_dsp_fp6 = *DSP_HEAD_FP6.get_or_init(|| {
        std::env::var("NAIZI_DSPARK_HEAD_FP6").map(|v| v != "0").unwrap_or(true)
    });
    static DSP_HEAD_FP4: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let use_dsp_fp4 = *DSP_HEAD_FP4.get_or_init(|| {
        std::env::var("NAIZI_DSPARK_HEAD_FP4").map(|v| v != "0").unwrap_or(true)
    });
    if use_dsp_fp6 {
        cuda_check(
            naizi_mxfp6_dspark_head_linear_f32(cublas, head_in_ptr, w.head.w as *const c_void, s.d_logits_local, m_head, w.head.n, w.head.k, stream),
            "dspark_lm_head_mxfp6",
        )?;
    } else if use_dsp_fp4 {
        cuda_check(
            naizi_mxfp4_dspark_head_linear_f32(cublas, head_in_ptr, w.head.w as *const c_void, s.d_logits_local, m_head, w.head.n, w.head.k, stream),
            "dspark_lm_head_mxfp4",
        )?;
    } else {
        cuda_check(
            naizi_bf16_head_linear_f32(cublas, head_in_ptr, w.head.w as *const c_void, s.d_logits_local, m_head, w.head.n, w.head.k, stream),
            "dspark_lm_head_bf16",
        )?;
    }
    let t_head_ms = if prof_on {
        cuda_check(cudaStreamSynchronize(stream), "dsp prof head")?;
        let ms = t_hm.elapsed().as_secs_f64() * 1000.0;
        t_hm = std::time::Instant::now();
        ms
    } else {
        0.0
    };

    if let (2, 1, Some(r)) = (chain_mode, b, rdma) {
        let k_clamped = k.clamp(3, 8);
        r.dspark_markov_tree_2rank(
            s.d_logits_local, s.d_dspark_prev_toks,
            dsp.markov_embed as *const c_void, dsp.markov_head as *const c_void,
            s.d_argmax_part as *mut c_void, s.d_dspark_sample_params,
            s.d_dspark_draft_out, s.d_dspark_conf_out, s.d_dspark_draft_top32 as *mut c_void,
            w.vocab_local as i32, w.vocab_start as i32, dsp.markov_rank, k_clamped, stream,
        )?;
        if !dsp.confidence_proj.is_null() {
            cuda_check(
                naizi_dspark_confidence_head_tree(
                    s.d_x_norm as *const c_void,
                    s.d_dspark_prev_toks,
                    s.d_dspark_draft_out,
                    dsp.markov_embed as *const c_void,
                    dsp.confidence_proj,
                    s.d_dspark_conf_out,
                    h, dsp.markov_rank, k_clamped, stream,
                ),
                "dspark_confidence_head_tree",
            )?;
        }
    } else {
        if let Some(r) = rdma {
            let max_b = if w.world_size == 4 { 32 } else { 16 };
            let sp_ptr = if b <= max_b { s.d_dspark_sample_params as *const DsparkSampleParams } else { std::ptr::null() };
            for step_j in 0..k {
                r.dspark_markov_step_2rank(
                    s.d_logits_local, s.d_dspark_prev_toks,
                    dsp.markov_embed as *const c_void, dsp.markov_head as *const c_void,
                    s.d_argmax_part as *mut c_void, sp_ptr, s.d_dspark_draft_out,
                    s.d_dspark_draft_top32 as *mut c_void,
                    b, markov_blk_stride, k, step_j, w.vocab_local as i32, w.vocab_start as i32, dsp.markov_rank, stream,
                )?;
            }
        } else {
            for step_j in 0..k {
                cuda_check(
                    naizi_dspark_markov_step_1rank(
                        s.d_logits_local, s.d_dspark_prev_toks,
                        dsp.markov_embed as *const c_void, dsp.markov_head as *const c_void,
                        s.d_argmax_part as *mut c_void, s.d_dspark_draft_out,
                        b, markov_blk_stride, k, step_j, w.vocab_local as i32, w.vocab_start as i32, dsp.markov_rank, stream,
                    ),
                    "dspark_markov_1rank",
                )?;
            }
        }
        if !dsp.confidence_proj.is_null() {
            cuda_check(
                naizi_dspark_confidence_head(
                    s.d_x_norm as *const c_void,
                    s.d_dspark_prev_toks,
                    s.d_dspark_draft_out,
                    dsp.markov_embed as *const c_void,
                    dsp.confidence_proj,
                    s.d_dspark_conf_out,
                    b, blk, k, h, dsp.markov_rank, stream,
                ),
                "dspark_confidence_head",
            )?;
        }
    }
    if prof_on {
        cuda_check(cudaStreamSynchronize(stream), "dsp prof end")?;
        let t_mk_ms = t_hm.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "[DSP-PROF B={} blk={} m_head={} K={} mode={}] TOT={:.2}ms | 3L={:.2} | head={:.2} | markov+conf={:.2}",
            b, blk, m_head, k, chain_mode, t_3l_ms + t_head_ms + t_mk_ms, t_3l_ms, t_head_ms, t_mk_ms
        );
    }
    Ok(())
}

