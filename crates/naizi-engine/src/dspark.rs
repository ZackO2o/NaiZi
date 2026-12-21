//! 3-Layer D-Spark Speculative Drafter + Binary-Root Tree + Pre-Packed FP4 Markov-256 Emitter.

use crate::loader::{FullModelGpuWeights, WoBWeight};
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

    let fuse_dspark = rdma.is_some() && m_d <= 96;
    let async_dspark_mhc = fuse_dspark && !aux_stream.is_null() && !aux_start_ev.is_null() && !aux_done_ev.is_null();

    // SAFETY: All device pointers, stream handles, and dimensions are validated for the active CUDA context.
    unsafe {
        let mut h4_cur = s.d_h4_a;
        let mut h4_nxt = s.d_h4_b;
        let mut attn_pre_done = false;
        let mut final_norm_done = false;
        let mut aux_pending = false;
        cuda_check(
            mz_expand_embed_mhc4_bf16(s.d_x_norm as *const c_void, h4_cur as *mut c_void, s.d_pre_mix, m_d, h, stream),
            "dspark_expand_mhc4",
        )?;

        for (ml_idx, lw) in dsp.layers.iter().enumerate() {
            if async_dspark_mhc && attn_pre_done {
                // Hide Attn Sinkhorn-20 on aux_stream behind DSpark QKV + BiDir Attn + Wo!
                cuda_check(cudaEventRecord(aux_start_ev, stream), "dsp rec aux_start attn")?;
                cuda_check(cudaStreamWaitEvent(aux_stream, aux_start_ev, 0), "dsp wait aux_start attn")?;
                cuda_check(
                    mz_mhc_sinkhorn20_bf16(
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
                    mz_mhc_sinkhorn20_bf16(
                        cublas, h4_cur as *const c_void, lw.hc_attn_fn, lw.hc_attn_scale, lw.hc_attn_base,
                        s.d_mhc_mix_25, s.d_attn_pre, s.d_post_mix, s.d_comb_mix,
                        m_d, h, tc.rms_norm_eps, tc.hc_eps, tc.hc_sinkhorn_iters as i32, stream,
                    ),
                    "dspark_mhc_attn",
                )?;
            }
            if !attn_pre_done {
                cuda_check(
                    mz_mhc_pre_collapse_rmsnorm_bf16(
                        h4_cur as *const c_void, s.d_pre_mix, lw.attn_norm as *const c_void,
                        s.d_x_norm as *mut c_void, m_d, h, tc.rms_norm_eps, stream,
                    ),
                    "dspark_mhc_attn_pre",
                )?;
            }
            attn_pre_done = false;

            cuda_check(
                dgx_exl3_fused_qkv_bf16(
                    s.d_x_norm as *const c_void,
                    lw.wq_a.trellis, lw.wq_a.suh, lw.wq_a.svh, lw.wq_a.n, lw.wq_a.rate_x2,
                    lw.wkv.trellis, lw.wkv.suh, lw.wkv.svh, lw.wkv.n, lw.wkv.rate_x2,
                    s.d_qr as *mut c_void, s.d_kv_win as *mut c_void,
                    s.d_a_had, s.d_splitk, m_d, lw.wq_a.k, lw.wq_a.codebook, stream,
                ),
                "dspark_fused_qkv",
            )?;
            if m_d <= 96 && (lw.wq_b.k & 127) == 0 && lw.wq_b.k <= 2048 {
                cuda_check(
                    dgx_exl3_rmsnorm_pre_hadamard_bf16_to_f16(
                        s.d_qr as *const c_void, lw.q_norm as *const c_void, lw.wq_b.suh,
                        s.d_a_had, m_d, lw.wq_b.k, tc.rms_norm_eps, stream,
                    ),
                    "dspark_q_norm_prehad",
                )?;
                cuda_check(
                    dgx_exl3_linear_prehad_ex(
                        s.d_a_had, lw.wq_b.trellis, lw.wq_b.svh,
                        s.d_q as *mut c_void, s.d_splitk,
                        m_d, lw.wq_b.n, lw.wq_b.k, lw.wq_b.rate_x2, lw.wq_b.codebook, 0, 0, 1.0, stream,
                    ),
                    "dspark_wq_b_prehad",
                )?;
            } else {
                cuda_check(
                    mz_rmsnorm_bf16(s.d_qr as *const c_void, lw.q_norm as *const c_void, s.d_qr as *mut c_void, m_d, tc.q_lora_rank as i32, tc.rms_norm_eps, stream),
                    "dspark_q_norm",
                )?;
                cuda_check(
                    dgx_exl3_linear_bf16_ex(
                        s.d_qr as *const c_void, lw.wq_b.trellis, lw.wq_b.suh, lw.wq_b.svh,
                        s.d_q as *mut c_void, s.d_a_had, s.d_splitk,
                        m_d, lw.wq_b.n, lw.wq_b.k, lw.wq_b.rate_x2, lw.wq_b.codebook, 0, 0, 1.0, stream,
                    ),
                    "dspark_wq_b",
                )?;
            }
            cuda_check(
                mz_apply_rope_yarn_bf16(s.d_q as *mut c_void, s.d_positions, freqs, m_d, h_local, head_dim, rope_dim, 0, stream),
                "dspark_rope_q",
            )?;
            cuda_check(
                mz_dspark_kv_norm_rope_qdq_scatter_bf16(
                    s.d_kv_win as *mut c_void, lw.kv_norm as *const c_void,
                    s.d_positions, freqs, std::ptr::null(), std::ptr::null_mut(),
                    m_d, tc.rms_norm_eps, stream,
                ),
                "dspark_kv_prep",
            )?;
            //CHAIN2: Round 1 (chain_mode==0 or tree chain_mode==2, b<=4) saves 5 draft KV vecs; Round 2 (chain_mode==1) attends to them!
            if (chain_mode == 0 || chain_mode == 2) && b <= 4 {
                cuda_check(
                    cudaMemcpyAsync(
                        s.dspark_chain1_kv[ml_idx] as *mut c_void,
                        s.d_kv_win as *const c_void,
                        (m_d as usize) * (head_dim as usize) * 2,
                        CUDA_MEMCPY_DEVICE_TO_DEVICE,
                        stream,
                    ),
                    "dspark_save_chain1_kv",
                )?;
            }
            let chain1_ptr = if chain_mode == 1 && b <= 4 {
                s.dspark_chain1_kv[ml_idx] as *const c_void
            } else {
                std::ptr::null()
            };
            cuda_check(
                mz_dspark_bidir_flash_attn_bf16(
                    s.d_q as *const c_void, s.dspark_win_kv[ml_idx] as *const c_void,
                    s.d_dspark_slot_ids, s.d_dspark_win_start, s.d_dspark_win_count,
                    chain1_ptr,
                    s.d_kv_win as *const c_void, lw.attn_sink, s.d_positions, freqs,
                    s.d_attn_out as *mut c_void, b, blk, h_local, stream,
                ),
                "dspark_bidir_attn",
            )?;

            let sl0 = &lw.wo_a_slices[0];
            if m_d <= 96 && sl0.codebook == 2 && (sl0.n / 128) * g_local <= 40 {
                if let WoBWeight::Exl3(wb) = lw.wo_b {
                    cuda_check(
                        dgx_exl3_grouped_wo_a_to_wob_prehad_ex(
                            s.d_attn_out as *const c_void, lw.wo_a_trellis_ptrs, lw.wo_a_suh_ptrs, lw.wo_a_svh_ptrs,
                            wb.suh, s.d_wo_mid as *mut c_void, s.d_a_had, s.d_splitk,
                            m_d, g_local, sl0.k, sl0.n, sl0.rate_x2, sl0.codebook, stream,
                        ),
                        "dspark_wo_a_fused",
                    )?;
                    cuda_check(
                        dgx_exl3_linear_prehad_ex(
                            s.d_wo_mid as *const c_void, wb.trellis, wb.svh,
                            s.d_attn_partial as *mut c_void, s.d_splitk,
                            m_d, wb.n, wb.k, wb.rate_x2, wb.codebook, 0, 0, 1.0, stream,
                        ),
                        "dspark_wo_b_prehad",
                    )?;
                } else {
                    cuda_check(
                        dgx_exl3_grouped_wo_a_bf16_ex(
                            s.d_attn_out as *const c_void, lw.wo_a_trellis_ptrs, lw.wo_a_suh_ptrs, lw.wo_a_svh_ptrs,
                            s.d_wo_mid as *mut c_void, s.d_a_had, s.d_splitk, m_d, g_local, sl0.k, sl0.n, sl0.rate_x2, sl0.codebook, stream,
                        ),
                        "dspark_wo_a",
                    )?;
                }
            } else {
                cuda_check(
                    dgx_exl3_grouped_wo_a_bf16_ex(
                        s.d_attn_out as *const c_void, lw.wo_a_trellis_ptrs, lw.wo_a_suh_ptrs, lw.wo_a_svh_ptrs,
                        s.d_wo_mid as *mut c_void, s.d_a_had, s.d_splitk, m_d, g_local, sl0.k, sl0.n, sl0.rate_x2, sl0.codebook, stream,
                    ),
                    "dspark_wo_a",
                )?;
                if let WoBWeight::Exl3(wb) = lw.wo_b {
                    cuda_check(
                        dgx_exl3_linear_bf16_ex(
                            s.d_wo_mid as *const c_void, wb.trellis, wb.suh, wb.svh,
                            s.d_attn_partial as *mut c_void, s.d_a_had, s.d_splitk,
                            m_d, wb.n, wb.k, wb.rate_x2, wb.codebook, 0, 0, 1.0, stream,
                        ),
                        "dspark_wo_b",
                    )?;
                }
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
                    mz_mhc_post_combine_bf16(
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
                    mz_mhc_sinkhorn20_bf16(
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
                    mz_mhc_sinkhorn20_bf16(
                        cublas, h4_cur as *const c_void, lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base,
                        s.d_mhc_mix_25, s.d_pre_mix, s.d_post_mix, s.d_comb_mix,
                        m_d, h, tc.rms_norm_eps, tc.hc_eps, tc.hc_sinkhorn_iters as i32, stream,
                    ),
                    "dspark_mhc_ffn",
                )?;
            }
            if !fuse_dspark {
                cuda_check(
                    mz_mhc_pre_collapse_rmsnorm_bf16(
                        h4_cur as *const c_void, s.d_attn_pre, lw.ffn_norm as *const c_void,
                        s.d_x_norm as *mut c_void, m_d, h, tc.rms_norm_eps, stream,
                    ),
                    "dspark_mhc_ffn_pre",
                )?;
            }
            cuda_check(
                mz_moe_router_sqrtsoftplus_topk6_vl(
                    cublas, s.d_x_norm as *const c_void, lw.gate_w_bf16 as *const c_void, lw.gate_bias_f32,
                    std::ptr::null(), std::ptr::null(),
                    s.d_router_logits, s.d_topk_ids, s.d_topk_wts,
                    m_d, h, tc.dspark_n_routed_experts as i32, tc.dspark_num_experts_per_tok as i32, tc.routed_scaling_factor, 4, stream,
                ),
                "dspark_router",
            )?;
            cuda_check(
                dgx_exl3_shared_mlp_to_f32_ex(
                    s.d_x_norm as *const c_void,
                    lw.shared_w1.trellis, lw.shared_w1.suh, lw.shared_w1.svh,
                    lw.shared_w3.trellis, lw.shared_w3.suh, lw.shared_w3.svh,
                    lw.shared_w2.trellis, lw.shared_w2.suh, lw.shared_w2.svh,
                    s.d_moe_accum_f32,
                    s.d_sh_gate as *mut c_void, s.d_sh_up as *mut c_void, s.d_a_had, s.d_splitk,
                    m_d, h, sh_inter_local, lw.shared_w1.rate_x2, lw.shared_w1.codebook, tc.swiglu_limit, stream,
                ),
                "dspark_shared",
            )?;
            let r_exp = &lw.routed;
            cuda_check(
                dgx_exl3_moe_ep2_batched_forward_v2(
                    s.d_x_norm as *const c_void, s.d_topk_ids, s.d_topk_wts,
                    r_exp.w1_trellis_ptrs, r_exp.w1_suh_ptrs, r_exp.w1_svh_ptrs,
                    r_exp.w3_trellis_ptrs, r_exp.w3_suh_ptrs, r_exp.w3_svh_ptrs,
                    r_exp.w2_trellis_ptrs, r_exp.w2_suh_ptrs, r_exp.w2_svh_ptrs,
                    s.d_moe_accum_f32, s.d_moe_gate as *mut c_void, s.d_moe_up as *mut c_void,
                    s.d_moe_group_scratch, s.d_splitk,
                    m_d, tc.dspark_num_experts_per_tok as i32, h, sh_inter_local,
                    r_exp.exp_start, r_exp.exp_count, r_exp.rate_x2, r_exp.codebook, tc.swiglu_limit, stream,
                ),
                "dspark_moe",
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
                    dgx_combine_f32_bf16_to_bf16(s.d_moe_accum_f32, std::ptr::null(), s.d_sub_out as *mut c_void, m_d * h, stream),
                    "dspark_f32_to_bf16",
                )?;
                cuda_check(
                    mz_mhc_post_combine_bf16(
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
                mz_mhc_pre_collapse_rmsnorm_bf16(
                    h4_cur as *const c_void, s.d_pre_mix, dsp.final_norm as *const c_void,
                    s.d_x_norm as *mut c_void, m_d, h, tc.rms_norm_eps, stream,
                ),
                "dspark_final_norm",
            )?;
        }
        let compact_head = chain_mode != 2 && b >= 2 && k < blk;
        let (head_in_ptr, m_head, markov_blk_stride) = if compact_head {
            cuda_check(
                mz_compact_blk_rows_bf16(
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
        static HEAD_INT3_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let use_head_int3 = *HEAD_INT3_ON.get_or_init(|| {
            std::env::var("NAIZI_HEAD_INT3").map(|v| v == "1").unwrap_or(false)
        });
        if use_head_int3 && m_head <= 8 && w.head.rate_x2 == 12 && w.head.codebook == 2 {
            cuda_check(
                dgx_exl3_head_int3_linear(
                    head_in_ptr, w.head.trellis, w.head.suh, w.head.svh,
                    s.d_logits_local, s.d_a_had,
                    m_head, w.head.n, w.head.k, w.head.rate_x2, w.head.codebook, stream,
                ),
                "dspark_lm_head_int3",
            )?;
        } else {
            cuda_check(
                dgx_exl3_linear_bf16_ex(
                    head_in_ptr, w.head.trellis, w.head.suh, w.head.svh,
                    s.d_logits_local as *mut c_void, s.d_a_had, std::ptr::null_mut(),
                    m_head, w.head.n, w.head.k, w.head.rate_x2, w.head.codebook, 1, 0, 1.0, stream,
                ),
                "dspark_lm_head",
            )?;
        }

        if let (2, 1, Some(r)) = (chain_mode, b, rdma) {
            r.dspark_markov_tree_2rank(
                s.d_logits_local, s.d_dspark_prev_toks,
                dsp.markov_embed as *const c_void, dsp.markov_head as *const c_void,
                s.d_argmax_part as *mut c_void, s.d_dspark_sample_params,
                s.d_dspark_draft_out, s.d_dspark_conf_out, s.d_dspark_draft_top32 as *mut c_void,
                w.vocab_local as i32, w.vocab_start as i32, dsp.markov_rank, k.clamp(3, 5), stream,
            )?;
            if !dsp.confidence_proj.is_null() {
                cuda_check(
                    dgx_dspark_confidence_head_tree(
                        s.d_x_norm as *const c_void,
                        s.d_dspark_prev_toks,
                        s.d_dspark_draft_out,
                        dsp.markov_embed as *const c_void,
                        dsp.confidence_proj,
                        s.d_dspark_conf_out,
                        h, dsp.markov_rank, stream,
                    ),
                    "dspark_confidence_head_tree",
                )?;
            }
        } else {
            if let Some(r) = rdma {
                let sp_ptr = if b <= 16 { s.d_dspark_sample_params as *const DsparkSampleParams } else { std::ptr::null() };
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
                        dgx_dspark_markov_step_1rank(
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
                    dgx_dspark_confidence_head(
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
    }
    Ok(())
}

