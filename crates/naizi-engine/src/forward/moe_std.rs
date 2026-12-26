//! Forward MoE Sub-Pipeline (Standard / TP2 / TP4 Decode & Row-Sharded Prefill).

use super::*;

impl<'a> ForwardCtx<'a> {

    /// Standard TP1/TP2/TP4: Router + Shared Expert + Routed MoE + Fused RDMA + Next-Layer Pre-Norm.
    ///
    /// # Safety
    /// MoE expert weight tables, scratch pools, and RDMA staging slabs must be valid on `self.stream`.
    #[inline]
    pub(super) unsafe fn emit_moe_ffn_standard(
        &mut self,
        lw: &LayerGpuWeights,
        local_lid: usize,
        lid: usize,
        use_engram: bool,
        ffn_pre_done: bool,
    ) -> Result<()> {
        let (w, s, rdma, cfg, cublas, stream, aux_stream, aux_start_ev, aux_done_ev) = (
            self.w, self.s, self.rdma, self.cfg, self.cublas,
            self.stream, self.aux_stream, self.aux_start_ev, self.aux_done_ev,
        );
        let tc = &cfg.text_config;
        let (h, sh_inter_local, _has_dspark, m, m_half, my_start, peer_start, rs_active, yoco_keep, lagged_mhc, single_stream_fuse_small) = (
            self.h, self.sh_inter_local, self.has_dspark,
            self.m, self.m_half, self.my_start, self.peer_start, self.rs_active,
            self.yoco_keep, self.lagged_mhc, self.single_stream_fuse_small,
        );
        let mut aux_pending = self.aux_pending;
        let mut attn_pre_done = self.attn_pre_done;
        let mut h4_cur = self.h4_cur;
        let mut h4_nxt = self.h4_nxt;
        let prof = &mut self.prof;
        if !ffn_pre_done {
            cuda_check(
                naizi_mhc_sinkhorn20_pre_rmsnorm_bf16(
                    cublas, h4_cur as *const c_void, lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base,
                    s.d_mhc_mix_25, s.d_pre_mix, s.d_post_mix, s.d_comb_mix,
                    s.d_attn_pre, lw.ffn_norm as *const c_void, s.d_x_norm as *mut c_void,
                    m, h, tc.rms_norm_eps, tc.hc_eps, tc.hc_sinkhorn_iters as i32, stream,
                ),
                "mhc_ffn_fused_pre",
            )?;
            prof_mark!(prof, stream, p_mhc_pre);
        }
        // Optional concurrent Shared-Expert MLP on aux_stream overlapped behind Router + Routed MoE!
        // Uses disjoint scratch: shared_mlp writes d_splitk (using d_sh_gate/d_sh_up + g_mx.aq_dec),
        // while routed_moe writes d_moe_accum_f32 (using d_moe_gate + g_mx.moe_aq_dec).
        static OVERLAP_SHARED_CFG: OnceLock<bool> = OnceLock::new();
        let overlap_shared = *OVERLAP_SHARED_CFG.get_or_init(|| {
            std::env::var("NAIZI_OVERLAP_SHARED_MOE").map(|v| v != "0").unwrap_or(true)
        }) && !rs_active
            && !aux_stream.is_null()
            && !aux_start_ev.is_null()
            && !aux_done_ev.is_null()
            && m >= 1
            && m <= 64
            && !s.active_lora.load(std::sync::atomic::Ordering::Relaxed);

        if overlap_shared {
            cuda_check(cudaEventRecord(aux_start_ev, stream), "rec aux_start sh")?;
            cuda_check(cudaStreamWaitEvent(aux_stream, aux_start_ev, 0), "wait aux_start sh")?;
            cuda_check(
                naizi_mxfp8_shared_mlp_to_f32(
                    s.d_x_norm as *const c_void,
                    lw.shared_w1.w, lw.shared_w1.s,
                    lw.shared_w3.w, lw.shared_w3.s,
                    lw.shared_w2.w, lw.shared_w2.s,
                    s.d_splitk,
                    s.d_sh_gate as *mut c_void, s.d_sh_up as *mut c_void,
                    m, h, sh_inter_local, tc.swiglu_limit, aux_stream,
                ),
                "shared_mlp_mxfp8_aux",
            )?;
            cuda_check(cudaEventRecord(aux_done_ev, aux_stream), "rec aux_done sh")?;
            aux_pending = true;
            cuda_check(
                cudaMemsetAsync(
                    s.d_moe_accum_f32 as *mut c_void,
                    0,
                    (m as usize) * (h as usize) * 4,
                    stream,
                ),
                "zero moe_accum_overlap",
            )?;
        }

        if rs_active {
            let r = rdma.ok_or_else(|| anyhow!("RDMA fabric required"))?;
            let hu = tc.hidden_size;
            let topk_u = tc.num_experts_per_tok;
            let vl_mask = if s.active_image_mask.load(std::sync::atomic::Ordering::Relaxed) {
                s.d_image_mask.add(my_start) as *const u8
            } else {
                std::ptr::null()
            };
            cuda_check(
                naizi_moe_router_sqrtsoftplus_topk6_vl(
                    cublas,
                    s.d_x_norm.add(my_start * hu) as *const c_void,
                    lw.gate_w_bf16 as *const c_void, lw.gate_bias_f32,
                    lw.gate_bias_vl_f32, vl_mask,
                    s.d_router_logits,
                    s.d_topk_ids.add(my_start * topk_u),
                    s.d_topk_wts.add(my_start * topk_u),
                    m_half, h, tc.n_routed_experts as i32, topk_u as i32, tc.routed_scaling_factor, 0, stream,
                ),
                "moe_router_rs",
            )?;
            r.allgather_bf16_mxfp8(
                s.d_x_norm.add(my_start * hu) as *const c_void,
                s.d_x_norm.add(peer_start * hu) as *mut c_void,
                m_half,
                h,
                stream,
            )?;
            r.allgather_i32(
                s.d_topk_ids.add(my_start * topk_u),
                s.d_topk_ids.add(peer_start * topk_u),
                (m_half as usize * topk_u) as u32,
                stream,
            )?;
            r.allgather_i32(
                s.d_topk_wts.add(my_start * topk_u) as *const i32,
                s.d_topk_wts.add(peer_start * topk_u) as *mut i32,
                (m_half as usize * topk_u) as u32,
                stream,
            )?;
        } else {
            let vl_mask = if s.active_image_mask.load(std::sync::atomic::Ordering::Relaxed) {
                s.d_image_mask as *const u8
            } else {
                std::ptr::null()
            };
            cuda_check(
                naizi_moe_router_sqrtsoftplus_topk6_vl(
                    cublas, s.d_x_norm as *const c_void, lw.gate_w_bf16 as *const c_void, lw.gate_bias_f32,
                    lw.gate_bias_vl_f32, vl_mask,
                    s.d_router_logits, s.d_topk_ids, s.d_topk_wts,
                    m, h, tc.n_routed_experts as i32, tc.num_experts_per_tok as i32, tc.routed_scaling_factor, 0, stream,
                ),
                "moe_router",
            )?;
        }

        if !overlap_shared {
            // Fused Shared Expert MLP -> directly overwrites d_moe_accum_f32 (no cudaMemsetAsync)
            cuda_check(
                naizi_mxfp8_shared_mlp_to_f32(
                    s.d_x_norm as *const c_void,
                    lw.shared_w1.w, lw.shared_w1.s,
                    lw.shared_w3.w, lw.shared_w3.s,
                    lw.shared_w2.w, lw.shared_w2.s,
                    s.d_moe_accum_f32,
                    s.d_sh_gate as *mut c_void, s.d_sh_up as *mut c_void,
                    m, h, sh_inter_local, tc.swiglu_limit, stream,
                ),
                "shared_mlp_mxfp8",
            )?;
            if s.active_lora.load(std::sync::atomic::Ordering::Relaxed) {
                if let Some(lt) = w.lora.as_ref().and_then(|a| a.layers.get(local_lid)).and_then(|ll| ll.shared_w2.as_ref()) {
                    cuda_check(
                        naizi_lora_add_sm121(
                            s.d_sh_gate as *const c_void,
                            lt.a_tp as *const c_void,
                            lt.b_t as *const c_void,
                            s.d_lora_rows,
                            s.d_lora_part,
                            s.d_moe_accum_f32 as *mut c_void,
                            m, lt.k_local, lt.rank_r, lt.n_out, 1, stream,
                        ),
                        "shared_w2_lora",
                    )?;
                }
            }
        }
        prof_mark!(prof, stream, p_rtr_sh);

        // Fused TP-Sharded Routed Experts (384 experts -> 0% straggler imbalance)
        let r_exp = &lw.routed;
        let topk_flags = (tc.num_experts_per_tok as i32) | if self.strict_det { 1 << 16 } else { 0 };
        cuda_check(
            naizi_mxfp4_moe_ep_batched_forward(
                s.d_x_norm as *const c_void, s.d_topk_ids, s.d_topk_wts,
                r_exp.w1_ptrs, r_exp.s1_ptrs,
                r_exp.w3_ptrs, r_exp.s3_ptrs,
                r_exp.w2_ptrs, r_exp.s2_ptrs,
                s.d_moe_accum_f32, s.d_moe_gate as *mut c_void,
                s.d_moe_group_scratch,
                m, topk_flags, h, r_exp.inter,
                r_exp.exp_start, r_exp.exp_count, tc.swiglu_limit, stream,
            ),
            "tp4_mxfp4_moe",
        )?;
        if overlap_shared {
            cuda_check(cudaStreamWaitEvent(stream, aux_done_ev, 0), "wait aux_done sh")?;
            aux_pending = false;
            cuda_check(
                naizi_add_f32_inplace(s.d_moe_accum_f32, s.d_splitk, m * h, stream),
                "add_shared_moe_f32",
            )?;
        }
        prof_mark!(prof, stream, p_moe);

        // Fused Dual-Rail RoCE ReduceScatter/AllReduce + mHC Post-Combine (+ next-layer Attn mHC Pre-RMSNorm)
        let ffn_in_ptr = s.d_moe_accum_f32 as *const c_void;
        let ffn_in_f32 = true;
        if let Some(r) = rdma {
            let next_lid = lid + 1;
            let can_fuse_next = m >= 32
                && (local_lid + 1) < w.layers.len()
                && !(use_engram && cfg.engram_idx(next_lid).is_some() && w.layers[local_lid + 1].engram.is_some());
            if rs_active {
                let hu = tc.hidden_size;
                cuda_check(
                    naizi_combine_f32_bf16_to_bf16(s.d_moe_accum_f32, std::ptr::null(), s.d_sub_out as *mut c_void, m * h, stream),
                    "rs_f32_to_bf16",
                )?;
                let send_p = s.d_sub_out.add(peer_start * hu) as *const c_void;
                let my_p = s.d_sub_out.add(my_start * hu) as *const c_void;
                if let Some(zc_base) = s.d_sub_out_zc_off {
                    let zc_peer_off = zc_base + (peer_start * hu * 2) as u64;
                    if can_fuse_next {
                        let lw_next = &w.layers[local_lid + 1];
                        let out_h4_dst = if lid == 19 && yoco_keep == 0 {
                            std::ptr::null_mut()
                        } else {
                            h4_nxt as *mut c_void
                        };
                        r.finish_reduce_scatter_mhc_post_and_next_pre_zerocopy(
                            zc_peer_off, 0, my_p,
                            h4_cur as *const c_void, s.d_post_mix, s.d_comb_mix,
                            out_h4_dst,
                            lw_next.hc_attn_fn, lw_next.hc_attn_scale, lw_next.hc_attn_base,
                            s.d_attn_pre, s.d_post_mix, s.d_comb_mix,
                            s.d_pre_mix, lw_next.attn_norm as *const c_void,
                            s.d_x_norm.add(my_start * hu) as *mut c_void,
                            m_half, h, tc.rms_norm_eps, tc.hc_eps, tc.hc_sinkhorn_iters as i32, stream,
                        )?;
                        attn_pre_done = true;
                    } else {
                        r.finish_reduce_scatter_mhc_post_zerocopy(
                            zc_peer_off, 0, my_p,
                            h4_cur as *const c_void, s.d_post_mix, s.d_comb_mix,
                            h4_nxt as *mut c_void, m_half, h, stream,
                        )?;
                    }
                } else if can_fuse_next {
                    let lw_next = &w.layers[local_lid + 1];
                    let out_h4_dst = if lid == 19 && yoco_keep == 0 {
                        std::ptr::null_mut()
                    } else {
                        h4_nxt as *mut c_void
                    };
                    r.reduce_scatter_mhc_post_and_next_pre(
                        send_p, my_p,
                        h4_cur as *const c_void, s.d_post_mix, s.d_comb_mix,
                        out_h4_dst,
                        lw_next.hc_attn_fn, lw_next.hc_attn_scale, lw_next.hc_attn_base,
                        s.d_attn_pre, s.d_post_mix, s.d_comb_mix,
                        s.d_pre_mix, lw_next.attn_norm as *const c_void,
                        s.d_x_norm.add(my_start * hu) as *mut c_void,
                        m_half, h, tc.rms_norm_eps, tc.hc_eps, tc.hc_sinkhorn_iters as i32, stream,
                    )?;
                    attn_pre_done = true;
                } else {
                    r.reduce_scatter_mhc_post(
                        send_p, my_p,
                        h4_cur as *const c_void, s.d_post_mix, s.d_comb_mix,
                        h4_nxt as *mut c_void, m_half, h, stream,
                    )?;
                }
            } else if lagged_mhc || single_stream_fuse_small {
                if lagged_mhc && aux_pending {
                    cuda_check(cudaStreamWaitEvent(stream, aux_done_ev, 0), "wait aux before ffn post")?;
                    aux_pending = false;
                }
                let can_fuse_next_small = (local_lid + 1) < w.layers.len()
                    && !(use_engram && cfg.engram_idx(next_lid).is_some() && w.layers[local_lid + 1].engram.is_some());
                if lagged_mhc && self.l2_prefetch && (local_lid + 1) < w.layers.len() {
                    let lw_next = &w.layers[local_lid + 1];
                    let fqa = lw_next.wq_a;
                    let fkv = lw_next.wkv;
                    let fqb = lw_next.wq_b;
                    let wqa_bytes = (fqa.k as usize) * (fqa.n as usize);
                    let wkv_bytes = (fkv.k as usize) * (fkv.n as usize);
                    let wqb_bytes = ((fqb.k as usize) * (fqb.n as usize)).min(4 * 1024 * 1024);
                    cuda_check(cudaEventRecord(aux_start_ev, stream), "rec aux_start pf_attn")?;
                    cuda_check(cudaStreamWaitEvent(aux_stream, aux_start_ev, 0), "wait aux_start pf_attn")?;
                    cuda_check(
                        naizi_l2_prefetch_3ptrs(
                            fqa.w as *const c_void, wqa_bytes,
                            fkv.w as *const c_void, wkv_bytes,
                            fqb.w as *const c_void, wqb_bytes,
                            aux_stream,
                        ),
                        "l2_prefetch_next_attn",
                    )?;
                    if !can_fuse_next_small {
                        cuda_check(cudaEventRecord(aux_done_ev, aux_stream), "rec aux_done pf_attn")?;
                        aux_pending = true;
                    }
                }
                if can_fuse_next_small {
                    let lw_next = &w.layers[local_lid + 1];
                    r.allreduce_mhc_post_and_pre_norm_small(
                        ffn_in_ptr, ffn_in_f32,
                        h4_cur as *const c_void, s.d_post_mix, s.d_comb_mix,
                        s.d_pre_mix, lw_next.attn_norm as *const c_void,
                        h4_nxt as *mut c_void, s.d_x_norm as *mut c_void,
                        m, h, tc.rms_norm_eps, stream,
                    )?;
                    attn_pre_done = true;
                } else {
                    r.allreduce_mhc_post(
                        ffn_in_ptr, ffn_in_f32,
                        h4_cur as *const c_void, s.d_post_mix, s.d_comb_mix,
                        h4_nxt as *mut c_void, s.d_sub_out as *mut c_void, m, h, stream,
                    )?;
                }
            } else if can_fuse_next {
                let lw_next = &w.layers[local_lid + 1];
                let out_h4_dst = if lid == 19 && yoco_keep == 0 {
                    std::ptr::null_mut()
                } else {
                    h4_nxt as *mut c_void
                };
                r.allreduce_mhc_post_and_next_pre(
                    ffn_in_ptr, ffn_in_f32,
                    h4_cur as *const c_void, s.d_post_mix, s.d_comb_mix,
                    out_h4_dst,
                    lw_next.hc_attn_fn, lw_next.hc_attn_scale, lw_next.hc_attn_base,
                    s.d_attn_pre, s.d_post_mix, s.d_comb_mix,
                    s.d_pre_mix, lw_next.attn_norm as *const c_void, s.d_x_norm as *mut c_void,
                    m, h, tc.rms_norm_eps, tc.hc_eps, tc.hc_sinkhorn_iters as i32, stream,
                )?;
                attn_pre_done = true;
            } else {
                r.allreduce_mhc_post(
                    ffn_in_ptr, ffn_in_f32,
                    h4_cur as *const c_void, s.d_post_mix, s.d_comb_mix,
                    h4_nxt as *mut c_void, s.d_sub_out as *mut c_void, m, h, stream,
                )?;
            }
        } else {
            cuda_check(
                naizi_combine_f32_bf16_to_bf16(s.d_moe_accum_f32, std::ptr::null(), s.d_sub_out as *mut c_void, m * h, stream),
                "f32_to_bf16",
            )?;
            cuda_check(
                naizi_mhc_post_combine_bf16(
                    h4_cur as *const c_void, s.d_sub_out as *const c_void,
                    s.d_post_mix, s.d_comb_mix, h4_nxt as *mut c_void, m, h, stream,
                ),
                "mhc_ffn_post",
            )?;
        }
            prof_mark!(prof, stream, p_rdma_ffn);
            std::mem::swap(&mut h4_cur, &mut h4_nxt);
            if lagged_mhc && attn_pre_done && (local_lid + 1) < w.layers.len() {
                let lw_next = &w.layers[local_lid + 1];
                cuda_check(cudaEventRecord(aux_start_ev, stream), "rec aux_start next_attn")?;
                cuda_check(cudaStreamWaitEvent(aux_stream, aux_start_ev, 0), "wait aux_start next_attn")?;
                cuda_check(
                    naizi_mhc_sinkhorn20_bf16(
                        cublas, h4_cur as *const c_void, lw_next.hc_attn_fn, lw_next.hc_attn_scale, lw_next.hc_attn_base,
                        s.d_mhc_mix_25, s.d_attn_pre, s.d_post_mix, s.d_comb_mix,
                        m, h, tc.rms_norm_eps, tc.hc_eps, tc.hc_sinkhorn_iters as i32, aux_stream,
                    ),
                    "mhc_next_attn_sinkhorn_aux",
                )?;
                cuda_check(cudaEventRecord(aux_done_ev, aux_stream), "rec aux_done next_attn")?;
                aux_pending = true;
            } else if single_stream_fuse_small && attn_pre_done && (local_lid + 1) < w.layers.len() {
                let lw_next = &w.layers[local_lid + 1];
                cuda_check(
                    naizi_mhc_sinkhorn20_bf16(
                        cublas, h4_cur as *const c_void, lw_next.hc_attn_fn, lw_next.hc_attn_scale, lw_next.hc_attn_base,
                        s.d_mhc_mix_25, s.d_attn_pre, s.d_post_mix, s.d_comb_mix,
                        m, h, tc.rms_norm_eps, tc.hc_eps, tc.hc_sinkhorn_iters as i32, stream,
                    ),
                    "mhc_next_attn_sinkhorn_main",
                )?;
                prof_mark!(prof, stream, p_mhc_pre);
            }
        self.aux_pending = aux_pending;
        self.attn_pre_done = attn_pre_done;
        self.h4_cur = h4_cur;
        self.h4_nxt = h4_nxt;
        Ok(())
    }
}