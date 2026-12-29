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
        let is_native_ffn = matches!(lw.shared_w1, LinearWeight::MxFp8(_));
        let lora_sh_w2 = if s.active_lora.load(std::sync::atomic::Ordering::Relaxed) {
            w.lora.as_ref().and_then(|a| a.layers.get(local_lid)).and_then(|ll| ll.shared_w2.as_ref())
        } else {
            None
        };
        static OVERLAP_SHARED_CFG: OnceLock<bool> = OnceLock::new();
        let overlap_shared_base = *OVERLAP_SHARED_CFG.get_or_init(|| {
            std::env::var("NAIZI_OVERLAP_SHARED_MOE").map(|v| v != "0").unwrap_or(true)
        }) && !rs_active
            && !aux_stream.is_null()
            && !aux_start_ev.is_null()
            && !aux_done_ev.is_null()
            && m >= 1
            && m <= 64;
        // Native MXFP8 Shared-MLP supports full aux_stream overlap WITH active LoRA:
        // d_sh_gate, d_splitk, and d_lora_part are completely disjoint from main-stream Router + Routed MoE!
        let overlap_shared_native = overlap_shared_base && is_native_ffn;
        static OVERLAP_SHARED_EXL3_MAX_M: OnceLock<i32> = OnceLock::new();
        let overlap_exl3_max_m = *OVERLAP_SHARED_EXL3_MAX_M.get_or_init(|| {
            std::env::var("NAIZI_OVERLAP_SHARED_EXL3_MAX_M")
                .ok()
                .and_then(|v| v.parse::<i32>().ok())
                .unwrap_or(16)
                .clamp(0, 64)
        });
        let overlap_shared_exl3 = overlap_shared_base
            && !is_native_ffn
            && !s.active_lora.load(std::sync::atomic::Ordering::Relaxed)
            && m <= overlap_exl3_max_m
            && matches!(lw.routed, RoutedExpertsWeight::Exl3(_))
            && tc.num_experts_per_tok <= 6
            && h <= 5120;
        let overlap_shared = overlap_shared_native || overlap_shared_exl3;

        if overlap_shared_native {
            if let (LinearWeight::MxFp8(sw1), LinearWeight::MxFp8(sw3), LinearWeight::MxFp8(sw2)) =
                (lw.shared_w1, lw.shared_w3, lw.shared_w2)
            {
                cuda_check(cudaEventRecord(aux_start_ev, stream), "rec aux_start sh")?;
                cuda_check(cudaStreamWaitEvent(aux_stream, aux_start_ev, 0), "wait aux_start sh")?;
                cuda_check(
                    naizi_mxfp8_shared_mlp_to_f32(
                        s.d_x_norm as *const c_void,
                        sw1.w, sw1.s, sw3.w, sw3.s, sw2.w, sw2.s,
                        s.d_splitk,
                        s.d_sh_gate as *mut c_void, s.d_sh_up as *mut c_void,
                        m, h, sh_inter_local, tc.swiglu_limit, aux_stream,
                    ),
                    "shared_mlp_mxfp8_aux",
                )?;
                if let Some(lt) = lora_sh_w2 {
                    if m > 16 && sh_inter_local > 1280 {
                        cuda_check(
                            naizi_clamped_swiglu_bf16(
                                s.d_sh_gate as *const c_void,
                                s.d_sh_up as *const c_void,
                                s.d_sh_gate as *mut c_void,
                                m * sh_inter_local,
                                tc.swiglu_limit,
                                aux_stream,
                            ),
                            "shared_w2_lora_swiglu_aux",
                        )?;
                    }
                    cuda_check(
                        naizi_lora_add_sm121(
                            s.d_sh_gate as *const c_void,
                            lt.a_tp as *const c_void,
                            lt.b_t as *const c_void,
                            s.d_lora_rows,
                            s.d_lora_part,
                            s.d_splitk as *mut c_void,
                            m, lt.k_local, lt.rank_r, lt.n_out, 1, aux_stream,
                        ),
                        "shared_w2_lora_aux",
                    )?;
                }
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
        } else if overlap_shared_exl3 {
            if let (LinearWeight::Exl3(sw1), LinearWeight::Exl3(sw3), LinearWeight::Exl3(sw2)) =
                (lw.shared_w1, lw.shared_w3, lw.shared_w2)
            {
                cuda_check(cudaEventRecord(aux_start_ev, stream), "rec aux_start sh_exl3")?;
                cuda_check(cudaStreamWaitEvent(aux_stream, aux_start_ev, 0), "wait aux_start sh_exl3")?;
                cuda_check(
                    naizi_exl3_shared_mlp_to_f32_ex(
                        s.d_x_norm as *const c_void,
                        sw1.trellis, sw1.suh, sw1.svh,
                        sw3.trellis, sw3.suh, sw3.svh,
                        sw2.trellis, sw2.suh, sw2.svh,
                        s.d_moe_accum_f32,
                        std::ptr::null_mut(), s.d_sh_up as *mut c_void,
                        s.d_a_had, s.d_splitk,
                        m, h, sh_inter_local, sw1.rate_x2, sw1.codebook, tc.swiglu_limit, aux_stream,
                    ),
                    "shared_mlp_exl3_aux",
                )?;
                cuda_check(cudaEventRecord(aux_done_ev, aux_stream), "rec aux_done sh_exl3")?;
                aux_pending = true;
            }
        }

        let use_exl3_bf16_ffn = !is_native_ffn && m > 1024;
        let mut shared_done = false;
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
            let overlap_ag_shared = use_exl3_bf16_ffn && !overlap_shared && lora_sh_w2.is_none();
            if let (true, (LinearWeight::Exl3(sw1), LinearWeight::Exl3(sw3), LinearWeight::Exl3(sw2))) =
                (overlap_ag_shared, (lw.shared_w1, lw.shared_w3, lw.shared_w2))
            {
                let raw_bytes = (m_half as usize * topk_u * 4) as u32;
                r.allgather_mxfp8_plus_raw_begin(
                    s.d_x_norm.add(my_start * hu) as *const c_void,
                    m_half, h,
                    s.d_topk_ids.add(my_start * topk_u) as *const c_void, raw_bytes,
                    s.d_topk_wts.add(my_start * topk_u) as *const c_void, raw_bytes,
                    stream,
                )?;
                cuda_check(
                    naizi_exl3_shared_mlp_to_bf16_ex(
                        s.d_x_norm.add(my_start * hu) as *const c_void,
                        sw1.trellis, sw1.suh, sw1.svh,
                        sw3.trellis, sw3.suh, sw3.svh,
                        sw2.trellis, sw2.suh, sw2.svh,
                        s.d_sub_out.add(my_start * hu) as *mut c_void,
                        s.d_sh_gate as *mut c_void, s.d_sh_up as *mut c_void,
                        m_half, h, sh_inter_local, sw1.rate_x2, sw1.codebook, tc.swiglu_limit, stream,
                    ),
                    "shared_mlp_exl3_bf16_my_half",
                )?;
                r.allgather_mxfp8_plus_raw_finish(
                    s.d_x_norm.add(peer_start * hu) as *mut c_void,
                    m_half, h,
                    s.d_topk_ids.add(peer_start * topk_u) as *mut c_void, raw_bytes,
                    s.d_topk_wts.add(peer_start * topk_u) as *mut c_void, raw_bytes,
                    stream,
                )?;
                cuda_check(
                    naizi_exl3_shared_mlp_to_bf16_ex(
                        s.d_x_norm.add(peer_start * hu) as *const c_void,
                        sw1.trellis, sw1.suh, sw1.svh,
                        sw3.trellis, sw3.suh, sw3.svh,
                        sw2.trellis, sw2.suh, sw2.svh,
                        s.d_sub_out.add(peer_start * hu) as *mut c_void,
                        s.d_sh_gate as *mut c_void, s.d_sh_up as *mut c_void,
                        m_half, h, sh_inter_local, sw1.rate_x2, sw1.codebook, tc.swiglu_limit, stream,
                    ),
                    "shared_mlp_exl3_bf16_peer_half",
                )?;
                shared_done = true;
            } else {
                r.allgather_bf16_mxfp8(
                    s.d_x_norm.add(my_start * hu) as *const c_void,
                    s.d_x_norm.add(peer_start * hu) as *mut c_void,
                    m_half, h, stream,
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
            }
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

        if !overlap_shared && !shared_done {
            match (lw.shared_w1, lw.shared_w3, lw.shared_w2) {
                (LinearWeight::MxFp8(sw1), LinearWeight::MxFp8(sw3), LinearWeight::MxFp8(sw2)) => {
                    cuda_check(
                        naizi_mxfp8_shared_mlp_to_f32(
                            s.d_x_norm as *const c_void,
                            sw1.w, sw1.s, sw3.w, sw3.s, sw2.w, sw2.s,
                            s.d_moe_accum_f32,
                            s.d_sh_gate as *mut c_void, s.d_sh_up as *mut c_void,
                            m, h, sh_inter_local, tc.swiglu_limit, stream,
                        ),
                        "shared_mlp_mxfp8",
                    )?;
                }
                (LinearWeight::Exl3(sw1), LinearWeight::Exl3(sw3), LinearWeight::Exl3(sw2)) => {
                    if use_exl3_bf16_ffn {
                        cuda_check(
                            naizi_exl3_shared_mlp_to_bf16_ex(
                                s.d_x_norm as *const c_void,
                                sw1.trellis, sw1.suh, sw1.svh,
                                sw3.trellis, sw3.suh, sw3.svh,
                                sw2.trellis, sw2.suh, sw2.svh,
                                s.d_sub_out as *mut c_void,
                                s.d_sh_gate as *mut c_void, s.d_sh_up as *mut c_void,
                                m, h, sh_inter_local, sw1.rate_x2, sw1.codebook, tc.swiglu_limit, stream,
                            ),
                            "shared_mlp_exl3_bf16",
                        )?;
                    } else {
                        let sh_gate_ptr = if m <= 96 && lora_sh_w2.is_none() {
                            std::ptr::null_mut()
                        } else {
                            s.d_sh_gate as *mut c_void
                        };
                        cuda_check(
                            naizi_exl3_shared_mlp_to_f32_ex(
                                s.d_x_norm as *const c_void,
                                sw1.trellis, sw1.suh, sw1.svh,
                                sw3.trellis, sw3.suh, sw3.svh,
                                sw2.trellis, sw2.suh, sw2.svh,
                                s.d_moe_accum_f32,
                                sh_gate_ptr, s.d_sh_up as *mut c_void,
                                s.d_a_had, s.d_splitk,
                                m, h, sh_inter_local, sw1.rate_x2, sw1.codebook, tc.swiglu_limit, stream,
                            ),
                            "shared_mlp_exl3_f32",
                        )?;
                    }
                }
                _ => return Err(anyhow!("Mixed EXL3/MXFP8 shared MLP weights")),
            }
            if let Some(lt) = lora_sh_w2 {
                let need_swiglu_materialize = if is_native_ffn {
                    m > 192 || (m > 16 && sh_inter_local > 1280)
                } else {
                    m > 96
                };
                if need_swiglu_materialize {
                    cuda_check(
                        naizi_clamped_swiglu_bf16(
                            s.d_sh_gate as *const c_void,
                            s.d_sh_up as *const c_void,
                            s.d_sh_gate as *mut c_void,
                            m * sh_inter_local,
                            tc.swiglu_limit,
                            stream,
                        ),
                        "shared_w2_lora_swiglu",
                    )?;
                }
                let (out_ptr, out_is_f32) = if use_exl3_bf16_ffn {
                    (s.d_sub_out as *mut c_void, 0)
                } else {
                    (s.d_moe_accum_f32 as *mut c_void, 1)
                };
                cuda_check(
                    naizi_lora_add_sm121(
                        s.d_sh_gate as *const c_void,
                        lt.a_tp as *const c_void,
                        lt.b_t as *const c_void,
                        s.d_lora_rows,
                        s.d_lora_part,
                        out_ptr,
                        m, lt.k_local, lt.rank_r, lt.n_out, out_is_f32, stream,
                    ),
                    "shared_w2_lora",
                )?;
            }
        }
        prof_mark!(prof, stream, p_rtr_sh);

        let topk_flags = (tc.num_experts_per_tok as i32) | if self.strict_det { 1 << 16 } else { 0 };
        let (ffn_already_in_sub_out, zc_kicked_rows) = match &lw.routed {
            RoutedExpertsWeight::MxFp4(r_exp) => {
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
                (false, 0)
            }
            RoutedExpertsWeight::Exl3(r_exp) => {
                Self::emit_routed_exl3(
                    w, s, rdma, tc, r_exp, stream, aux_done_ev,
                    &mut aux_pending, m, m_half, my_start, peer_start, rs_active,
                    use_exl3_bf16_ffn, overlap_shared_exl3, h,
                )?
            }
        };
        if overlap_shared_native {
            cuda_check(cudaStreamWaitEvent(stream, aux_done_ev, 0), "wait aux_done sh")?;
            aux_pending = false;
            cuda_check(
                naizi_add_f32_inplace(s.d_moe_accum_f32, s.d_splitk, m * h, stream),
                "add_shared_moe_f32",
            )?;
        }
        prof_mark!(prof, stream, p_moe);

        // Fused Dual-Rail RoCE ReduceScatter/AllReduce + mHC Post-Combine (+ next-layer Attn mHC Pre-RMSNorm)
        let ffn_in_ptr = if ffn_already_in_sub_out {
            s.d_sub_out as *const c_void
        } else {
            s.d_moe_accum_f32 as *const c_void
        };
        let ffn_in_f32 = !ffn_already_in_sub_out;
        if let Some(r) = rdma {
            let next_lid = lid + 1;
            let can_fuse_next = m >= 32
                && (local_lid + 1) < w.layers.len()
                && !(use_engram && cfg.engram_idx(next_lid).is_some() && w.layers[local_lid + 1].engram.is_some());
            if rs_active {
                let hu = tc.hidden_size;
                if !ffn_already_in_sub_out {
                    cuda_check(
                        naizi_combine_f32_bf16_to_bf16(s.d_moe_accum_f32, std::ptr::null(), s.d_sub_out as *mut c_void, m * h, stream),
                        "rs_f32_to_bf16",
                    )?;
                }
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
                            zc_peer_off, zc_kicked_rows, my_p,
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
                            zc_peer_off, zc_kicked_rows, my_p,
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
                    let lin_ptr_bytes = |lin: LinearWeight, split_tp4_rank: Option<usize>| -> (*const c_void, usize) {
                        match lin {
                            LinearWeight::MxFp8(f) => {
                                if let Some(rk) = split_tp4_rank {
                                    let q_bytes = ((f.n as usize) >> 2) * (f.k as usize);
                                    (f.w.add(rk * q_bytes) as *const c_void, q_bytes)
                                } else {
                                    (f.w as *const c_void, (f.k as usize) * (f.n as usize))
                                }
                            }
                            LinearWeight::Exl3(e) => (e.trellis as *const c_void, ((e.k as usize) * (e.n as usize) * (e.rate_x2 as usize)) / 16),
                        }
                    };
                    // Under TP4 split-QKV (`m <= 48`), each rank only reads its own quarter of wq_a + wkv
                    // (2.30 MB instead of 9.17 MB — fixes 268 MB/step wasted DRAM reads + RDMA flight overrun!).
                    let next_split_rk = if w.world_size == 4 && m <= 48
                        && std::env::var("NAIZI_TP4_SPLIT_QKV").map(|v| v != "0").unwrap_or(true)
                    {
                        Some(w.rank)
                    } else {
                        None
                    };
                    let (wqa_ptr, wqa_bytes) = lin_ptr_bytes(lw_next.wq_a, next_split_rk);
                    let (wkv_ptr, wkv_bytes) = lin_ptr_bytes(lw_next.wkv, next_split_rk);
                    let (wqb_ptr, wqb_raw) = lin_ptr_bytes(lw_next.wq_b, None);
                    let wqb_bytes = wqb_raw.min(4 * 1024 * 1024);
                    cuda_check(cudaEventRecord(aux_start_ev, stream), "rec aux_start pf_attn")?;
                    cuda_check(cudaStreamWaitEvent(aux_stream, aux_start_ev, 0), "wait aux_start pf_attn")?;
                    cuda_check(
                        naizi_l2_prefetch_3ptrs(
                            wqa_ptr, wqa_bytes,
                            wkv_ptr, wkv_bytes,
                            wqb_ptr, wqb_bytes,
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
            if !ffn_already_in_sub_out {
                cuda_check(
                    naizi_combine_f32_bf16_to_bf16(s.d_moe_accum_f32, std::ptr::null(), s.d_sub_out as *mut c_void, m * h, stream),
                    "f32_to_bf16",
                )?;
            }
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

    unsafe fn emit_routed_exl3(
        w: &FullModelGpuWeights,
        s: &GpuScratch,
        rdma: Option<&DualRailRdmaAllReduce>,
        tc: &naizi_core::TextConfig,
        r_exp: &crate::loader::Ep2Exl3Experts,
        stream: CudaStream,
        aux_done_ev: CudaEvent,
        aux_pending: &mut bool,
        m: i32,
        m_half: i32,
        my_start: usize,
        peer_start: usize,
        rs_active: bool,
        use_exl3_bf16_ffn: bool,
        overlap_shared_exl3: bool,
        h: i32,
    ) -> Result<(bool, i32)> {
        let moe_inter_local = (tc.moe_intermediate_size / w.world_size) as i32;
        if use_exl3_bf16_ffn {
            if rs_active && m_half >= 1024 {
                if let (Some(r), Some(zc_base)) = (rdma, s.d_sub_out_zc_off) {
                    let topk_i = tc.num_experts_per_tok as i32;
                    let hu = tc.hidden_size;
                    let slice1 = ((m_half / 2) + 15) & !15;
                    cuda_check(
                        naizi_exl3_moe_ep2_batched_forward_bf16_defer_gather(
                            s.d_x_norm as *const c_void, s.d_topk_ids, s.d_topk_wts,
                            r_exp.w1_trellis_ptrs, r_exp.w1_suh_ptrs, r_exp.w1_svh_ptrs,
                            r_exp.w3_trellis_ptrs, r_exp.w3_suh_ptrs, r_exp.w3_svh_ptrs,
                            r_exp.w2_trellis_ptrs, r_exp.w2_suh_ptrs, r_exp.w2_svh_ptrs,
                            s.d_sub_out as *mut c_void,
                            s.d_moe_gate as *mut c_void, s.d_moe_up as *mut c_void,
                            m, topk_i, h, moe_inter_local,
                            r_exp.exp_start, r_exp.exp_count, r_exp.rate_x2, r_exp.codebook, tc.swiglu_limit, stream,
                        ),
                        "tp2_exl3_moe_bf16_defer",
                    )?;
                    cuda_check(
                        naizi_exl3_blackwell_moe_gather_bf16_range(
                            s.d_sub_out as *mut c_void, s.d_topk_wts,
                            m * topk_i, peer_start as i32, slice1, topk_i, h, stream,
                        ),
                        "tp2_exl3_moe_gather_peer0",
                    )?;
                    let zc_peer_off = zc_base + (peer_start * hu * 2) as u64;
                    r.kick_zerocopy(zc_peer_off, (slice1 as usize * hu) as u32, stream)?;
                    if m_half > slice1 {
                        cuda_check(
                            naizi_exl3_blackwell_moe_gather_bf16_range(
                                s.d_sub_out as *mut c_void, s.d_topk_wts,
                                m * topk_i, peer_start as i32 + slice1, m_half - slice1, topk_i, h, stream,
                            ),
                            "tp2_exl3_moe_gather_peer1",
                        )?;
                    }
                    cuda_check(
                        naizi_exl3_blackwell_moe_gather_bf16_range(
                            s.d_sub_out as *mut c_void, s.d_topk_wts,
                            m * topk_i, my_start as i32, m_half, topk_i, h, stream,
                        ),
                        "tp2_exl3_moe_gather_my",
                    )?;
                    return Ok((true, slice1));
                }
            }
            cuda_check(
                naizi_exl3_moe_ep2_batched_forward_bf16(
                    s.d_x_norm as *const c_void, s.d_topk_ids, s.d_topk_wts,
                    r_exp.w1_trellis_ptrs, r_exp.w1_suh_ptrs, r_exp.w1_svh_ptrs,
                    r_exp.w3_trellis_ptrs, r_exp.w3_suh_ptrs, r_exp.w3_svh_ptrs,
                    r_exp.w2_trellis_ptrs, r_exp.w2_suh_ptrs, r_exp.w2_svh_ptrs,
                    s.d_sub_out as *mut c_void,
                    s.d_moe_gate as *mut c_void, s.d_moe_up as *mut c_void,
                    m, tc.num_experts_per_tok as i32, h, moe_inter_local,
                    r_exp.exp_start, r_exp.exp_count, r_exp.rate_x2, r_exp.codebook, tc.swiglu_limit, stream,
                ),
                "tp2_exl3_moe_bf16",
            )?;
            return Ok((true, 0));
        }
        if overlap_shared_exl3 {
            cuda_check(
                naizi_exl3_moe_ep2_batched_forward_v2_defer_det(
                    s.d_x_norm as *const c_void, s.d_topk_ids, s.d_topk_wts,
                    r_exp.w1_trellis_ptrs, r_exp.w1_suh_ptrs, r_exp.w1_svh_ptrs,
                    r_exp.w3_trellis_ptrs, r_exp.w3_suh_ptrs, r_exp.w3_svh_ptrs,
                    r_exp.w2_trellis_ptrs, r_exp.w2_suh_ptrs, r_exp.w2_svh_ptrs,
                    s.d_moe_accum_f32, s.d_moe_gate as *mut c_void, s.d_moe_up as *mut c_void,
                    s.d_moe_group_scratch,
                    m, tc.num_experts_per_tok as i32, h, moe_inter_local,
                    r_exp.exp_start, r_exp.exp_count, r_exp.rate_x2, r_exp.codebook, tc.swiglu_limit, stream,
                ),
                "tp2_exl3_moe_v2_defer_det",
            )?;
            cuda_check(cudaStreamWaitEvent(stream, aux_done_ev, 0), "wait aux_done sh_exl3")?;
            *aux_pending = false;
            cuda_check(
                naizi_exl3_moe_w2_det_reduce(
                    s.d_topk_ids, s.d_moe_accum_f32,
                    m, tc.num_experts_per_tok as i32, h, r_exp.exp_start, r_exp.exp_count, stream,
                ),
                "tp2_exl3_moe_det_reduce",
            )?;
        } else {
            cuda_check(
                naizi_exl3_moe_ep2_batched_forward_v2(
                    s.d_x_norm as *const c_void, s.d_topk_ids, s.d_topk_wts,
                    r_exp.w1_trellis_ptrs, r_exp.w1_suh_ptrs, r_exp.w1_svh_ptrs,
                    r_exp.w3_trellis_ptrs, r_exp.w3_suh_ptrs, r_exp.w3_svh_ptrs,
                    r_exp.w2_trellis_ptrs, r_exp.w2_suh_ptrs, r_exp.w2_svh_ptrs,
                    s.d_moe_accum_f32, s.d_moe_gate as *mut c_void, s.d_moe_up as *mut c_void,
                    s.d_moe_group_scratch, s.d_splitk,
                    m, tc.num_experts_per_tok as i32, h, moe_inter_local,
                    r_exp.exp_start, r_exp.exp_count, r_exp.rate_x2, r_exp.codebook, tc.swiglu_limit, stream,
                ),
                "tp2_exl3_moe_v2",
            )?;
        }
        Ok((false, 0))
    }
}