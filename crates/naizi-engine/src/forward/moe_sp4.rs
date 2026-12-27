//! Forward MoE Sub-Pipeline (SP4 4-Node Sequence-Parallel AllGather & Direct Reduce-Scatter).

use super::*;

impl<'a> ForwardCtx<'a> {

    /// Router + Shared Expert + 6-of-384 MoE MXFP4 + Fused RDMA + Next-Layer Pre-Norm.
    ///
    /// # Safety
    /// MoE expert weight tables, scratch pools, and RDMA staging slabs must be valid on `self.stream`.
    #[inline]
    pub(super) unsafe fn emit_moe_ffn_and_rdma(
        &mut self,
        lw: &LayerGpuWeights,
        local_lid: usize,
        lid: usize,
        use_engram: bool,
        ffn_pre_done: bool,
    ) -> Result<()> {
        if self.sp4_active {
            self.emit_moe_ffn_sp4(lw, local_lid, lid, use_engram, ffn_pre_done)
        } else {
            self.emit_moe_ffn_standard(lw, local_lid, lid, use_engram, ffn_pre_done)
        }
    }

    /// SP4: 4-rank sequence-parallel MXFP4 routed MoE + 3-slice overlapped MXFP8 Reduce-Scatter.
    ///
    /// # Safety
    /// SP4 MXFP4 weights, scratch pools, and Ring-4 RDMA slabs must be valid on `self.stream`.
    #[inline]
    unsafe fn emit_moe_ffn_sp4(
        &mut self,
        lw: &LayerGpuWeights,
        local_lid: usize,
        lid: usize,
        use_engram: bool,
        ffn_pre_done: bool,
    ) -> Result<()> {
        let (w, s, rdma, cfg, cublas, stream) = (
            self.w, self.s, self.rdma, self.cfg, self.cublas, self.stream,
        );
        let tc = &cfg.text_config;
        let (h, has_dspark, m, m_q, my_start, yoco_keep) = (
            self.h, self.has_dspark, self.m, self.m_q, self.my_start, self.yoco_keep,
        );
        let mut h4_cur = self.h4_cur;
        let mut h4_nxt = self.h4_nxt;
        let prof = &mut self.prof;
        let r = rdma.ok_or_else(|| anyhow!("RDMA fabric required for SP4 FFN"))?;
        let sp4 = lw.sp4_full.as_ref().ok_or_else(|| anyhow!("Missing SP4 shared MLP weights"))?;
        let RoutedExpertsWeight::MxFp4(r_exp) = &lw.routed else {
            return Err(anyhow!("SP4 FFN requires native MXFP4 routed experts"));
        };
        let attn_pre_done;
                let hu = tc.hidden_size;
                let topk_u = tc.num_experts_per_tok;
                let x_my = s.d_x_norm.add(my_start * hu);
                let vl_mask = if s.active_image_mask.load(std::sync::atomic::Ordering::Relaxed) {
                    s.d_image_mask.add(my_start) as *const u8
                } else {
                    std::ptr::null()
                };
                let x_sf_my = s.d_sp4_x_sf.add(my_start * (hu >> 5));
                let x_act_my = s.d_sp4_x_q4.add(my_start * hu);
                let direct_tx_done = ffn_pre_done && (m_q & 15) == 0 && (h & 127) == 0 && m_q <= 8192;
                let b0 = (m_q as usize * hu) as u32;
                let b1 = (m_q as usize * (hu >> 5)) as u32;
                let b2 = (m_q as usize * topk_u * 4) as u32;
                let rs_fp8 = {
                    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                    *ON.get_or_init(|| std::env::var("NAIZI_RING4_RS_FP8").map(|v| v != "0").unwrap_or(true))
                };
                let sp4_2half_rs = {
                    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                    *ON.get_or_init(|| std::env::var("NAIZI_SP4_2HALF_RS").map(|v| v != "0").unwrap_or(true))
                };
                let (rs_tx_prev, rs_tx_next, rs_tx_opp, rs_ctrl, rs_tx_half_bytes) = r.rs_tx_ptrs_and_ctrl();
                let h0_cfg: i32 = {
                    static H0: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
                    *H0.get_or_init(|| std::env::var("NAIZI_SP4_H0_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
                };
                let h0 = if h0_cfg >= 16 && h0_cfg < m_q - 16 {
                    (h0_cfg + 15) & !15
                } else {
                    ((m_q / 2) + 15) & !15
                };
                let h1 = m_q - h0;
                let row_wire_bytes = if rs_fp8 { hu + (hu >> 5) } else { hu * 2 };
                let max_slice_rows = ((rs_tx_half_bytes / row_wire_bytes) & !15) as i32;
                let half_wire_bytes = (h0.max(h1) as usize) * row_wire_bytes;
                let use_bf16_ov_rs = !rs_fp8
                    && sp4_2half_rs
                    && m_q >= 512
                    && (m_q & 15) == 0
                    && (h & 31) == 0
                    && max_slice_rows >= 256;
                let use_2half_rs = (rs_fp8
                    && sp4_2half_rs
                    && m_q >= 512
                    && (m_q & 15) == 0
                    && (h & 31) == 0
                    && h0 >= 16
                    && h1 >= 16
                    && half_wire_bytes <= rs_tx_half_bytes)
                    || use_bf16_ov_rs;
                let use_zc_ag = direct_tx_done && use_2half_rs && {
                    static ZC: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                    *ZC.get_or_init(|| std::env::var("NAIZI_SP4_ZEROCOPY_AG").map(|v| v != "0").unwrap_or(true))
                };
                let overlap_my_moe = use_zc_ag && m_q >= 2048 && {
                    static OV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                    *OV.get_or_init(|| std::env::var("NAIZI_SP4_OVERLAP_MY_MOE").map(|v| v == "1").unwrap_or(false))
                };

                // 0. Pre-Router Zero-Copy AG #1: x_q8 + x_sf (99.1% of payload!) is ALREADY in ag_tx -> fire BEFORE Router!
                //    Overlaps BOTH moe_router_sp4 + shared_mlp behind 800GbE wire AND eliminates 130 MB/L unpack copy!
                if use_zc_ag {
                    r.allgather_4buf_4rank_begin(
                        std::ptr::null(), b0,
                        std::ptr::null(), b1,
                        std::ptr::null(), 0,
                        std::ptr::null(), 0,
                        stream,
                    )?;
                }

                // 1. Exact Top-6 Router on m_q rows + Quantize x_my -> Zero-Loss 8-bit MXFP8
                cuda_check(
                    naizi_moe_router_sqrtsoftplus_topk6_vl(
                        cublas,
                        x_my as *const c_void,
                        lw.gate_w_bf16 as *const c_void, lw.gate_bias_f32,
                        lw.gate_bias_vl_f32, vl_mask,
                        s.d_router_logits,
                        s.d_topk_ids.add(my_start * topk_u),
                        s.d_topk_wts.add(my_start * topk_u),
                        m_q, h, tc.n_routed_experts as i32, topk_u as i32, tc.routed_scaling_factor, 0, stream,
                    ),
                    "moe_router_sp4",
                )?;
                if !direct_tx_done {
                    cuda_check(
                        naizi_mxfp8_quant_bf16_to_mxfp8_rowmajor(x_my as *const c_void, x_act_my, x_sf_my, m_q, h, stream),
                        "quant_x_sp4_mxfp8",
                    )?;
                }
                if !use_zc_ag {
                    let (ag_in0, ag_in1) = if direct_tx_done {
                        (std::ptr::null(), std::ptr::null())
                    } else {
                        (x_act_my as *const c_void, x_sf_my as *const c_void)
                    };
                    // 2. Kick off async 4-buffer 800GbE AllGather BEFORE Shared MLP -> hides wire time behind Shared MLP
                    r.allgather_4buf_4rank_begin(
                        ag_in0, b0,
                        ag_in1, b1,
                        s.d_topk_ids.add(my_start * topk_u) as *const c_void, b2,
                        s.d_topk_wts.add(my_start * topk_u) as *const c_void, b2,
                        stream,
                    )?;
                }
                // 3. Full Shared MLP on m_q rows via cuBLASLt MXFP8 -> d_sp4_shared_out (overlapped with AllGather)
                let sh_inter = tc.moe_intermediate_size as i32;
                let lora_w2 = if s.active_lora.load(std::sync::atomic::Ordering::Relaxed) {
                    w.lora.as_ref().and_then(|a| a.layers.get(local_lid)).and_then(|ll| ll.shared_w2.as_ref())
                } else {
                    None
                };
                if ffn_pre_done && (m_q & 15) == 0 && (sh_inter & 127) == 0 && (h & 127) == 0 {
                    let sh_x_fp8 = if direct_tx_done { x_act_my as *const u8 } else { s.d_sp4_x_fp8 as *const u8 };
                    cuda_check(
                        naizi_fp8_block32_mxfp8_dual_linear_prequant_bf16(
                            sh_x_fp8, s.d_sp4_x_fp8_sf,
                            sp4.shared_w1.w, sp4.shared_w1.s, s.d_sh_gate as *mut c_void, sh_inter,
                            sp4.shared_w3.w, sp4.shared_w3.s, s.d_sh_up as *mut c_void, sh_inter,
                            m_q, h, stream,
                        ),
                        "shared_mlp_w13_sp4_prequant",
                    )?;
                    if let Some(lt) = lora_w2 {
                        cuda_check(
                            naizi_fp8_block32_mxfp8_swiglu_w2_bf16_keep_act(
                                s.d_sh_gate as *mut c_void, s.d_sh_up as *const c_void,
                                sp4.shared_w2.w, sp4.shared_w2.s,
                                s.d_sp4_shared_out as *mut c_void,
                                m_q, h, sh_inter, tc.swiglu_limit, stream,
                            ),
                            "shared_mlp_w2_sp4_prequant_lora",
                        )?;
                        cuda_check(
                            naizi_lora_add_sm121(
                                s.d_sh_gate as *const c_void,
                                lt.a_full as *const c_void,
                                lt.b_t as *const c_void,
                                s.d_lora_rows.add(my_start),
                                s.d_lora_part,
                                s.d_sp4_shared_out as *mut c_void,
                                m_q, lt.k_full, lt.rank_r, lt.n_out, 0, stream,
                            ),
                            "shared_w2_sp4_lora",
                        )?;
                    } else {
                        cuda_check(
                            naizi_fp8_block32_mxfp8_swiglu_w2_bf16(
                                s.d_sh_gate as *const c_void, s.d_sh_up as *const c_void,
                                sp4.shared_w2.w, sp4.shared_w2.s,
                                s.d_sp4_shared_out as *mut c_void,
                                m_q, h, sh_inter, tc.swiglu_limit, stream,
                            ),
                            "shared_mlp_w2_sp4_prequant",
                        )?;
                    }
                } else if let Some(lt) = lora_w2.filter(|_| (m_q & 15) == 0 && (sh_inter & 127) == 0 && (h & 127) == 0) {
                    cuda_check(
                        naizi_mxfp8_linear_bf16_ex(
                            x_my as *const c_void, sp4.shared_w1.w, sp4.shared_w1.s,
                            s.d_sh_gate as *mut c_void, m_q, sh_inter, h, 0, 0, stream,
                        ),
                        "shared_mlp_w1_sp4_lora",
                    )?;
                    cuda_check(
                        naizi_mxfp8_linear_bf16_ex(
                            x_my as *const c_void, sp4.shared_w3.w, sp4.shared_w3.s,
                            s.d_sh_up as *mut c_void, m_q, sh_inter, h, 0, 0, stream,
                        ),
                        "shared_mlp_w3_sp4_lora",
                    )?;
                    cuda_check(
                        naizi_fp8_block32_mxfp8_swiglu_w2_bf16_keep_act(
                            s.d_sh_gate as *mut c_void, s.d_sh_up as *const c_void,
                            sp4.shared_w2.w, sp4.shared_w2.s,
                            s.d_sp4_shared_out as *mut c_void,
                            m_q, h, sh_inter, tc.swiglu_limit, stream,
                        ),
                        "shared_mlp_w2_sp4_lora",
                    )?;
                    cuda_check(
                        naizi_lora_add_sm121(
                            s.d_sh_gate as *const c_void,
                            lt.a_full as *const c_void,
                            lt.b_t as *const c_void,
                            s.d_lora_rows.add(my_start),
                            s.d_lora_part,
                            s.d_sp4_shared_out as *mut c_void,
                            m_q, lt.k_full, lt.rank_r, lt.n_out, 0, stream,
                        ),
                        "shared_w2_sp4_lora_fallback",
                    )?;
                } else {
                    cuda_check(
                        naizi_mxfp8_shared_mlp_to_bf16(
                            x_my as *const c_void,
                            sp4.shared_w1.w, sp4.shared_w1.s,
                            sp4.shared_w3.w, sp4.shared_w3.s,
                            sp4.shared_w2.w, sp4.shared_w2.s,
                            s.d_sp4_shared_out as *mut c_void,
                            s.d_sh_gate as *mut c_void, s.d_sh_up as *mut c_void,
                            m_q, h, sh_inter, tc.swiglu_limit, stream,
                        ),
                        "shared_mlp_sp4",
                    )?;
                    if let Some(lt) = lora_w2 {
                        cuda_check(
                            naizi_lora_add_sm121(
                                s.d_sh_gate as *const c_void,
                                lt.a_full as *const c_void,
                                lt.b_t as *const c_void,
                                s.d_lora_rows.add(my_start),
                                s.d_lora_part,
                                s.d_sp4_shared_out as *mut c_void,
                                m_q, lt.k_full, lt.rank_r, lt.n_out, 0, stream,
                            ),
                            "shared_w2_sp4_lora_unaligned",
                        )?;
                    }
                }
                prof_mark!(prof, stream, p_rtr_sh);

                // 3b. Overlap my_rank's local m_q MoE (~8.5 ms/L!) behind AG #1 (x_q8+x_sf, 8.95 ms/L over PCIe Gen5 x4)!
                //     100% hides AG #1 wire latency AND computes my_local_bf16 directly into d_sub_out[0..m_q] (-25% gather)!
                if overlap_my_moe {
                    cuda_check(
                        naizi_mxfp4_moe_prequant_mxfp8_to_bf16(
                            x_act_my, x_sf_my,
                            s.d_topk_ids.add(my_start * topk_u),
                            s.d_topk_wts.add(my_start * topk_u),
                            r_exp.w1_ptrs, r_exp.s1_ptrs,
                            r_exp.w3_ptrs, r_exp.s3_ptrs,
                            r_exp.w2_ptrs, r_exp.s2_ptrs,
                            s.d_sub_out as *mut c_void,
                            s.d_moe_group_scratch,
                            m_q, topk_u as i32, h, r_exp.inter,
                            r_exp.exp_start, r_exp.exp_count, tc.swiglu_limit, stream,
                        ),
                        "moe_sp4_my_local_overlap",
                    )?;
                    prof_mark!(prof, stream, p_moe);
                }

                if use_zc_ag {
                    // Wait AG #1 (x_q8 + x_sf in slot S), then tiny AG #2 (ids + wts, 0.4 MB in slot S^1)!
                    r.rs_mxfp8_wait_only(stream)?;
                    let ids_my = s.d_topk_ids.add(my_start * topk_u) as *const c_void;
                    let wts_my = s.d_topk_wts.add(my_start * topk_u) as *const c_void;
                    r.allgather_4buf_4rank_begin(
                        ids_my, b2, wts_my, b2,
                        std::ptr::null(), 0, std::ptr::null(), 0,
                        stream,
                    )?;
                    r.allgather_4buf_4rank_finish(
                        ids_my, b2, s.d_topk_ids as *mut c_void,
                        wts_my, b2, s.d_topk_wts as *mut c_void,
                        std::ptr::null(), 0, std::ptr::null_mut(),
                        std::ptr::null(), 0, std::ptr::null_mut(),
                        stream,
                    )?;
                } else {
                    r.allgather_4buf_4rank_finish(
                        x_act_my as *const c_void, b0, s.d_sp4_x_q4 as *mut c_void,
                        x_sf_my as *const c_void, b1, s.d_sp4_x_sf as *mut c_void,
                        s.d_topk_ids.add(my_start * topk_u) as *const c_void, b2, s.d_topk_ids as *mut c_void,
                        s.d_topk_wts.add(my_start * topk_u) as *const c_void, b2, s.d_topk_wts as *mut c_void,
                        stream,
                    )?;
                }
                prof_mark!(prof, stream, p_ag4_fin);

                let next_lid = lid + 1;
                let can_fuse_next = (local_lid + 1) < w.layers.len()
                    && !(use_engram && cfg.engram_idx(next_lid).is_some() && w.layers[local_lid + 1].engram.is_some())
                    && !(has_dspark && (37..=39).contains(&next_lid));

                if use_2half_rs {
                    let use_banded_w2 = rs_fp8
                        && use_zc_ag
                        && (h & 511) == 0
                        && m_q >= 1024
                        && {
                            static BW2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                            *BW2.get_or_init(|| std::env::var("NAIZI_SP4_BANDED_W2").map(|v| v == "1").unwrap_or(false))
                        };
                    let my_local_buf = if overlap_my_moe { std::ptr::null_mut() } else { s.d_sub_out as *mut c_void };
                    if use_banded_w2 {
                        // 4. L2-Resident Banded W2 + Fused 2-Half Ping-Pong RS Gather (0-ULP, eliminates 246-492 MB/L w2_sorted DRAM!)
                        let (rx_p0, rx_p1, rx_n0, rx_n1, rx_o0, rx_o1, ag_ctrl) = r.ag_rx_ptrs_and_ctrl();
                        let sf_off = ((b0 as usize) + 15) & !15;
                        let split_flags = if overlap_my_moe { 1 | 2 } else { 1 };
                        cuda_check(
                            naizi_mxfp4_moe_prequant_mxfp8_w2_banded_2half_rs_split4(
                                x_act_my, x_sf_my,
                                rx_p0, rx_p1, rx_n0, rx_n1, rx_o0, rx_o1, ag_ctrl,
                                w.rank as i32, m_q, sf_off, split_flags,
                                s.d_topk_ids, s.d_topk_wts,
                                r_exp.w1_ptrs, r_exp.s1_ptrs,
                                r_exp.w3_ptrs, r_exp.s3_ptrs,
                                r_exp.w2_ptrs, r_exp.s2_ptrs,
                                s.d_moe_group_scratch,
                                my_local_buf,
                                rs_tx_prev, rs_tx_next, rs_tx_opp, rs_ctrl, rs_tx_half_bytes,
                                h0, h1,
                                m, topk_u as i32, h, r_exp.inter,
                                r_exp.exp_start, r_exp.exp_count, tc.swiglu_limit, stream,
                            ),
                            "moe_sp4_mxfp8_w2_banded_2half_rs_split4",
                        )?;
                        prof_mark!(prof, stream, p_moe);
                    } else if use_zc_ag {
                        let (rx_p0, rx_p1, rx_n0, rx_n1, rx_o0, rx_o1, ag_ctrl) = r.ag_rx_ptrs_and_ctrl();
                        let sf_off = ((b0 as usize) + 15) & !15;
                        let split_flags = if overlap_my_moe { 1 | 2 } else { 1 };
                        cuda_check(
                            naizi_mxfp4_moe_prequant_mxfp8_w2_stage_split4(
                                x_act_my, x_sf_my,
                                rx_p0, rx_p1, rx_n0, rx_n1, rx_o0, rx_o1, ag_ctrl,
                                w.rank as i32, m_q, sf_off, split_flags,
                                s.d_topk_ids,
                                r_exp.w1_ptrs, r_exp.s1_ptrs,
                                r_exp.w3_ptrs, r_exp.s3_ptrs,
                                r_exp.w2_ptrs, r_exp.s2_ptrs,
                                s.d_moe_group_scratch,
                                m, topk_u as i32, h, r_exp.inter,
                                r_exp.exp_start, r_exp.exp_count, tc.swiglu_limit, stream,
                            ),
                            "moe_sp4_mxfp8_w2_stage_split4",
                        )?;
                        prof_mark!(prof, stream, p_moe);
                    } else {
                        cuda_check(
                            naizi_mxfp4_moe_prequant_mxfp8_w2_stage(
                                s.d_sp4_x_q4, s.d_sp4_x_sf, s.d_topk_ids,
                                r_exp.w1_ptrs, r_exp.s1_ptrs,
                                r_exp.w3_ptrs, r_exp.s3_ptrs,
                                r_exp.w2_ptrs, r_exp.s2_ptrs,
                                s.d_moe_group_scratch,
                                m, topk_u as i32, h, r_exp.inter,
                                r_exp.exp_start, r_exp.exp_count, tc.swiglu_limit, stream,
                            ),
                            "moe_sp4_mxfp8_w2_stage",
                        )?;
                        prof_mark!(prof, stream, p_moe);
                    }

                    // 5. 3-Slice Unequal Ping-Pong Overlapped MXFP8 Reduce-Scatter + mHC Post + Next Pre!
                    //    (When `use_banded_w2` is active, both halves h0/h1 are ALREADY packed in rs_tx slots a & b!)
                    let use_3slice_rs = !use_banded_w2 && {
                        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                        *ON.get_or_init(|| std::env::var("NAIZI_SP4_3SLICE_RS").map(|v| v != "0").unwrap_or(true))
                    } && h0_cfg == 0 && m_q >= 2048;
                    let emit_next_fp8 = can_fuse_next && (m_q & 15) == 0 && (h & 127) == 0;
                    let skip_next_bf16_x = if emit_next_fp8 && !cfg.is_kv_src(next_lid) && !cfg.is_index_src(next_lid) {
                        1
                    } else {
                        0
                    };
                    let run_post_half = |row_off: i32, rows: i32, slot_xor: i32| -> Result<()> {
                        let ro = row_off as usize;
                        let sub_off = ro * hu;
                        let h4_off = ro * 4 * hu;
                        let my_p = (s.d_sub_out as *const u16).add(sub_off) as *const c_void;
                        let sh_p = s.d_sp4_shared_out.add(sub_off) as *const c_void;
                        let res_p = h4_cur.add(h4_off) as *const c_void;
                        let pm_p = s.d_post_mix.add(ro * 4);
                        let cm_p = s.d_comb_mix.add(ro * 16);
                        if can_fuse_next {
                            let lw_next = &w.layers[local_lid + 1];
                            let out_h4_dst = if lid == 19 && yoco_keep == 0 {
                                std::ptr::null_mut()
                            } else {
                                h4_nxt.add(h4_off) as *mut c_void
                            };
                            if rs_fp8 {
                                r.rs_mxfp8_mhc_post_slice(
                                    my_p, sh_p, res_p, pm_p, cm_p,
                                    out_h4_dst,
                                    lw_next.hc_attn_fn, lw_next.hc_attn_scale, lw_next.hc_attn_base,
                                    s.d_attn_pre.add(ro * 4), s.d_post_mix.add(ro * 4), s.d_comb_mix.add(ro * 16),
                                    s.d_pre_mix.add(ro * 4), lw_next.attn_norm as *const c_void,
                                    s.d_x_norm.add((my_start + ro) * hu) as *mut c_void,
                                    if emit_next_fp8 { s.d_sp4_x_fp8 } else { std::ptr::null_mut() },
                                    if emit_next_fp8 { s.d_sp4_x_fp8_sf } else { std::ptr::null_mut() },
                                    row_off, skip_next_bf16_x,
                                    rows, h, tc.rms_norm_eps, tc.hc_eps, tc.hc_sinkhorn_iters as i32, slot_xor, stream,
                                )
                            } else {
                                r.rs_bf16_mhc_post_slice(
                                    my_p, sh_p, res_p, pm_p, cm_p,
                                    out_h4_dst,
                                    lw_next.hc_attn_fn, lw_next.hc_attn_scale, lw_next.hc_attn_base,
                                    s.d_attn_pre.add(ro * 4), s.d_post_mix.add(ro * 4), s.d_comb_mix.add(ro * 16),
                                    s.d_pre_mix.add(ro * 4), lw_next.attn_norm as *const c_void,
                                    s.d_x_norm.add((my_start + ro) * hu) as *mut c_void,
                                    if emit_next_fp8 { s.d_sp4_x_fp8 } else { std::ptr::null_mut() },
                                    if emit_next_fp8 { s.d_sp4_x_fp8_sf } else { std::ptr::null_mut() },
                                    row_off, skip_next_bf16_x,
                                    rows, h, tc.rms_norm_eps, tc.hc_eps, tc.hc_sinkhorn_iters as i32, slot_xor, stream,
                                )
                            }
                        } else if rs_fp8 {
                            r.rs_mxfp8_mhc_post_slice(
                                my_p, sh_p, res_p, pm_p, cm_p,
                                h4_nxt.add(h4_off) as *mut c_void,
                                std::ptr::null(), std::ptr::null(), std::ptr::null(),
                                std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(),
                                std::ptr::null(), std::ptr::null(), std::ptr::null_mut(),
                                std::ptr::null_mut(), std::ptr::null_mut(), 0, 0,
                                rows, h, tc.rms_norm_eps, tc.hc_eps, tc.hc_sinkhorn_iters as i32, slot_xor, stream,
                            )
                        } else {
                            r.rs_bf16_mhc_post_slice(
                                my_p, sh_p, res_p, pm_p, cm_p,
                                h4_nxt.add(h4_off) as *mut c_void,
                                std::ptr::null(), std::ptr::null(), std::ptr::null(),
                                std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(),
                                std::ptr::null(), std::ptr::null(), std::ptr::null_mut(),
                                std::ptr::null_mut(), std::ptr::null_mut(), 0, 0,
                                rows, h, tc.rms_norm_eps, tc.hc_eps, tc.hc_sinkhorn_iters as i32, slot_xor, stream,
                            )
                        }
                    };
                    if use_bf16_ov_rs {
                        // Pure BF16 multi-slice ping-pong overlapped SP4 Reduce-Scatter (0-ULP, exact BF16 wire!)
                        let n_slices = ((m_q + max_slice_rows - 1) / max_slice_rows).max(if m_q >= 2048 { 3 } else { 2 }) as usize;
                        let mut slices: Vec<(i32, i32)> = Vec::with_capacity(n_slices);
                        let mut off = 0i32;
                        for si in 0..n_slices {
                            let rem = m_q - off;
                            let left = (n_slices - si) as i32;
                            let sz = if si + 1 == n_slices {
                                rem
                            } else {
                                (((rem + left - 1) / left + 15) & !15).min(max_slice_rows).min(rem - 16 * (left - 1))
                            };
                            slices.push((off, sz));
                            off += sz;
                        }
                        // Slice 0 gather -> BF16 TX slot a -> signal(s0)
                        cuda_check(
                            naizi_mxfp4_moe_gather_to_rs_bf16_slice(
                                s.d_moe_group_scratch as *const c_void, s.d_topk_wts,
                                my_local_buf, rs_tx_prev, rs_tx_next, rs_tx_opp, rs_ctrl, rs_tx_half_bytes,
                                w.rank as i32, m_q, slices[0].0, slices[0].1, topk_u as i32, h, stream,
                            ),
                            "moe_gather_rs_bf16_s0",
                        )?;
                        prof_mark!(prof, stream, p_g0);
                        r.rs_bf16_signal_only(slices[0].1, h, stream)?;
                        prof_mark!(prof, stream, p_sig0);
                        for si in 1..slices.len() {
                            // Gather slice[si] into alternating TX slot while RDMA(slice[si-1]) flies!
                            cuda_check(
                                naizi_mxfp4_moe_gather_to_rs_bf16_slice(
                                    s.d_moe_group_scratch as *const c_void, s.d_topk_wts,
                                    my_local_buf, rs_tx_prev, rs_tx_next, rs_tx_opp, rs_ctrl, rs_tx_half_bytes,
                                    w.rank as i32, m_q, slices[si].0, slices[si].1, topk_u as i32, h, stream,
                                ),
                                "moe_gather_rs_bf16_si",
                            )?;
                            prof_mark!(prof, stream, p_g1);
                            if si >= 2 {
                                // Run mHC post on slice[si-2] (reads RX slot_xor=1) while RDMA(slice[si-1]) is in flight!
                                run_post_half(slices[si - 2].0, slices[si - 2].1, 1)?;
                                prof_mark!(prof, stream, p_rdma_ffn);
                            }
                            r.rs_mxfp8_wait_only(stream)?;
                            r.rs_bf16_signal_only(slices[si].1, h, stream)?;
                            prof_mark!(prof, stream, p_rs_wait);
                        }
                        // Overlap mHC post on slice[n-2] (RX slot_xor=1) behind RDMA(slice[n-1])!
                        let n = slices.len();
                        run_post_half(slices[n - 2].0, slices[n - 2].1, 1)?;
                        prof_mark!(prof, stream, p_rdma_ffn);
                        r.rs_mxfp8_wait_only(stream)?;
                        prof_mark!(prof, stream, p_rs_wait);
                        run_post_half(slices[n - 1].0, slices[n - 1].1, 0)?;
                    } else if use_banded_w2 {
                        r.rs_mxfp8_signal_only(h0, h, stream)?;
                        prof_mark!(prof, stream, p_sig0);
                        r.rs_mxfp8_wait_only(stream)?;
                        r.rs_mxfp8_signal_only(h1, h, stream)?;
                        prof_mark!(prof, stream, p_rs_wait);
                        run_post_half(0, h0, 1)?;
                        prof_mark!(prof, stream, p_rdma_ffn);
                        r.rs_mxfp8_wait_only(stream)?;
                        prof_mark!(prof, stream, p_rs_wait);
                        run_post_half(h0, h1, 0)?;
                    } else if use_3slice_rs {
                        let s0 = ((m_q * 3 / 10) + 15) & !15;
                        let s2 = s0;
                        let s1 = m_q - s0 - s2;
                        // Slice 0 gather -> TX slot a -> signal(s0) [seq = S+1]
                        cuda_check(
                            naizi_mxfp4_moe_gather_to_rs_mxfp8_slice(
                                s.d_moe_group_scratch as *const c_void, s.d_topk_wts,
                                my_local_buf, rs_tx_prev, rs_tx_next, rs_tx_opp, rs_ctrl, rs_tx_half_bytes,
                                w.rank as i32, m_q, 0, s0, topk_u as i32, h, stream,
                            ),
                            "moe_gather_rs_s0",
                        )?;
                        prof_mark!(prof, stream, p_g0);
                        r.rs_mxfp8_signal_only(s0, h, stream)?;
                        prof_mark!(prof, stream, p_sig0);
                        // Slice 1 gather -> TX slot b (overlaps RS(s0)!)
                        cuda_check(
                            naizi_mxfp4_moe_gather_to_rs_mxfp8_slice(
                                s.d_moe_group_scratch as *const c_void, s.d_topk_wts,
                                my_local_buf, rs_tx_prev, rs_tx_next, rs_tx_opp, rs_ctrl, rs_tx_half_bytes,
                                w.rank as i32, m_q, s0, s1, topk_u as i32, h, stream,
                            ),
                            "moe_gather_rs_s1",
                        )?;
                        prof_mark!(prof, stream, p_g1);
                        // Wait RS(s0) -> signal(s1) [seq = S+2]
                        r.rs_mxfp8_wait_only(stream)?;
                        r.rs_mxfp8_signal_only(s1, h, stream)?;
                        prof_mark!(prof, stream, p_rs_wait);
                        // Slice 2 gather -> TX slot a (safe: RS(s0) done!) + Slice 0 mHC (reads RX slot a, slot_xor=1) — BOTH overlap RS(s1)!
                        cuda_check(
                            naizi_mxfp4_moe_gather_to_rs_mxfp8_slice(
                                s.d_moe_group_scratch as *const c_void, s.d_topk_wts,
                                my_local_buf, rs_tx_prev, rs_tx_next, rs_tx_opp, rs_ctrl, rs_tx_half_bytes,
                                w.rank as i32, m_q, s0 + s1, s2, topk_u as i32, h, stream,
                            ),
                            "moe_gather_rs_s2",
                        )?;
                        prof_mark!(prof, stream, p_g1);
                        run_post_half(0, s0, 1)?;
                        prof_mark!(prof, stream, p_rdma_ffn);
                        // Wait RS(s1) -> signal(s2) [seq = S+3, overwrites RX slot a which mHC(s0) already consumed!]
                        r.rs_mxfp8_wait_only(stream)?;
                        r.rs_mxfp8_signal_only(s2, h, stream)?;
                        prof_mark!(prof, stream, p_rs_wait);
                        // Slice 1 mHC (reads RX slot b, slot_xor=1) — overlaps RS(s2)!
                        run_post_half(s0, s1, 1)?;
                        prof_mark!(prof, stream, p_rdma_ffn);
                        // Wait RS(s2) -> Slice 2 mHC (reads RX slot a, slot_xor=0)
                        r.rs_mxfp8_wait_only(stream)?;
                        prof_mark!(prof, stream, p_rs_wait);
                        run_post_half(s0 + s1, s2, 0)?;
                    } else {
                        cuda_check(
                            naizi_mxfp4_moe_gather_to_rs_mxfp8_slice(
                                s.d_moe_group_scratch as *const c_void, s.d_topk_wts,
                                my_local_buf, rs_tx_prev, rs_tx_next, rs_tx_opp, rs_ctrl, rs_tx_half_bytes,
                                w.rank as i32, m_q, 0, h0, topk_u as i32, h, stream,
                            ),
                            "moe_gather_rs_h0",
                        )?;
                        prof_mark!(prof, stream, p_g0);
                        r.rs_mxfp8_signal_only(h0, h, stream)?;
                        prof_mark!(prof, stream, p_sig0);
                        cuda_check(
                            naizi_mxfp4_moe_gather_to_rs_mxfp8_slice(
                                s.d_moe_group_scratch as *const c_void, s.d_topk_wts,
                                my_local_buf, rs_tx_prev, rs_tx_next, rs_tx_opp, rs_ctrl, rs_tx_half_bytes,
                                w.rank as i32, m_q, h0, h1, topk_u as i32, h, stream,
                            ),
                            "moe_gather_rs_h1",
                        )?;
                        prof_mark!(prof, stream, p_g1);
                        r.rs_mxfp8_wait_only(stream)?;
                        r.rs_mxfp8_signal_only(h1, h, stream)?;
                        prof_mark!(prof, stream, p_rs_wait);
                        run_post_half(0, h0, 1)?;
                        prof_mark!(prof, stream, p_rdma_ffn);
                        r.rs_mxfp8_wait_only(stream)?;
                        prof_mark!(prof, stream, p_rs_wait);
                        run_post_half(h0, h1, 0)?;
                    }
                    attn_pre_done = can_fuse_next;
                    self.sp4_x_fp8_valid = emit_next_fp8;
                } else {
                    attn_pre_done = self.emit_moe_ffn_sp4_non2half(lw, local_lid, lid, can_fuse_next, h4_cur, h4_nxt)?;
                }
        prof_mark!(self.prof, stream, p_rdma_ffn);
        std::mem::swap(&mut h4_cur, &mut h4_nxt);
        self.attn_pre_done = attn_pre_done;
        self.h4_cur = h4_cur;
        self.h4_nxt = h4_nxt;
        Ok(())
    }

    /// Non-2-half SP4 fallback: native MXFP8->BF16 MoE + single-shot 4-rank Reduce-Scatter & mHC post/pre.
    #[inline]
    unsafe fn emit_moe_ffn_sp4_non2half(
        &mut self,
        lw: &LayerGpuWeights,
        local_lid: usize,
        lid: usize,
        can_fuse_next: bool,
        h4_cur: *mut u16,
        h4_nxt: *mut u16,
    ) -> Result<bool> {
        let (w, s, rdma, cfg, stream) = (self.w, self.s, self.rdma, self.cfg, self.stream);
        let r = rdma.ok_or_else(|| anyhow!("RDMA fabric required for SP4 FFN"))?;
        let RoutedExpertsWeight::MxFp4(r_exp) = &lw.routed else {
            return Err(anyhow!("SP4 FFN requires native MXFP4 routed experts"));
        };
        let tc = &cfg.text_config;
        let (h, m, m_q, my_start, yoco_keep) = (self.h, self.m, self.m_q, self.my_start, self.yoco_keep);
        let hu = tc.hidden_size;
        let topk_u = tc.num_experts_per_tok;
        let prof = &mut self.prof;

        cuda_check(
            naizi_mxfp4_moe_prequant_mxfp8_to_bf16(
                s.d_sp4_x_q4, s.d_sp4_x_sf, s.d_topk_ids, s.d_topk_wts,
                r_exp.w1_ptrs, r_exp.s1_ptrs,
                r_exp.w3_ptrs, r_exp.s3_ptrs,
                r_exp.w2_ptrs, r_exp.s2_ptrs,
                s.d_sub_out as *mut c_void,
                s.d_moe_group_scratch,
                m, topk_u as i32, h, r_exp.inter,
                r_exp.exp_start, r_exp.exp_count, tc.swiglu_limit, stream,
            ),
            "moe_sp4_mxfp8",
        )?;
        prof_mark!(prof, stream, p_moe);

        let attn_pre_done = if can_fuse_next {
            let lw_next = &w.layers[local_lid + 1];
            let out_h4_dst = if lid == 19 && yoco_keep == 0 {
                std::ptr::null_mut()
            } else {
                h4_nxt as *mut c_void
            };
            r.reduce_scatter_4rank_mhc_post_and_next_pre(
                s.d_sub_out as *const c_void,
                s.d_sp4_shared_out as *const c_void,
                h4_cur as *const c_void, s.d_post_mix, s.d_comb_mix,
                out_h4_dst,
                lw_next.hc_attn_fn, lw_next.hc_attn_scale, lw_next.hc_attn_base,
                s.d_attn_pre, s.d_post_mix, s.d_comb_mix,
                s.d_pre_mix, lw_next.attn_norm as *const c_void,
                s.d_x_norm.add(my_start * hu) as *mut c_void,
                m_q, h, tc.rms_norm_eps, tc.hc_eps, tc.hc_sinkhorn_iters as i32, stream,
            )?;
            true
        } else {
            r.reduce_scatter_4rank_mhc_post_and_next_pre(
                s.d_sub_out as *const c_void,
                s.d_sp4_shared_out as *const c_void,
                h4_cur as *const c_void, s.d_post_mix, s.d_comb_mix,
                h4_nxt as *mut c_void,
                std::ptr::null(), std::ptr::null(), std::ptr::null(),
                std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(),
                std::ptr::null(), std::ptr::null(), std::ptr::null_mut(),
                m_q, h, tc.rms_norm_eps, tc.hc_eps, tc.hc_sinkhorn_iters as i32, stream,
            )?;
            false
        };
        self.sp4_x_fp8_valid = false;
        Ok(attn_pre_done)
    }
}