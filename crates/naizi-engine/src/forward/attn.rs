//! Forward Attention Sub-Pipeline: QKV Projections, CSA2 Compressor/Indexer & O-Proj + RDMA.

use super::*;

impl<'a> ForwardCtx<'a> {
    /// True when this TP2 EXL3 SWA-only encoder layer can execute Row-Owned 64-Head Sequence-Parallel
    /// Attention (`NAIZI_SP2_ATTN`, 100% bit-exact): replaces ~68 MiB of QKV AllGather + Attention
    /// ReduceScatter per layer with a single 128 KB SWA-128 tail exchange!
    #[inline]
    fn is_sp2_attn_layer(&self, lw: &LayerGpuWeights, lid: usize) -> bool {
        self.rs_active
            && self.single_slot
            && !self.strict_det
            && self.w.world_size == 2
            && self.rdma.is_some()
            && !self.s.d_sp4_swa_tails.is_null()
            && lw.sp2_peer.is_some()
            && self.cfg.text_config.compress_ratios.get(lid).copied().unwrap_or(1) == 0
            && self.h_local == 32
            && self.g_local == 4
            && self.head_dim == 512
            && self.rope_dim == 64
            && self.m_half >= 128
            && (self.m_half & 127) == 0
            && !self.s.active_lora.load(std::sync::atomic::Ordering::Relaxed)
            && lw.wo_a_mxfp8.is_none()
            && lw.wo_a_slices.len() == 4
            && matches!(lw.wo_b, WoBWeight::Exl3(_))
            && matches!(lw.wq_b, LinearWeight::Exl3(_))
    }

    /// QKV projections, Q-Norm, KV-Norm + RoPE + SWA boundary sync.
    ///
    /// # Safety
    /// Device scratch buffers must cover `self.m` tokens and valid `freqs` tables.
    #[inline]
    pub(super) unsafe fn emit_qkv_projections(
        &mut self,
        lw: &LayerGpuWeights,
        lid: usize,
        freqs: *const f32,
    ) -> Result<()> {
        let (w, s, rdma, cfg, stream) = (self.w, self.s, self.rdma, self.cfg, self.stream);
        let tc = &cfg.text_config;
        let (h_local, head_dim, rope_dim, m, m_half, m_q, my_start, peer_start, rs_active, sp4_active) = (
            self.h_local, self.head_dim, self.rope_dim, self.m, self.m_half, self.m_q,
            self.my_start, self.peer_start, self.rs_active, self.sp4_active,
        );
        let sp2_attn = self.is_sp2_attn_layer(lw, lid);
        let prof = &mut self.prof;
        let fuse_q_rope_attn = (h_local == 16 || h_local == 32) && head_dim == 512 && rope_dim == 64;
        if let (LinearWeight::Exl3(wqa), LinearWeight::Exl3(wkv_e), LinearWeight::Exl3(wqb)) =
            (lw.wq_a, lw.wkv, lw.wq_b)
        {
            if rs_active {
                let r = rdma.ok_or_else(|| anyhow!("RDMA fabric required for rs_active"))?;
                let x_my = s.d_x_norm.add(my_start * tc.hidden_size);
                let qr_my = s.d_qr.add(my_start * tc.q_lora_rank);
                let kv_my = s.d_kv_win.add(my_start * tc.head_dim);
                cuda_check(
                    naizi_exl3_fused_qkv_bf16(
                        x_my as *const c_void,
                        wqa.trellis, wqa.suh, wqa.svh, wqa.n, wqa.rate_x2,
                        wkv_e.trellis, wkv_e.suh, wkv_e.svh, wkv_e.n, wkv_e.rate_x2,
                        qr_my as *mut c_void, kv_my as *mut c_void,
                        s.d_a_had, s.d_splitk, m_half, wqa.k, wqa.codebook, stream,
                    ),
                    "fused_qkv_exl3_rs",
                )?;
                cuda_check(
                    naizi_rmsnorm_bf16(qr_my as *const c_void, lw.q_norm as *const c_void, qr_my as *mut c_void, m_half, tc.q_lora_rank as i32, tc.rms_norm_eps, stream),
                    "q_norm_exl3_rs",
                )?;
                cuda_check(
                    naizi_dspark_kv_norm_rope_qdq_scatter_bf16(
                        kv_my as *mut c_void, lw.kv_norm as *const c_void,
                        s.d_positions.add(my_start), freqs, std::ptr::null(), std::ptr::null_mut(),
                        m_half, tc.rms_norm_eps, stream,
                    ),
                    "kv_norm_rope_exl3_rs",
                )?;
                prof_mark!(prof, stream, p_qkv_gemm);
                if sp2_attn {
                    // TP2 Encoder Sequence Parallelism: exchange ONLY the 128-row SWA boundary (128 KB)
                    // instead of full-chunk qr+kv AllGather (28 MiB)! wq_b runs per-panel in attn stage.
                    let swa_w = tc.sliding_window;
                    r.allgather_bf16(
                        kv_my.add((m_half as usize - swa_w) * tc.head_dim) as *const c_void,
                        s.d_sp4_swa_tails.add((1 - w.rank) * swa_w * tc.head_dim) as *mut c_void,
                        (swa_w * tc.head_dim) as u32,
                        stream,
                    )?;
                    prof_mark!(prof, stream, p_qkv_ag);
                    return Ok(());
                }
                r.allgather_bf16(
                    qr_my as *const c_void,
                    s.d_qr.add(peer_start * tc.q_lora_rank) as *mut c_void,
                    (m_half as usize * tc.q_lora_rank) as u32,
                    stream,
                )?;
                r.allgather_bf16(
                    kv_my as *const c_void,
                    s.d_kv_win.add(peer_start * tc.head_dim) as *mut c_void,
                    (m_half as usize * tc.head_dim) as u32,
                    stream,
                )?;
                prof_mark!(prof, stream, p_qkv_ag);
                cuda_check(
                    naizi_exl3_linear_bf16_ex(
                        s.d_qr as *const c_void, wqb.trellis, wqb.suh, wqb.svh,
                        s.d_q as *mut c_void, s.d_a_had, s.d_splitk,
                        m, wqb.n, wqb.k, wqb.rate_x2, wqb.codebook, 0, 0, 1.0, stream,
                    ),
                    "wq_b_exl3_rs",
                )?;
                prof_mark!(prof, stream, p_wqb);
                if !fuse_q_rope_attn {
                    cuda_check(
                        naizi_apply_rope_yarn_bf16(s.d_q as *mut c_void, s.d_positions, freqs, m, h_local, head_dim, rope_dim, 0, stream),
                        "rope_q_exl3_rs",
                    )?;
                }
                prof_mark!(prof, stream, p_rope_q);
                return Ok(());
            }
            let tp2_split_qkv = {
                static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                *ON.get_or_init(|| std::env::var("NAIZI_SPLIT_QKV").map(|v| v == "1").unwrap_or(false))
            } && w.world_size == 2 && rdma.is_some() && m >= 1 && m <= 64 && (wqa.n & 255) == 0 && wkv_e.n == 512;
            if tp2_split_qkv {
                let r = rdma.ok_or_else(|| anyhow!("RDMA fabric required"))?;
                let half_stride = ((wqa.n >> 1) + (wkv_e.n >> 1)) as usize;
                let chunk_elems = (m as usize) * half_stride;
                let my_half_buf = s.d_sub_out.add(w.rank * chunk_elems);
                let peer_half_buf = s.d_sub_out.add((1 - w.rank) * chunk_elems);
                cuda_check(
                    naizi_exl3_fused_qkv_half_bf16(
                        s.d_x_norm as *const c_void,
                        wqa.trellis, wqa.suh, wqa.svh, wqa.n, wqa.rate_x2,
                        wkv_e.trellis, wkv_e.suh, wkv_e.svh, wkv_e.n, wkv_e.rate_x2,
                        my_half_buf as *mut c_void, s.d_a_had, s.d_splitk,
                        m, wqa.k, wqa.codebook, w.rank as i32, stream,
                    ),
                    "fused_qkv_exl3_tp2_half",
                )?;
                prof_mark!(prof, stream, p_qkv_gemm);
                r.allgather_bf16(my_half_buf as *const c_void, peer_half_buf as *mut c_void, chunk_elems as u32, stream)?;
                cuda_check(
                    naizi_qkv_half_unpack_norm_rope_bf16(
                        s.d_sub_out as *const c_void,
                        s.d_sub_out.add(chunk_elems) as *const c_void,
                        lw.q_norm as *const c_void, lw.kv_norm as *const c_void,
                        s.d_positions, freqs,
                        s.d_qr as *mut c_void, s.d_kv_win as *mut c_void,
                        m, wqa.n, tc.rms_norm_eps, stream,
                    ),
                    "qkv_half_unpack_norm_rope",
                )?;
                prof_mark!(prof, stream, p_qkv_ag);
                cuda_check(
                    naizi_exl3_linear_bf16_ex(
                        s.d_qr as *const c_void, wqb.trellis, wqb.suh, wqb.svh,
                        s.d_q as *mut c_void, s.d_a_had, s.d_splitk,
                        m, wqb.n, wqb.k, wqb.rate_x2, wqb.codebook, 0, 0, 1.0, stream,
                    ),
                    "wq_b_exl3_split",
                )?;
                prof_mark!(prof, stream, p_wqb);
                if !fuse_q_rope_attn {
                    cuda_check(
                        naizi_apply_rope_yarn_bf16(s.d_q as *mut c_void, s.d_positions, freqs, m, h_local, head_dim, rope_dim, 0, stream),
                        "rope_q_exl3_split",
                    )?;
                }
                prof_mark!(prof, stream, p_rope_q);
                return Ok(());
            }
            cuda_check(
                naizi_exl3_fused_qkv_bf16(
                    s.d_x_norm as *const c_void,
                    wqa.trellis, wqa.suh, wqa.svh, wqa.n, wqa.rate_x2,
                    wkv_e.trellis, wkv_e.suh, wkv_e.svh, wkv_e.n, wkv_e.rate_x2,
                    s.d_qr as *mut c_void, s.d_kv_win as *mut c_void,
                    s.d_a_had, s.d_splitk, m, wqa.k, wqa.codebook, stream,
                ),
                "fused_qkv_exl3",
            )?;
            prof_mark!(prof, stream, p_qkv_gemm);
            if m <= 64 && lw.indexer.is_none() {
                cuda_check(
                    naizi_exl3_rmsnorm_pre_hadamard_bf16_to_f16(
                        s.d_qr as *const c_void, lw.q_norm as *const c_void, wqb.suh,
                        s.d_a_had, m, wqb.k, tc.rms_norm_eps, stream,
                    ),
                    "q_norm_prehad_exl3",
                )?;
                cuda_check(
                    naizi_exl3_linear_prehad_ex(
                        s.d_a_had, wqb.trellis, wqb.svh,
                        s.d_q as *mut c_void, s.d_splitk,
                        m, wqb.n, wqb.k, wqb.rate_x2, wqb.codebook, 0, 0, 1.0, stream,
                    ),
                    "wq_b_prehad_exl3",
                )?;
            } else {
                cuda_check(
                    naizi_rmsnorm_bf16(s.d_qr as *const c_void, lw.q_norm as *const c_void, s.d_qr as *mut c_void, m, tc.q_lora_rank as i32, tc.rms_norm_eps, stream),
                    "q_norm_exl3",
                )?;
                cuda_check(
                    naizi_exl3_linear_bf16_ex(
                        s.d_qr as *const c_void, wqb.trellis, wqb.suh, wqb.svh,
                        s.d_q as *mut c_void, s.d_a_had, s.d_splitk,
                        m, wqb.n, wqb.k, wqb.rate_x2, wqb.codebook, 0, 0, 1.0, stream,
                    ),
                    "wq_b_exl3",
                )?;
            }
            prof_mark!(prof, stream, p_wqb);
            if !fuse_q_rope_attn {
                cuda_check(
                    naizi_apply_rope_yarn_bf16(s.d_q as *mut c_void, s.d_positions, freqs, m, h_local, head_dim, rope_dim, 0, stream),
                    "rope_q_exl3",
                )?;
            }
            cuda_check(
                naizi_dspark_kv_norm_rope_qdq_scatter_bf16(
                    s.d_kv_win as *mut c_void, lw.kv_norm as *const c_void,
                    s.d_positions, freqs, std::ptr::null(), std::ptr::null_mut(),
                    m, tc.rms_norm_eps, stream,
                ),
                "kv_norm_rope_exl3",
            )?;
            prof_mark!(prof, stream, p_rope_q);
            return Ok(());
        }
        let (LinearWeight::MxFp8(wqa), LinearWeight::MxFp8(wkv_w), LinearWeight::MxFp8(wqb)) =
            (lw.wq_a, lw.wkv, lw.wq_b)
        else {
            return Err(anyhow!("Mixed EXL3/MXFP8 QKV weights"));
        };
        if sp4_active {
            let sp4 = lw.sp4_full.as_ref().ok_or_else(|| anyhow!("Missing SP4 full attention weights"))?;
            let r = rdma.ok_or_else(|| anyhow!("RDMA fabric required for SP4"))?;
            let x_my = s.d_x_norm.add(my_start * tc.hidden_size);
            let qr_my = s.d_qr.add(my_start * tc.q_lora_rank);
            let kv_my = s.d_kv_win.add(my_start * tc.head_dim);
            let use_preq_fp8 = self.sp4_x_fp8_valid
                && (m_q & 15) == 0
                && (wqa.n & 127) == 0
                && (wkv_w.n & 127) == 0
                && (wqa.k & 127) == 0;
            self.sp4_x_fp8_valid = false;
            if use_preq_fp8 {
                cuda_check(
                    naizi_fp8_block32_mxfp8_dual_linear_prequant_bf16(
                        s.d_sp4_x_fp8, s.d_sp4_x_fp8_sf,
                        wqa.w, wqa.s, qr_my as *mut c_void, wqa.n,
                        wkv_w.w, wkv_w.s, kv_my as *mut c_void, wkv_w.n,
                        m_q, wqa.k, stream,
                    ),
                    "fused_qkv_sp4_prequant",
                )?;
            } else {
                cuda_check(
                    naizi_mxfp8_fused_qkv_bf16(
                        x_my as *const c_void,
                        wqa.w, wqa.s, wqa.n,
                        wkv_w.w, wkv_w.s, wkv_w.n,
                        qr_my as *mut c_void, kv_my as *mut c_void,
                        m_q, wqa.k, stream,
                    ),
                    "fused_qkv_sp4",
                )?;
            }
            let swa_w = tc.sliding_window;
            let overlap_swa = self.single_slot
                && !self.aux_stream.is_null()
                && !prof.on
                && {
                    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                    *ON.get_or_init(|| std::env::var("NAIZI_SP4_OVERLAP_SWA").map(|v| v != "0").unwrap_or(true))
                };
            if overlap_swa {
                // Fire kv_norm_rope + 128 KB SWA tail AllGather on aux_stream BEFORE q_norm + wq_b (~6.0 ms/L),
                // hiding 100% of SWA RDMA latency behind wq_b and joining strictly before CSA2 compressor/indexer!
                cuda_check(
                    naizi_dspark_kv_norm_rope_qdq_scatter_bf16(
                        kv_my as *mut c_void, lw.kv_norm as *const c_void,
                        s.d_positions.add(my_start), freqs, std::ptr::null(), std::ptr::null_mut(),
                        m_q, tc.rms_norm_eps, stream,
                    ),
                    "kv_norm_rope_fp8_sp4",
                )?;
                cuda_check(cudaEventRecord(self.aux_start_ev, stream), "rec aux_start swa")?;
                cuda_check(cudaStreamWaitEvent(self.aux_stream, self.aux_start_ev, 0), "wait aux_start swa")?;
                r.allgather_bf16_4rank(
                    kv_my.add((m_q as usize - swa_w) * tc.head_dim) as *const c_void,
                    s.d_sp4_swa_tails as *mut c_void,
                    (swa_w * tc.head_dim) as u32,
                    self.aux_stream,
                )?;
                cuda_check(cudaEventRecord(self.aux_done_ev, self.aux_stream), "rec aux_done swa")?;
            }
            cuda_check(
                naizi_rmsnorm_bf16(
                    qr_my as *const c_void, lw.q_norm as *const c_void,
                    qr_my as *mut c_void, m_q, tc.q_lora_rank as i32, tc.rms_norm_eps, stream,
                ),
                "q_norm_sp4",
            )?;
            let sp4_direct_q_fp8 = {
                static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                *ON.get_or_init(|| {
                    // Pure BF16 FlashAttention (default ON) consumes BF16 Q; only emit MXFP8 Q when BF16 attn is explicitly disabled.
                    let bf16_attn = std::env::var("NAIZI_STRICT_BF16_ATTN").map(|v| v != "0").unwrap_or(true);
                    !bf16_attn && std::env::var("NAIZI_SP4_WQB_FP8").map(|v| v != "0").unwrap_or(true)
                })
            } && m_q >= 128 && (m_q & 15) == 0 && tc.num_attention_heads == 64 && tc.o_groups == 8 && sp4.wq_b.n == 32768 && (sp4.wq_b.k & 63) == 0;
            if sp4_direct_q_fp8 {
                cuda_check(
                    naizi_fp8_block32_mxfp8_wqb_rope_to_mxfp8(
                        qr_my as *const c_void, sp4.wq_b.w, sp4.wq_b.s,
                        s.d_positions.add(my_start), freqs,
                        s.d_q as *mut c_void, m_q, sp4.wq_b.n, sp4.wq_b.k, stream,
                    ),
                    "wq_b_rope_mxfp8_sp4",
                )?;
            } else {
                cuda_check(
                    naizi_mxfp8_linear_bf16_ex(
                        qr_my as *const c_void, sp4.wq_b.w, sp4.wq_b.s,
                        s.d_q as *mut c_void, m_q, sp4.wq_b.n, sp4.wq_b.k, 0, 0, stream,
                    ),
                    "wq_b_sp4",
                )?;
            }
            if overlap_swa {
                cuda_check(cudaStreamWaitEvent(stream, self.aux_done_ev, 0), "wait aux_done swa")?;
                prof_mark!(prof, stream, p_attn_lin);
            } else {
                cuda_check(
                    naizi_dspark_kv_norm_rope_qdq_scatter_bf16(
                        kv_my as *mut c_void, lw.kv_norm as *const c_void,
                        s.d_positions.add(my_start), freqs, std::ptr::null(), std::ptr::null_mut(),
                        m_q, tc.rms_norm_eps, stream,
                    ),
                    "kv_norm_rope_fp8_sp4",
                )?;
                prof_mark!(prof, stream, p_attn_lin);
                if self.single_slot {
                    r.allgather_bf16_4rank(
                        kv_my.add((m_q as usize - swa_w) * tc.head_dim) as *const c_void,
                        s.d_sp4_swa_tails as *mut c_void,
                        (swa_w * tc.head_dim) as u32,
                        stream,
                    )?;
                } else {
                    r.allgather_bf16_4rank(
                        kv_my as *const c_void,
                        s.d_kv_win as *mut c_void,
                        (m_q as usize * tc.head_dim) as u32,
                        stream,
                    )?;
                }
            }
            if prof.on {
                cuda_check(cudaStreamSynchronize(stream), "prof swa")?;
                let ms = prof.p_t.elapsed().as_secs_f64() * 1000.0;
                prof.p_swa_ag += ms;
                if lid < 20 { prof.p_swa_layers[lid] = ms; }
                prof.p_t = Instant::now();
            }
            return Ok(());
        }

        let tp4_split_qkv_min_m: i32 = {
            static MIN_M: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
            // Verified via NAIZI_PROFILE_DEC=1 on 4x GB10: TP4 split-QKV + fused allgather_qkv_unpack_norm_rope
            // cuts QKV+norm+RoPE from 2.94 ms -> ~1.25 ms (-1.69 ms/step!) across M=1..48!
            *MIN_M.get_or_init(|| {
                std::env::var("NAIZI_TP4_SPLIT_QKV_MIN_M")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(1)
            })
        };
        let tp4_split_qkv_max_m: i32 = {
            static MAX_M: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
            *MAX_M.get_or_init(|| {
                std::env::var("NAIZI_TP4_SPLIT_QKV_MAX_M")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(48)
            })
        };
        let tp4_split_qkv = {
            static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *ON.get_or_init(|| std::env::var("NAIZI_TP4_SPLIT_QKV").map(|v| v != "0").unwrap_or(true))
        } && w.world_size == 4
          && rdma.is_some()
          && m >= tp4_split_qkv_min_m
          && m <= tp4_split_qkv_max_m
          && (wqa.n & 127) == 0
          && wkv_w.n == 512
          && (wqa.k & 31) == 0;
        if tp4_split_qkv {
            let r = rdma.ok_or_else(|| anyhow!("RDMA fabric required"))?;
            let n_qa_q = (wqa.n >> 2) as usize;
            let n_kv_q = (wkv_w.n >> 2) as usize;
            let k_u = wqa.k as usize;
            let wqa_sub = wqa.w.add(w.rank * n_qa_q * k_u);
            let sqa_sub = wqa.s.add(w.rank * (n_qa_q >> 5) * (k_u >> 5));
            let wkv_sub = wkv_w.w.add(w.rank * n_kv_q * k_u);
            let skv_sub = wkv_w.s.add(w.rank * (n_kv_q >> 5) * (k_u >> 5));
            let chunk_elems = (m as usize) * (n_qa_q + n_kv_q);
            let my_base = s.d_sub_out.add(w.rank * chunk_elems);
            let my_kv = my_base.add((m as usize) * n_qa_q);
            cuda_check(
                naizi_mxfp8_fused_qkv_bf16(
                    s.d_x_norm as *const c_void,
                    wqa_sub, sqa_sub, n_qa_q as i32,
                    wkv_sub, skv_sub, n_kv_q as i32,
                    my_base as *mut c_void, my_kv as *mut c_void,
                    m, wqa.k, stream,
                ),
                "fused_qkv_mxfp8_tp4_split",
            )?;
            prof_mark!(prof, stream, p_qkv_gemm);
            r.allgather_qkv_unpack_norm_rope_4rank(
                my_base as *const c_void,
                lw.q_norm as *const c_void,
                lw.kv_norm as *const c_void,
                s.d_positions,
                freqs,
                s.d_qr as *mut c_void,
                s.d_kv_win as *mut c_void,
                m, wqa.n, tc.rms_norm_eps, stream,
            )?;
            prof_mark!(prof, stream, p_qkv_ag);
            // Overlap CSA2 Indexer Top-K on aux_stream behind wq_b for non-KV-source indexer layers!
            // Zero shared scratch with lagged_mhc (which writes d_mhc_mix_25/d_attn_pre/d_post_mix/d_comb_mix
            // earlier on the same FIFO aux_stream); waiting aux_done_ev before CSA2 attention drains BOTH!
            let overlap_idx_wqb = {
                static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                *ON.get_or_init(|| std::env::var("NAIZI_OVERLAP_IDX_WQB").map(|v| v != "0").unwrap_or(true))
            } && !self.aux_stream.is_null()
                && !self.aux_start_ev.is_null()
                && !self.aux_done_ev.is_null()
                && !prof.on
                && m >= 1
                && m <= 32
                && cfg.is_index_src(lid)
                && !cfg.is_kv_src(lid);
            if overlap_idx_wqb {
                let ratio = tc.compress_ratios[lid] as i32;
                let kv_src_idx = cfg.kv_src_idx(lid);
                let skip_idx = if ratio <= 0 {
                    true
                } else if self.max_batch_pos >= 0 {
                    (((self.max_batch_pos as usize) + 1) / (ratio.max(1) as usize)) <= tc.index_topk
                } else if self.max_batch_pos == -4 {
                    true
                } else if self.max_batch_pos == -5 {
                    ratio >= 2
                } else {
                    false
                };
                if !skip_idx {
                    let score_stride: usize = if self.max_batch_pos >= 0 {
                        let cl = ((self.max_batch_pos as usize) + 1) / (ratio.max(1) as usize);
                        ((cl.clamp(64, s.max_comp_len) + 63) & !63).min(s.max_comp_len)
                    } else if self.max_batch_pos == -5 {
                        1024usize.min(s.max_comp_len)
                    } else if self.max_batch_pos == -6 {
                        (8_192usize / (ratio.max(1) as usize)).min(s.max_comp_len)
                    } else if self.max_batch_pos == -7 {
                        (24_576usize / (ratio.max(1) as usize)).min(s.max_comp_len)
                    } else if self.max_batch_pos == -2 {
                        65_536usize.min(s.max_comp_len)
                    } else if self.max_batch_pos == -3 {
                        262_144usize.min(s.max_comp_len)
                    } else {
                        s.max_comp_len
                    };
                    let idx_sub_m = (IDX_SCORES_MAX_FLOATS / score_stride.max(1)).clamp(1, 512) as i32;
                    if m <= idx_sub_m {
                        if let Some(ref idx_w) = lw.indexer {
                            Self::emit_indexer_overlap_aux(
                                self.w, s, self.cublas, tc, idx_w, stream, self.aux_start_ev, self.aux_stream, self.aux_done_ev,
                                m, self.h, lid, kv_src_idx, score_stride, ratio, rope_dim,
                            )?;
                            self.idx_overlapped_pending = true;
                        }
                    }
                }
            }
            cuda_check(
                naizi_mxfp8_linear_bf16_ex(
                    s.d_qr as *const c_void, wqb.w, wqb.s,
                    s.d_q as *mut c_void, m, wqb.n, wqb.k, 0, 0, stream,
                ),
                "wq_b_mxfp8",
            )?;
            prof_mark!(prof, stream, p_wqb);
            let fuse_q_rope_attn = (h_local == 16 || h_local == 32) && head_dim == 512 && rope_dim == 64;
            if !fuse_q_rope_attn {
                cuda_check(
                    naizi_apply_rope_yarn_bf16(s.d_q as *mut c_void, s.d_positions, freqs, m, h_local, head_dim, rope_dim, 0, stream),
                    "rope_q_mxfp8",
                )?;
            }
            prof_mark!(prof, stream, p_rope_q);
        } else {
            cuda_check(
                naizi_mxfp8_fused_qkv_bf16(
                    s.d_x_norm as *const c_void,
                    wqa.w, wqa.s, wqa.n,
                    wkv_w.w, wkv_w.s, wkv_w.n,
                    s.d_qr as *mut c_void, s.d_kv_win as *mut c_void,
                    m, wqa.k, stream,
                ),
                "fused_qkv_mxfp8",
            )?;
            prof_mark!(prof, stream, p_qkv_gemm);
            cuda_check(
                naizi_rmsnorm_bf16(
                    s.d_qr as *const c_void, lw.q_norm as *const c_void,
                    s.d_qr as *mut c_void, m, tc.q_lora_rank as i32, tc.rms_norm_eps, stream,
                ),
                "q_norm_mxfp8",
            )?;
            prof_mark!(prof, stream, p_qkv_ag);
            // Overlap CSA2 Indexer Top-K on aux_stream behind wq_b for non-KV-source indexer layers!
            // Zero shared scratch with lagged_mhc (which writes d_mhc_mix_25/d_attn_pre/d_post_mix/d_comb_mix
            // earlier on the same FIFO aux_stream); waiting aux_done_ev before CSA2 attention drains BOTH!
            let overlap_idx_wqb = {
                static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                *ON.get_or_init(|| std::env::var("NAIZI_OVERLAP_IDX_WQB").map(|v| v != "0").unwrap_or(true))
            } && !self.aux_stream.is_null()
                && !self.aux_start_ev.is_null()
                && !self.aux_done_ev.is_null()
                && !prof.on
                && m >= 1
                && m <= 32
                && cfg.is_index_src(lid)
                && !cfg.is_kv_src(lid);
            if overlap_idx_wqb {
                let ratio = tc.compress_ratios[lid] as i32;
                let kv_src_idx = cfg.kv_src_idx(lid);
                let skip_idx = if ratio <= 0 {
                    true
                } else if self.max_batch_pos >= 0 {
                    (((self.max_batch_pos as usize) + 1) / (ratio.max(1) as usize)) <= tc.index_topk
                } else if self.max_batch_pos == -4 {
                    true
                } else if self.max_batch_pos == -5 {
                    ratio >= 2
                } else {
                    false
                };
                if !skip_idx {
                    let score_stride: usize = if self.max_batch_pos >= 0 {
                        let cl = ((self.max_batch_pos as usize) + 1) / (ratio.max(1) as usize);
                        ((cl.clamp(64, s.max_comp_len) + 63) & !63).min(s.max_comp_len)
                    } else if self.max_batch_pos == -5 {
                        1024usize.min(s.max_comp_len)
                    } else if self.max_batch_pos == -6 {
                        (8_192usize / (ratio.max(1) as usize)).min(s.max_comp_len)
                    } else if self.max_batch_pos == -7 {
                        (24_576usize / (ratio.max(1) as usize)).min(s.max_comp_len)
                    } else if self.max_batch_pos == -2 {
                        65_536usize.min(s.max_comp_len)
                    } else if self.max_batch_pos == -3 {
                        262_144usize.min(s.max_comp_len)
                    } else {
                        s.max_comp_len
                    };
                    let idx_sub_m = (IDX_SCORES_MAX_FLOATS / score_stride.max(1)).clamp(1, 512) as i32;
                    if m <= idx_sub_m {
                        if let Some(ref idx_w) = lw.indexer {
                            Self::emit_indexer_overlap_aux(
                                self.w, s, self.cublas, tc, idx_w, stream, self.aux_start_ev, self.aux_stream, self.aux_done_ev,
                                m, self.h, lid, kv_src_idx, score_stride, ratio, rope_dim,
                            )?;
                            self.idx_overlapped_pending = true;
                        }
                    }
                }
            }
            cuda_check(
                naizi_mxfp8_linear_bf16_ex(
                    s.d_qr as *const c_void, wqb.w, wqb.s,
                    s.d_q as *mut c_void, m, wqb.n, wqb.k, 0, 0, stream,
                ),
                "wq_b_mxfp8",
            )?;
            prof_mark!(prof, stream, p_wqb);
            let fuse_q_rope_attn = (h_local == 16 || h_local == 32) && head_dim == 512 && rope_dim == 64;
            if !fuse_q_rope_attn {
                cuda_check(
                    naizi_apply_rope_yarn_bf16(s.d_q as *mut c_void, s.d_positions, freqs, m, h_local, head_dim, rope_dim, 0, stream),
                    "rope_q_mxfp8",
                )?;
            }
            cuda_check(
                naizi_dspark_kv_norm_rope_qdq_scatter_bf16(
                    s.d_kv_win as *mut c_void, lw.kv_norm as *const c_void,
                    s.d_positions, freqs, std::ptr::null(), std::ptr::null_mut(),
                    m, tc.rms_norm_eps, stream,
                ),
                "kv_norm_rope_fp8_mxfp8",
            )?;
            prof_mark!(prof, stream, p_rope_q);
        }
        Ok(())
    }

    /// CSA2 latent KV compressor + 8Q/CTA 1-pass MXFP4 Indexer + Paged FP4 KV commit.
    ///
    /// # Safety
    /// `self.s` page table and FP4 KV pools must be mapped and valid for all active slot IDs.
    #[inline]
    pub(super) unsafe fn emit_csa2_compressor_and_indexer(
        &mut self,
        lw: &LayerGpuWeights,
        lid: usize,
        ratio: i32,
        kv_src_idx: i32,
        is_kv_src: bool,
        is_idx_src: bool,
        yoco_l20_kv_done: bool,
    ) -> Result<()> {
        let (w, s, rdma, cfg, cublas, stream) = (self.w, self.s, self.rdma, self.cfg, self.cublas, self.stream);
        let tc = &cfg.text_config;
        let (h, head_dim, rope_dim, m, m_half, m_q, my_start, peer_start, rs_active, sp4_active, max_batch_pos) = (
            self.h, self.head_dim, self.rope_dim, self.m, self.m_half, self.m_q, self.my_start, self.peer_start,
            self.rs_active, self.sp4_active, self.max_batch_pos,
        );
        let prof = &mut self.prof;
            //CSA2 Compressor + Indexer
            if ratio > 0 {
                if is_kv_src && !yoco_l20_kv_done {
                    let comp = lw.compressor.as_ref().ok_or_else(|| anyhow!("Missing CSA2 compressor weights"))?;
                    let cgate_ptr = if sp4_active {
                        let r = rdma.ok_or_else(|| anyhow!("RDMA fabric required"))?;
                        let x_my = s.d_x_norm.add(my_start * tc.hidden_size);
                        cuda_check(
                            naizi_bf16_linear(cublas, x_my as *const c_void, comp.wkv as *const c_void, s.d_ckv.add(my_start * tc.head_dim) as *mut c_void, m_q, head_dim, h, 0, stream),
                            "comp.wkv_sp4",
                        )?;
                        r.allgather_bf16_4rank(
                            s.d_ckv.add(my_start * tc.head_dim) as *const c_void,
                            s.d_ckv as *mut c_void,
                            (m_q as usize * tc.head_dim) as u32,
                            stream,
                        )?;
                        if ratio == 2 {
                            cuda_check(
                                naizi_bf16_linear(cublas, x_my as *const c_void, comp.wgate as *const c_void, s.d_cgate.add(my_start * tc.head_dim) as *mut c_void, m_q, head_dim, h, 0, stream),
                                "comp.wgate_sp4",
                            )?;
                            r.allgather_bf16_4rank(
                                s.d_cgate.add(my_start * tc.head_dim) as *const c_void,
                                s.d_cgate as *mut c_void,
                                (m_q as usize * tc.head_dim) as u32,
                                stream,
                            )?;
                            s.d_cgate as *const c_void
                        } else {
                            std::ptr::null()
                        }
                    } else if rs_active {
                        let r = rdma.ok_or_else(|| anyhow!("RDMA fabric required"))?;
                        let x_my = s.d_x_norm.add(my_start * tc.hidden_size);
                        cuda_check(
                            naizi_bf16_linear(cublas, x_my as *const c_void, comp.wkv as *const c_void, s.d_ckv.add(my_start * tc.head_dim) as *mut c_void, m_half, head_dim, h, 0, stream),
                            "comp.wkv_rs",
                        )?;
                        r.allgather_bf16(
                            s.d_ckv.add(my_start * tc.head_dim) as *const c_void,
                            s.d_ckv.add(peer_start * tc.head_dim) as *mut c_void,
                            (m_half as usize * tc.head_dim) as u32,
                            stream,
                        )?;
                        if ratio == 2 {
                            cuda_check(
                                naizi_bf16_linear(cublas, x_my as *const c_void, comp.wgate as *const c_void, s.d_cgate.add(my_start * tc.head_dim) as *mut c_void, m_half, head_dim, h, 0, stream),
                                "comp.wgate_rs",
                            )?;
                            r.allgather_bf16(
                                s.d_cgate.add(my_start * tc.head_dim) as *const c_void,
                                s.d_cgate.add(peer_start * tc.head_dim) as *mut c_void,
                                (m_half as usize * tc.head_dim) as u32,
                                stream,
                            )?;
                            s.d_cgate as *const c_void
                        } else {
                            std::ptr::null()
                        }
                    } else {
                        cuda_check(
                            naizi_bf16_linear(cublas, s.d_x_norm as *const c_void, comp.wkv as *const c_void, s.d_ckv as *mut c_void, m, head_dim, h, 0, stream),
                            "comp.wkv",
                        )?;
                        if ratio == 2 {
                            cuda_check(
                                naizi_bf16_linear(cublas, s.d_x_norm as *const c_void, comp.wgate as *const c_void, s.d_cgate as *mut c_void, m, head_dim, h, 0, stream),
                                "comp.wgate",
                            )?;
                            s.d_cgate as *const c_void
                        } else {
                            std::ptr::null()
                        }
                    };
                    let carry_off = (kv_src_idx as usize) * s.max_slots * tc.head_dim;
                    let even_off = (kv_src_idx as usize) * s.max_slots * 16 * tc.head_dim;
                    let (ev_ckv, ev_cgate) = if ratio == 2 {
                        (s.even_ring_ckv.add(even_off) as *mut c_void, s.even_ring_cgate.add(even_off) as *mut c_void)
                    } else {
                        (std::ptr::null_mut(), std::ptr::null_mut())
                    };
                    cuda_check(
                        naizi_csa2_compress_pool_bf16(
                            s.d_ckv as *const c_void, cgate_ptr, comp.norm as *const c_void,
                            s.d_slot_ids, s.d_positions,
                            s.carry_ckv.add(carry_off) as *mut c_void,
                            s.carry_cgate.add(carry_off) as *mut c_void,
                            ev_ckv, ev_cgate,
                            s.d_latent as *mut c_void, s.d_emit_cpos,
                            m, kv_src_idx, ratio, tc.rms_norm_eps, stream,
                        ),
                        "csa2_compress_pool",
                    )?;
                }

                if is_idx_src && !self.idx_overlapped_pending {
                    let idx_w = lw.indexer.as_ref().ok_or_else(|| anyhow!("Missing CSA2 indexer weights"))?;
                    if is_kv_src && !yoco_l20_kv_done {
                        cuda_check(
                            naizi_bf16_linear(cublas, s.d_latent as *const c_void, idx_w.wk as *const c_void, s.d_ik as *mut c_void, m, tc.index_head_dim as i32, head_dim, 0, stream),
                            "idx.wk",
                        )?;
                        cuda_check(
                            naizi_csa2_ik_norm_rope_fp4_commit_bf16(
                                s.d_ik as *const c_void, idx_w.k_norm as *const c_void,
                                s.d_slot_ids, s.d_emit_cpos, w.inv_freqs_comp,
                                s.d_kv_page_table, s.pool_ik_q, s.pool_ik_sf,
                                m, kv_src_idx, s.max_comp_len as i32, s.max_pages as i32, ratio, tc.rms_norm_eps, stream,
                            ),
                            "ik_fused_commit",
                        )?;
                    }
                    //Bit-exact Short-Context Lightning Indexer Skip!
                    //When max compressed len <= index_topk (512), ALL keys [0..c_len) are selected unconditionally ->
                    //1-us iota kernel skips 24x idx.wq_b + rope_q + q_fp4 + weights_proj + score!
                    let skip_indexer = if max_batch_pos >= 0 {
                        (((max_batch_pos as usize) + 1) / (ratio.max(1) as usize)) <= tc.index_topk
                    } else if max_batch_pos == -4 {
                        true //ctx_bucket 0 (<512): both ratio=1 & ratio=2 have c_len <= 512!
                    } else if max_batch_pos == -5 {
                        ratio >= 2 //ctx_bucket 1 (<1024): ratio=2 has c_len <= 512, ratio=1 runs full indexer!
                    } else {
                        false
                    };
                    if skip_indexer {
                        if sp4_active {
                            cuda_check(
                                naizi_csa2_iota_topk_i32(
                                    s.d_positions.add(my_start),
                                    s.d_topk_kv.add(my_start * tc.index_topk),
                                    m_q,
                                    s.max_comp_len as i32,
                                    ratio,
                                    tc.index_topk as i32,
                                    stream,
                                ),
                                "csa2_iota_topk_sp4",
                            )?;
                        } else {
                            cuda_check(
                                naizi_csa2_iota_topk_i32(
                                    s.d_positions,
                                    s.d_topk_kv,
                                    m,
                                    s.max_comp_len as i32,
                                    ratio,
                                    tc.index_topk as i32,
                                    stream,
                                ),
                                "csa2_iota_topk",
                            )?;
                        }
                    } else {
                    //+ TP2 Row-Sharded Blackwell 500-TFLOPS Native MXFP4 Paged Indexer!
                    let cand_ok = (m as usize) <= CAND_MASK_MAX_ROWS;
                    let is_cand_src = if cand_ok && lid == tc.candidate_source_layer_id { 1 } else { 0 };
                    let use_cand_mask = if cand_ok && lid > tc.candidate_source_layer_id { 1 } else { 0 };
                    let max_cand_blocks = (s.max_comp_len + tc.candidate_block_size - 1) / tc.candidate_block_size;
                    let score_stride: usize = if max_batch_pos >= 0 {
                        let cl = ((max_batch_pos as usize) + 1) / (ratio.max(1) as usize);
                        ((cl.clamp(64, s.max_comp_len) + 63) & !63).min(s.max_comp_len)
                    } else if max_batch_pos == -5 {
                        1024usize.min(s.max_comp_len)
                    } else if max_batch_pos == -6 {
                        (8_192usize / (ratio.max(1) as usize)).min(s.max_comp_len)
                    } else if max_batch_pos == -7 {
                        (24_576usize / (ratio.max(1) as usize)).min(s.max_comp_len)
                    } else if max_batch_pos == -2 {
                        65_536usize.min(s.max_comp_len)
                    } else if max_batch_pos == -3 {
                        262_144usize.min(s.max_comp_len)
                    } else {
                        s.max_comp_len
                    };
                    let idx_1pass_min_clen: usize = {
                        static CACHE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
                        *CACHE.get_or_init(|| {
                            if let Ok(v) = std::env::var("NAIZI_IDX_1PASS") {
                                if v == "1" { return 0; }
                                if v == "0" { return usize::MAX; }
                            }
                            std::env::var("NAIZI_IDX_1PASS_MIN_CLEN")
                                .ok()
                                .and_then(|v| v.parse::<usize>().ok())
                                .unwrap_or(2_048)
                        })
                    };
                    let idx_sub_m = (IDX_SCORES_MAX_FLOATS / score_stride.max(1)).clamp(1, 512) as i32;
                    let run_idx_range = |r0: i32, r_cnt: i32| -> Result<()> {
                        if r_cnt <= 0 { return Ok(()); }
                        let r0u = r0 as usize;
                        match idx_w.wq_b {
                            LinearWeight::MxFp8(wqb) => {
                                cuda_check(
                                    naizi_mxfp8_linear_bf16_ex(
                                        s.d_qr.add(r0u * tc.q_lora_rank) as *const c_void,
                                        wqb.w, wqb.s,
                                        s.d_iq.add(r0u * tc.index_n_heads * tc.index_head_dim) as *mut c_void,
                                        r_cnt, wqb.n, wqb.k, 0, 0, stream,
                                    ),
                                    "idx.wq_b_mxfp8",
                                )?;
                            }
                            LinearWeight::Exl3(wqb) => {
                                cuda_check(
                                    naizi_exl3_linear_bf16_ex(
                                        s.d_qr.add(r0u * tc.q_lora_rank) as *const c_void,
                                        wqb.trellis, wqb.suh, wqb.svh,
                                        s.d_iq.add(r0u * tc.index_n_heads * tc.index_head_dim) as *mut c_void,
                                        s.d_a_had, s.d_splitk,
                                        r_cnt, wqb.n, wqb.k, wqb.rate_x2, wqb.codebook, 0, 0, 1.0, stream,
                                    ),
                                    "idx.wq_b_exl3",
                                )?;
                            }
                        }
                        //Zero-DRAM 8Q/CTA 1-pass MXFP4 Indexer fuses tail-64 YaRN Q-RoPE into SMEM quant (deletes 134 MB/L idx.rope_q!)
                        let use_1pass_fused_rope = is_cand_src == 0
                            && use_cand_mask == 0
                            && tc.index_topk == 512
                            && rope_dim == 64
                            && r_cnt >= 64
                            && score_stride > idx_1pass_min_clen
                            && s.max_comp_len >= 4096;
                        if !use_1pass_fused_rope {
                            cuda_check(
                                naizi_apply_rope_yarn_bf16(
                                    s.d_iq.add(r0u * tc.index_n_heads * tc.index_head_dim) as *mut c_void,
                                    s.d_positions.add(r0u), w.inv_freqs_comp, r_cnt,
                                    tc.index_n_heads as i32, tc.index_head_dim as i32, rope_dim, 0, stream,
                                ),
                                "idx.rope_q",
                            )?;
                        }
                        //Native MXFP4 Indexer (sub >= 32) quantizes iq directly to Block-32 UE8M0 E2M1 in SMEM!
                        //Only run BF16 QDQ for small decode batches (r_cnt < 32) that use multi_sm BF16xFP4!
                        // Native Blackwell MXFP4 Indexer quantizes iq in SMEM for ALL M >= 1!
                        cuda_check(
                            naizi_bf16_linear(
                                cublas,
                                s.d_x_norm.add(r0u * tc.hidden_size) as *const c_void,
                                idx_w.weights_proj as *const c_void,
                                s.d_iw.add(r0u * tc.index_n_heads) as *mut c_void,
                                r_cnt, tc.index_n_heads as i32, h, 0, stream,
                            ),
                            "idx.weights_proj",
                        )?;
                        let step_m = if use_1pass_fused_rope
                            || (is_cand_src == 0
                                && use_cand_mask == 0
                                && tc.index_topk == 512
                                && r_cnt >= 64
                                && score_stride > idx_1pass_min_clen)
                        {
                            r_cnt
                        } else {
                            idx_sub_m
                        };
                        let mut local_off = 0i32;
                        while local_off < r_cnt {
                            let sub = (r_cnt - local_off).min(step_m);
                            let off_u = (r0 + local_off) as usize;
                            let cm_ptr = if cand_ok {
                                s.d_cand_mask.add(off_u * max_cand_blocks.max(1))
                            } else {
                                std::ptr::null_mut()
                            };
                            if use_1pass_fused_rope {
                                cuda_check(
                                    naizi_csa2_indexer_topk_qrope_bf16(
                                        s.d_iq.add(off_u * tc.index_n_heads * tc.index_head_dim) as *const c_void,
                                        s.d_iw.add(off_u * tc.index_n_heads) as *const c_void,
                                        s.d_kv_page_table, s.pool_ik_q, s.pool_ik_sf,
                                        s.d_slot_ids.add(off_u),
                                        s.d_positions.add(off_u),
                                        w.inv_freqs_comp,
                                        s.d_idx_scores,
                                        s.d_topk_kv.add(off_u * tc.index_topk),
                                        cm_ptr,
                                        sub, kv_src_idx, s.max_comp_len as i32, s.max_pages as i32, score_stride as i32,
                                        ratio, tc.index_topk as i32,
                                        is_cand_src, use_cand_mask, tc.candidate_topk_blocks as i32, tc.candidate_block_size as i32, stream,
                                    ),
                                    "csa2_indexer_topk_qrope",
                                )?;
                            } else {
                                cuda_check(
                                    naizi_csa2_indexer_topk_bf16(
                                        s.d_iq.add(off_u * tc.index_n_heads * tc.index_head_dim) as *const c_void,
                                        s.d_iw.add(off_u * tc.index_n_heads) as *const c_void,
                                        s.d_kv_page_table, s.pool_ik_q, s.pool_ik_sf,
                                        s.d_slot_ids.add(off_u),
                                        s.d_positions.add(off_u),
                                        s.d_idx_scores,
                                        s.d_topk_kv.add(off_u * tc.index_topk),
                                        cm_ptr,
                                        sub, kv_src_idx, s.max_comp_len as i32, s.max_pages as i32, score_stride as i32,
                                        ratio, tc.index_topk as i32,
                                        is_cand_src, use_cand_mask, tc.candidate_topk_blocks as i32, tc.candidate_block_size as i32, stream,
                                    ),
                                    "csa2_indexer_topk",
                                )?;
                            }
                            local_off += sub;
                        }
                        Ok(())
                    };
                    if sp4_active {
                        //SP=4: Each rank indexes ONLY its own m_q tokens -> 4x faster Indexer + ZERO d_topk_kv AllGather!
                        run_idx_range(my_start as i32, m_q)?;
                    } else if w.world_size == 2 && is_cand_src == 0 {
                        if let Some(r) = rdma {
                            if m >= 64 {
                                let m_half = m / 2;
                                let my_start = if w.rank == 0 { 0 } else { m_half };
                                let peer_start = if w.rank == 0 { m_half } else { 0 };
                                run_idx_range(my_start, m_half)?;
                                let elem_cnt = (m_half as usize * tc.index_topk) as u32;
                                r.allgather_i32(
                                    s.d_topk_kv.add(my_start as usize * tc.index_topk),
                                    s.d_topk_kv.add(peer_start as usize * tc.index_topk),
                                    elem_cnt,
                                    stream,
                                )?;
                                if (m & 1) != 0 {
                                    run_idx_range(m - 1, 1)?;
                                }
                            } else {
                                run_idx_range(0, m)?;
                            }
                        } else {
                            run_idx_range(0, m)?;
                        }
                    } else if w.world_size == 4 && is_cand_src == 0 && m >= 16 && m <= 512 {
                        if let Some(r) = rdma {
                            let m_q4 = m / 4;
                            let my_r0 = (w.rank as i32) * m_q4;
                            run_idx_range(my_r0, m_q4)?;
                            let bf16_elems = (m_q4 as usize * tc.index_topk * 2) as u32;
                            r.allgather_bf16_4rank(
                                s.d_topk_kv.add(my_r0 as usize * tc.index_topk) as *const c_void,
                                s.d_topk_kv as *mut c_void,
                                bf16_elems,
                                stream,
                            )?;
                            let rem4 = m - 4 * m_q4;
                            if rem4 > 0 {
                                run_idx_range(4 * m_q4, rem4)?;
                            }
                        } else {
                            run_idx_range(0, m)?;
                        }
                    } else {
                        run_idx_range(0, m)?;
                    }
                    }
                }

                if self.idx_overlapped_pending {
                    cuda_check(cudaStreamWaitEvent(stream, self.aux_done_ev, 0), "wait aux_done idx")?;
                    self.idx_overlapped_pending = false;
                    self.aux_pending = false;
                }
                if is_kv_src && !yoco_l20_kv_done {
                    cuda_check(
                        naizi_csa2_kv_rope_fp4_commit_bf16(
                            s.d_latent as *const c_void,
                            s.d_slot_ids, s.d_emit_cpos, w.inv_freqs_comp,
                            s.d_kv_page_table, s.pool_ckv_q, s.pool_ckv_sf,
                            m, kv_src_idx, s.max_comp_len as i32, s.max_pages as i32, ratio, stream,
                        ),
                        "kv_fused_commit",
                    )?;
                }
                prof_mark!(prof, stream, p_csa_idx);
            }
        Ok(())
    }

    /// CSA2 Sparse+SWA Attention + wo_a/wo_b Output Projection + Fused RDMA + mHC Post.
    ///
    /// # Safety
    /// All attention scratch buffers and optional RDMA staging slabs must be valid on `self.stream`.
    #[inline]
    pub(super) unsafe fn emit_csa2_attn_o_proj_rdma(
        &mut self,
        lw: &LayerGpuWeights,
        local_lid: usize,
        lid: usize,
        ratio: i32,
        kv_src_idx: i32,
        freqs: *const f32,
    ) -> Result<bool> {
        let (s, rdma, cfg, cublas, stream, aux_stream, aux_start_ev, aux_done_ev) = (
            self.s, self.rdma, self.cfg, self.cublas,
            self.stream, self.aux_stream, self.aux_start_ev, self.aux_done_ev,
        );
        let tc = &cfg.text_config;
        let (h, h_local, g_local, local_num_layers, m, m_half, m_q, my_start, peer_start, rs_active, sp4_active, yoco_swa_min_pos, lagged_mhc, single_stream_fuse_small) = (
            self.h, self.h_local, self.g_local, self.local_num_layers,
            self.m, self.m_half, self.m_q, self.my_start, self.peer_start, self.rs_active, self.sp4_active,
            self.yoco_swa_min_pos, self.lagged_mhc, self.single_stream_fuse_small,
        );
        let mut aux_pending = self.aux_pending;
        let mut h4_cur = self.h4_cur;
        let mut h4_nxt = self.h4_nxt;
        let sp2_attn = self.is_sp2_attn_layer(lw, lid);
        let prof = &mut self.prof;
            let swa_min_layer = if lid >= tc.candidate_source_layer_id { yoco_swa_min_pos } else { 0 };
            let mut ffn_pre_done = false;
            if sp4_active {
                let sp4 = lw.sp4_full.as_ref().ok_or_else(|| anyhow!("Missing SP4 full attention weights"))?;
                let hu = tc.hidden_size;
                let swa_w = tc.sliding_window;
                let kv_my = s.d_kv_win.add(my_start * tc.head_dim);
                //Pre-commit boundary SWA rows into win_ring BEFORE Attn so slots straddling rank boundaries see exact causality!
                if self.single_slot {
                    if self.w.rank > 0 {
                        cuda_check(
                            naizi_kv_win_commit_bf16(
                                s.d_sp4_swa_tails.add((self.w.rank - 1) * swa_w * tc.head_dim) as *const c_void,
                                s.d_slot_ids.add(my_start - swa_w),
                                s.d_positions.add(my_start - swa_w),
                                s.win_ring as *mut c_void,
                                swa_w as i32, local_lid as i32, local_num_layers as i32, stream,
                            ),
                            "kv_win_commit_sp4_pre",
                        )?;
                    }
                } else if my_start > 0 {
                    cuda_check(
                        naizi_kv_win_commit_bf16(
                            s.d_kv_win as *const c_void,
                            s.d_slot_ids,
                            s.d_positions,
                            s.win_ring as *mut c_void,
                            my_start as i32, local_lid as i32, local_num_layers as i32, stream,
                        ),
                        "kv_win_commit_sp4_multi_pre",
                    )?;
                }
                let sp4_fused_woa = {
                    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                    *ON.get_or_init(|| std::env::var("NAIZI_SP4_FUSED_WOA").map(|v| v != "0").unwrap_or(true))
                } && m_q >= 128 && (m_q & 15) == 0 && tc.num_attention_heads == 64 && tc.o_groups == 8;
                let g_full = tc.o_groups as i32;
                if sp4_fused_woa {
                    // Co-resident Zero-Sdot RegSoftmax FlashAttn + Direct MXFP8 Q (bit 2) + Direct 128x4-Swizzled MXFP8 wo_a Epilogue!
                    // Bit 1 selects zero-spill <true> FAST_PREQUANT when single-slot comp_len <= 524288!
                    let sp4_direct_q_fp8 = {
                        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                        *ON.get_or_init(|| {
                            let bf16_attn = std::env::var("NAIZI_STRICT_BF16_ATTN").map(|v| v != "0").unwrap_or(true);
                            !bf16_attn && std::env::var("NAIZI_SP4_WQB_FP8").map(|v| v != "0").unwrap_or(true)
                        })
                    } && sp4.wq_b.n == 32768 && (sp4.wq_b.k & 63) == 0;
                    let use_64h_db = sp4_direct_q_fp8
                        && self.single_slot
                        && ratio > 0
                        && self.max_batch_pos >= 0
                        && ((self.max_batch_pos + 1) / ratio) >= 512
                        && ((self.max_batch_pos + 1) / ratio) <= 524_288;
                    let fast_pq_flag: i32 = (if self.single_slot
                        && (ratio == 0 || (self.max_batch_pos >= 0 && ((self.max_batch_pos + 1) / ratio) <= 524_288))
                    {
                        3
                    } else {
                        1
                    }) | if sp4_direct_q_fp8 { 4 } else { 0 }
                       | if use_64h_db { 8 } else { 0 };
                    cuda_check(
                        naizi_csa2_flash_attn_sp4_mxfp8_woa(
                            s.d_q as *const c_void, kv_my as *const c_void, s.win_ring as *const c_void,
                            if ratio > 0 { s.d_kv_page_table } else { std::ptr::null() },
                            if ratio > 0 { s.pool_ckv_q } else { std::ptr::null() },
                            if ratio > 0 { s.pool_ckv_sf } else { std::ptr::null() },
                            if ratio > 0 { s.d_topk_kv.add(my_start * tc.index_topk) as *const i32 } else { std::ptr::null() },
                            sp4.attn_sink, s.d_slot_ids.add(my_start), s.d_positions.add(my_start), freqs,
                            s.d_attn_out as *mut c_void,
                            m_q, local_lid as i32, local_num_layers as i32,
                            kv_src_idx, s.max_comp_len as i32, s.max_pages as i32, ratio, tc.index_topk as i32,
                            tc.sliding_window as i32, swa_min_layer, fast_pq_flag, stream,
                        ),
                        "csa2_flash_attn_sp4_mxfp8_woa",
                    )?;
                } else {
                    //Full 64-Head FlashAttn + Fused Tail-64 Q-RoPE (H_local=64 % 32 == 0 -> FP8 Blackwell TC gqa32!)
                    cuda_check(
                        naizi_csa2_flash_attn_qrope_bf16(
                            s.d_q as *const c_void, kv_my as *const c_void, s.win_ring as *const c_void,
                            if ratio > 0 { s.d_kv_page_table } else { std::ptr::null() },
                            if ratio > 0 { s.pool_ckv_q } else { std::ptr::null() },
                            if ratio > 0 { s.pool_ckv_sf } else { std::ptr::null() },
                            if ratio > 0 { s.d_topk_kv.add(my_start * tc.index_topk) as *const i32 } else { std::ptr::null() },
                            sp4.attn_sink, s.d_slot_ids.add(my_start), s.d_positions.add(my_start), freqs,
                            s.d_attn_out as *mut c_void,
                            m_q, tc.num_attention_heads as i32, local_lid as i32, local_num_layers as i32,
                            kv_src_idx, s.max_comp_len as i32, s.max_pages as i32, ratio, tc.index_topk as i32,
                            tc.sliding_window as i32, swa_min_layer, 1, stream,
                        ),
                        "csa2_flash_attn_qrope_sp4",
                    )?;
                }
                //Post-commit SWA rows into win_ring AFTER Attn so all 4 ranks end with 100% identical win_ring!
                if self.single_slot {
                    cuda_check(
                        naizi_kv_win_commit_bf16(
                            s.d_sp4_swa_tails.add(3 * swa_w * tc.head_dim) as *const c_void,
                            s.d_slot_ids.add(m as usize - swa_w),
                            s.d_positions.add(m as usize - swa_w),
                            s.win_ring as *mut c_void,
                            swa_w as i32, local_lid as i32, local_num_layers as i32, stream,
                        ),
                        "kv_win_commit_sp4_post",
                    )?;
                } else {
                    cuda_check(
                        naizi_kv_win_commit_bf16(
                            s.d_kv_win.add(my_start * tc.head_dim) as *const c_void,
                            s.d_slot_ids.add(my_start),
                            s.d_positions.add(my_start),
                            s.win_ring as *mut c_void,
                            (m as usize - my_start) as i32, local_lid as i32, local_num_layers as i32, stream,
                        ),
                        "kv_win_commit_sp4_multi_post",
                    )?;
                }
                prof_mark!(prof, stream, p_csa_attn);

                let lora_wob = if s.active_lora.load(std::sync::atomic::Ordering::Relaxed) {
                    self.w.lora.as_ref().and_then(|a| a.layers.get(local_lid)).and_then(|ll| ll.wo_b.as_ref())
                } else {
                    None
                };
                let sp4_fused_woa_wob = sp4_fused_woa && lora_wob.is_none() && {
                    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                    *ON.get_or_init(|| std::env::var("NAIZI_SP4_WOA_FP8").map(|v| v != "0").unwrap_or(true))
                };
                if sp4_fused_woa_wob {
                    // Single-launch 3-stage grouped wo_a -> direct 128x4-swizzled MXFP8 -> wo_b
                    cuda_check(
                        naizi_fp8_block32_mxfp8_grouped_wo_a_to_wo_b_bf16(
                            s.d_attn_out as *const c_void,
                            sp4.wo_a.w, sp4.wo_a.s,
                            sp4.wo_b.w, sp4.wo_b.s,
                            s.d_attn_partial as *mut c_void,
                            m_q, g_full, sp4.wo_a.k, sp4.wo_a.n / g_full, sp4.wo_b.n, stream,
                        ),
                        "wo_a_to_wo_b_sp4_mxfp8",
                    )?;
                } else {
                    if sp4_fused_woa {
                        cuda_check(
                            naizi_fp8_block32_mxfp8_grouped_wo_a_prequant_bf16(
                                s.d_attn_out as *const c_void, sp4.wo_a.w, sp4.wo_a.s,
                                s.d_wo_mid as *mut c_void, m_q, g_full, sp4.wo_a.k, sp4.wo_a.n / g_full, stream,
                            ),
                            "wo_a_sp4_prequant",
                        )?;
                    } else {
                        cuda_check(
                            naizi_mxfp8_grouped_wo_a_bf16(
                                s.d_attn_out as *const c_void, sp4.wo_a.w, sp4.wo_a.s,
                                s.d_wo_mid as *mut c_void, m_q, g_full, sp4.wo_a.k, sp4.wo_a.n / g_full, stream,
                            ),
                            "wo_a_sp4",
                        )?;
                    }
                    cuda_check(
                        naizi_mxfp8_linear_bf16_ex(
                            s.d_wo_mid as *const c_void, sp4.wo_b.w, sp4.wo_b.s,
                            s.d_attn_partial as *mut c_void, m_q, sp4.wo_b.n, sp4.wo_b.k, 0, 0, stream,
                        ),
                        "wo_b_sp4",
                    )?;
                    if let Some(lt) = lora_wob {
                        cuda_check(
                            naizi_lora_add_sm121(
                                s.d_wo_mid as *const c_void,
                                lt.a_full as *const c_void,
                                lt.b_t as *const c_void,
                                s.d_lora_rows.add(my_start),
                                s.d_lora_part,
                                s.d_attn_partial as *mut c_void,
                                m_q, lt.k_full, lt.rank_r, lt.n_out, 0, stream,
                            ),
                            "wo_b_sp4_lora",
                        )?;
                    }
                }
                prof_mark!(prof, stream, p_wo_ab);

                // ZERO-RDMA Local mHC Post + Sinkhorn-20 + Next FFN Pre-RMSNorm + Direct-to-TX 8-bit MXFP8 fusion!
                let emit_ffn_fp8 = (m_q & 15) == 0 && (h & 127) == 0;
                let direct_tx_mxfp8 = emit_ffn_fp8 && m_q <= 8192 && rdma.is_some();
                let (ag_q8_ptr, ag_sf_ptr, ag_tx0, ag_tx1, ag_ctrl) = if direct_tx_mxfp8 {
                    let r = rdma.ok_or_else(|| anyhow!("RDMA fabric required"))?;
                    let (tx0, tx1, ctrl) = r.ag_tx_ptrs_and_ctrl();
                    (
                        s.d_sp4_x_q4.add(my_start * hu),
                        s.d_sp4_x_sf.add(my_start * (hu >> 5)),
                        tx0,
                        tx1,
                        ctrl,
                    )
                } else {
                    (
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        std::ptr::null(),
                    )
                };
                cuda_check(
                    naizi_ring4_local_mhc_post_and_next_pre_mxfp4_tx(
                        s.d_attn_partial as *const c_void,
                        h4_cur as *const c_void, s.d_post_mix, s.d_comb_mix,
                        h4_nxt as *mut c_void,
                        lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base,
                        s.d_pre_mix, s.d_post_mix, s.d_comb_mix,
                        s.d_attn_pre, lw.ffn_norm as *const c_void,
                        s.d_x_norm.add(my_start * hu) as *mut c_void,
                        ag_q8_ptr, ag_sf_ptr,
                        ag_tx0, ag_tx1, ag_ctrl,
                        if direct_tx_mxfp8 { ag_q8_ptr } else if emit_ffn_fp8 { s.d_sp4_x_fp8 } else { std::ptr::null_mut() },
                        if emit_ffn_fp8 { s.d_sp4_x_fp8_sf } else { std::ptr::null_mut() },
                        m_q, h, tc.rms_norm_eps, tc.hc_eps, tc.hc_sinkhorn_iters as i32, stream,
                    ),
                    "local_mhc_post_attn_sp4",
                )?;
                ffn_pre_done = true;
            } else if sp2_attn {
                Self::emit_csa2_sp2_attn(
                    self.w, s, cublas, tc, lw, local_lid, kv_src_idx, freqs,
                    h, g_local, local_num_layers, m, m_half, my_start, swa_min_layer,
                    h4_cur, h4_nxt, stream, prof,
                )?;
                ffn_pre_done = true;
            } else {
                let qrope_flag = if (h_local == 16 || h_local == 32) && self.head_dim == 512 && self.rope_dim == 64 { 1 } else { 0 };
                let short_ctx_flag = if self.max_batch_pos == -4 || self.max_batch_pos == -5 || (self.max_batch_pos >= 0 && self.max_batch_pos < 1024) { 4 } else { 0 };
                let tp2_fused_woa = {
                    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                    *ON.get_or_init(|| std::env::var("NAIZI_TP2_FUSED_WOA").map(|v| v != "0").unwrap_or(true))
                } && !self.strict_det
                    && h_local == 32
                    && g_local == 4
                    && self.head_dim == 512
                    && self.rope_dim == 64
                    && m >= 128
                    && (m & 127) == 0
                    && lw.wo_a_mxfp8.is_none()
                    && lw.wo_a_slices.len() == 4
                    && matches!(lw.wo_b, WoBWeight::Exl3(_));
                if tp2_fused_woa {
                    let fast_pq_flag: i32 = if self.single_slot
                        && (ratio == 0 || (self.max_batch_pos >= 0 && ((self.max_batch_pos + 1) / ratio) <= 524_288))
                    {
                        3
                    } else {
                        1
                    };
                    cuda_check(
                        naizi_csa2_flash_attn_tp2_exl3_woa_mxfp8(
                            s.d_q as *const c_void, s.d_kv_win as *const c_void, s.win_ring as *const c_void,
                            if ratio > 0 { s.d_kv_page_table } else { std::ptr::null() },
                            if ratio > 0 { s.pool_ckv_q } else { std::ptr::null() },
                            if ratio > 0 { s.pool_ckv_sf } else { std::ptr::null() },
                            if ratio > 0 { s.d_topk_kv as *const i32 } else { std::ptr::null() },
                            lw.attn_sink, s.d_slot_ids, s.d_positions, freqs,
                            lw.wo_a_suh_ptrs,
                            s.d_attn_out as *mut c_void,
                            m, local_lid as i32, local_num_layers as i32,
                            kv_src_idx, s.max_comp_len as i32, s.max_pages as i32, ratio, tc.index_topk as i32,
                            tc.sliding_window as i32, swa_min_layer, fast_pq_flag, stream,
                        ),
                        "csa2_flash_attn_tp2_exl3_woa_mxfp8",
                    )?;
                } else {
                    // Original NaiZi Attention-Bubble L2 Weight Warming (0-ULP exact, CUDA-Graph safe):
                    // While `stream` computes small-batch CSA2 FlashAttention (M <= 12, LPDDR5X mostly idle and
                    // CX-7 DMA silent), asynchronously warm the upcoming layer's FFN Router Gate + Shared MLP
                    // weights into GB10's 24 MB L2 cache on `aux_stream` using non-blocking `prefetch.global.L2`.
                    // Self-tuned on 2x GB10 EXL3 TP2:
                    // - M >= 4 && M <= 12: Attention bubble (>=45us) fully hides 12 MiB warming of Router Gate (3.93 MiB)
                    //   + full Shared W1/W3 (~8 MiB), delivering +3.3% Code & +4.0% Structured with 0-ULP invariance.
                    // - M <= 3: skip warming so tiny short-context Prose steps (<25us Attention) incur zero aux sync cost.
                    static ATTN_L2_WARM_MIB_ENV: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
                    let attn_l2_warm_mib = ATTN_L2_WARM_MIB_ENV
                        .get_or_init(|| {
                            std::env::var("NAIZI_ATTN_L2_WARM_MIB")
                                .ok()
                                .and_then(|v| v.parse::<usize>().ok())
                                .map(|v| v.min(16))
                        })
                        .unwrap_or_else(|| if !self.w.is_native_mxfp() { 12 } else { 0 });
                    if attn_l2_warm_mib > 0
                        && m >= 4
                        && m <= 12
                        && lagged_mhc
                        && !rs_active
                        && !aux_stream.is_null()
                        && !aux_start_ev.is_null()
                        && !aux_done_ev.is_null()
                        && !aux_pending
                    {
                        let budget = attn_l2_warm_mib * 1024 * 1024;
                        let rtr_bytes = ((tc.n_routed_experts * tc.hidden_size * 2) as usize).min(budget);
                        let rem1 = budget.saturating_sub(rtr_bytes);
                        let (p1, b1) = match lw.shared_w1 {
                            LinearWeight::Exl3(sw) if rem1 > 0 => {
                                let sz = (sw.k as usize) * (sw.n as usize) * (sw.rate_x2 as usize) / 16;
                                (sw.trellis as *const c_void, sz.min(rem1))
                            }
                            LinearWeight::MxFp8(sw) if rem1 > 0 => {
                                let sz = (sw.k as usize) * (sw.n as usize);
                                (sw.w as *const c_void, sz.min(rem1))
                            }
                            _ => (std::ptr::null(), 0),
                        };
                        let rem2 = rem1.saturating_sub(b1);
                        let (p2, b2) = match lw.shared_w3 {
                            LinearWeight::Exl3(sw) if rem2 > 0 => {
                                let sz = (sw.k as usize) * (sw.n as usize) * (sw.rate_x2 as usize) / 16;
                                (sw.trellis as *const c_void, sz.min(rem2))
                            }
                            LinearWeight::MxFp8(sw) if rem2 > 0 => {
                                let sz = (sw.k as usize) * (sw.n as usize);
                                (sw.w as *const c_void, sz.min(rem2))
                            }
                            _ => (std::ptr::null(), 0),
                        };
                        cuda_check(cudaEventRecord(aux_start_ev, stream), "rec aux_start attn_l2_warm")?;
                        cuda_check(cudaStreamWaitEvent(aux_stream, aux_start_ev, 0), "wait aux_start attn_l2_warm")?;
                        cuda_check(
                            naizi_l2_prefetch_3ptrs(
                                lw.gate_w_bf16 as *const c_void, rtr_bytes,
                                p1, b1,
                                p2, b2,
                                aux_stream,
                            ),
                            "attn_bubble_l2_warm",
                        )?;
                        cuda_check(cudaEventRecord(aux_done_ev, aux_stream), "rec aux_done attn_l2_warm")?;
                        aux_pending = true;
                    }
                    cuda_check(
                        naizi_csa2_flash_attn_qrope_bf16(
                            s.d_q as *const c_void, s.d_kv_win as *const c_void, s.win_ring as *const c_void,
                            if ratio > 0 { s.d_kv_page_table } else { std::ptr::null() },
                            if ratio > 0 { s.pool_ckv_q } else { std::ptr::null() },
                            if ratio > 0 { s.pool_ckv_sf } else { std::ptr::null() },
                            if ratio > 0 { s.d_topk_kv as *const i32 } else { std::ptr::null() },
                            lw.attn_sink, s.d_slot_ids, s.d_positions, freqs, s.d_attn_out as *mut c_void,
                            m, h_local, local_lid as i32, local_num_layers as i32,
                            kv_src_idx, s.max_comp_len as i32, s.max_pages as i32, ratio, tc.index_topk as i32, tc.sliding_window as i32, swa_min_layer,
                            qrope_flag | short_ctx_flag | if self.strict_det { 2 } else { 0 }, stream,
                        ),
                        "csa2_flash_attn_mxfp8",
                    )?;
                }
                cuda_check(
                    naizi_kv_win_commit_bf16(s.d_kv_win as *const c_void, s.d_slot_ids, s.d_positions, s.win_ring as *mut c_void, m, local_lid as i32, local_num_layers as i32, stream),
                    "kv_win_commit_mxfp8",
                )?;
                prof_mark!(prof, stream, p_csa_attn);
                let lora_wob = if s.active_lora.load(std::sync::atomic::Ordering::Relaxed) {
                    self.w.lora.as_ref().and_then(|a| a.layers.get(local_lid)).and_then(|ll| ll.wo_b.as_ref())
                } else {
                    None
                };
                if let Some(woa) = lw.wo_a_mxfp8 {
                    cuda_check(
                        naizi_mxfp8_grouped_wo_a_bf16(
                            s.d_attn_out as *const c_void, woa.w, woa.s,
                            s.d_wo_mid as *mut c_void, m, g_local, woa.k, woa.n / g_local, stream,
                        ),
                        "wo_a_mxfp8",
                    )?;
                    if let WoBWeight::NativeFp8(wob) = lw.wo_b {
                        cuda_check(
                            naizi_mxfp8_linear_bf16_ex(
                                s.d_wo_mid as *const c_void, wob.w, wob.s,
                                s.d_attn_partial as *mut c_void, m, wob.n, wob.k, 0, 0, stream,
                            ),
                            "wo_b_mxfp8",
                        )?;
                    }
                } else if let Some(sl0) = lw.wo_a_slices.first() {
                    if let WoBWeight::Exl3(wb) = lw.wo_b {
                        if tp2_fused_woa {
                            cuda_check(
                                naizi_exl3_blackwell_grouped_wo_a_prequant_mxfp8(
                                    s.d_attn_out as *const c_void, lw.wo_a_trellis_ptrs, lw.wo_a_svh_ptrs,
                                    s.d_wo_mid as *mut c_void, m, g_local, sl0.k, sl0.n, sl0.rate_x2, sl0.codebook, stream,
                                ),
                                "wo_a_exl3_prequant_mxfp8",
                            )?;
                            cuda_check(
                                naizi_exl3_linear_bf16_ex(
                                    s.d_wo_mid as *const c_void, wb.trellis, wb.suh, wb.svh,
                                    s.d_attn_partial as *mut c_void, s.d_a_had, s.d_splitk,
                                    m, wb.n, wb.k, wb.rate_x2, wb.codebook, 0, 0, 1.0, stream,
                                ),
                                "wo_b_exl3_prequant",
                            )?;
                        } else if m <= 64 && lora_wob.is_none() {
                            cuda_check(
                                naizi_exl3_grouped_wo_a_to_wob_prehad_ex(
                                    s.d_attn_out as *const c_void, lw.wo_a_trellis_ptrs, lw.wo_a_suh_ptrs, lw.wo_a_svh_ptrs,
                                    wb.suh, s.d_wo_mid as *mut c_void, s.d_a_had, s.d_splitk,
                                    m, g_local, sl0.k, sl0.n, sl0.rate_x2, sl0.codebook, stream,
                                ),
                                "wo_a_to_wob_prehad_exl3",
                            )?;
                            cuda_check(
                                naizi_exl3_linear_prehad_ex(
                                    s.d_wo_mid as *const c_void, wb.trellis, wb.svh,
                                    s.d_attn_partial as *mut c_void, s.d_splitk,
                                    m, wb.n, wb.k, wb.rate_x2, wb.codebook, 0, 0, 1.0, stream,
                                ),
                                "wo_b_prehad_exl3",
                            )?;
                        } else {
                            cuda_check(
                                naizi_exl3_grouped_wo_a_bf16_ex(
                                    s.d_attn_out as *const c_void, lw.wo_a_trellis_ptrs, lw.wo_a_suh_ptrs, lw.wo_a_svh_ptrs,
                                    s.d_wo_mid as *mut c_void, s.d_a_had, s.d_splitk,
                                    m, g_local, sl0.k, sl0.n, sl0.rate_x2, sl0.codebook, stream,
                                ),
                                "wo_a_exl3",
                            )?;
                            cuda_check(
                                naizi_exl3_linear_bf16_ex(
                                    s.d_wo_mid as *const c_void, wb.trellis, wb.suh, wb.svh,
                                    s.d_attn_partial as *mut c_void, s.d_a_had, s.d_splitk,
                                    m, wb.n, wb.k, wb.rate_x2, wb.codebook, 0, 0, 1.0, stream,
                                ),
                                "wo_b_exl3",
                            )?;
                        }
                    } else if let WoBWeight::NativeFp8(wob) = lw.wo_b {
                        cuda_check(
                            naizi_exl3_grouped_wo_a_bf16_ex(
                                s.d_attn_out as *const c_void, lw.wo_a_trellis_ptrs, lw.wo_a_suh_ptrs, lw.wo_a_svh_ptrs,
                                s.d_wo_mid as *mut c_void, s.d_a_had, s.d_splitk,
                                m, g_local, sl0.k, sl0.n, sl0.rate_x2, sl0.codebook, stream,
                            ),
                            "wo_a_exl3_fp8b",
                        )?;
                        cuda_check(
                            naizi_mxfp8_linear_bf16_ex(
                                s.d_wo_mid as *const c_void, wob.w, wob.s,
                                s.d_attn_partial as *mut c_void, m, wob.n, wob.k, 0, 0, stream,
                            ),
                            "wo_b_native_fp8",
                        )?;
                    }
                }
                if let Some(lt) = lora_wob {
                    cuda_check(
                        naizi_lora_add_sm121(
                            s.d_wo_mid as *const c_void,
                            lt.a_tp as *const c_void,
                            lt.b_t as *const c_void,
                            s.d_lora_rows,
                            s.d_lora_part,
                            s.d_attn_partial as *mut c_void,
                            m, lt.k_local, lt.rank_r, lt.n_out, 0, stream,
                        ),
                        "wo_b_lora",
                    )?;
                }
                prof_mark!(prof, stream, p_wo_ab);

            //FUSED Dual-Rail RoCE ReduceScatter/AllReduce + mHC Post-Combine (+ NEXT FFN mHC Pre-RMSNorm!)
            if let Some(r) = rdma {
                if rs_active {
                    let hu = tc.hidden_size;
                    if let Some(zc_base) = s.d_sub_out_zc_off {
                        let zc_peer_off = zc_base + (peer_start * hu * 2) as u64;
                        r.finish_reduce_scatter_mhc_post_and_next_pre_zerocopy(
                            zc_peer_off, 0,
                            s.d_attn_partial.add(my_start * hu) as *const c_void,
                            h4_cur as *const c_void, s.d_post_mix, s.d_comb_mix,
                            h4_nxt as *mut c_void,
                            lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base,
                            s.d_pre_mix, s.d_post_mix, s.d_comb_mix,
                            s.d_attn_pre, lw.ffn_norm as *const c_void,
                            s.d_x_norm.add(my_start * hu) as *mut c_void,
                            m_half, h, tc.rms_norm_eps, tc.hc_eps, tc.hc_sinkhorn_iters as i32, stream,
                        )?;
                    } else {
                        r.reduce_scatter_mhc_post_and_next_pre(
                            s.d_attn_partial.add(peer_start * hu) as *const c_void,
                            s.d_attn_partial.add(my_start * hu) as *const c_void,
                            h4_cur as *const c_void, s.d_post_mix, s.d_comb_mix,
                            h4_nxt as *mut c_void,
                            lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base,
                            s.d_pre_mix, s.d_post_mix, s.d_comb_mix,
                            s.d_attn_pre, lw.ffn_norm as *const c_void,
                            s.d_x_norm.add(my_start * hu) as *mut c_void,
                            m_half, h, tc.rms_norm_eps, tc.hc_eps, tc.hc_sinkhorn_iters as i32, stream,
                        )?;
                    }
                    ffn_pre_done = true;
                } else if lagged_mhc {
                    if aux_pending {
                        cuda_check(cudaStreamWaitEvent(stream, aux_done_ev, 0), "wait aux before attn post")?;
                        aux_pending = false;
                    }
                    if self.l2_prefetch {
                        // Shadow L2 prefetch Router gate_w + Shared Expert W1/W3 during Attn RDMA flight!
                        let rtr_bytes = (tc.n_routed_experts * tc.hidden_size * 2) as usize;
                        let lin_ptr_bytes = |lin: LinearWeight| -> (*const c_void, usize) {
                            match lin {
                                LinearWeight::MxFp8(f) => (f.w as *const c_void, (f.n as usize) * (f.k as usize)),
                                LinearWeight::Exl3(e) => (e.trellis as *const c_void, ((e.n as usize) * (e.k as usize) * (e.rate_x2 as usize)) / 16),
                            }
                        };
                        let (sh1_ptr, sh1_bytes) = lin_ptr_bytes(lw.shared_w1);
                        let (sh3_ptr, sh3_bytes) = lin_ptr_bytes(lw.shared_w3);
                        cuda_check(cudaEventRecord(aux_start_ev, stream), "rec aux_start pf_ffn")?;
                        cuda_check(cudaStreamWaitEvent(aux_stream, aux_start_ev, 0), "wait aux_start pf_ffn")?;
                        cuda_check(
                            naizi_l2_prefetch_3ptrs(
                                lw.gate_w_bf16 as *const c_void, rtr_bytes,
                                sh1_ptr, sh1_bytes,
                                sh3_ptr, sh3_bytes,
                                aux_stream,
                            ),
                            "l2_prefetch_ffn",
                        )?;
                    }
                    r.allreduce_mhc_post_and_pre_norm_small(
                        s.d_attn_partial as *const c_void, false,
                        h4_cur as *const c_void, s.d_post_mix, s.d_comb_mix,
                        s.d_attn_pre, lw.ffn_norm as *const c_void,
                        h4_nxt as *mut c_void, s.d_x_norm as *mut c_void,
                        m, h, tc.rms_norm_eps, stream,
                    )?;
                    ffn_pre_done = true;
                } else if single_stream_fuse_small {
                    r.allreduce_mhc_post_and_pre_norm_small(
                        s.d_attn_partial as *const c_void, false,
                        h4_cur as *const c_void, s.d_post_mix, s.d_comb_mix,
                        s.d_attn_pre, lw.ffn_norm as *const c_void,
                        h4_nxt as *mut c_void, s.d_x_norm as *mut c_void,
                        m, h, tc.rms_norm_eps, stream,
                    )?;
                    ffn_pre_done = true;
                } else if m >= 32 {
                    r.allreduce_mhc_post_and_next_pre(
                        s.d_attn_partial as *const c_void, false,
                        h4_cur as *const c_void, s.d_post_mix, s.d_comb_mix,
                        h4_nxt as *mut c_void,
                        lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base,
                        s.d_pre_mix, s.d_post_mix, s.d_comb_mix,
                        s.d_attn_pre, lw.ffn_norm as *const c_void, s.d_x_norm as *mut c_void,
                        m, h, tc.rms_norm_eps, tc.hc_eps, tc.hc_sinkhorn_iters as i32, stream,
                    )?;
                    ffn_pre_done = true;
                } else {
                    r.allreduce_mhc_post(
                        s.d_attn_partial as *const c_void, false,
                        h4_cur as *const c_void, s.d_post_mix, s.d_comb_mix,
                        h4_nxt as *mut c_void, s.d_sub_out as *mut c_void, m, h, stream,
                    )?;
                }
            } else {
                cuda_check(
                    naizi_mhc_post_combine_bf16(
                        h4_cur as *const c_void, s.d_attn_partial as *const c_void,
                        s.d_post_mix, s.d_comb_mix, h4_nxt as *mut c_void, m, h, stream,
                    ),
                    "mhc_attn_post",
                )?;
            }
            }
            prof_mark!(prof, stream, p_rdma_attn);
            std::mem::swap(&mut h4_cur, &mut h4_nxt);

            if lagged_mhc && ffn_pre_done {
                //Launch FFN mHC Sinkhorn-20 on aux_stream concurrently with Router + Shared + Routed MoE!
                cuda_check(cudaEventRecord(aux_start_ev, stream), "rec aux_start ffn")?;
                cuda_check(cudaStreamWaitEvent(aux_stream, aux_start_ev, 0), "wait aux_start ffn")?;
                cuda_check(
                    naizi_mhc_sinkhorn20_bf16(
                        cublas, h4_cur as *const c_void, lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base,
                        s.d_mhc_mix_25, s.d_pre_mix, s.d_post_mix, s.d_comb_mix,
                        m, h, tc.rms_norm_eps, tc.hc_eps, tc.hc_sinkhorn_iters as i32, aux_stream,
                    ),
                    "mhc_ffn_sinkhorn_aux",
                )?;
                cuda_check(cudaEventRecord(aux_done_ev, aux_stream), "rec aux_done ffn")?;
                aux_pending = true;
            } else if single_stream_fuse_small && ffn_pre_done {
                cuda_check(
                    naizi_mhc_sinkhorn20_bf16(
                        cublas, h4_cur as *const c_void, lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base,
                        s.d_mhc_mix_25, s.d_pre_mix, s.d_post_mix, s.d_comb_mix,
                        m, h, tc.rms_norm_eps, tc.hc_eps, tc.hc_sinkhorn_iters as i32, stream,
                    ),
                    "mhc_ffn_sinkhorn_main",
                )?;
                prof_mark!(prof, stream, p_mhc_pre);
            }
        self.aux_pending = aux_pending;
        self.h4_cur = h4_cur;
        self.h4_nxt = h4_nxt;
        Ok(ffn_pre_done)
    }

    unsafe fn emit_indexer_overlap_aux(
        w: &FullModelGpuWeights,
        s: &GpuScratch,
        cublas: CublasHandle,
        tc: &naizi_core::TextConfig,
        idx_w: &crate::loader::IndexerGpuWeights,
        stream: CudaStream,
        aux_start_ev: CudaEvent,
        aux_stream: CudaStream,
        aux_done_ev: CudaEvent,
        m: i32,
        h: i32,
        lid: usize,
        kv_src_idx: i32,
        score_stride: usize,
        ratio: i32,
        rope_dim: i32,
    ) -> Result<()> {
        match idx_w.wq_b {
            LinearWeight::MxFp8(iwqb) => {
                cuda_check(
                    naizi_mxfp8_linear_bf16_ex(
                        s.d_qr as *const c_void, iwqb.w, iwqb.s,
                        s.d_iq as *mut c_void, m, iwqb.n, iwqb.k, 0, 0, stream,
                    ),
                    "idx.wq_b_overlap",
                )?;
            }
            LinearWeight::Exl3(iwqb) => {
                cuda_check(
                    naizi_exl3_linear_bf16_ex(
                        s.d_qr as *const c_void, iwqb.trellis, iwqb.suh, iwqb.svh,
                        s.d_iq as *mut c_void, s.d_a_had, s.d_splitk,
                        m, iwqb.n, iwqb.k, iwqb.rate_x2, iwqb.codebook, 0, 0, 1.0, stream,
                    ),
                    "idx.wq_b_overlap_exl3",
                )?;
            }
        }
        cuda_check(
            naizi_apply_rope_yarn_bf16(
                s.d_iq as *mut c_void, s.d_positions, w.inv_freqs_comp, m,
                tc.index_n_heads as i32, tc.index_head_dim as i32, rope_dim, 0, stream,
            ),
            "idx.rope_q_overlap",
        )?;
        cuda_check(
            naizi_bf16_linear(
                cublas,
                s.d_x_norm as *const c_void, idx_w.weights_proj as *const c_void,
                s.d_iw as *mut c_void, m, tc.index_n_heads as i32, h, 0, stream,
            ),
            "idx.weights_proj_overlap",
        )?;
        let cand_ok = (m as usize) <= CAND_MASK_MAX_ROWS;
        let is_cand_src = if cand_ok && lid == tc.candidate_source_layer_id { 1 } else { 0 };
        let use_cand_mask = if cand_ok && lid > tc.candidate_source_layer_id { 1 } else { 0 };
        let cm_ptr = if cand_ok { s.d_cand_mask } else { std::ptr::null_mut() };
        cuda_check(cudaEventRecord(aux_start_ev, stream), "rec aux_start idx")?;
        cuda_check(cudaStreamWaitEvent(aux_stream, aux_start_ev, 0), "wait aux_start idx")?;
        cuda_check(
            naizi_csa2_indexer_topk_bf16(
                s.d_iq as *const c_void, s.d_iw as *const c_void,
                s.d_kv_page_table, s.pool_ik_q, s.pool_ik_sf,
                s.d_slot_ids, s.d_positions, s.d_idx_scores, s.d_topk_kv, cm_ptr,
                m, kv_src_idx, s.max_comp_len as i32, s.max_pages as i32, score_stride as i32,
                ratio, tc.index_topk as i32,
                is_cand_src, use_cand_mask, tc.candidate_topk_blocks as i32, tc.candidate_block_size as i32,
                aux_stream,
            ),
            "csa2_indexer_topk_aux",
        )?;
        cuda_check(cudaEventRecord(aux_done_ev, aux_stream), "rec aux_done idx")?;
        Ok(())
    }

    unsafe fn emit_csa2_sp2_attn(
        w: &FullModelGpuWeights,
        s: &GpuScratch,
        cublas: CublasHandle,
        tc: &naizi_core::TextConfig,
        lw: &LayerGpuWeights,
        local_lid: usize,
        kv_src_idx: i32,
        freqs: *const f32,
        h: i32,
        g_local: i32,
        local_num_layers: usize,
        m: i32,
        m_half: i32,
        my_start: usize,
        swa_min_layer: i32,
        h4_cur: *mut u16,
        h4_nxt: *mut u16,
        stream: CudaStream,
        prof: &mut ForwardProfiler,
    ) -> Result<()> {
        let sp2 = lw.sp2_peer.as_ref().ok_or_else(|| anyhow!("Missing SP2 peer attention weights"))?;
        let (LinearWeight::Exl3(wqb_my), WoBWeight::Exl3(wob_my), WoBWeight::Exl3(wob_peer)) =
            (lw.wq_b, lw.wo_b, sp2.wo_b)
        else {
            return Err(anyhow!("SP2 peer requires EXL3 wq_b and wo_b"));
        };
        let sl0_my = &lw.wo_a_slices[0];
        let sl0_peer = &sp2.wo_a_slices[0];
        let hu = tc.hidden_size;
        let swa_w = tc.sliding_window;
        let qr_my = s.d_qr.add(my_start * tc.q_lora_rank);
        let kv_my = s.d_kv_win.add(my_start * tc.head_dim);
        let sids_my = s.d_slot_ids.add(my_start);
        let pos_my = s.d_positions.add(my_start);

        if w.rank == 1 {
            cuda_check(
                naizi_kv_win_commit_bf16(
                    s.d_sp4_swa_tails as *const c_void,
                    s.d_slot_ids.add(my_start - swa_w),
                    s.d_positions.add(my_start - swa_w),
                    s.win_ring as *mut c_void,
                    swa_w as i32, local_lid as i32, local_num_layers as i32, stream,
                ),
                "kv_win_commit_sp2_pre",
            )?;
        }

        // Panel 0: local 32 heads -> d_attn_partial[0..m_half)
        cuda_check(
            naizi_exl3_linear_bf16_ex(
                qr_my as *const c_void, wqb_my.trellis, wqb_my.suh, wqb_my.svh,
                s.d_q as *mut c_void, s.d_a_had, s.d_splitk,
                m_half, wqb_my.n, wqb_my.k, wqb_my.rate_x2, wqb_my.codebook, 0, 0, 1.0, stream,
            ),
            "sp2_p0_wqb",
        )?;
        cuda_check(
            naizi_csa2_flash_attn_tp2_exl3_woa_mxfp8(
                s.d_q as *const c_void, kv_my as *const c_void, s.win_ring as *const c_void,
                std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(),
                lw.attn_sink, sids_my, pos_my, freqs,
                lw.wo_a_suh_ptrs, s.d_attn_out as *mut c_void,
                m_half, local_lid as i32, local_num_layers as i32,
                kv_src_idx, s.max_comp_len as i32, s.max_pages as i32, 0, tc.index_topk as i32,
                tc.sliding_window as i32, swa_min_layer, 3, stream,
            ),
            "sp2_p0_flash_attn",
        )?;
        cuda_check(
            naizi_exl3_blackwell_grouped_wo_a_prequant_mxfp8(
                s.d_attn_out as *const c_void, lw.wo_a_trellis_ptrs, lw.wo_a_svh_ptrs,
                s.d_wo_mid as *mut c_void, m_half, g_local, sl0_my.k, sl0_my.n, sl0_my.rate_x2, sl0_my.codebook, stream,
            ),
            "sp2_p0_woa",
        )?;
        cuda_check(
            naizi_exl3_linear_bf16_ex(
                s.d_wo_mid as *const c_void, wob_my.trellis, wob_my.suh, wob_my.svh,
                s.d_attn_partial as *mut c_void, s.d_a_had, s.d_splitk,
                m_half, wob_my.n, wob_my.k, wob_my.rate_x2, wob_my.codebook, 0, 0, 1.0, stream,
            ),
            "sp2_p0_wob",
        )?;

        // Panel 1: peer 32 heads -> d_sub_out[0..m_half), then sum into d_attn_partial
        cuda_check(
            naizi_exl3_linear_bf16_ex(
                qr_my as *const c_void, sp2.wq_b.trellis, sp2.wq_b.suh, sp2.wq_b.svh,
                s.d_q as *mut c_void, s.d_a_had, s.d_splitk,
                m_half, sp2.wq_b.n, sp2.wq_b.k, sp2.wq_b.rate_x2, sp2.wq_b.codebook, 0, 0, 1.0, stream,
            ),
            "sp2_p1_wqb",
        )?;
        cuda_check(
            naizi_csa2_flash_attn_tp2_exl3_woa_mxfp8(
                s.d_q as *const c_void, kv_my as *const c_void, s.win_ring as *const c_void,
                std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(),
                sp2.attn_sink, sids_my, pos_my, freqs,
                sp2.wo_a_suh_ptrs, s.d_attn_out as *mut c_void,
                m_half, local_lid as i32, local_num_layers as i32,
                kv_src_idx, s.max_comp_len as i32, s.max_pages as i32, 0, tc.index_topk as i32,
                tc.sliding_window as i32, swa_min_layer, 3, stream,
            ),
            "sp2_p1_flash_attn",
        )?;
        cuda_check(
            naizi_exl3_blackwell_grouped_wo_a_prequant_mxfp8(
                s.d_attn_out as *const c_void, sp2.wo_a_trellis_ptrs, sp2.wo_a_svh_ptrs,
                s.d_wo_mid as *mut c_void, m_half, g_local, sl0_peer.k, sl0_peer.n, sl0_peer.rate_x2, sl0_peer.codebook, stream,
            ),
            "sp2_p1_woa",
        )?;
        cuda_check(
            naizi_exl3_linear_bf16_ex(
                s.d_wo_mid as *const c_void, wob_peer.trellis, wob_peer.suh, wob_peer.svh,
                s.d_sub_out as *mut c_void, s.d_a_had, s.d_splitk,
                m_half, wob_peer.n, wob_peer.k, wob_peer.rate_x2, wob_peer.codebook, 0, 0, 1.0, stream,
            ),
            "sp2_p1_wob",
        )?;
        cuda_check(
            naizi_add_bf16_inplace(
                s.d_attn_partial as *mut c_void,
                s.d_sub_out as *const c_void,
                m_half * h,
                stream,
            ),
            "sp2_sum_panels",
        )?;

        let post_tail_src = if w.rank == 0 {
            s.d_sp4_swa_tails.add(swa_w * tc.head_dim) as *const c_void
        } else {
            kv_my.add((m_half as usize - swa_w) * tc.head_dim) as *const c_void
        };
        cuda_check(
            naizi_kv_win_commit_bf16(
                post_tail_src,
                s.d_slot_ids.add(m as usize - swa_w),
                s.d_positions.add(m as usize - swa_w),
                s.win_ring as *mut c_void,
                swa_w as i32, local_lid as i32, local_num_layers as i32, stream,
            ),
            "kv_win_commit_sp2_post",
        )?;
        prof_mark!(prof, stream, p_wo_ab);

        cuda_check(
            naizi_mhc_post_combine_bf16(
                h4_cur as *const c_void,
                s.d_attn_partial as *const c_void,
                s.d_post_mix, s.d_comb_mix,
                h4_nxt as *mut c_void,
                m_half, h, stream,
            ),
            "sp2_local_mhc_post",
        )?;
        cuda_check(
            naizi_mhc_sinkhorn20_pre_rmsnorm_bf16(
                cublas,
                h4_nxt as *const c_void,
                lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base,
                s.d_mhc_mix_25, s.d_pre_mix, s.d_post_mix, s.d_comb_mix,
                s.d_attn_pre, lw.ffn_norm as *const c_void,
                s.d_x_norm.add(my_start * hu) as *mut c_void,
                m_half, h, tc.rms_norm_eps, tc.hc_eps, tc.hc_sinkhorn_iters as i32, stream,
            ),
            "sp2_local_mhc_ffn_pre",
        )?;
        Ok(())
    }
}