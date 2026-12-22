//! 40-Layer DeepSeek-V4.1-Flash Forward Emitter (Blackwell sm_121a EXL3/NVFP4/MXFP8 + SP2 + YOCO + 8Q/CTA Indexer).
//!
//! Structured as a zero-overhead `ForwardCtx` state machine split into 7 cohesive phase emitters:
//! 1. `emit_engram_and_taps` (Engram L1/L14 injection + DSpark taps)
//! 2. `emit_attn_pre_and_yoco_l20` (mHC Pre-RMSNorm + YOCO L20 compaction + CED L25..39 cone decay)
//! 3. `emit_qkv_projections` (SP2 / Split-QKV / Fused-QKV projections + RoPE)
//! 4. `emit_csa2_compressor_and_indexer` (CSA2 compression + 8Q/CTA 1-pass MXFP4 Indexer)
//! 5. `emit_csa2_attn_o_proj_rdma` (Fused CSA2+wo_a + wo_b + Zero-Copy RDMA + mHC Post)
//! 6. `emit_moe_ffn_and_rdma` (Router + Shared Expert + Routed MoE + Zero-Copy RDMA + Next-Attn Fusion)
//! 7. `emit_final_lm_head` (Final RMSNorm + Vocab-Sharded EXL3 LM-Head)

use crate::loader::{
    EngramWkvWeight, FullModelGpuWeights, HeadWeight, LayerExl3GpuWeights, LinearWeight,
    RoutedExpertsWeight, WoBWeight,
};
use crate::scratch::{will_row_shard_prefill, will_sp4_prefill, GpuScratch, HeadMode, CAND_MASK_MAX_ROWS, IDX_SCORES_MAX_FLOATS, MAX_HEAD_ROWS};
use anyhow::{anyhow, Result};
use libc::c_void;
use naizi_core::ModelConfig;
use naizi_fabric::DualRailRdmaAllReduce;
use naizi_ffi::*;
use std::sync::OnceLock;
use std::time::Instant;

static LAGGED_MHC_CFG: OnceLock<bool> = OnceLock::new();
static LAGGED_MHC_MAX_M_CFG: OnceLock<i32> = OnceLock::new();
static SPLIT_QKV_CFG: OnceLock<bool> = OnceLock::new();
static FUSE_MHC_SMALL_CFG: OnceLock<bool> = OnceLock::new();
static PROF_ENV_ENABLED: OnceLock<bool> = OnceLock::new();
static L2_PREFETCH_CFG: OnceLock<bool> = OnceLock::new();
static HEAD_CERT2_CFG: OnceLock<bool> = OnceLock::new();

struct ForwardProfiler {
    on: bool,
    p_engram: f64,
    p_mhc_pre: f64,
    p_attn_lin: f64,
    p_swa_ag: f64,
    p_wo_ab: f64,
    p_csa_idx: f64,
    p_csa_attn: f64,
    p_rdma_attn: f64,
    p_rtr_sh: f64,
    p_moe: f64,
    p_rdma_ffn: f64,
    p_ag4_fin: f64,
    p_g0: f64,
    p_sig0: f64,
    p_g1: f64,
    p_rs_wait: f64,
    p_swa_layers: [f64; 20],
    p_t: Instant,
}

impl ForwardProfiler {
    fn new(on: bool) -> Self {
        Self {
            on,
            p_engram: 0.0,
            p_mhc_pre: 0.0,
            p_attn_lin: 0.0,
            p_swa_ag: 0.0,
            p_wo_ab: 0.0,
            p_csa_idx: 0.0,
            p_csa_attn: 0.0,
            p_rdma_attn: 0.0,
            p_rtr_sh: 0.0,
            p_moe: 0.0,
            p_rdma_ffn: 0.0,
            p_ag4_fin: 0.0,
            p_g0: 0.0,
            p_sig0: 0.0,
            p_g1: 0.0,
            p_rs_wait: 0.0,
            p_swa_layers: [0.0; 20],
            p_t: Instant::now(),
        }
    }

    fn report(&self, m_in: i32, m: i32) {
        if !self.on {
            return;
        }
        let attn_lin = self.p_attn_lin + self.p_swa_ag + self.p_wo_ab;
        let rdma_ffn = self.p_rdma_ffn + self.p_ag4_fin + self.p_g0 + self.p_sig0 + self.p_g1 + self.p_rs_wait;
        let tot = self.p_engram + self.p_mhc_pre + attn_lin + self.p_csa_idx
            + self.p_csa_attn + self.p_rdma_attn + self.p_rtr_sh + self.p_moe + rdma_ffn;
        eprintln!(
            "[40L-PROF M={}->{}] TOT={:.1}ms ({:.1} tok/s) | moe={:.1} | post_f={:.1}(ag4={:.1},g0={:.1},sig={:.1},g1={:.1},rsw={:.1},mhc={:.1}) | attn={:.1}(qkv={:.1},swa={:.1},wo={:.1}) | csa={:.1} | idx={:.1} | post_a={:.1} | rtr+sh={:.1} | eng={:.1}",
            m_in, m, tot, (m_in as f64) * 1000.0 / tot.max(1e-6),
            self.p_moe, rdma_ffn, self.p_ag4_fin, self.p_g0, self.p_sig0, self.p_g1, self.p_rs_wait, self.p_rdma_ffn,
            attn_lin, self.p_attn_lin, self.p_swa_ag, self.p_wo_ab,
            self.p_csa_attn, self.p_csa_idx, self.p_rdma_attn, self.p_rtr_sh, self.p_engram
        );
    }

    fn report_yoco_skip(&self, m: i32) {
        if !self.on {
            return;
        }
        let attn_lin = self.p_attn_lin + self.p_swa_ag + self.p_wo_ab;
        let rdma_ffn = self.p_rdma_ffn + self.p_ag4_fin + self.p_g0 + self.p_sig0 + self.p_g1 + self.p_rs_wait;
        let tot = self.p_engram + self.p_mhc_pre + attn_lin + self.p_csa_idx
            + self.p_csa_attn + self.p_rdma_attn + self.p_rtr_sh + self.p_moe + rdma_ffn;
        eprintln!(
            "[40L-PROF M={} YOCO-SKIP] TOT={:.1}ms ({:.1} tok/s) | moe={:.1} | post_f={:.1}(ag4={:.1},g0={:.1},sig={:.1},g1={:.1},rsw={:.1},mhc={:.1}) | attn={:.1}(qkv={:.1},swa={:.1},wo={:.1}) | csa={:.1} | idx={:.1} | post_a={:.1} | rtr+sh={:.1} | eng={:.1}",
            m, tot, (m as f64) * 1000.0 / tot.max(1e-6),
            self.p_moe, rdma_ffn, self.p_ag4_fin, self.p_g0, self.p_sig0, self.p_g1, self.p_rs_wait, self.p_rdma_ffn,
            attn_lin, self.p_attn_lin, self.p_swa_ag, self.p_wo_ab,
            self.p_csa_attn, self.p_csa_idx, self.p_rdma_attn, self.p_rtr_sh, self.p_engram
        );
        if self.p_swa_ag > 50.0 {
            eprint!("[SWA-PER-L]");
            for (i, v) in self.p_swa_layers.iter().enumerate() {
                eprint!(" L{}={:.1}", i, v);
            }
            eprintln!();
        }
    }
}

macro_rules! prof_mark {
    ($prof:expr, $stream:expr, $field:ident) => {
        if $prof.on {
            cuda_check(cudaStreamSynchronize($stream), "prof sync")?;
            $prof.$field += $prof.p_t.elapsed().as_secs_f64() * 1000.0;
            $prof.p_t = Instant::now();
        }
    };
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum YocoStep {
    Continue { yoco_l20_kv_done: bool },
    EarlyExit,
}

struct ForwardCtx<'a> {
    w: &'a FullModelGpuWeights,
    s: &'a GpuScratch,
    rdma: Option<&'a DualRailRdmaAllReduce>,
    cfg: &'a ModelConfig,
    cublas: CublasHandle,
    stream: CudaStream,
    aux_stream: CudaStream,
    aux_start_ev: CudaEvent,
    aux_done_ev: CudaEvent,
    h: i32,
    h_local: i32,
    g_local: i32,
    sh_inter_local: i32,
    head_dim: i32,
    rope_dim: i32,
    has_dspark: bool,
    local_num_layers: usize,
    bw_mode: i32,
    m: i32,
    m_half: i32,
    m_q: i32,
    my_start: usize,
    peer_start: usize,
    rs_active: bool,
    sp4_active: bool,
    rs_half_staged: bool,
    single_slot: bool,
    strict_det: bool,
    is_prefill_mode: bool,
    max_batch_pos: i32,
    yoco_keep: i32,
    yoco_swa_min_pos: i32,
    lagged_mhc: bool,
    single_stream_fuse_small: bool,
    split_qkv_decode: bool,
    l2_prefetch: bool,
    head_cert2: bool,
    aux_pending: bool,
    attn_pre_done: bool,
    sp4_x_fp8_valid: bool,
    h4_cur: *mut u16,
    h4_nxt: *mut u16,
    prof: ForwardProfiler,
}

impl<'a> ForwardCtx<'a> {
    /// Phase 1: Engram L1/L14 residual injection & DSpark multi-layer hidden taps.
    ///
    /// # Safety
    /// Caller guarantees all device pointers inside `self.w` and `self.s` are valid for `self.m` rows
    /// on the active CUDA device and synchronized with `self.stream`.
    #[inline]
    unsafe fn emit_engram_and_taps(
        &mut self,
        lw: &LayerExl3GpuWeights,
        lid: usize,
        use_engram: bool,
    ) -> Result<()> {
        let (w, s, rdma, cfg, cublas, stream) = (self.w, self.s, self.rdma, self.cfg, self.cublas, self.stream);
        let tc = &cfg.text_config;
        let (h, m, m_half, m_q, my_start, rs_active, sp4_active, rs_half_staged, has_dspark) = (
            self.h, self.m, self.m_half, self.m_q, self.my_start,
            self.rs_active, self.sp4_active, self.rs_half_staged, self.has_dspark,
        );
        let h4_cur = self.h4_cur;
        let prof = &mut self.prof;
            //0. + Replicated Full-K 6144 Native Block-32 FP8 Engram (layers 1 & 14, 2x/4x Row-Sharded in Prefill!)
            if use_engram {
                if let (Some(e_idx), Some(eng_w)) = (cfg.engram_idx(lid), &lw.engram) {
                    let eng_k_full = 6144i32;
                    let eng_m = if sp4_active { m_q } else if rs_active { m_half } else { m };
                    let eng_in_ptr = if (rs_active || sp4_active) && !rs_half_staged {
                        s.d_engram_in[e_idx].add(my_start * (eng_k_full as usize)) as *const c_void
                    } else {
                        s.d_engram_in[e_idx] as *const c_void
                    };
                    let mut eng_split_tp2 = false;
                    let mut eng_split_tp4 = false;
                    match eng_w.wkv {
                        EngramWkvWeight::Bf16(w_ptr) => {
                            cuda_check(
                                mz_bf16_linear(
                                    cublas, eng_in_ptr, w_ptr as *const c_void,
                                    s.d_engram_kv as *mut c_void, eng_m, 25600, eng_k_full, 0, stream,
                                ),
                                "engram wkv bf16",
                            )?;
                        }
                        EngramWkvWeight::Fp8 { w: w_ptr, s: s_ptr } => {
                            //Native Blackwell MXFP8 cuBLASLt (250 TFLOPS!) for Prefill M > 192 (keep M <= 192 Graph-capture safe!)
                            if eng_m > 192 {
                                cuda_check(
                                    dgx_fp8_block32_mxfp8_linear_bf16(
                                        eng_in_ptr, w_ptr, s_ptr,
                                        s.d_engram_kv as *mut c_void,
                                        eng_m, 25600, eng_k_full, stream,
                                    ),
                                    "engram wkv mxfp8",
                                )?;
                            } else if !rs_active && eng_m <= 192 && w.world_size == 4 && rdma.is_some() {
                                //TP4 Quarter-N Split Decode Engram WKV (150 MiB -> 37.5 MiB/node, M<=192, -1.3 ms/step, 100% bit-exact!)
                                let r = rdma.ok_or_else(|| anyhow!("RDMA fabric required"))?;
                                let n_q = 6400usize;
                                let k_u = eng_k_full as usize;
                                let w_sub = w_ptr.add(w.rank * n_q * k_u);
                                let s_sub = s_ptr.add(w.rank * (n_q >> 5) * (k_u >> 5));
                                let chunk_elems = (eng_m as usize) * n_q;
                                let my_out = s.d_engram_kv.add(w.rank * chunk_elems);
                                cuda_check(
                                    dgx_mxfp8_linear_bf16_ex(
                                        eng_in_ptr, w_sub, s_sub,
                                        my_out as *mut c_void,
                                        eng_m, n_q as i32, eng_k_full, 0, 0, stream,
                                    ),
                                    "engram wkv mxfp8 tp4 split",
                                )?;
                                r.allgather_bf16_4rank(
                                    my_out as *const c_void,
                                    s.d_engram_kv as *mut c_void,
                                    chunk_elems as u32,
                                    stream,
                                )?;
                                eng_split_tp4 = true;
                            } else if !rs_active && eng_m <= 128 && w.world_size == 2 && rdma.is_some() {
                                //TP2 Half-N Split Decode Engram WKV (150 MiB -> 75 MiB/node, -0.60 ms/step, 100% bit-exact!)
                                let r = rdma.ok_or_else(|| anyhow!("RDMA fabric required"))?;
                                let n_half = 12800usize;
                                let k_u = eng_k_full as usize;
                                let w_sub = w_ptr.add(w.rank * n_half * k_u);
                                let s_sub = s_ptr.add(w.rank * (n_half >> 5) * (k_u >> 5));
                                let chunk_elems = (eng_m as usize) * n_half;
                                let my_out = s.d_engram_kv.add(w.rank * chunk_elems);
                                let peer_out = s.d_engram_kv.add((1 - w.rank) * chunk_elems);
                                let fp8_tmp = if eng_m > 32 { s.d_splitk as *mut c_void } else { std::ptr::null_mut() };
                                cuda_check(
                                    mz_fp8_linear_bf16(
                                        cublas, eng_in_ptr, w_sub, s_sub,
                                        my_out as *mut c_void, fp8_tmp,
                                        eng_m, n_half as i32, eng_k_full, 0, 0, stream,
                                    ),
                                    "engram wkv fp8 split",
                                )?;
                                r.allgather_bf16(
                                    my_out as *const c_void,
                                    peer_out as *mut c_void,
                                    chunk_elems as u32,
                                    stream,
                                )?;
                                eng_split_tp2 = true;
                            } else if w.world_size == 4 {
                                cuda_check(
                                    dgx_mxfp8_linear_bf16_ex(
                                        eng_in_ptr, w_ptr, s_ptr,
                                        s.d_engram_kv as *mut c_void,
                                        eng_m, 25600, eng_k_full, 0, 0, stream,
                                    ),
                                    "engram wkv mxfp8 tp4",
                                )?;
                            } else {
                                let fp8_tmp = if eng_m > 32 { s.d_splitk as *mut c_void } else { std::ptr::null_mut() };
                                cuda_check(
                                    mz_fp8_linear_bf16(
                                        cublas, eng_in_ptr, w_ptr, s_ptr,
                                        s.d_engram_kv as *mut c_void, fp8_tmp,
                                        eng_m, 25600, eng_k_full, 0, 0, stream,
                                    ),
                                    "engram wkv fp8",
                                )?;
                            }
                        }
                    }
                    if eng_split_tp4 {
                        cuda_check(
                            mz_engram_gate_add_split4_bf16(
                                h4_cur as *mut c_void,
                                s.d_engram_kv as *const c_void,
                                eng_w.q_weight as *const c_void, eng_w.k_weight as *const c_void,
                                eng_m, h, tc.rms_norm_eps, stream,
                            ),
                            "engram gate_add split4",
                        )?;
                    } else if eng_split_tp2 {
                        let chunk_elems = (eng_m as usize) * 12800usize;
                        cuda_check(
                            mz_engram_gate_add_split_bf16(
                                h4_cur as *mut c_void,
                                s.d_engram_kv as *const c_void,
                                s.d_engram_kv.add(chunk_elems) as *const c_void,
                                eng_w.q_weight as *const c_void, eng_w.k_weight as *const c_void,
                                eng_m, h, tc.rms_norm_eps, stream,
                            ),
                            "engram gate_add split",
                        )?;
                    } else {
                        cuda_check(
                            mz_engram_gate_add_bf16(
                                h4_cur as *mut c_void, s.d_engram_kv as *const c_void,
                                eng_w.q_weight as *const c_void, eng_w.k_weight as *const c_void,
                                eng_m, h, tc.rms_norm_eps, stream,
                            ),
                            "engram gate_add",
                        )?;
                    }
                    prof_mark!(prof, stream, p_engram);
                }
            }

            //0b. DSpark taps before layers 37, 38, 39 (capped at 1024 rows -> covers packed C=32 prompts!)
            if has_dspark && (37..=39).contains(&lid) && m <= 1024 {
                cuda_check(
                    mz_capture_mhc_mean_tap_bf16(
                        h4_cur as *const c_void, s.d_batch_taps as *mut c_void,
                        m, (lid - 37) as i32, h, stream,
                    ),
                    "capture_mhc_tap",
                )?;
            }
        Ok(())
    }

    /// Phase 2: Attention Pre-RMSNorm + Official DeepSeek YOCO Layer-20 compaction + CED L25..L39 cone decay.
    ///
    /// # Safety
    /// Device buffers in `self.s` and `self.w` must be allocated and owned by the active CUDA context.
    #[inline]
    unsafe fn emit_attn_pre_and_yoco_l20(
        &mut self,
        lw: &LayerExl3GpuWeights,
        lid: usize,
        ratio: i32,
        kv_src_idx: i32,
        is_kv_src: bool,
        is_idx_src: bool,
    ) -> Result<YocoStep> {
        let (w, s, rdma, cfg, cublas, stream, aux_stream, aux_start_ev, aux_done_ev) = (
            self.w, self.s, self.rdma, self.cfg, self.cublas,
            self.stream, self.aux_stream, self.aux_start_ev, self.aux_done_ev,
        );
        let tc = &cfg.text_config;
        let (h, head_dim, m_half, m_q, my_start, peer_start, yoco_keep, lagged_mhc) = (
            self.h, self.head_dim, self.m_half, self.m_q, self.my_start, self.peer_start, self.yoco_keep, self.lagged_mhc,
        );
        let mut m = self.m;
        let mut rs_active = self.rs_active;
        let mut sp4_active = self.sp4_active;
        let mut aux_pending = self.aux_pending;
        let mut attn_pre_done = self.attn_pre_done;
        let mut h4_cur = self.h4_cur;
        let mut h4_nxt = self.h4_nxt;
        let prof = &mut self.prof;
            //1. Attention sub-block with FUSED mHC Sinkhorn-20 + Pre-Collapse RMSNorm (or Lagged Dual-Stream for M<=8!)
            if !attn_pre_done {
                self.sp4_x_fp8_valid = false;
                if lagged_mhc {
                    if aux_pending {
                        cuda_check(cudaStreamWaitEvent(stream, aux_done_ev, 0), "wait aux before attn pre")?;
                    }
                    cuda_check(
                        mz_mhc_pre_collapse_rmsnorm_bf16(
                            h4_cur as *const c_void, s.d_pre_mix, lw.attn_norm as *const c_void,
                            s.d_x_norm as *mut c_void, m, h, tc.rms_norm_eps, stream,
                        ),
                        "mhc_attn_pre_only",
                    )?;
                    cuda_check(cudaEventRecord(aux_start_ev, stream), "rec aux_start attn")?;
                    cuda_check(cudaStreamWaitEvent(aux_stream, aux_start_ev, 0), "wait aux_start attn")?;
                    cuda_check(
                        mz_mhc_sinkhorn20_bf16(
                            cublas, h4_cur as *const c_void, lw.hc_attn_fn, lw.hc_attn_scale, lw.hc_attn_base,
                            s.d_mhc_mix_25, s.d_attn_pre, s.d_post_mix, s.d_comb_mix,
                            m, h, tc.rms_norm_eps, tc.hc_eps, tc.hc_sinkhorn_iters as i32, aux_stream,
                        ),
                        "mhc_attn_sinkhorn_aux",
                    )?;
                    cuda_check(cudaEventRecord(aux_done_ev, aux_stream), "rec aux_done attn")?;
                    aux_pending = true;
                } else {
                    let mhc_m = if sp4_active { m_q } else if rs_active { m_half } else { m };
                    let x_dst = if sp4_active || rs_active { s.d_x_norm.add(my_start * tc.hidden_size) } else { s.d_x_norm };
                    cuda_check(
                        mz_mhc_sinkhorn20_pre_rmsnorm_bf16(
                            cublas, h4_cur as *const c_void, lw.hc_attn_fn, lw.hc_attn_scale, lw.hc_attn_base,
                            s.d_mhc_mix_25, s.d_attn_pre, s.d_post_mix, s.d_comb_mix,
                            s.d_pre_mix, lw.attn_norm as *const c_void, x_dst as *mut c_void,
                            mhc_m, h, tc.rms_norm_eps, tc.hc_eps, tc.hc_sinkhorn_iters as i32, stream,
                        ),
                        "mhc_attn_fused_pre",
                    )?;
                }
                prof_mark!(prof, stream, p_mhc_pre);
            }
            attn_pre_done = false;

            //+ Official DeepSeek YOCO Layer-20 Prefill Compaction (Row-Sharded aware!)
            let mut yoco_l20_kv_done = false;
            if lid == tc.candidate_source_layer_id && is_kv_src && is_idx_src && ratio == 1 && yoco_keep >= 0 && yoco_keep < m {
                let comp = lw.compressor.as_ref().ok_or_else(|| anyhow!("Missing CSA2 compressor weights"))?;
                if sp4_active {
                    let r = rdma.ok_or_else(|| anyhow!("RDMA fabric required"))?;
                    cuda_check(
                        mz_bf16_linear(
                            cublas,
                            s.d_x_norm.add(my_start * tc.hidden_size) as *const c_void,
                            comp.wkv as *const c_void,
                            s.d_ckv.add(my_start * tc.head_dim) as *mut c_void,
                            m_q, head_dim, h, 0, stream,
                        ),
                        "yoco comp.wkv_sp4",
                    )?;
                    r.allgather_bf16_4rank(
                        s.d_ckv.add(my_start * tc.head_dim) as *const c_void,
                        s.d_ckv as *mut c_void,
                        (m_q as usize * tc.head_dim) as u32,
                        stream,
                    )?;
                } else if rs_active {
                    let r = rdma.ok_or_else(|| anyhow!("RDMA fabric required"))?;
                    cuda_check(
                        mz_bf16_linear(
                            cublas,
                            s.d_x_norm.add(my_start * tc.hidden_size) as *const c_void,
                            comp.wkv as *const c_void,
                            s.d_ckv.add(my_start * tc.head_dim) as *mut c_void,
                            m_half, head_dim, h, 0, stream,
                        ),
                        "yoco comp.wkv_rs",
                    )?;
                    r.allgather_bf16(
                        s.d_ckv.add(my_start * tc.head_dim) as *const c_void,
                        s.d_ckv.add(peer_start * tc.head_dim) as *mut c_void,
                        (m_half as usize * tc.head_dim) as u32,
                        stream,
                    )?;
                } else {
                    cuda_check(
                        mz_bf16_linear(cublas, s.d_x_norm as *const c_void, comp.wkv as *const c_void, s.d_ckv as *mut c_void, m, head_dim, h, 0, stream),
                        "yoco comp.wkv",
                    )?;
                }
                let carry_off = (kv_src_idx as usize) * s.max_slots * tc.head_dim;
                cuda_check(
                    mz_csa2_compress_pool_bf16(
                        s.d_ckv as *const c_void, std::ptr::null(), comp.norm as *const c_void,
                        s.d_slot_ids, s.d_positions,
                        s.carry_ckv.add(carry_off) as *mut c_void,
                        s.carry_cgate.add(carry_off) as *mut c_void,
                        std::ptr::null_mut(), std::ptr::null_mut(),
                        s.d_latent as *mut c_void, s.d_emit_cpos,
                        m, kv_src_idx, ratio, tc.rms_norm_eps, stream,
                    ),
                    "yoco csa2_compress_pool",
                )?;
                let idx_w = lw.indexer.as_ref().ok_or_else(|| anyhow!("Missing CSA2 indexer weights"))?;
                cuda_check(
                    mz_bf16_linear(cublas, s.d_latent as *const c_void, idx_w.wk as *const c_void, s.d_ik as *mut c_void, m, tc.index_head_dim as i32, head_dim, 0, stream),
                    "yoco idx.wk",
                )?;
                cuda_check(
                    mz_csa2_ik_norm_rope_fp4_commit_bf16(
                        s.d_ik as *const c_void, idx_w.k_norm as *const c_void,
                        s.d_slot_ids, s.d_emit_cpos, w.inv_freqs_comp,
                        s.d_kv_page_table, s.pool_ik_q, s.pool_ik_sf,
                        m, kv_src_idx, s.max_comp_len as i32, s.max_pages as i32, ratio, tc.rms_norm_eps, stream,
                    ),
                    "yoco ik_fused_commit",
                )?;
                cuda_check(
                    mz_csa2_kv_rope_fp4_commit_bf16(
                        s.d_latent as *const c_void,
                        s.d_slot_ids, s.d_emit_cpos, w.inv_freqs_comp,
                        s.d_kv_page_table, s.pool_ckv_q, s.pool_ckv_sf,
                        m, kv_src_idx, s.max_comp_len as i32, s.max_pages as i32, ratio, stream,
                    ),
                    "yoco kv_fused_commit",
                )?;
                prof_mark!(prof, stream, p_csa_idx);

                if yoco_keep == 0 {
                    prof.report_yoco_skip(m);
                    return Ok(YocoStep::EarlyExit);
                }

                //Compact contiguous tail `[m - yoco_keep .. m)` -> `[0 .. yoco_keep)`
                let off = (m - yoco_keep) as usize;
                let ku = yoco_keep as usize;
                let hu = tc.hidden_size;
                if sp4_active {
                    //Since yoco_keep <= m_q, the entire tail [m - yoco_keep .. m) lives in Rank 3's shard [m_q - ku .. m_q)!
                    //Use s.d_q (512 MiB, free before Phase 3) as 4-rank AllGather staging and copy Rank 3's [3*cnt..4*cnt) slice!
                    let r = rdma.ok_or_else(|| anyhow!("RDMA fabric required"))?;
                    let loc_off = (m_q - yoco_keep) as usize;

                    let h4_elems = ku * 4 * hu;
                    r.allgather_bf16_4rank(
                        h4_cur.add(loc_off * 4 * hu) as *const c_void,
                        s.d_q as *mut c_void,
                        h4_elems as u32,
                        stream,
                    )?;
                    cuda_check(
                        cudaMemcpyAsync(
                            h4_nxt as *mut c_void,
                            s.d_q.add(3 * h4_elems) as *const c_void,
                            h4_elems * 2,
                            CUDA_MEMCPY_DEVICE_TO_DEVICE,
                            stream,
                        ),
                        "yoco sp4 h4",
                    )?;
                    std::mem::swap(&mut h4_cur, &mut h4_nxt);

                    let x_elems = ku * hu;
                    r.allgather_bf16_4rank(
                        s.d_x_norm.add((my_start + loc_off) * hu) as *const c_void,
                        s.d_q as *mut c_void,
                        x_elems as u32,
                        stream,
                    )?;
                    cuda_check(
                        cudaMemcpyAsync(
                            s.d_x_norm as *mut c_void,
                            s.d_q.add(3 * x_elems) as *const c_void,
                            x_elems * 2,
                            CUDA_MEMCPY_DEVICE_TO_DEVICE,
                            stream,
                        ),
                        "yoco sp4 x",
                    )?;

                    let bcast_f32_tail_sp4 = |buf: *mut f32, cols: usize| -> Result<()> {
                        let cnt_bf16 = ku * cols * 2;
                        r.allgather_bf16_4rank(
                            buf.add(loc_off * cols) as *const c_void,
                            s.d_q as *mut c_void,
                            cnt_bf16 as u32,
                            stream,
                        )?;
                        cuda_check(
                            cudaMemcpyAsync(
                                buf as *mut c_void,
                                s.d_q.add(3 * cnt_bf16) as *const c_void,
                                ku * cols * 4,
                                CUDA_MEMCPY_DEVICE_TO_DEVICE,
                                stream,
                            ),
                            "yoco sp4 f32",
                        )?;
                        Ok(())
                    };
                    bcast_f32_tail_sp4(s.d_post_mix, 4)?;
                    bcast_f32_tail_sp4(s.d_attn_pre, 4)?;
                    bcast_f32_tail_sp4(s.d_comb_mix, 16)?;
                    sp4_active = false;
                } else if rs_active {
                    //Since yoco_keep <= m_half, the entire tail [m - yoco_keep .. m) lives in Rank 1's shard [m_half - ku .. m_half)!
                    let r = rdma.ok_or_else(|| anyhow!("RDMA fabric required"))?;
                    let loc_off = (m_half - yoco_keep) as usize;
                    let src_h4 = h4_cur.add(loc_off * 4 * hu);
                    if w.rank == 0 {
                        r.allgather_bf16(src_h4 as *const c_void, h4_nxt as *mut c_void, (ku * 4 * hu) as u32, stream)?;
                    } else {
                        r.allgather_bf16(src_h4 as *const c_void, s.d_sub_out as *mut c_void, (ku * 4 * hu) as u32, stream)?;
                        cuda_check(cudaMemcpyAsync(h4_nxt as *mut c_void, src_h4 as *const c_void, ku * 4 * hu * 2, CUDA_MEMCPY_DEVICE_TO_DEVICE, stream), "yoco rs h4")?;
                    }
                    std::mem::swap(&mut h4_cur, &mut h4_nxt);

                    let src_x = s.d_x_norm.add((my_start + loc_off) * hu);
                    if w.rank == 0 {
                        r.allgather_bf16(src_x as *const c_void, s.d_sub_out as *mut c_void, (ku * hu) as u32, stream)?;
                        cuda_check(cudaMemcpyAsync(s.d_x_norm as *mut c_void, s.d_sub_out as *const c_void, ku * hu * 2, CUDA_MEMCPY_DEVICE_TO_DEVICE, stream), "yoco rs x0")?;
                    } else {
                        r.allgather_bf16(src_x as *const c_void, s.d_sub_out as *mut c_void, (ku * hu) as u32, stream)?;
                        cuda_check(cudaMemcpyAsync(s.d_sub_out as *mut c_void, src_x as *const c_void, ku * hu * 2, CUDA_MEMCPY_DEVICE_TO_DEVICE, stream), "yoco rs x1a")?;
                        cuda_check(cudaMemcpyAsync(s.d_x_norm as *mut c_void, s.d_sub_out as *const c_void, ku * hu * 2, CUDA_MEMCPY_DEVICE_TO_DEVICE, stream), "yoco rs x1b")?;
                    }

                    let bcast_f32_tail = |buf: *mut f32, cols: usize| -> Result<()> {
                        let cnt = ku * cols;
                        let src = buf.add(loc_off * cols);
                        if w.rank == 0 {
                            r.allgather_i32(src as *const i32, s.d_mhc_mix_25 as *mut i32, cnt as u32, stream)?;
                            cuda_check(cudaMemcpyAsync(buf as *mut c_void, s.d_mhc_mix_25 as *const c_void, cnt * 4, CUDA_MEMCPY_DEVICE_TO_DEVICE, stream), "yoco rs f0")?;
                        } else {
                            r.allgather_i32(src as *const i32, s.d_mhc_mix_25 as *mut i32, cnt as u32, stream)?;
                            cuda_check(cudaMemcpyAsync(s.d_mhc_mix_25 as *mut c_void, src as *const c_void, cnt * 4, CUDA_MEMCPY_DEVICE_TO_DEVICE, stream), "yoco rs f1a")?;
                            cuda_check(cudaMemcpyAsync(buf as *mut c_void, s.d_mhc_mix_25 as *const c_void, cnt * 4, CUDA_MEMCPY_DEVICE_TO_DEVICE, stream), "yoco rs f1b")?;
                        }
                        Ok(())
                    };
                    bcast_f32_tail(s.d_post_mix, 4)?;
                    bcast_f32_tail(s.d_attn_pre, 4)?;
                    bcast_f32_tail(s.d_comb_mix, 16)?;
                    rs_active = false;
                } else {
                    cuda_check(cudaMemcpyAsync(h4_nxt as *mut c_void, h4_cur.add(off * 4 * hu) as *const c_void, ku * 4 * hu * 2, CUDA_MEMCPY_DEVICE_TO_DEVICE, stream), "yoco h4")?;
                    std::mem::swap(&mut h4_cur, &mut h4_nxt);
                    cuda_check(cudaMemcpyAsync(s.d_sub_out as *mut c_void, s.d_x_norm.add(off * hu) as *const c_void, ku * hu * 2, CUDA_MEMCPY_DEVICE_TO_DEVICE, stream), "yoco x1")?;
                    cuda_check(cudaMemcpyAsync(s.d_x_norm as *mut c_void, s.d_sub_out as *const c_void, ku * hu * 2, CUDA_MEMCPY_DEVICE_TO_DEVICE, stream), "yoco x2")?;
                    cuda_check(cudaMemcpyAsync(s.d_mhc_mix_25 as *mut c_void, s.d_post_mix.add(off * 4) as *const c_void, ku * 4 * 4, CUDA_MEMCPY_DEVICE_TO_DEVICE, stream), "yoco pm1")?;
                    cuda_check(cudaMemcpyAsync(s.d_post_mix as *mut c_void, s.d_mhc_mix_25 as *const c_void, ku * 4 * 4, CUDA_MEMCPY_DEVICE_TO_DEVICE, stream), "yoco pm2")?;
                    cuda_check(cudaMemcpyAsync(s.d_mhc_mix_25 as *mut c_void, s.d_attn_pre.add(off * 4) as *const c_void, ku * 4 * 4, CUDA_MEMCPY_DEVICE_TO_DEVICE, stream), "yoco ap1")?;
                    cuda_check(cudaMemcpyAsync(s.d_attn_pre as *mut c_void, s.d_mhc_mix_25 as *const c_void, ku * 4 * 4, CUDA_MEMCPY_DEVICE_TO_DEVICE, stream), "yoco ap2")?;
                    cuda_check(cudaMemcpyAsync(s.d_mhc_mix_25 as *mut c_void, s.d_comb_mix.add(off * 16) as *const c_void, ku * 16 * 4, CUDA_MEMCPY_DEVICE_TO_DEVICE, stream), "yoco cm1")?;
                    cuda_check(cudaMemcpyAsync(s.d_comb_mix as *mut c_void, s.d_mhc_mix_25 as *const c_void, ku * 16 * 4, CUDA_MEMCPY_DEVICE_TO_DEVICE, stream), "yoco cm2")?;
                }
                cuda_check(cudaMemcpyAsync(s.d_emit_cpos as *mut c_void, s.d_positions.add(off) as *const c_void, ku * 4, CUDA_MEMCPY_DEVICE_TO_DEVICE, stream), "yoco pos1")?;
                cuda_check(cudaMemcpyAsync(s.d_positions as *mut c_void, s.d_emit_cpos as *const c_void, ku * 4, CUDA_MEMCPY_DEVICE_TO_DEVICE, stream), "yoco pos2")?;
                cuda_check(cudaMemcpyAsync(s.d_emit_cpos as *mut c_void, s.d_slot_ids.add(off) as *const c_void, ku * 4, CUDA_MEMCPY_DEVICE_TO_DEVICE, stream), "yoco slot1")?;
                cuda_check(cudaMemcpyAsync(s.d_slot_ids as *mut c_void, s.d_emit_cpos as *const c_void, ku * 4, CUDA_MEMCPY_DEVICE_TO_DEVICE, stream), "yoco slot2")?;
                m = yoco_keep;
                yoco_l20_kv_done = true;
            }

            //0-ULP Exact Multi-Stage Causal Cone Decay (CED) for L25..L39 final chunks!
            //Exact SWA-128 backward light-cone: W_in(L) = 128 + 127 * (39 - L).
            //Shrinks 2560 -> 1920@L25 -> 1280@L30 -> 640@L35 -> 384@L37 -> 256@L38 -> 128@L39 (128-aligned for NVFP4!)
            //with strictly 0.000000 logit error on the final token & 128-token SWA ring!
            if yoco_l20_kv_done && !rs_active && !sp4_active && matches!(lid, 25 | 30 | 35 | 37 | 38 | 39) {
                let exact_cone = 128 + 127 * (39 - lid as i32);
                let ced_keep = ((exact_cone + 127) & !127).min(m);
                if ced_keep < m {
                    let off = (m - ced_keep) as usize;
                    let ku = ced_keep as usize;
                    let hu = tc.hidden_size;
                    cuda_check(cudaMemcpyAsync(h4_nxt as *mut c_void, h4_cur.add(off * 4 * hu) as *const c_void, ku * 4 * hu * 2, CUDA_MEMCPY_DEVICE_TO_DEVICE, stream), "ced h4")?;
                    std::mem::swap(&mut h4_cur, &mut h4_nxt);
                    if attn_pre_done {
                        cuda_check(cudaMemcpyAsync(s.d_sub_out as *mut c_void, s.d_x_norm.add(off * hu) as *const c_void, ku * hu * 2, CUDA_MEMCPY_DEVICE_TO_DEVICE, stream), "ced x1")?;
                        cuda_check(cudaMemcpyAsync(s.d_x_norm as *mut c_void, s.d_sub_out as *const c_void, ku * hu * 2, CUDA_MEMCPY_DEVICE_TO_DEVICE, stream), "ced x2")?;
                        cuda_check(cudaMemcpyAsync(s.d_mhc_mix_25 as *mut c_void, s.d_post_mix.add(off * 4) as *const c_void, ku * 4 * 4, CUDA_MEMCPY_DEVICE_TO_DEVICE, stream), "ced pm1")?;
                        cuda_check(cudaMemcpyAsync(s.d_post_mix as *mut c_void, s.d_mhc_mix_25 as *const c_void, ku * 4 * 4, CUDA_MEMCPY_DEVICE_TO_DEVICE, stream), "ced pm2")?;
                        cuda_check(cudaMemcpyAsync(s.d_mhc_mix_25 as *mut c_void, s.d_attn_pre.add(off * 4) as *const c_void, ku * 4 * 4, CUDA_MEMCPY_DEVICE_TO_DEVICE, stream), "ced ap1")?;
                        cuda_check(cudaMemcpyAsync(s.d_attn_pre as *mut c_void, s.d_mhc_mix_25 as *const c_void, ku * 4 * 4, CUDA_MEMCPY_DEVICE_TO_DEVICE, stream), "ced ap2")?;
                        cuda_check(cudaMemcpyAsync(s.d_mhc_mix_25 as *mut c_void, s.d_comb_mix.add(off * 16) as *const c_void, ku * 16 * 4, CUDA_MEMCPY_DEVICE_TO_DEVICE, stream), "ced cm1")?;
                        cuda_check(cudaMemcpyAsync(s.d_comb_mix as *mut c_void, s.d_mhc_mix_25 as *const c_void, ku * 16 * 4, CUDA_MEMCPY_DEVICE_TO_DEVICE, stream), "ced cm2")?;
                    }
                    cuda_check(cudaMemcpyAsync(s.d_emit_cpos as *mut c_void, s.d_positions.add(off) as *const c_void, ku * 4, CUDA_MEMCPY_DEVICE_TO_DEVICE, stream), "ced pos1")?;
                    cuda_check(cudaMemcpyAsync(s.d_positions as *mut c_void, s.d_emit_cpos as *const c_void, ku * 4, CUDA_MEMCPY_DEVICE_TO_DEVICE, stream), "ced pos2")?;
                    cuda_check(cudaMemcpyAsync(s.d_emit_cpos as *mut c_void, s.d_slot_ids.add(off) as *const c_void, ku * 4, CUDA_MEMCPY_DEVICE_TO_DEVICE, stream), "ced slot1")?;
                    cuda_check(cudaMemcpyAsync(s.d_slot_ids as *mut c_void, s.d_emit_cpos as *const c_void, ku * 4, CUDA_MEMCPY_DEVICE_TO_DEVICE, stream), "ced slot2")?;
                    m = ced_keep;
                }
            }
        self.m = m;
        self.rs_active = rs_active;
        self.sp4_active = sp4_active;
        self.aux_pending = aux_pending;
        self.attn_pre_done = attn_pre_done;
        self.h4_cur = h4_cur;
        self.h4_nxt = h4_nxt;
        Ok(YocoStep::Continue { yoco_l20_kv_done })
    }

    /// Phase 3: QKV / SP2 projections, Q-Norm, KV-Norm + RoPE + SWA boundary sync.
    ///
    /// # Safety
    /// Device scratch buffers must cover `self.m` tokens and valid `freqs` tables.
    #[inline]
    unsafe fn emit_qkv_projections(
        &mut self,
        lw: &LayerExl3GpuWeights,
        lid: usize,
        freqs: *const f32,
    ) -> Result<(bool, bool)> {
        let (w, s, rdma, cfg, stream) = (self.w, self.s, self.rdma, self.cfg, self.stream);
        let tc = &cfg.text_config;
        let (h_local, g_local, head_dim, rope_dim, m, m_half, m_q, my_start, peer_start, rs_active, sp4_active, single_slot, bw_mode, split_qkv_decode) = (
            self.h_local, self.g_local, self.head_dim, self.rope_dim, self.m, self.m_half, self.m_q, self.my_start, self.peer_start,
            self.rs_active, self.sp4_active, self.single_slot, self.bw_mode, self.split_qkv_decode,
        );
        let prof = &mut self.prof;
            if sp4_active {
                let (LinearWeight::MxFp8(wqa), LinearWeight::MxFp8(wkv_w)) = (lw.wq_a, lw.wkv) else {
                    return Err(anyhow!("SP4 path requires native MXFP8 QKV weights"));
                };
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
                        dgx_fp8_block32_mxfp8_dual_linear_prequant_bf16(
                            s.d_sp4_x_fp8, s.d_sp4_x_fp8_sf,
                            wqa.w, wqa.s, qr_my as *mut c_void, wqa.n,
                            wkv_w.w, wkv_w.s, kv_my as *mut c_void, wkv_w.n,
                            m_q, wqa.k, stream,
                        ),
                        "fused_qkv_sp4_prequant",
                    )?;
                } else {
                    cuda_check(
                        dgx_mxfp8_fused_qkv_bf16(
                            x_my as *const c_void,
                            wqa.w, wqa.s, wqa.n,
                            wkv_w.w, wkv_w.s, wkv_w.n,
                            qr_my as *mut c_void, kv_my as *mut c_void,
                            m_q, wqa.k, stream,
                        ),
                        "fused_qkv_sp4",
                    )?;
                }
                cuda_check(
                    mz_rmsnorm_bf16(
                        qr_my as *const c_void, lw.q_norm as *const c_void,
                        qr_my as *mut c_void, m_q, tc.q_lora_rank as i32, tc.rms_norm_eps, stream,
                    ),
                    "q_norm_sp4",
                )?;
                let sp4_direct_q_fp8 = {
                    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                    *ON.get_or_init(|| std::env::var("NAIZI_SP4_WQB_FP8").map(|v| v != "0").unwrap_or(true))
                } && m_q >= 128 && (m_q & 15) == 0 && tc.num_attention_heads == 64 && tc.o_groups == 8 && sp4.wq_b.n == 32768 && (sp4.wq_b.k & 63) == 0;
                if sp4_direct_q_fp8 {
                    cuda_check(
                        dgx_fp8_block32_mxfp8_wqb_rope_to_mxfp8(
                            qr_my as *const c_void, sp4.wq_b.w, sp4.wq_b.s,
                            s.d_positions.add(my_start), freqs,
                            s.d_q as *mut c_void, m_q, sp4.wq_b.n, sp4.wq_b.k, stream,
                        ),
                        "wq_b_rope_mxfp8_sp4",
                    )?;
                } else {
                    cuda_check(
                        dgx_mxfp8_linear_bf16_ex(
                            qr_my as *const c_void, sp4.wq_b.w, sp4.wq_b.s,
                            s.d_q as *mut c_void, m_q, sp4.wq_b.n, sp4.wq_b.k, 0, 0, stream,
                        ),
                        "wq_b_sp4",
                    )?;
                }
                // Tail-64 Q-RoPE is fused directly into csa2_flash_attn_prefill_tc_gqa32_kernel (-1.024 GB/L DRAM)!
                cuda_check(
                    mz_dspark_kv_norm_rope_qdq_scatter_bf16(
                        kv_my as *mut c_void, lw.kv_norm as *const c_void,
                        s.d_positions.add(my_start), freqs, std::ptr::null(), std::ptr::null_mut(),
                        m_q, tc.rms_norm_eps, stream,
                    ),
                    "kv_norm_rope_fp8_sp4",
                )?;
                prof_mark!(prof, stream, p_attn_lin);
                //Symmetric 128 KiB SWA-128 4-Rank Boundary Exchange (~12 us on 800GbE Ring-4!):
                let swa_w = tc.sliding_window;
                r.allgather_bf16_4rank(
                    kv_my.add((m_q as usize - swa_w) * tc.head_dim) as *const c_void,
                    s.d_sp4_swa_tails as *mut c_void,
                    (swa_w * tc.head_dim) as u32,
                    stream,
                )?;
                if prof.on {
                    cuda_check(cudaStreamSynchronize(stream), "prof swa")?;
                    let ms = prof.p_t.elapsed().as_secs_f64() * 1000.0;
                    prof.p_swa_ag += ms;
                    if lid < 20 { prof.p_swa_layers[lid] = ms; }
                    prof.p_t = Instant::now();
                }
                return Ok((false, false));
            }
            let use_fused_csa_woa = lw.wo_a_mxfp8.is_none()
                && m >= 128
                && single_slot
                && bw_mode >= 2
                && h_local == 32
                && g_local == 4
                && lw.wo_a_slices.first().map(|s0| s0.k == 4096 && s0.n == 1024).unwrap_or(false);
            let sp2_attn = rs_active
                && use_fused_csa_woa
                && m_half >= 128
                && (m & 1) == 0
                && lw.sp2_peer.is_some();

            if sp2_attn {
                let (LinearWeight::Exl3(wqa), LinearWeight::Exl3(wkv_e), LinearWeight::Exl3(wqb)) =
                    (lw.wq_a, lw.wkv, lw.wq_b)
                else {
                    return Err(anyhow!("SP2 path requires EXL3 weights"));
                };
                //SP=2 Replicated 64-Head Attention (ZERO d_qr AllGather, ZERO Attn ReduceScatter, 128KiB SWA sync!)
                let r = rdma.ok_or_else(|| anyhow!("RDMA fabric required"))?;
                let peer = lw.sp2_peer.as_ref().ok_or_else(|| anyhow!("Missing SP2 peer attention weights"))?;
                let x_my = s.d_x_norm.add(my_start * tc.hidden_size);
                let qr_my = s.d_qr.add(my_start * tc.q_lora_rank);
                let kv_my = s.d_kv_win.add(my_start * tc.head_dim);
                cuda_check(
                    dgx_exl3_fused_qkv_bf16(
                        x_my as *const c_void,
                        wqa.trellis, wqa.suh, wqa.svh, wqa.n, wqa.rate_x2,
                        wkv_e.trellis, wkv_e.suh, wkv_e.svh, wkv_e.n, wkv_e.rate_x2,
                        qr_my as *mut c_void, kv_my as *mut c_void,
                        s.d_a_had, s.d_splitk, m_half, wqa.k, wqa.codebook, stream,
                    ),
                    "fused_qkv_sp2",
                )?;
                cuda_check(
                    mz_rmsnorm_bf16(qr_my as *const c_void, lw.q_norm as *const c_void, qr_my as *mut c_void, m_half, tc.q_lora_rank as i32, tc.rms_norm_eps, stream),
                    "q_norm_sp2",
                )?;
                cuda_check(
                    mz_dspark_kv_norm_rope_qdq_scatter_bf16(
                        kv_my as *mut c_void, lw.kv_norm as *const c_void,
                        s.d_positions.add(my_start), freqs, std::ptr::null(), std::ptr::null_mut(),
                        m_half, tc.rms_norm_eps, stream,
                    ),
                    "kv_norm_rope_fp8_sp2",
                )?;
                //Symmetric 128 KiB SWA-128 boundary exchange (4 us on Dual-Rail 400GbE!):
                //  Rank 0 -> Rank 1: tokens [m_half-128..m_half-1] (Rank 1 SWA window before Attn)
                //  Rank 1 -> Rank 0: tokens [m-128..m-1] (Rank 0 final win_ring after Attn)
                let swa_w = tc.sliding_window;
                r.allgather_bf16(
                    kv_my.add((m_half as usize - swa_w) * tc.head_dim) as *const c_void,
                    s.d_kv_win.add(peer_start * tc.head_dim) as *mut c_void,
                    (swa_w * tc.head_dim) as u32,
                    stream,
                )?;
                let d_q0 = s.d_q;
                let d_q1 = s.d_q.add(m_half as usize * wqb.n as usize);
                cuda_check(
                    dgx_exl3_linear_bf16_ex(
                        qr_my as *const c_void, wqb.trellis, wqb.suh, wqb.svh,
                        d_q0 as *mut c_void, s.d_a_had, s.d_splitk,
                        m_half, wqb.n, wqb.k, wqb.rate_x2, wqb.codebook, 0, 0, 1.0, stream,
                    ),
                    "wq_b_sp2_h0",
                )?;
                cuda_check(
                    dgx_exl3_linear_bf16_ex(
                        qr_my as *const c_void, peer.wq_b.trellis, peer.wq_b.suh, peer.wq_b.svh,
                        d_q1 as *mut c_void, s.d_a_had, s.d_splitk,
                        m_half, peer.wq_b.n, peer.wq_b.k, peer.wq_b.rate_x2, peer.wq_b.codebook, 0, 0, 1.0, stream,
                    ),
                    "wq_b_sp2_h1",
                )?;
            } else if rs_active {
                let (LinearWeight::Exl3(wqa), LinearWeight::Exl3(wkv_e), LinearWeight::Exl3(wqb)) =
                    (lw.wq_a, lw.wkv, lw.wq_b)
                else {
                    return Err(anyhow!("RS path requires EXL3 weights"));
                };
                let r = rdma.ok_or_else(|| anyhow!("RDMA fabric required"))?;
                let x_my = s.d_x_norm.add(my_start * tc.hidden_size);
                let qr_my = s.d_qr.add(my_start * tc.q_lora_rank);
                let kv_my = s.d_kv_win.add(my_start * tc.head_dim);
                cuda_check(
                    dgx_exl3_fused_qkv_bf16(
                        x_my as *const c_void,
                        wqa.trellis, wqa.suh, wqa.svh, wqa.n, wqa.rate_x2,
                        wkv_e.trellis, wkv_e.suh, wkv_e.svh, wkv_e.n, wkv_e.rate_x2,
                        qr_my as *mut c_void, kv_my as *mut c_void,
                        s.d_a_had, s.d_splitk, m_half, wqa.k, wqa.codebook, stream,
                    ),
                    "fused_qkv_rs",
                )?;
                cuda_check(
                    mz_rmsnorm_bf16(qr_my as *const c_void, lw.q_norm as *const c_void, qr_my as *mut c_void, m_half, tc.q_lora_rank as i32, tc.rms_norm_eps, stream),
                    "q_norm_rs",
                )?;
                cuda_check(
                    mz_dspark_kv_norm_rope_qdq_scatter_bf16(
                        kv_my as *mut c_void, lw.kv_norm as *const c_void,
                        s.d_positions.add(my_start), freqs, std::ptr::null(), std::ptr::null_mut(),
                        m_half, tc.rms_norm_eps, stream,
                    ),
                    "kv_norm_rope_fp8_rs",
                )?;
                //Async Fused AllGather(d_qr MXFP8 + d_kv_win BF16) overlapped 100% behind wq_b(my_half)!
                let kv_bytes = (m_half as usize * tc.head_dim * 2) as u32;
                let qr_mxfp8_est = (m_half as usize) * (tc.q_lora_rank + (tc.q_lora_rank >> 5)) + kv_bytes as usize + 64;
                if (tc.q_lora_rank & 31) == 0 && qr_mxfp8_est <= 78 * 1024 * 1024 {
                    r.allgather_mxfp8_plus_raw_begin(
                        qr_my as *const c_void,
                        m_half,
                        tc.q_lora_rank as i32,
                        kv_my as *const c_void,
                        kv_bytes,
                        std::ptr::null(),
                        0,
                        stream,
                    )?;
                    cuda_check(
                        dgx_exl3_linear_bf16_ex(
                            qr_my as *const c_void, wqb.trellis, wqb.suh, wqb.svh,
                            s.d_q.add(my_start * wqb.n as usize) as *mut c_void, s.d_a_had, s.d_splitk,
                            m_half, wqb.n, wqb.k, wqb.rate_x2, wqb.codebook, 0, 0, 1.0, stream,
                        ),
                        "wq_b_my",
                    )?;
                    r.allgather_mxfp8_plus_raw_finish(
                        s.d_qr.add(peer_start * tc.q_lora_rank) as *mut c_void,
                        m_half,
                        tc.q_lora_rank as i32,
                        s.d_kv_win.add(peer_start * tc.head_dim) as *mut c_void,
                        kv_bytes,
                        std::ptr::null_mut(),
                        0,
                        stream,
                    )?;
                    cuda_check(
                        dgx_exl3_linear_bf16_ex(
                            s.d_qr.add(peer_start * tc.q_lora_rank) as *const c_void, wqb.trellis, wqb.suh, wqb.svh,
                            s.d_q.add(peer_start * wqb.n as usize) as *mut c_void, s.d_a_had, s.d_splitk,
                            m_half, wqb.n, wqb.k, wqb.rate_x2, wqb.codebook, 0, 0, 1.0, stream,
                        ),
                        "wq_b_peer",
                    )?;
                } else {
                    r.allgather_bf16_mxfp8(
                        qr_my as *const c_void,
                        s.d_qr.add(peer_start * tc.q_lora_rank) as *mut c_void,
                        m_half,
                        tc.q_lora_rank as i32,
                        stream,
                    )?;
                    r.allgather_bf16(
                        kv_my as *const c_void,
                        s.d_kv_win.add(peer_start * tc.head_dim) as *mut c_void,
                        (m_half as usize * tc.head_dim) as u32,
                        stream,
                    )?;
                    cuda_check(
                        dgx_exl3_linear_bf16_ex(
                            s.d_qr as *const c_void, wqb.trellis, wqb.suh, wqb.svh,
                            s.d_q as *mut c_void, s.d_a_had, s.d_splitk,
                            m, wqb.n, wqb.k, wqb.rate_x2, wqb.codebook, 0, 0, 1.0, stream,
                        ),
                        "wq_b",
                    )?;
                }
                if !use_fused_csa_woa {
                    cuda_check(
                        mz_apply_rope_yarn_bf16(s.d_q as *mut c_void, s.d_positions, freqs, m, h_local, head_dim, rope_dim, 0, stream),
                        "rope_q",
                    )?;
                }
            } else {
                match (lw.wq_a, lw.wkv, lw.wq_b) {
                    (LinearWeight::MxFp8(wqa), LinearWeight::MxFp8(wkv_w), LinearWeight::MxFp8(wqb)) => {
                        let tp4_split_qkv = {
                            static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                            *ON.get_or_init(|| std::env::var("NAIZI_TP4_SPLIT_QKV").map(|v| v != "0").unwrap_or(true))
                        } && w.world_size == 4
                          && rdma.is_some()
                          && m >= 49
                          && m <= 192
                          && (wqa.n & 127) == 0
                          && wkv_w.n == 512
                          && (wqa.k & 31) == 0;
                        if tp4_split_qkv {
                            // Phase 7H: TP4 Quarter-N Split Decode wq_a+wkv (-284 MB/step DRAM + 1-launch fused Q/KV Norm+RoPE+FP8!)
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
                                dgx_mxfp8_fused_qkv_bf16(
                                    s.d_x_norm as *const c_void,
                                    wqa_sub, sqa_sub, n_qa_q as i32,
                                    wkv_sub, skv_sub, n_kv_q as i32,
                                    my_base as *mut c_void, my_kv as *mut c_void,
                                    m, wqa.k, stream,
                                ),
                                "fused_qkv_mxfp8_tp4_split",
                            )?;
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
                            cuda_check(
                                dgx_mxfp8_linear_bf16_ex(
                                    s.d_qr as *const c_void, wqb.w, wqb.s,
                                    s.d_q as *mut c_void, m, wqb.n, wqb.k, 0, 0, stream,
                                ),
                                "wq_b_mxfp8",
                            )?;
                            cuda_check(
                                mz_apply_rope_yarn_bf16(s.d_q as *mut c_void, s.d_positions, freqs, m, h_local, head_dim, rope_dim, 0, stream),
                                "rope_q_mxfp8",
                            )?;
                        } else {
                            cuda_check(
                                dgx_mxfp8_fused_qkv_bf16(
                                    s.d_x_norm as *const c_void,
                                    wqa.w, wqa.s, wqa.n,
                                    wkv_w.w, wkv_w.s, wkv_w.n,
                                    s.d_qr as *mut c_void, s.d_kv_win as *mut c_void,
                                    m, wqa.k, stream,
                                ),
                                "fused_qkv_mxfp8",
                            )?;
                            cuda_check(
                                mz_rmsnorm_bf16(
                                    s.d_qr as *const c_void, lw.q_norm as *const c_void,
                                    s.d_qr as *mut c_void, m, tc.q_lora_rank as i32, tc.rms_norm_eps, stream,
                                ),
                                "q_norm_mxfp8",
                            )?;
                            cuda_check(
                                dgx_mxfp8_linear_bf16_ex(
                                    s.d_qr as *const c_void, wqb.w, wqb.s,
                                    s.d_q as *mut c_void, m, wqb.n, wqb.k, 0, 0, stream,
                                ),
                                "wq_b_mxfp8",
                            )?;
                            cuda_check(
                                mz_apply_rope_yarn_bf16(s.d_q as *mut c_void, s.d_positions, freqs, m, h_local, head_dim, rope_dim, 0, stream),
                                "rope_q_mxfp8",
                            )?;
                            cuda_check(
                                mz_dspark_kv_norm_rope_qdq_scatter_bf16(
                                    s.d_kv_win as *mut c_void, lw.kv_norm as *const c_void,
                                    s.d_positions, freqs, std::ptr::null(), std::ptr::null_mut(),
                                    m, tc.rms_norm_eps, stream,
                                ),
                                "kv_norm_rope_fp8_mxfp8",
                            )?;
                        }
                    }
                    (LinearWeight::Exl3(wqa), LinearWeight::Exl3(wkv_e), LinearWeight::Exl3(wqb)) => {
                        if split_qkv_decode
                            && wqa.rate_x2 == wkv_e.rate_x2
                            && wqa.codebook == 2
                            && (wqa.n & 255) == 0
                            && (wkv_e.n & 255) == 0
                        {
                            //TP2 Half-N Split Decode wq_a+wkv (-131 MB/step LPDDR5X, 1x AllGather + 1-launch fused Q/KV Norm+RoPE+FP8!)
                            let r = rdma.ok_or_else(|| anyhow!("RDMA fabric required"))?;
                            let half_cols = ((wqa.n >> 1) + (wkv_e.n >> 1)) as usize;
                            let chunk_elems = (m as usize) * half_cols;
                            let my_qkv = s.d_sub_out.add(w.rank * chunk_elems);
                            let peer_qkv = s.d_sub_out.add((1 - w.rank) * chunk_elems);
                            cuda_check(
                                dgx_exl3_fused_qkv_half_bf16(
                                    s.d_x_norm as *const c_void,
                                    wqa.trellis, wqa.suh, wqa.svh, wqa.n, wqa.rate_x2,
                                    wkv_e.trellis, wkv_e.suh, wkv_e.svh, wkv_e.n, wkv_e.rate_x2,
                                    my_qkv as *mut c_void,
                                    s.d_a_had, s.d_splitk, m, wqa.k, wqa.codebook, w.rank as i32, stream,
                                ),
                                "fused_qkv_half",
                            )?;
                            r.allgather_bf16(
                                my_qkv as *const c_void,
                                peer_qkv as *mut c_void,
                                chunk_elems as u32,
                                stream,
                            )?;
                            cuda_check(
                                mz_qkv_half_unpack_norm_rope_bf16(
                                    s.d_sub_out as *const c_void,
                                    s.d_sub_out.add(chunk_elems) as *const c_void,
                                    lw.q_norm as *const c_void,
                                    lw.kv_norm as *const c_void,
                                    s.d_positions,
                                    freqs,
                                    s.d_qr as *mut c_void,
                                    s.d_kv_win as *mut c_void,
                                    m, wqa.n, tc.rms_norm_eps, stream,
                                ),
                                "qkv_half_unpack_norm_rope",
                            )?;
                            cuda_check(
                                dgx_exl3_linear_bf16_ex(
                                    s.d_qr as *const c_void, wqb.trellis, wqb.suh, wqb.svh,
                                    s.d_q as *mut c_void, s.d_a_had, s.d_splitk,
                                    m, wqb.n, wqb.k, wqb.rate_x2, wqb.codebook, 0, 0, 1.0, stream,
                                ),
                                "wq_b",
                            )?;
                            if !use_fused_csa_woa {
                                cuda_check(
                                    mz_apply_rope_yarn_bf16(s.d_q as *mut c_void, s.d_positions, freqs, m, h_local, head_dim, rope_dim, 0, stream),
                                    "rope_q",
                                )?;
                            }
                        } else {
                            cuda_check(
                                dgx_exl3_fused_qkv_bf16(
                                    s.d_x_norm as *const c_void,
                                    wqa.trellis, wqa.suh, wqa.svh, wqa.n, wqa.rate_x2,
                                    wkv_e.trellis, wkv_e.suh, wkv_e.svh, wkv_e.n, wkv_e.rate_x2,
                                    s.d_qr as *mut c_void, s.d_kv_win as *mut c_void,
                                    s.d_a_had, s.d_splitk, m, wqa.k, wqa.codebook, stream,
                                ),
                                "fused_qkv",
                            )?;
                            if m <= 96 && (wqb.k & 127) == 0 && wqb.k <= 2048 {
                                cuda_check(
                                    dgx_exl3_rmsnorm_pre_hadamard_bf16_to_f16(
                                        s.d_qr as *const c_void, lw.q_norm as *const c_void, wqb.suh,
                                        s.d_a_had, m, wqb.k, tc.rms_norm_eps, stream,
                                    ),
                                    "q_norm_prehad",
                                )?;
                                cuda_check(
                                    dgx_exl3_linear_prehad_ex(
                                        s.d_a_had, wqb.trellis, wqb.svh,
                                        s.d_q as *mut c_void, s.d_splitk,
                                        m, wqb.n, wqb.k, wqb.rate_x2, wqb.codebook, 0, 0, 1.0, stream,
                                    ),
                                    "wq_b_prehad",
                                )?;
                            } else {
                                cuda_check(
                                    mz_rmsnorm_bf16(s.d_qr as *const c_void, lw.q_norm as *const c_void, s.d_qr as *mut c_void, m, tc.q_lora_rank as i32, tc.rms_norm_eps, stream),
                                    "q_norm",
                                )?;
                                cuda_check(
                                    dgx_exl3_linear_bf16_ex(
                                        s.d_qr as *const c_void, wqb.trellis, wqb.suh, wqb.svh,
                                        s.d_q as *mut c_void, s.d_a_had, s.d_splitk,
                                        m, wqb.n, wqb.k, wqb.rate_x2, wqb.codebook, 0, 0, 1.0, stream,
                                    ),
                                    "wq_b",
                                )?;
                            }
                            if !use_fused_csa_woa {
                                cuda_check(
                                    mz_apply_rope_yarn_bf16(s.d_q as *mut c_void, s.d_positions, freqs, m, h_local, head_dim, rope_dim, 0, stream),
                                    "rope_q",
                                )?;
                            }
                            //Fused KV RMSNorm + Tail-64 RoPE + Block-32 FP8 QDQ in ONE kernel launch!
                            cuda_check(
                                mz_dspark_kv_norm_rope_qdq_scatter_bf16(
                                    s.d_kv_win as *mut c_void, lw.kv_norm as *const c_void,
                                    s.d_positions, freqs, std::ptr::null(), std::ptr::null_mut(),
                                    m, tc.rms_norm_eps, stream,
                                ),
                                "kv_norm_rope_fp8",
                            )?;
                        }
                    }
                    _ => return Err(anyhow!("Mismatched QKV weight backends")),
                }
            }
            prof_mark!(prof, stream, p_attn_lin);
        Ok((use_fused_csa_woa, sp2_attn))
    }

    /// Phase 4: CSA2 latent KV compressor + 8Q/CTA 1-pass MXFP4 Indexer + Paged FP4 KV commit.
    ///
    /// # Safety
    /// `self.s` page table and FP4 KV pools must be mapped and valid for all active slot IDs.
    #[inline]
    unsafe fn emit_csa2_compressor_and_indexer(
        &mut self,
        lw: &LayerExl3GpuWeights,
        lid: usize,
        ratio: i32,
        kv_src_idx: i32,
        is_kv_src: bool,
        is_idx_src: bool,
        yoco_l20_kv_done: bool,
        sp2_attn: bool,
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
                            mz_bf16_linear(cublas, x_my as *const c_void, comp.wkv as *const c_void, s.d_ckv.add(my_start * tc.head_dim) as *mut c_void, m_q, head_dim, h, 0, stream),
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
                                mz_bf16_linear(cublas, x_my as *const c_void, comp.wgate as *const c_void, s.d_cgate.add(my_start * tc.head_dim) as *mut c_void, m_q, head_dim, h, 0, stream),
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
                            mz_bf16_linear(cublas, x_my as *const c_void, comp.wkv as *const c_void, s.d_ckv.add(my_start * tc.head_dim) as *mut c_void, m_half, head_dim, h, 0, stream),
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
                                mz_bf16_linear(cublas, x_my as *const c_void, comp.wgate as *const c_void, s.d_cgate.add(my_start * tc.head_dim) as *mut c_void, m_half, head_dim, h, 0, stream),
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
                            mz_bf16_linear(cublas, s.d_x_norm as *const c_void, comp.wkv as *const c_void, s.d_ckv as *mut c_void, m, head_dim, h, 0, stream),
                            "comp.wkv",
                        )?;
                        if ratio == 2 {
                            cuda_check(
                                mz_bf16_linear(cublas, s.d_x_norm as *const c_void, comp.wgate as *const c_void, s.d_cgate as *mut c_void, m, head_dim, h, 0, stream),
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
                        mz_csa2_compress_pool_bf16(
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

                if is_idx_src {
                    let idx_w = lw.indexer.as_ref().ok_or_else(|| anyhow!("Missing CSA2 indexer weights"))?;
                    if is_kv_src && !yoco_l20_kv_done {
                        cuda_check(
                            mz_bf16_linear(cublas, s.d_latent as *const c_void, idx_w.wk as *const c_void, s.d_ik as *mut c_void, m, tc.index_head_dim as i32, head_dim, 0, stream),
                            "idx.wk",
                        )?;
                        cuda_check(
                            mz_csa2_ik_norm_rope_fp4_commit_bf16(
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
                    //1-us iota kernel skips 24x idx.wq_b (54MB EXL3) + rope_q + q_fp4 + weights_proj (7.7MB) + score!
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
                                mz_csa2_iota_topk_i32(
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
                        } else if sp2_attn {
                            cuda_check(
                                mz_csa2_iota_topk_i32(
                                    s.d_positions.add(my_start),
                                    s.d_topk_kv.add(my_start * tc.index_topk),
                                    m_half,
                                    s.max_comp_len as i32,
                                    ratio,
                                    tc.index_topk as i32,
                                    stream,
                                ),
                                "csa2_iota_topk_sp2",
                            )?;
                        } else {
                            cuda_check(
                                mz_csa2_iota_topk_i32(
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
                            LinearWeight::Exl3(wqb) => {
                                cuda_check(
                                    dgx_exl3_linear_bf16_ex(
                                        s.d_qr.add(r0u * tc.q_lora_rank) as *const c_void,
                                        wqb.trellis, wqb.suh, wqb.svh,
                                        s.d_iq.add(r0u * tc.index_n_heads * tc.index_head_dim) as *mut c_void,
                                        s.d_a_had, s.d_splitk,
                                        r_cnt, wqb.n, wqb.k, wqb.rate_x2, wqb.codebook, 0, 0, 1.0, stream,
                                    ),
                                    "idx.wq_b",
                                )?;
                            }
                            LinearWeight::MxFp8(wqb) => {
                                cuda_check(
                                    dgx_mxfp8_linear_bf16_ex(
                                        s.d_qr.add(r0u * tc.q_lora_rank) as *const c_void,
                                        wqb.w, wqb.s,
                                        s.d_iq.add(r0u * tc.index_n_heads * tc.index_head_dim) as *mut c_void,
                                        r_cnt, wqb.n, wqb.k, 0, 0, stream,
                                    ),
                                    "idx.wq_b_mxfp8",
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
                                mz_apply_rope_yarn_bf16(
                                    s.d_iq.add(r0u * tc.index_n_heads * tc.index_head_dim) as *mut c_void,
                                    s.d_positions.add(r0u), w.inv_freqs_comp, r_cnt,
                                    tc.index_n_heads as i32, tc.index_head_dim as i32, rope_dim, 0, stream,
                                ),
                                "idx.rope_q",
                            )?;
                        }
                        //Native MXFP4 Indexer (sub >= 32) quantizes iq directly to Block-32 UE8M0 E2M1 in SMEM!
                        //Only run BF16 QDQ for small decode batches (r_cnt < 32) that use multi_sm BF16xFP4!
                        if r_cnt < 32 {
                            cuda_check(
                                mz_act_quant_dequant_fp4_bf16(
                                    s.d_iq.add(r0u * tc.index_n_heads * tc.index_head_dim) as *mut c_void,
                                    r_cnt, (tc.index_n_heads * tc.index_head_dim) as i32, 32, 0, stream,
                                ),
                                "idx.q fp4",
                            )?;
                        }
                        cuda_check(
                            mz_bf16_linear(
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
                                    mz_csa2_indexer_topk_qrope_bf16(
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
                                    mz_csa2_indexer_topk_bf16(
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
                    } else if sp2_attn {
                        //SP=2: Each rank indexes ONLY its own m_half tokens -> ZERO 16 MiB d_topk_kv AllGather!
                        run_idx_range(my_start as i32, m_half)?;
                    } else if w.world_size == 2 {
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
                    } else {
                        run_idx_range(0, m)?;
                    }
                    }
                }

                if is_kv_src && !yoco_l20_kv_done {
                    cuda_check(
                        mz_csa2_kv_rope_fp4_commit_bf16(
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

    /// Phase 5: CSA2 Sparse+SWA Attention + wo_a/wo_b Output Projection + Fused RDMA + mHC Post.
    ///
    /// # Safety
    /// All attention scratch buffers and optional RDMA staging slabs must be valid on `self.stream`.
    #[inline]
    unsafe fn emit_csa2_attn_o_proj_rdma(
        &mut self,
        lw: &LayerExl3GpuWeights,
        local_lid: usize,
        lid: usize,
        ratio: i32,
        kv_src_idx: i32,
        freqs: *const f32,
        use_fused_csa_woa: bool,
        sp2_attn: bool,
    ) -> Result<bool> {
        let (w, s, rdma, cfg, cublas, stream, aux_stream, aux_start_ev, aux_done_ev) = (
            self.w, self.s, self.rdma, self.cfg, self.cublas,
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
        let prof = &mut self.prof;
            let swa_min_layer = if lid >= tc.candidate_source_layer_id { yoco_swa_min_pos } else { 0 };
            let mut ffn_pre_done = false;
            if sp4_active {
                let sp4 = lw.sp4_full.as_ref().ok_or_else(|| anyhow!("Missing SP4 full attention weights"))?;
                let hu = tc.hidden_size;
                let swa_w = tc.sliding_window;
                let kv_my = s.d_kv_win.add(my_start * tc.head_dim);
                //Ranks 1..3 pre-commit predecessor's 128 boundary rows [my_start-128..my_start-1] into win_ring BEFORE Attn!
                if w.rank > 0 {
                    cuda_check(
                        mz_kv_win_commit_bf16(
                            s.d_sp4_swa_tails.add((w.rank - 1) * swa_w * tc.head_dim) as *const c_void,
                            s.d_slot_ids.add(my_start - swa_w),
                            s.d_positions.add(my_start - swa_w),
                            s.win_ring as *mut c_void,
                            swa_w as i32, local_lid as i32, local_num_layers as i32, stream,
                        ),
                        "kv_win_commit_sp4_pre",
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
                        *ON.get_or_init(|| std::env::var("NAIZI_SP4_WQB_FP8").map(|v| v != "0").unwrap_or(true))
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
                        mz_csa2_flash_attn_sp4_mxfp8_woa(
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
                        mz_csa2_flash_attn_qrope_bf16(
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
                //All 4 ranks commit Rank 3's final 128 rows [m-128..m-1] into win_ring AFTER Attn!
                cuda_check(
                    mz_kv_win_commit_bf16(
                        s.d_sp4_swa_tails.add(3 * swa_w * tc.head_dim) as *const c_void,
                        s.d_slot_ids.add(m as usize - swa_w),
                        s.d_positions.add(m as usize - swa_w),
                        s.win_ring as *mut c_void,
                        swa_w as i32, local_lid as i32, local_num_layers as i32, stream,
                    ),
                    "kv_win_commit_sp4_post",
                )?;
                prof_mark!(prof, stream, p_csa_attn);

                let sp4_fused_woa_wob = sp4_fused_woa && {
                    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                    *ON.get_or_init(|| std::env::var("NAIZI_SP4_WOA_FP8").map(|v| v != "0").unwrap_or(true))
                };
                if sp4_fused_woa_wob {
                    // Single-launch 3-stage grouped wo_a -> direct 128x4-swizzled MXFP8 -> wo_b (ZERO 134 MB/L BF16 roundtrip!)
                    cuda_check(
                        dgx_fp8_block32_mxfp8_grouped_wo_a_to_wo_b_bf16(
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
                            dgx_fp8_block32_mxfp8_grouped_wo_a_prequant_bf16(
                                s.d_attn_out as *const c_void, sp4.wo_a.w, sp4.wo_a.s,
                                s.d_wo_mid as *mut c_void, m_q, g_full, sp4.wo_a.k, sp4.wo_a.n / g_full, stream,
                            ),
                            "wo_a_sp4_prequant",
                        )?;
                    } else {
                        cuda_check(
                            dgx_mxfp8_grouped_wo_a_bf16(
                                s.d_attn_out as *const c_void, sp4.wo_a.w, sp4.wo_a.s,
                                s.d_wo_mid as *mut c_void, m_q, g_full, sp4.wo_a.k, sp4.wo_a.n / g_full, stream,
                            ),
                            "wo_a_sp4",
                        )?;
                    }
                    cuda_check(
                        dgx_mxfp8_linear_bf16_ex(
                            s.d_wo_mid as *const c_void, sp4.wo_b.w, sp4.wo_b.s,
                            s.d_attn_partial as *mut c_void, m_q, sp4.wo_b.n, sp4.wo_b.k, 0, 0, stream,
                        ),
                        "wo_b_sp4",
                    )?;
                }
                prof_mark!(prof, stream, p_wo_ab);

                //ZERO-RDMA Local mHC Post + Sinkhorn-20 + Next FFN Pre-RMSNorm + Fused MXFP4 Quant + Direct AG TX Mirror!
                //Deletes both quant_x_sp4 (80 MB/L) AND 22.3 MB/L r4_pack_4buf_kernel copy before RDMA!
                let x_q4_my = s.d_sp4_x_q4.add(my_start * (hu >> 1));
                let x_sf_my = s.d_sp4_x_sf.add(my_start * (hu >> 5));
                let (ag_tx0, ag_tx1, ag_ctrl) = match rdma {
                    Some(r) => r.ag_tx_ptrs_and_ctrl(),
                    None => (std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null()),
                };
                let emit_ffn_fp8 = (m_q & 15) == 0 && (h & 127) == 0;
                cuda_check(
                    dgx_ring4_local_mhc_post_and_next_pre_mxfp4_tx(
                        s.d_attn_partial as *const c_void,
                        h4_cur as *const c_void, s.d_post_mix, s.d_comb_mix,
                        h4_nxt as *mut c_void,
                        lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base,
                        s.d_pre_mix, s.d_post_mix, s.d_comb_mix,
                        s.d_attn_pre, lw.ffn_norm as *const c_void,
                        s.d_x_norm.add(my_start * hu) as *mut c_void,
                        x_q4_my, x_sf_my,
                        ag_tx0, ag_tx1, ag_ctrl,
                        if emit_ffn_fp8 { s.d_sp4_x_fp8 } else { std::ptr::null_mut() },
                        if emit_ffn_fp8 { s.d_sp4_x_fp8_sf } else { std::ptr::null_mut() },
                        m_q, h, tc.rms_norm_eps, tc.hc_eps, tc.hc_sinkhorn_iters as i32, stream,
                    ),
                    "local_mhc_post_attn_sp4",
                )?;
                ffn_pre_done = true;
            } else if sp2_attn {
                let sl0 = &lw.wo_a_slices[0];
                let peer = lw.sp2_peer.as_ref().ok_or_else(|| anyhow!("Missing SP2 peer attention weights"))?;
                let hu = tc.hidden_size;
                let swa_w = tc.sliding_window;
                let kv_my = s.d_kv_win.add(my_start * tc.head_dim);
                let d_q0 = s.d_q;
                let d_q1 = s.d_q.add(m_half as usize * lw.wq_b.n() as usize);
                //Rank 1 pre-commits Rank 0's 128 boundary rows [m_half-128..m_half-1] into win_ring BEFORE Attn!
                if w.rank == 1 {
                    cuda_check(
                        mz_kv_win_commit_bf16(
                            s.d_kv_win.add(peer_start * tc.head_dim) as *const c_void,
                            s.d_slot_ids.add(m_half as usize - swa_w),
                            s.d_positions.add(m_half as usize - swa_w),
                            s.win_ring as *mut c_void,
                            swa_w as i32, local_lid as i32, local_num_layers as i32, stream,
                        ),
                        "kv_win_commit_sp2_r1_pre",
                    )?;
                }
                let m_eff_half = ((m_half as usize) + 63) & !63;
                let m_pad_half = (m_eff_half + 127) & !127;
                let woa_half_bytes = (4 * m_eff_half * 2048 + 4 * m_pad_half * 256 + 255) & !255;
                let out_woa0 = s.d_attn_out as *mut c_void;
                let out_woa1 = (s.d_attn_out as *mut u8).add(woa_half_bytes) as *mut c_void;
                cuda_check(
                    mz_csa2_flash_attn_fused_woa_sp2_bf16(
                        d_q0 as *const c_void, d_q1 as *const c_void,
                        kv_my as *const c_void, s.win_ring as *const c_void,
                        if ratio > 0 { s.d_kv_page_table } else { std::ptr::null() },
                        if ratio > 0 { s.pool_ckv_q } else { std::ptr::null() },
                        if ratio > 0 { s.pool_ckv_sf } else { std::ptr::null() },
                        if ratio > 0 { s.d_topk_kv.add(my_start * tc.index_topk) as *const i32 } else { std::ptr::null() },
                        lw.attn_sink, peer.attn_sink,
                        s.d_slot_ids.add(my_start), s.d_positions.add(my_start), freqs,
                        lw.wo_a_suh_ptrs, peer.wo_a_suh_ptrs,
                        out_woa0, out_woa1,
                        m_half, local_lid as i32, local_num_layers as i32,
                        kv_src_idx, s.max_comp_len as i32, s.max_pages as i32, ratio, tc.index_topk as i32,
                        tc.sliding_window as i32, swa_min_layer, 1, stream,
                    ),
                    "csa2_flash_attn_fused_woa_sp2",
                )?;
                //Both ranks commit the EXACT final 128 rows [m-128..m-1] into win_ring AFTER Attn!
                let tail_kv = if w.rank == 0 {
                    s.d_kv_win.add(peer_start * tc.head_dim)
                } else {
                    kv_my.add((m_half as usize - swa_w) * tc.head_dim)
                };
                cuda_check(
                    mz_kv_win_commit_bf16(
                        tail_kv as *const c_void,
                        s.d_slot_ids.add(m as usize - swa_w),
                        s.d_positions.add(m as usize - swa_w),
                        s.win_ring as *mut c_void,
                        swa_w as i32, local_lid as i32, local_num_layers as i32, stream,
                    ),
                    "kv_win_commit_sp2_post",
                )?;
                prof_mark!(prof, stream, p_csa_attn);

                //Half 0: wo_a + wo_b -> d_attn_partial[0..m_half]
                cuda_check(
                    dgx_exl3_blackwell_grouped_wo_a_prequant(
                        out_woa0, lw.wo_a_trellis_ptrs, lw.wo_a_svh_ptrs,
                        s.d_wo_mid as *mut c_void, m_half, g_local, sl0.k, sl0.n, sl0.rate_x2, sl0.codebook, stream,
                    ),
                    "wo_a_sp2_h0",
                )?;
                match lw.wo_b {
                    WoBWeight::Exl3(wb) => {
                        cuda_check(
                            dgx_exl3_linear_bf16_ex(
                                s.d_wo_mid as *const c_void, wb.trellis, wb.suh, wb.svh,
                                s.d_attn_partial as *mut c_void, s.d_a_had, s.d_splitk,
                                m_half, wb.n, wb.k, wb.rate_x2, wb.codebook, 0, 0, 1.0, stream,
                            ),
                            "wo_b_sp2_h0",
                        )?;
                    }
                    WoBWeight::NativeFp8(wb) => {
                        cuda_check(
                            mz_fp8_linear_bf16(
                                cublas, s.d_wo_mid as *const c_void, wb.w, wb.s,
                                s.d_attn_partial as *mut c_void, s.d_fp8_scratch,
                                m_half, wb.n, wb.k, 0, 0, stream,
                            ),
                            "wo_b_fp8_sp2_h0",
                        )?;
                    }
                }
                //Half 1 (peer 32 heads): wo_a_peer + wo_b_peer -> d_attn_partial[m_half..2*m_half]
                let psl0 = &peer.wo_a_slices[0];
                cuda_check(
                    dgx_exl3_blackwell_grouped_wo_a_prequant(
                        out_woa1, peer.wo_a_trellis_ptrs, peer.wo_a_svh_ptrs,
                        s.d_wo_mid as *mut c_void, m_half, g_local, psl0.k, psl0.n, psl0.rate_x2, psl0.codebook, stream,
                    ),
                    "wo_a_sp2_h1",
                )?;
                let part_b = s.d_attn_partial.add(m_half as usize * hu) as *mut c_void;
                match peer.wo_b {
                    WoBWeight::Exl3(wb) => {
                        cuda_check(
                            dgx_exl3_linear_bf16_ex(
                                s.d_wo_mid as *const c_void, wb.trellis, wb.suh, wb.svh,
                                part_b, s.d_a_had, s.d_splitk,
                                m_half, wb.n, wb.k, wb.rate_x2, wb.codebook, 0, 0, 1.0, stream,
                            ),
                            "wo_b_sp2_h1",
                        )?;
                    }
                    WoBWeight::NativeFp8(wb) => {
                        cuda_check(
                            mz_fp8_linear_bf16(
                                cublas, s.d_wo_mid as *const c_void, wb.w, wb.s,
                                part_b, s.d_fp8_scratch,
                                m_half, wb.n, wb.k, 0, 0, stream,
                            ),
                            "wo_b_fp8_sp2_h1",
                        )?;
                    }
                }
                prof_mark!(prof, stream, p_attn_lin);

                //LOCAL Fused (part_a + part_b) + mHC Post + Sinkhorn-20 + Next FFN Pre-RMSNorm (ZERO RDMA!)
                cuda_check(
                    dgx_local_mhc_post_and_next_pre(
                        s.d_attn_partial as *const c_void,
                        part_b as *const c_void,
                        h4_cur as *const c_void, s.d_post_mix, s.d_comb_mix,
                        h4_nxt as *mut c_void,
                        lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base,
                        s.d_pre_mix, s.d_post_mix, s.d_comb_mix,
                        s.d_attn_pre, lw.ffn_norm as *const c_void,
                        s.d_x_norm.add(my_start * hu) as *mut c_void,
                        m_half, h, tc.rms_norm_eps, tc.hc_eps, tc.hc_sinkhorn_iters as i32, stream,
                    ),
                    "local_mhc_post_attn_sp2",
                )?;
                ffn_pre_done = true;
            } else {
            if let Some(wo_a_fp8) = lw.wo_a_mxfp8 {
                cuda_check(
                    mz_csa2_flash_attn_qrope_bf16(
                        s.d_q as *const c_void, s.d_kv_win as *const c_void, s.win_ring as *const c_void,
                        if ratio > 0 { s.d_kv_page_table } else { std::ptr::null() },
                        if ratio > 0 { s.pool_ckv_q } else { std::ptr::null() },
                        if ratio > 0 { s.pool_ckv_sf } else { std::ptr::null() },
                        if ratio > 0 { s.d_topk_kv as *const i32 } else { std::ptr::null() },
                        lw.attn_sink, s.d_slot_ids, s.d_positions, freqs, s.d_attn_out as *mut c_void,
                        m, h_local, local_lid as i32, local_num_layers as i32,
                        kv_src_idx, s.max_comp_len as i32, s.max_pages as i32, ratio, tc.index_topk as i32, tc.sliding_window as i32, swa_min_layer,
                        if self.strict_det { 2 } else { 0 }, stream,
                    ),
                    "csa2_flash_attn_mxfp8",
                )?;
                cuda_check(
                    mz_kv_win_commit_bf16(s.d_kv_win as *const c_void, s.d_slot_ids, s.d_positions, s.win_ring as *mut c_void, m, local_lid as i32, local_num_layers as i32, stream),
                    "kv_win_commit_mxfp8",
                )?;
                prof_mark!(prof, stream, p_csa_attn);
                cuda_check(
                    dgx_mxfp8_grouped_wo_a_bf16(
                        s.d_attn_out as *const c_void, wo_a_fp8.w, wo_a_fp8.s,
                        s.d_wo_mid as *mut c_void, m, g_local, wo_a_fp8.k, wo_a_fp8.n / g_local, stream,
                    ),
                    "wo_a_mxfp8",
                )?;
                match lw.wo_b {
                    WoBWeight::NativeFp8(wb) => {
                        cuda_check(
                            dgx_mxfp8_linear_bf16_ex(
                                s.d_wo_mid as *const c_void, wb.w, wb.s,
                                s.d_attn_partial as *mut c_void, m, wb.n, wb.k, 0, 0, stream,
                            ),
                            "wo_b_mxfp8",
                        )?;
                    }
                    WoBWeight::Exl3(_) => return Err(anyhow!("Native MXFP8 layer expects NativeFp8 wo_b")),
                }
            } else {
            let sl0 = &lw.wo_a_slices[0];
            if use_fused_csa_woa {
                //+ 19b: Fused CSA2 Attention (Paged FP4 KV) + Q-RoPE + wo_a Pre-Had + NVFP4 Quant!
                cuda_check(
                    mz_csa2_flash_attn_fused_woa_bf16(
                        s.d_q as *const c_void, s.d_kv_win as *const c_void, s.win_ring as *const c_void,
                        if ratio > 0 { s.d_kv_page_table } else { std::ptr::null() },
                        if ratio > 0 { s.pool_ckv_q } else { std::ptr::null() },
                        if ratio > 0 { s.pool_ckv_sf } else { std::ptr::null() },
                        if ratio > 0 { s.d_topk_kv as *const i32 } else { std::ptr::null() },
                        lw.attn_sink, s.d_slot_ids, s.d_positions, freqs,
                        lw.wo_a_suh_ptrs, s.d_attn_out as *mut c_void,
                        m, h_local, local_lid as i32, local_num_layers as i32,
                        kv_src_idx, s.max_comp_len as i32, s.max_pages as i32, ratio, tc.index_topk as i32, tc.sliding_window as i32, swa_min_layer,
                        1, stream,
                    ),
                    "csa2_flash_attn_fused_woa",
                )?;
                cuda_check(
                    mz_kv_win_commit_bf16(s.d_kv_win as *const c_void, s.d_slot_ids, s.d_positions, s.win_ring as *mut c_void, m, local_lid as i32, local_num_layers as i32, stream),
                    "kv_win_commit",
                )?;
                prof_mark!(prof, stream, p_csa_attn);
                cuda_check(
                    dgx_exl3_blackwell_grouped_wo_a_prequant(
                        s.d_attn_out as *const c_void, lw.wo_a_trellis_ptrs, lw.wo_a_svh_ptrs,
                        s.d_wo_mid as *mut c_void, m, g_local, sl0.k, sl0.n, sl0.rate_x2, sl0.codebook, stream,
                    ),
                    "wo_a_prequant",
                )?;
            } else {
                cuda_check(
                    mz_csa2_flash_attn_bf16(
                        s.d_q as *const c_void, s.d_kv_win as *const c_void, s.win_ring as *const c_void,
                        if ratio > 0 { s.d_kv_page_table } else { std::ptr::null() },
                        if ratio > 0 { s.pool_ckv_q } else { std::ptr::null() },
                        if ratio > 0 { s.pool_ckv_sf } else { std::ptr::null() },
                        if ratio > 0 { s.d_topk_kv as *const i32 } else { std::ptr::null() },
                        lw.attn_sink, s.d_slot_ids, s.d_positions, freqs, s.d_attn_out as *mut c_void,
                        m, h_local, local_lid as i32, local_num_layers as i32,
                        kv_src_idx, s.max_comp_len as i32, s.max_pages as i32, ratio, tc.index_topk as i32, tc.sliding_window as i32, swa_min_layer, stream,
                    ),
                    "csa2_flash_attn",
                )?;
                cuda_check(
                    mz_kv_win_commit_bf16(s.d_kv_win as *const c_void, s.d_slot_ids, s.d_positions, s.win_ring as *mut c_void, m, local_lid as i32, local_num_layers as i32, stream),
                    "kv_win_commit",
                )?;
                prof_mark!(prof, stream, p_csa_attn);
                let mut wob_prehad_fused = false;
                if m <= 96 && sl0.codebook == 2 && (sl0.n / 128) * g_local <= 40 {
                    if let WoBWeight::Exl3(wb) = lw.wo_b {
                        cuda_check(
                            dgx_exl3_grouped_wo_a_to_wob_prehad_ex(
                                s.d_attn_out as *const c_void, lw.wo_a_trellis_ptrs, lw.wo_a_suh_ptrs, lw.wo_a_svh_ptrs,
                                wb.suh, s.d_wo_mid as *mut c_void, s.d_a_had, s.d_splitk,
                                m, g_local, sl0.k, sl0.n, sl0.rate_x2, sl0.codebook, stream,
                            ),
                            "wo_a_fused_wob_prehad",
                        )?;
                        cuda_check(
                            dgx_exl3_linear_prehad_ex(
                                s.d_wo_mid as *const c_void, wb.trellis, wb.svh,
                                s.d_attn_partial as *mut c_void, s.d_splitk,
                                m, wb.n, wb.k, wb.rate_x2, wb.codebook, 0, 0, 1.0, stream,
                            ),
                            "wo_b_exl3_prehad",
                        )?;
                        wob_prehad_fused = true;
                    }
                }
                if !wob_prehad_fused {
                    cuda_check(
                        dgx_exl3_grouped_wo_a_bf16_ex(
                            s.d_attn_out as *const c_void, lw.wo_a_trellis_ptrs, lw.wo_a_suh_ptrs, lw.wo_a_svh_ptrs,
                            s.d_wo_mid as *mut c_void, s.d_a_had, s.d_splitk, m, g_local, sl0.k, sl0.n, sl0.rate_x2, sl0.codebook, stream,
                        ),
                        "wo_a",
                    )?;
                }
            }
            //Full-M wo_b (avoids 2x EXL3 trellis dequant!) + Zero-Copy 6-Slice RDMA ReduceScatter (0 stage copy!)
            if !( !use_fused_csa_woa && m <= 96 && sl0.codebook == 2 && (sl0.n / 128) * g_local <= 40 && matches!(lw.wo_b, WoBWeight::Exl3(_)) ) {
            match lw.wo_b {
                WoBWeight::Exl3(wb) => {
                    cuda_check(
                        dgx_exl3_linear_bf16_ex(
                            s.d_wo_mid as *const c_void, wb.trellis, wb.suh, wb.svh,
                            s.d_attn_partial as *mut c_void, s.d_a_had, s.d_splitk,
                            m, wb.n, wb.k, wb.rate_x2, wb.codebook, 0, 0, 1.0, stream,
                        ),
                        "wo_b_exl3",
                    )?;
                }
                WoBWeight::NativeFp8(wb) => {
                    cuda_check(
                        mz_fp8_linear_bf16(
                            cublas, s.d_wo_mid as *const c_void, wb.w, wb.s,
                            s.d_attn_partial as *mut c_void, s.d_fp8_scratch,
                            m, wb.n, wb.k, 0, 0, stream,
                        ),
                        "wo_b_fp8",
                    )?;
                }
            }
            }
            }
            prof_mark!(prof, stream, p_attn_lin);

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
                        // Gentle 4-CTA L2 prefetch of ONLY Router gate_w (3.93 MB) during Attn RDMA flight
                        // (fits inside ~22us RDMA window without saturating LPDDR5X or stalling CX-7 DMA!)
                        let rtr_bytes = (tc.n_routed_experts * tc.hidden_size * 2) as usize;
                        cuda_check(cudaEventRecord(aux_start_ev, stream), "rec aux_start pf_ffn")?;
                        cuda_check(cudaStreamWaitEvent(aux_stream, aux_start_ev, 0), "wait aux_start pf_ffn")?;
                        cuda_check(
                            dgx_l2_prefetch_3ptrs(
                                lw.gate_w_bf16 as *const c_void, rtr_bytes,
                                std::ptr::null(), 0,
                                std::ptr::null(), 0,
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
                    mz_mhc_post_combine_bf16(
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
                    mz_mhc_sinkhorn20_bf16(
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
                    mz_mhc_sinkhorn20_bf16(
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

    /// Phase 6: Router + Shared Expert + 6-of-256 MoE EXL3/NVFP4/MXFP8 + Fused RDMA + Next-Layer Pre-Norm.
    ///
    /// # Safety
    /// MoE expert weight tables, scratch pools, and RDMA staging slabs must be valid on `self.stream`.
    #[inline]
    unsafe fn emit_moe_ffn_and_rdma(
        &mut self,
        lw: &LayerExl3GpuWeights,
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

    /// Phase 6a (SP4): 4-rank sequence-parallel MXFP4 routed MoE + 3-slice overlapped MXFP8 Reduce-Scatter.
    ///
    /// # Safety
    /// SP4 MXFP4 weights, scratch pools, and Ring-4 RDMA slabs must be valid on `self.stream`.
    #[inline]
    unsafe fn emit_moe_ffn_sp4(
        &mut self,
        lw: &LayerExl3GpuWeights,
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
        let RoutedExpertsWeight::MxFp4(ref r_exp) = lw.routed else {
            return Err(anyhow!("SP4 FFN path requires native MXFP4 routed experts"));
        };
        let attn_pre_done;
                let hu = tc.hidden_size;
                let topk_u = tc.num_experts_per_tok;
                let x_my = s.d_x_norm.add(my_start * hu);
                let allow_router_prune: i32 = if lid <= 1 || lid == 14 || lid >= 38 {
                    0
                } else if lid + 1 == tc.candidate_source_layer_id {
                    2
                } else if cfg.is_kv_src(lid + 1) || lid == tc.candidate_source_layer_id {
                    3
                } else {
                    1
                };
                let vl_mask = if s.active_image_mask.load(std::sync::atomic::Ordering::Relaxed) {
                    s.d_image_mask.add(my_start) as *const u8
                } else {
                    std::ptr::null()
                };
                // 1. Router on m_q rows (4x faster!) + Quantize x_my -> Packed MXFP4 (4x compression!)
                cuda_check(
                    mz_moe_router_sqrtsoftplus_topk6_vl(
                        cublas,
                        x_my as *const c_void,
                        lw.gate_w_bf16 as *const c_void, lw.gate_bias_f32,
                        lw.gate_bias_vl_f32, vl_mask,
                        s.d_router_logits,
                        s.d_topk_ids.add(my_start * topk_u),
                        s.d_topk_wts.add(my_start * topk_u),
                        m_q, h, tc.n_routed_experts as i32, topk_u as i32, tc.routed_scaling_factor, allow_router_prune, stream,
                    ),
                    "moe_router_sp4",
                )?;
                let x_q4_my = s.d_sp4_x_q4.add(my_start * (hu >> 1));
                let x_sf_my = s.d_sp4_x_sf.add(my_start * (hu >> 5));
                if !ffn_pre_done {
                    cuda_check(
                        dgx_mxfp4_quant_bf16_to_mxfp4_packed(x_my as *const c_void, x_q4_my, x_sf_my, m_q, h, stream),
                        "quant_x_sp4",
                    )?;
                }
                let b0 = (m_q as usize * (hu >> 1)) as u32;
                let b1 = (m_q as usize * (hu >> 5)) as u32;
                let b2 = (m_q as usize * topk_u * 4) as u32;
                // 2. Kick off async 4-buffer 800GbE AllGather BEFORE Shared MLP -> hides 100% of wire time behind Shared MLP!
                // When ffn_pre_done, x_q4_my + x_sf_my were already mirrored directly into tx_next_slot by local_mhc_post_attn_sp4!
                let (ag_in0, ag_in1) = if ffn_pre_done {
                    (std::ptr::null(), std::ptr::null())
                } else {
                    (x_q4_my as *const c_void, x_sf_my as *const c_void)
                };
                r.allgather_4buf_4rank_begin(
                    ag_in0, b0,
                    ag_in1, b1,
                    s.d_topk_ids.add(my_start * topk_u) as *const c_void, b2,
                    s.d_topk_wts.add(my_start * topk_u) as *const c_void, b2,
                    stream,
                )?;
                // 3. Full Shared MLP on m_q rows via cuBLASLt MXFP8 -> d_sp4_shared_out (overlapped with AllGather!)
                //    When ffn_pre_done, (d_sp4_x_fp8, d_sp4_x_fp8_sf) was already quantized inside post_a!
                let sh_inter = tc.moe_intermediate_size as i32;
                if ffn_pre_done && (m_q & 15) == 0 && (sh_inter & 127) == 0 && (h & 127) == 0 {
                    cuda_check(
                        dgx_fp8_block32_mxfp8_dual_linear_prequant_bf16(
                            s.d_sp4_x_fp8, s.d_sp4_x_fp8_sf,
                            sp4.shared_w1.w, sp4.shared_w1.s, s.d_sh_gate as *mut c_void, sh_inter,
                            sp4.shared_w3.w, sp4.shared_w3.s, s.d_sh_up as *mut c_void, sh_inter,
                            m_q, h, stream,
                        ),
                        "shared_mlp_w13_sp4_prequant",
                    )?;
                    cuda_check(
                        dgx_fp8_block32_mxfp8_swiglu_w2_bf16(
                            s.d_sh_gate as *const c_void, s.d_sh_up as *const c_void,
                            sp4.shared_w2.w, sp4.shared_w2.s,
                            s.d_sp4_shared_out as *mut c_void,
                            m_q, h, sh_inter, tc.swiglu_limit, stream,
                        ),
                        "shared_mlp_w2_sp4_prequant",
                    )?;
                } else {
                    cuda_check(
                        dgx_mxfp8_shared_mlp_to_bf16(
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
                }
                prof_mark!(prof, stream, p_rtr_sh);

                r.allgather_4buf_4rank_finish(
                    x_q4_my as *const c_void, b0, s.d_sp4_x_q4 as *mut c_void,
                    x_sf_my as *const c_void, b1, s.d_sp4_x_sf as *mut c_void,
                    s.d_topk_ids.add(my_start * topk_u) as *const c_void, b2, s.d_topk_ids as *mut c_void,
                    s.d_topk_wts.add(my_start * topk_u) as *const c_void, b2, s.d_topk_wts as *mut c_void,
                    stream,
                )?;
                prof_mark!(prof, stream, p_ag4_fin);

                let next_lid = lid + 1;
                let can_fuse_next = (local_lid + 1) < w.layers.len()
                    && !(use_engram && cfg.engram_idx(next_lid).is_some() && w.layers[local_lid + 1].engram.is_some())
                    && !(has_dspark && (37..=39).contains(&next_lid));
                let sp4_2half_rs = {
                    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                    *ON.get_or_init(|| {
                        let rs_fp8 = std::env::var("NAIZI_RING4_RS_FP8").map(|v| v != "0").unwrap_or(true);
                        let direct_red = std::env::var("NAIZI_W2_DIRECT_RED").map(|v| v == "1").unwrap_or(false);
                        let two_half = std::env::var("NAIZI_SP4_2HALF_RS").map(|v| v != "0").unwrap_or(true);
                        rs_fp8 && !direct_red && two_half
                    })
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
                let half_wire_bytes = (h0.max(h1) as usize) * (hu + (hu >> 5));
                let use_2half_rs = sp4_2half_rs
                    && m_q >= 2048
                    && (m_q & 31) == 0
                    && (h & 31) == 0
                    && h0 >= 16
                    && h1 >= 16
                    && half_wire_bytes <= rs_tx_half_bytes;

                if use_2half_rs {
                    // 4. Split Stage 1: Fused 4x4 W13 SwiGLU-MXFP4 + W2 -> internal w2_sorted_q8/sf (ZERO 335.5 MB d_sub_out!)
                    cuda_check(
                        dgx_mxfp4_moe_prequant_mxfp4_w2_stage(
                            s.d_sp4_x_q4, s.d_sp4_x_sf, s.d_topk_ids,
                            r_exp.w1_ptrs, r_exp.s1_ptrs,
                            r_exp.w3_ptrs, r_exp.s3_ptrs,
                            r_exp.w2_ptrs, r_exp.s2_ptrs,
                            s.d_moe_gate as *mut c_void,
                            s.d_moe_group_scratch,
                            m, topk_u as i32, h, r_exp.inter,
                            r_exp.exp_start, r_exp.exp_count, tc.swiglu_limit, stream,
                        ),
                        "moe_sp4_mxfp4_w2_stage",
                    )?;
                    prof_mark!(prof, stream, p_moe);

                    // 5. Phase 7D: 3-Slice Unequal Ping-Pong Overlapped MXFP8 Reduce-Scatter + mHC Post + Next Pre!
                    //    For m_q=8192: slices [2432, 3328, 2432] -> 100% hides ALL 3 RS wire transfers behind
                    //    g1 (51ms > 47ms), g2+mhc0 (74ms > 65ms), and mhc1 (50ms > 47ms) with ZERO extra buffers!
                    let use_3slice_rs = {
                        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                        *ON.get_or_init(|| std::env::var("NAIZI_SP4_3SLICE_RS").map(|v| v != "0").unwrap_or(true))
                    } && h0_cfg == 0 && m_q >= 4096;
                    let my_local_buf = s.d_sub_out as *mut c_void;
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
                            r.rs_mxfp8_mhc_post_slice(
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
                    if use_3slice_rs {
                        let s0 = ((m_q * 3 / 10) + 15) & !15;
                        let s2 = s0;
                        let s1 = m_q - s0 - s2;
                        // Slice 0 gather -> TX slot a -> signal(s0) [seq = S+1]
                        cuda_check(
                            dgx_mxfp4_moe_gather_to_rs_mxfp8_slice(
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
                            dgx_mxfp4_moe_gather_to_rs_mxfp8_slice(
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
                            dgx_mxfp4_moe_gather_to_rs_mxfp8_slice(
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
                            dgx_mxfp4_moe_gather_to_rs_mxfp8_slice(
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
                            dgx_mxfp4_moe_gather_to_rs_mxfp8_slice(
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
                    // 4. 421.8-TFLOPS Swizzled 3-Stage m16n8k64 Atomic-Free Routed MoE -> d_sub_out[0..M] BF16!
                    cuda_check(
                        dgx_mxfp4_moe_prequant_mxfp4_to_bf16(
                            s.d_sp4_x_q4, s.d_sp4_x_sf, s.d_topk_ids, s.d_topk_wts,
                            r_exp.w1_ptrs, r_exp.s1_ptrs,
                            r_exp.w3_ptrs, r_exp.s3_ptrs,
                            r_exp.w2_ptrs, r_exp.s2_ptrs,
                            s.d_sub_out as *mut c_void, s.d_moe_gate as *mut c_void,
                            s.d_moe_group_scratch,
                            m, topk_u as i32, h, r_exp.inter,
                            r_exp.exp_start, r_exp.exp_count, tc.swiglu_limit, stream,
                        ),
                        "moe_sp4_mxfp4",
                    )?;
                    prof_mark!(prof, stream, p_moe);

                    // 5. 800GbE Direct-Target 2-Hop Reduce-Scatter + Register-Fused Shared MLP Add + mHC Post + Next Pre!
                    if can_fuse_next {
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
                        attn_pre_done = true;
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
                        attn_pre_done = false;
                    }
                    self.sp4_x_fp8_valid = false;
                }
        prof_mark!(prof, stream, p_rdma_ffn);
        std::mem::swap(&mut h4_cur, &mut h4_nxt);
        self.attn_pre_done = attn_pre_done;
        self.h4_cur = h4_cur;
        self.h4_nxt = h4_nxt;
        Ok(())
    }

    /// Phase 6b (Standard TP1/TP2/TP4): Router + Shared Expert + Routed MoE + Fused RDMA + Next-Layer Pre-Norm.
    ///
    /// # Safety
    /// MoE expert weight tables, scratch pools, and RDMA staging slabs must be valid on `self.stream`.
    #[inline]
    unsafe fn emit_moe_ffn_standard(
        &mut self,
        lw: &LayerExl3GpuWeights,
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
        let (h, sh_inter_local, has_dspark, m, m_half, my_start, peer_start, rs_active, yoco_keep, lagged_mhc, single_stream_fuse_small) = (
            self.h, self.sh_inter_local, self.has_dspark,
            self.m, self.m_half, self.my_start, self.peer_start, self.rs_active,
            self.yoco_keep, self.lagged_mhc, self.single_stream_fuse_small,
        );
        let mut aux_pending = self.aux_pending;
        let mut attn_pre_done = self.attn_pre_done;
        let mut h4_cur = self.h4_cur;
        let mut h4_nxt = self.h4_nxt;
        let prof = &mut self.prof;
        //2. MoE FFN sub-block with FUSED mHC Sinkhorn-20 + Pre-Collapse RMSNorm (skipped if already fused!)
            if !ffn_pre_done {
                cuda_check(
                    mz_mhc_sinkhorn20_pre_rmsnorm_bf16(
                        cublas, h4_cur as *const c_void, lw.hc_ffn_fn, lw.hc_ffn_scale, lw.hc_ffn_base,
                        s.d_mhc_mix_25, s.d_pre_mix, s.d_post_mix, s.d_comb_mix,
                        s.d_attn_pre, lw.ffn_norm as *const c_void, s.d_x_norm as *mut c_void,
                        m, h, tc.rms_norm_eps, tc.hc_eps, tc.hc_sinkhorn_iters as i32, stream,
                    ),
                    "mhc_ffn_fused_pre",
                )?;
                prof_mark!(prof, stream, p_mhc_pre);
            }
            //Pure-BF16 Shared+MoE Fusion for M > 1024 (deletes bf16_to_f32 epilogue + 240 MB/L FP32 DRAM!)
            let is_native_moe = matches!(lw.routed, RoutedExpertsWeight::MxFp4(_));
            let use_bf16_moe = !is_native_moe && m > 1024 && (h & 127) == 0 && (sh_inter_local & 127) == 0;
            let mut sh_already_done = false;
            //(KV-Source): 4-tier KV-source & boundary protection:
            //  0 = critical (L0, L1, L14 Engram, L38, L39) -> always 100% Full Top-6 when layer_protect >= 1
            //  2 = primary full-res L20 KV/Candidate feeder (L19) -> 100% Full Top-6 during prefill when layer_protect >= 2
            //  3 = secondary compressed KV feeders (L7->L8, L13->L14, L20) -> 100% Full Top-6 during prefill when layer_protect >= 3
            //  1 = non-feeder middle layers -> Entropy-Adaptive entropy-adaptive Top-P
            let allow_router_prune_base: i32 = if lid <= 1 || lid == 14 || lid >= 38 {
                0
            } else if lid + 1 == tc.candidate_source_layer_id {
                2
            } else if cfg.is_kv_src(lid + 1) || lid == tc.candidate_source_layer_id {
                3
            } else {
                1
            };
            // Bit 4 (16): multi-slot batch flag; Bit 5 (32): strict deterministic (T=0); Bit 6 (64): prefill mode (always TopP=1.0 -> 0-ULP across split batches!)
            let allow_router_prune: i32 = allow_router_prune_base
                | if !self.single_slot { 16 } else { 0 }
                | if self.strict_det { 32 } else { 0 }
                | if self.is_prefill_mode { 64 } else { 0 };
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
                    mz_moe_router_sqrtsoftplus_topk6_vl(
                        cublas,
                        s.d_x_norm.add(my_start * hu) as *const c_void,
                        lw.gate_w_bf16 as *const c_void, lw.gate_bias_f32,
                        lw.gate_bias_vl_f32, vl_mask,
                        s.d_router_logits,
                        s.d_topk_ids.add(my_start * topk_u),
                        s.d_topk_wts.add(my_start * topk_u),
                        m_half, h, tc.n_routed_experts as i32, topk_u as i32, tc.routed_scaling_factor, allow_router_prune, stream,
                    ),
                    "moe_router_rs",
                )?;
                let topk_bytes = (m_half as usize * topk_u * 4) as u32;
                let x_mxfp8_est = (m_half as usize) * (hu + (hu >> 5)) + (topk_bytes as usize) * 2 + 64;
                if use_bf16_moe && (hu & 31) == 0 && x_mxfp8_est <= 78 * 1024 * 1024 {
                    let (LinearWeight::Exl3(sw1), LinearWeight::Exl3(sw3), LinearWeight::Exl3(sw2)) =
                        (lw.shared_w1, lw.shared_w3, lw.shared_w2)
                    else {
                        return Err(anyhow!("RS shared_mlp BF16 path requires EXL3 weights"));
                    };
                    //Async Fused AllGather(d_x_norm MXFP8 + topk_ids + topk_wts) overlapped 100% behind shared_mlp(my_half)!
                    r.allgather_mxfp8_plus_raw_begin(
                        s.d_x_norm.add(my_start * hu) as *const c_void,
                        m_half,
                        h,
                        s.d_topk_ids.add(my_start * topk_u) as *const c_void,
                        topk_bytes,
                        s.d_topk_wts.add(my_start * topk_u) as *const c_void,
                        topk_bytes,
                        stream,
                    )?;
                    cuda_check(
                        dgx_exl3_shared_mlp_to_bf16_ex(
                            s.d_x_norm.add(my_start * hu) as *const c_void,
                            sw1.trellis, sw1.suh, sw1.svh,
                            sw3.trellis, sw3.suh, sw3.svh,
                            sw2.trellis, sw2.suh, sw2.svh,
                            s.d_sub_out.add(my_start * hu) as *mut c_void,
                            s.d_sh_gate as *mut c_void, s.d_sh_up as *mut c_void,
                            m_half, h, sh_inter_local, sw1.rate_x2, sw1.codebook, tc.swiglu_limit, stream,
                        ),
                        "shared_mlp_my_bf16_fused",
                    )?;
                    r.allgather_mxfp8_plus_raw_finish(
                        s.d_x_norm.add(peer_start * hu) as *mut c_void,
                        m_half,
                        h,
                        s.d_topk_ids.add(peer_start * topk_u) as *mut c_void,
                        topk_bytes,
                        s.d_topk_wts.add(peer_start * topk_u) as *mut c_void,
                        topk_bytes,
                        stream,
                    )?;
                    cuda_check(
                        dgx_exl3_shared_mlp_to_bf16_ex(
                            s.d_x_norm.add(peer_start * hu) as *const c_void,
                            sw1.trellis, sw1.suh, sw1.svh,
                            sw3.trellis, sw3.suh, sw3.svh,
                            sw2.trellis, sw2.suh, sw2.svh,
                            s.d_sub_out.add(peer_start * hu) as *mut c_void,
                            s.d_sh_gate as *mut c_void, s.d_sh_up as *mut c_void,
                            m_half, h, sh_inter_local, sw1.rate_x2, sw1.codebook, tc.swiglu_limit, stream,
                        ),
                        "shared_mlp_peer_bf16_fused",
                    )?;
                    sh_already_done = true;
                } else {
                    //+: MXFP8 Wire-Compressed 2-Half Pipelined AllGather for d_x_norm (33.5 -> 17.3 MB!)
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
                }
            } else {
                let vl_mask = if s.active_image_mask.load(std::sync::atomic::Ordering::Relaxed) {
                    s.d_image_mask as *const u8
                } else {
                    std::ptr::null()
                };
                cuda_check(
                    mz_moe_router_sqrtsoftplus_topk6_vl(
                        cublas, s.d_x_norm as *const c_void, lw.gate_w_bf16 as *const c_void, lw.gate_bias_f32,
                        lw.gate_bias_vl_f32, vl_mask,
                        s.d_router_logits, s.d_topk_ids, s.d_topk_wts,
                        m, h, tc.n_routed_experts as i32, tc.num_experts_per_tok as i32, tc.routed_scaling_factor, allow_router_prune, stream,
                    ),
                    "moe_router",
                )?;
            }

            if use_bf16_moe {
                if !sh_already_done {
                    let (LinearWeight::Exl3(sw1), LinearWeight::Exl3(sw3), LinearWeight::Exl3(sw2)) =
                        (lw.shared_w1, lw.shared_w3, lw.shared_w2)
                    else {
                        return Err(anyhow!("BF16 shared_mlp path requires EXL3 weights"));
                    };
                    cuda_check(
                        dgx_exl3_shared_mlp_to_bf16_ex(
                            s.d_x_norm as *const c_void,
                            sw1.trellis, sw1.suh, sw1.svh,
                            sw3.trellis, sw3.suh, sw3.svh,
                            sw2.trellis, sw2.suh, sw2.svh,
                            s.d_sub_out as *mut c_void,
                            s.d_sh_gate as *mut c_void, s.d_sh_up as *mut c_void,
                            m, h, sh_inter_local, sw1.rate_x2, sw1.codebook, tc.swiglu_limit, stream,
                        ),
                        "shared_mlp_bf16_fused",
                    )?;
                }
                prof_mark!(prof, stream, p_rtr_sh);

                let mut ffn_zc_first_slice: i32 = 0;
                let RoutedExpertsWeight::Exl3(ref r_exp) = lw.routed else {
                    return Err(anyhow!("BF16 MoE path requires EXL3 routed experts"));
                };
                let ffn_defer_gather = rs_active && rdma.is_some() && s.d_sub_out_zc_off.is_some() && m_half >= 1024;
                if ffn_defer_gather {
                    let hu = tc.hidden_size;
                    let topk_i = tc.num_experts_per_tok as i32;
                    let r = rdma.ok_or_else(|| anyhow!("RDMA fabric required"))?;
                    let zc_peer_off = s.d_sub_out_zc_off.ok_or_else(|| anyhow!("Missing zero-copy RDMA staging offset"))? + (peer_start * hu * 2) as u64;
                    let first_slice = if m_half >= 4096 { 2560 } else { ((m_half / 2) + 15) & !15 };
                    cuda_check(
                        dgx_exl3_moe_ep2_batched_forward_bf16_defer_gather(
                            s.d_x_norm as *const c_void, s.d_topk_ids, s.d_topk_wts,
                            r_exp.w1_trellis_ptrs, r_exp.w1_suh_ptrs, r_exp.w1_svh_ptrs,
                            r_exp.w3_trellis_ptrs, r_exp.w3_suh_ptrs, r_exp.w3_svh_ptrs,
                            r_exp.w2_trellis_ptrs, r_exp.w2_suh_ptrs, r_exp.w2_svh_ptrs,
                            s.d_sub_out as *mut c_void, s.d_moe_gate as *mut c_void, s.d_moe_up as *mut c_void,
                            m, topk_i, h, sh_inter_local,
                            r_exp.exp_start, r_exp.exp_count, r_exp.rate_x2, r_exp.codebook, tc.swiglu_limit, stream,
                        ),
                        "tp2_moe_bf16_defer",
                    )?;
                    //Gather peer_half FIRST into Zero-Copy RDMA slab -> kick Slice 0 -> overlap my_half gather behind wire!
                    cuda_check(
                        dgx_exl3_blackwell_moe_gather_bf16_range(
                            s.d_sub_out as *mut c_void, s.d_topk_wts,
                            m * topk_i, peer_start as i32, m_half, topk_i, h, stream,
                        ),
                        "moe_gather_peer",
                    )?;
                    r.kick_zerocopy(zc_peer_off, (first_slice as usize * hu) as u32, stream)?;
                    ffn_zc_first_slice = first_slice;
                    cuda_check(
                        dgx_exl3_blackwell_moe_gather_bf16_range(
                            s.d_sub_out as *mut c_void, s.d_topk_wts,
                            m * topk_i, my_start as i32, m_half, topk_i, h, stream,
                        ),
                        "moe_gather_my",
                    )?;
                } else {
                    cuda_check(
                        dgx_exl3_moe_ep2_batched_forward_bf16(
                            s.d_x_norm as *const c_void, s.d_topk_ids, s.d_topk_wts,
                            r_exp.w1_trellis_ptrs, r_exp.w1_suh_ptrs, r_exp.w1_svh_ptrs,
                            r_exp.w3_trellis_ptrs, r_exp.w3_suh_ptrs, r_exp.w3_svh_ptrs,
                            r_exp.w2_trellis_ptrs, r_exp.w2_suh_ptrs, r_exp.w2_svh_ptrs,
                            s.d_sub_out as *mut c_void, s.d_moe_gate as *mut c_void, s.d_moe_up as *mut c_void,
                            m, tc.num_experts_per_tok as i32, h, sh_inter_local,
                            r_exp.exp_start, r_exp.exp_count, r_exp.rate_x2, r_exp.codebook, tc.swiglu_limit, stream,
                        ),
                        "tp2_moe_bf16",
                    )?;
                }
                prof_mark!(prof, stream, p_moe);
                let _ = ffn_zc_first_slice;
            } else {
                //FUSED Shared Expert MLP -> directly overwrites d_moe_accum_f32 (NO cudaMemsetAsync!)
                match (lw.shared_w1, lw.shared_w3, lw.shared_w2) {
                    (LinearWeight::Exl3(sw1), LinearWeight::Exl3(sw3), LinearWeight::Exl3(sw2)) => {
                        cuda_check(
                            dgx_exl3_shared_mlp_to_f32_ex(
                                s.d_x_norm as *const c_void,
                                sw1.trellis, sw1.suh, sw1.svh,
                                sw3.trellis, sw3.suh, sw3.svh,
                                sw2.trellis, sw2.suh, sw2.svh,
                                s.d_moe_accum_f32,
                                s.d_sh_gate as *mut c_void, s.d_sh_up as *mut c_void, s.d_a_had, s.d_splitk,
                                m, h, sh_inter_local, sw1.rate_x2, sw1.codebook, tc.swiglu_limit, stream,
                            ),
                            "shared_mlp_fused",
                        )?;
                    }
                    (LinearWeight::MxFp8(sw1), LinearWeight::MxFp8(sw3), LinearWeight::MxFp8(sw2)) => {
                        cuda_check(
                            dgx_mxfp8_shared_mlp_to_f32(
                                s.d_x_norm as *const c_void,
                                sw1.w, sw1.s, sw3.w, sw3.s, sw2.w, sw2.s,
                                s.d_moe_accum_f32,
                                s.d_sh_gate as *mut c_void, s.d_sh_up as *mut c_void,
                                m, h, sh_inter_local, tc.swiglu_limit, stream,
                            ),
                            "shared_mlp_mxfp8",
                        )?;
                    }
                    _ => return Err(anyhow!("Mismatched shared MLP weight backends")),
                }
                prof_mark!(prof, stream, p_rtr_sh);

                //FUSED TP-Sharded Routed Experts (384 experts -> 0% straggler imbalance!)
                match lw.routed {
                    RoutedExpertsWeight::Exl3(ref r_exp) => {
                        cuda_check(
                            dgx_exl3_moe_ep2_batched_forward_v2(
                                s.d_x_norm as *const c_void, s.d_topk_ids, s.d_topk_wts,
                                r_exp.w1_trellis_ptrs, r_exp.w1_suh_ptrs, r_exp.w1_svh_ptrs,
                                r_exp.w3_trellis_ptrs, r_exp.w3_suh_ptrs, r_exp.w3_svh_ptrs,
                                r_exp.w2_trellis_ptrs, r_exp.w2_suh_ptrs, r_exp.w2_svh_ptrs,
                                s.d_moe_accum_f32, s.d_moe_gate as *mut c_void, s.d_moe_up as *mut c_void,
                                s.d_moe_group_scratch, s.d_splitk,
                                m, tc.num_experts_per_tok as i32, h, sh_inter_local,
                                r_exp.exp_start, r_exp.exp_count, r_exp.rate_x2, r_exp.codebook, tc.swiglu_limit, stream,
                            ),
                            "tp2_moe",
                        )?;
                    }
                    RoutedExpertsWeight::MxFp4(ref r_exp) => {
                        let topk_flags = (tc.num_experts_per_tok as i32) | if self.strict_det { 1 << 16 } else { 0 };
                        cuda_check(
                            dgx_mxfp4_moe_ep_batched_forward(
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
                    }
                }
                prof_mark!(prof, stream, p_moe);
            }

            //FUSED Dual-Rail RoCE ReduceScatter/AllReduce + mHC Post-Combine (+ NEXT Layer Attn mHC Pre-RMSNorm!)
            let ffn_in_ptr = if use_bf16_moe { s.d_sub_out as *const c_void } else { s.d_moe_accum_f32 as *const c_void };
            let ffn_in_f32 = !use_bf16_moe;
            if let Some(r) = rdma {
                let next_lid = lid + 1;
                let can_fuse_next = m >= 32
                    && (local_lid + 1) < w.layers.len()
                    && !(use_engram && cfg.engram_idx(next_lid).is_some() && w.layers[local_lid + 1].engram.is_some())
                    && !(has_dspark && (37..=39).contains(&next_lid));
                if rs_active {
                    let hu = tc.hidden_size;
                    let send_p = s.d_sub_out.add(peer_start * hu) as *const c_void;
                    let my_p = s.d_sub_out.add(my_start * hu) as *const c_void;
                    let ffn_first_slice = if use_bf16_moe && s.d_sub_out_zc_off.is_some() && m_half >= 1024 {
                        if m_half >= 4096 { 2560 } else { ((m_half / 2) + 15) & !15 }
                    } else {
                        0
                    };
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
                                zc_peer_off, ffn_first_slice, my_p,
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
                                zc_peer_off, ffn_first_slice, my_p,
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
                        && !(use_engram && cfg.engram_idx(next_lid).is_some() && w.layers[local_lid + 1].engram.is_some())
                        && !(has_dspark && (37..=39).contains(&next_lid));
                    if lagged_mhc && self.l2_prefetch && (local_lid + 1) < w.layers.len() {
                        // Gentle 4-CTA L2 prefetch of ONLY next-layer wq_a during FFN RDMA flight!
                        let lw_next = &w.layers[local_lid + 1];
                        let (wqa_ptr, wqa_bytes) = match lw_next.wq_a {
                            LinearWeight::Exl3(e) => (
                                e.trellis as *const c_void,
                                ((e.k as usize) * (e.n as usize) * (e.rate_x2 as usize)) >> 4,
                            ),
                            LinearWeight::MxFp8(f) => (
                                f.w as *const c_void,
                                (f.k as usize) * (f.n as usize),
                            ),
                        };
                        cuda_check(cudaEventRecord(aux_start_ev, stream), "rec aux_start pf_attn")?;
                        cuda_check(cudaStreamWaitEvent(aux_stream, aux_start_ev, 0), "wait aux_start pf_attn")?;
                        cuda_check(
                            dgx_l2_prefetch_3ptrs(
                                wqa_ptr, wqa_bytes,
                                std::ptr::null(), 0,
                                std::ptr::null(), 0,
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
                    //On Layer 19 with yoco_keep==0, Layer 20 only reads d_x_norm -> skip 335.5 MB out_h4 write!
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
                if !use_bf16_moe {
                    cuda_check(
                        dgx_combine_f32_bf16_to_bf16(s.d_moe_accum_f32, std::ptr::null(), s.d_sub_out as *mut c_void, m * h, stream),
                        "f32_to_bf16",
                    )?;
                }
                cuda_check(
                    mz_mhc_post_combine_bf16(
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
                    mz_mhc_sinkhorn20_bf16(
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
                    mz_mhc_sinkhorn20_bf16(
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

    /// Phase 7: Final mHC collapse RMSNorm + TP2 Vocab-Sharded EXL3 LM-Head (`Top64`/`Argmax`/`Logits`).
    ///
    /// # Safety
    /// `self.w.head` and `self.s.d_logits_local` must be valid for `self.m` rows.
    #[inline]
    unsafe fn emit_final_lm_head(&mut self, layer_hi: usize, head_mode: HeadMode) -> Result<()> {
        let (w, s, rdma, cfg, stream, h, m, h4_cur) =
            (self.w, self.s, self.rdma, self.cfg, self.stream, self.h, self.m, self.h4_cur);
        let tc = &cfg.text_config;
        if layer_hi < w.layers.len() || !w.has_head || head_mode == HeadMode::PrefillOnly {
            return Ok(());
        }

        //3. Final Collapse + RMSNorm + TP2 Vocab-Sharded EXL3 LM Head
        let mu = m as usize;
        cuda_check(
            mz_mhc_pre_collapse_rmsnorm_bf16(
                h4_cur as *const c_void, s.d_pre_mix, w.final_norm as *const c_void,
                s.d_x_norm as *mut c_void, m, h, tc.rms_norm_eps, stream,
            ),
            "final_norm",
        )?;

        let emit_head_proj = |x_ptr: *const c_void, rows: i32, cert_k: i32, tag: &str| -> Result<()> {
            match w.head {
                HeadWeight::Exl3(hd) => {
                    if cert_k > 0 && self.head_cert2 && rows <= 8 && hd.rate_x2 == 12 && hd.codebook == 2 {
                        cuda_check(
                            dgx_exl3_head_cert2_linear(
                                x_ptr, hd.trellis, hd.suh, hd.svh,
                                s.d_logits_local, s.d_a_had,
                                rows, hd.n, hd.k, hd.rate_x2, hd.codebook, cert_k, stream,
                            ),
                            tag,
                        )
                    } else {
                        cuda_check(
                            dgx_exl3_linear_bf16_ex(
                                x_ptr, hd.trellis, hd.suh, hd.svh,
                                s.d_logits_local as *mut c_void, s.d_a_had, std::ptr::null_mut(),
                                rows, hd.n, hd.k, hd.rate_x2, hd.codebook, 1, 0, 1.0, stream,
                            ),
                            tag,
                        )
                    }
                }
                HeadWeight::Bf16 { w: hw, n, k } => cuda_check(
                    dgx_bf16_head_linear_f32(
                        self.cublas, x_ptr, hw as *const c_void, s.d_logits_local, rows, n, k, stream,
                    ),
                    tag,
                ),
            }
        };

        match head_mode {
            HeadMode::PrefillOnly => {}
            HeadMode::LastLogits => {
                let last_row = s.d_x_norm.add((mu - 1) * tc.hidden_size);
                emit_head_proj(last_row as *const c_void, 1, 0, "lm_head_last")?;
            }
            HeadMode::AllRowsArgmax => {
                if mu > MAX_HEAD_ROWS {
                    return Err(anyhow!("AllRowsArgmax batch M={} exceeds MAX_HEAD_ROWS={}", mu, MAX_HEAD_ROWS));
                }
                emit_head_proj(s.d_x_norm as *const c_void, m, 1, "lm_head_all_argmax")?;
                cuda_check(
                    mz_argmax_rows_f32(
                        s.d_logits_local, s.d_argmax_part as *mut c_void, s.d_argmax_local as *mut c_void,
                        m, w.vocab_local as i32, w.vocab_start as i32, stream,
                    ),
                    "argmax_rows",
                )?;
                if let Some(r) = rdma {
                    r.argmax_2rank(s.d_argmax_local as *const c_void, s.d_global_argmax_ids, m, stream)?;
                } else {
                    cuda_check(
                        dgx_argmax_extract_ids_1rank(s.d_argmax_local as *const c_void, s.d_global_argmax_ids, m, stream),
                        "argmax_1rank",
                    )?;
                }
            }
            HeadMode::AllRowsLogits => {
                if mu > MAX_HEAD_ROWS {
                    return Err(anyhow!("AllRowsLogits batch M={} exceeds MAX_HEAD_ROWS={}", mu, MAX_HEAD_ROWS));
                }
                emit_head_proj(s.d_x_norm as *const c_void, m, 0, "lm_head_all_logits")?;
            }
            HeadMode::AllRowsTop64 => {
                if mu > MAX_HEAD_ROWS {
                    return Err(anyhow!("AllRowsTop64 batch M={} exceeds MAX_HEAD_ROWS={}", mu, MAX_HEAD_ROWS));
                }
                emit_head_proj(s.d_x_norm as *const c_void, m, 64, "lm_head_all_top64")?;
                cuda_check(
                    mz_top64_rows_f32(
                        s.d_logits_local, s.d_argmax_part as *mut c_void,
                        m, w.vocab_local as i32, w.vocab_start as i32, stream,
                    ),
                    "top64_rows",
                )?;
            }
        }
        Ok(())
    }
}

pub(crate) fn emit_40_layers_and_head(
    w: &FullModelGpuWeights,
    s: &GpuScratch,
    rdma: Option<&DualRailRdmaAllReduce>,
    cfg: &ModelConfig,
    cublas: CublasHandle,
    stream: CudaStream,
    aux_stream: CudaStream,
    aux_start_ev: CudaEvent,
    aux_done_ev: CudaEvent,
    m_in: i32,
    use_engram: bool,
    head_mode: HeadMode,
    yoco_keep: i32,
    yoco_swa_min_pos: i32,
    rs_half_staged: bool,
    single_slot: bool,
    max_batch_pos: i32,
    layer_lo: usize,
    layer_hi: usize,
) -> Result<()> {
    let tc = &cfg.text_config;
    let h = tc.hidden_size as i32;
    let sh_inter_local = (tc.moe_intermediate_size / w.world_size) as i32;
    let rs_active = will_row_shard_prefill(w.world_size == 2 && rdma.is_some(), w.layer_start, m_in, h, sh_inter_local, yoco_keep);
    let has_sp4_weights = w.layers.first().map(|l| l.sp4_full.is_some()).unwrap_or(false);
    let sp4_active = will_sp4_prefill(w.world_size, has_sp4_weights, rdma.is_some(), w.layer_start, m_in, yoco_keep, single_slot);
    let m_half = m_in / 2;
    let m_q = m_in / 4;
    let prof_env = *PROF_ENV_ENABLED.get_or_init(|| {
        std::env::var("NAIZI_PROFILE").map(|v| v == "1").unwrap_or(false)
    });
    let prof_dec = std::env::var("NAIZI_PROFILE_DEC").map(|v| v == "1").unwrap_or(false)
        || (w.rank == 0 && std::path::Path::new("/tmp/naizi_prof").exists());
    let prof_on = layer_lo == 0
        && layer_hi >= w.layers.len()
        && ((prof_env && m_in >= 1024) || (w.rank == 0 && prof_dec && m_in <= 192));
    let lagged_mhc_env = *LAGGED_MHC_CFG.get_or_init(|| {
        std::env::var("NAIZI_LAGGED_MHC").map(|v| v != "0").unwrap_or(true)
    });
    let lagged_mhc_max_m: i32 = *LAGGED_MHC_MAX_M_CFG.get_or_init(|| {
        std::env::var("NAIZI_LAGGED_MHC_MAX_M").ok().and_then(|v| v.parse().ok()).unwrap_or(192)
    });
    let lagged_mhc = lagged_mhc_env && rdma.is_some() && !aux_stream.is_null() && m_in <= lagged_mhc_max_m && w.layer_start == 0;
    let fuse_mhc_small_env = *FUSE_MHC_SMALL_CFG.get_or_init(|| {
        std::env::var("NAIZI_FUSE_MHC_SMALL").map(|v| v != "0").unwrap_or(true)
    });
    let single_stream_fuse_small = fuse_mhc_small_env && rdma.is_some() && !lagged_mhc && m_in >= 2 && m_in <= 31 && w.layer_start == 0;
    let split_qkv_decode = *SPLIT_QKV_CFG.get_or_init(|| {
        std::env::var("NAIZI_SPLIT_QKV").map(|v| v == "1").unwrap_or(false)
    }) && !rs_active && m_in <= 16 && rdma.is_some() && w.world_size == 2;
    let l2_prefetch = *L2_PREFETCH_CFG.get_or_init(|| {
        std::env::var("NAIZI_L2_PREFETCH").map(|v| v == "1").unwrap_or(false)
    }) && !rs_active && !aux_stream.is_null() && m_in <= 32;
    let head_cert2 = *HEAD_CERT2_CFG.get_or_init(|| {
        std::env::var("NAIZI_HEAD_CERT2").map(|v| v == "1").unwrap_or(false)
    });

    // SAFETY: `dgx_exl3_blackwell_prefill_mode` reads immutable static mode flag; all GPU pointers
    // inside `w` and `s` are allocated for at least `m_in` tokens on the active CUDA device.
    unsafe {
        let mut ctx = ForwardCtx {
            w,
            s,
            rdma,
            cfg,
            cublas,
            stream,
            aux_stream,
            aux_start_ev,
            aux_done_ev,
            h,
            h_local: (tc.num_attention_heads / w.world_size) as i32,
            g_local: (tc.o_groups / w.world_size) as i32,
            sh_inter_local,
            head_dim: tc.head_dim as i32,
            rope_dim: tc.qk_rope_head_dim as i32,
            has_dspark: w.dspark.is_some(),
            local_num_layers: w.layer_end - w.layer_start,
            bw_mode: dgx_exl3_blackwell_prefill_mode(),
            m: m_in,
            m_half,
            m_q,
            my_start: if sp4_active { w.rank * (m_q as usize) } else if w.rank == 0 { 0 } else { m_half as usize },
            peer_start: if w.rank == 0 { m_half as usize } else { 0 },
            rs_active,
            sp4_active,
            rs_half_staged,
            single_slot,
            strict_det: !matches!(head_mode, HeadMode::AllRowsTop64),
            is_prefill_mode: !matches!(head_mode, HeadMode::AllRowsArgmax | HeadMode::AllRowsTop64),
            max_batch_pos,
            yoco_keep,
            yoco_swa_min_pos,
            lagged_mhc,
            single_stream_fuse_small,
            split_qkv_decode,
            l2_prefetch,
            head_cert2,
            aux_pending: false,
            attn_pre_done: false,
            sp4_x_fp8_valid: false,
            h4_cur: s.d_h4_a,
            h4_nxt: s.d_h4_b,
            prof: ForwardProfiler::new(prof_on),
        };

        if w.layer_start == 0 && layer_lo == 0 {
            if ctx.sp4_active {
                cuda_check(
                    mz_expand_embed_mhc4_bf16(
                        s.d_x_norm.add(ctx.my_start * tc.hidden_size) as *const c_void,
                        ctx.h4_cur as *mut c_void, s.d_pre_mix, ctx.m_q, ctx.h, stream,
                    ),
                    "expand_embed_mhc4_sp4",
                )?;
            } else if ctx.rs_active {
                cuda_check(
                    mz_expand_embed_mhc4_bf16(
                        s.d_x_norm.add(ctx.my_start * tc.hidden_size) as *const c_void,
                        ctx.h4_cur as *mut c_void, s.d_pre_mix, ctx.m_half, ctx.h, stream,
                    ),
                    "expand_embed_mhc4_rs",
                )?;
            } else {
                cuda_check(
                    mz_expand_embed_mhc4_bf16(
                        s.d_x_norm as *const c_void, ctx.h4_cur as *mut c_void, s.d_pre_mix, ctx.m, ctx.h, stream,
                    ),
                    "expand_embed_mhc4",
                )?;
            }
        }
        if ctx.prof.on {
            cuda_check(cudaStreamSynchronize(stream), "prof start")?;
            ctx.prof.p_t = Instant::now();
        }

        let l_end = layer_hi.min(w.layers.len());
        for local_lid in layer_lo..l_end {
            let lid = w.layer_start + local_lid;
            let lw = &w.layers[local_lid];
            let ratio = tc.compress_ratios[lid] as i32;
            let kv_src_idx = cfg.kv_src_idx(lid);
            let is_kv_src = cfg.is_kv_src(lid);
            let is_idx_src = cfg.is_index_src(lid);
            let freqs = if ratio > 0 { w.inv_freqs_comp } else { w.inv_freqs_swa };

            ctx.emit_engram_and_taps(lw, lid, use_engram)?;
            let yoco_l20_kv_done = match ctx.emit_attn_pre_and_yoco_l20(lw, lid, ratio, kv_src_idx, is_kv_src, is_idx_src)? {
                YocoStep::EarlyExit => return Ok(()),
                YocoStep::Continue { yoco_l20_kv_done } => yoco_l20_kv_done,
            };
            let (use_fused_csa_woa, sp2_attn) = ctx.emit_qkv_projections(lw, lid, freqs)?;
            ctx.emit_csa2_compressor_and_indexer(lw, lid, ratio, kv_src_idx, is_kv_src, is_idx_src, yoco_l20_kv_done, sp2_attn)?;
            let ffn_pre_done = ctx.emit_csa2_attn_o_proj_rdma(lw, local_lid, lid, ratio, kv_src_idx, freqs, use_fused_csa_woa, sp2_attn)?;
            ctx.emit_moe_ffn_and_rdma(lw, local_lid, lid, use_engram, ffn_pre_done)?;
        }

        if ctx.aux_pending {
            cuda_check(cudaStreamWaitEvent(stream, aux_done_ev, 0), "wait aux end")?;
        }
        ctx.prof.report(m_in, ctx.m);
        ctx.emit_final_lm_head(layer_hi, head_mode)?;
    }
    Ok(())
}
