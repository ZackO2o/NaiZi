//! 40-Layer DeepSeek-V4.1-Flash Forward Emitter (Blackwell sm_121a Native MXFP8 + MXFP4 + BF16 + SP4 + YOCO + 8Q/CTA Indexer).
//!
//! Structured as a zero-overhead `ForwardCtx` state machine split into 7 cohesive phase emitters:
//! 1. `emit_engram_and_taps` (Engram L1/L14 injection + DSpark taps)
//! 2. `emit_attn_pre_and_yoco_l20` (mHC Pre-RMSNorm + YOCO L20 compaction + CED L25..39 cone decay)
//! 3. `emit_qkv_projections` (SP4 / Split-QKV / Fused-QKV projections + RoPE)
//! 4. `emit_csa2_compressor_and_indexer` (CSA2 compression + 8Q/CTA 1-pass MXFP4 Indexer)
//! 5. `emit_csa2_attn_o_proj_rdma` (CSA2 Sparse+SWA Attention + wo_a/wo_b + Zero-Copy RDMA + mHC Post)
//! 6. `emit_moe_ffn_and_rdma` (Router + Shared Expert + Routed MoE + Zero-Copy RDMA + Next-Attn Fusion)
//! 7. `emit_final_lm_head` (Final RMSNorm + Vocab-Sharded BF16 LM-Head)

use crate::loader::{
    EngramWkvWeight, FullModelGpuWeights, HeadWeight, LayerGpuWeights, LinearWeight,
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
static FUSE_MHC_SMALL_CFG: OnceLock<bool> = OnceLock::new();
static PROF_ENV_ENABLED: OnceLock<bool> = OnceLock::new();
static L2_PREFETCH_CFG: OnceLock<bool> = OnceLock::new();
static DSPARK_TAP_AFTER_CFG: OnceLock<bool> = OnceLock::new();

#[inline]
fn dspark_tap_after_layer() -> bool {
    *DSPARK_TAP_AFTER_CFG.get_or_init(|| {
        std::env::var("NAIZI_TAP_AFTER").map(|v| v == "1").unwrap_or(false)
    })
}

struct ForwardProfiler {
    on: bool,
    p_engram: f64,
    p_mhc_pre: f64,
    p_attn_lin: f64,
    p_qkv_gemm: f64,
    p_qkv_ag: f64,
    p_wqb: f64,
    p_rope_q: f64,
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
    p_head: f64,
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
            p_qkv_gemm: 0.0,
            p_qkv_ag: 0.0,
            p_wqb: 0.0,
            p_rope_q: 0.0,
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
            p_head: 0.0,
            p_swa_layers: [0.0; 20],
            p_t: Instant::now(),
        }
    }

    fn report(&self, m_in: i32, m: i32) {
        if !self.on {
            return;
        }
        let attn_lin = self.p_attn_lin + self.p_qkv_gemm + self.p_qkv_ag + self.p_wqb + self.p_rope_q + self.p_swa_ag + self.p_wo_ab;
        let rdma_ffn = self.p_rdma_ffn + self.p_ag4_fin + self.p_g0 + self.p_sig0 + self.p_g1 + self.p_rs_wait;
        let tot = self.p_engram + self.p_mhc_pre + attn_lin + self.p_csa_idx
            + self.p_csa_attn + self.p_rdma_attn + self.p_rtr_sh + self.p_moe + rdma_ffn + self.p_head;
        eprintln!(
            "[40L-PROF M={}->{}] TOT={:.2}ms ({:.1} tok/s) | moe={:.2} | attn={:.2}(qkv={:.2},ag={:.2},wqb={:.2},rp={:.2},wo={:.2},swa={:.2},rem={:.2}) | csa={:.2} | idx={:.2} | post_a={:.2} | post_f={:.2} | rtr+sh={:.2} | eng={:.2} | head={:.2}",
            m_in, m, tot, (m_in as f64) * 1000.0 / tot.max(1e-6),
            self.p_moe,
            attn_lin, self.p_qkv_gemm, self.p_qkv_ag, self.p_wqb, self.p_rope_q, self.p_wo_ab, self.p_swa_ag, self.p_attn_lin,
            self.p_csa_attn, self.p_csa_idx, self.p_rdma_attn, rdma_ffn, self.p_rtr_sh, self.p_engram, self.p_head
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


mod attn;
mod moe_sp4;
mod moe_std;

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
    max_batch_pos: i32,
    yoco_keep: i32,
    yoco_swa_min_pos: i32,
    lagged_mhc: bool,
    single_stream_fuse_small: bool,
    l2_prefetch: bool,
    aux_pending: bool,
    idx_overlapped_pending: bool,
    attn_pre_done: bool,
    sp4_x_fp8_valid: bool,
    h4_cur: *mut u16,
    h4_nxt: *mut u16,
    prof: ForwardProfiler,
}

impl<'a> ForwardCtx<'a> {
    /// Engram L1/L14 residual injection & DSpark multi-layer hidden taps.
    ///
    /// # Safety
    /// Caller guarantees all device pointers inside `self.w` and `self.s` are valid for `self.m` rows
    /// on the active CUDA device and synchronized with `self.stream`.
    #[inline]
    unsafe fn emit_engram_and_taps(
        &mut self,
        lw: &LayerGpuWeights,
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
            // Replicated Full-K 6144 Native Block-32 FP8 Engram (layers 1 & 14, 2x/4x Row-Sharded in Prefill)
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
                        EngramWkvWeight::Fp8 { w: w_ptr, s: s_ptr } => {
                            // TP4 Quarter-N Split Engram WKV for non-SP4 chunks up to M <= 512 (150 MiB -> 37.5 MiB/node, bit-exact)
                            if !rs_active && !sp4_active && eng_m <= 512 && w.world_size == 4 && rdma.is_some() {
                                let r = rdma.ok_or_else(|| anyhow!("RDMA fabric required"))?;
                                let n_q = 6400usize;
                                let k_u = eng_k_full as usize;
                                let w_sub = w_ptr.add(w.rank * n_q * k_u);
                                let s_sub = s_ptr.add(w.rank * (n_q >> 5) * (k_u >> 5));
                                let chunk_elems = (eng_m as usize) * n_q;
                                let my_out = s.d_engram_kv.add(w.rank * chunk_elems);
                                if eng_m <= 192 {
                                    cuda_check(
                                        naizi_mxfp8_linear_bf16_ex(
                                            eng_in_ptr, w_sub, s_sub,
                                            my_out as *mut c_void,
                                            eng_m, n_q as i32, eng_k_full, 0, 0, stream,
                                        ),
                                        "engram wkv mxfp8 tp4 split",
                                    )?;
                                } else {
                                    cuda_check(
                                        naizi_fp8_block32_mxfp8_linear_bf16(
                                            eng_in_ptr, w_sub, s_sub,
                                            my_out as *mut c_void,
                                            eng_m, n_q as i32, eng_k_full, stream,
                                        ),
                                        "engram wkv mxfp8 tp4 split cublaslt",
                                    )?;
                                }
                                r.allgather_bf16_4rank(
                                    my_out as *const c_void,
                                    s.d_engram_kv as *mut c_void,
                                    chunk_elems as u32,
                                    stream,
                                )?;
                                eng_split_tp4 = true;
                            } else if eng_m > 192 {
                                // Native Blackwell MXFP8 cuBLASLt for Prefill M > 192 (keep M <= 192 Graph-capture safe)
                                cuda_check(
                                    naizi_fp8_block32_mxfp8_linear_bf16(
                                        eng_in_ptr, w_ptr, s_ptr,
                                        s.d_engram_kv as *mut c_void,
                                        eng_m, 25600, eng_k_full, stream,
                                    ),
                                    "engram wkv mxfp8",
                                )?;
                            } else if !rs_active && eng_m <= 128 && w.world_size == 2 && rdma.is_some() {
                                // TP2 Half-N Split Decode Engram WKV (150 MiB -> 75 MiB/node, bit-exact)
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
                                    naizi_fp8_linear_bf16(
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
                            } else {
                                cuda_check(
                                    naizi_mxfp8_linear_bf16_ex(
                                        eng_in_ptr, w_ptr, s_ptr,
                                        s.d_engram_kv as *mut c_void,
                                        eng_m, 25600, eng_k_full, 0, 0, stream,
                                    ),
                                    "engram wkv mxfp8",
                                )?;
                            }
                        }
                        EngramWkvWeight::Bf16(w_bf16) => {
                            if !rs_active && eng_m <= 128 && w.world_size == 2 && rdma.is_some() {
                                // TP2 Half-N Split Decode BF16 Engram WKV (315 MiB -> 157.5 MiB/node read, bit-exact)
                                let r = rdma.ok_or_else(|| anyhow!("RDMA fabric required"))?;
                                let n_half = 12800usize;
                                let k_u = eng_k_full as usize;
                                let w_sub = w_bf16.add(w.rank * n_half * k_u);
                                let chunk_elems = (eng_m as usize) * n_half;
                                let my_out = s.d_engram_kv.add(w.rank * chunk_elems);
                                let peer_out = s.d_engram_kv.add((1 - w.rank) * chunk_elems);
                                cuda_check(
                                    naizi_bf16_linear(
                                        cublas,
                                        eng_in_ptr,
                                        w_sub as *const c_void,
                                        my_out as *mut c_void,
                                        eng_m, n_half as i32, eng_k_full, 0, stream,
                                    ),
                                    "engram wkv bf16 tp2 split",
                                )?;
                                r.allgather_bf16(
                                    my_out as *const c_void,
                                    peer_out as *mut c_void,
                                    chunk_elems as u32,
                                    stream,
                                )?;
                                eng_split_tp2 = true;
                            } else {
                                cuda_check(
                                    naizi_bf16_linear(
                                        cublas,
                                        eng_in_ptr,
                                        w_bf16 as *const c_void,
                                        s.d_engram_kv as *mut c_void,
                                        eng_m, 25600, eng_k_full, 0, stream,
                                    ),
                                    "engram wkv bf16",
                                )?;
                            }
                        }
                    }
                    if eng_split_tp4 {
                        cuda_check(
                            naizi_engram_gate_add_split4_bf16(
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
                            naizi_engram_gate_add_split_bf16(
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
                            naizi_engram_gate_add_bf16(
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

            // Legacy pre-layer DSpark taps (only when NAIZI_TAP_AFTER=0; default captures post-layer outputs of L37..L39).
            if !dspark_tap_after_layer() && !rs_active && !sp4_active && has_dspark && (37..=39).contains(&lid) && m <= 4096 {
                cuda_check(
                    naizi_capture_mhc_mean_tap_bf16(
                        h4_cur as *const c_void, s.d_batch_taps as *mut c_void,
                        m, (lid - 37) as i32, h, stream,
                    ),
                    "capture_mhc_tap",
                )?;
            }
        Ok(())
    }

    /// Attention Pre-RMSNorm + Official DeepSeek YOCO Layer-20 compaction + CED L25..L39 cone decay.
    ///
    /// # Safety
    /// Device buffers in `self.s` and `self.w` must be allocated and owned by the active CUDA context.
    #[inline]
    unsafe fn emit_attn_pre_and_yoco_l20(
        &mut self,
        lw: &LayerGpuWeights,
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
                        naizi_mhc_pre_collapse_rmsnorm_bf16(
                            h4_cur as *const c_void, s.d_pre_mix, lw.attn_norm as *const c_void,
                            s.d_x_norm as *mut c_void, m, h, tc.rms_norm_eps, stream,
                        ),
                        "mhc_attn_pre_only",
                    )?;
                    cuda_check(cudaEventRecord(aux_start_ev, stream), "rec aux_start attn")?;
                    cuda_check(cudaStreamWaitEvent(aux_stream, aux_start_ev, 0), "wait aux_start attn")?;
                    cuda_check(
                        naizi_mhc_sinkhorn20_bf16(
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
                        naizi_mhc_sinkhorn20_pre_rmsnorm_bf16(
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
                        naizi_bf16_linear(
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
                        naizi_bf16_linear(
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
                        naizi_bf16_linear(cublas, s.d_x_norm as *const c_void, comp.wkv as *const c_void, s.d_ckv as *mut c_void, m, head_dim, h, 0, stream),
                        "yoco comp.wkv",
                    )?;
                }
                let carry_off = (kv_src_idx as usize) * s.max_slots * tc.head_dim;
                cuda_check(
                    naizi_csa2_compress_pool_bf16(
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
                    naizi_bf16_linear(cublas, s.d_latent as *const c_void, idx_w.wk as *const c_void, s.d_ik as *mut c_void, m, tc.index_head_dim as i32, head_dim, 0, stream),
                    "yoco idx.wk",
                )?;
                cuda_check(
                    naizi_csa2_ik_norm_rope_fp4_commit_bf16(
                        s.d_ik as *const c_void, idx_w.k_norm as *const c_void,
                        s.d_slot_ids, s.d_emit_cpos, w.inv_freqs_comp,
                        s.d_kv_page_table, s.pool_ik_q, s.pool_ik_sf,
                        m, kv_src_idx, s.max_comp_len as i32, s.max_pages as i32, ratio, tc.rms_norm_eps, stream,
                    ),
                    "yoco ik_fused_commit",
                )?;
                cuda_check(
                    naizi_csa2_kv_rope_fp4_commit_bf16(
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
                    //Use s.d_q (512 MiB, free before ) as 4-rank AllGather staging and copy Rank 3's [3*cnt..4*cnt) slice!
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
                if s.active_lora.load(std::sync::atomic::Ordering::Relaxed) {
                    cuda_check(cudaMemcpyAsync(s.d_emit_cpos as *mut c_void, s.d_lora_rows.add(off) as *const c_void, ku, CUDA_MEMCPY_DEVICE_TO_DEVICE, stream), "yoco lora1")?;
                    cuda_check(cudaMemcpyAsync(s.d_lora_rows as *mut c_void, s.d_emit_cpos as *const c_void, ku, CUDA_MEMCPY_DEVICE_TO_DEVICE, stream), "yoco lora2")?;
                }
                if s.active_image_mask.load(std::sync::atomic::Ordering::Relaxed) {
                    cuda_check(cudaMemcpyAsync(s.d_emit_cpos as *mut c_void, s.d_image_mask.add(off) as *const c_void, ku, CUDA_MEMCPY_DEVICE_TO_DEVICE, stream), "yoco img1")?;
                    cuda_check(cudaMemcpyAsync(s.d_image_mask as *mut c_void, s.d_emit_cpos as *const c_void, ku, CUDA_MEMCPY_DEVICE_TO_DEVICE, stream), "yoco img2")?;
                }
                m = yoco_keep;
                yoco_l20_kv_done = true;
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


    /// Final mHC collapse RMSNorm + Vocab-Sharded BF16 LM-Head (`Top64`/`Argmax`/`Logits`).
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

        let mu = m as usize;
        cuda_check(
            naizi_mhc_pre_collapse_rmsnorm_bf16(
                h4_cur as *const c_void, s.d_pre_mix, w.final_norm as *const c_void,
                s.d_x_norm as *mut c_void, m, h, tc.rms_norm_eps, stream,
            ),
            "final_norm",
        )?;

        let emit_head_proj = |x_ptr: *const c_void, rows: i32, tag: &str| -> Result<()> {
            match w.head {
                HeadWeight::Bf16 { w: hw, n, k } => cuda_check(
                    naizi_bf16_head_linear_f32(
                        self.cublas, x_ptr, hw as *const c_void, s.d_logits_local, rows, n, k, stream,
                    ),
                    tag,
                ),
                HeadWeight::Exl3(hw) => cuda_check(
                    naizi_exl3_linear_bf16_ex(
                        x_ptr, hw.trellis, hw.suh, hw.svh,
                        s.d_logits_local as *mut c_void, s.d_a_had, s.d_splitk,
                        rows, hw.n, hw.k, hw.rate_x2, hw.codebook, 1, 0, 1.0, stream,
                    ),
                    tag,
                ),
            }
        };

        match head_mode {
            HeadMode::PrefillOnly => {}
            HeadMode::LastLogits => {
                let last_row = s.d_x_norm.add((mu - 1) * tc.hidden_size);
                emit_head_proj(last_row as *const c_void, 1, "lm_head_last")?;
            }
            HeadMode::AllRowsArgmax => {
                if mu > MAX_HEAD_ROWS {
                    return Err(anyhow!("AllRowsArgmax batch M={} exceeds MAX_HEAD_ROWS={}", mu, MAX_HEAD_ROWS));
                }
                static CERT_HEAD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                let use_cert_head = *CERT_HEAD.get_or_init(|| {
                    std::env::var("NAIZI_CERT_HEAD").map(|v| v != "0").unwrap_or(true)
                });
                match w.head {
                    HeadWeight::Bf16 { w: hw, n, k } if use_cert_head && m <= 192 && (k & 255) == 0 => {
                        cuda_check(
                            naizi_mxfp4_dspark_head_linear_f32(
                                self.cublas, s.d_x_norm as *const c_void, hw as *const c_void,
                                s.d_logits_local, m, n, k, stream,
                            ),
                            "cert_head_stage1",
                        )?;
                        cuda_check(
                            naizi_top64_rows_f32(
                                s.d_logits_local, s.d_argmax_part as *mut c_void,
                                m, w.vocab_local as i32, w.vocab_start as i32, stream,
                            ),
                            "cert_head_top64",
                        )?;
                        cuda_check(
                            naizi_cert_head_rescore_top64_bf16(
                                s.d_x_norm as *const c_void, hw as *const c_void,
                                s.d_argmax_part as *const c_void, s.d_logits_local as *mut c_void,
                                s.d_argmax_local as *mut c_void,
                                m, w.vocab_local as i32, k, w.vocab_start as i32, stream,
                            ),
                            "cert_head_rescore_bf16",
                        )?;
                    }
                    HeadWeight::Exl3(hw) if use_cert_head && m <= 16 => {
                        cuda_check(
                            naizi_exl3_head_cert2_linear(
                                s.d_x_norm as *const c_void, hw.trellis, hw.suh, hw.svh,
                                s.d_logits_local, s.d_a_had,
                                m, hw.n, hw.k, hw.rate_x2, hw.codebook, 1, stream,
                            ),
                            "cert2_head_exl3_argmax",
                        )?;
                        cuda_check(
                            naizi_argmax_rows_f32(
                                s.d_logits_local, s.d_argmax_part as *mut c_void, s.d_argmax_local as *mut c_void,
                                m, w.vocab_local as i32, w.vocab_start as i32, stream,
                            ),
                            "argmax_rows",
                        )?;
                    }
                    _ => {
                        emit_head_proj(s.d_x_norm as *const c_void, m, "lm_head_all_argmax")?;
                        cuda_check(
                            naizi_argmax_rows_f32(
                                s.d_logits_local, s.d_argmax_part as *mut c_void, s.d_argmax_local as *mut c_void,
                                m, w.vocab_local as i32, w.vocab_start as i32, stream,
                            ),
                            "argmax_rows",
                        )?;
                    }
                }
                if let Some(r) = rdma {
                    r.argmax_2rank(s.d_argmax_local as *const c_void, s.d_global_argmax_ids, m, stream)?;
                } else {
                    cuda_check(
                        naizi_argmax_extract_ids_1rank(s.d_argmax_local as *const c_void, s.d_global_argmax_ids, m, stream),
                        "argmax_1rank",
                    )?;
                }
            }
            HeadMode::AllRowsLogits => {
                if mu > MAX_HEAD_ROWS {
                    return Err(anyhow!("AllRowsLogits batch M={} exceeds MAX_HEAD_ROWS={}", mu, MAX_HEAD_ROWS));
                }
                emit_head_proj(s.d_x_norm as *const c_void, m, "lm_head_all_logits")?;
            }
            HeadMode::AllRowsTop64 => {
                if mu > MAX_HEAD_ROWS {
                    return Err(anyhow!("AllRowsTop64 batch M={} exceeds MAX_HEAD_ROWS={}", mu, MAX_HEAD_ROWS));
                }
                static CERT_HEAD_T64: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                let use_cert_t64 = *CERT_HEAD_T64.get_or_init(|| {
                    std::env::var("NAIZI_CERT_HEAD").map(|v| v != "0").unwrap_or(true)
                });
                match w.head {
                    HeadWeight::Bf16 { w: hw, n, k } if use_cert_t64 && m <= 192 && (k & 255) == 0 => {
                        cuda_check(
                            naizi_mxfp4_dspark_head_linear_f32(
                                self.cublas, s.d_x_norm as *const c_void, hw as *const c_void,
                                s.d_logits_local, m, n, k, stream,
                            ),
                            "cert_head_t64_stage1",
                        )?;
                        cuda_check(
                            naizi_top64_rows_f32(
                                s.d_logits_local, s.d_argmax_part as *mut c_void,
                                m, w.vocab_local as i32, w.vocab_start as i32, stream,
                            ),
                            "cert_head_t64_top64",
                        )?;
                        cuda_check(
                            naizi_cert_head_rescore_top64_bf16(
                                s.d_x_norm as *const c_void, hw as *const c_void,
                                s.d_argmax_part as *const c_void, s.d_argmax_part as *mut c_void,
                                std::ptr::null_mut(),
                                m, w.vocab_local as i32, k, w.vocab_start as i32, stream,
                            ),
                            "cert_head_t64_rescore_bf16",
                        )?;
                    }
                    HeadWeight::Exl3(hw) if m <= 16 && use_cert_t64 => {
                        cuda_check(
                            naizi_exl3_head_cert2_linear(
                                s.d_x_norm as *const c_void, hw.trellis, hw.suh, hw.svh,
                                s.d_logits_local, s.d_a_had,
                                m, hw.n, hw.k, hw.rate_x2, hw.codebook, 2, stream,
                            ),
                            "cert2_head_exl3_top64",
                        )?;
                        cuda_check(
                            naizi_top64_rows_f32(
                                s.d_logits_local, s.d_argmax_part as *mut c_void,
                                m, w.vocab_local as i32, w.vocab_start as i32, stream,
                            ),
                            "top64_rows",
                        )?;
                    }
                    _ => {
                        emit_head_proj(s.d_x_norm as *const c_void, m, "lm_head_all_top64")?;
                        cuda_check(
                            naizi_top64_rows_f32(
                                s.d_logits_local, s.d_argmax_part as *mut c_void,
                                m, w.vocab_local as i32, w.vocab_start as i32, stream,
                            ),
                            "top64_rows",
                        )?;
                    }
                }
                if w.world_size == 4 {
                    if let Some(r) = rdma {
                        // Gather all 4 ranks' [m * 64] ValIdPair (m * 512 B = m * 256 bf16s) into s.d_logits_local over Ring-4 800GbE RDMA!
                        // Eliminates 3 sequential management-LAN TCP round-trips + worker D2H syncs on every T > 0 verify step.
                        r.allgather_bf16_4rank(
                            s.d_argmax_part as *const c_void,
                            s.d_logits_local as *mut c_void,
                            (m * 256) as u32,
                            stream,
                        )?;
                    }
                }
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
    let sp4_active = will_sp4_prefill(
        w.world_size,
        has_sp4_weights,
        rdma.is_some(),
        w.layer_start,
        m_in,
        yoco_keep,
        single_slot,
        head_mode == HeadMode::PrefillOnly,
    );
    let m_half = m_in / 2;
    let m_q = m_in / 4;
    let prof_env = *PROF_ENV_ENABLED.get_or_init(|| {
        std::env::var("NAIZI_PROFILE").map(|v| v == "1").unwrap_or(false)
    });
    static PROF_DEC_CFG: OnceLock<bool> = OnceLock::new();
    let prof_dec = *PROF_DEC_CFG.get_or_init(|| {
        std::env::var("NAIZI_PROFILE_DEC").map(|v| v == "1").unwrap_or(false)
    });
    let prof_on = (layer_lo == 0 || layer_lo == 1 || layer_lo == 14)
        && ((layer_hi >= w.layers.len() && prof_env && m_in >= 1024)
            || (w.rank == 0 && prof_dec));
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
    let l2_prefetch = *L2_PREFETCH_CFG.get_or_init(|| {
        std::env::var("NAIZI_L2_PREFETCH").map(|v| v != "0").unwrap_or(true)
    }) && !rs_active && !aux_stream.is_null() && m_in <= 32;

    // SAFETY: All GPU pointers inside `w` and `s` are allocated for at least `m_in` tokens on the active CUDA device.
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
            m: m_in,
            m_half,
            m_q,
            my_start: if sp4_active { w.rank * (m_q as usize) } else if w.rank == 0 { 0 } else { m_half as usize },
            peer_start: if w.rank == 0 { m_half as usize } else { 0 },
            rs_active,
            sp4_active,
            rs_half_staged,
            single_slot,
            strict_det: {
                static STRICT_DET: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                *STRICT_DET.get_or_init(|| std::env::var("NAIZI_STRICT_DET").map(|v| v == "1").unwrap_or(false))
            } && !matches!(head_mode, HeadMode::AllRowsTop64),
            max_batch_pos,
            yoco_keep,
            yoco_swa_min_pos,
            lagged_mhc,
            single_stream_fuse_small,
            l2_prefetch,
            aux_pending: false,
            idx_overlapped_pending: false,
            attn_pre_done: false,
            sp4_x_fp8_valid: false,
            h4_cur: s.d_h4_a,
            h4_nxt: s.d_h4_b,
            prof: ForwardProfiler::new(prof_on),
        };

        if w.layer_start == 0 && layer_lo == 0 {
            if ctx.sp4_active {
                cuda_check(
                    naizi_expand_embed_mhc4_bf16(
                        s.d_x_norm.add(ctx.my_start * tc.hidden_size) as *const c_void,
                        ctx.h4_cur as *mut c_void, s.d_pre_mix, ctx.m_q, ctx.h, stream,
                    ),
                    "expand_embed_mhc4_sp4",
                )?;
            } else if ctx.rs_active {
                cuda_check(
                    naizi_expand_embed_mhc4_bf16(
                        s.d_x_norm.add(ctx.my_start * tc.hidden_size) as *const c_void,
                        ctx.h4_cur as *mut c_void, s.d_pre_mix, ctx.m_half, ctx.h, stream,
                    ),
                    "expand_embed_mhc4_rs",
                )?;
            } else {
                cuda_check(
                    naizi_expand_embed_mhc4_bf16(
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
            ctx.emit_qkv_projections(lw, lid, freqs)?;
            ctx.emit_csa2_compressor_and_indexer(lw, lid, ratio, kv_src_idx, is_kv_src, is_idx_src, yoco_l20_kv_done)?;
            let ffn_pre_done = ctx.emit_csa2_attn_o_proj_rdma(lw, local_lid, lid, ratio, kv_src_idx, freqs)?;
            ctx.emit_moe_ffn_and_rdma(lw, local_lid, lid, use_engram, ffn_pre_done)?;
            // Optional offline residual-stream activation probe (0 overhead when `d_probe_h4` is null).
            if !s.d_probe_h4.is_null() && !ctx.rs_active && !ctx.sp4_active && ctx.m > 0 {
                let hu = tc.hidden_size;
                let last_row_off = ((ctx.m as usize) - 1) * 4 * hu;
                cuda_check(
                    cudaMemcpyAsync(
                        s.d_probe_h4.add(local_lid * 4 * hu) as *mut c_void,
                        ctx.h4_cur.add(last_row_off) as *const c_void,
                        4 * hu * 2,
                        CUDA_MEMCPY_DEVICE_TO_DEVICE,
                        stream,
                    ),
                    "probe_h4_d2d",
                )?;
            }
            // DeepSeek-V4.1 DSpark target layer taps: post-layer outputs of layers 37, 38, 39.
            if dspark_tap_after_layer() && !ctx.rs_active && !ctx.sp4_active && ctx.has_dspark && (37..=39).contains(&lid) && ctx.m <= 4096 {
                cuda_check(
                    naizi_capture_mhc_mean_tap_bf16(
                        ctx.h4_cur as *const c_void, s.d_batch_taps as *mut c_void,
                        ctx.m, (lid - 37) as i32, ctx.h, stream,
                    ),
                    "capture_mhc_tap_post",
                )?;
            }
        }

        if ctx.aux_pending {
            cuda_check(cudaStreamWaitEvent(stream, aux_done_ev, 0), "wait aux end")?;
        }
        ctx.emit_final_lm_head(layer_hi, head_mode)?;
        if ctx.prof.on {
            cuda_check(cudaStreamSynchronize(stream), "prof head")?;
            ctx.prof.p_head = ctx.prof.p_t.elapsed().as_secs_f64() * 1000.0;
        }
        ctx.prof.report(m_in, ctx.m);
    }
    Ok(())
}
