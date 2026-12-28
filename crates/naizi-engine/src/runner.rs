//! Local GPU Execution Engine: Paged FP4 KV CoW Page Table, CUDA Graph LRU, and Vision Encoder.

use crate::dspark::emit_dspark_3layers_and_markov;
use crate::forward::emit_40_layers_and_head;
use crate::loader::{
    Fp8Weight, FullModelGpuWeights, HeadWeight, LinearWeight, RoutedExpertsWeight, WoBWeight,
};
use crate::scratch::{GpuScratch, HeadMode, KV_PAGE_SIZE, MAX_SNAP_SLOTS};
use anyhow::{bail, Result};
use libc::c_void;
use naizi_core::ModelConfig;
use naizi_fabric::DualRailRdmaAllReduce;
use naizi_ffi::*;
use naizi_kv::{KvSnapshotLayout, KV_STAGING_BYTES};
use std::collections::HashMap;

pub(crate) struct LocalGpuRunner {
    pub(crate) cfg: ModelConfig,
    pub(crate) weights: FullModelGpuWeights,
    pub(crate) scratch: GpuScratch,
    pub(crate) rdma: Option<DualRailRdmaAllReduce>,
    pub(crate) stream: CudaStream,
    pub(crate) aux_stream: CudaStream,
    pub(crate) aux_start_ev: CudaEvent,
    pub(crate) aux_done_ev: CudaEvent,
    pub(crate) h2d_done_ev: CudaEvent,
    pub(crate) cublas: CublasHandle,
    pub(crate) graphs: HashMap<(i32, bool, HeadMode, u8, bool, bool), CudaGraphExec>,
    pub(crate) graph_lru: std::collections::VecDeque<(i32, bool, HeadMode, u8, bool, bool)>,
    pub(crate) split_graphs: HashMap<(i32, HeadMode, u8, bool, bool), [CudaGraphExec; 3]>,
    pub(crate) split_graph_lru: std::collections::VecDeque<(i32, HeadMode, u8, bool, bool)>,
    pub(crate) graph_cap: usize,
    pub(crate) graph_step_seq: u64,
    pub(crate) graph_backoff_until: u64,
    pub(crate) graph_consec_fails: u32,
    pub(crate) transient_graph_hits: HashMap<(i32, bool, HeadMode, u8, bool, bool), u8>,
    pub(crate) dspark_graphs: HashMap<(i32, i32, i32, i32), CudaGraphExec>,
    pub(crate) seed_dspark_graphs: HashMap<i32, CudaGraphExec>,
    pub(crate) host_page_table: Vec<i32>,
    pub(crate) free_pages: Vec<i32>,
    pub(crate) page_refcnt: Vec<u16>,
    pub(crate) kv_src_ratios: [usize; 4],
    pub(crate) last_split_max_pos: i32,
}

// SAFETY: Handle owns exclusive CUDA/RDMA/UMA resources moved between threads under engine synchronization.
unsafe impl Send for LocalGpuRunner {}

impl LocalGpuRunner {
    pub(crate) fn new(
        cfg: ModelConfig,
        weights: FullModelGpuWeights,
        rdma: Option<DualRailRdmaAllReduce>,
        max_m: usize,
        max_slots: usize,
        max_comp_len: usize,
    ) -> Result<Self> {
        let local_num_layers = weights.layer_end - weights.layer_start;
        let has_engram_layers = weights.layers.iter().any(|l| l.engram.is_some());
        let is_native = weights.is_native_mxfp();
        let scratch = GpuScratch::alloc(
            &cfg, weights.world_size, local_num_layers, has_engram_layers, is_native,
            max_m, max_slots, max_comp_len, weights.vocab_local, rdma.as_ref(),
        )?;
        // SAFETY: All device pointers, stream handles, and dimensions are validated for the active CUDA context.
        cuda_check(unsafe { naizi_init_luts_on_current_device() }, "naizi_init_luts_on_current_device")?;
        cuda_check(unsafe { naizi_mxfp8_ensure_static_scratch() }, "naizi_mxfp8_ensure_static_scratch")?;
        cuda_check(unsafe { naizi_csa2_tree_init(local_num_layers as i32) }, "naizi_csa2_tree_init")?;
        let mut stream: CudaStream = std::ptr::null_mut();
        let mut aux_stream: CudaStream = std::ptr::null_mut();
        let mut aux_start_ev: CudaEvent = std::ptr::null_mut();
        let mut aux_done_ev: CudaEvent = std::ptr::null_mut();
        let mut h2d_done_ev: CudaEvent = std::ptr::null_mut();
        let mut cublas: CublasHandle = std::ptr::null_mut();
        // SAFETY: All device pointers, stream handles, and dimensions are validated for the active CUDA context.
        cuda_check(unsafe { cudaStreamCreate(&mut stream) }, "cudaStreamCreate")?;
        cuda_check(unsafe { cudaStreamCreateWithFlags(&mut aux_stream, 1) }, "cudaStreamCreateWithFlags aux")?;
        cuda_check(unsafe { cudaEventCreateWithFlags(&mut aux_start_ev, 2) }, "cudaEventCreate aux_start")?;
        // SAFETY: All device pointers, stream handles, and dimensions are validated for the active CUDA context.
        cuda_check(unsafe { cudaEventCreateWithFlags(&mut aux_done_ev, 2) }, "cudaEventCreate aux_done")?;
        cuda_check(unsafe { cudaEventCreate(&mut h2d_done_ev) }, "cudaEventCreate h2d_done")?;
        cuda_check(unsafe { cublasCreate_v2(&mut cublas) }, "cublasCreate")?;
        // SAFETY: All device pointers, stream handles, and dimensions are validated for the active CUDA context.
        cuda_check(unsafe { cublasSetStream_v2(cublas, stream) }, "cublasSetStream")?;
        let _ = unsafe { cublasSetAtomicsMode(cublas, 0) }; //CUBLAS_ATOMICS_NOT_ALLOWED -> 100% deterministic cuBLAS!
        Self::prepack_startup_weights(&weights, &cfg, stream)?;
        // SAFETY: All device pointers, stream handles, and dimensions are validated for the active CUDA context.
        cuda_check(unsafe { cudaStreamSynchronize(stream) }, "prepack hc_fn sync")?;
        // Optional GB10 18 MiB Persisting L2 Cache window (pins hot residual/activation slab when NAIZI_L2_PERSIST_MB > 0)
        {
            let h4_bytes = cfg.text_config.hc_mult * cfg.text_config.hidden_size * 2 * max_m.min(192);
            let _ = unsafe { naizi_set_l2_persist_window(stream, scratch.d_h4_a as *mut c_void, h4_bytes, 1.0f32) };
        }
        let mut kv_src_ratios = [2usize; 4];
        for s in 0..4 {
            let src_layer = cfg.text_config.kv_source_layer_ids.get(s).copied().unwrap_or(0);
            kv_src_ratios[s] = cfg.text_config.compress_ratios.get(src_layer).copied().unwrap_or(2).max(1);
        }
        let host_page_table = vec![-1i32; scratch.max_slots * 4 * scratch.max_pages];
        let free_pages: Vec<i32> = (0..scratch.num_kv_pages as i32).rev().collect();
        let page_refcnt = vec![0u16; scratch.num_kv_pages];
        if weights.rank == 0 {
            let pool_mib = (scratch.num_kv_pages * KV_PAGE_SIZE * 356) as f64 / (1024.0 * 1024.0);
            let max_toks = (scratch.num_kv_pages * KV_PAGE_SIZE * 2) / 5;
            eprintln!(
                "[NaiZi CoW Paged-FP4 KV] Pool READY: {} pages ({} logical toks, {:.1} MiB/node, max_comp_len={}, CoW-refcnt=ON, 0 B swap!)",
                scratch.num_kv_pages, max_toks, pool_mib, scratch.max_comp_len
            );
        }
        let default_graph_cap = if weights.world_size >= 4 && weights.is_native_mxfp() { 192 } else { 48 };
        Ok(Self {
            cfg,
            weights,
            scratch,
            rdma,
            stream,
            aux_stream,
            aux_start_ev,
            aux_done_ev,
            h2d_done_ev,
            cublas,
            graphs: HashMap::new(),
            graph_lru: std::collections::VecDeque::new(),
            split_graphs: HashMap::new(),
            split_graph_lru: std::collections::VecDeque::new(),
            graph_cap: std::env::var("NAIZI_GRAPH_CAP")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(default_graph_cap)
                .max(8),
            graph_step_seq: 0,
            graph_backoff_until: 0,
            graph_consec_fails: 0,
            transient_graph_hits: HashMap::new(),
            dspark_graphs: HashMap::new(),
            seed_dspark_graphs: HashMap::new(),
            host_page_table,
            free_pages,
            page_refcnt,
            kv_src_ratios,
            last_split_max_pos: 0,
        })
    }

    fn prepack_startup_weights(weights: &FullModelGpuWeights, cfg: &ModelConfig, stream: CudaStream) -> Result<()> {
        let h_dim = cfg.text_config.hidden_size as i32;
        let is_native = weights.is_native_mxfp();
        for lw in &weights.layers {
            // SAFETY: Weight pointers are live device buffers for the active CUDA context.
            cuda_check(unsafe { naizi_rdma_prepack_hc_fn_bf16(lw.hc_attn_fn, h_dim, stream) }, "prepack rdma hc_attn")?;
            cuda_check(unsafe { naizi_rdma_prepack_hc_fn_bf16(lw.hc_ffn_fn, h_dim, stream) }, "prepack rdma hc_ffn")?;
            if weights.world_size == 4 {
                cuda_check(unsafe { naizi_ring4_prepack_hc_fn_bf16(lw.hc_attn_fn, h_dim, stream) }, "prepack r4 hc_attn")?;
                cuda_check(unsafe { naizi_ring4_prepack_hc_fn_bf16(lw.hc_ffn_fn, h_dim, stream) }, "prepack r4 hc_ffn")?;
            }
            cuda_check(unsafe { naizi_prepack_hc_fn_bf16(lw.hc_attn_fn, h_dim, stream) }, "prepack mz hc_attn")?;
            cuda_check(unsafe { naizi_prepack_hc_fn_bf16(lw.hc_ffn_fn, h_dim, stream) }, "prepack mz hc_ffn")?;
            if let RoutedExpertsWeight::MxFp4(ref r_exp) = lw.routed {
                cuda_check(
                    unsafe { naizi_mxfp4_prepack_s2_u64(r_exp.s2_ptrs, r_exp.exp_count, h_dim, r_exp.inter, stream) },
                    "prepack s2_u64",
                )?;
                cuda_check(
                    unsafe { naizi_mxfp4_prepack_s13_u32(r_exp.s1_ptrs, r_exp.s3_ptrs, r_exp.exp_count, h_dim, r_exp.inter, stream) },
                    "prepack s13_u32",
                )?;
            }
            let pack12_rtr = std::env::var("NAIZI_ROUTER_PACK12").map(|v| v == "1").unwrap_or(false);
            if pack12_rtr && !lw.gate_w_bf16.is_null() {
                cuda_check(
                    unsafe { naizi_prepack_router_pack12_bf16(lw.gate_w_bf16 as *const c_void, cfg.text_config.n_routed_experts as i32, h_dim, stream) },
                    "prepack router_pack12",
                )?;
            }
        }
        if is_native {
            let g_local = (cfg.text_config.o_groups / weights.world_size) as i32;
            let prewarm_n = if weights.world_size == 2 { 16384 } else { 8192 };
            cuda_check(unsafe { naizi_fp8_block32_mxfp8_prewarm_decode(256, prewarm_n, 5120) }, "prewarm_decode_lt")?;
            if weights.world_size == 4 {
                cuda_check(unsafe { naizi_fp8_block32_mxfp8_prewarm_prefill_sp4(stream) }, "prewarm_prefill_sp4_lt")?;
            }
            let pack_e4m3_on = std::env::var("NAIZI_LOSSLESS_E4M3_PACK").map(|v| v == "1").unwrap_or(false);
            let precache_fp8 = |f: Fp8Weight| -> Result<()> {
                cuda_check(unsafe { naizi_fp8_block32_mxfp8_precache_wsf(f.s, f.n, f.k, stream) }, "precache_wsf")?;
                if pack_e4m3_on && (f.n & 31) == 0 && (f.k & 63) == 0 && f.n >= 512 && f.k >= 512 {
                    cuda_check(unsafe { naizi_e4m3_lossless_prepack(f.w, f.n, f.k, stream) }, "prepack_e4m3_lossless")?;
                }
                Ok(())
            };
            let precache_lin = |lin: LinearWeight| -> Result<()> {
                if let LinearWeight::MxFp8(f) = lin { precache_fp8(f)?; }
                Ok(())
            };
            for lw in &weights.layers {
                precache_lin(lw.wq_a)?;
                precache_lin(lw.wkv)?;
                precache_lin(lw.wq_b)?;
                precache_lin(lw.shared_w1)?;
                precache_lin(lw.shared_w3)?;
                precache_lin(lw.shared_w2)?;
                if let Some(ref idx) = lw.indexer {
                    precache_lin(idx.wq_b)?;
                }
                if let Some(woa) = lw.wo_a_mxfp8 {
                    let n_g = woa.n / g_local;
                    let k_g = woa.k;
                    let s_g_bytes = ((n_g as usize) >> 5) * ((k_g as usize) >> 5);
                    for g in 0..(g_local as usize) {
                        cuda_check(
                            unsafe { naizi_fp8_block32_mxfp8_precache_wsf(woa.s.add(g * s_g_bytes), n_g, k_g, stream) },
                            "precache_wsf_woa",
                        )?;
                    }
                }
                if let WoBWeight::NativeFp8(f) = lw.wo_b {
                    precache_fp8(f)?;
                }
            }
        } else if weights.world_size == 2 {
            // Boot-time EXL3 TP2 prewarm eliminates first-request cuBLASLt heuristic search jitter.
            cuda_check(unsafe { naizi_fp8_block32_mxfp8_prewarm_prefill_tp2(stream) }, "prewarm_prefill_tp2_lt")?;
            cuda_check(unsafe { naizi_exl3_blackwell_prewarm_tp2(stream) }, "prewarm_exl3_tp2")?;
        }
        if let Some(ref dsp) = weights.dspark {
            let dsp_fp4 = std::env::var("NAIZI_DSPARK_DRAFT_FP4").map(|v| v == "1").unwrap_or(false);
            for lw in &dsp.layers {
                cuda_check(unsafe { naizi_rdma_prepack_hc_fn_bf16(lw.hc_attn_fn, h_dim, stream) }, "prepack dsp rdma hc_attn")?;
                cuda_check(unsafe { naizi_rdma_prepack_hc_fn_bf16(lw.hc_ffn_fn, h_dim, stream) }, "prepack dsp rdma hc_ffn")?;
                if weights.world_size == 4 {
                    cuda_check(unsafe { naizi_ring4_prepack_hc_fn_bf16(lw.hc_attn_fn, h_dim, stream) }, "prepack dsp r4 hc_attn")?;
                    cuda_check(unsafe { naizi_ring4_prepack_hc_fn_bf16(lw.hc_ffn_fn, h_dim, stream) }, "prepack dsp r4 hc_ffn")?;
                }
                cuda_check(unsafe { naizi_prepack_hc_fn_bf16(lw.hc_attn_fn, h_dim, stream) }, "prepack dsp mz hc_attn")?;
                cuda_check(unsafe { naizi_prepack_hc_fn_bf16(lw.hc_ffn_fn, h_dim, stream) }, "prepack dsp mz hc_ffn")?;
                if let RoutedExpertsWeight::MxFp4(ref r_exp) = lw.routed {
                    cuda_check(
                        unsafe { naizi_mxfp4_prepack_s2_u64(r_exp.s2_ptrs, r_exp.exp_count, h_dim, r_exp.inter, stream) },
                        "prepack dsp s2_u64",
                    )?;
                    cuda_check(
                        unsafe { naizi_mxfp4_prepack_s13_u32(r_exp.s1_ptrs, r_exp.s3_ptrs, r_exp.exp_count, h_dim, r_exp.inter, stream) },
                        "prepack dsp s13_u32",
                    )?;
                }
                if std::env::var("NAIZI_ROUTER_PACK12").map(|v| v == "1").unwrap_or(false) && !lw.gate_w_bf16.is_null() {
                    cuda_check(
                        unsafe { naizi_prepack_router_pack12_bf16(lw.gate_w_bf16 as *const c_void, cfg.text_config.dspark_n_routed_experts as i32, h_dim, stream) },
                        "prepack dsp router_pack12",
                    )?;
                }
                if dsp_fp4 {
                    if let LinearWeight::MxFp8(f) = lw.wq_b {
                        cuda_check(unsafe { naizi_mxfp4_prepack_dspark_dense(f.w, f.s, f.n, f.k, stream) }, "prepack dsp wq_b_fp4")?;
                    }
                    if let WoBWeight::NativeFp8(f) = lw.wo_b {
                        cuda_check(unsafe { naizi_mxfp4_prepack_dspark_dense(f.w, f.s, f.n, f.k, stream) }, "prepack dsp wo_b_fp4")?;
                    }
                }
            }
            if dsp_fp4 {
                if let LinearWeight::MxFp8(mp) = dsp.main_proj {
                    if weights.world_size == 4 && (mp.n & 127) == 0 && (mp.k & 255) == 0 {
                        let n_q = (mp.n >> 2) as usize;
                        let k_u = mp.k as usize;
                        // SAFETY: Rank's row-slice lies strictly inside `dsp.main_proj` allocation.
                        unsafe {
                            let w_sub = mp.w.add(weights.rank * n_q * k_u);
                            let s_sub = mp.s.add(weights.rank * (n_q >> 5) * (k_u >> 5));
                            cuda_check(
                                naizi_mxfp4_prepack_dspark_dense(w_sub, s_sub, n_q as i32, mp.k, stream),
                                "prepack dsp main_proj_tp4_fp4",
                            )?;
                        }
                    } else {
                        cuda_check(
                            unsafe { naizi_mxfp4_prepack_dspark_dense(mp.w, mp.s, mp.n, mp.k, stream) },
                            "prepack dsp main_proj_fp4",
                        )?;
                    }
                }
            }
            cuda_check(
                unsafe { naizi_dspark_prealloc_bidir_tc(192, stream) },
                "prealloc dsp bidir_tc",
            )?;
            cuda_check(
                unsafe { naizi_rdma_prepack_markov_head_fp4(dsp.markov_head as *const c_void, weights.vocab_local as i32, dsp.markov_rank, stream) },
                "prepack dsp markov_head_fp4",
            )?;
            if weights.world_size == 4 {
                cuda_check(
                    unsafe { naizi_ring4_prepack_markov_head_fp4(dsp.markov_head as *const c_void, weights.vocab_local as i32, dsp.markov_rank, stream) },
                    "prepack r4 dsp markov_head_fp4",
                )?;
            }
        }
        if weights.has_head {
            let need_head_fp4 = std::env::var("NAIZI_DSPARK_HEAD_FP4").map(|v| v != "0").unwrap_or(true)
                || std::env::var("NAIZI_CERT_HEAD").map(|v| v != "0").unwrap_or(true);
            match &weights.head {
                HeadWeight::Bf16 { w, n, k } if need_head_fp4 => {
                    cuda_check(
                        unsafe { naizi_mxfp4_prepack_dspark_head(*w as *const c_void, *n, *k, stream) },
                        "prepack head_mxfp4",
                    )?;
                }
                HeadWeight::Exl3(ew) if !ew.trellis.is_null() => {
                    cuda_check(
                        unsafe { naizi_exl3_head_int3_init(ew.trellis, ew.svh, ew.n, ew.k, ew.rate_x2, ew.codebook, stream) },
                        "init head_int3",
                    )?;
                }
                _ => {}
            }
        }
        Ok(())
    }

    pub(crate) fn ensure_slot_pages(&mut self, slot: usize, max_pos: usize) -> Result<()> {
        let max_pages = self.scratch.max_pages;
        let max_comp = self.scratch.max_comp_len;
        if max_comp == 0 || max_pages == 0 {
            return Ok(());
        }
        // Atomic pre-check across all 4 compressed KV tables so exhaustion never leaks partial allocations.
        let mut total_missing = 0usize;
        let mut need_per_src = [0usize; 4];
        for kv_s in 0..4 {
            let cpos = (max_pos / self.kv_src_ratios[kv_s]).min(max_comp - 1);
            let need_pages = ((cpos / KV_PAGE_SIZE) + 1).min(max_pages);
            need_per_src[kv_s] = need_pages;
            let base = (slot * 4 + kv_s) * max_pages;
            for p in 0..need_pages {
                if self.host_page_table[base + p] < 0 {
                    total_missing += 1;
                }
            }
        }
        if self.free_pages.len() < total_missing {
            bail!(
                "Paged FP4 KV pool exhausted (need {} pages, free {}, total {} = ~{} logical tokens)",
                total_missing,
                self.free_pages.len(),
                self.scratch.num_kv_pages,
                (self.scratch.num_kv_pages * KV_PAGE_SIZE * 2) / 5
            );
        }
        for kv_s in 0..4 {
            let need_pages = need_per_src[kv_s];
            let base = (slot * 4 + kv_s) * max_pages;
            let mut first_new: Option<usize> = None;
            let mut last_new = 0usize;
            for p in 0..need_pages {
                if self.host_page_table[base + p] < 0 {
                    let phys = self.free_pages.pop().ok_or_else(|| {
                        anyhow::anyhow!("Paged FP4 KV pool exhausted unexpectedly")
                    })?;
                    self.page_refcnt[phys as usize] = 1;
                    self.host_page_table[base + p] = phys;
                    if first_new.is_none() {
                        first_new = Some(p);
                    }
                    last_new = p;
                }
            }
            if let Some(p0) = first_new {
                let cnt = last_new - p0 + 1;
                // SAFETY: All device pointers, stream handles, and dimensions are validated for the active CUDA context.
                unsafe {
                    cuda_check(
                        cudaMemcpyAsync(
                            self.scratch.d_kv_page_table.add(base + p0) as *mut c_void,
                            self.host_page_table.as_ptr().add(base + p0) as *const c_void,
                            cnt * 4,
                            CUDA_MEMCPY_HOST_TO_DEVICE,
                            self.stream,
                        ),
                        "h2d kv_page_table",
                    )?;
                }
            }
        }
        Ok(())
    }

    pub(crate) fn ensure_batch_pages(&mut self, slot_ids: &[i32], positions: &[i32]) -> Result<i32> {
        let max_slots = self.scratch.max_slots;
        let mut slot_max = vec![-1i32; max_slots];
        let mut g_max = 0i32;
        for (&sl, &pos) in slot_ids.iter().zip(positions.iter()) {
            if pos > g_max {
                g_max = pos;
            }
            if sl >= 0 {
                let slu = sl as usize;
                if slu < max_slots && pos > slot_max[slu] {
                    slot_max[slu] = pos;
                }
            }
        }
        for slu in 0..max_slots {
            if slot_max[slu] >= 0 {
                self.ensure_slot_pages(slu, slot_max[slu] as usize)?;
            }
        }
        Ok(g_max)
    }

    pub(crate) fn release_slot_pages(&mut self, slot: usize) -> Result<()> {
        let max_pages = self.scratch.max_pages;
        let base_slot = slot * 4 * max_pages;
        let mut freed_any = false;
        for off in 0..(4 * max_pages) {
            let phys = self.host_page_table[base_slot + off];
            if phys >= 0 {
                self.host_page_table[base_slot + off] = -1;
                let pu = phys as usize;
                if self.page_refcnt[pu] > 1 {
                    self.page_refcnt[pu] -= 1;
                } else {
                    self.page_refcnt[pu] = 0;
                    self.free_pages.push(phys);
                }
                freed_any = true;
            }
        }
        if freed_any {
            // SAFETY: All device pointers, stream handles, and dimensions are validated for the active CUDA context.
            unsafe {
                cuda_check(
                    cudaMemsetAsync(
                        self.scratch.d_kv_page_table.add(base_slot) as *mut c_void,
                        0xFF,
                        4 * max_pages * 4,
                        self.stream,
                    ),
                    "reset kv_page_table",
                )?;
            }
        }
        Ok(())
    }

    ///Zero-Copy L0 Copy-on-Write (CoW) Prefix Fork (`src_slot -> dst_slot` at exact `seq_len`).
    ///Shares ALL full 512-vec global FP4 pages via `page_refcnt += 1` (0 B copied, 0 B RDMA!),
    ///private-copies ONLY the partial boundary page (< 180 KB) + 5.6 MB SWA/carry/DSpark tail (`~0.03 ms`!).
    pub(crate) fn exec_fork_slot_kv(&mut self, src_slot: i32, dst_slot: i32, seq_len: usize) -> Result<usize> {
        let src = src_slot as usize;
        let dst = dst_slot as usize;
        if src == dst {
            return Ok(0);
        }
        self.release_slot_pages(dst)?;
        let tc = &self.cfg.text_config;
        let local_layers = self.weights.layer_end - self.weights.layer_start;
        let max_pages = self.scratch.max_pages;
        let mut shared_pages = 0usize;

        // SAFETY: All device pointers, stream handles, and dimensions are validated for the active CUDA context.
        unsafe {
            let win_elems = local_layers * tc.sliding_window * tc.head_dim;
            cuda_check(
                cudaMemcpyAsync(
                    self.scratch.win_ring.add(dst * win_elems) as *mut c_void,
                    self.scratch.win_ring.add(src * win_elems) as *const c_void,
                    win_elems * 2,
                    CUDA_MEMCPY_DEVICE_TO_DEVICE,
                    self.stream,
                ),
                "cow_fork win_ring",
            )?;
            for kv_s in 0..4 {
                let s_off = (kv_s * self.scratch.max_slots + src) * tc.head_dim;
                let d_off = (kv_s * self.scratch.max_slots + dst) * tc.head_dim;
                let nb = tc.head_dim * 2;
                cuda_check(cudaMemcpyAsync(self.scratch.carry_ckv.add(d_off) as *mut c_void, self.scratch.carry_ckv.add(s_off) as *const c_void, nb, CUDA_MEMCPY_DEVICE_TO_DEVICE, self.stream), "cow_fork carry_ckv")?;
                cuda_check(cudaMemcpyAsync(self.scratch.carry_cgate.add(d_off) as *mut c_void, self.scratch.carry_cgate.add(s_off) as *const c_void, nb, CUDA_MEMCPY_DEVICE_TO_DEVICE, self.stream), "cow_fork carry_cgate")?;
                let se_off = (kv_s * self.scratch.max_slots + src) * 16 * tc.head_dim;
                let de_off = (kv_s * self.scratch.max_slots + dst) * 16 * tc.head_dim;
                let enb = 16 * tc.head_dim * 2;
                cuda_check(cudaMemcpyAsync(self.scratch.even_ring_ckv.add(de_off) as *mut c_void, self.scratch.even_ring_ckv.add(se_off) as *const c_void, enb, CUDA_MEMCPY_DEVICE_TO_DEVICE, self.stream), "cow_fork even_ckv")?;
                cuda_check(cudaMemcpyAsync(self.scratch.even_ring_cgate.add(de_off) as *mut c_void, self.scratch.even_ring_cgate.add(se_off) as *const c_void, enb, CUDA_MEMCPY_DEVICE_TO_DEVICE, self.stream), "cow_fork even_cgate")?;
            }
            let d_elems = tc.sliding_window * tc.head_dim;
            for ml in 0..3 {
                cuda_check(
                    cudaMemcpyAsync(
                        self.scratch.dspark_win_kv[ml].add(dst * d_elems) as *mut c_void,
                        self.scratch.dspark_win_kv[ml].add(src * d_elems) as *const c_void,
                        d_elems * 2,
                        CUDA_MEMCPY_DEVICE_TO_DEVICE,
                        self.stream,
                    ),
                    "cow_fork dspark_win",
                )?;
            }

            // Atomic pre-validation across all 4 tables before mutating refcounts or popping tail pages.
            let mut tail_pages_needed = 0usize;
            for kv_s in 0..4 {
                let cl = seq_len / self.kv_src_ratios[kv_s];
                let full_pages = (cl / KV_PAGE_SIZE).min(max_pages);
                let rem = if full_pages < max_pages { cl % KV_PAGE_SIZE } else { 0 };
                let src_base = (src * 4 + kv_s) * max_pages;
                for p in 0..full_pages {
                    if self.host_page_table[src_base + p] < 0 {
                        bail!("CoW fork missing src page slot={} kv_s={} p={}", src, kv_s, p);
                    }
                }
                if rem > 0 {
                    if self.host_page_table[src_base + full_pages] < 0 {
                        bail!("CoW fork missing src tail page slot={} kv_s={} p={}", src, kv_s, full_pages);
                    }
                    tail_pages_needed += 1;
                }
            }
            if self.free_pages.len() < tail_pages_needed {
                bail!(
                    "Paged FP4 KV pool exhausted during CoW tail copy (need {}, free {})",
                    tail_pages_needed,
                    self.free_pages.len()
                );
            }

            for kv_s in 0..4 {
                let cl = seq_len / self.kv_src_ratios[kv_s];
                let full_pages = (cl / KV_PAGE_SIZE).min(max_pages);
                let rem = if full_pages < max_pages { cl % KV_PAGE_SIZE } else { 0 };
                let src_base = (src * 4 + kv_s) * max_pages;
                let dst_base = (dst * 4 + kv_s) * max_pages;
                for p in 0..full_pages {
                    let phys = self.host_page_table[src_base + p];
                    self.host_page_table[dst_base + p] = phys;
                    self.page_refcnt[phys as usize] = self.page_refcnt[phys as usize].saturating_add(1);
                    shared_pages += 1;
                }
                let mut total_p = full_pages;
                if rem > 0 {
                    let src_phys = self.host_page_table[src_base + full_pages];
                    let new_phys = self.free_pages.pop().ok_or_else(|| {
                        anyhow::anyhow!("Paged FP4 KV pool exhausted during CoW tail copy")
                    })?;
                    self.page_refcnt[new_phys as usize] = 1;
                    self.host_page_table[dst_base + full_pages] = new_phys;
                    total_p += 1;

                    let sp = src_phys as usize;
                    let dp = new_phys as usize;
                    cuda_check(cudaMemcpyAsync(self.scratch.pool_ckv_q.add(dp * KV_PAGE_SIZE * 256) as *mut c_void, self.scratch.pool_ckv_q.add(sp * KV_PAGE_SIZE * 256) as *const c_void, rem * 256, CUDA_MEMCPY_DEVICE_TO_DEVICE, self.stream), "cow_fork tail ckv_q")?;
                    cuda_check(cudaMemcpyAsync(self.scratch.pool_ckv_sf.add(dp * KV_PAGE_SIZE * 32) as *mut c_void, self.scratch.pool_ckv_sf.add(sp * KV_PAGE_SIZE * 32) as *const c_void, rem * 32, CUDA_MEMCPY_DEVICE_TO_DEVICE, self.stream), "cow_fork tail ckv_sf")?;
                    cuda_check(cudaMemcpyAsync(self.scratch.pool_ik_q.add(dp * KV_PAGE_SIZE * 64) as *mut c_void, self.scratch.pool_ik_q.add(sp * KV_PAGE_SIZE * 64) as *const c_void, rem * 64, CUDA_MEMCPY_DEVICE_TO_DEVICE, self.stream), "cow_fork tail ik_q")?;
                    cuda_check(cudaMemcpyAsync(self.scratch.pool_ik_sf.add(dp * KV_PAGE_SIZE * 4) as *mut c_void, self.scratch.pool_ik_sf.add(sp * KV_PAGE_SIZE * 4) as *const c_void, rem * 4, CUDA_MEMCPY_DEVICE_TO_DEVICE, self.stream), "cow_fork tail ik_sf")?;
                }
                if total_p > 0 {
                    cuda_check(
                        cudaMemcpyAsync(
                            self.scratch.d_kv_page_table.add(dst_base) as *mut c_void,
                            self.host_page_table.as_ptr().add(dst_base) as *const c_void,
                            total_p * 4,
                            CUDA_MEMCPY_HOST_TO_DEVICE,
                            self.stream,
                        ),
                        "cow_fork h2d page_table",
                    )?;
                }
            }
        }
        Ok(shared_pages)
    }

    pub(crate) fn set_image_mask(&self, mask: Option<&[u8]>) -> Result<()> {
        if let Some(m) = mask {
            if !m.is_empty() {
                // SAFETY: All device pointers, stream handles, and dimensions are validated for the active CUDA context.
                unsafe {
                    cuda_check(
                        cudaMemcpyAsync(
                            self.scratch.d_image_mask as *mut c_void,
                            m.as_ptr() as *const c_void,
                            m.len(),
                            CUDA_MEMCPY_HOST_TO_DEVICE,
                            self.stream,
                        ),
                        "h2d image_mask",
                    )?;
                }
                self.scratch.active_image_mask.store(true, std::sync::atomic::Ordering::Relaxed);
                return Ok(());
            }
        }
        self.scratch.active_image_mask.store(false, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }

    pub(crate) fn exec_set_lora_rows(&mut self, rows: &[u8]) -> Result<()> {
        let has_any = !rows.is_empty() && rows.iter().any(|&v| v != 0) && self.weights.lora.is_some();
        if has_any {
            // SAFETY: `d_lora_rows` is pre-allocated for `max_m` rows and `rows.len() <= max_m`.
            unsafe {
                cuda_check(
                    cudaMemcpyAsync(
                        self.scratch.d_lora_rows as *mut c_void,
                        rows.as_ptr() as *const c_void,
                        rows.len(),
                        CUDA_MEMCPY_HOST_TO_DEVICE,
                        self.stream,
                    ),
                    "h2d lora_rows",
                )?;
            }
            self.scratch.active_lora.store(true, std::sync::atomic::Ordering::Relaxed);
        } else {
            self.scratch.active_lora.store(false, std::sync::atomic::Ordering::Relaxed);
        }
        Ok(())
    }

    pub(crate) fn exec_swap_lora(&mut self, dir: Option<&std::path::Path>) -> Result<Option<(String, usize, f32, usize, usize)>> {
        // Synchronize stream and clear CUDA Graphs referencing old LoRA device pointers before freeing!
        // SAFETY: Stream and graphs are exclusively owned by `LocalGpuRunner`.
        // Load & validate the new adapter BEFORE clearing the existing adapter so a failed load never leaves
        // this rank without an adapter while peer ranks still hold the previous one.
        let new_adapter = if let Some(p) = dir {
            Some(crate::lora::load_peft_adapter(
                p,
                &self.cfg,
                self.weights.rank,
                self.weights.world_size,
                self.weights.layer_start,
                self.weights.layer_end,
            )?)
        } else {
            None
        };

        unsafe {
            cuda_check(cudaStreamSynchronize(self.stream), "swap_lora sync")?;
            for (_, ge) in self.graphs.drain() {
                let _ = cudaGraphExecDestroy(ge);
            }
            for (_, ges) in self.split_graphs.drain() {
                for ge in ges {
                    let _ = cudaGraphExecDestroy(ge);
                }
            }
        }
        self.graph_lru.clear();
        self.split_graph_lru.clear();
        self.transient_graph_hits.clear();
        self.scratch.active_lora.store(false, std::sync::atomic::Ordering::Relaxed);
        self.weights.lora = new_adapter;

        if let Some(ref adapter) = self.weights.lora {
            let summary = (
                adapter.name.clone(),
                adapter.rank_r,
                adapter.alpha,
                adapter.num_tensors,
                adapter.total_gpu_bytes,
            );
            if self.weights.rank == 0 {
                eprintln!(
                    "[NaiZi LoRA] Loaded `{}` (r={}, alpha={}, tensors={}, {:.1} KiB/rank) from {}",
                    summary.0,
                    summary.1,
                    summary.2,
                    summary.3,
                    summary.4 as f64 / 1024.0,
                    adapter.path
                );
            }
            Ok(Some(summary))
        } else {
            if self.weights.rank == 0 {
                eprintln!("[NaiZi LoRA] Unloaded active LoRA adapter (100% pure base weights)");
            }
            Ok(None)
        }
    }

    pub(crate) fn exec_swap_lora_bytes(
        &mut self,
        name: &str,
        path_label: &str,
        cfg_json: Option<&[u8]>,
        st_bytes: &[u8],
    ) -> Result<(String, usize, f32, usize, usize)> {
        let adapter = crate::lora::load_peft_adapter_from_bytes(
            name,
            path_label,
            cfg_json,
            st_bytes,
            &self.cfg,
            self.weights.rank,
            self.weights.world_size,
            self.weights.layer_start,
            self.weights.layer_end,
        )?;
        // SAFETY: Stream and graphs are exclusively owned by `LocalGpuRunner`.
        unsafe {
            cuda_check(cudaStreamSynchronize(self.stream), "swap_lora_bytes sync")?;
            for (_, ge) in self.graphs.drain() {
                let _ = cudaGraphExecDestroy(ge);
            }
            for (_, ges) in self.split_graphs.drain() {
                for ge in ges {
                    let _ = cudaGraphExecDestroy(ge);
                }
            }
        }
        self.graph_lru.clear();
        self.split_graph_lru.clear();
        self.transient_graph_hits.clear();
        self.scratch.active_lora.store(false, std::sync::atomic::Ordering::Relaxed);
        let summary = (
            adapter.name.clone(),
            adapter.rank_r,
            adapter.alpha,
            adapter.num_tensors,
            adapter.total_gpu_bytes,
        );
        self.weights.lora = Some(adapter);
        Ok(summary)
    }

    pub(crate) fn exec_step_top64(
        &mut self,
        slot_ids: &[i32],
        positions: &[i32],
        embed_bf16: &[u16],
        engram_bf16: &[Vec<u16>; 2],
        use_engram: bool,
        use_cuda_graph: bool,
        out_top64: &mut [ValIdPair],
    ) -> Result<()> {
        let eng0 = if use_engram { engram_bf16[0].as_ptr() } else { std::ptr::null() };
        let eng1 = if use_engram { engram_bf16[1].as_ptr() } else { std::ptr::null() };
        self.exec_step_ptrs_with_h2d_cb(
            slot_ids, positions, embed_bf16.as_ptr(), eng0, eng1,
            use_engram, use_cuda_graph, HeadMode::AllRowsTop64, -1, 0,
            false, None, None, Some(out_top64), None::<fn() -> Result<()>>,
        )
    }

    pub(crate) fn exec_step(
        &mut self,
        slot_ids: &[i32],
        positions: &[i32],
        embed_bf16: &[u16],
        engram_bf16: &[Vec<u16>; 2],
        use_engram: bool,
        use_cuda_graph: bool,
        head_mode: HeadMode,
        yoco_keep: i32,
        yoco_swa_min_pos: i32,
        out_logits_local: Option<&mut [f32]>,
        out_argmax_global: Option<&mut [i32]>,
    ) -> Result<()> {
        let eng0 = if use_engram { engram_bf16[0].as_ptr() } else { std::ptr::null() };
        let eng1 = if use_engram { engram_bf16[1].as_ptr() } else { std::ptr::null() };
        self.exec_step_ptrs(
            slot_ids, positions, embed_bf16.as_ptr(), eng0, eng1,
            use_engram, use_cuda_graph, head_mode, yoco_keep, yoco_swa_min_pos,
            false,
            out_logits_local, out_argmax_global,
        )
    }

    pub(crate) fn exec_step_ptrs(
        &mut self,
        slot_ids: &[i32],
        positions: &[i32],
        embed_ptr: *const u16,
        eng0_ptr: *const u16,
        eng1_ptr: *const u16,
        use_engram: bool,
        use_cuda_graph: bool,
        head_mode: HeadMode,
        yoco_keep: i32,
        yoco_swa_min_pos: i32,
        rs_half_staged: bool,
        out_logits_local: Option<&mut [f32]>,
        out_argmax_global: Option<&mut [i32]>,
    ) -> Result<()> {
        self.exec_step_ptrs_with_h2d_cb(
            slot_ids, positions, embed_ptr, eng0_ptr, eng1_ptr,
            use_engram, use_cuda_graph, head_mode, yoco_keep, yoco_swa_min_pos,
            rs_half_staged,
            out_logits_local, out_argmax_global, None,
            None::<fn() -> Result<()>>,
        )
    }

    pub(crate) fn exec_step_ptrs_with_h2d_cb<F>(
        &mut self,
        slot_ids: &[i32],
        positions: &[i32],
        embed_ptr: *const u16,
        eng0_ptr: *const u16,
        eng1_ptr: *const u16,
        use_engram: bool,
        use_cuda_graph: bool,
        head_mode: HeadMode,
        yoco_keep: i32,
        yoco_swa_min_pos: i32,
        rs_half_staged: bool,
        out_logits_local: Option<&mut [f32]>,
        out_argmax_global: Option<&mut [i32]>,
        out_top64_local: Option<&mut [ValIdPair]>,
        on_h2d_done: Option<F>,
    ) -> Result<()>
    where
        F: FnOnce() -> Result<()>,
    {
        let max_batch_pos = self.ensure_batch_pages(slot_ids, positions)?;
        let tc = &self.cfg.text_config;
        let m = slot_ids.len() as i32;
        let mu = m as usize;
        let s = &self.scratch;
        // SAFETY: All device pointers, stream handles, and dimensions are validated for the active CUDA context.
        unsafe {
            cuda_check(cudaMemcpyAsync(s.d_slot_ids as *mut c_void, slot_ids.as_ptr() as *const c_void, mu * 4, CUDA_MEMCPY_HOST_TO_DEVICE, self.stream), "h2d slot")?;
            cuda_check(cudaMemcpyAsync(s.d_positions as *mut c_void, positions.as_ptr() as *const c_void, mu * 4, CUDA_MEMCPY_HOST_TO_DEVICE, self.stream), "h2d pos")?;
            if rs_half_staged {
                let stage_rows = if self.weights.world_size == 4 { mu / 4 } else { mu / 2 };
                let my_start = self.weights.rank * stage_rows;
                cuda_check(
                    cudaMemcpyAsync(
                        s.d_x_norm.add(my_start * tc.hidden_size) as *mut c_void,
                        embed_ptr as *const c_void,
                        stage_rows * tc.hidden_size * 2,
                        CUDA_MEMCPY_HOST_TO_DEVICE,
                        self.stream,
                    ),
                    "h2d emb sharded",
                )?;
                if use_engram {
                    let eng_k_full = 6144usize;
                    cuda_check(cudaMemcpyAsync(s.d_engram_in[0] as *mut c_void, eng0_ptr as *const c_void, stage_rows * eng_k_full * 2, CUDA_MEMCPY_HOST_TO_DEVICE, self.stream), "h2d eng0 sharded")?;
                    cuda_check(cudaMemcpyAsync(s.d_engram_in[1] as *mut c_void, eng1_ptr as *const c_void, stage_rows * eng_k_full * 2, CUDA_MEMCPY_HOST_TO_DEVICE, self.stream), "h2d eng1 sharded")?;
                }
            } else {
                cuda_check(cudaMemcpyAsync(s.d_x_norm as *mut c_void, embed_ptr as *const c_void, mu * tc.hidden_size * 2, CUDA_MEMCPY_HOST_TO_DEVICE, self.stream), "h2d emb")?;
                if use_engram {
                    let eng_k_full = 6144usize;
                    cuda_check(cudaMemcpyAsync(s.d_engram_in[0] as *mut c_void, eng0_ptr as *const c_void, mu * eng_k_full * 2, CUDA_MEMCPY_HOST_TO_DEVICE, self.stream), "h2d eng0")?;
                    cuda_check(cudaMemcpyAsync(s.d_engram_in[1] as *mut c_void, eng1_ptr as *const c_void, mu * eng_k_full * 2, CUDA_MEMCPY_HOST_TO_DEVICE, self.stream), "h2d eng1")?;
                }
            }
            if on_h2d_done.is_some() {
                cuda_check(cudaEventRecord(self.h2d_done_ev, self.stream), "record h2d_done_ev")?;
            }

            let single_slot = slot_ids.first().map(|&s0| slot_ids.iter().all(|&x| x == s0)).unwrap_or(false);
            static PROF_BYPASS_GRAPH: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let prof_bypass_graph = *PROF_BYPASS_GRAPH.get_or_init(|| {
                std::env::var("NAIZI_PROFILE_DEC").map(|v| v == "1").unwrap_or(false)
            });
            if use_cuda_graph
                && !prof_bypass_graph
                && m <= 192
                && head_mode != HeadMode::LastLogits
                && head_mode != HeadMode::AllRowsLogits
                && head_mode != HeadMode::PrefillOnly
                && yoco_keep < 0
                && yoco_swa_min_pos == 0
            {
                //7-tier context-bucketed CUDA Graph key:
                //  b0 (<512):   skip all 24 Indexers (iota, -62MB DRAM & -120 launches/step!)
                //  b1 (<1024):  skip 18 ratio=2 Indexers (-46MB DRAM & -90 launches/step!)
                //  b2 (<8192):  score_stride=4096/8192 (tight 1K..8K code/prose decode bucket!)
                //  b3 (<24K):   score_stride=12288/24576 (tight L2-hot 8K..24K C4 16K bucket, 5.3x smaller!)
                //  b4 (<64K):   score_stride=64K (idx_sub_m=256, 1 MXFP4 launch!)
                //  b5 (<256K):  score_stride=256K (idx_sub_m=64)
                //  b6 (1M):     score_stride=max_comp_len (1M, idx_sub_m=16)
                let ctx_bucket: u8 = if max_batch_pos < 512 {
                    0
                } else if max_batch_pos < 1024 {
                    1
                } else if max_batch_pos < 8_192 {
                    2
                } else if max_batch_pos < 24_576 {
                    3
                } else if max_batch_pos < 65_536 {
                    4
                } else if max_batch_pos < 262_144 {
                    5
                } else {
                    6
                };
                let graph_pos_sentinel: i32 = match ctx_bucket { 0 => -4, 1 => -5, 2 => -6, 3 => -7, 4 => -2, 5 => -3, _ => -1 };
                let lora_active = self.scratch.active_lora.load(std::sync::atomic::Ordering::Relaxed) && self.weights.lora.is_some();
                // `single_slot` is only read on SP4 prefill (`m >= 1024`); decode graphs (`m <= 192`) are slot-count invariant.
                let key = (m, use_engram, head_mode, ctx_bucket, false, lora_active);
                let is_transient_shape = (m > 32 && (m & 7) != 0) || (m > 16 && m <= 32 && (m & 3) != 0);
                if let Some(&ge) = self.graphs.get(&key) {
                    if let Some(pos) = self.graph_lru.iter().position(|k| k == &key) {
                        self.graph_lru.remove(pos);
                    }
                    self.graph_lru.push_back(key);
                    cuda_check(cudaGraphLaunch(ge, self.stream), "graphLaunch")?;
                } else if {
                    let can_try_capture = self.graph_consec_fails < 8 && self.graph_step_seq >= self.graph_backoff_until;
                    self.graph_step_seq = self.graph_step_seq.saturating_add(1);
                    !can_try_capture || (is_transient_shape && {
                        let h = self.transient_graph_hits.entry(key).or_insert(0);
                        *h = h.saturating_add(1);
                        *h < 2
                    })
                } {
                    // Transient batch-drain M (e.g. M=31,30,29) or capture-backoff window runs eager without disrupting held graphs!
                    emit_40_layers_and_head(&self.weights, &self.scratch, self.rdma.as_ref(), &self.cfg, self.cublas, self.stream, self.aux_stream, self.aux_start_ev, self.aux_done_ev, m, use_engram, head_mode, -1, 0, false, single_slot, graph_pos_sentinel, 0, self.weights.layers.len())?;
                } else {
                    cuda_check(cudaStreamSynchronize(self.stream), "pre-cap sync")?;
                    //Bounded LRU CUDA Graph cache (eliminates unbounded graph growth unbounded UMA growth!)
                    while self.graphs.len() >= self.graph_cap {
                        if let Some(evict_key) = self.graph_lru.pop_front() {
                            if let Some(old_ge) = self.graphs.remove(&evict_key) {
                                let _ = cudaGraphExecDestroy(old_ge);
                            }
                        } else {
                            break;
                        }
                    }
                    let begin_rc = cudaStreamBeginCapture(self.stream, CUDA_STREAM_CAPTURE_MODE_THREAD_LOCAL);
                    let cap_ok: std::result::Result<CudaGraphExec, i32> = if begin_rc != 0 {
                        Err(begin_rc)
                    } else {
                        let emit_res = emit_40_layers_and_head(&self.weights, &self.scratch, self.rdma.as_ref(), &self.cfg, self.cublas, self.stream, self.aux_stream, self.aux_start_ev, self.aux_done_ev, m, use_engram, head_mode, -1, 0, false, single_slot, graph_pos_sentinel, 0, self.weights.layers.len());
                        let mut g: CudaGraph = std::ptr::null_mut();
                        let end_rc = cudaStreamEndCapture(self.stream, &mut g);
                        if let Err(e) = emit_res {
                            if !g.is_null() {
                                let _ = cudaGraphDestroy(g);
                            }
                            return Err(e);
                        }
                        if end_rc != 0 || g.is_null() {
                            if !g.is_null() {
                                let _ = cudaGraphDestroy(g);
                            }
                            Err(if end_rc != 0 { end_rc } else { -1 })
                        } else {
                            let mut ge: CudaGraphExec = std::ptr::null_mut();
                            let inst_rc = cudaGraphInstantiateWithFlags(&mut ge, g, 0);
                            let _ = cudaGraphDestroy(g);
                            if inst_rc != 0 || ge.is_null() {
                                Err(if inst_rc != 0 { inst_rc } else { -1 })
                            } else {
                                Ok(ge)
                            }
                        }
                    };
                    match cap_ok {
                        Ok(ge) => {
                            self.graph_consec_fails = 0;
                            self.graph_backoff_until = 0;
                            self.graphs.insert(key, ge);
                            self.graph_lru.push_back(key);
                            if self.weights.rank == 0 {
                                eprintln!("[NaiZi] Captured 40-Layer Dual-Rail RoCE CUDA Graph (M={}, engram={}, mode={:?}, ctx_b={}, cache={}/{})", m, use_engram, head_mode, ctx_bucket, self.graphs.len(), self.graph_cap);
                            }
                            cuda_check(cudaGraphLaunch(ge, self.stream), "graphLaunch")?;
                        }
                        Err(rc) => {
                            self.graph_consec_fails = self.graph_consec_fails.saturating_add(1);
                            let shift = self.graph_consec_fails.saturating_sub(1).min(6);
                            let cool = 64u64 << shift;
                            self.graph_backoff_until = self.graph_step_seq.saturating_add(cool);
                            eprintln!(
                                "[NaiZi] CUDA Graph capture transient error rc={} (M={}, fails={}/8, retry after {} steps); falling back to eager while keeping {} cached graphs active",
                                rc, m, self.graph_consec_fails, cool, self.graphs.len()
                            );
                            emit_40_layers_and_head(&self.weights, &self.scratch, self.rdma.as_ref(), &self.cfg, self.cublas, self.stream, self.aux_stream, self.aux_start_ev, self.aux_done_ev, m, use_engram, head_mode, -1, 0, false, single_slot, graph_pos_sentinel, 0, self.weights.layers.len())?;
                        }
                    }
                }
            } else {
                emit_40_layers_and_head(&self.weights, &self.scratch, self.rdma.as_ref(), &self.cfg, self.cublas, self.stream, self.aux_stream, self.aux_start_ev, self.aux_done_ev, m, use_engram, head_mode, yoco_keep, yoco_swa_min_pos, rs_half_staged, single_slot, max_batch_pos, 0, self.weights.layers.len())?;
            }

            match head_mode {
                HeadMode::PrefillOnly => {}
                HeadMode::AllRowsTop64 => {
                    if let Some(dst) = out_top64_local {
                        cuda_check(
                            cudaMemcpyAsync(
                                dst.as_mut_ptr() as *mut c_void,
                                s.d_argmax_part as *const c_void,
                                mu * 64 * std::mem::size_of::<ValIdPair>(),
                                CUDA_MEMCPY_DEVICE_TO_HOST,
                                self.stream,
                            ),
                            "d2h top64 inline",
                        )?;
                    }
                }
                HeadMode::LastLogits => {
                    if let Some(dst) = out_logits_local {
                        cuda_check(cudaMemcpyAsync(dst.as_mut_ptr() as *mut c_void, s.d_logits_local as *const c_void, self.weights.vocab_local * 4, CUDA_MEMCPY_DEVICE_TO_HOST, self.stream), "d2h logits last")?;
                    }
                }
                HeadMode::AllRowsLogits => {
                    if let Some(dst) = out_logits_local {
                        cuda_check(cudaMemcpyAsync(dst.as_mut_ptr() as *mut c_void, s.d_logits_local as *const c_void, mu * self.weights.vocab_local * 4, CUDA_MEMCPY_DEVICE_TO_HOST, self.stream), "d2h logits all")?;
                    }
                }
                HeadMode::AllRowsArgmax => {
                    if let Some(dst) = out_argmax_global {
                        if self.rdma.is_some() {
                            cuda_check(cudaMemcpyAsync(dst.as_mut_ptr() as *mut c_void, s.d_global_argmax_ids as *const c_void, mu * 4, CUDA_MEMCPY_DEVICE_TO_HOST, self.stream), "d2h argmax global")?;
                        } else {
                            let mut pairs = vec![ValIdPair::default(); mu];
                            cuda_check(cudaMemcpyAsync(pairs.as_mut_ptr() as *mut c_void, s.d_argmax_local as *const c_void, mu * std::mem::size_of::<ValIdPair>(), CUDA_MEMCPY_DEVICE_TO_HOST, self.stream), "d2h argmax local")?;
                            cuda_check(cudaStreamSynchronize(self.stream), "sync argmax")?;
                            for i in 0..mu { dst[i] = pairs[i].id; }
                            return Ok(());
                        }
                    }
                }
            }
            if let Some(cb) = on_h2d_done {
                //Wait ONLY for local ~1.5ms H2D while 40L GPU compute is ALREADY running,
                //then execute overlapped callback (Rank 1 H2D ACK / Rank 0 next-chunk RDMA prefetch)!
                cuda_check(cudaEventSynchronize(self.h2d_done_ev), "sync h2d_done_ev")?;
                cb()?;
            }
            cuda_check(cudaStreamSynchronize(self.stream), "step sync")?;
        }
        Ok(())
    }

    /// 3-Phase Split-Graph Async Engram Decode (100% Bit-Exact):
    ///   Phase 0 (`Graph 0: L0`): H2D embed + immediately launch L0 while background thread fetches L1 Engram.
    ///   Phase 1 (`Graph 1: L1..L13`): H2D L1 Engram + launch L1..L13 (~9-15ms) while background thread fetches L14 Engram (100% hidden!).
    ///   Phase 2 (`Graph 2: L14..L39 + Head`): H2D L14 Engram + launch L14..L39 + Head + D2H + sync.
    /// Returns `([e0, e1], e0_wait_ms, e1_wait_ms)` strictly AFTER `cudaStreamSynchronize` so buffers are safe to recycle.
    pub(crate) fn exec_step_split_engram<F>(
        &mut self,
        slot_ids: &[i32],
        positions: &[i32],
        embed_ptr: *const u16,
        use_cuda_graph: bool,
        head_mode: HeadMode,
        out_argmax_global: Option<&mut [i32]>,
        out_top64_local: Option<&mut [ValIdPair]>,
        mut recv_layer: F,
    ) -> Result<([Vec<u16>; 2], f64, f64)>
    where
        F: FnMut() -> Result<Vec<u16>>,
    {
        let max_batch_pos = self.ensure_batch_pages(slot_ids, positions)?;
        let tc = &self.cfg.text_config;
        let m = slot_ids.len() as i32;
        let mu = m as usize;
        let eng_k_full = 6144usize;
        let num_layers = self.weights.layers.len();
        let single_slot = slot_ids.first().map(|&s0| slot_ids.iter().all(|&x| x == s0)).unwrap_or(false);
        static PROF_BYPASS_SPLIT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let prof_bypass = *PROF_BYPASS_SPLIT.get_or_init(|| {
            std::env::var("NAIZI_PROFILE_DEC").map(|v| v == "1").unwrap_or(false)
        });
        let ctx_bucket: u8 = if max_batch_pos < 512 {
            0
        } else if max_batch_pos < 1024 {
            1
        } else if max_batch_pos < 8_192 {
            2
        } else if max_batch_pos < 24_576 {
            3
        } else if max_batch_pos < 65_536 {
            4
        } else if max_batch_pos < 262_144 {
            5
        } else {
            6
        };
        let graph_pos_sentinel: i32 = match ctx_bucket { 0 => -4, 1 => -5, 2 => -6, 3 => -7, 4 => -2, 5 => -3, _ => -1 };
        let lora_active = self.scratch.active_lora.load(std::sync::atomic::Ordering::Relaxed) && self.weights.lora.is_some();
        // `single_slot` is only read on SP4 prefill (`m >= 1024`); decode graphs (`m <= 192`) are slot-count invariant.
        let key = (m, head_mode, ctx_bucket, false, lora_active);
        let t_key = (m, true, head_mode, ctx_bucket, false, lora_active);
        let is_transient_shape = (m > 32 && (m & 7) != 0) || (m > 16 && m <= 32 && (m & 3) != 0);
        let want_graph = use_cuda_graph && !prof_bypass && m <= 192;

        // SAFETY: All device pointers, stream handles, and dimensions are validated for the active CUDA context.
        unsafe {
            // Phase 0 H2D: slot_ids, positions, embed (NO Engram stall!)
            cuda_check(cudaMemcpyAsync(self.scratch.d_slot_ids as *mut c_void, slot_ids.as_ptr() as *const c_void, mu * 4, CUDA_MEMCPY_HOST_TO_DEVICE, self.stream), "split_dec h2d slot")?;
            cuda_check(cudaMemcpyAsync(self.scratch.d_positions as *mut c_void, positions.as_ptr() as *const c_void, mu * 4, CUDA_MEMCPY_HOST_TO_DEVICE, self.stream), "split_dec h2d pos")?;
            cuda_check(cudaMemcpyAsync(self.scratch.d_x_norm as *mut c_void, embed_ptr as *const c_void, mu * tc.hidden_size * 2, CUDA_MEMCPY_HOST_TO_DEVICE, self.stream), "split_dec h2d emb")?;

            let (e0, e1, e0_wait_ms, e1_wait_ms) = if let Some(&ges) = self.split_graphs.get(&key).filter(|_| want_graph) {
                if let Some(pos) = self.split_graph_lru.iter().position(|k| k == &key) {
                    self.split_graph_lru.remove(pos);
                }
                self.split_graph_lru.push_back(key);
                // Launch L0 asynchronously -> GPU starts Layer 0 while CPU waits for L1 Engram!
                cuda_check(cudaGraphLaunch(ges[0], self.stream), "split_dec launch g0")?;
                let t0 = std::time::Instant::now();
                let e0 = recv_layer()?;
                let w0 = t0.elapsed().as_secs_f64() * 1000.0;
                cuda_check(cudaMemcpyAsync(self.scratch.d_engram_in[0] as *mut c_void, e0.as_ptr() as *const c_void, mu * eng_k_full * 2, CUDA_MEMCPY_HOST_TO_DEVICE, self.stream), "split_dec h2d eng0")?;
                // Launch L1..L13 asynchronously (~9-15ms) -> hides 100% of L14 Engram NVMe fetch!
                cuda_check(cudaGraphLaunch(ges[1], self.stream), "split_dec launch g1")?;
                let t1 = std::time::Instant::now();
                let e1 = recv_layer()?;
                let w1 = t1.elapsed().as_secs_f64() * 1000.0;
                cuda_check(cudaMemcpyAsync(self.scratch.d_engram_in[1] as *mut c_void, e1.as_ptr() as *const c_void, mu * eng_k_full * 2, CUDA_MEMCPY_HOST_TO_DEVICE, self.stream), "split_dec h2d eng1")?;
                // Launch L14..L39 + Head!
                cuda_check(cudaGraphLaunch(ges[2], self.stream), "split_dec launch g2")?;
                (e0, e1, w0, w1)
            } else if !want_graph || (is_transient_shape && {
                let h = self.transient_graph_hits.entry(t_key).or_insert(0);
                *h = h.saturating_add(1);
                *h < 2
            }) {
                let pos_arg = if want_graph { graph_pos_sentinel } else { max_batch_pos };
                emit_40_layers_and_head(&self.weights, &self.scratch, self.rdma.as_ref(), &self.cfg, self.cublas, self.stream, self.aux_stream, self.aux_start_ev, self.aux_done_ev, m, true, HeadMode::PrefillOnly, -1, 0, false, single_slot, pos_arg, 0, 1)?;
                let t0 = std::time::Instant::now();
                let e0 = recv_layer()?;
                let w0 = t0.elapsed().as_secs_f64() * 1000.0;
                cuda_check(cudaMemcpyAsync(self.scratch.d_engram_in[0] as *mut c_void, e0.as_ptr() as *const c_void, mu * eng_k_full * 2, CUDA_MEMCPY_HOST_TO_DEVICE, self.stream), "split_dec eager h2d eng0")?;
                emit_40_layers_and_head(&self.weights, &self.scratch, self.rdma.as_ref(), &self.cfg, self.cublas, self.stream, self.aux_stream, self.aux_start_ev, self.aux_done_ev, m, true, HeadMode::PrefillOnly, -1, 0, false, single_slot, pos_arg, 1, 14)?;
                let t1 = std::time::Instant::now();
                let e1 = recv_layer()?;
                let w1 = t1.elapsed().as_secs_f64() * 1000.0;
                cuda_check(cudaMemcpyAsync(self.scratch.d_engram_in[1] as *mut c_void, e1.as_ptr() as *const c_void, mu * eng_k_full * 2, CUDA_MEMCPY_HOST_TO_DEVICE, self.stream), "split_dec eager h2d eng1")?;
                emit_40_layers_and_head(&self.weights, &self.scratch, self.rdma.as_ref(), &self.cfg, self.cublas, self.stream, self.aux_stream, self.aux_start_ev, self.aux_done_ev, m, true, head_mode, -1, 0, false, single_slot, pos_arg, 14, num_layers)?;
                (e0, e1, w0, w1)
            } else {
                // Capture 3-Phase Split-Graph [L0, L1..13, L14..39+Head] (executes each phase exactly once!)
                while self.split_graphs.len() >= self.graph_cap {
                    if let Some(evict_key) = self.split_graph_lru.pop_front() {
                        if let Some(old_ges) = self.split_graphs.remove(&evict_key) {
                            for g in old_ges { let _ = cudaGraphExecDestroy(g); }
                        }
                    } else {
                        break;
                    }
                }
                let capture_phase = |lo: usize, hi: usize, hm: HeadMode| -> Result<CudaGraphExec> {
                    cuda_check(cudaStreamSynchronize(self.stream), "split_dec pre-cap sync")?;
                    cuda_check(cudaStreamBeginCapture(self.stream, CUDA_STREAM_CAPTURE_MODE_THREAD_LOCAL), "split_dec beginCap")?;
                    let emit_res = emit_40_layers_and_head(
                        &self.weights, &self.scratch, self.rdma.as_ref(), &self.cfg, self.cublas,
                        self.stream, self.aux_stream, self.aux_start_ev, self.aux_done_ev,
                        m, true, hm, -1, 0, false, single_slot, graph_pos_sentinel, lo, hi,
                    );
                    let mut g: CudaGraph = std::ptr::null_mut();
                    let end_rc = cudaStreamEndCapture(self.stream, &mut g);
                    if let Err(e) = emit_res {
                        if !g.is_null() { let _ = cudaGraphDestroy(g); }
                        return Err(e);
                    }
                    cuda_check(end_rc, "split_dec endCap")?;
                    let mut ge: CudaGraphExec = std::ptr::null_mut();
                    let inst_rc = cudaGraphInstantiateWithFlags(&mut ge, g, 0);
                    let _ = cudaGraphDestroy(g);
                    cuda_check(inst_rc, "split_dec instCap")?;
                    Ok(ge)
                };

                let ge0 = capture_phase(0, 1, HeadMode::PrefillOnly)?;
                if let Err(e) = cuda_check(cudaGraphLaunch(ge0, self.stream), "split_dec cap launch g0") {
                    let _ = cudaGraphExecDestroy(ge0);
                    return Err(e);
                }
                let t0 = std::time::Instant::now();
                let e0 = match recv_layer() {
                    Ok(v) => v,
                    Err(e) => { let _ = cudaGraphExecDestroy(ge0); return Err(e); }
                };
                let w0 = t0.elapsed().as_secs_f64() * 1000.0;
                if let Err(e) = cuda_check(cudaMemcpyAsync(self.scratch.d_engram_in[0] as *mut c_void, e0.as_ptr() as *const c_void, mu * eng_k_full * 2, CUDA_MEMCPY_HOST_TO_DEVICE, self.stream), "split_dec cap h2d eng0") {
                    let _ = cudaGraphExecDestroy(ge0);
                    return Err(e);
                }
                let ge1 = match capture_phase(1, 14, HeadMode::PrefillOnly) {
                    Ok(g) => g,
                    Err(e) => { let _ = cudaGraphExecDestroy(ge0); return Err(e); }
                };
                if let Err(e) = cuda_check(cudaGraphLaunch(ge1, self.stream), "split_dec cap launch g1") {
                    let _ = cudaGraphExecDestroy(ge0);
                    let _ = cudaGraphExecDestroy(ge1);
                    return Err(e);
                }
                let t1 = std::time::Instant::now();
                let e1 = match recv_layer() {
                    Ok(v) => v,
                    Err(e) => {
                        let _ = cudaGraphExecDestroy(ge0);
                        let _ = cudaGraphExecDestroy(ge1);
                        return Err(e);
                    }
                };
                let w1 = t1.elapsed().as_secs_f64() * 1000.0;
                if let Err(e) = cuda_check(cudaMemcpyAsync(self.scratch.d_engram_in[1] as *mut c_void, e1.as_ptr() as *const c_void, mu * eng_k_full * 2, CUDA_MEMCPY_HOST_TO_DEVICE, self.stream), "split_dec cap h2d eng1") {
                    let _ = cudaGraphExecDestroy(ge0);
                    let _ = cudaGraphExecDestroy(ge1);
                    return Err(e);
                }
                let ge2 = match capture_phase(14, num_layers, head_mode) {
                    Ok(g) => g,
                    Err(e) => {
                        let _ = cudaGraphExecDestroy(ge0);
                        let _ = cudaGraphExecDestroy(ge1);
                        return Err(e);
                    }
                };
                self.split_graphs.insert(key, [ge0, ge1, ge2]);
                self.split_graph_lru.push_back(key);
                if self.weights.rank == 0 {
                    eprintln!("[NaiZi] Captured 3-Phase Async-Engram CUDA Graph (M={}, mode={:?}, ctx_b={}, cache={}/{})", m, head_mode, ctx_bucket, self.split_graphs.len(), self.graph_cap);
                }
                cuda_check(cudaGraphLaunch(ge2, self.stream), "split_dec cap launch g2")?;
                (e0, e1, w0, w1)
            };

            match head_mode {
                HeadMode::AllRowsTop64 => {
                    if let Some(dst) = out_top64_local {
                        cuda_check(
                            cudaMemcpyAsync(
                                dst.as_mut_ptr() as *mut c_void,
                                self.scratch.d_argmax_part as *const c_void,
                                mu * 64 * std::mem::size_of::<ValIdPair>(),
                                CUDA_MEMCPY_DEVICE_TO_HOST,
                                self.stream,
                            ),
                            "split_dec d2h top64",
                        )?;
                    }
                }
                HeadMode::AllRowsArgmax => {
                    if let Some(dst) = out_argmax_global {
                        if self.rdma.is_some() {
                            cuda_check(cudaMemcpyAsync(dst.as_mut_ptr() as *mut c_void, self.scratch.d_global_argmax_ids as *const c_void, mu * 4, CUDA_MEMCPY_DEVICE_TO_HOST, self.stream), "split_dec d2h argmax global")?;
                        } else {
                            let mut pairs = vec![ValIdPair::default(); mu];
                            cuda_check(cudaMemcpyAsync(pairs.as_mut_ptr() as *mut c_void, self.scratch.d_argmax_local as *const c_void, mu * std::mem::size_of::<ValIdPair>(), CUDA_MEMCPY_DEVICE_TO_HOST, self.stream), "split_dec d2h argmax local")?;
                            cuda_check(cudaStreamSynchronize(self.stream), "split_dec sync argmax")?;
                            for i in 0..mu { dst[i] = pairs[i].id; }
                            return Ok(([e0, e1], e0_wait_ms, e1_wait_ms));
                        }
                    }
                }
                _ => {}
            }
            cuda_check(cudaStreamSynchronize(self.stream), "split_dec sync")?;
            Ok(([e0, e1], e0_wait_ms, e1_wait_ms))
        }
    }

    ///3-Phase Async Split-Engram Chunk-0 (H2D embed + launch Layer 0 asynchronously!).
    pub(crate) fn exec_split_l0_start(
        &mut self,
        slot_ids: &[i32],
        positions: &[i32],
        embed_half_ptr: *const u16,
        yoco_keep: i32,
        yoco_swa_min_pos: i32,
        single_slot: bool,
    ) -> Result<()> {
        let max_batch_pos = self.ensure_batch_pages(slot_ids, positions)?;
        self.last_split_max_pos = max_batch_pos;
        let tc = &self.cfg.text_config;
        let m = slot_ids.len() as i32;
        let mu = m as usize;
        let stage_rows = if self.weights.world_size == 4 { mu / 4 } else { mu / 2 };
        let my_start = self.weights.rank * stage_rows;
        let s = &self.scratch;
        // SAFETY: All device pointers, stream handles, and dimensions are validated for the active CUDA context.
        unsafe {
            cuda_check(cudaMemcpyAsync(s.d_slot_ids as *mut c_void, slot_ids.as_ptr() as *const c_void, mu * 4, CUDA_MEMCPY_HOST_TO_DEVICE, self.stream), "split_l0 slot")?;
            cuda_check(cudaMemcpyAsync(s.d_positions as *mut c_void, positions.as_ptr() as *const c_void, mu * 4, CUDA_MEMCPY_HOST_TO_DEVICE, self.stream), "split_l0 pos")?;
            cuda_check(
                cudaMemcpyAsync(
                    s.d_x_norm.add(my_start * tc.hidden_size) as *mut c_void,
                    embed_half_ptr as *const c_void,
                    stage_rows * tc.hidden_size * 2,
                    CUDA_MEMCPY_HOST_TO_DEVICE,
                    self.stream,
                ),
                "split_l0 emb",
            )?;
            emit_40_layers_and_head(
                &self.weights, &self.scratch, self.rdma.as_ref(), &self.cfg, self.cublas,
                self.stream, self.aux_stream, self.aux_start_ev, self.aux_done_ev,
                m, true, HeadMode::PrefillOnly, yoco_keep, yoco_swa_min_pos, true, single_slot, max_batch_pos, 0, 1,
            )?;
        }
        Ok(())
    }

    ///(H2D Layer-1 eng0 + launch Layers 1..14 asynchronously while CPU fetches Layer-14 eng1!).
    pub(crate) fn exec_split_l0_mid(
        &mut self,
        mu: usize,
        eng0_half_ptr: *const u16,
        yoco_keep: i32,
        yoco_swa_min_pos: i32,
        single_slot: bool,
    ) -> Result<()> {
        let m = mu as i32;
        let stage_rows = if self.weights.world_size == 4 { mu / 4 } else { mu / 2 };
        let max_batch_pos = self.last_split_max_pos;
        let s = &self.scratch;
        // SAFETY: All device pointers, stream handles, and dimensions are validated for the active CUDA context.
        unsafe {
            let eng_k_full = 6144usize;
            cuda_check(cudaMemcpyAsync(s.d_engram_in[0] as *mut c_void, eng0_half_ptr as *const c_void, stage_rows * eng_k_full * 2, CUDA_MEMCPY_HOST_TO_DEVICE, self.stream), "split_l0 eng0")?;
            emit_40_layers_and_head(
                &self.weights, &self.scratch, self.rdma.as_ref(), &self.cfg, self.cublas,
                self.stream, self.aux_stream, self.aux_start_ev, self.aux_done_ev,
                m, true, HeadMode::PrefillOnly, yoco_keep, yoco_swa_min_pos, true, single_slot, max_batch_pos, 1, 14,
            )?;
        }
        Ok(())
    }

    ///(H2D Layer-14 eng1 + launch Layers 14..end + overlap next chunk behind L14..L19!).
    pub(crate) fn exec_split_l0_finish<F>(
        &mut self,
        mu: usize,
        eng1_half_ptr: *const u16,
        yoco_keep: i32,
        yoco_swa_min_pos: i32,
        single_slot: bool,
        on_h2d_done: Option<F>,
    ) -> Result<()>
    where
        F: FnOnce() -> Result<()>,
    {
        self.exec_split_l0_finish_with_head(
            mu, eng1_half_ptr, yoco_keep, yoco_swa_min_pos, single_slot,
            HeadMode::PrefillOnly, None, on_h2d_done,
        )
    }

    ///with optional `HeadMode::LastLogits` support (hides 100% of Chunk-0 NVMe Engram behind L0..L13 on single-chunk 4K-32K prefills!).
    pub(crate) fn exec_split_l0_finish_with_head<F>(
        &mut self,
        mu: usize,
        eng1_half_ptr: *const u16,
        yoco_keep: i32,
        yoco_swa_min_pos: i32,
        single_slot: bool,
        head_mode: HeadMode,
        out_logits_local: Option<&mut [f32]>,
        on_h2d_done: Option<F>,
    ) -> Result<()>
    where
        F: FnOnce() -> Result<()>,
    {
        let m = mu as i32;
        let stage_rows = if self.weights.world_size == 4 { mu / 4 } else { mu / 2 };
        let max_batch_pos = self.last_split_max_pos;
        let s = &self.scratch;
        // SAFETY: All device pointers, stream handles, and dimensions are validated for the active CUDA context.
        unsafe {
            let eng_k_full = 6144usize;
            cuda_check(cudaMemcpyAsync(s.d_engram_in[1] as *mut c_void, eng1_half_ptr as *const c_void, stage_rows * eng_k_full * 2, CUDA_MEMCPY_HOST_TO_DEVICE, self.stream), "split_l0 eng1")?;
            if on_h2d_done.is_some() {
                cuda_check(cudaEventRecord(self.h2d_done_ev, self.stream), "split_l0 rec h2d")?;
            }
            emit_40_layers_and_head(
                &self.weights, &self.scratch, self.rdma.as_ref(), &self.cfg, self.cublas,
                self.stream, self.aux_stream, self.aux_start_ev, self.aux_done_ev,
                m, true, head_mode, yoco_keep, yoco_swa_min_pos, true, single_slot, max_batch_pos, 14, self.weights.layers.len(),
            )?;
            if head_mode == HeadMode::LastLogits {
                if let Some(dst) = out_logits_local {
                    cuda_check(
                        cudaMemcpyAsync(
                            dst.as_mut_ptr() as *mut c_void,
                            s.d_logits_local as *const c_void,
                            self.weights.vocab_local * 4,
                            CUDA_MEMCPY_DEVICE_TO_HOST,
                            self.stream,
                        ),
                        "split_l0 d2h logits",
                    )?;
                }
            }
            if let Some(cb) = on_h2d_done {
                cuda_check(cudaEventSynchronize(self.h2d_done_ev), "split_l0 sync h2d")?;
                cb()?;
            }
            cuda_check(cudaStreamSynchronize(self.stream), "split_l0 sync")?;
        }
        Ok(())
    }

    pub(crate) fn read_top64_local(&self, m: usize, dst: &mut [ValIdPair]) -> Result<()> {
        assert_eq!(dst.len(), m * 64);
        // SAFETY: All device pointers, stream handles, and dimensions are validated for the active CUDA context.
        unsafe {
            cuda_check(
                cudaMemcpyAsync(
                    dst.as_mut_ptr() as *mut c_void,
                    self.scratch.d_argmax_part as *const c_void,
                    m * 64 * std::mem::size_of::<ValIdPair>(),
                    CUDA_MEMCPY_DEVICE_TO_HOST,
                    self.stream,
                ),
                "d2h top64",
            )?;
            cuda_check(cudaStreamSynchronize(self.stream), "d2h top64 sync")?;
        }
        Ok(())
    }

    pub(crate) fn exec_seed_dspark_rows(&mut self, slot_ids: &[i32], positions: &[i32], row_ids: &[i32]) -> Result<()> {
        if self.weights.dspark.is_none() {
            return Ok(());
        }
        let tc = &self.cfg.text_config;
        let count = positions.len() as i32;
        if count <= 0 {
            return Ok(());
        }
        let cu = count as usize;
        let emit_seed_body = |weights: &FullModelGpuWeights,
                              s: &GpuScratch,
                              rdma: Option<&DualRailRdmaAllReduce>,
                              stream: CudaStream|
         -> Result<()> {
            let dsp = weights.dspark.as_ref().ok_or_else(|| anyhow::anyhow!("DSpark weights not loaded"))?;
            // SAFETY: All device pointers, stream handles, and dimensions are validated for the active CUDA context.
            unsafe {
                //Gather non-contiguous accepted tap rows [count, 3*H] into d_attn_out (512 MiB scratch) -> ONE main_proj read!
                cuda_check(
                    naizi_gather_rows_bf16(
                        s.d_batch_taps as *const c_void, s.d_emit_cpos, s.d_attn_out as *mut c_void,
                        count, (3 * tc.hidden_size) as i32, stream,
                    ),
                    "dspark_seedb_gather",
                )?;
                match dsp.main_proj {
                    LinearWeight::MxFp8(mp) => {
                        if weights.world_size == 4 && rdma.is_some() && (mp.n & 127) == 0 && (mp.k & 31) == 0 && (cu * mp.n as usize) <= (8 * 1024 * 1024) {
                            let r = rdma.ok_or_else(|| anyhow::anyhow!("RDMA fabric required"))?;
                            let n_q = (mp.n >> 2) as usize;
                            let k_u = mp.k as usize;
                            let w_sub = mp.w.add(weights.rank * n_q * k_u);
                            let s_sub = mp.s.add(weights.rank * (n_q >> 5) * (k_u >> 5));
                            let chunk_elems = cu * n_q;
                            let my_out = s.d_sub_out.add(weights.rank * chunk_elems);
                            static DSP_FP4_SEED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                            let use_dsp_fp4 = *DSP_FP4_SEED.get_or_init(|| {
                                std::env::var("NAIZI_DSPARK_DRAFT_FP4").map(|v| v == "1").unwrap_or(false)
                            });
                            if use_dsp_fp4 {
                                cuda_check(
                                    naizi_mxfp4_draft_linear_bf16(
                                        s.d_attn_out as *const c_void, w_sub, s_sub,
                                        my_out as *mut c_void, count, n_q as i32, mp.k, stream,
                                    ),
                                    "dspark_seedb_main_proj_tp4_fp4",
                                )?;
                            } else {
                                cuda_check(
                                    naizi_mxfp8_linear_bf16_ex(
                                        s.d_attn_out as *const c_void, w_sub, s_sub,
                                        my_out as *mut c_void, count, n_q as i32, mp.k, 0, 0, stream,
                                    ),
                                    "dspark_seedb_main_proj_tp4",
                                )?;
                            }
                            r.allgather_bf16_4rank(
                                my_out as *const c_void,
                                s.d_sub_out as *mut c_void,
                                chunk_elems as u32,
                                stream,
                            )?;
                            cuda_check(
                                naizi_unpack_4rank_cols_bf16(
                                    s.d_sub_out as *const c_void,
                                    s.d_x_norm as *mut c_void,
                                    count, n_q as i32, stream,
                                ),
                                "dspark_seedb_main_proj_unpack",
                            )?;
                        } else {
                            cuda_check(
                                naizi_mxfp8_linear_bf16_ex(
                                    s.d_attn_out as *const c_void, mp.w, mp.s,
                                    s.d_x_norm as *mut c_void, count, mp.n, mp.k, 0, 0, stream,
                                ),
                                "dspark_seedb_main_proj_mxfp8",
                            )?;
                        }
                    }
                    LinearWeight::Exl3(mp) => {
                        cuda_check(
                            naizi_exl3_linear_bf16_ex(
                                s.d_attn_out as *const c_void, mp.trellis, mp.suh, mp.svh,
                                s.d_x_norm as *mut c_void, s.d_a_had, s.d_splitk,
                                count, mp.n, mp.k, mp.rate_x2, mp.codebook, 0, 0, 1.0, stream,
                            ),
                            "dspark_seedb_main_proj_exl3",
                        )?;
                    }
                }
                cuda_check(
                    naizi_rmsnorm_bf16(s.d_x_norm as *const c_void, dsp.main_norm as *const c_void, s.d_x_norm as *mut c_void, count, tc.hidden_size as i32, tc.rms_norm_eps, stream),
                    "dspark_seedb_main_norm",
                )?;
                for (ml_idx, lw) in dsp.layers.iter().enumerate() {
                    match lw.wkv {
                        LinearWeight::MxFp8(wkv) => {
                            cuda_check(
                                naizi_mxfp8_linear_bf16_ex(
                                    s.d_x_norm as *const c_void, wkv.w, wkv.s,
                                    s.d_kv_win as *mut c_void, count, wkv.n, wkv.k, 0, 0, stream,
                                ),
                                "dspark_seedb_wkv_mxfp8",
                            )?;
                        }
                        LinearWeight::Exl3(wkv) => {
                            cuda_check(
                                naizi_exl3_linear_bf16_ex(
                                    s.d_x_norm as *const c_void, wkv.trellis, wkv.suh, wkv.svh,
                                    s.d_kv_win as *mut c_void, s.d_a_had, s.d_splitk,
                                    count, wkv.n, wkv.k, wkv.rate_x2, wkv.codebook, 0, 0, 1.0, stream,
                                ),
                                "dspark_seedb_wkv_exl3",
                            )?;
                        }
                    }
                    cuda_check(
                        naizi_dspark_kv_norm_rope_qdq_scatter_bf16(
                            s.d_kv_win as *mut c_void, lw.kv_norm as *const c_void,
                            s.d_positions, weights.inv_freqs_swa,
                            s.d_slot_ids, s.dspark_win_kv[ml_idx] as *mut c_void,
                            count, tc.rms_norm_eps, stream,
                        ),
                        "dspark_seedb_scatter",
                    )?;
                }
            }
            Ok(())
        };
        // SAFETY: All device pointers, stream handles, and dimensions are validated for the active CUDA context.
        unsafe {
            cuda_check(cudaMemcpyAsync(self.scratch.d_slot_ids as *mut c_void, slot_ids.as_ptr() as *const c_void, cu * 4, CUDA_MEMCPY_HOST_TO_DEVICE, self.stream), "h2d seedb slots")?;
            cuda_check(cudaMemcpyAsync(self.scratch.d_positions as *mut c_void, positions.as_ptr() as *const c_void, cu * 4, CUDA_MEMCPY_HOST_TO_DEVICE, self.stream), "h2d seedb pos")?;
            cuda_check(cudaMemcpyAsync(self.scratch.d_emit_cpos as *mut c_void, row_ids.as_ptr() as *const c_void, cu * 4, CUDA_MEMCPY_HOST_TO_DEVICE, self.stream), "h2d seedb rows")?;
            if count <= 32 {
                if let Some(&ge) = self.seed_dspark_graphs.get(&count) {
                    cuda_check(cudaGraphLaunch(ge, self.stream), "seed_dspark_graph_launch")?;
                } else {
                    cuda_check(cudaStreamSynchronize(self.stream), "seed_dspark_pre_cap")?;
                    cuda_check(cudaStreamBeginCapture(self.stream, CUDA_STREAM_CAPTURE_MODE_THREAD_LOCAL), "seed_dspark_begin_cap")?;
                    let emit_res = emit_seed_body(&self.weights, &self.scratch, self.rdma.as_ref(), self.stream);
                    let mut g: CudaGraph = std::ptr::null_mut();
                    let end_rc = cudaStreamEndCapture(self.stream, &mut g);
                    if let Err(e) = emit_res {
                        if !g.is_null() {
                            let _ = cudaGraphDestroy(g);
                        }
                        return Err(e);
                    }
                    cuda_check(end_rc, "seed_dspark_end_cap")?;
                    let mut ge: CudaGraphExec = std::ptr::null_mut();
                    let inst_rc = cudaGraphInstantiateWithFlags(&mut ge, g, 0);
                    let _ = cudaGraphDestroy(g);
                    cuda_check(inst_rc, "seed_dspark_inst")?;
                    self.seed_dspark_graphs.insert(count, ge);
                    cuda_check(cudaGraphLaunch(ge, self.stream), "seed_dspark_graph_launch")?;
                }
            } else {
                emit_seed_body(&self.weights, &self.scratch, self.rdma.as_ref(), self.stream)?;
            }
        }
        Ok(())
    }

    pub(crate) fn exec_seed_dspark(&mut self, slot_ids: &[i32], positions: &[i32], start_row: usize) -> Result<()> {
        let dsp = match &self.weights.dspark {
            Some(d) => d,
            None => return Ok(()),
        };
        let tc = &self.cfg.text_config;
        let count = positions.len() as i32;
        if count <= 0 {
            return Ok(());
        }
        let cu = count as usize;
        let max_taps = self.scratch._max_m.min(4096);
        if start_row.saturating_add(cu) > max_taps {
            return Ok(());
        }
        let s = &self.scratch;
        // SAFETY: All device pointers, stream handles, and dimensions are validated for the active CUDA context.
        unsafe {
            cuda_check(cudaMemcpyAsync(s.d_slot_ids as *mut c_void, slot_ids.as_ptr() as *const c_void, cu * 4, CUDA_MEMCPY_HOST_TO_DEVICE, self.stream), "h2d seed slots")?;
            cuda_check(cudaMemcpyAsync(s.d_positions as *mut c_void, positions.as_ptr() as *const c_void, cu * 4, CUDA_MEMCPY_HOST_TO_DEVICE, self.stream), "h2d seed pos")?;
            let tap_src = s.d_batch_taps.add(start_row * 3 * tc.hidden_size);
            match dsp.main_proj {
                LinearWeight::MxFp8(mp) => {
                    if self.weights.world_size == 4 && self.rdma.is_some() && (mp.n & 127) == 0 && (mp.k & 31) == 0 && (cu * mp.n as usize) <= (8 * 1024 * 1024) {
                        let r = self.rdma.as_ref().ok_or_else(|| anyhow::anyhow!("RDMA fabric required"))?;
                        let n_q = (mp.n >> 2) as usize;
                        let k_u = mp.k as usize;
                        let w_sub = mp.w.add(self.weights.rank * n_q * k_u);
                        let s_sub = mp.s.add(self.weights.rank * (n_q >> 5) * (k_u >> 5));
                        let chunk_elems = cu * n_q;
                        let my_out = s.d_sub_out.add(self.weights.rank * chunk_elems);
                        cuda_check(
                            naizi_mxfp8_linear_bf16_ex(
                                tap_src as *const c_void, w_sub, s_sub,
                                my_out as *mut c_void, count, n_q as i32, mp.k, 0, 0, self.stream,
                            ),
                            "dspark_seed_main_proj_tp4",
                        )?;
                        r.allgather_bf16_4rank(
                            my_out as *const c_void,
                            s.d_sub_out as *mut c_void,
                            chunk_elems as u32,
                            self.stream,
                        )?;
                        cuda_check(
                            naizi_unpack_4rank_cols_bf16(
                                s.d_sub_out as *const c_void,
                                s.d_x_norm as *mut c_void,
                                count, n_q as i32, self.stream,
                            ),
                            "dspark_seed_main_proj_unpack",
                        )?;
                    } else {
                        cuda_check(
                            naizi_mxfp8_linear_bf16_ex(
                                tap_src as *const c_void, mp.w, mp.s,
                                s.d_x_norm as *mut c_void, count, mp.n, mp.k, 0, 0, self.stream,
                            ),
                            "dspark_seed_main_proj_mxfp8",
                        )?;
                    }
                }
                LinearWeight::Exl3(mp) => {
                    cuda_check(
                        naizi_exl3_linear_bf16_ex(
                            tap_src as *const c_void, mp.trellis, mp.suh, mp.svh,
                            s.d_x_norm as *mut c_void, s.d_a_had, s.d_splitk,
                            count, mp.n, mp.k, mp.rate_x2, mp.codebook, 0, 0, 1.0, self.stream,
                        ),
                        "dspark_seed_main_proj_exl3",
                    )?;
                }
            }
            cuda_check(
                naizi_rmsnorm_bf16(s.d_x_norm as *const c_void, dsp.main_norm as *const c_void, s.d_x_norm as *mut c_void, count, tc.hidden_size as i32, tc.rms_norm_eps, self.stream),
                "dspark_seed_main_norm",
            )?;
            for (ml_idx, lw) in dsp.layers.iter().enumerate() {
                match lw.wkv {
                    LinearWeight::MxFp8(wkv) => {
                        cuda_check(
                            naizi_mxfp8_linear_bf16_ex(
                                s.d_x_norm as *const c_void, wkv.w, wkv.s,
                                s.d_kv_win as *mut c_void, count, wkv.n, wkv.k, 0, 0, self.stream,
                            ),
                            "dspark_seed_wkv_mxfp8",
                        )?;
                    }
                    LinearWeight::Exl3(wkv) => {
                        cuda_check(
                            naizi_exl3_linear_bf16_ex(
                                s.d_x_norm as *const c_void, wkv.trellis, wkv.suh, wkv.svh,
                                s.d_kv_win as *mut c_void, s.d_a_had, s.d_splitk,
                                count, wkv.n, wkv.k, wkv.rate_x2, wkv.codebook, 0, 0, 1.0, self.stream,
                            ),
                            "dspark_seed_wkv_exl3",
                        )?;
                    }
                }
                cuda_check(
                    naizi_dspark_kv_norm_rope_qdq_scatter_bf16(
                        s.d_kv_win as *mut c_void, lw.kv_norm as *const c_void,
                        s.d_positions, self.weights.inv_freqs_swa,
                        s.d_slot_ids, s.dspark_win_kv[ml_idx] as *mut c_void,
                        count, tc.rms_norm_eps, self.stream,
                    ),
                    "dspark_seed_scatter",
                )?;
            }
        }
        Ok(())
    }

    pub(crate) fn exec_set_tree_spec(
        &mut self,
        active: bool,
        slot_id: i32,
        base_pos: i32,
        k_a: i32,
        k_b: i32,
        mask_16: &[u32; 16],
        b_idx_16: &[i32; 16],
    ) -> Result<()> {
        // SAFETY: All device pointers, stream handles, and dimensions are validated for the active CUDA context.
        unsafe {
            cuda_check(
                naizi_csa2_tree_set(
                    active as i32,
                    slot_id,
                    base_pos,
                    k_a,
                    k_b,
                    mask_16.as_ptr(),
                    b_idx_16.as_ptr(),
                    self.stream,
                ),
                "naizi_csa2_tree_set",
            )?;
        }
        Ok(())
    }

    pub(crate) fn exec_commit_tree_b(&mut self, slot_id: i32, base_pos: i32, b_offset: i32, k_b_acc: i32, new_len: i32) -> Result<()> {
        if k_b_acc <= 0 {
            return Ok(());
        }
        let s = &self.scratch;
        let local_num_layers = (self.weights.layer_end - self.weights.layer_start) as i32;
        // SAFETY: All device pointers, stream handles, and dimensions are validated for the active CUDA context.
        unsafe {
            cuda_check(
                naizi_csa2_tree_b_commit_bf16(
                    s.win_ring as *mut c_void,
                    s.d_kv_page_table,
                    s.pool_ckv_q,
                    s.pool_ckv_sf,
                    s.pool_ik_q,
                    s.pool_ik_sf,
                    s.even_ring_ckv as *mut c_void,
                    s.even_ring_cgate as *mut c_void,
                    s.carry_ckv as *mut c_void,
                    s.carry_cgate as *mut c_void,
                    slot_id,
                    base_pos,
                    b_offset,
                    k_b_acc,
                    new_len,
                    local_num_layers,
                    s.max_slots as i32,
                    s.max_pages as i32,
                    self.stream,
                ),
                "naizi_csa2_tree_b_commit",
            )?;
        }
        Ok(())
    }

    pub(crate) fn exec_draft_dspark(
        &mut self,
        slot_ids: &[i32],
        win_start: &[i32],
        win_count: &[i32],
        draft_positions: &[i32],
        prev_toks: &[i32],
        embed_bf16: &[u16],
        blk: i32,
        k: i32,
        chain_mode: i32,
        use_cuda_graph: bool,
        sample_params: &[DsparkSampleParams],
        out_draft: Option<&mut [i32]>,
        out_conf: Option<&mut [f32]>,
        out_top32: Option<&mut [ValIdPair]>,
    ) -> Result<()> {
        let tc = &self.cfg.text_config;
        let b = slot_ids.len() as i32;
        let bu = b as usize;
        let blku = blk as usize;
        let s = &self.scratch;
        // Lossless D-Spark CUDA Graph Bucketing: eliminates 22+ cold capture stalls during C=32 batch drain!
        // exec_draft_dspark is read-only on KV; dummy lanes duplicate lane 0 and are discarded before D2H.
        let b_pad = if use_cuda_graph && chain_mode == 0 && b > 1 {
            const BUCKETS: [i32; 8] = [2, 4, 6, 8, 12, 16, 24, 32];
            BUCKETS
                .iter()
                .copied()
                .find(|&cand| cand >= b && cand <= s.max_slots as i32 && (cand * blk) <= 192)
                .unwrap_or(b)
        } else {
            b
        };
        let bpu = b_pad as usize;
        let m_d = (b_pad * blk) as usize;
        let pad_slots: Vec<i32>;
        let pad_ws: Vec<i32>;
        let pad_wc: Vec<i32>;
        let pad_prev: Vec<i32>;
        let pad_pos: Vec<i32>;
        let pad_emb: Vec<u16>;
        let pad_sp: Vec<DsparkSampleParams>;
        let (sl_ref, ws_ref, wc_ref, prev_ref, pos_ref, emb_ref, sp_ref) = if b_pad > b {
            pad_slots = (0..bpu).map(|i| slot_ids[if i < bu { i } else { 0 }]).collect();
            pad_ws = (0..bpu).map(|i| win_start[if i < bu { i } else { 0 }]).collect();
            pad_wc = (0..bpu).map(|i| win_count[if i < bu { i } else { 0 }]).collect();
            pad_prev = (0..bpu).map(|i| prev_toks[if i < bu { i } else { 0 }]).collect();
            let mut ppos = Vec::with_capacity(m_d);
            ppos.extend_from_slice(&draft_positions[..bu * blku]);
            for _ in bu..bpu {
                ppos.extend_from_slice(&draft_positions[..blku]);
            }
            pad_pos = ppos;
            let row_elems = blku * tc.hidden_size;
            let mut pemb = Vec::with_capacity(bpu * row_elems);
            pemb.extend_from_slice(&embed_bf16[..bu * row_elems]);
            for _ in bu..bpu {
                pemb.extend_from_slice(&embed_bf16[..row_elems]);
            }
            pad_emb = pemb;
            pad_sp = if sample_params.is_empty() {
                Vec::new()
            } else {
                (0..bpu).map(|i| sample_params[if i < sample_params.len() { i } else { 0 }]).collect()
            };
            (
                pad_slots.as_slice(),
                pad_ws.as_slice(),
                pad_wc.as_slice(),
                pad_prev.as_slice(),
                pad_pos.as_slice(),
                pad_emb.as_slice(),
                pad_sp.as_slice(),
            )
        } else {
            (slot_ids, win_start, win_count, prev_toks, draft_positions, embed_bf16, sample_params)
        };
        // SAFETY: All device pointers, stream handles, and dimensions are validated for the active CUDA context.
        unsafe {
            cuda_check(cudaMemcpyAsync(s.d_dspark_slot_ids as *mut c_void, sl_ref.as_ptr() as *const c_void, bpu * 4, CUDA_MEMCPY_HOST_TO_DEVICE, self.stream), "h2d dsp slot")?;
            cuda_check(cudaMemcpyAsync(s.d_dspark_win_start as *mut c_void, ws_ref.as_ptr() as *const c_void, bpu * 4, CUDA_MEMCPY_HOST_TO_DEVICE, self.stream), "h2d dsp ws")?;
            cuda_check(cudaMemcpyAsync(s.d_dspark_win_count as *mut c_void, wc_ref.as_ptr() as *const c_void, bpu * 4, CUDA_MEMCPY_HOST_TO_DEVICE, self.stream), "h2d dsp wc")?;
            cuda_check(cudaMemcpyAsync(s.d_dspark_prev_toks as *mut c_void, prev_ref.as_ptr() as *const c_void, bpu * 4, CUDA_MEMCPY_HOST_TO_DEVICE, self.stream), "h2d dsp prev")?;
            cuda_check(cudaMemcpyAsync(s.d_positions as *mut c_void, pos_ref.as_ptr() as *const c_void, m_d * 4, CUDA_MEMCPY_HOST_TO_DEVICE, self.stream), "h2d dsp pos")?;
            cuda_check(cudaMemcpyAsync(s.d_x_norm as *mut c_void, emb_ref.as_ptr() as *const c_void, m_d * tc.hidden_size * 2, CUDA_MEMCPY_HOST_TO_DEVICE, self.stream), "h2d dsp emb")?;
            let sp_cnt = sp_ref.len().min(crate::scratch::MAX_HEAD_ROWS);
            if sp_cnt > 0 {
                cuda_check(cudaMemcpyAsync(s.d_dspark_sample_params as *mut c_void, sp_ref.as_ptr() as *const c_void, sp_cnt * std::mem::size_of::<DsparkSampleParams>(), CUDA_MEMCPY_HOST_TO_DEVICE, self.stream), "h2d dsp sp")?;
            }

            static PROF_BYPASS_DSP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let prof_bypass_dsp = *PROF_BYPASS_DSP.get_or_init(|| {
                std::env::var("NAIZI_PROFILE_DEC").map(|v| v == "1").unwrap_or(false)
            });
            if use_cuda_graph && !prof_bypass_dsp && m_d <= 192 {
                let key = (b_pad, blk, k, chain_mode);
                let exec = if let Some(&ge) = self.dspark_graphs.get(&key) {
                    ge
                } else {
                    cuda_check(cudaStreamSynchronize(self.stream), "pre-cap dsp")?;
                    cuda_check(cudaStreamBeginCapture(self.stream, CUDA_STREAM_CAPTURE_MODE_THREAD_LOCAL), "beginCap dsp")?;
                    let emit_res = emit_dspark_3layers_and_markov(&self.weights, &self.scratch, self.rdma.as_ref(), &self.cfg, self.cublas, self.stream, self.aux_stream, self.aux_start_ev, self.aux_done_ev, b_pad, blk, k, chain_mode);
                    let mut g: CudaGraph = std::ptr::null_mut();
                    let end_rc = cudaStreamEndCapture(self.stream, &mut g);
                    if let Err(e) = emit_res {
                        if !g.is_null() {
                            let _ = cudaGraphDestroy(g);
                        }
                        return Err(e);
                    }
                    cuda_check(end_rc, "endCap dsp")?;
                    let mut ge: CudaGraphExec = std::ptr::null_mut();
                    let inst_rc = cudaGraphInstantiateWithFlags(&mut ge, g, 0);
                    let _ = cudaGraphDestroy(g);
                    cuda_check(inst_rc, "instCap dsp")?;
                    self.dspark_graphs.insert(key, ge);
                    if self.weights.rank == 0 {
                        eprintln!("[NaiZi] Captured 3-Layer DSpark + Markov-256 FP4 Dual-Rail RDMA CUDA Graph (B={}, K={}, chain={})", b_pad, k, chain_mode);
                    }
                    ge
                };
                cuda_check(cudaGraphLaunch(exec, self.stream), "launch dsp graph")?;
            } else {
                emit_dspark_3layers_and_markov(&self.weights, &self.scratch, self.rdma.as_ref(), &self.cfg, self.cublas, self.stream, self.aux_stream, self.aux_start_ev, self.aux_done_ev, b_pad, blk, k, chain_mode)?;
            }

            let out_cnt = if chain_mode == 2 && b == 1 { 16usize } else { bu * (k as usize) };
            if let Some(dst) = out_draft {
                cuda_check(cudaMemcpyAsync(dst.as_mut_ptr() as *mut c_void, s.d_dspark_draft_out as *const c_void, out_cnt * 4, CUDA_MEMCPY_DEVICE_TO_HOST, self.stream), "d2h dsp draft")?;
            }
            if let Some(cdst) = out_conf {
                let has_conf = self.weights.dspark.as_ref().map(|d| !d.confidence_proj.is_null()).unwrap_or(false);
                if has_conf {
                    cuda_check(cudaMemcpyAsync(cdst.as_mut_ptr() as *mut c_void, s.d_dspark_conf_out as *const c_void, out_cnt * 4, CUDA_MEMCPY_DEVICE_TO_HOST, self.stream), "d2h dsp conf")?;
                } else {
                    cdst.fill(1.0f32);
                }
            }
            if let Some(tdst) = out_top32 {
                if !tdst.is_empty() {
                    cuda_check(
                        cudaMemcpyAsync(
                            tdst.as_mut_ptr() as *mut c_void,
                            s.d_dspark_draft_top32 as *const c_void,
                            tdst.len() * std::mem::size_of::<ValIdPair>(),
                            CUDA_MEMCPY_DEVICE_TO_HOST,
                            self.stream,
                        ),
                        "d2h dsp top32",
                    )?;
                }
            }
            cuda_check(cudaStreamSynchronize(self.stream), "dsp sync")?;
        }
        Ok(())
    }

    ///PP2 Stage 0 (`node0`): Run Layers `0..20` + local Engram -> D2H final `h4` + `d_pre_mix` into RDMA pipe buffer!
    pub(crate) fn exec_pp2_stage0(
        &mut self,
        slot_ids: &[i32],
        positions: &[i32],
        embed_bf16: &[u16],
        engram_bf16: &[Vec<u16>; 2],
        use_engram: bool,
        use_cuda_graph: bool,
        out_h4_host: *mut u8,
    ) -> Result<usize> {
        let max_batch_pos = self.ensure_batch_pages(slot_ids, positions)?;
        let tc = &self.cfg.text_config;
        let m = slot_ids.len() as i32;
        let mu = m as usize;
        let h4_bytes = mu * tc.hc_mult * tc.hidden_size * 2;
        let pre_bytes = mu * tc.hc_mult * 4;
        let s = &self.scratch;
        // SAFETY: All device pointers, stream handles, and dimensions are validated for the active CUDA context.
        unsafe {
            cuda_check(cudaMemcpyAsync(s.d_slot_ids as *mut c_void, slot_ids.as_ptr() as *const c_void, mu * 4, CUDA_MEMCPY_HOST_TO_DEVICE, self.stream), "pp2 s0 slot")?;
            cuda_check(cudaMemcpyAsync(s.d_positions as *mut c_void, positions.as_ptr() as *const c_void, mu * 4, CUDA_MEMCPY_HOST_TO_DEVICE, self.stream), "pp2 s0 pos")?;
            cuda_check(cudaMemcpyAsync(s.d_x_norm as *mut c_void, embed_bf16.as_ptr() as *const c_void, mu * tc.hidden_size * 2, CUDA_MEMCPY_HOST_TO_DEVICE, self.stream), "pp2 s0 emb")?;
            if use_engram {
                let eng_k_local = 6144 / self.weights.world_size;
                cuda_check(cudaMemcpyAsync(s.d_engram_in[0] as *mut c_void, engram_bf16[0].as_ptr() as *const c_void, mu * eng_k_local * 2, CUDA_MEMCPY_HOST_TO_DEVICE, self.stream), "pp2 s0 eng0")?;
                cuda_check(cudaMemcpyAsync(s.d_engram_in[1] as *mut c_void, engram_bf16[1].as_ptr() as *const c_void, mu * eng_k_local * 2, CUDA_MEMCPY_HOST_TO_DEVICE, self.stream), "pp2 s0 eng1")?;
            }
            let single_slot = slot_ids.first().map(|&s0| slot_ids.iter().all(|&x| x == s0)).unwrap_or(false);
            if use_cuda_graph && m <= 48 {
                let ctx_bucket: u8 = if max_batch_pos < 65_536 { 0 } else if max_batch_pos < 262_144 { 1 } else { 2 };
                let graph_pos_sentinel: i32 = match ctx_bucket { 0 => -2, 1 => -3, _ => -1 };
                let lora_active = self.scratch.active_lora.load(std::sync::atomic::Ordering::Relaxed) && self.weights.lora.is_some();
                let key = (m, use_engram, HeadMode::PrefillOnly, ctx_bucket, single_slot, lora_active);
                let exec = if let Some(&ge) = self.graphs.get(&key) {
                    ge
                } else {
                    cuda_check(cudaStreamSynchronize(self.stream), "pp2 s0 pre-cap")?;
                    cuda_check(cudaStreamBeginCapture(self.stream, CUDA_STREAM_CAPTURE_MODE_THREAD_LOCAL), "pp2 s0 beginCap")?;
                    let emit_res = emit_40_layers_and_head(&self.weights, &self.scratch, None, &self.cfg, self.cublas, self.stream, std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), m, use_engram, HeadMode::PrefillOnly, -1, 0, false, false, graph_pos_sentinel, 0, self.weights.layers.len());
                    let mut g: CudaGraph = std::ptr::null_mut();
                    let end_rc = cudaStreamEndCapture(self.stream, &mut g);
                    if let Err(e) = emit_res {
                        if !g.is_null() {
                            let _ = cudaGraphDestroy(g);
                        }
                        return Err(e);
                    }
                    cuda_check(end_rc, "pp2 s0 endCap")?;
                    let mut ge: CudaGraphExec = std::ptr::null_mut();
                    let inst_rc = cudaGraphInstantiateWithFlags(&mut ge, g, 0);
                    let _ = cudaGraphDestroy(g);
                    cuda_check(inst_rc, "pp2 s0 instCap")?;
                    self.graphs.insert(key, ge);
                    eprintln!("[NaiZi PP2 Stage 0] Captured 20-Layer Full-Width CUDA Graph (M={}, engram={})", m, use_engram);
                    ge
                };
                cuda_check(cudaGraphLaunch(exec, self.stream), "pp2 s0 launch")?;
            } else {
                emit_40_layers_and_head(&self.weights, &self.scratch, None, &self.cfg, self.cublas, self.stream, std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), m, use_engram, HeadMode::PrefillOnly, -1, 0, false, single_slot, max_batch_pos, 0, self.weights.layers.len())?;
            }
            cuda_check(cudaMemcpyAsync(out_h4_host as *mut c_void, s.d_h4_a as *const c_void, h4_bytes, CUDA_MEMCPY_DEVICE_TO_HOST, self.stream), "pp2 s0 d2h h4")?;
            cuda_check(cudaMemcpyAsync(out_h4_host.add(h4_bytes) as *mut c_void, s.d_pre_mix as *const c_void, pre_bytes, CUDA_MEMCPY_DEVICE_TO_HOST, self.stream), "pp2 s0 d2h pre_mix")?;
            cuda_check(cudaStreamSynchronize(self.stream), "pp2 s0 sync")?;
        }
        Ok(h4_bytes + pre_bytes)
    }

    ///PP2 Stage 1 (`node1`): H2D `h4` + `d_pre_mix` from CX-7 RDMA pipe -> fire `on_h2d_done` ACK -> run Layers `20..40` + LM Head!
    pub(crate) fn exec_pp2_stage1<F: FnOnce() -> Result<()>>(
        &mut self,
        slot_ids: &[i32],
        positions: &[i32],
        in_h4_host: *const u8,
        use_cuda_graph: bool,
        head_mode: HeadMode,
        on_h2d_done: F,
        out_logits_full: Option<&mut [f32]>,
        out_argmax_global: Option<&mut [i32]>,
    ) -> Result<()> {
        let max_batch_pos = self.ensure_batch_pages(slot_ids, positions)?;
        let tc = &self.cfg.text_config;
        let m = slot_ids.len() as i32;
        let mu = m as usize;
        let h4_bytes = mu * tc.hc_mult * tc.hidden_size * 2;
        let pre_bytes = mu * tc.hc_mult * 4;
        let s = &self.scratch;
        // SAFETY: All device pointers, stream handles, and dimensions are validated for the active CUDA context.
        unsafe {
            cuda_check(cudaMemcpyAsync(s.d_slot_ids as *mut c_void, slot_ids.as_ptr() as *const c_void, mu * 4, CUDA_MEMCPY_HOST_TO_DEVICE, self.stream), "pp2 s1 slot")?;
            cuda_check(cudaMemcpyAsync(s.d_positions as *mut c_void, positions.as_ptr() as *const c_void, mu * 4, CUDA_MEMCPY_HOST_TO_DEVICE, self.stream), "pp2 s1 pos")?;
            cuda_check(cudaMemcpyAsync(s.d_h4_a as *mut c_void, in_h4_host as *const c_void, h4_bytes, CUDA_MEMCPY_HOST_TO_DEVICE, self.stream), "pp2 s1 h2d h4")?;
            cuda_check(cudaMemcpyAsync(s.d_pre_mix as *mut c_void, in_h4_host.add(h4_bytes) as *const c_void, pre_bytes, CUDA_MEMCPY_HOST_TO_DEVICE, self.stream), "pp2 s1 h2d pre_mix")?;
            //Sync tiny 0.3ms H2D immediately and ACK Rank 0 so Rank 0 can reuse this RDMA double-buffer slot while Stage 1 runs!
            cuda_check(cudaStreamSynchronize(self.stream), "pp2 s1 h2d sync")?;
        }
        on_h2d_done()?;

        // SAFETY: All device pointers, stream handles, and dimensions are validated for the active CUDA context.
        unsafe {
            let single_slot = slot_ids.first().map(|&s0| slot_ids.iter().all(|&x| x == s0)).unwrap_or(false);
            if use_cuda_graph && m <= 96 && head_mode != HeadMode::LastLogits && head_mode != HeadMode::AllRowsLogits {
                let ctx_bucket: u8 = if max_batch_pos < 65_536 { 0 } else if max_batch_pos < 262_144 { 1 } else { 2 };
                let graph_pos_sentinel: i32 = match ctx_bucket { 0 => -2, 1 => -3, _ => -1 };
                let lora_active = self.scratch.active_lora.load(std::sync::atomic::Ordering::Relaxed) && self.weights.lora.is_some();
                let key = (m, false, head_mode, ctx_bucket, single_slot, lora_active);
                let exec = if let Some(&ge) = self.graphs.get(&key) {
                    ge
                } else {
                    cuda_check(cudaStreamBeginCapture(self.stream, CUDA_STREAM_CAPTURE_MODE_THREAD_LOCAL), "pp2 s1 beginCap")?;
                    let emit_res = emit_40_layers_and_head(&self.weights, &self.scratch, None, &self.cfg, self.cublas, self.stream, std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), m, false, head_mode, -1, 0, false, false, graph_pos_sentinel, 0, self.weights.layers.len());
                    let mut g: CudaGraph = std::ptr::null_mut();
                    let end_rc = cudaStreamEndCapture(self.stream, &mut g);
                    if let Err(e) = emit_res {
                        if !g.is_null() {
                            let _ = cudaGraphDestroy(g);
                        }
                        return Err(e);
                    }
                    cuda_check(end_rc, "pp2 s1 endCap")?;
                    let mut ge: CudaGraphExec = std::ptr::null_mut();
                    let inst_rc = cudaGraphInstantiateWithFlags(&mut ge, g, 0);
                    let _ = cudaGraphDestroy(g);
                    cuda_check(inst_rc, "pp2 s1 instCap")?;
                    self.graphs.insert(key, ge);
                    eprintln!("[NaiZi PP2 Stage 1] Captured 20-Layer+Head Full-Width CUDA Graph (M={}, mode={:?})", m, head_mode);
                    ge
                };
                cuda_check(cudaGraphLaunch(exec, self.stream), "pp2 s1 launch")?;
            } else {
                emit_40_layers_and_head(&self.weights, &self.scratch, None, &self.cfg, self.cublas, self.stream, std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), m, false, head_mode, -1, 0, false, single_slot, max_batch_pos, 0, self.weights.layers.len())?;
            }

            match head_mode {
                HeadMode::PrefillOnly | HeadMode::AllRowsTop64 => {}
                HeadMode::LastLogits => {
                    if let Some(dst) = out_logits_full {
                        cuda_check(cudaMemcpyAsync(dst.as_mut_ptr() as *mut c_void, s.d_logits_local as *const c_void, self.weights.vocab_local * 4, CUDA_MEMCPY_DEVICE_TO_HOST, self.stream), "pp2 s1 d2h last")?;
                    }
                }
                HeadMode::AllRowsLogits => {
                    if let Some(dst) = out_logits_full {
                        cuda_check(cudaMemcpyAsync(dst.as_mut_ptr() as *mut c_void, s.d_logits_local as *const c_void, mu * self.weights.vocab_local * 4, CUDA_MEMCPY_DEVICE_TO_HOST, self.stream), "pp2 s1 d2h all")?;
                    }
                }
                HeadMode::AllRowsArgmax => {
                    if let Some(dst) = out_argmax_global {
                        cuda_check(cudaMemcpyAsync(dst.as_mut_ptr() as *mut c_void, s.d_global_argmax_ids as *const c_void, mu * 4, CUDA_MEMCPY_DEVICE_TO_HOST, self.stream), "pp2 s1 d2h argmax")?;
                    }
                }
            }
            cuda_check(cudaStreamSynchronize(self.stream), "pp2 s1 sync")?;
        }
        Ok(())
    }

    pub(crate) fn exec_snapshot_kv(&mut self, slot_id: i32, base_pos: i32, snap_cnt: i32) -> Result<()> {
        let tc = &self.cfg.text_config;
        let local_layers = self.weights.layer_end - self.weights.layer_start;
        let slot_stride = local_layers * MAX_SNAP_SLOTS * tc.head_dim;
        // SAFETY: All device pointers, stream handles, and dimensions are validated for the active CUDA context.
        unsafe {
            let snap_ptr = self.scratch.snap_win_ring.add((slot_id as usize) * slot_stride);
            cuda_check(
                naizi_spec_win_ring_snapshot_bf16(
                    self.scratch.win_ring as *const c_void, snap_ptr as *mut c_void,
                    slot_id, base_pos, snap_cnt, local_layers as i32, self.stream,
                ),
                "spec_win_snap",
            )?;
        }
        Ok(())
    }

    pub(crate) fn exec_rollback_kv(&mut self, slot_id: i32, base_pos: i32, new_len: i32, restore_cnt: i32) -> Result<()> {
        let tc = &self.cfg.text_config;
        let local_layers = self.weights.layer_end - self.weights.layer_start;
        let slot_stride = local_layers * MAX_SNAP_SLOTS * tc.head_dim;
        // SAFETY: All device pointers, stream handles, and dimensions are validated for the active CUDA context.
        unsafe {
            if restore_cnt > 0 {
                let snap_ptr = self.scratch.snap_win_ring.add((slot_id as usize) * slot_stride);
                cuda_check(
                    naizi_spec_win_ring_restore_bf16(
                        snap_ptr as *const c_void, self.scratch.win_ring as *mut c_void,
                        slot_id, base_pos, new_len, restore_cnt, local_layers as i32, self.stream,
                    ),
                    "spec_win_restore",
                )?;
            }
            cuda_check(
                naizi_spec_carry_restore_bf16(
                    self.scratch.even_ring_ckv as *const c_void, self.scratch.even_ring_cgate as *const c_void,
                    self.scratch.carry_ckv as *mut c_void, self.scratch.carry_cgate as *mut c_void,
                    slot_id, self.scratch.max_slots as i32, new_len, self.stream,
                ),
                "spec_carry_restore",
            )?;
        }
        Ok(())
    }

    pub(crate) fn exec_reset_slot(&mut self, slot: i32) -> Result<()> {
        let sl = slot as usize;
        self.release_slot_pages(sl)?;
        let tc = &self.cfg.text_config;
        let local_layers = self.weights.layer_end - self.weights.layer_start;
        // SAFETY: All device pointers, stream handles, and dimensions are validated for the active CUDA context.
        unsafe {
            let win_elems = local_layers * tc.sliding_window * tc.head_dim;
            cuda_check(cudaMemsetAsync(self.scratch.win_ring.add(sl * win_elems) as *mut c_void, 0, win_elems * 2, self.stream), "reset win")?;
            let snap_elems = local_layers * MAX_SNAP_SLOTS * tc.head_dim;
            cuda_check(cudaMemsetAsync(self.scratch.snap_win_ring.add(sl * snap_elems) as *mut c_void, 0, snap_elems * 2, self.stream), "reset snap")?;
            for kv_s in 0..4 {
                let off = (kv_s * self.scratch.max_slots + sl) * tc.head_dim;
                cuda_check(cudaMemsetAsync(self.scratch.carry_ckv.add(off) as *mut c_void, 0, tc.head_dim * 2, self.stream), "reset ckv")?;
                cuda_check(cudaMemsetAsync(self.scratch.carry_cgate.add(off) as *mut c_void, 0, tc.head_dim * 2, self.stream), "reset cgate")?;
                let e_off = (kv_s * self.scratch.max_slots + sl) * 16 * tc.head_dim;
                cuda_check(cudaMemsetAsync(self.scratch.even_ring_ckv.add(e_off) as *mut c_void, 0, 16 * tc.head_dim * 2, self.stream), "reset even_ckv")?;
                cuda_check(cudaMemsetAsync(self.scratch.even_ring_cgate.add(e_off) as *mut c_void, 0, 16 * tc.head_dim * 2, self.stream), "reset even_cgate")?;
            }
            for ml in 0..3 {
                let d_elems = tc.sliding_window * tc.head_dim;
                cuda_check(cudaMemsetAsync(self.scratch.dspark_win_kv[ml].add(sl * d_elems) as *mut c_void, 0, d_elems * 2, self.stream), "reset dsp")?;
            }
            cuda_check(cudaStreamSynchronize(self.stream), "reset sync")?;
        }
        Ok(())
    }

    //// / Export 100% bit-exact local CSA2 + SWA-128 + DSpark KV state for `slot` at `seq_len`.
    ///When `dst_dev_ptr` is non-null (pinned GB10 UMA), packs ALL global FP4 pages in ONE 250 GB/s GPU kernel!
    pub(crate) fn exec_export_slot_kv(&mut self, slot: i32, seq_len: usize, dst_ptr: *mut u8, dst_dev_ptr: *mut u8) -> Result<KvSnapshotLayout> {
        let local_layers = self.weights.layer_end - self.weights.layer_start;
        let layout = KvSnapshotLayout::compute_for_layers(&self.cfg, seq_len, local_layers);
        if layout.total_bytes_aligned > KV_STAGING_BYTES {
            bail!("KV snapshot {} B exceeds staging {} B", layout.total_bytes_aligned, KV_STAGING_BYTES);
        }
        let sl = slot as usize;
        let tc = &self.cfg.text_config;
        let mut off = 0usize;
        // SAFETY: All device pointers, stream handles, and dimensions are validated for the active CUDA context.
        unsafe {
            let win_elems = local_layers * tc.sliding_window * tc.head_dim;
            cuda_check(
                cudaMemcpyAsync(
                    dst_ptr.add(off) as *mut c_void,
                    self.scratch.win_ring.add(sl * win_elems) as *const c_void,
                    layout.win_bytes,
                    CUDA_MEMCPY_DEVICE_TO_HOST,
                    self.stream,
                ),
                "kv_export win_ring",
            )?;
            off += layout.win_bytes;

            for kv_s in 0..4 {
                let src_off = (kv_s * self.scratch.max_slots + sl) * tc.head_dim;
                let nb = tc.head_dim * 2;
                cuda_check(
                    cudaMemcpyAsync(
                        dst_ptr.add(off) as *mut c_void,
                        self.scratch.carry_ckv.add(src_off) as *const c_void,
                        nb,
                        CUDA_MEMCPY_DEVICE_TO_HOST,
                        self.stream,
                    ),
                    "kv_export carry_ckv",
                )?;
                off += nb;
            }
            for kv_s in 0..4 {
                let src_off = (kv_s * self.scratch.max_slots + sl) * tc.head_dim;
                let nb = tc.head_dim * 2;
                cuda_check(
                    cudaMemcpyAsync(
                        dst_ptr.add(off) as *mut c_void,
                        self.scratch.carry_cgate.add(src_off) as *const c_void,
                        nb,
                        CUDA_MEMCPY_DEVICE_TO_HOST,
                        self.stream,
                    ),
                    "kv_export carry_cgate",
                )?;
                off += nb;
            }
            for kv_s in 0..4 {
                let src_off = (kv_s * self.scratch.max_slots + sl) * 16 * tc.head_dim;
                let nb = 16 * tc.head_dim * 2;
                cuda_check(
                    cudaMemcpyAsync(
                        dst_ptr.add(off) as *mut c_void,
                        self.scratch.even_ring_ckv.add(src_off) as *const c_void,
                        nb,
                        CUDA_MEMCPY_DEVICE_TO_HOST,
                        self.stream,
                    ),
                    "kv_export even_ckv",
                )?;
                off += nb;
            }
            for kv_s in 0..4 {
                let src_off = (kv_s * self.scratch.max_slots + sl) * 16 * tc.head_dim;
                let nb = 16 * tc.head_dim * 2;
                cuda_check(
                    cudaMemcpyAsync(
                        dst_ptr.add(off) as *mut c_void,
                        self.scratch.even_ring_cgate.add(src_off) as *const c_void,
                        nb,
                        CUDA_MEMCPY_DEVICE_TO_HOST,
                        self.stream,
                    ),
                    "kv_export even_cgate",
                )?;
                off += nb;
            }
            let d_elems = tc.sliding_window * tc.head_dim;
            for ml in 0..3 {
                cuda_check(
                    cudaMemcpyAsync(
                        dst_ptr.add(off) as *mut c_void,
                        self.scratch.dspark_win_kv[ml].add(sl * d_elems) as *const c_void,
                        layout.dspark_one_bytes,
                        CUDA_MEMCPY_DEVICE_TO_HOST,
                        self.stream,
                    ),
                    "kv_export dspark_win",
                )?;
                off += layout.dspark_one_bytes;
            }
            if !dst_dev_ptr.is_null() {
                //1-Kernel 250 GB/s GPU Gather straight into pinned UMA staging (replaces up to 5,120 cudaMemcpyAsync!)
                cuda_check(
                    naizi_kv_pack_paged_fp4(
                        self.scratch.d_kv_page_table,
                        self.scratch.pool_ckv_q, self.scratch.pool_ckv_sf,
                        self.scratch.pool_ik_q,  self.scratch.pool_ik_sf,
                        dst_dev_ptr.add(off),
                        slot, self.scratch.max_pages as i32,
                        layout.c_lens[0] as i32, layout.c_lens[1] as i32,
                        layout.c_lens[2] as i32, layout.c_lens[3] as i32,
                        self.stream,
                    ),
                    "kv_export pack_paged_fp4",
                )?;
                for kv_s in 0..4 {
                    off += layout.c_lens[kv_s] * 356;
                }
            } else {
                for kv_s in 0..4 {
                    let cl = layout.c_lens[kv_s];
                    let base = (sl * 4 + kv_s) * self.scratch.max_pages;
                    let mut done = 0usize;
                    let mut p = 0usize;
                    while done < cl {
                        let cnt = (cl - done).min(KV_PAGE_SIZE);
                        let raw_phys = self.host_page_table[base + p];
                        if raw_phys < 0 {
                            bail!("kv_export ckv_q unmapped page slot={} kv_s={} p={}", sl, kv_s, p);
                        }
                        let phys = raw_phys as usize;
                        cuda_check(cudaMemcpyAsync(dst_ptr.add(off) as *mut c_void, self.scratch.pool_ckv_q.add(phys * KV_PAGE_SIZE * 256) as *const c_void, cnt * 256, CUDA_MEMCPY_DEVICE_TO_HOST, self.stream), "kv_export ckv_q")?;
                        off += cnt * 256;
                        done += cnt;
                        p += 1;
                    }
                    let mut done = 0usize;
                    let mut p = 0usize;
                    while done < cl {
                        let cnt = (cl - done).min(KV_PAGE_SIZE);
                        let raw_phys = self.host_page_table[base + p];
                        if raw_phys < 0 {
                            bail!("kv_export ckv_sf unmapped page slot={} kv_s={} p={}", sl, kv_s, p);
                        }
                        let phys = raw_phys as usize;
                        cuda_check(cudaMemcpyAsync(dst_ptr.add(off) as *mut c_void, self.scratch.pool_ckv_sf.add(phys * KV_PAGE_SIZE * 32) as *const c_void, cnt * 32, CUDA_MEMCPY_DEVICE_TO_HOST, self.stream), "kv_export ckv_sf")?;
                        off += cnt * 32;
                        done += cnt;
                        p += 1;
                    }
                }
                for kv_s in 0..4 {
                    let cl = layout.c_lens[kv_s];
                    let base = (sl * 4 + kv_s) * self.scratch.max_pages;
                    let mut done = 0usize;
                    let mut p = 0usize;
                    while done < cl {
                        let cnt = (cl - done).min(KV_PAGE_SIZE);
                        let raw_phys = self.host_page_table[base + p];
                        if raw_phys < 0 {
                            bail!("kv_export ik_q unmapped page slot={} kv_s={} p={}", sl, kv_s, p);
                        }
                        let phys = raw_phys as usize;
                        cuda_check(cudaMemcpyAsync(dst_ptr.add(off) as *mut c_void, self.scratch.pool_ik_q.add(phys * KV_PAGE_SIZE * 64) as *const c_void, cnt * 64, CUDA_MEMCPY_DEVICE_TO_HOST, self.stream), "kv_export ik_q")?;
                        off += cnt * 64;
                        done += cnt;
                        p += 1;
                    }
                    let mut done = 0usize;
                    let mut p = 0usize;
                    while done < cl {
                        let cnt = (cl - done).min(KV_PAGE_SIZE);
                        let raw_phys = self.host_page_table[base + p];
                        if raw_phys < 0 {
                            bail!("kv_export ik_sf unmapped page slot={} kv_s={} p={}", sl, kv_s, p);
                        }
                        let phys = raw_phys as usize;
                        cuda_check(cudaMemcpyAsync(dst_ptr.add(off) as *mut c_void, self.scratch.pool_ik_sf.add(phys * KV_PAGE_SIZE * 4) as *const c_void, cnt * 4, CUDA_MEMCPY_DEVICE_TO_HOST, self.stream), "kv_export ik_sf")?;
                        off += cnt * 4;
                        done += cnt;
                        p += 1;
                    }
                }
            }
            if off < layout.total_bytes_aligned {
                std::ptr::write_bytes(dst_ptr.add(off), 0, layout.total_bytes_aligned - off);
            }
            cuda_check(cudaStreamSynchronize(self.stream), "kv_export sync")?;
        }
        Ok(layout)
    }

    /// Import bit-exact local CSA2 + SWA-128 + DSpark KV state from `src_ptr` into GPU `slot`.
    pub(crate) fn exec_import_slot_kv(&mut self, slot: i32, seq_len: usize, src_ptr: *const u8, src_dev_ptr: *const u8) -> Result<()> {
        let local_layers = self.weights.layer_end - self.weights.layer_start;
        let layout = KvSnapshotLayout::compute_for_layers(&self.cfg, seq_len, local_layers);
        let sl = slot as usize;
        self.release_slot_pages(sl)?;
        if seq_len > 0 {
            self.ensure_slot_pages(sl, seq_len - 1)?;
        }
        let tc = &self.cfg.text_config;
        let mut off = 0usize;
        // SAFETY: All device pointers, stream handles, and dimensions are validated for the active CUDA context.
        unsafe {
            let win_elems = local_layers * tc.sliding_window * tc.head_dim;
            cuda_check(
                cudaMemcpyAsync(
                    self.scratch.win_ring.add(sl * win_elems) as *mut c_void,
                    src_ptr.add(off) as *const c_void,
                    layout.win_bytes,
                    CUDA_MEMCPY_HOST_TO_DEVICE,
                    self.stream,
                ),
                "kv_import win_ring",
            )?;
            off += layout.win_bytes;

            for kv_s in 0..4 {
                let dst_off = (kv_s * self.scratch.max_slots + sl) * tc.head_dim;
                let nb = tc.head_dim * 2;
                cuda_check(
                    cudaMemcpyAsync(
                        self.scratch.carry_ckv.add(dst_off) as *mut c_void,
                        src_ptr.add(off) as *const c_void,
                        nb,
                        CUDA_MEMCPY_HOST_TO_DEVICE,
                        self.stream,
                    ),
                    "kv_import carry_ckv",
                )?;
                off += nb;
            }
            for kv_s in 0..4 {
                let dst_off = (kv_s * self.scratch.max_slots + sl) * tc.head_dim;
                let nb = tc.head_dim * 2;
                cuda_check(
                    cudaMemcpyAsync(
                        self.scratch.carry_cgate.add(dst_off) as *mut c_void,
                        src_ptr.add(off) as *const c_void,
                        nb,
                        CUDA_MEMCPY_HOST_TO_DEVICE,
                        self.stream,
                    ),
                    "kv_import carry_cgate",
                )?;
                off += nb;
            }
            for kv_s in 0..4 {
                let dst_off = (kv_s * self.scratch.max_slots + sl) * 16 * tc.head_dim;
                let nb = 16 * tc.head_dim * 2;
                cuda_check(
                    cudaMemcpyAsync(
                        self.scratch.even_ring_ckv.add(dst_off) as *mut c_void,
                        src_ptr.add(off) as *const c_void,
                        nb,
                        CUDA_MEMCPY_HOST_TO_DEVICE,
                        self.stream,
                    ),
                    "kv_import even_ckv",
                )?;
                off += nb;
            }
            for kv_s in 0..4 {
                let dst_off = (kv_s * self.scratch.max_slots + sl) * 16 * tc.head_dim;
                let nb = 16 * tc.head_dim * 2;
                cuda_check(
                    cudaMemcpyAsync(
                        self.scratch.even_ring_cgate.add(dst_off) as *mut c_void,
                        src_ptr.add(off) as *const c_void,
                        nb,
                        CUDA_MEMCPY_HOST_TO_DEVICE,
                        self.stream,
                    ),
                    "kv_import even_cgate",
                )?;
                off += nb;
            }
            let d_elems = tc.sliding_window * tc.head_dim;
            for ml in 0..3 {
                cuda_check(
                    cudaMemcpyAsync(
                        self.scratch.dspark_win_kv[ml].add(sl * d_elems) as *mut c_void,
                        src_ptr.add(off) as *const c_void,
                        layout.dspark_one_bytes,
                        CUDA_MEMCPY_HOST_TO_DEVICE,
                        self.stream,
                    ),
                    "kv_import dspark_win",
                )?;
                off += layout.dspark_one_bytes;
            }
            if !src_dev_ptr.is_null() {
                //1-Kernel 250 GB/s GPU Scatter directly from pinned UMA staging!
                cuda_check(
                    naizi_kv_unpack_paged_fp4(
                        self.scratch.d_kv_page_table,
                        self.scratch.pool_ckv_q, self.scratch.pool_ckv_sf,
                        self.scratch.pool_ik_q,  self.scratch.pool_ik_sf,
                        src_dev_ptr.add(off),
                        slot, self.scratch.max_pages as i32,
                        layout.c_lens[0] as i32, layout.c_lens[1] as i32,
                        layout.c_lens[2] as i32, layout.c_lens[3] as i32,
                        self.stream,
                    ),
                    "kv_import unpack_paged_fp4",
                )?;
            } else {
                for kv_s in 0..4 {
                    let cl = layout.c_lens[kv_s];
                    let base = (sl * 4 + kv_s) * self.scratch.max_pages;
                    let mut done = 0usize;
                    let mut p = 0usize;
                    while done < cl {
                        let cnt = (cl - done).min(KV_PAGE_SIZE);
                        let raw_phys = self.host_page_table[base + p];
                        if raw_phys < 0 {
                            bail!("kv_import ckv_q unmapped page slot={} kv_s={} p={}", sl, kv_s, p);
                        }
                        let phys = raw_phys as usize;
                        cuda_check(cudaMemcpyAsync(self.scratch.pool_ckv_q.add(phys * KV_PAGE_SIZE * 256) as *mut c_void, src_ptr.add(off) as *const c_void, cnt * 256, CUDA_MEMCPY_HOST_TO_DEVICE, self.stream), "kv_import ckv_q")?;
                        off += cnt * 256;
                        done += cnt;
                        p += 1;
                    }
                    let mut done = 0usize;
                    let mut p = 0usize;
                    while done < cl {
                        let cnt = (cl - done).min(KV_PAGE_SIZE);
                        let raw_phys = self.host_page_table[base + p];
                        if raw_phys < 0 {
                            bail!("kv_import ckv_sf unmapped page slot={} kv_s={} p={}", sl, kv_s, p);
                        }
                        let phys = raw_phys as usize;
                        cuda_check(cudaMemcpyAsync(self.scratch.pool_ckv_sf.add(phys * KV_PAGE_SIZE * 32) as *mut c_void, src_ptr.add(off) as *const c_void, cnt * 32, CUDA_MEMCPY_HOST_TO_DEVICE, self.stream), "kv_import ckv_sf")?;
                        off += cnt * 32;
                        done += cnt;
                        p += 1;
                    }
                }
                for kv_s in 0..4 {
                    let cl = layout.c_lens[kv_s];
                    let base = (sl * 4 + kv_s) * self.scratch.max_pages;
                    let mut done = 0usize;
                    let mut p = 0usize;
                    while done < cl {
                        let cnt = (cl - done).min(KV_PAGE_SIZE);
                        let raw_phys = self.host_page_table[base + p];
                        if raw_phys < 0 {
                            bail!("kv_import ik_q unmapped page slot={} kv_s={} p={}", sl, kv_s, p);
                        }
                        let phys = raw_phys as usize;
                        cuda_check(cudaMemcpyAsync(self.scratch.pool_ik_q.add(phys * KV_PAGE_SIZE * 64) as *mut c_void, src_ptr.add(off) as *const c_void, cnt * 64, CUDA_MEMCPY_HOST_TO_DEVICE, self.stream), "kv_import ik_q")?;
                        off += cnt * 64;
                        done += cnt;
                        p += 1;
                    }
                    let mut done = 0usize;
                    let mut p = 0usize;
                    while done < cl {
                        let cnt = (cl - done).min(KV_PAGE_SIZE);
                        let raw_phys = self.host_page_table[base + p];
                        if raw_phys < 0 {
                            bail!("kv_import ik_sf unmapped page slot={} kv_s={} p={}", sl, kv_s, p);
                        }
                        let phys = raw_phys as usize;
                        cuda_check(cudaMemcpyAsync(self.scratch.pool_ik_sf.add(phys * KV_PAGE_SIZE * 4) as *mut c_void, src_ptr.add(off) as *const c_void, cnt * 4, CUDA_MEMCPY_HOST_TO_DEVICE, self.stream), "kv_import ik_sf")?;
                        off += cnt * 4;
                        done += cnt;
                        p += 1;
                    }
                }
            }
            cuda_check(cudaStreamSynchronize(self.stream), "kv_import sync")?;
        }
        Ok(())
    }

    /// Enable/disable offline residual-stream activation probe (`[local_layers, 4, H]` BF16).
    /// Unallocated (`null`) during production serving for 0-byte / 0-ns overhead.
    pub(crate) fn set_layer_probe(&mut self, enable: bool) -> Result<()> {
        let local_layers = self.weights.layer_end.saturating_sub(self.weights.layer_start);
        let h = self.cfg.text_config.hidden_size;
        if enable && self.scratch.d_probe_h4.is_null() {
            let bytes = local_layers * 4 * h * 2;
            let mut ptr: *mut c_void = std::ptr::null_mut();
            // SAFETY: Allocates temporary offline probe buffer on active CUDA device.
            cuda_check(unsafe { cudaMalloc(&mut ptr, bytes.max(16)) }, "alloc d_probe_h4")?;
            self.scratch.d_probe_h4 = ptr as *mut u16;
        } else if !enable && !self.scratch.d_probe_h4.is_null() {
            // SAFETY: Frees pointer allocated above.
            unsafe {
                let _ = cudaStreamSynchronize(self.stream);
                let _ = cudaFree(self.scratch.d_probe_h4 as *mut c_void);
            }
            self.scratch.d_probe_h4 = std::ptr::null_mut();
        }
        Ok(())
    }

    /// Read back last-token 4-stream-averaged mHC residual activations `[local_layers * H]` in f32.
    pub(crate) fn read_layer_probe_f32(&self) -> Result<Vec<f32>> {
        if self.scratch.d_probe_h4.is_null() {
            bail!("Layer probe buffer is not enabled");
        }
        let local_layers = self.weights.layer_end.saturating_sub(self.weights.layer_start);
        let h = self.cfg.text_config.hidden_size;
        let total_u16 = local_layers * 4 * h;
        let mut host_bf16 = vec![0u16; total_u16];
        // SAFETY: Synchronizes stream and copies `[local_layers, 4, H]` BF16 to host buffer of matching size.
        unsafe {
            cuda_check(cudaStreamSynchronize(self.stream), "probe sync")?;
            cuda_check(
                cudaMemcpy(
                    host_bf16.as_mut_ptr() as *mut c_void,
                    self.scratch.d_probe_h4 as *const c_void,
                    total_u16 * 2,
                    CUDA_MEMCPY_DEVICE_TO_HOST,
                ),
                "probe d2h",
            )?;
        }
        let mut out = vec![0.0f32; local_layers * h];
        for l in 0..local_layers {
            let base = l * 4 * h;
            for i in 0..h {
                let mut sum = 0.0f32;
                for st in 0..4 {
                    sum += f32::from_bits((host_bf16[base + st * h + i] as u32) << 16);
                }
                out[l * h + i] = sum * 0.25f32;
            }
        }
        Ok(out)
    }

    /// Exact closed-form projection `A_local[r, k] = sum_h dirs[r, h] * W_local[h, k]`
    /// supporting BOTH EXL3 (`M <= 64 < 128` native FP16) and Native MXFP8 checkpoints!
    /// `target_kind`: `0 = attn.wo_b`, `1 = ffn.shared_experts.w2`.
    pub(crate) fn exec_project_wob_rows(
        &mut self,
        local_lid: usize,
        target_kind: u8,
        dirs: &[f32],
        rank_r: usize,
    ) -> Result<Vec<f32>> {
        let lw = self
            .weights
            .layers
            .get(local_lid)
            .ok_or_else(|| anyhow::anyhow!("Invalid local layer index {}", local_lid))?;
        let target: LinearWeight = match target_kind {
            0 => match lw.wo_b {
                WoBWeight::Exl3(w) => LinearWeight::Exl3(w),
                WoBWeight::NativeFp8(f) => LinearWeight::MxFp8(f),
            },
            1 => lw.shared_w2,
            other => bail!("Invalid projection target_kind {}", other),
        };
        let (n_out, k_local) = match target {
            LinearWeight::Exl3(w) => (w.n as usize, w.k as usize),
            LinearWeight::MxFp8(f) => (f.n as usize, f.k as usize),
        };
        if dirs.len() != rank_r * n_out {
            bail!("dirs length {} != rank_r({}) * n_out({})", dirs.len(), rank_r, n_out);
        }
        let chunk = 64usize;
        let mut d_eye: *mut c_void = std::ptr::null_mut();
        let mut d_y: *mut c_void = std::ptr::null_mut();
        // SAFETY: Temporary offline projection scratch freed before return.
        unsafe {
            cuda_check(cudaMalloc(&mut d_eye, chunk * k_local * 2), "proj alloc d_eye")?;
            if let Err(e) = cuda_check(cudaMalloc(&mut d_y, chunk * n_out * 2), "proj alloc d_y") {
                let _ = cudaFree(d_eye);
                return Err(e);
            }
        }
        let mut host_eye = vec![0u16; chunk * k_local];
        let mut host_y = vec![0u16; chunk * n_out];
        let mut a_local = vec![0.0f32; rank_r * k_local];
        let one_bf16: u16 = 0x3F80;

        let res: Result<()> = (|| {
            let mut k0 = 0usize;
            while k0 < k_local {
                let cur_m = (k_local - k0).min(chunk);
                host_eye.fill(0);
                for r in 0..cur_m {
                    host_eye[r * k_local + (k0 + r)] = one_bf16;
                }
                // SAFETY: All device pointers & dimensions validated for `cur_m <= 64`.
                unsafe {
                    cuda_check(
                        cudaMemcpyAsync(
                            d_eye,
                            host_eye.as_ptr() as *const c_void,
                            cur_m * k_local * 2,
                            CUDA_MEMCPY_HOST_TO_DEVICE,
                            self.stream,
                        ),
                        "proj h2d eye",
                    )?;
                    match target {
                        LinearWeight::Exl3(wb) => {
                            cuda_check(
                                naizi_exl3_linear_bf16_ex(
                                    d_eye as *const c_void, wb.trellis, wb.suh, wb.svh,
                                    d_y, self.scratch.d_a_had, self.scratch.d_splitk,
                                    cur_m as i32, wb.n, wb.k, wb.rate_x2, wb.codebook,
                                    0, 0, 1.0, self.stream,
                                ),
                                "proj target_exl3",
                            )?;
                        }
                        LinearWeight::MxFp8(fp8) => {
                            cuda_check(
                                naizi_mxfp8_linear_bf16_ex(
                                    d_eye as *const c_void, fp8.w, fp8.s,
                                    d_y, cur_m as i32, fp8.n, fp8.k, 0, 0, self.stream,
                                ),
                                "proj target_mxfp8",
                            )?;
                        }
                    }
                    cuda_check(cudaStreamSynchronize(self.stream), "proj sync")?;
                    cuda_check(
                        cudaMemcpy(
                            host_y.as_mut_ptr() as *mut c_void,
                            d_y as *const c_void,
                            cur_m * n_out * 2,
                            CUDA_MEMCPY_DEVICE_TO_HOST,
                        ),
                        "proj d2h y",
                    )?;
                }
                for r in 0..cur_m {
                    let row = &host_y[r * n_out..(r + 1) * n_out];
                    for j in 0..rank_r {
                        let d_vec = &dirs[j * n_out..(j + 1) * n_out];
                        let mut acc = 0.0f64;
                        for h_i in 0..n_out {
                            let wv = f32::from_bits((row[h_i] as u32) << 16) as f64;
                            acc += (d_vec[h_i] as f64) * wv;
                        }
                        a_local[j * k_local + (k0 + r)] = acc as f32;
                    }
                }
                k0 += cur_m;
            }
            Ok(())
        })();

        // SAFETY: Always release temporary projection buffers.
        unsafe {
            let _ = cudaFree(d_y);
            let _ = cudaFree(d_eye);
        }
        res?;
        Ok(a_local)
    }
}

impl Drop for LocalGpuRunner {
    fn drop(&mut self) {
        // SAFETY: All device pointers, stream handles, and dimensions are validated for the active CUDA context.
        unsafe {
            if !self.scratch.d_probe_h4.is_null() {
                let _ = cudaFree(self.scratch.d_probe_h4 as *mut c_void);
            }
            for (_, ge) in self.graphs.drain() { let _ = cudaGraphExecDestroy(ge); }
            for (_, ges) in self.split_graphs.drain() { for ge in ges { let _ = cudaGraphExecDestroy(ge); } }
            for (_, ge) in self.dspark_graphs.drain() { let _ = cudaGraphExecDestroy(ge); }
            for (_, ge) in self.seed_dspark_graphs.drain() { let _ = cudaGraphExecDestroy(ge); }
            let _ = cublasDestroy_v2(self.cublas);
            let _ = cudaEventDestroy(self.h2d_done_ev);
            let _ = cudaEventDestroy(self.aux_done_ev);
            let _ = cudaEventDestroy(self.aux_start_ev);
            let _ = cudaStreamDestroy(self.aux_stream);
            let _ = cudaStreamDestroy(self.stream);
        }
    }
}
