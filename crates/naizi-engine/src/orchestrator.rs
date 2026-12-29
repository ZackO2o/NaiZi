//! Rank-0 Distributed Orchestrator (`NaiZiEngine`): Multi-Worker Control Plane, YOCO Prefill,
//! Binary-Root Tree-DSpark, 3-Tier KV Store, and 12-Path Fatal Watchdog integration.

use crate::engram_worker::{AsyncEngramWorker, DsparkStats};
use crate::loader::{load_vision_weights, NaiziEmbedHost, SafetensorsIndex, VisionGpuWeights};
use crate::loader_exl3::{load_full_model_pp2_rank0_and_stream, load_full_model_rank0_and_stream};
use crate::loader_native::{is_native_mxfp_model_dir, load_native_mxfp_local, load_native_mxfp_range};
use crate::rpc::*;
use crate::runner::LocalGpuRunner;
use crate::scratch::{
    compute_yoco_chunk_plan, rdma_poller_core, will_row_shard_prefill, will_sp4_prefill, HeadMode,
    KV_PAGE_SIZE, PP2_ACT_BUF_STRIDE,
};
use crate::worker::{default_ring4_rails_for_rank, Ring4Rails};
use anyhow::{Context, Result};
use libc::{c_int, c_void};
use naizi_core::{FatalWatchdog, ModelConfig, ParallelMode};
use naizi_engram::UringEngramEngine;
use naizi_fabric::{add_port_offset, DualRailRdmaAllReduce};
use naizi_ffi::*;
use naizi_kv::{
    KV_STAGING_BYTES,
    KvRdmaTransport, KvSnapshotLayout, KvStoreTelemetry, KvTier, NvmeL3KvStore, Pp2LocalL2Pool,
    PrefixHash128, ShardedKvStore,
};
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;
use tokenizers::Tokenizer;

pub struct NaiZiEngine {
    pub cfg: ModelConfig,
    pub tokenizer: Tokenizer,
    embed_host: NaiziEmbedHost,
    engram: Option<AsyncEngramWorker>,
    vision: Option<VisionGpuWeights>,
    vision_cache: naizi_vision::VisionEmbedCache,
    runner: LocalGpuRunner,
    workers: WorkerRpcPool,
    pub watchdog: Arc<FatalWatchdog>,
    rpc_tx_buf: Vec<u8>,
    kv_store: Option<ShardedKvStore>,
    pp2_pipe: Option<KvRdmaTransport>,
    pp2_kv: Option<Pp2LocalL2Pool>,
    last_pp2_mb_offset: usize,
    last_yoco_tail_offset: usize,
    prefetched_rdma_chunk_sig: Option<u64>,
    rank0_emb_buf: Vec<u16>,
    rank0_eng_buf: Option<[Vec<u16>; 2]>,
    use_local_token_rpc: bool,
    last_lora_active: bool,
    pub parallel_mode: ParallelMode,
    pub max_m: usize,
    pub max_slots: usize,
    pub max_comp_len: usize,
    pub use_cuda_graph: bool,
    pub has_dspark: bool,
}

// SAFETY: Handle owns exclusive CUDA/RDMA/UMA resources moved between threads under engine synchronization.
unsafe impl Send for NaiZiEngine {}

impl NaiZiEngine {
    pub fn load_rank0(
        model_dir: &Path,
        engram_dir: Option<&Path>,
        ctrl_bind_addr: &str,
        rdma_bind_addr: &str,
        rail_devs: &[String],
        gid_indices: &[i32],
        max_m: usize,
        max_slots: usize,
        max_comp_len: usize,
        use_cuda_graph: bool,
        load_dspark: bool,
        engram_cache_mib: usize,
        parallel_mode: ParallelMode,
    ) -> Result<Self> {
        Self::load_rank0_with_ring4(
            model_dir,
            engram_dir,
            ctrl_bind_addr,
            rdma_bind_addr,
            rail_devs,
            gid_indices,
            None,
            max_m,
            max_slots,
            max_comp_len,
            use_cuda_graph,
            load_dspark,
            engram_cache_mib,
            parallel_mode,
        )
    }

    pub fn load_rank0_with_ring4(
        model_dir: &Path,
        engram_dir: Option<&Path>,
        ctrl_bind_addr: &str,
        rdma_bind_addr: &str,
        rail_devs: &[String],
        gid_indices: &[i32],
        ring4_rails: Option<&Ring4Rails>,
        max_m: usize,
        max_slots: usize,
        max_comp_len: usize,
        use_cuda_graph: bool,
        load_dspark: bool,
        engram_cache_mib: usize,
        parallel_mode: ParallelMode,
    ) -> Result<Self> {
        let t_all = Instant::now();
        // SAFETY: All device pointers, stream handles, and dimensions are validated for the active CUDA context.
        cuda_check(unsafe { cudaSetDevice(0) }, "cudaSetDevice(0)")?;

        let watchdog = FatalWatchdog::new(true);
        let cfg = ModelConfig::load(model_dir)?;
        let tokenizer = Tokenizer::from_file(model_dir.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("Failed loading tokenizer.json: {}", e))?;

        let engram = match engram_dir {
            Some(edir) => Some(AsyncEngramWorker::spawn(UringEngramEngine::load(
                edir,
                &tokenizer,
                cfg.text_config.engram_pad_token_id,
                cfg.text_config.engram_compressed_vocab_size,
                engram_cache_mib,
            )?)?),
            None => {
                eprintln!("[NaiZi] Engram disabled");
                None
            }
        };

        let is_native = is_native_mxfp_model_dir(model_dir);
        let is_exl3 = !is_native
            && SafetensorsIndex::open_lazy(model_dir)
                .map(|idx| idx.has("layers.0.attn.wq_a.trellis"))
                .unwrap_or(false);
        let dwm_overlay_buf: Option<PathBuf> = std::env::var("NAIZI_DWM_DIR")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from);
        let dwm_overlay_dir = dwm_overlay_buf.as_deref();
        if !is_native && !is_exl3 {
            anyhow::bail!(
                "NaiZi requires either official MXFP8+MXFP4+BF16 safetensors or EXL3 safetensors weights in {}",
                model_dir.display()
            );
        }

        // 1. Accept (world_size - 1) worker control connections ordered by rank (0 for TP1, 1 for TP2/PP2, N-1 for TP4/TP8)
        let world_size = parallel_mode.world_size();
        let mut workers = if world_size > 1 {
            let listener = TcpListener::bind(ctrl_bind_addr)
                .with_context(|| format!("Rank 0 failed binding control addr {}", ctrl_bind_addr))?;
            eprintln!(
                "[NaiZi Rank 0] Waiting for {} worker(s) on {} (mode={:?})...",
                world_size - 1,
                ctrl_bind_addr,
                parallel_mode
            );
            let pool = WorkerRpcPool::accept_ordered(&listener, world_size)?;
            eprintln!("[NaiZi Rank 0] All {} worker(s) connected & rank-ordered!", pool.len());
            pool
        } else {
            WorkerRpcPool::empty()
        };

        let kv_pool_enabled = std::env::var("NAIZI_KV_POOL").map(|v| v != "0").unwrap_or(true);
        let min_ratio = cfg.text_config.compress_ratios.iter().copied().filter(|&r| r > 0).min().unwrap_or(1);
        let max_ctx_len = max_comp_len * min_ratio;

        match parallel_mode {
            ParallelMode::Tp1 => {
                let (weights, embed_host) = if is_native {
                    load_native_mxfp_local(model_dir, &cfg, 0, 1, load_dspark)?
                } else {
                    load_full_model_rank0_and_stream(model_dir, dwm_overlay_dir, engram_dir, &cfg, 1, load_dspark, None)?
                };
                let has_dspark = weights.dspark.is_some();
                let runner = LocalGpuRunner::new(
                    cfg.clone(), weights, None, max_m, max_slots, max_comp_len,
                )?;
                let vision = if std::env::var("NAIZI_DISABLE_VISION").map(|v| v == "1").unwrap_or(false) {
                    None
                } else {
                    load_vision_weights(model_dir, &cfg).ok().flatten()
                };
                eprintln!("[NaiZi] TP1 single-node ready in {:.2}s!", t_all.elapsed().as_secs_f64());
                Ok(Self {
                    cfg, tokenizer, embed_host, engram, vision,
                    vision_cache: naizi_vision::VisionEmbedCache::from_env(),
                    runner,
                    workers,
                    watchdog,
                    rpc_tx_buf: Vec::with_capacity(64 * 1024),
                    kv_store: None, pp2_pipe: None, pp2_kv: None,
                    last_pp2_mb_offset: 0, last_yoco_tail_offset: 0,
                    prefetched_rdma_chunk_sig: None,
                    rank0_emb_buf: Vec::new(), rank0_eng_buf: None,
                    use_local_token_rpc: false,
                    last_lora_active: false,
                    parallel_mode, max_m, max_slots, max_comp_len, use_cuda_graph, has_dspark,
                })
            }
            ParallelMode::Tp4 => {
                if !is_native {
                    anyhow::bail!(
                        "TP4 requires official unmodified MXFP8+MXFP4+BF16 safetensors weights; use --parallel tp2 for EXL3 checkpoints"
                    );
                }
                let (weights, embed_host) = load_native_mxfp_local(model_dir, &cfg, 0, 4, load_dspark)?;
                let has_dspark = weights.dspark.is_some();

                let default_r4 = default_ring4_rails_for_rank(0);
                let r4 = ring4_rails.unwrap_or(&default_r4);
                let max_payload = 80 * 1024 * 1024;
                let poller_core = rdma_poller_core();
                let rdma = DualRailRdmaAllReduce::init_ring4_with_watchdog(
                    0,
                    rdma_bind_addr,
                    &r4.prev_devs,
                    &r4.prev_gids,
                    &r4.next_devs,
                    &r4.next_gids,
                    max_payload,
                    poller_core,
                    Some(Arc::clone(&watchdog)),
                )?;

                let runner = LocalGpuRunner::new(
                    cfg.clone(), weights, Some(rdma), max_m, max_slots, max_comp_len,
                )?;
                let vision = if std::env::var("NAIZI_DISABLE_VISION").map(|v| v == "1").unwrap_or(false) {
                    None
                } else {
                    match load_vision_weights(model_dir, &cfg) {
                        Ok(v) => v,
                        Err(e) => {
                            eprintln!("[NaiZi Vision] Warning: vision tower disabled ({})", e);
                            None
                        }
                    }
                };
                eprintln!(
                    "[NaiZi Cluster] 4x DGX Spark READY in {:.1}s! (Native Lossless MXFP8+MXFP4+BF16 TP4, Ring-4 800GbE, DSpark={}, Local-Engram={}, Vision={})",
                    t_all.elapsed().as_secs_f64(),
                    has_dspark,
                    engram.is_some(),
                    vision.is_some()
                );
                let mut eng = Self {
                    cfg,
                    tokenizer,
                    embed_host,
                    engram,
                    vision,
                    vision_cache: naizi_vision::VisionEmbedCache::from_env(),
                    runner,
                    workers,
                    watchdog,
                    rpc_tx_buf: Vec::with_capacity(512 * 1024),
                    kv_store: None,
                    pp2_pipe: None,
                    pp2_kv: None,
                    last_pp2_mb_offset: 0,
                    last_yoco_tail_offset: 0,
                    prefetched_rdma_chunk_sig: None,
                    rank0_emb_buf: Vec::new(),
                    rank0_eng_buf: None,
                    use_local_token_rpc: true,
                    last_lora_active: false,
                    parallel_mode,
                    max_m,
                    max_slots,
                    max_comp_len,
                    use_cuda_graph,
                    has_dspark,
                };
                if eng.use_cuda_graph && std::env::var("NAIZI_PREWARM_GRAPHS").map(|v| v != "0").unwrap_or(true) {
                    eng.prewarm_tp4_decode_graphs();
                }
                Ok(eng)
            }
            ParallelMode::Tp8 => {
                let sh_local = cfg.text_config.moe_intermediate_size / world_size;
                anyhow::bail!(
                    "TP8 sharding (moe_intermediate_size={} -> local={}) is not yet enabled; use TP4 or TP2",
                    cfg.text_config.moe_intermediate_size, sh_local
                );
            }
            ParallelMode::Tp2 => {
                // 2. Load Rank 0 exact TP2 shard (Native local NVMe OR EXL3 with zero-disk TCP stream to Rank 1)
                let (weights, embed_host) = if is_native {
                    load_native_mxfp_local(model_dir, &cfg, 0, 2, load_dspark)?
                } else {
                    load_full_model_rank0_and_stream(model_dir, dwm_overlay_dir, engram_dir, &cfg, 2, load_dspark, workers.primary_mut())?
                };
                let has_dspark = weights.dspark.is_some();

                // 3. Establish Dual-Rail 200GbE ConnectX-7 RoCEv2 Zero-Copy UMA AllReduce
                let max_payload = max_m.min(8192) * cfg.text_config.hidden_size * 2;
                let poller_core = rdma_poller_core();
                let rdma = DualRailRdmaAllReduce::init_with_watchdog(0, rdma_bind_addr, rail_devs, gid_indices, max_payload, poller_core, Some(Arc::clone(&watchdog)))?;

                let runner = LocalGpuRunner::new(
                    cfg.clone(), weights, Some(rdma), max_m, max_slots, max_comp_len,
                )?;

                //4. Hash-Sharded-Style 3-Tier Cross-Node CX-7 RDMA + O_DIRECT NVMe KV Store!
                let kv_store = if kv_pool_enabled {
                    let local_mib: usize = std::env::var("NAIZI_KV_L2_LOCAL_MIB")
                        .ok()
                        .and_then(|s| s.parse().ok())
                        .unwrap_or(512);
                    let remote_mib: usize = std::env::var("NAIZI_KV_L2_REMOTE_MIB")
                        .ok()
                        .and_then(|s| s.parse().ok())
                        .unwrap_or(4096);
                    let l3_gib: usize = std::env::var("NAIZI_KV_L3_NVME_GIB")
                        .ok()
                        .and_then(|s| s.parse().ok())
                        .unwrap_or(32);
                    let l3_dir = PathBuf::from(
                        std::env::var("NAIZI_KV_L3_DIR").unwrap_or_else(|_| "/var/cache/naizi-kv".to_string()),
                    );
                    let kv_rdma_addr = add_port_offset(rdma_bind_addr, 2)?;
                    let transport = KvRdmaTransport::init(0, &kv_rdma_addr, rail_devs, gid_indices, local_mib)?;
                    let nvme_l3 = if l3_gib > 0 {
                        match NvmeL3KvStore::open(&l3_dir, l3_gib) {
                            Ok(nv) => Some(nv),
                            Err(e) => {
                                eprintln!("[NaiZi KV-L3] Warning: L3 NVMe disabled ({})", e);
                                None
                            }
                        }
                    } else {
                        None
                    };
                    Some(ShardedKvStore::new(cfg.clone(), transport, remote_mib, nvme_l3, max_ctx_len))
                } else {
                    None
                };

                let vision = if std::env::var("NAIZI_DISABLE_VISION").map(|v| v == "1").unwrap_or(false) {
                    None
                } else {
                    match load_vision_weights(model_dir, &cfg) {
                        Ok(v) => v,
                        Err(e) => {
                            eprintln!("[NaiZi Vision] Warning: vision tower disabled ({})", e);
                            None
                        }
                    }
                };
                eprintln!(
                    "[NaiZi Cluster] 2x DGX Spark READY in {:.1}s! (Full-Symmetric TP2, Dual-Rail RoCE, DSpark={}, Engram={}, Vision={}, KV-Pool={})",
                    t_all.elapsed().as_secs_f64(),
                    has_dspark,
                    engram.is_some(),
                    vision.is_some(),
                    kv_store.is_some()
                );

                let rank0_emb_buf = vec![0u16; max_m.min(8192) * cfg.text_config.hidden_size];
                Ok(Self {
                    cfg,
                    tokenizer,
                    embed_host,
                    engram,
                    vision,
                    vision_cache: naizi_vision::VisionEmbedCache::from_env(),
                    runner,
                    workers,
                    watchdog,
                    rpc_tx_buf: Vec::with_capacity(max_m.min(1024) * 24 * 1024),
                    kv_store,
                    pp2_pipe: None,
                    pp2_kv: None,
                    last_pp2_mb_offset: 0,
                    last_yoco_tail_offset: 0,
                    prefetched_rdma_chunk_sig: None,
                    rank0_emb_buf,
                    rank0_eng_buf: None,
                    use_local_token_rpc: false,
                    last_lora_active: false,
                    parallel_mode,
                    max_m,
                    max_slots,
                    max_comp_len,
                    use_cuda_graph,
                    has_dspark,
                })
            }
            ParallelMode::Pp2 => {
                // 2. Asymmetric PP2: Stage 0 (Rank 0 = L0..20 + local Engram) + Stage 1 (Rank 1 = L20..40 + full Head + 3L DSpark)
                let (weights, embed_host, has_dspark) = if is_native {
                    let (w, emb) = load_native_mxfp_range(model_dir, &cfg, 0, 1, 0, 20, false, false)?;
                    (w, emb, load_dspark)
                } else {
                    let r1 = workers
                        .primary_mut()
                        .ok_or_else(|| anyhow::anyhow!("PP2 requires connected Rank 1 worker"))?;
                    load_full_model_pp2_rank0_and_stream(model_dir, dwm_overlay_dir, engram_dir, &cfg, 20, load_dspark, r1)?
                };

                // 3. Dual-Rail 400GbE One-Sided CX-7 Activation Pipeline (328 MiB >= 2 x 161 MiB double-buffer)
                let pp2_pipe = KvRdmaTransport::init(0, rdma_bind_addr, rail_devs, gid_indices, 200)?;

                let runner = LocalGpuRunner::new(
                    cfg.clone(), weights, None, max_m, max_slots, max_comp_len,
                )?;

                //4. Split-Node Zero-Network-Hop Local L2 KV Pool (both nodes hold their own 20L locally!)
                let pp2_kv = if kv_pool_enabled {
                    let local_mib: usize = std::env::var("NAIZI_PP2_KV_MIB")
                        .ok()
                        .and_then(|s| s.parse().ok())
                        .unwrap_or(3072);
                    Some(Pp2LocalL2Pool::new(local_mib, max_ctx_len)?)
                } else {
                    None
                };

                eprintln!(
                    "[NaiZi Cluster] 2x DGX Spark READY in {:.1}s! (Asymmetric PP2 L0-19/L20-39, 400GbE Pipe, DSpark={}, Local-Engram={}, Zero-Hop-KV={})",
                    t_all.elapsed().as_secs_f64(),
                    has_dspark,
                    engram.is_some(),
                    pp2_kv.is_some()
                );

                Ok(Self {
                    cfg,
                    tokenizer,
                    embed_host,
                    engram,
                    vision: None,
                    vision_cache: naizi_vision::VisionEmbedCache::from_env(),
                    runner,
                    workers,
                    watchdog,
                    rpc_tx_buf: Vec::with_capacity(max_m.min(1024) * 16 * 1024),
                    kv_store: None,
                    pp2_pipe: Some(pp2_pipe),
                    pp2_kv,
                    last_pp2_mb_offset: 0,
                    last_yoco_tail_offset: 0,
                    prefetched_rdma_chunk_sig: None,
                    rank0_emb_buf: Vec::new(),
                    rank0_eng_buf: None,
                    use_local_token_rpc: false,
                    last_lora_active: false,
                    parallel_mode,
                    max_m,
                    max_slots,
                    max_comp_len,
                    use_cuda_graph,
                    has_dspark,
                })
            }
        }
    }

    /// Boot-time CUDA Graph pre-warm for TP4 decode (`ctx_b=0/1/2/3`, slot-count-invariant) and D-Spark (`tree`, `chain2`),
    /// eliminating ~250-1400 ms of cold CUDA Graph capture jitter on the first requests after startup.
    fn prewarm_tp4_decode_graphs(&mut self) {
        if std::env::var("NAIZI_PROFILE_DEC").map(|v| v == "1").unwrap_or(false) {
            return;
        }
        let t0 = Instant::now();
        let pad = self.cfg.pad_token_id;
        let warm_tok = if pad == 1 { 2 } else { 1 };
        let ctx0_ms = [1usize, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 24, 28, 31, 32, 40, 48, 56, 64];
        let top64_ms = [1usize, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 16];
        for &m in &ctx0_ms {
            let slots = vec![0i32; m];
            let toks = vec![warm_tok; m];
            let pos: Vec<i32> = (0..m).map(|i| i as i32).collect();
            let ctx4 = vec![[warm_tok, warm_tok, warm_tok, warm_tok]; m];
            let _ = self.forward_all_rows_argmax(&slots, &toks, &pos, &ctx4);
        }
        for &m in &top64_ms {
            let slots = vec![0i32; m];
            let toks = vec![warm_tok; m];
            let pos: Vec<i32> = (0..m).map(|i| i as i32).collect();
            let ctx4 = vec![[warm_tok, warm_tok, warm_tok, warm_tok]; m];
            let _ = self.forward_all_rows_top64(&slots, &toks, &pos, &ctx4);
        }
        let has_lora = self.runner.weights.lora.is_some();
        if has_lora {
            let lora_ctx0_ms = [1usize, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 16, 20, 24, 32];
            for &m in &lora_ctx0_ms {
                let lora_rows = vec![100u8; m];
                if self.set_lora_rows(&lora_rows).is_ok() {
                    let slots = vec![0i32; m];
                    let toks = vec![warm_tok; m];
                    let pos: Vec<i32> = (0..m).map(|i| i as i32).collect();
                    let ctx4 = vec![[warm_tok, warm_tok, warm_tok, warm_tok]; m];
                    let _ = self.forward_all_rows_argmax(&slots, &toks, &pos, &ctx4);
                }
            }
            let _ = self.set_lora_rows(&[]);
        }
        if self.has_dspark {
            let seed_pos: Vec<i32> = (0..16).collect();
            self.seed_dspark_from_last_batch(0, 0, &seed_pos);
            let _ = self.draft_dspark_tree(0, warm_tok, 15, 3, DsparkSampleParams::greedy());
            let _ = self.draft_dspark_tree(0, warm_tok, 15, 5, DsparkSampleParams::greedy());
            let _ = self.draft_dspark_batch_k_sampled(&[(0, warm_tok, 15)], 5, &[DsparkSampleParams::greedy()]);
            let _ = self.draft_dspark_batch_chain2(&[(0, warm_tok, 15, 20)], &[DsparkSampleParams::greedy()]);
            let _ = self.draft_dspark_batch_chain_round(&[(0, warm_tok, 15, 25)], &[DsparkSampleParams::greedy()], 3);
            let _ = self.draft_dspark_batch_chain_round(&[(0, warm_tok, 15, 30)], &[DsparkSampleParams::greedy()], 4);
            // Pre-warm B=2, B=4, B=6 & B=8 D-Spark graphs so C2/C4/C8 ramps have zero cold captures
            for k in [4usize, 5, 6, 7, 8] {
                let _ = self.draft_dspark_batch_k_sampled(&[(0, warm_tok, 15); 2], k, &[DsparkSampleParams::greedy(); 2]);
                let _ = self.draft_dspark_batch_k_sampled(&[(0, warm_tok, 15); 4], k, &[DsparkSampleParams::greedy(); 4]);
            }
            for k in [4usize, 5, 6, 7] {
                let _ = self.draft_dspark_batch_k_sampled(&[(0, warm_tok, 15); 6], k, &[DsparkSampleParams::greedy(); 6]);
                let _ = self.draft_dspark_batch_k_sampled(&[(0, warm_tok, 15); 8], k, &[DsparkSampleParams::greedy(); 8]);
            }
        }
        // Populate 512 + 512 tokens on slot 0 (~110 ms) to pre-capture ctx_b=1 (`512..1023`), ctx_b=2 (`1024..8191`),
        // and ctx_b=3 (`8192..24575`, tight L2-hot C4 16K bucket; freed cleanly by `reset_slot(0)`).
        let pf_m = 512usize;
        let pf_slots = vec![0i32; pf_m];
        let pf_toks = vec![warm_tok; pf_m];
        let pf_pos: Vec<i32> = (0..pf_m).map(|i| i as i32).collect();
        let pf_ctx4 = vec![[warm_tok, warm_tok, warm_tok, warm_tok]; pf_m];
        if self.forward_prefill_chunk_yoco(&pf_slots, &pf_toks, &pf_pos, &pf_ctx4, false, None, -1, 0).is_ok() {
            let ctx1_ms = [2usize, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 20, 24, 28, 32, 40, 48, 56, 64];
            for &m in &ctx1_ms {
                let slots = vec![0i32; m];
                let toks = vec![warm_tok; m];
                let pos: Vec<i32> = (0..m).map(|i| 512 + i as i32).collect();
                let ctx4 = vec![[warm_tok, warm_tok, warm_tok, warm_tok]; m];
                let _ = self.forward_all_rows_argmax(&slots, &toks, &pos, &ctx4);
            }
            for &m in &top64_ms {
                let slots = vec![0i32; m];
                let toks = vec![warm_tok; m];
                let pos: Vec<i32> = (0..m).map(|i| 512 + i as i32).collect();
                let ctx4 = vec![[warm_tok, warm_tok, warm_tok, warm_tok]; m];
                let _ = self.forward_all_rows_top64(&slots, &toks, &pos, &ctx4);
            }
            let pf_pos2: Vec<i32> = (512..1024).map(|i| i as i32).collect();
            if self.forward_prefill_chunk_yoco(&pf_slots, &pf_toks, &pf_pos2, &pf_ctx4, false, None, -1, 0).is_ok() {
                let ctx2_ms = [1usize, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 20, 24, 28, 32, 40, 48, 56, 64];
                for &m in &ctx2_ms {
                    let slots = vec![0i32; m];
                    let toks = vec![warm_tok; m];
                    let pos: Vec<i32> = (0..m).map(|i| 1024 + i as i32).collect();
                    let ctx4 = vec![[warm_tok, warm_tok, warm_tok, warm_tok]; m];
                    let _ = self.forward_all_rows_argmax(&slots, &toks, &pos, &ctx4);
                }
                for &m in &top64_ms {
                    let slots = vec![0i32; m];
                    let toks = vec![warm_tok; m];
                    let pos: Vec<i32> = (0..m).map(|i| 1024 + i as i32).collect();
                    let ctx4 = vec![[warm_tok, warm_tok, warm_tok, warm_tok]; m];
                    let _ = self.forward_all_rows_top64(&slots, &toks, &pos, &ctx4);
                }
            }
            let ctx3_ms = [1usize, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 20, 24, 28, 32, 40, 48, 56, 64];
            for &m in &ctx3_ms {
                let slots = vec![0i32; m];
                let toks = vec![warm_tok; m];
                let pos: Vec<i32> = (0..m).map(|i| 8192 + i as i32).collect();
                let ctx4 = vec![[warm_tok, warm_tok, warm_tok, warm_tok]; m];
                let _ = self.forward_all_rows_argmax(&slots, &toks, &pos, &ctx4);
            }
            for &m in &top64_ms {
                let slots = vec![0i32; m];
                let toks = vec![warm_tok; m];
                let pos: Vec<i32> = (0..m).map(|i| 8192 + i as i32).collect();
                let ctx4 = vec![[warm_tok, warm_tok, warm_tok, warm_tok]; m];
                let _ = self.forward_all_rows_top64(&slots, &toks, &pos, &ctx4);
            }
        }
        self.reset_slot(0);
        eprintln!(
            "[NaiZi Cluster] Pre-warmed TP4 decode CUDA Graphs (ctx_b=0/1/2/3 + DSpark B=1/2/4 Chain1-4) in {:.2}s!",
            t0.elapsed().as_secs_f64()
        );
    }

    pub fn is_engram_warm(&self) -> bool {
        self.engram.is_some()
    }

    pub fn has_vision(&self) -> bool {
        self.vision.is_some()
    }

    ///Encode one preprocessed image into its exact LLM BF16 embedding span:
    ///  [IMAGE_START] + ([ALIGNER_ROW] * n_llm_w + [IMAGE_NEW_LINE]) * n_llm_h + [IMAGE_END]
    ///Uses bounded 128-bit content-hashed LRU `VisionEmbedCache` (<0.5ms hit on repeated images).
    pub fn encode_image_span(&mut self, img: &naizi_vision::PreparedImage) -> Result<Arc<[u16]>> {
        let digest = naizi_vision::prepared_image_digest128(img);
        if let Some(cached) = self.vision_cache.get(digest) {
            return Ok(cached);
        }
        let vc = self
            .cfg
            .vision_config
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Model config has no vision_config"))?;
        let vw = self
            .vision
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Vision tower weights are not loaded"))?;
        let hidden = self.cfg.text_config.hidden_size;
        let m_llm = img.n_llm_h * img.n_llm_w;
        let mut aligner_out = vec![0u16; m_llm * hidden];
        let c_weights = VisionWeightsC {
            patch_w_bf16: vw.patch_w,
            patch_b_bf16: vw.patch_b,
            blocks: vw.blocks.as_ptr(),
            norm_bf16: vw.norm,
            aligner_w1_w_bf16: vw.aligner_w1_w,
            aligner_w1_b_bf16: vw.aligner_w1_b,
            aligner_w2_w_bf16: vw.aligner_w2_w,
            aligner_w2_b_bf16: vw.aligner_w2_b,
            n_layers: vc.num_hidden_layers as c_int,
            hidden_size: vc.hidden_size as c_int,
            n_heads: vc.num_attention_heads as c_int,
            inter_size: vc.intermediate_size as c_int,
            patch_size: vc.patch_size as c_int,
            downsample_ratio: vc.downsample_ratio as c_int,
            out_dim: hidden as c_int,
            rope_theta: vc.rope_theta,
        };
        cuda_check(
            // SAFETY: All device pointers, stream handles, and dimensions are validated for the active CUDA context.
            unsafe {
                naizi_vision_encode_image_bf16(
                    self.runner.cublas,
                    &c_weights,
                    img.patches_bf16.as_ptr() as *const c_void,
                    img.n_vit_h as c_int,
                    img.n_vit_w as c_int,
                    aligner_out.as_mut_ptr() as *mut c_void,
                    self.runner.stream,
                )
            },
            "naizi_vision_encode_image_bf16",
        )?;
        let span: Arc<[u16]> = Arc::from(naizi_vision::assemble_image_span_bf16(
            &aligner_out,
            img.n_llm_h,
            img.n_llm_w,
            hidden,
            &vw.image_start_bf16,
            &vw.image_newline_bf16,
            &vw.image_end_bf16,
        ));
        self.vision_cache.insert(digest, Arc::clone(&span));
        Ok(span)
    }

    ///Dedicated Multimodal Prefill Chunk (injects pre-encoded ViT/Aligner BF16 spans, zeroes Engram
    ///contribution on image tokens, and activates `bias_vl` on BOTH Rank 0 and Rank 1!).
    pub fn forward_prefill_chunk_multimodal(
        &mut self,
        slot_ids: &[i32],
        token_ids: &[i32],
        positions: &[i32],
        ctx4_batch: &[[i32; 4]],
        chunk_start: usize,
        image_spans: &[(usize, Arc<[u16]>)],
        need_logits: bool,
    ) -> Result<(Option<Vec<f32>>, f64, f64)> {
        self.last_yoco_tail_offset = 0;
        let m = token_ids.len();
        let h = self.cfg.text_config.hidden_size;
        let (mut embed_bf16, mut engram_full, use_engram, engram_ms) = self.prepare_inputs(token_ids, ctx4_batch);
        let mut image_mask = vec![0u8; m];
        let mut any_img = false;
        let chunk_end = chunk_start + m;
        for (span_start, span_emb) in image_spans {
            let span_len = span_emb.len() / h;
            let span_end = span_start + span_len;
            let ov_s = chunk_start.max(*span_start);
            let ov_e = chunk_end.min(span_end);
            if ov_s < ov_e {
                any_img = true;
                let local_s = ov_s - chunk_start;
                let span_local_s = ov_s - *span_start;
                let cnt = ov_e - ov_s;
                embed_bf16[local_s * h..(local_s + cnt) * h]
                    .copy_from_slice(&span_emb[span_local_s * h..(span_local_s + cnt) * h]);
                for i in local_s..(local_s + cnt) {
                    image_mask[i] = 1;
                    if use_engram {
                        engram_full[0][i * 6144..(i + 1) * 6144].fill(0);
                        engram_full[1][i * 6144..(i + 1) * 6144].fill(0);
                    }
                }
            }
        }
        let mask_opt = if any_img { Some(image_mask.as_slice()) } else { None };
        let head_mode = if need_logits { HeadMode::LastLogits } else { HeadMode::PrefillOnly };
        let t_gpu = Instant::now();
        for s in self.workers.iter_mut() {
            send_rpc_step_vl(
                s, &mut self.rpc_tx_buf, slot_ids, positions, &embed_bf16, &engram_full,
                mask_opt, use_engram, false, head_mode, -1, 0,
            ).context("Rank 0 VL RPC send failed")?;
        }
        self.runner.set_image_mask(mask_opt).context("set_image_mask failed")?;
        let out = if need_logits {
            let v_local = self.runner.weights.vocab_local;
            let v_full = self.cfg.text_config.vocab_size;
            let mut full_logits = vec![0.0f32; v_full];
            self.runner.exec_step(
                slot_ids, positions, &embed_bf16, &engram_full, use_engram, false,
                head_mode, -1, 0, Some(&mut full_logits[..v_local]), None,
            ).context("Rank 0 VL exec_step failed")?;
            for (wi, s) in self.workers.iter_mut().enumerate() {
                let off = (wi + 1) * v_local;
                read_f32_slice(s, &mut full_logits[off..off + v_local]).context("Worker VL logits recv failed")?;
            }
            (Some(full_logits), engram_ms, t_gpu.elapsed().as_secs_f64() * 1000.0)
        } else {
            self.runner.exec_step(
                slot_ids, positions, &embed_bf16, &engram_full, use_engram, false,
                head_mode, -1, 0, None, None,
            ).context("Rank 0 VL exec_step failed")?;
            (None, engram_ms, t_gpu.elapsed().as_secs_f64() * 1000.0)
        };
        let _ = self.runner.set_image_mask(None);
        Ok(out)
    }

    pub fn kv_pool_free_tokens(&self) -> usize {
        (self.runner.free_pages.len() * KV_PAGE_SIZE * 2) / 5
    }

    pub fn kv_store_telemetry(&self) -> Option<Arc<KvStoreTelemetry>> {
        if let Some(ref ks) = self.kv_store {
            Some(Arc::clone(&ks.stats))
        } else {
            self.pp2_kv.as_ref().map(|pk| Arc::clone(&pk.stats))
        }
    }

    pub fn kv_store_has_l2(&self, tokens: &[i32]) -> bool {
        if let Some(ref ks) = self.kv_store {
            ks.contains_in_l2(tokens)
        } else if let Some(ref pk) = self.pp2_kv {
            pk.contains_tokens(tokens)
        } else {
            false
        }
    }

    pub fn kv_store_find_longest(&self, prompt_tokens: &[i32]) -> Option<(u128, usize, KvTier, bool)> {
        if let Some(ref ks) = self.kv_store {
            ks.find_longest_prefix(prompt_tokens)
        } else {
            self.pp2_kv.as_ref()?.find_longest_prefix(prompt_tokens)
        }
    }

    ///Save active GPU slot's exact KV state into L2 (TP2: cross-node Hash-Sharded RDMA; PP2: zero-hop parallel local L2 on both nodes!).
    pub fn kv_store_save_slot(&mut self, slot_id: i32, tokens: &[i32], dspark_valid: bool) {
        self.prefetched_rdma_chunk_sig = None;
        if tokens.len() < 64 {
            return;
        }
        if self.parallel_mode == ParallelMode::Pp2 {
            let Some(pk) = self.pp2_kv.as_mut() else {
                return;
            };
            if pk.contains_tokens(tokens) {
                return;
            }
            let local_layers = self.runner.weights.layer_end - self.runner.weights.layer_start;
            let layout = KvSnapshotLayout::compute_for_layers(&self.cfg, tokens.len(), local_layers);
            if layout.total_bytes_aligned > KV_STAGING_BYTES {
                return;
            }
            let key = PrefixHash128::from_tokens(tokens).as_u128();
            let (ok_space, evicted) = pk.ensure_space(layout.num_pages, key);
            if !ok_space {
                return;
            }
            if let Some(s) = self.workers.primary_mut() {
                for ev_k in evicted {
                    if let Err(e) = send_rpc_pp2_kv_evict(s, &mut self.rpc_tx_buf, ev_k) {
                        eprintln!("[NaiZi PP2 KV] rpc evict error: {}", e);
                        return;
                    }
                }
                if let Err(e) = send_rpc_pp2_kv_save(s, &mut self.rpc_tx_buf, slot_id, tokens.len(), key, dspark_valid) {
                    eprintln!("[NaiZi PP2 KV] rpc save error: {}", e);
                    return;
                }
            }
            let staging_ptr = pk.staging_ptr();
            let staging_dev = pk.staging_dev_ptr();
            let local_ok = self.runner.exec_export_slot_kv(slot_id, tokens.len(), staging_ptr, staging_dev).is_ok();
            let r1_ok = if let Some(s) = self.workers.primary_mut() {
                read_u8(s).unwrap_or(0) == 1
            } else {
                true
            };
            if local_ok && r1_ok {
                let n = tokens.len();
                let head = [tokens[0], tokens[1], tokens[2], tokens[3]];
                let tail = [tokens[n - 4], tokens[n - 3], tokens[n - 2], tokens[n - 1]];
                let _ = pk.commit_from_staging(key, n, layout.total_bytes_aligned, dspark_valid, head, tail);
            }
            return;
        }

        let Some(ks) = self.kv_store.as_mut() else {
            return;
        };
        if ks.contains_in_l2(tokens) {
            return;
        }
        let layout = KvSnapshotLayout::compute(&self.cfg, tokens.len());
        if layout.total_bytes_aligned > KV_STAGING_BYTES {
            return;
        }
        let h = PrefixHash128::from_tokens(tokens);
        let Some(tier) = ks.select_l2_tier(h) else {
            return;
        };
        //Ensure space FIRST (may use staging if demoting a victim L2->L3 NVMe!)
        if !ks.ensure_l2_space(tier, layout.num_pages, h.as_u128()) {
            return;
        }
        let staging_ptr = ks.transport.staging_ptr();
        let staging_dev = ks.transport.staging_dev_ptr();
        if let Err(e) = self.runner.exec_export_slot_kv(slot_id, tokens.len(), staging_ptr, staging_dev) {
            eprintln!("[NaiZi KV-Pool] export error slot={}: {}", slot_id, e);
            return;
        }
        if let Err(e) = ks.commit_staging_to_l2(tokens, &layout, dspark_valid, tier) {
            eprintln!("[NaiZi KV-Pool] commit error len={}: {}", tokens.len(), e);
        }
    }

    ///Restore a matched KV snapshot into `dst_slot` on BOTH ranks!
    pub fn kv_store_restore_to_slot(&mut self, dst_slot: i32, key: u128) -> Option<(usize, bool, KvTier, u64)> {
        self.prefetched_rdma_chunk_sig = None;
        if self.parallel_mode == ParallelMode::Pp2 {
            let pk = self.pp2_kv.as_mut()?;
            if !pk.contains_key(key) {
                return None;
            }
            //Kick off Stage 1 local restore in parallel BEFORE Stage 0's local restore! (0 network KV bytes!)
            if let Some(s) = self.workers.primary_mut() {
                if let Err(e) = send_rpc_pp2_kv_restore(s, &mut self.rpc_tx_buf, dst_slot, key) {
                    eprintln!("[NaiZi PP2 KV] rpc restore error: {}", e);
                    return None;
                }
            }
            let (seq_len, _total_bytes, dspark_valid, us) = pk.load_to_staging(key)?;
            let staging_ptr = pk.staging_ptr();
            let staging_dev = pk.staging_dev_ptr();
            let local_res = self.runner.exec_import_slot_kv(dst_slot, seq_len, staging_ptr, staging_dev);
            let r1_ok = if let Some(s) = self.workers.primary_mut() {
                read_u8(s).unwrap_or(0) == 1
            } else {
                true
            };
            if local_res.is_err() || !r1_ok {
                eprintln!("[NaiZi PP2 KV] restore failed local={:?} r1_ok={}", local_res.err(), r1_ok);
                return None;
            }
            return Some((seq_len, dspark_valid, KvTier::L2Local, us));
        }

        let ks = self.kv_store.as_mut()?;
        let (seq_len, total_bytes, dspark_valid, tier, remote_pages_opt, xfer_us) =
            match ks.fetch_to_both_ranks_optimal(key) {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("[NaiZi KV-Pool] fetch error: {}", e);
                    return None;
                }
            };
        let staging_ptr = ks.transport.staging_ptr();
        let staging_dev = ks.transport.staging_dev_ptr();
        if let Some(s) = self.workers.primary_mut() {
            let rpc_res = if let Some(ref pages) = remote_pages_opt {
                //Single-hop CX-7 magic: node1 unpacks directly from its own local L2 slab!
                send_rpc_kv_import_local_pages(s, &mut self.rpc_tx_buf, dst_slot, seq_len, total_bytes, pages)
            } else {
                send_rpc_kv_import_staging(s, &mut self.rpc_tx_buf, dst_slot, seq_len)
            };
            if let Err(e) = rpc_res {
                eprintln!("[NaiZi KV-Pool] rank1 rpc import error: {}", e);
                return None;
            }
        }
        let r0_res = self.runner.exec_import_slot_kv(dst_slot, seq_len, staging_ptr, staging_dev);
        // Always drain Rank 1's 1-byte ACK before returning (even if Rank 0 failed) to prevent TCP control-stream desync.
        if let Some(s) = self.workers.primary_mut() {
            match read_u8(s) {
                Ok(0xB5) => {}
                Ok(b) => {
                    eprintln!("[NaiZi KV-Pool] invalid rank1 import ACK: 0x{:02x}", b);
                    return None;
                }
                Err(e) => {
                    eprintln!("[NaiZi KV-Pool] rank1 import ACK read error: {}", e);
                    return None;
                }
            }
        }
        if let Err(e) = r0_res {
            eprintln!("[NaiZi KV-Pool] rank0 import error: {}", e);
            return None;
        }
        Some((seq_len, dspark_valid, tier, xfer_us))
    }

    pub fn reset_slot(&mut self, slot: i32) {
        for s in self.workers.iter_mut() {
            if let Err(e) = send_rpc_reset_slot(s, &mut self.rpc_tx_buf, slot) {
                let msg = format!("reset_slot worker rpc error (slot={}): {}", slot, e);
                eprintln!("[NaiZi Engine] {}", msg);
                self.watchdog.inspect_and_trip_if_fatal(&msg);
            }
        }
        if let Err(e) = self.runner.exec_reset_slot(slot) {
            let msg = format!("reset_slot rank0 error (slot={}): {}", slot, e);
            eprintln!("[NaiZi Engine] {}", msg);
            self.watchdog.inspect_and_trip_if_fatal(&msg);
        }
    }

    /// Update per-row LoRA scale mask (`0` = 0-ULP skip, `100` = 1.00x) across all ranks.
    /// Zero TCP/CUDA overhead when all rows are 0 and previous step was already inactive!
    pub fn set_lora_rows(&mut self, rows: &[u8]) -> Result<()> {
        let has_adapter = self.runner.weights.lora.is_some();
        let active = has_adapter && !rows.is_empty() && rows.iter().any(|&v| v != 0);
        if !active && !self.last_lora_active {
            return Ok(());
        }
        let payload: &[u8] = if active { rows } else { &[] };
        for s in self.workers.iter_mut() {
            send_rpc_set_lora_mask(s, &mut self.rpc_tx_buf, payload)?;
        }
        self.runner.exec_set_lora_rows(payload)?;
        self.last_lora_active = active;
        Ok(())
    }

    /// Hot-swap or unload a PEFT LoRA adapter across all ranks in lockstep (zero server restart!).
    /// Reads files once on Rank 0 and broadcasts inline safetensors bytes to all worker ranks
    /// (works identically on both zero-disk EXL3 workers and local-NVMe TP4 workers, with atomic rollback).
    pub fn swap_lora(&mut self, dir: Option<&Path>) -> Result<Option<(String, usize, f32, usize, usize)>> {
        if let Some(p) = dir {
            let cfg_path = p.join("adapter_config.json");
            let st_path = p.join("adapter_model.safetensors");
            let cfg_bytes = if cfg_path.exists() {
                Some(std::fs::read(&cfg_path).with_context(|| format!("Reading {}", cfg_path.display()))?)
            } else {
                None
            };
            let st_bytes = std::fs::read(&st_path).with_context(|| format!("Reading {}", st_path.display()))?;
            let name = p
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("lora")
                .to_string();
            let path_label = p.to_string_lossy().into_owned();
            // Load Rank 0 first (validates rank, shapes, and GPU allocation before touching workers)
            let summary = self.runner.exec_swap_lora_bytes(&name, &path_label, cfg_bytes.as_deref(), &st_bytes)?;
            let mut failed_worker: Option<(usize, anyhow::Error)> = None;
            for (wi, s) in self.workers.iter_mut().enumerate() {
                if let Err(e) = send_rpc_swap_lora_bytes(
                    s,
                    &mut self.rpc_tx_buf,
                    &name,
                    &path_label,
                    cfg_bytes.as_deref(),
                    &st_bytes,
                ) {
                    failed_worker = Some((wi, e));
                    break;
                }
            }
            if let Some((fail_wi, e)) = failed_worker {
                for s in self.workers.iter_mut().take(fail_wi) {
                    let _ = send_rpc_swap_lora(s, &mut self.rpc_tx_buf, None);
                }
                let _ = self.runner.exec_swap_lora(None);
                self.last_lora_active = false;
                return Err(e);
            }
            self.last_lora_active = false;
            eprintln!(
                "[NaiZi LoRA] Cluster loaded `{}` (r={}, alpha={}, tensors={}, {:.1} KiB/rank) from {}",
                summary.0,
                summary.1,
                summary.2,
                summary.3,
                summary.4 as f64 / 1024.0,
                p.display()
            );
            Ok(Some(summary))
        } else {
            for s in self.workers.iter_mut() {
                send_rpc_swap_lora(s, &mut self.rpc_tx_buf, None)?;
            }
            self.last_lora_active = false;
            self.runner.exec_swap_lora(None)
        }
    }

    pub fn active_lora_info(&self) -> Option<(String, String, usize, f32, usize, usize)> {
        self.runner.weights.lora.as_ref().map(|a| {
            (a.name.clone(), a.path.clone(), a.rank_r, a.alpha, a.num_tensors, a.total_gpu_bytes)
        })
    }

    /// Offline residual-stream probe: runs a single prompt through all 40 layers on slot 0
    /// (with LoRA disabled) and returns the last-token 4-stream-averaged mHC hidden vector `[num_layers * H]`.
    pub fn probe_prompt_hidden_states(&mut self, token_ids: &[i32]) -> Result<Vec<f32>> {
        if token_ids.is_empty() {
            anyhow::bail!("probe_prompt_hidden_states requires non-empty token_ids");
        }
        self.runner.set_layer_probe(true)?;
        self.reset_slot(0);
        let n = token_ids.len();
        let pad = self.cfg.pad_token_id;
        let slot_ids = vec![0i32; n];
        let positions: Vec<i32> = (0..n).map(|p| p as i32).collect();
        let mut ctx4 = Vec::with_capacity(n);
        for p in 0..n {
            ctx4.push([
                token_ids[p],
                if p >= 1 { token_ids[p - 1] } else { pad },
                if p >= 2 { token_ids[p - 2] } else { pad },
                if p >= 3 { token_ids[p - 3] } else { pad },
            ]);
        }
        let zero_lora = vec![0u8; n];
        self.set_lora_rows(&zero_lora)?;
        let _ = self.forward_prefill_chunk(&slot_ids, token_ids, &positions, &ctx4, true, None)?;
        let hidden = self.runner.read_layer_probe_f32()?;
        self.reset_slot(0);
        Ok(hidden)
    }

    /// Disable and free the temporary offline probe buffer.
    pub fn disable_layer_probe(&mut self) -> Result<()> {
        self.runner.set_layer_probe(false)
    }

    /// Exact closed-form TP-gathered projection `A_full[r, k_full] = dirs[r, :] @ W[:, k_full]`.
    /// `target_kind`: `0 = attn.wo_b`, `1 = ffn.shared_experts.w2`.
    pub fn project_target_directions(
        &mut self,
        lid: usize,
        target_kind: u8,
        rank_r: usize,
        dirs_f32: &[f32],
    ) -> Result<Vec<f32>> {
        let tc = &self.cfg.text_config;
        let k_full = if target_kind == 0 {
            tc.o_groups * tc.o_lora_rank
        } else {
            tc.moe_intermediate_size
        };
        let world_size = self.parallel_mode.world_size();
        let k_local = k_full / world_size;
        let a0 = self.runner.exec_project_wob_rows(lid, target_kind, dirs_f32, rank_r)?;
        if world_size == 1 {
            return Ok(a0);
        }
        let mut a_full = vec![0.0f32; rank_r * k_full];
        for j in 0..rank_r {
            a_full[j * k_full..j * k_full + k_local]
                .copy_from_slice(&a0[j * k_local..(j + 1) * k_local]);
        }
        for (wi, s) in self.workers.iter_mut().enumerate() {
            let rank = wi + 1;
            let a_w = send_rpc_project_wob(s, &mut self.rpc_tx_buf, lid, target_kind, rank_r, dirs_f32)?;
            if a_w.len() != rank_r * k_local {
                anyhow::bail!("Worker rank {} project_target returned {} floats (expected {})", rank, a_w.len(), rank_r * k_local);
            }
            for j in 0..rank_r {
                let dst_off = j * k_full + rank * k_local;
                a_full[dst_off..dst_off + k_local]
                    .copy_from_slice(&a_w[j * k_local..(j + 1) * k_local]);
            }
        }
        Ok(a_full)
    }

    ///Zero-Copy L0 CoW Prefix Fork on ALL ranks in lockstep (0 B RDMA, ~0.03 ms, 1x physical FP4 pages!).
    ///Returns `Some(shared_pages)` on success.
    pub fn fork_slot_kv(&mut self, src_slot: i32, dst_slot: i32, seq_len: usize) -> Option<usize> {
        if src_slot == dst_slot || seq_len == 0 {
            return None;
        }
        for s in self.workers.iter_mut() {
            if let Err(e) = send_rpc_fork_slot_kv(s, &mut self.rpc_tx_buf, src_slot, dst_slot, seq_len) {
                eprintln!("[NaiZi CoW] worker rpc fork error: {}", e);
                return None;
            }
        }
        match self.runner.exec_fork_slot_kv(src_slot, dst_slot, seq_len) {
            Ok(shared) => Some(shared),
            Err(e) => {
                eprintln!("[NaiZi CoW] rank0 fork error: {}", e);
                None
            }
        }
    }

    pub fn kv_pool_used_pages(&self) -> usize {
        self.runner.scratch.num_kv_pages.saturating_sub(self.runner.free_pages.len())
    }

    pub fn kv_pool_total_pages(&self) -> usize {
        self.runner.scratch.num_kv_pages
    }

    pub fn snapshot_kv(&mut self, slot_id: i32, base_pos: i32, snap_cnt: i32) {
        encode_rpc_snapshot_kv(&mut self.rpc_tx_buf, slot_id, base_pos, snap_cnt);
        if let Err(e) = self.workers.broadcast_raw(&self.rpc_tx_buf) {
            let msg = format!("snapshot_kv worker rpc error: {}", e);
            eprintln!("[NaiZi Engine] {}", msg);
            self.watchdog.inspect_and_trip_if_fatal(&msg);
        }
        if let Err(e) = self.runner.exec_snapshot_kv(slot_id, base_pos, snap_cnt) {
            let msg = format!("snapshot_kv rank0 error: {}", e);
            eprintln!("[NaiZi Engine] {}", msg);
            self.watchdog.inspect_and_trip_if_fatal(&msg);
        }
    }

    pub fn rollback_kv(&mut self, slot_id: i32, base_pos: i32, new_len: i32, restore_cnt: i32) {
        for s in self.workers.iter_mut() {
            if let Err(e) = send_rpc_rollback_kv(s, &mut self.rpc_tx_buf, slot_id, base_pos, new_len, restore_cnt) {
                let msg = format!("rollback_kv worker rpc error: {}", e);
                eprintln!("[NaiZi Engine] {}", msg);
                self.watchdog.inspect_and_trip_if_fatal(&msg);
            }
        }
        if let Err(e) = self.runner.exec_rollback_kv(slot_id, base_pos, new_len, restore_cnt) {
            let msg = format!("rollback_kv rank0 error: {}", e);
            eprintln!("[NaiZi Engine] {}", msg);
            self.watchdog.inspect_and_trip_if_fatal(&msg);
        }
    }

    #[inline]
    fn recycle_engram(&self, bufs: [Vec<u16>; 2]) {
        if let Some(eng) = self.engram.as_ref() {
            eng.recycle(bufs);
        }
    }

    fn prepare_inputs(
        &mut self,
        token_ids: &[i32],
        ctx4_batch: &[[i32; 4]],
    ) -> (Vec<u16>, [Vec<u16>; 2], bool, f64) {
        let m = token_ids.len();
        let h = self.cfg.text_config.hidden_size;
        let t0 = Instant::now();
        let mut embed_bf16 = vec![0u16; m * h];
        for (i, &tid) in token_ids.iter().enumerate() {
            let t = tid.clamp(0, (self.cfg.text_config.vocab_size - 1) as i32) as usize;
            embed_bf16[i * h..(i + 1) * h].copy_from_slice(&self.embed_host[t * h..(t + 1) * h]);
        }
        let mut engram_full = [Vec::new(), Vec::new()];
        let use_engram = if let Some(eng) = self.engram.as_mut() {
            let (full, _wait_ms) = eng.take_or_fetch(ctx4_batch);
            if eng.take_io_error() {
                self.watchdog.trip(
                    naizi_core::FatalFaultKind::EngramIoFailure,
                    "Engram O_DIRECT io_uring gather failed",
                );
            }
            engram_full = full;
            true
        } else {
            false
        };
        (embed_bf16, engram_full, use_engram, t0.elapsed().as_secs_f64() * 1000.0)
    }

    ///Overlapped Prefill Chunk:
    ///  - Overlaps `next_ctx4` NVMe `io_uring + O_DIRECT` Engram gather on the background thread
    ///    behind THIS chunk's 40-layer GPU forward (0 ms effective NVMe wait on chunks 1..N-1!).
    ///  - Skips `final_norm + lm_head + logits TCP` (`HeadMode::PrefillOnly`) when `!need_logits`.
    pub fn forward_prefill_chunk(
        &mut self,
        slot_ids: &[i32],
        token_ids: &[i32],
        positions: &[i32],
        ctx4_batch: &[[i32; 4]],
        need_logits: bool,
        next_ctx4: Option<Vec<[i32; 4]>>,
    ) -> Result<(Option<Vec<f32>>, f64, f64)> {
        self.forward_prefill_chunk_yoco(slot_ids, token_ids, positions, ctx4_batch, need_logits, next_ctx4, -1, 0)
    }

    #[inline]
    fn chunk_payload_sig(token_ids: &[i32], ctx4_batch: &[[i32; 4]], rs_half_staged: bool, use_engram: bool) -> u64 {
        let mut h: u64 = 0xcbf29ce484222325u64
            ^ (token_ids.len() as u64)
            ^ ((rs_half_staged as u64) << 62)
            ^ ((use_engram as u64) << 63);
        for &t in token_ids {
            h = (h ^ (t as u32 as u64)).wrapping_mul(0x100000001b3u64);
        }
        for c in ctx4_batch {
            let v = ((c[0] as u32 as u64) << 32) ^ (c[1] as u32 as u64) ^ ((c[2] as u32 as u64).rotate_left(17)) ^ ((c[3] as u32 as u64).rotate_left(41));
            h = (h ^ v).wrapping_mul(0x100000001b3u64);
        }
        h
    }

    //// 4-Thread parallel scatter of BF16 embeddings + Engram (with `eng_row_offset` for Rank 1 half-staging!).
    fn stage_embed_and_engram_parallel_off(
        base: *mut u8,
        embed_host: &[u16],
        h: usize,
        vmax: i32,
        token_ids: &[i32],
        engram_full: Option<&[Vec<u16>; 2]>,
        eng_row_offset: usize,
    ) {
        let m_chunk = token_ids.len();
        let emb_bytes = m_chunk * h * 2;
        let eng_bytes = m_chunk * 6144 * 2;
        if m_chunk >= 1024 {
            let base_addr = base as usize;
            let n_threads = 4usize;
            let rows_per = (m_chunk + n_threads - 1) / n_threads;
            std::thread::scope(|s| {
                for tid_w in 0..n_threads {
                    let r0 = tid_w * rows_per;
                    let r1 = (r0 + rows_per).min(m_chunk);
                    if r0 >= r1 {
                        continue;
                    }
                    // SAFETY: Source/destination pointers are valid, non-overlapping, aligned POD buffers within allocated bounds.
                    s.spawn(move || unsafe {
                        let dst_emb = (base_addr as *mut u16).add(r0 * h);
                        for (local_i, &tid) in token_ids[r0..r1].iter().enumerate() {
                            let t = tid.clamp(0, vmax) as usize;
                            std::ptr::copy_nonoverlapping(
                                embed_host.as_ptr().add(t * h),
                                dst_emb.add(local_i * h),
                                h,
                            );
                        }
                        if let Some(full) = engram_full {
                            let src_off_u16 = (eng_row_offset + r0) * 6144;
                            let dst_off_u16 = r0 * 6144;
                            let count_bytes = (r1 - r0) * 6144 * 2;
                            std::ptr::copy_nonoverlapping(
                                full[0].as_ptr().add(src_off_u16) as *const u8,
                                (base_addr as *mut u8).add(emb_bytes + dst_off_u16 * 2),
                                count_bytes,
                            );
                            std::ptr::copy_nonoverlapping(
                                full[1].as_ptr().add(src_off_u16) as *const u8,
                                (base_addr as *mut u8).add(emb_bytes + eng_bytes + dst_off_u16 * 2),
                                count_bytes,
                            );
                        }
                    });
                }
            });
        } else {
            // SAFETY: Source/destination pointers are valid, non-overlapping, aligned POD buffers within allocated bounds.
            unsafe {
                let dst_u16 = std::slice::from_raw_parts_mut(base as *mut u16, m_chunk * h);
                for (i, &tid) in token_ids.iter().enumerate() {
                    let t = tid.clamp(0, vmax) as usize;
                    dst_u16[i * h..(i + 1) * h].copy_from_slice(&embed_host[t * h..(t + 1) * h]);
                }
                if let Some(full) = engram_full {
                    let src_off = eng_row_offset * 6144;
                    std::ptr::copy_nonoverlapping(full[0].as_ptr().add(src_off) as *const u8, base.add(emb_bytes), eng_bytes);
                    std::ptr::copy_nonoverlapping(full[1].as_ptr().add(src_off) as *const u8, base.add(emb_bytes + eng_bytes), eng_bytes);
                }
            }
        }
    }

    fn stage_embed_only_parallel(
        dst: &mut [u16],
        embed_host: &[u16],
        h: usize,
        vmax: i32,
        token_ids: &[i32],
    ) {
        let m_chunk = token_ids.len();
        if m_chunk >= 1024 {
            let base_addr = dst.as_mut_ptr() as usize;
            let n_threads = 4usize;
            let rows_per = (m_chunk + n_threads - 1) / n_threads;
            std::thread::scope(|s| {
                for tid_w in 0..n_threads {
                    let r0 = tid_w * rows_per;
                    let r1 = (r0 + rows_per).min(m_chunk);
                    if r0 >= r1 {
                        continue;
                    }
                    // SAFETY: Source/destination pointers are valid, non-overlapping, aligned POD buffers within allocated bounds.
                    s.spawn(move || unsafe {
                        let dst_emb = (base_addr as *mut u16).add(r0 * h);
                        for (local_i, &tid) in token_ids[r0..r1].iter().enumerate() {
                            let t = tid.clamp(0, vmax) as usize;
                            std::ptr::copy_nonoverlapping(
                                embed_host.as_ptr().add(t * h),
                                dst_emb.add(local_i * h),
                                h,
                            );
                        }
                    });
                }
            });
        } else {
            for (i, &tid) in token_ids.iter().enumerate() {
                let t = tid.clamp(0, vmax) as usize;
                dst[i * h..(i + 1) * h].copy_from_slice(&embed_host[t * h..(t + 1) * h]);
            }
        }
    }

    pub fn forward_prefill_chunk_yoco(
        &mut self,
        slot_ids: &[i32],
        token_ids: &[i32],
        positions: &[i32],
        ctx4_batch: &[[i32; 4]],
        need_logits: bool,
        next_ctx4: Option<Vec<[i32; 4]>>,
        yoco_keep: i32,
        yoco_swa_min_pos: i32,
    ) -> Result<(Option<Vec<f32>>, f64, f64)> {
        self.forward_prefill_chunk_yoco_pipelined(
            slot_ids, token_ids, positions, ctx4_batch, need_logits,
            None, next_ctx4, yoco_keep, yoco_swa_min_pos, -1,
        )
    }

    fn forward_prefill_chunk_pp2(
        &mut self,
        slot_ids: &[i32],
        token_ids: &[i32],
        positions: &[i32],
        ctx4_batch: &[[i32; 4]],
        need_logits: bool,
        next_ctx4: Option<Vec<[i32; 4]>>,
    ) -> Result<(Option<Vec<f32>>, f64, f64)> {
        //Double-Buffered Micro-Batch Pipelined Prefill across Stage 0 (L0-19) & Stage 1 (L20-39)!
        //Power-of-2 adaptive sizing: hits cuBLASLt auto-tune (pow2), atomic-free W2 (M>1024), and BM=128 (M>=3072)!
        let total = token_ids.len();
        let mb_target = match std::env::var("NAIZI_PP2_MICRO_BATCH").ok().as_deref() {
            Some(s) if !s.is_empty() && s != "auto" => s.parse::<usize>().unwrap_or(2048).clamp(256, self.max_m),
            _ => {
                if total >= 12288 && self.max_m >= 4096 {
                    4096
                } else if total >= 3584 && self.max_m >= 2048 {
                    2048
                } else if total >= 1536 {
                    1024
                } else {
                    self.max_m
                }
            }
        };
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        if total <= mb_target {
            if total >= 512 && total <= 2048 {
                let mid = total / 2;
                ranges.push((0, mid));
                ranges.push((mid, total));
            } else if total > 2048 {
                let mid = total / 2;
                ranges.push((0, mid));
                ranges.push((mid, total));
            } else {
                ranges.push((0, total));
            }
        } else {
            let mut off = 0usize;
            while off < total {
                let end = (off + mb_target).min(total);
                ranges.push((off, end));
                off = end;
            }
            if let Some(&(s_last, e_last)) = ranges.last() {
                if ranges.len() >= 2 && (e_last - s_last) < 512 {
                    let _ = ranges.pop();
                    if let Some((s_prev, _e_prev)) = ranges.pop() {
                        let combined = e_last - s_prev;
                        if combined <= self.max_m {
                            ranges.push((s_prev, e_last));
                        } else {
                            let mid = s_prev + combined / 2;
                            ranges.push((s_prev, mid));
                            ranges.push((mid, e_last));
                        }
                    }
                }
            }
        }

        let t_all = Instant::now();
        let mut tot_engram_ms = 0.0;
        let mut pending_acks = 0usize;
        let num_mb = ranges.len();
        let pipe_ptr = self.pp2_pipe.as_ref().context("pp2_pipe missing")?.staging_ptr();

        for (mb_idx, &(s_idx, e_idx)) in ranges.iter().enumerate() {
            let (embed_bf16, engram_r0, use_engram, e_ms) =
                self.prepare_inputs(&token_ids[s_idx..e_idx], &ctx4_batch[s_idx..e_idx]);
            tot_engram_ms += e_ms;

            //Overlap NEXT micro-batch's (or next chunk's) NVMe Engram gather behind THIS Stage 0 GPU forward!
            if mb_idx + 1 < num_mb {
                let (ns, ne) = ranges[mb_idx + 1];
                if let Some(eng) = self.engram.as_mut() {
                    eng.prefetch(ctx4_batch[ns..ne].to_vec());
                }
            } else if let (Some(eng), Some(nxt)) = (self.engram.as_mut(), next_ctx4.as_ref()) {
                let prefetch_end = nxt.len().min(mb_target);
                eng.prefetch(nxt[..prefetch_end].to_vec());
            }

            let buf_slot = (mb_idx & 1) as u8;
            let buf_off = (mb_idx & 1) * PP2_ACT_BUF_STRIDE;
            // SAFETY: Pointer and FFI invariants are upheld by the owning struct's lifecycle and bounds checks.
            let out_ptr = unsafe { pipe_ptr.add(buf_off) };
            let xfer_bytes = self
                .runner
                .exec_pp2_stage0(
                    &slot_ids[s_idx..e_idx],
                    &positions[s_idx..e_idx],
                    &embed_bf16,
                    &engram_r0,
                    use_engram,
                    self.use_cuda_graph,
                    out_ptr,
                )
                .context("PP2 Stage 0 failed")?;

            //Ensure remote double-buffer `buf_slot` has been consumed by Stage 1 (mb_idx - 2 H2D ACK)
            if pending_acks >= 2 {
                let s = self.workers.primary_mut().context("rank1_rpc missing")?;
                let _ = read_u8(s).context("PP2 Stage 1 H2D ACK failed")?;
                pending_acks -= 1;
            }

            //Dual-Rail 400GbE One-Sided CX-7 RDMA_WRITE (~0.9ms for M=1024!) + 16-byte RPC trigger!
            self.pp2_pipe
                .as_ref()
                .context("pp2_pipe missing")?
                .write_to_remote(buf_off, buf_off, xfer_bytes)
                .context("PP2 CX-7 RDMA_WRITE failed")?;
            let is_last_mb = mb_idx + 1 == num_mb;
            let head_mode = if is_last_mb && need_logits {
                HeadMode::LastLogits
            } else {
                HeadMode::PrefillOnly
            };
            let s = self.workers.primary_mut().context("rank1_rpc missing")?;
            send_rpc_pp2_stage1(
                s,
                &mut self.rpc_tx_buf,
                buf_slot,
                &slot_ids[s_idx..e_idx],
                &positions[s_idx..e_idx],
                self.use_cuda_graph,
                head_mode,
            )
            .context("PP2 Stage 1 RPC send failed")?;
            pending_acks += 1;
        }

        //Drain remaining H2D ACKs
        let s = self.workers.primary_mut().context("rank1_rpc missing")?;
        while pending_acks > 0 {
            let _ = read_u8(s).context("PP2 Stage 1 drain ACK failed")?;
            pending_acks -= 1;
        }

        self.last_pp2_mb_offset = ranges.last().map(|r| r.0).unwrap_or(0);
        if need_logits {
            let mut full_logits = vec![0.0f32; self.cfg.text_config.vocab_size];
            read_f32_slice(s, &mut full_logits).context("PP2 Stage 1 logits recv failed")?;
            return Ok((Some(full_logits), tot_engram_ms, t_all.elapsed().as_secs_f64() * 1000.0));
        }
        Ok((None, tot_engram_ms, t_all.elapsed().as_secs_f64() * 1000.0))
    }

    fn forward_prefill_chunk_local_token_rpc(
        &mut self,
        slot_ids: &[i32],
        token_ids: &[i32],
        positions: &[i32],
        ctx4_batch: &[[i32; 4]],
        need_logits: bool,
        next_ctx4: Option<Vec<[i32; 4]>>,
        yoco_keep: i32,
        yoco_swa_min_pos: i32,
        next_yoco_keep: i32,
        use_engram_cfg: bool,
        head_mode: HeadMode,
    ) -> Result<(Option<Vec<f32>>, f64, f64)> {
        let m_chunk = token_ids.len();
        let h = self.cfg.text_config.hidden_size;
        // TP4 Zero-TCP-Overhead Token Broadcast: send ONLY (slot_ids, positions, tok_ids, ctx4)
        // BEFORE Rank 0's own embed+Engram lookup so all 4 NVMe drives run in parallel!
        let single_slot = slot_ids.first().map(|&s0| slot_ids.iter().all(|&x| x == s0)).unwrap_or(false);
        let has_sp4 = self.runner.weights.layers.first().map(|l| l.sp4_full.is_some()).unwrap_or(false);
        let sp4_staged = will_sp4_prefill(
            self.runner.weights.world_size,
            has_sp4,
            self.runner.rdma.is_some(),
            self.runner.weights.layer_start,
            m_chunk as i32,
            yoco_keep,
            single_slot,
            head_mode == HeadMode::PrefillOnly,
        );
        let next_sp4 = next_ctx4.as_ref().map(|nxt| {
            will_sp4_prefill(
                self.runner.weights.world_size,
                has_sp4,
                self.runner.rdma.is_some(),
                self.runner.weights.layer_start,
                nxt.len() as i32,
                next_yoco_keep,
                true,
                true,
            )
        }).unwrap_or(false);
        let is_contiguous_pos = sp4_staged
            && single_slot
            && self.workers.len() == 3
            && !positions.is_empty()
            && {
                let p0 = positions[0];
                positions.iter().enumerate().all(|(i, &p)| p == p0 + i as i32)
            };
        let use_split_l0_tp4 = is_contiguous_pos
            && use_engram_cfg
            && m_chunk >= 1024
            && self.runner.weights.layer_start == 0
            && self.runner.weights.layers.len() > 14
            && self.engram.as_ref().map(|e| !e.is_prefetched(&ctx4_batch[..m_chunk / 4])).unwrap_or(false);
        if is_contiguous_pos {
            let slot0 = slot_ids[0];
            let pos0 = positions[0];
            let mut payloads: Vec<Vec<u8>> = (0..3).map(|_| Vec::with_capacity(72 * 1024)).collect();
            for (wi, buf) in payloads.iter_mut().enumerate() {
                encode_rpc_step_tokens_compact_for_rank(
                    buf,
                    wi + 1,
                    m_chunk,
                    slot0,
                    pos0,
                    token_ids,
                    ctx4_batch,
                    use_engram_cfg,
                    self.use_cuda_graph,
                    head_mode,
                    yoco_keep,
                    yoco_swa_min_pos,
                    next_ctx4.as_deref(),
                    next_sp4,
                    use_split_l0_tp4,
                );
            }
            self.workers.send_per_worker_parallel(&payloads).context("TP4 compact token parallel send failed")?;
        } else {
            encode_rpc_step_tokens_with_prefetch(
                &mut self.rpc_tx_buf,
                slot_ids,
                positions,
                token_ids,
                ctx4_batch,
                use_engram_cfg,
                self.use_cuda_graph,
                head_mode,
                yoco_keep,
                yoco_swa_min_pos,
                next_ctx4.as_deref(),
                next_sp4,
            );
            self.workers.broadcast_raw(&self.rpc_tx_buf).context("TP4 token broadcast failed")?;
        }
        if use_split_l0_tp4 {
            // 3-Phase Async Split-Engram on TP4 (hides L1 behind L0 ~82ms, hides 100% of L14 + Chunk-1 behind L1..13 ~1,050ms!)
            let m_q = m_chunk / 4;
            let vmax = (self.cfg.text_config.vocab_size - 1) as i32;
            let t_prep = Instant::now();
            if let Some(eng) = self.engram.as_mut() {
                eng.start_split_l1_l14(ctx4_batch[..m_q].to_vec());
            }
            if self.rank0_emb_buf.len() < m_q * h {
                self.rank0_emb_buf.resize(m_q * h, 0);
            }
            Self::stage_embed_only_parallel(&mut self.rank0_emb_buf[..m_q * h], &self.embed_host, h, vmax, &token_ids[..m_q]);
            let emb_ms = t_prep.elapsed().as_secs_f64() * 1000.0;
            let t_gpu = Instant::now();
            self.runner.exec_split_l0_start(
                slot_ids, positions, self.rank0_emb_buf.as_ptr(), yoco_keep, yoco_swa_min_pos, true,
            ).context("Rank 0 TP4 split_l0_start failed")?;
            let t_e0 = Instant::now();
            let e0 = self.engram.as_mut().context("engram worker missing")?.recv_split_layer()?;
            let e0_wait_ms = t_e0.elapsed().as_secs_f64() * 1000.0;
            self.runner.exec_split_l0_mid(
                m_chunk, e0.as_ptr(), yoco_keep, yoco_swa_min_pos, true,
            ).context("Rank 0 TP4 split_l0_mid failed")?;
            let t_e1 = Instant::now();
            let e1 = self.engram.as_mut().context("engram worker missing")?.recv_split_layer()?;
            let e1_wait_ms = t_e1.elapsed().as_secs_f64() * 1000.0;
            if std::env::var("NAIZI_PROFILE").map(|v| v == "1").unwrap_or(false) {
                eprintln!("[TP4-SPLIT-L0 m={}] emb={:.1}ms e0_wait={:.1}ms e1_wait={:.1}ms", m_chunk, emb_ms, e0_wait_ms, e1_wait_ms);
            }
            if let (Some(eng), Some(nxt)) = (self.engram.as_mut(), next_ctx4) {
                if next_sp4 {
                    eng.prefetch(nxt[..nxt.len() / 4].to_vec());
                } else {
                    eng.prefetch(nxt);
                }
            }
            let res = if need_logits {
                let v_local = self.runner.weights.vocab_local;
                let v_full = self.cfg.text_config.vocab_size;
                let mut full_logits = vec![0.0f32; v_full];
                self.runner.exec_split_l0_finish_with_head(
                    m_chunk, e1.as_ptr(), yoco_keep, yoco_swa_min_pos, true,
                    head_mode, Some(&mut full_logits[..v_local]), None::<fn() -> Result<()>>,
                ).context("Rank 0 TP4 split_l0_finish logits failed")?;
                for (wi, s) in self.workers.iter_mut().enumerate() {
                    let off = (wi + 1) * v_local;
                    read_f32_slice(s, &mut full_logits[off..off + v_local]).context("TP4 split_l0 worker logits recv failed")?;
                }
                Ok((Some(full_logits), emb_ms, t_gpu.elapsed().as_secs_f64() * 1000.0))
            } else {
                self.runner.exec_split_l0_finish_with_head(
                    m_chunk, e1.as_ptr(), yoco_keep, yoco_swa_min_pos, true,
                    head_mode, None, None::<fn() -> Result<()>>,
                ).context("Rank 0 TP4 split_l0_finish failed")?;
                Ok((None, emb_ms, t_gpu.elapsed().as_secs_f64() * 1000.0))
            };
            if let Some(eng) = self.engram.as_ref() {
                eng.recycle([e0, e1]);
            }
            return res;
        }
        let (tok_slice, ctx_slice) = if sp4_staged {
            let m_q = m_chunk / 4;
            (&token_ids[..m_q], &ctx4_batch[..m_q])
        } else {
            (token_ids, ctx4_batch)
        };
        let t_prep = Instant::now();
        let stage_m = tok_slice.len();
        let vmax = (self.cfg.text_config.vocab_size - 1) as i32;
        if self.rank0_emb_buf.len() < stage_m * h {
            self.rank0_emb_buf.resize(stage_m * h, 0);
        }
        Self::stage_embed_only_parallel(&mut self.rank0_emb_buf[..stage_m * h], &self.embed_host, h, vmax, tok_slice);
        let mut engram_opt: Option<[Vec<u16>; 2]> = None;
        let use_engram = if let Some(eng) = self.engram.as_mut() {
            let (full, _wait_ms) = eng.take_or_fetch(ctx_slice);
            if let Some(nxt) = next_ctx4 {
                if next_sp4 {
                    let sub = nxt[..nxt.len() / 4].to_vec();
                    if m_chunk < 128 && nxt.len() >= 1024 {
                        eng.prefetch_split_l1_l14(sub);
                    } else {
                        eng.prefetch(sub);
                    }
                } else {
                    eng.prefetch(nxt);
                }
            }
            engram_opt = Some(full);
            true
        } else {
            false
        };
        let engram_ms = t_prep.elapsed().as_secs_f64() * 1000.0;
        let (eng0_ptr, eng1_ptr) = match engram_opt.as_ref() {
            Some(full) => (full[0].as_ptr(), full[1].as_ptr()),
            None => (std::ptr::null(), std::ptr::null()),
        };
        let t_gpu = Instant::now();
        let res = if need_logits {
            let v_local = self.runner.weights.vocab_local;
            let v_full = self.cfg.text_config.vocab_size;
            let mut full_logits = vec![0.0f32; v_full];
            self.runner.exec_step_ptrs(
                slot_ids, positions, self.rank0_emb_buf.as_ptr(), eng0_ptr, eng1_ptr, use_engram, self.use_cuda_graph,
                head_mode, yoco_keep, yoco_swa_min_pos, sp4_staged, Some(&mut full_logits[..v_local]), None,
            ).context("Rank 0 TP4 exec_step failed")?;
            for (wi, s) in self.workers.iter_mut().enumerate() {
                let off = (wi + 1) * v_local;
                read_f32_slice(s, &mut full_logits[off..off + v_local]).context("TP4 worker logits recv failed")?;
            }
            Ok((Some(full_logits), engram_ms, t_gpu.elapsed().as_secs_f64() * 1000.0))
        } else {
            self.runner.exec_step_ptrs(
                slot_ids, positions, self.rank0_emb_buf.as_ptr(), eng0_ptr, eng1_ptr, use_engram, self.use_cuda_graph,
                head_mode, yoco_keep, yoco_swa_min_pos, sp4_staged, None, None,
            ).context("Rank 0 TP4 exec_step failed")?;
            Ok((None, engram_ms, t_gpu.elapsed().as_secs_f64() * 1000.0))
        };
        if let (Some(eng), Some(full)) = (self.engram.as_ref(), engram_opt) {
            eng.recycle(full);
        }
        res
    }

    pub fn forward_prefill_chunk_yoco_pipelined(
        &mut self,
        slot_ids: &[i32],
        token_ids: &[i32],
        positions: &[i32],
        ctx4_batch: &[[i32; 4]],
        need_logits: bool,
        next_tokens: Option<&[i32]>,
        next_ctx4: Option<Vec<[i32; 4]>>,
        yoco_keep: i32,
        yoco_swa_min_pos: i32,
        next_yoco_keep: i32,
    ) -> Result<(Option<Vec<f32>>, f64, f64)> {
        if self.parallel_mode == ParallelMode::Pp2 {
            return self.forward_prefill_chunk_pp2(slot_ids, token_ids, positions, ctx4_batch, need_logits, next_ctx4);
        }

        let m_chunk = token_ids.len();
        let h = self.cfg.text_config.hidden_size;
        let sh_inter_local = (self.cfg.text_config.moe_intermediate_size / self.runner.weights.world_size) as i32;
        let use_engram_cfg = self.engram.is_some();
        let rs_half_staged = will_row_shard_prefill(
            self.runner.weights.world_size == 2 && self.runner.rdma.is_some(),
            self.runner.weights.layer_start,
            m_chunk as i32,
            h as i32,
            sh_inter_local,
            yoco_keep,
        );
        let stage_rows = if rs_half_staged { m_chunk / 2 } else { m_chunk };
        let emb_bytes = stage_rows * h * 2;
        let eng_bytes = if use_engram_cfg { stage_rows * 6144 * 2 } else { 0 };
        let total_rdma_bytes = emb_bytes + eng_bytes * 2;
        let use_rdma_direct = m_chunk >= 64
            && !self.workers.is_empty()
            && self.kv_store.is_some()
            && total_rdma_bytes <= naizi_kv::KV_STAGING_BYTES;

        let head_mode = if need_logits { HeadMode::LastLogits } else { HeadMode::PrefillOnly };
        self.last_yoco_tail_offset = if yoco_keep > 0 && (yoco_keep as usize) < m_chunk {
            m_chunk - (yoco_keep as usize)
        } else {
            0
        };

        if self.use_local_token_rpc {
            return self.forward_prefill_chunk_local_token_rpc(
                slot_ids, token_ids, positions, ctx4_batch, need_logits, next_ctx4,
                yoco_keep, yoco_swa_min_pos, next_yoco_keep, use_engram_cfg, head_mode,
            );
        }

        if use_rdma_direct {
            // Zero-Bubble Overlapped Half-Staged Next-Chunk Staging + 400GbE CX-7 RDMA_WRITE!
            //At M=16384, Rank 0 sends ONLY Rank 1's 8192 rows (272 MiB <= 304 MiB!) and H2Ds its own [0..8192) directly!
            let cur_sig = Self::chunk_payload_sig(token_ids, ctx4_batch, rs_half_staged, use_engram_cfg);
            let rdma_prefetched_hit = self.prefetched_rdma_chunk_sig.take() == Some(cur_sig);
            let t_prep = Instant::now();
            let base = self.kv_store.as_ref().context("kv_store missing for RDMA prefill")?.transport.staging_ptr();
            let vmax = (self.cfg.text_config.vocab_size - 1) as i32;
            let use_engram = use_engram_cfg;

            //3-Phase Async Split-Engram Chunk-0 (0 ms GPU bubble!):
            //  - Layer 0 (~105 ms GPU) overlaps Layer-1 Engram fetch (~70 ms NVMe) + 96 MiB RDMA (~2.5 ms)!
            //  - Layers 1..13 (~1,400 ms GPU) overlap Layer-14 Engram fetch (~70 ms NVMe) + 96 MiB RDMA (~2.5 ms)!
            //  - Layers 14..19 (~650 ms GPU) overlap Chunk-1 Engram + RDMA_WRITE (~155 ms)!
            let use_split_l0 = !rdma_prefetched_hit
                && rs_half_staged
                && use_engram
                && m_chunk >= 2048
                && self.runner.weights.layer_start == 0
                && self.runner.weights.layers.len() > 14
                && self.engram.as_ref().map(|e| !e.is_prefetched(ctx4_batch)).unwrap_or(false);
            if use_split_l0 {
                let m_half = m_chunk / 2;
                let single_slot = slot_ids.first().map(|&s0| slot_ids.iter().all(|&x| x == s0)).unwrap_or(false);
                if let Some(old_eng) = self.rank0_eng_buf.take() {
                    if let Some(eng) = self.engram.as_ref() { eng.recycle(old_eng); }
                }
                if let Some(eng) = self.engram.as_mut() {
                    eng.start_split_l1_l14(ctx4_batch.to_vec());
                }
                if self.rank0_emb_buf.len() < m_half * h {
                    self.rank0_emb_buf.resize(m_half * h, 0);
                }
                Self::stage_embed_only_parallel(&mut self.rank0_emb_buf[..m_half * h], &self.embed_host, h, vmax, &token_ids[..m_half]);
                Self::stage_embed_and_engram_parallel_off(base, &self.embed_host, h, vmax, &token_ids[m_half..], None, 0);
                let engram_ms = t_prep.elapsed().as_secs_f64() * 1000.0;

                let next_rdma_plan = if !need_logits {
                    if let (Some(ntoks), Some(ref nctx)) = (next_tokens, &next_ctx4) {
                        let nm = ntoks.len();
                        let next_rs = will_row_shard_prefill(
                            self.runner.rdma.is_some(), self.runner.weights.layer_start,
                            nm as i32, h as i32, sh_inter_local, next_yoco_keep,
                        );
                        let n_stage_rows = if next_rs { nm / 2 } else { nm };
                        let n_bytes = n_stage_rows * h * 2 + n_stage_rows * 6144 * 2 * 2;
                        if nm >= 64 && nm == nctx.len() && n_bytes <= naizi_kv::KV_STAGING_BYTES {
                            Some((nm, n_bytes, next_rs))
                        } else { None }
                    } else { None }
                } else { None };
                let want_h2d_ack = next_rdma_plan.is_some();
                let split_head_mode = if need_logits { HeadMode::LastLogits } else { HeadMode::PrefillOnly };

                let t_gpu = Instant::now();
                //Send ONLY 80 MiB embed (~1.9 ms) & trigger Layer 0 IMMEDIATELY on both GPUs!
                self.kv_store.as_ref().context("kv_store missing")?.transport.write_to_remote(0, 0, emb_bytes)
                    .context("split_l0 embed RDMA_WRITE failed")?;
                if let Some(s) = self.workers.primary_mut() {
                    send_rpc_step_rdma(
                        s, &mut self.rpc_tx_buf, slot_ids, positions,
                        true, self.use_cuda_graph, split_head_mode, yoco_keep, yoco_swa_min_pos,
                        want_h2d_ack, true, true,
                    ).context("split_l0 RPC send failed")?;
                }
                self.runner.exec_split_l0_start(
                    slot_ids, positions, self.rank0_emb_buf.as_ptr(), yoco_keep, yoco_swa_min_pos, single_slot,
                ).context("Rank 0 split_l0_start failed")?;

                //(CONCURRENT WITH LAYER 0 ~105 ms): Wait ONLY for Layer-1 eng0 (~70 ms), RDMA-write eng0, launch L1..14!
                let e0 = self.engram.as_mut().context("engram worker missing")?.recv_split_layer()?;
                // SAFETY: Pointer and FFI invariants are upheld by the owning struct's lifecycle and bounds checks.
                unsafe {
                    let src_off = m_half * 6144;
                    let base_addr = base as usize;
                    let n_threads = 4usize;
                    let rows_per = (m_half + n_threads - 1) / n_threads;
                    std::thread::scope(|sc| {
                        for tw in 0..n_threads {
                            let r0 = tw * rows_per;
                            let r1 = (r0 + rows_per).min(m_half);
                            if r0 >= r1 { continue; }
                            let f0_p = e0.as_ptr().add(src_off + r0 * 6144) as usize;
                            let cnt_b = (r1 - r0) * 6144 * 2;
                            sc.spawn(move || {
                                std::ptr::copy_nonoverlapping(f0_p as *const u8, (base_addr + emb_bytes + r0 * 6144 * 2) as *mut u8, cnt_b);
                            });
                        }
                    });
                }
                self.kv_store.as_ref().context("kv_store missing")?.transport.write_to_remote(emb_bytes, emb_bytes, eng_bytes)
                    .context("split_l0 eng0 RDMA_WRITE failed")?;
                if let Some(s) = self.workers.primary_mut() {
                    s.write_all(&[0xE1u8]).context("split_l0 0xE1 signal failed")?;
                }
                self.runner.exec_split_l0_mid(
                    m_chunk, e0.as_ptr(), yoco_keep, yoco_swa_min_pos, single_slot,
                ).context("Rank 0 split_l0_mid failed")?;

                //(CONCURRENT WITH LAYERS 1..13 ~1,400 ms): Wait for Layer-14 eng1 (~70 ms), RDMA-write eng1,
                //fire next chunk's NVMe prefetch, and launch Layers 14..end!
                let e1 = self.engram.as_mut().context("engram worker missing")?.recv_split_layer()?;
                if let (Some(eng), Some(ref nxt)) = (self.engram.as_mut(), &next_ctx4) {
                    eng.prefetch(nxt.clone());
                }
                // SAFETY: Pointer and FFI invariants are upheld by the owning struct's lifecycle and bounds checks.
                unsafe {
                    let src_off = m_half * 6144;
                    let base_addr = base as usize;
                    let n_threads = 4usize;
                    let rows_per = (m_half + n_threads - 1) / n_threads;
                    std::thread::scope(|sc| {
                        for tw in 0..n_threads {
                            let r0 = tw * rows_per;
                            let r1 = (r0 + rows_per).min(m_half);
                            if r0 >= r1 { continue; }
                            let f1_p = e1.as_ptr().add(src_off + r0 * 6144) as usize;
                            let cnt_b = (r1 - r0) * 6144 * 2;
                            sc.spawn(move || {
                                std::ptr::copy_nonoverlapping(f1_p as *const u8, (base_addr + emb_bytes + eng_bytes + r0 * 6144 * 2) as *mut u8, cnt_b);
                            });
                        }
                    });
                }
                self.kv_store.as_ref().context("kv_store missing")?.transport.write_to_remote(emb_bytes + eng_bytes, emb_bytes + eng_bytes, eng_bytes)
                    .context("split_l0 eng1 RDMA_WRITE failed")?;
                if let Some(s) = self.workers.primary_mut() {
                    s.write_all(&[0xE2u8]).context("split_l0 0xE2 signal failed")?;
                }
                let eng1_ptr = e1.as_ptr();
                self.rank0_eng_buf = Some([e0, e1]);

                if let (Some((nm, next_total_bytes, next_rs)), Some(ntoks), Some(nctx)) = (next_rdma_plan, next_tokens, next_ctx4) {
                    let runner = &mut self.runner;
                    let embed_host = &self.embed_host;
                    let engram_opt = &mut self.engram;
                    let rank1_rpc = &mut self.workers;
                    let kv_store = self.kv_store.as_ref().context("kv_store missing")?;
                    let prefetched_sig = &mut self.prefetched_rdma_chunk_sig;
                    let rank0_emb_buf = &mut self.rank0_emb_buf;
                    let rank0_eng_buf = &mut self.rank0_eng_buf;
                    runner.exec_split_l0_finish(
                        m_chunk, eng1_ptr, yoco_keep, yoco_swa_min_pos, single_slot,
                        Some(|| {
                            if let Some(s) = rank1_rpc.primary_mut() {
                                let ack = read_u8(s)?;
                                if ack != 0xA5 { anyhow::bail!("Invalid Rank 1 H2D ACK: 0x{:02x}", ack); }
                            }
                            if let Some(old_eng) = rank0_eng_buf.take() {
                                if let Some(eng) = engram_opt.as_ref() { eng.recycle(old_eng); }
                            }
                            if next_rs {
                                let nm_half = nm / 2;
                                if rank0_emb_buf.len() < nm_half * h { rank0_emb_buf.resize(nm_half * h, 0); }
                                Self::stage_embed_only_parallel(&mut rank0_emb_buf[..nm_half * h], embed_host, h, vmax, &ntoks[..nm_half]);
                                if let Some(eng) = engram_opt.as_mut() {
                                    let (f_nxt, _) = eng.take_or_fetch(&nctx);
                                    Self::stage_embed_and_engram_parallel_off(base, embed_host, h, vmax, &ntoks[nm_half..], Some(&f_nxt), nm_half);
                                    *rank0_eng_buf = Some(f_nxt);
                                } else {
                                    Self::stage_embed_and_engram_parallel_off(base, embed_host, h, vmax, &ntoks[nm_half..], None, 0);
                                }
                            } else if let Some(eng) = engram_opt.as_mut() {
                                let (f_nxt, _) = eng.take_or_fetch(&nctx);
                                Self::stage_embed_and_engram_parallel_off(base, embed_host, h, vmax, ntoks, Some(&f_nxt), 0);
                                eng.recycle(f_nxt);
                            } else {
                                Self::stage_embed_and_engram_parallel_off(base, embed_host, h, vmax, ntoks, None, 0);
                            }
                            kv_store.transport.write_to_remote(0, 0, next_total_bytes)?;
                            *prefetched_sig = Some(Self::chunk_payload_sig(ntoks, &nctx, next_rs, engram_opt.is_some()));
                            Ok(())
                        }),
                    ).context("Rank 0 split_l0_finish failed")?;
                } else if need_logits {
                    let v_local = self.runner.weights.vocab_local;
                    let v_full = self.cfg.text_config.vocab_size;
                    let mut full_logits = vec![0.0f32; v_full];
                    self.runner.exec_split_l0_finish_with_head(
                        m_chunk, eng1_ptr, yoco_keep, yoco_swa_min_pos, single_slot,
                        HeadMode::LastLogits, Some(&mut full_logits[..v_local]), None::<fn() -> Result<()>>,
                    ).context("Rank 0 split_l0_finish_with_head failed")?;
                    if let Some(old_eng) = self.rank0_eng_buf.take() {
                        if let Some(eng) = self.engram.as_ref() { eng.recycle(old_eng); }
                    }
                    if let Some(s) = self.workers.primary_mut() {
                        read_f32_slice(s, &mut full_logits[v_local..]).context("Rank 1 split_l0 logits recv failed")?;
                    }
                    let gpu_ms = t_gpu.elapsed().as_secs_f64() * 1000.0;
                    eprintln!("[CHUNK M={} yoco={} rs=true split_l0=3phase logits=true] prep={:.1}ms gpu={:.1}ms ({:.0} tok/s)", m_chunk, yoco_keep, engram_ms, gpu_ms, (m_chunk as f64) * 1000.0 / gpu_ms.max(1e-6));
                    return Ok((Some(full_logits), engram_ms, gpu_ms));
                } else {
                    self.runner.exec_split_l0_finish(
                        m_chunk, eng1_ptr, yoco_keep, yoco_swa_min_pos, single_slot, None::<fn() -> Result<()>>,
                    ).context("Rank 0 split_l0_finish failed")?;
                    if let Some(old_eng) = self.rank0_eng_buf.take() {
                        if let Some(eng) = self.engram.as_ref() { eng.recycle(old_eng); }
                    }
                }
                let gpu_ms = t_gpu.elapsed().as_secs_f64() * 1000.0;
                eprintln!("[CHUNK M={} yoco={} rs=true split_l0=3phase] prep={:.1}ms gpu={:.1}ms ({:.0} tok/s)", m_chunk, yoco_keep, engram_ms, gpu_ms, (m_chunk as f64) * 1000.0 / gpu_ms.max(1e-6));
                return Ok((None, engram_ms, gpu_ms));
            }

            if !rdma_prefetched_hit {
                if let Some(old_eng) = self.rank0_eng_buf.take() {
                    if let Some(eng) = self.engram.as_ref() {
                        eng.recycle(old_eng);
                    }
                }
                if rs_half_staged {
                    let m_half = m_chunk / 2;
                    if self.rank0_emb_buf.len() < m_half * h {
                        self.rank0_emb_buf.resize(m_half * h, 0);
                    }
                    Self::stage_embed_only_parallel(&mut self.rank0_emb_buf[..m_half * h], &self.embed_host, h, vmax, &token_ids[..m_half]);
                    if let Some(eng) = self.engram.as_mut() {
                        let (full, _wait_ms) = eng.take_or_fetch(ctx4_batch);
                        Self::stage_embed_and_engram_parallel_off(base, &self.embed_host, h, vmax, &token_ids[m_half..], Some(&full), m_half);
                        self.rank0_eng_buf = Some(full);
                    } else {
                        Self::stage_embed_and_engram_parallel_off(base, &self.embed_host, h, vmax, &token_ids[m_half..], None, 0);
                    }
                } else if let Some(eng) = self.engram.as_mut() {
                    let (full, _wait_ms) = eng.take_or_fetch(ctx4_batch);
                    Self::stage_embed_and_engram_parallel_off(base, &self.embed_host, h, vmax, token_ids, Some(&full), 0);
                    eng.recycle(full);
                } else {
                    Self::stage_embed_and_engram_parallel_off(base, &self.embed_host, h, vmax, token_ids, None, 0);
                }
            }
            let engram_ms = t_prep.elapsed().as_secs_f64() * 1000.0;

            //Decide if we can overlap NEXT chunk's entire staging + 400GbE RDMA_WRITE behind THIS chunk's GPU!
            let next_rdma_plan = if !need_logits {
                if let (Some(ntoks), Some(ref nctx)) = (next_tokens, &next_ctx4) {
                    let nm = ntoks.len();
                    let next_rs = will_row_shard_prefill(
                        self.runner.rdma.is_some(),
                        self.runner.weights.layer_start,
                        nm as i32,
                        h as i32,
                        sh_inter_local,
                        next_yoco_keep,
                    );
                    let n_stage_rows = if next_rs { nm / 2 } else { nm };
                    let n_bytes = n_stage_rows * h * 2 + if use_engram_cfg { n_stage_rows * 6144 * 2 * 2 } else { 0 };
                    if nm >= 64 && nm == nctx.len() && n_bytes <= naizi_kv::KV_STAGING_BYTES {
                        Some((nm, n_bytes, next_rs))
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };

            if m_chunk >= 512 {
                if let (Some(eng), Some(ref nxt)) = (self.engram.as_mut(), &next_ctx4) {
                    eng.prefetch(nxt.clone());
                }
            }

            let t_gpu = Instant::now();
            let t_rpc = Instant::now();
            if !rdma_prefetched_hit {
                self.kv_store
                    .as_ref()
                    .context("kv_store missing")?
                    .transport
                    .write_to_remote(0, 0, total_rdma_bytes)
                    .context("RDMA step payload write failed")?;
            }
            let want_h2d_ack = next_rdma_plan.is_some();
            if let Some(s) = self.workers.primary_mut() {
                send_rpc_step_rdma(
                    s, &mut self.rpc_tx_buf, slot_ids, positions,
                    use_engram, self.use_cuda_graph, head_mode, yoco_keep, yoco_swa_min_pos,
                    want_h2d_ack, rs_half_staged, false,
                ).context("Rank 0 RDMA step RPC send failed")?;
            }
            let rpc_ms = t_rpc.elapsed().as_secs_f64() * 1000.0;
            if m_chunk >= 1024 && std::env::var("NAIZI_PROFILE").map(|v| v == "1").unwrap_or(false) {
                eprintln!(
                    "[CHUNK-PROF M={} yoco={} rs_half={} hit={}] prepare_inputs={:.1}ms | tcp_rpc_send={:.1}ms",
                    m_chunk, yoco_keep, rs_half_staged, rdma_prefetched_hit, engram_ms, rpc_ms
                );
            }

            let (embed_ptr, eng0_ptr, eng1_ptr) = if rs_half_staged {
                let e_ptr = self.rank0_emb_buf.as_ptr();
                if use_engram {
                    let full = self.rank0_eng_buf.as_ref().context("rank0_eng_buf missing for rs_half_staged")?;
                    (e_ptr, full[0].as_ptr(), full[1].as_ptr())
                } else {
                    (e_ptr, std::ptr::null(), std::ptr::null())
                }
            } else {
                let e_ptr = base as *const u16;
                // SAFETY: Pointer and FFI invariants are upheld by the owning struct's lifecycle and bounds checks.
                let g0 = if use_engram { unsafe { base.add(emb_bytes) as *const u16 } } else { std::ptr::null() };
                let g1 = if use_engram { unsafe { base.add(emb_bytes + eng_bytes) as *const u16 } } else { std::ptr::null() };
                (e_ptr, g0, g1)
            };

            if need_logits {
                let v_local = self.runner.weights.vocab_local;
                let v_full = self.cfg.text_config.vocab_size;
                let mut full_logits = vec![0.0f32; v_full];
                self.runner.exec_step_ptrs(
                    slot_ids, positions, embed_ptr, eng0_ptr, eng1_ptr, use_engram, self.use_cuda_graph,
                    head_mode, yoco_keep, yoco_swa_min_pos, rs_half_staged, Some(&mut full_logits[..v_local]), None,
                ).context("Rank 0 exec_step_ptrs failed")?;
                if let Some(old_eng) = self.rank0_eng_buf.take() {
                    if let Some(eng) = self.engram.as_ref() { eng.recycle(old_eng); }
                }
                if let Some(s) = self.workers.primary_mut() {
                    read_f32_slice(s, &mut full_logits[v_local..]).context("Rank 1 logits recv failed")?;
                }
                return Ok((Some(full_logits), engram_ms, t_gpu.elapsed().as_secs_f64() * 1000.0));
            } else if let (Some((nm, next_total_bytes, next_rs)), Some(ntoks), Some(nctx)) = (next_rdma_plan, next_tokens, next_ctx4) {
                let runner = &mut self.runner;
                let embed_host = &self.embed_host;
                let engram_opt = &mut self.engram;
                let rank1_rpc = &mut self.workers;
                let kv_store = self.kv_store.as_ref().context("kv_store missing")?;
                let prefetched_sig = &mut self.prefetched_rdma_chunk_sig;
                let rank0_emb_buf = &mut self.rank0_emb_buf;
                let rank0_eng_buf = &mut self.rank0_eng_buf;
                let use_cuda_graph = self.use_cuda_graph;

                runner.exec_step_ptrs_with_h2d_cb(
                    slot_ids, positions, embed_ptr, eng0_ptr, eng1_ptr, use_engram, use_cuda_graph,
                    head_mode, yoco_keep, yoco_swa_min_pos, rs_half_staged, None, None, None,
                    Some(|| {
                        //Both GPUs finished ~1.5ms H2D and are running Layer 0..19!
                        //Wait for Rank 1's H2D ACK, then overlap Chunk `c+1`'s entire Engram + staging + RDMA_WRITE!
                        if let Some(s) = rank1_rpc.primary_mut() {
                            let ack = read_u8(s)?;
                            if ack != 0xA5 {
                                anyhow::bail!("Invalid Rank 1 H2D ACK: 0x{:02x}", ack);
                            }
                        }
                        if let Some(old_eng) = rank0_eng_buf.take() {
                            if let Some(eng) = engram_opt.as_ref() {
                                eng.recycle(old_eng);
                            }
                        }
                        if next_rs {
                            let nm_half = nm / 2;
                            if rank0_emb_buf.len() < nm_half * h {
                                rank0_emb_buf.resize(nm_half * h, 0);
                            }
                            Self::stage_embed_only_parallel(&mut rank0_emb_buf[..nm_half * h], embed_host, h, vmax, &ntoks[..nm_half]);
                            if let Some(eng) = engram_opt.as_mut() {
                                let (full, _) = eng.take_or_fetch(&nctx);
                                Self::stage_embed_and_engram_parallel_off(base, embed_host, h, vmax, &ntoks[nm_half..], Some(&full), nm_half);
                                *rank0_eng_buf = Some(full);
                            } else {
                                Self::stage_embed_and_engram_parallel_off(base, embed_host, h, vmax, &ntoks[nm_half..], None, 0);
                            }
                        } else if let Some(eng) = engram_opt.as_mut() {
                            let (full, _) = eng.take_or_fetch(&nctx);
                            Self::stage_embed_and_engram_parallel_off(base, embed_host, h, vmax, ntoks, Some(&full), 0);
                            eng.recycle(full);
                        } else {
                            Self::stage_embed_and_engram_parallel_off(base, embed_host, h, vmax, ntoks, None, 0);
                        }
                        kv_store.transport.write_to_remote(0, 0, next_total_bytes)?;
                        *prefetched_sig = Some(Self::chunk_payload_sig(ntoks, &nctx, next_rs, engram_opt.is_some()));
                        Ok(())
                    }),
                ).context("Rank 0 pipelined exec_step_ptrs failed")?;
                let gpu_ms = t_gpu.elapsed().as_secs_f64() * 1000.0;
                if m_chunk >= 4096 {
                    eprintln!("[CHUNK M={} yoco={} rs={} hit={}] prep={:.1}ms gpu={:.1}ms ({:.0} tok/s)", m_chunk, yoco_keep, rs_half_staged, rdma_prefetched_hit, engram_ms, gpu_ms, (m_chunk as f64) * 1000.0 / gpu_ms.max(1e-6));
                }
                return Ok((None, engram_ms, gpu_ms));
            } else {
                self.runner.exec_step_ptrs(
                    slot_ids, positions, embed_ptr, eng0_ptr, eng1_ptr, use_engram, self.use_cuda_graph,
                    head_mode, yoco_keep, yoco_swa_min_pos, rs_half_staged, None, None,
                ).context("Rank 0 exec_step_ptrs failed")?;
                if let Some(old_eng) = self.rank0_eng_buf.take() {
                    if let Some(eng) = self.engram.as_ref() { eng.recycle(old_eng); }
                }
                let gpu_ms = t_gpu.elapsed().as_secs_f64() * 1000.0;
                if m_chunk >= 4096 {
                    eprintln!("[CHUNK M={} yoco={} rs={} hit={}] prep={:.1}ms gpu={:.1}ms ({:.0} tok/s)", m_chunk, yoco_keep, rs_half_staged, rdma_prefetched_hit, engram_ms, gpu_ms, (m_chunk as f64) * 1000.0 / gpu_ms.max(1e-6));
                }
                return Ok((None, engram_ms, gpu_ms));
            }
        }

        let (embed_bf16, engram_full, use_engram, engram_ms) = self.prepare_inputs(token_ids, ctx4_batch);
        //Kick off next chunk's NVMe Engram prefetch BEFORE launching this chunk on the GPUs!
        if let (Some(eng), Some(nxt)) = (self.engram.as_mut(), next_ctx4) {
            eng.prefetch(nxt);
        }
        let t_gpu = Instant::now();
        let mut rpc_ms = 0.0;
        if let Some(s) = self.workers.primary_mut() {
            let t_rpc = Instant::now();
            send_rpc_step(
                s, &mut self.rpc_tx_buf, slot_ids, positions, &embed_bf16, &engram_full,
                use_engram, self.use_cuda_graph, head_mode, yoco_keep, yoco_swa_min_pos,
            ).context("Rank 0 RPC send failed")?;
            rpc_ms = t_rpc.elapsed().as_secs_f64() * 1000.0;
        }
        if token_ids.len() >= 1024 && std::env::var("NAIZI_PROFILE").map(|v| v == "1").unwrap_or(false) {
            eprintln!("[CHUNK-PROF M={} yoco={}] prepare_inputs={:.1}ms | tcp_rpc_send={:.1}ms", token_ids.len(), yoco_keep, engram_ms, rpc_ms);
        }
        if need_logits {
            let v_local = self.runner.weights.vocab_local;
            let v_full = self.cfg.text_config.vocab_size;
            let mut full_logits = vec![0.0f32; v_full];
            self.runner.exec_step(
                slot_ids, positions, &embed_bf16, &engram_full, use_engram, self.use_cuda_graph,
                head_mode, yoco_keep, yoco_swa_min_pos, Some(&mut full_logits[..v_local]), None,
            ).context("Rank 0 exec_step failed")?;
            if let Some(s) = self.workers.primary_mut() {
                read_f32_slice(s, &mut full_logits[v_local..]).context("Rank 1 logits recv failed")?;
            }
            Ok((Some(full_logits), engram_ms, t_gpu.elapsed().as_secs_f64() * 1000.0))
        } else {
            self.runner.exec_step(
                slot_ids, positions, &embed_bf16, &engram_full, use_engram, self.use_cuda_graph,
                head_mode, yoco_keep, yoco_swa_min_pos, None, None,
            ).context("Rank 0 exec_step failed")?;
            Ok((None, engram_ms, t_gpu.elapsed().as_secs_f64() * 1000.0))
        }
    }

    pub fn forward_last_logits(
        &mut self,
        slot_ids: &[i32],
        token_ids: &[i32],
        positions: &[i32],
        ctx4_batch: &[[i32; 4]],
    ) -> Result<(Vec<f32>, f64, f64)> {
        if self.parallel_mode == ParallelMode::Pp2 {
            let (lg, e_ms, g_ms) = self.forward_prefill_chunk(slot_ids, token_ids, positions, ctx4_batch, true, None)?;
            return Ok((lg.ok_or_else(|| anyhow::anyhow!("PP2 prefill missing logits"))?, e_ms, g_ms));
        }
        self.last_yoco_tail_offset = 0;
        if self.use_local_token_rpc {
            let use_engram_cfg = self.engram.is_some();
            encode_rpc_step_tokens(
                &mut self.rpc_tx_buf,
                slot_ids,
                positions,
                token_ids,
                ctx4_batch,
                use_engram_cfg,
                self.use_cuda_graph,
                HeadMode::LastLogits,
                -1,
                0,
            );
            self.workers.broadcast_raw(&self.rpc_tx_buf).context("TP4 last_logits RPC broadcast failed")?;
            let (embed_bf16, engram_full, use_engram, engram_ms) = self.prepare_inputs(token_ids, ctx4_batch);
            let t_gpu = Instant::now();
            let v_local = self.runner.weights.vocab_local;
            let v_full = self.cfg.text_config.vocab_size;
            let mut full_logits = vec![0.0f32; v_full];
            self.runner.exec_step(
                slot_ids, positions, &embed_bf16, &engram_full, use_engram, self.use_cuda_graph,
                HeadMode::LastLogits, -1, 0, Some(&mut full_logits[..v_local]), None,
            ).context("Rank 0 TP4 exec_step failed")?;
            for (wi, s) in self.workers.iter_mut().enumerate() {
                let off = (wi + 1) * v_local;
                read_f32_slice(s, &mut full_logits[off..off + v_local]).context("TP4 worker logits recv failed")?;
            }
            return Ok((full_logits, engram_ms, t_gpu.elapsed().as_secs_f64() * 1000.0));
        }
        let (embed_bf16, engram_full, use_engram, engram_ms) = self.prepare_inputs(token_ids, ctx4_batch);
        let t_gpu = Instant::now();
        if let Some(s) = self.workers.primary_mut() {
            send_rpc_step(
                s, &mut self.rpc_tx_buf, slot_ids, positions, &embed_bf16, &engram_full,
                use_engram, self.use_cuda_graph, HeadMode::LastLogits, -1, 0,
            ).context("Rank 0 RPC send failed")?;
        }
        let v_local = self.runner.weights.vocab_local;
        let v_full = self.cfg.text_config.vocab_size;
        let mut full_logits = vec![0.0f32; v_full];
        self.runner.exec_step(
            slot_ids, positions, &embed_bf16, &engram_full, use_engram, self.use_cuda_graph,
            HeadMode::LastLogits, -1, 0, Some(&mut full_logits[..v_local]), None,
        ).context("Rank 0 exec_step failed")?;
        if let Some(s) = self.workers.primary_mut() {
            read_f32_slice(s, &mut full_logits[v_local..]).context("Rank 1 logits recv failed")?;
        }
        Ok((full_logits, engram_ms, t_gpu.elapsed().as_secs_f64() * 1000.0))
    }

    pub fn forward_all_rows_logits(
        &mut self,
        slot_ids: &[i32],
        token_ids: &[i32],
        positions: &[i32],
        ctx4_batch: &[[i32; 4]],
    ) -> Result<(Vec<f32>, f64, f64)> {
        let m = token_ids.len();
        self.last_yoco_tail_offset = 0;
        if self.use_local_token_rpc {
            let use_engram_cfg = self.engram.is_some();
            encode_rpc_step_tokens(
                &mut self.rpc_tx_buf,
                slot_ids,
                positions,
                token_ids,
                ctx4_batch,
                use_engram_cfg,
                false,
                HeadMode::AllRowsLogits,
                -1,
                0,
            );
            self.workers.broadcast_raw(&self.rpc_tx_buf).context("TP4 all_rows_logits RPC broadcast failed")?;
            let (embed_bf16, engram_full, use_engram, engram_ms) = self.prepare_inputs(token_ids, ctx4_batch);
            let t_gpu = Instant::now();
            let v_local = self.runner.weights.vocab_local;
            let v_full = self.cfg.text_config.vocab_size;
            let mut r_logits = vec![0.0f32; m * v_local];
            let mut full_logits = vec![0.0f32; m * v_full];
            self.runner.exec_step(
                slot_ids, positions, &embed_bf16, &engram_full, use_engram, false,
                HeadMode::AllRowsLogits, -1, 0, Some(&mut r_logits), None,
            ).context("Rank 0 TP4 all_rows_logits failed")?;
            for row in 0..m {
                full_logits[row * v_full..row * v_full + v_local]
                    .copy_from_slice(&r_logits[row * v_local..(row + 1) * v_local]);
            }
            for (wi, s) in self.workers.iter_mut().enumerate() {
                read_f32_slice(s, &mut r_logits).context("TP4 worker all_rows_logits recv failed")?;
                let col_off = (wi + 1) * v_local;
                for row in 0..m {
                    full_logits[row * v_full + col_off..row * v_full + col_off + v_local]
                        .copy_from_slice(&r_logits[row * v_local..(row + 1) * v_local]);
                }
            }
            return Ok((full_logits, engram_ms, t_gpu.elapsed().as_secs_f64() * 1000.0));
        }
        let (embed_bf16, engram_full, use_engram, engram_ms) = self.prepare_inputs(token_ids, ctx4_batch);
        let t_gpu = Instant::now();
        if self.parallel_mode == ParallelMode::Pp2 {
            let pipe_ptr = self.pp2_pipe.as_ref().context("pp2_pipe missing")?.staging_ptr();
            let xfer_bytes = self
                .runner
                .exec_pp2_stage0(slot_ids, positions, &embed_bf16, &engram_full, use_engram, false, pipe_ptr)
                .context("PP2 Stage 0 all_rows_logits failed")?;
            self.pp2_pipe.as_ref().context("pp2_pipe missing")?.write_to_remote(0, 0, xfer_bytes).context("PP2 RDMA write failed")?;
            let s = self.workers.primary_mut().context("PP2 Stage 1 worker RPC missing")?;
            send_rpc_pp2_stage1(s, &mut self.rpc_tx_buf, 0, slot_ids, positions, false, HeadMode::AllRowsLogits)
                .context("PP2 Stage 1 RPC failed")?;
            let _ = read_u8(s).context("PP2 Stage 1 ACK failed")?;
            let mut full_logits = vec![0.0f32; m * self.cfg.text_config.vocab_size];
            read_f32_slice(s, &mut full_logits).context("PP2 Stage 1 all logits recv failed")?;
            self.last_pp2_mb_offset = 0;
            return Ok((full_logits, engram_ms, t_gpu.elapsed().as_secs_f64() * 1000.0));
        }
        if let Some(s) = self.workers.primary_mut() {
            send_rpc_step(
                s, &mut self.rpc_tx_buf, slot_ids, positions, &embed_bf16, &engram_full,
                use_engram, false, HeadMode::AllRowsLogits, -1, 0,
            ).context("Rank 0 RPC send failed")?;
        }
        let v_local = self.runner.weights.vocab_local;
        let v_full = self.cfg.text_config.vocab_size;
        let mut r0_logits = vec![0.0f32; m * v_local];
        self.runner.exec_step(
            slot_ids, positions, &embed_bf16, &engram_full, use_engram, false,
            HeadMode::AllRowsLogits, -1, 0, Some(&mut r0_logits), None,
        ).context("Rank 0 exec_step failed")?;
        if self.parallel_mode.world_size() == 1 {
            return Ok((r0_logits, engram_ms, t_gpu.elapsed().as_secs_f64() * 1000.0));
        }
        let mut r1_logits = vec![0.0f32; m * v_local];
        if let Some(s) = self.workers.primary_mut() {
            read_f32_slice(s, &mut r1_logits).context("Rank 1 logits recv failed")?;
        }
        let mut full_logits = vec![0.0f32; m * v_full];
        for row in 0..m {
            full_logits[row * v_full..row * v_full + v_local].copy_from_slice(&r0_logits[row * v_local..(row + 1) * v_local]);
            full_logits[row * v_full + v_local..(row + 1) * v_full].copy_from_slice(&r1_logits[row * v_local..(row + 1) * v_local]);
        }
        Ok((full_logits, engram_ms, t_gpu.elapsed().as_secs_f64() * 1000.0))
    }

    ///Exact Top-64 per-rank logit verify for T > 0 stochastic speculative decoding!
    ///Transfers only M * 512 B per rank (3 KB for M=6 vs 1.55 MB = 512x less D2H/TCP & 1000x faster CPU!)
    /// Fire-and-forget L1 Engram cache pre-warm across all ranks while GPU runs D-Spark / Chain-2/3/4.
    pub fn warm_engram_l1(&mut self, ctx4_batch: &[[i32; 4]]) {
        if ctx4_batch.is_empty() || !self.use_local_token_rpc || self.engram.is_none() {
            return;
        }
        static WARM_L1_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*WARM_L1_ON.get_or_init(|| {
            std::env::var("NAIZI_ENGRAM_WARM_L1").map(|v| v != "0").unwrap_or(true)
        }) {
            return;
        }
        encode_rpc_warm_engram_l1(&mut self.rpc_tx_buf, ctx4_batch);
        let _ = self.workers.broadcast_raw(&self.rpc_tx_buf);
        if let Some(eng) = self.engram.as_ref() {
            eng.warm_l1_async(ctx4_batch.to_vec());
        }
    }

    /// Fused 1-RPC speculative verify (`set_tree_spec` + `snapshot_kv_batch` + `forward_all_rows_argmax`)
    /// with early `start_split_l1_l14` launch BEFORE GPU prep on all 4 ranks (eliminates 2 TCP RPCs + L0 skew!).
    pub fn verify_spec_step_argmax(
        &mut self,
        tree_spec: Option<(i32, i32, i32, i32, &[u32; 16], &[i32; 16])>,
        snap_items: &[(i32, i32, i32)],
        slot_ids: &[i32],
        token_ids: &[i32],
        positions: &[i32],
        ctx4_batch: &[[i32; 4]],
    ) -> Result<(Vec<i32>, f64, f64)> {
        if !self.use_local_token_rpc {
            if let Some((sl, bp, ka, kb, m16, b16)) = tree_spec {
                self.set_tree_spec(true, sl, bp, ka, kb, m16, b16);
            }
            self.snapshot_kv_batch(snap_items.to_vec());
            return self.forward_all_rows_argmax(slot_ids, token_ids, positions, ctx4_batch);
        }
        let m = token_ids.len();
        self.last_yoco_tail_offset = 0;
        let use_engram_cfg = self.engram.is_some();
        static SPLIT_DEC_ENGRAM: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let use_split_dec = use_engram_cfg
            && m <= 192
            && *SPLIT_DEC_ENGRAM.get_or_init(|| {
                std::env::var("NAIZI_SPLIT_DECODE_ENGRAM").map(|v| v != "0").unwrap_or(true)
            });
        encode_rpc_verify_spec_step(
            &mut self.rpc_tx_buf,
            tree_spec,
            snap_items,
            slot_ids,
            positions,
            token_ids,
            ctx4_batch,
            use_engram_cfg,
            self.use_cuda_graph,
            HeadMode::AllRowsArgmax,
            use_split_dec,
        );
        self.workers.broadcast_raw(&self.rpc_tx_buf).context("TP4 fused verify argmax RPC broadcast failed")?;
        let mut global_ids = vec![0i32; m];
        if use_split_dec {
            let h = self.cfg.text_config.hidden_size;
            let vmax = (self.cfg.text_config.vocab_size - 1) as i32;
            let eng = self.engram.as_mut().context("engram worker missing")?;
            // Kick off L1/L14 NVMe fetch FIRST -> overlaps tree_set + snapshot_kv + stage_embed + L0!
            eng.start_split_l1_l14(ctx4_batch.to_vec());
            if let Some((sl, bp, ka, kb, m16, b16)) = tree_spec {
                self.runner.exec_set_tree_spec(true, sl, bp, ka, kb, m16, b16)?;
            }
            for &(sl, bp, cnt) in snap_items {
                self.runner.exec_snapshot_kv(sl, bp, cnt)?;
            }
            if self.rank0_emb_buf.len() < m * h {
                self.rank0_emb_buf.resize(m * h, 0);
            }
            Self::stage_embed_only_parallel(&mut self.rank0_emb_buf[..m * h], &self.embed_host, h, vmax, token_ids);
            let t_gpu = Instant::now();
            let (eng_bufs, w0, w1) = self.runner.exec_step_split_engram(
                slot_ids, positions, self.rank0_emb_buf.as_ptr(), self.use_cuda_graph,
                HeadMode::AllRowsArgmax, Some(&mut global_ids), None,
                || eng.recv_split_layer(),
            ).context("Rank 0 TP4 fused verify split argmax failed")?;
            let gpu_ms = t_gpu.elapsed().as_secs_f64() * 1000.0;
            self.recycle_engram(eng_bufs);
            return Ok((global_ids, w0 + w1, gpu_ms));
        }
        if let Some((sl, bp, ka, kb, m16, b16)) = tree_spec {
            self.runner.exec_set_tree_spec(true, sl, bp, ka, kb, m16, b16)?;
        }
        for &(sl, bp, cnt) in snap_items {
            self.runner.exec_snapshot_kv(sl, bp, cnt)?;
        }
        let (embed_bf16, engram_full, use_engram, engram_ms) = self.prepare_inputs(token_ids, ctx4_batch);
        let t_gpu = Instant::now();
        self.runner.exec_step(
            slot_ids, positions, &embed_bf16, &engram_full, use_engram, self.use_cuda_graph,
            HeadMode::AllRowsArgmax, -1, 0, None, Some(&mut global_ids),
        ).context("Rank 0 TP4 fused verify argmax exec_step failed")?;
        self.recycle_engram(engram_full);
        Ok((global_ids, engram_ms, t_gpu.elapsed().as_secs_f64() * 1000.0))
    }

    /// Fused 1-RPC speculative verify (`set_tree_spec` + `snapshot_kv_batch` + `forward_all_rows_top64`).
    pub fn verify_spec_step_top64(
        &mut self,
        tree_spec: Option<(i32, i32, i32, i32, &[u32; 16], &[i32; 16])>,
        snap_items: &[(i32, i32, i32)],
        slot_ids: &[i32],
        token_ids: &[i32],
        positions: &[i32],
        ctx4_batch: &[[i32; 4]],
    ) -> Result<(Vec<Vec<(i32, f32)>>, f64, f64)> {
        if !self.use_local_token_rpc {
            if let Some((sl, bp, ka, kb, m16, b16)) = tree_spec {
                self.set_tree_spec(true, sl, bp, ka, kb, m16, b16);
            }
            self.snapshot_kv_batch(snap_items.to_vec());
            return self.forward_all_rows_top64(slot_ids, token_ids, positions, ctx4_batch);
        }
        let m = token_ids.len();
        self.last_yoco_tail_offset = 0;
        let use_engram_cfg = self.engram.is_some();
        static SPLIT_DEC_ENGRAM: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let use_split_dec = use_engram_cfg
            && m <= 192
            && *SPLIT_DEC_ENGRAM.get_or_init(|| {
                std::env::var("NAIZI_SPLIT_DECODE_ENGRAM").map(|v| v != "0").unwrap_or(true)
            });
        encode_rpc_verify_spec_step(
            &mut self.rpc_tx_buf,
            tree_spec,
            snap_items,
            slot_ids,
            positions,
            token_ids,
            ctx4_batch,
            use_engram_cfg,
            self.use_cuda_graph,
            HeadMode::AllRowsTop64,
            use_split_dec,
        );
        self.workers.broadcast_raw(&self.rpc_tx_buf).context("TP4 fused verify top64 RPC broadcast failed")?;
        let use_rdma_top64 = self.parallel_mode == ParallelMode::Tp4 && self.runner.rdma.is_some();
        let mut r0_pairs = vec![ValIdPair::default(); if use_rdma_top64 { 4 * m * 64 } else { m * 64 }];
        let (engram_ms, gpu_ms) = if use_split_dec {
            let h = self.cfg.text_config.hidden_size;
            let vmax = (self.cfg.text_config.vocab_size - 1) as i32;
            let eng = self.engram.as_mut().context("engram worker missing")?;
            eng.start_split_l1_l14(ctx4_batch.to_vec());
            if let Some((sl, bp, ka, kb, m16, b16)) = tree_spec {
                self.runner.exec_set_tree_spec(true, sl, bp, ka, kb, m16, b16)?;
            }
            for &(sl, bp, cnt) in snap_items {
                self.runner.exec_snapshot_kv(sl, bp, cnt)?;
            }
            if self.rank0_emb_buf.len() < m * h {
                self.rank0_emb_buf.resize(m * h, 0);
            }
            Self::stage_embed_only_parallel(&mut self.rank0_emb_buf[..m * h], &self.embed_host, h, vmax, token_ids);
            let t_gpu = Instant::now();
            let (eng_bufs, w0, w1) = self.runner.exec_step_split_engram(
                slot_ids, positions, self.rank0_emb_buf.as_ptr(), self.use_cuda_graph,
                HeadMode::AllRowsTop64, None, Some(&mut r0_pairs),
                || eng.recv_split_layer(),
            ).context("Rank 0 TP4 fused verify split top64 failed")?;
            let g_ms = t_gpu.elapsed().as_secs_f64() * 1000.0;
            self.recycle_engram(eng_bufs);
            (w0 + w1, g_ms)
        } else {
            if let Some((sl, bp, ka, kb, m16, b16)) = tree_spec {
                self.runner.exec_set_tree_spec(true, sl, bp, ka, kb, m16, b16)?;
            }
            for &(sl, bp, cnt) in snap_items {
                self.runner.exec_snapshot_kv(sl, bp, cnt)?;
            }
            let (embed_bf16, engram_full, use_engram, ems) = self.prepare_inputs(token_ids, ctx4_batch);
            let t_gpu = Instant::now();
            self.runner.exec_step_top64(
                slot_ids, positions, &embed_bf16, &engram_full, use_engram, self.use_cuda_graph,
                &mut r0_pairs,
            ).context("Rank 0 TP4 fused verify exec_step_top64 failed")?;
            let g_ms = t_gpu.elapsed().as_secs_f64() * 1000.0;
            self.recycle_engram(engram_full);
            (ems, g_ms)
        };
        if use_rdma_top64 {
            let merged: Vec<Vec<(i32, f32)>> = (0..m)
                .map(|r| {
                    let mut row = Vec::with_capacity(256);
                    for rank in 0..4usize {
                        let base = (rank * m + r) * 64;
                        for p in &r0_pairs[base..base + 64] {
                            row.push((p.id, p.val));
                        }
                    }
                    row
                })
                .collect();
            return Ok((merged, engram_ms, gpu_ms));
        }
        let n_workers = self.workers.len();
        let mut merged: Vec<Vec<(i32, f32)>> = (0..m)
            .map(|r| {
                let mut row = Vec::with_capacity((1 + n_workers) * 64);
                for p in &r0_pairs[r * 64..(r + 1) * 64] {
                    row.push((p.id, p.val));
                }
                row
            })
            .collect();
        let mut rx_pairs = vec![ValIdPair::default(); m * 64];
        for s in self.workers.iter_mut() {
            // SAFETY: `ValIdPair` is `#[repr(C)]` POD.
            let raw = unsafe {
                std::slice::from_raw_parts_mut(
                    rx_pairs.as_mut_ptr() as *mut u8,
                    rx_pairs.len() * std::mem::size_of::<ValIdPair>(),
                )
            };
            s.read_exact(raw).context("TP4 worker fused verify top64 recv failed")?;
            for r in 0..m {
                for p in &rx_pairs[r * 64..(r + 1) * 64] {
                    merged[r].push((p.id, p.val));
                }
            }
        }
        Ok((merged, engram_ms, gpu_ms))
    }

    pub fn forward_all_rows_top64(
        &mut self,
        slot_ids: &[i32],
        token_ids: &[i32],
        positions: &[i32],
        ctx4_batch: &[[i32; 4]],
    ) -> Result<(Vec<Vec<(i32, f32)>>, f64, f64)> {
        let m = token_ids.len();
        self.last_yoco_tail_offset = 0;
        if self.use_local_token_rpc {
            let use_engram_cfg = self.engram.is_some();
            static SPLIT_DEC_ENGRAM: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let use_split_dec = use_engram_cfg
                && m <= 192
                && *SPLIT_DEC_ENGRAM.get_or_init(|| {
                    std::env::var("NAIZI_SPLIT_DECODE_ENGRAM").map(|v| v != "0").unwrap_or(true)
                });
            encode_rpc_step_tokens_split(
                &mut self.rpc_tx_buf,
                slot_ids,
                positions,
                token_ids,
                ctx4_batch,
                use_engram_cfg,
                self.use_cuda_graph,
                HeadMode::AllRowsTop64,
                -1,
                0,
                use_split_dec,
            );
            self.workers.broadcast_raw(&self.rpc_tx_buf).context("TP4 top64 RPC broadcast failed")?;
            let use_rdma_top64 = self.parallel_mode == ParallelMode::Tp4 && self.runner.rdma.is_some();
            let mut r0_pairs = vec![ValIdPair::default(); if use_rdma_top64 { 4 * m * 64 } else { m * 64 }];
            let (engram_ms, gpu_ms) = if use_split_dec {
                let h = self.cfg.text_config.hidden_size;
                let vmax = (self.cfg.text_config.vocab_size - 1) as i32;
                let eng = self.engram.as_mut().context("engram worker missing")?;
                eng.start_split_l1_l14(ctx4_batch.to_vec());
                if self.rank0_emb_buf.len() < m * h {
                    self.rank0_emb_buf.resize(m * h, 0);
                }
                Self::stage_embed_only_parallel(&mut self.rank0_emb_buf[..m * h], &self.embed_host, h, vmax, token_ids);
                let t_gpu = Instant::now();
                let (eng_bufs, w0, w1) = self.runner.exec_step_split_engram(
                    slot_ids, positions, self.rank0_emb_buf.as_ptr(), self.use_cuda_graph,
                    HeadMode::AllRowsTop64, None, Some(&mut r0_pairs),
                    || eng.recv_split_layer(),
                ).context("Rank 0 TP4 split top64 failed")?;
                let g_ms = t_gpu.elapsed().as_secs_f64() * 1000.0;
                self.recycle_engram(eng_bufs);
                (w0 + w1, g_ms)
            } else {
                let (embed_bf16, engram_full, use_engram, ems) = self.prepare_inputs(token_ids, ctx4_batch);
                let t_gpu = Instant::now();
                self.runner.exec_step_top64(
                    slot_ids, positions, &embed_bf16, &engram_full, use_engram, self.use_cuda_graph,
                    &mut r0_pairs,
                ).context("Rank 0 TP4 exec_step_top64 failed")?;
                let g_ms = t_gpu.elapsed().as_secs_f64() * 1000.0;
                self.recycle_engram(engram_full);
                (ems, g_ms)
            };
            if use_rdma_top64 {
                let merged: Vec<Vec<(i32, f32)>> = (0..m)
                    .map(|r| {
                        let mut row = Vec::with_capacity(256);
                        for rank in 0..4usize {
                            let base = (rank * m + r) * 64;
                            for p in &r0_pairs[base..base + 64] {
                                row.push((p.id, p.val));
                            }
                        }
                        row
                    })
                    .collect();
                return Ok((merged, engram_ms, gpu_ms));
            }
            let n_workers = self.workers.len();
            let mut merged: Vec<Vec<(i32, f32)>> = (0..m)
                .map(|r| {
                    let mut row = Vec::with_capacity((1 + n_workers) * 64);
                    for p in &r0_pairs[r * 64..(r + 1) * 64] {
                        row.push((p.id, p.val));
                    }
                    row
                })
                .collect();
            let mut rx_pairs = vec![ValIdPair::default(); m * 64];
            for s in self.workers.iter_mut() {
                // SAFETY: `ValIdPair` is `#[repr(C)]` POD.
                let raw = unsafe {
                    std::slice::from_raw_parts_mut(
                        rx_pairs.as_mut_ptr() as *mut u8,
                        rx_pairs.len() * std::mem::size_of::<ValIdPair>(),
                    )
                };
                s.read_exact(raw).context("TP4 worker top64 recv failed")?;
                for r in 0..m {
                    for p in &rx_pairs[r * 64..(r + 1) * 64] {
                        merged[r].push((p.id, p.val));
                    }
                }
            }
            return Ok((merged, engram_ms, gpu_ms));
        }
        let (embed_bf16, engram_full, use_engram, engram_ms) = self.prepare_inputs(token_ids, ctx4_batch);
        let t_gpu = Instant::now();
        if self.parallel_mode == ParallelMode::Pp2 {
            let pipe_ptr = self.pp2_pipe.as_ref().context("pp2_pipe missing")?.staging_ptr();
            let xfer_bytes = self
                .runner
                .exec_pp2_stage0(slot_ids, positions, &embed_bf16, &engram_full, use_engram, self.use_cuda_graph, pipe_ptr)
                .context("PP2 Stage 0 top64 failed")?;
            self.pp2_pipe.as_ref().context("pp2_pipe missing")?.write_to_remote(0, 0, xfer_bytes).context("PP2 RDMA write failed")?;
            let s = self.workers.primary_mut().context("PP2 Stage 1 worker RPC missing")?;
            send_rpc_pp2_stage1(s, &mut self.rpc_tx_buf, 0, slot_ids, positions, self.use_cuda_graph, HeadMode::AllRowsTop64)
                .context("PP2 Stage 1 top64 RPC failed")?;
            let _ = read_u8(s).context("PP2 Stage 1 ACK failed")?;
            let mut pairs = vec![ValIdPair::default(); m * 64];
            // SAFETY: Source/destination pointers are valid, non-overlapping, aligned POD buffers within allocated bounds.
            let raw = unsafe { std::slice::from_raw_parts_mut(pairs.as_mut_ptr() as *mut u8, pairs.len() * std::mem::size_of::<ValIdPair>()) };
            s.read_exact(raw).context("PP2 Stage 1 top64 recv failed")?;
            self.last_pp2_mb_offset = 0;
            let rows = (0..m).map(|r| pairs[r * 64..(r + 1) * 64].iter().map(|p| (p.id, p.val)).collect()).collect();
            return Ok((rows, engram_ms, t_gpu.elapsed().as_secs_f64() * 1000.0));
        }
        if let Some(s) = self.workers.primary_mut() {
            send_rpc_step(
                s, &mut self.rpc_tx_buf, slot_ids, positions, &embed_bf16, &engram_full,
                use_engram, self.use_cuda_graph, HeadMode::AllRowsTop64, -1, 0,
            ).context("Rank 0 top64 RPC send failed")?;
        }
        let mut r0_pairs = vec![ValIdPair::default(); m * 64];
        self.runner.exec_step_top64(
            slot_ids, positions, &embed_bf16, &engram_full, use_engram, self.use_cuda_graph,
            &mut r0_pairs,
        ).context("Rank 0 exec_step_top64 failed")?;
        let mut r1_pairs = vec![ValIdPair::default(); m * 64];
        if let Some(s) = self.workers.primary_mut() {
            // SAFETY: Source/destination pointers are valid, non-overlapping, aligned POD buffers within allocated bounds.
            let raw = unsafe { std::slice::from_raw_parts_mut(r1_pairs.as_mut_ptr() as *mut u8, r1_pairs.len() * std::mem::size_of::<ValIdPair>()) };
            s.read_exact(raw).context("Rank 1 top64 recv failed")?;
        }
        let mut merged: Vec<Vec<(i32, f32)>> = Vec::with_capacity(m);
        for r in 0..m {
            let mut row = Vec::with_capacity(128);
            for p in &r0_pairs[r * 64..(r + 1) * 64] {
                row.push((p.id, p.val));
            }
            if !self.workers.is_empty() {
                for p in &r1_pairs[r * 64..(r + 1) * 64] {
                    row.push((p.id, p.val));
                }
            }
            merged.push(row);
        }
        Ok((merged, engram_ms, t_gpu.elapsed().as_secs_f64() * 1000.0))
    }

    pub fn forward_all_rows_argmax(
        &mut self,
        slot_ids: &[i32],
        token_ids: &[i32],
        positions: &[i32],
        ctx4_batch: &[[i32; 4]],
    ) -> Result<(Vec<i32>, f64, f64)> {
        let m = token_ids.len();
        self.last_yoco_tail_offset = 0;
        if self.use_local_token_rpc {
            let use_engram_cfg = self.engram.is_some();
            static SPLIT_DEC_ENGRAM: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let use_split_dec = use_engram_cfg
                && m <= 192
                && *SPLIT_DEC_ENGRAM.get_or_init(|| {
                    std::env::var("NAIZI_SPLIT_DECODE_ENGRAM").map(|v| v != "0").unwrap_or(true)
                });
            encode_rpc_step_tokens_split(
                &mut self.rpc_tx_buf,
                slot_ids,
                positions,
                token_ids,
                ctx4_batch,
                use_engram_cfg,
                self.use_cuda_graph,
                HeadMode::AllRowsArgmax,
                -1,
                0,
                use_split_dec,
            );
            self.workers.broadcast_raw(&self.rpc_tx_buf).context("TP4 argmax RPC broadcast failed")?;
            let mut global_ids = vec![0i32; m];
            if use_split_dec {
                let h = self.cfg.text_config.hidden_size;
                let vmax = (self.cfg.text_config.vocab_size - 1) as i32;
                let eng = self.engram.as_mut().context("engram worker missing")?;
                eng.start_split_l1_l14(ctx4_batch.to_vec());
                if self.rank0_emb_buf.len() < m * h {
                    self.rank0_emb_buf.resize(m * h, 0);
                }
                Self::stage_embed_only_parallel(&mut self.rank0_emb_buf[..m * h], &self.embed_host, h, vmax, token_ids);
                let t_gpu = Instant::now();
                let (eng_bufs, w0, w1) = self.runner.exec_step_split_engram(
                    slot_ids, positions, self.rank0_emb_buf.as_ptr(), self.use_cuda_graph,
                    HeadMode::AllRowsArgmax, Some(&mut global_ids), None,
                    || eng.recv_split_layer(),
                ).context("Rank 0 TP4 split argmax failed")?;
                let gpu_ms = t_gpu.elapsed().as_secs_f64() * 1000.0;
                self.recycle_engram(eng_bufs);
                return Ok((global_ids, w0 + w1, gpu_ms));
            }
            let (embed_bf16, engram_full, use_engram, engram_ms) = self.prepare_inputs(token_ids, ctx4_batch);
            let t_gpu = Instant::now();
            self.runner.exec_step(
                slot_ids, positions, &embed_bf16, &engram_full, use_engram, self.use_cuda_graph,
                HeadMode::AllRowsArgmax, -1, 0, None, Some(&mut global_ids),
            ).context("Rank 0 TP4 argmax exec_step failed")?;
            self.recycle_engram(engram_full);
            return Ok((global_ids, engram_ms, t_gpu.elapsed().as_secs_f64() * 1000.0));
        }
        let (embed_bf16, engram_full, use_engram, engram_ms) = self.prepare_inputs(token_ids, ctx4_batch);
        let t_gpu = Instant::now();
        if self.parallel_mode == ParallelMode::Pp2 {
            let pipe_ptr = self.pp2_pipe.as_ref().context("pp2_pipe missing")?.staging_ptr();
            let xfer_bytes = self
                .runner
                .exec_pp2_stage0(slot_ids, positions, &embed_bf16, &engram_full, use_engram, self.use_cuda_graph, pipe_ptr)
                .context("PP2 Stage 0 argmax failed")?;
            self.pp2_pipe.as_ref().context("pp2_pipe missing")?.write_to_remote(0, 0, xfer_bytes).context("PP2 RDMA write failed")?;
            let s = self.workers.primary_mut().context("PP2 Stage 1 worker RPC missing")?;
            send_rpc_pp2_stage1(s, &mut self.rpc_tx_buf, 0, slot_ids, positions, self.use_cuda_graph, HeadMode::AllRowsArgmax)
                .context("PP2 Stage 1 RPC failed")?;
            let _ = read_u8(s).context("PP2 Stage 1 ACK failed")?;
            let mut global_ids = vec![0i32; m];
            read_i32_slice_exact(s, &mut global_ids).context("PP2 Stage 1 argmax recv failed")?;
            self.last_pp2_mb_offset = 0;
            return Ok((global_ids, engram_ms, t_gpu.elapsed().as_secs_f64() * 1000.0));
        }
        if let Some(s) = self.workers.primary_mut() {
            send_rpc_step(
                s, &mut self.rpc_tx_buf, slot_ids, positions, &embed_bf16, &engram_full,
                use_engram, self.use_cuda_graph, HeadMode::AllRowsArgmax, -1, 0,
            ).context("Rank 0 RPC send failed")?;
        }
        let mut global_ids = vec![0i32; m];
        self.runner.exec_step(
            slot_ids, positions, &embed_bf16, &engram_full, use_engram, self.use_cuda_graph,
            HeadMode::AllRowsArgmax, -1, 0, None, Some(&mut global_ids),
        ).context("Rank 0 exec_step failed")?;
        Ok((global_ids, engram_ms, t_gpu.elapsed().as_secs_f64() * 1000.0))
    }

    pub fn seed_dspark_from_last_batch(&mut self, slot_id: i32, start_row: usize, positions: &[i32]) {
        if !self.has_dspark || positions.is_empty() {
            return;
        }
        let slot_ids = vec![slot_id; positions.len()];
        if self.parallel_mode == ParallelMode::Pp2 {
            let adj_start = start_row.saturating_sub(self.last_pp2_mb_offset);
            if let Some(s) = self.workers.primary_mut() {
                let _ = send_rpc_seed_dspark(s, &mut self.rpc_tx_buf, &slot_ids, positions, adj_start);
            }
            return;
        }
        let adj_start = start_row.saturating_sub(self.last_yoco_tail_offset);
        for s in self.workers.iter_mut() {
            let _ = send_rpc_seed_dspark(s, &mut self.rpc_tx_buf, &slot_ids, positions, adj_start);
        }
        let _ = self.runner.exec_seed_dspark(&slot_ids, positions, adj_start);
    }

    pub fn draft_dspark_block(&mut self, slot_id: i32, last_tok: i32, anchor_pos: i32) -> Result<(Vec<i32>, f64)> {
        let tc = &self.cfg.text_config;
        let blk = tc.dspark_block_size;
        let k = blk;
        let h = tc.hidden_size;
        let noise_tok = tc.dspark_noise_token_id;
        let swa = tc.sliding_window as i32;

        let win_count = (anchor_pos + 1).min(swa);
        let win_start = if anchor_pos + 1 <= swa { 0 } else { (anchor_pos + 1) & (swa - 1) };

        let mut draft_positions = Vec::with_capacity(blk);
        let mut embed_bf16 = vec![0u16; blk * h];
        for j in 0..blk {
            draft_positions.push(anchor_pos + 1 + j as i32);
            let tid = if j == 0 { last_tok } else { noise_tok };
            let t = tid.clamp(0, (tc.vocab_size - 1) as i32) as usize;
            embed_bf16[j * h..(j + 1) * h].copy_from_slice(&self.embed_host[t * h..(t + 1) * h]);
        }

        let t0 = Instant::now();
        if self.parallel_mode == ParallelMode::Pp2 {
            let s = self.workers.primary_mut().context("rank1_rpc missing")?;
            send_rpc_pp2_draft_dspark(
                s, &mut self.rpc_tx_buf, &[slot_id], &[win_start], &[win_count],
                &draft_positions, &[last_tok], &embed_bf16, blk as i32, k as i32, self.use_cuda_graph,
            ).context("PP2 DraftDspark RPC failed")?;
            let mut out_draft = vec![0i32; k];
            read_i32_slice_exact(s, &mut out_draft).context("PP2 DraftDspark recv failed")?;
            return Ok((out_draft, t0.elapsed().as_secs_f64() * 1000.0));
        }
        let sp_g = [DsparkSampleParams::greedy()];
        if self.use_local_token_rpc {
            encode_rpc_draft_dspark_local(
                &mut self.rpc_tx_buf, &[slot_id], &[win_start], &[win_count],
                &draft_positions, &[last_tok], blk as i32, k as i32, 0, self.use_cuda_graph, &sp_g,
            );
            self.workers.broadcast_raw(&self.rpc_tx_buf).context("TP4 DraftDspark broadcast failed")?;
        } else {
            for s in self.workers.iter_mut() {
                send_rpc_draft_dspark(
                    s, &mut self.rpc_tx_buf, &[slot_id], &[win_start], &[win_count],
                    &draft_positions, &[last_tok], &embed_bf16, blk as i32, k as i32, 0, self.use_cuda_graph, &sp_g,
                ).context("Rank 0 DraftDspark RPC failed")?;
            }
        }
        let mut out_draft = vec![0i32; k];
        self.runner.exec_draft_dspark(
            &[slot_id], &[win_start], &[win_count], &draft_positions, &[last_tok],
            &embed_bf16, blk as i32, k as i32, 0, self.use_cuda_graph, &sp_g, Some(&mut out_draft), None, None,
        ).context("Rank 0 exec_draft_dspark failed")?;
        Ok((out_draft, t0.elapsed().as_secs_f64() * 1000.0))
    }

    pub fn draft_dspark_batch(&mut self, items: &[(i32, i32, i32)]) -> Result<(Vec<i32>, Vec<f32>, f64)> {
        let blk = self.cfg.text_config.dspark_block_size;
        self.draft_dspark_batch_k(items, blk)
    }

    ///100% Lossless 2-Level Adaptive Tree-DSpark (`B==1, TP2`) with Exact Top-32 Nucleus Coupled Gumbel-Max!
    ///Single-pass FP4 Markov drafts Branch A `[a0..a(k-1)]` (K=3..8!), Branch B `[b0..b2]`, Branch C `[c1..c2]`, AND Branch D `[d0]`.
    ///Returns `(drafts[16], confs[16], top32, ms)`:
    ///- `drafts`: `[a0..a4, b0, b1, b2, c1, c2, d0, a5, a6, a7, _, _]`
    ///- `confs`:  `[ca0..ca4, gap_b0, cb1, cb2, gap_c1, cc2, gap_d0, ca5, ca6, ca7, _, _]`
    pub fn draft_dspark_tree(
        &mut self,
        slot_id: i32,
        last_tok: i32,
        anchor_pos: i32,
        k_tree: usize,
        sample_params: DsparkSampleParams,
    ) -> Result<([i32; 16], [f32; 16], Vec<ValIdPair>, f64)> {
        let tc = &self.cfg.text_config;
        let k_use_u = k_tree.clamp(3, 8);
        let blk = k_use_u.max(tc.dspark_block_size);
        let k_use = k_use_u as i32;
        let h = tc.hidden_size;
        let noise_tok = tc.dspark_noise_token_id;
        let swa = tc.sliding_window as i32;

        let wc = (anchor_pos + 1).min(swa);
        let ws = if anchor_pos + 1 <= swa { 0 } else { (anchor_pos + 1) & (swa - 1) };
        let slot_ids = [slot_id];
        let win_start = [ws];
        let win_count = [wc];
        let prev_toks = [last_tok];
        let mut draft_positions = Vec::with_capacity(blk);
        let mut embed_bf16 = vec![0u16; blk * h];
        for j in 0..blk {
            draft_positions.push(anchor_pos + 1 + j as i32);
            let tid = if j == 0 { last_tok } else { noise_tok };
            let t = tid.clamp(0, (tc.vocab_size - 1) as i32) as usize;
            embed_bf16[j * h..(j + 1) * h].copy_from_slice(&self.embed_host[t * h..(t + 1) * h]);
        }

        let sp_arr = [sample_params];
        let need_top32 = sample_params.inv_temp > 0.0 && sample_params.emc_mode != 0;
        let t0 = Instant::now();
        if self.use_local_token_rpc {
            encode_rpc_draft_dspark_local(
                &mut self.rpc_tx_buf, &slot_ids, &win_start, &win_count,
                &draft_positions, &prev_toks, blk as i32, k_use, 2, self.use_cuda_graph, &sp_arr,
            );
            self.workers.broadcast_raw(&self.rpc_tx_buf).context("TP4 DraftDsparkTree broadcast failed")?;
        } else {
            for s in self.workers.iter_mut() {
                send_rpc_draft_dspark(
                    s, &mut self.rpc_tx_buf, &slot_ids, &win_start, &win_count,
                    &draft_positions, &prev_toks, &embed_bf16, blk as i32, k_use, 2, self.use_cuda_graph, &sp_arr,
                ).context("Rank 0 DraftDsparkTree RPC failed")?;
            }
        }
        let mut out_draft = [0i32; 16];
        let mut out_conf = [1.0f32; 16];
        let mut out_top32 = if need_top32 { vec![ValIdPair::default(); 11 * 32] } else { Vec::new() };
        self.runner.exec_draft_dspark(
            &slot_ids, &win_start, &win_count, &draft_positions, &prev_toks,
            &embed_bf16, blk as i32, k_use, 2, self.use_cuda_graph, &sp_arr,
            Some(&mut out_draft), Some(&mut out_conf),
            if need_top32 { Some(&mut out_top32) } else { None },
        ).context("Rank 0 exec_draft_dspark tree failed")?;
        Ok((out_draft, out_conf, out_top32, t0.elapsed().as_secs_f64() * 1000.0))
    }

    pub fn set_tree_spec(
        &mut self,
        active: bool,
        slot_id: i32,
        base_pos: i32,
        k_a: i32,
        k_b: i32,
        mask_16: &[u32; 16],
        b_idx_16: &[i32; 16],
    ) {
        encode_rpc_set_tree_spec(&mut self.rpc_tx_buf, active, slot_id, base_pos, k_a, k_b, mask_16, b_idx_16);
        let _ = self.workers.broadcast_raw(&self.rpc_tx_buf);
        let _ = self.runner.exec_set_tree_spec(active, slot_id, base_pos, k_a, k_b, mask_16, b_idx_16);
    }

    pub fn commit_tree_b_kv(&mut self, slot_id: i32, base_pos: i32, b_offset: i32, k_b_acc: i32, new_len: i32) {
        if k_b_acc <= 0 {
            return;
        }
        for s in self.workers.iter_mut() {
            let _ = send_rpc_commit_tree_b(s, &mut self.rpc_tx_buf, slot_id, base_pos, b_offset, k_b_acc, new_len);
        }
        let _ = self.runner.exec_commit_tree_b(slot_id, base_pos, b_offset, k_b_acc, new_len);
    }

    /// Fused 1-RPC post-speculative commit: executes KV rollback + optional Branch B/C KV commit + DSpark seeding
    /// + optional tree-spec deactivation in ONE TCP broadcast (eliminates up to 4 TCP syscalls per decode step!).
    pub fn post_spec_commit(
        &mut self,
        rb_items: &[(i32, i32, i32, i32)],
        alt_commit: Option<(i32, i32, i32, i32, i32)>,
        seed_sids: &[i32],
        seed_poss: &[i32],
        seed_rows: &[i32],
        clear_tree_spec: bool,
    ) {
        let do_seed = self.has_dspark && !seed_sids.is_empty();
        if rb_items.is_empty() && alt_commit.is_none() && !do_seed && !clear_tree_spec {
            return;
        }
        if self.parallel_mode == ParallelMode::Pp2 {
            for &(sl, bp, nl, rc) in rb_items {
                self.rollback_kv(sl, bp, nl, rc);
            }
            if let Some((sl, bp, boff, kb, nl)) = alt_commit {
                self.commit_tree_b_kv(sl, bp, boff, kb, nl);
            }
            if do_seed {
                self.seed_dspark_explicit_rows(seed_sids, seed_poss, seed_rows);
            }
            if clear_tree_spec {
                self.set_tree_spec(false, 0, 0, 0, 0, &[0xFFFFFFFFu32; 16], &[-1i32; 16]);
            }
            return;
        }
        let s_sids = if do_seed { seed_sids } else { &[] };
        let s_poss = if do_seed { seed_poss } else { &[] };
        let s_rows = if do_seed { seed_rows } else { &[] };
        encode_rpc_post_spec_commit(
            &mut self.rpc_tx_buf,
            rb_items,
            alt_commit,
            s_sids,
            s_poss,
            s_rows,
            clear_tree_spec,
        );
        if let Err(e) = self.workers.broadcast_raw(&self.rpc_tx_buf) {
            self.watchdog.inspect_and_trip_if_fatal(&format!("post_spec_commit broadcast failed: {}", e));
        }
        for &(sl, bp, nl, rc) in rb_items {
            if let Err(e) = self.runner.exec_rollback_kv(sl, bp, nl, rc) {
                self.watchdog.inspect_and_trip_if_fatal(&format!("post_spec_commit rollback_kv failed: {}", e));
            }
        }
        if let Some((sl, bp, boff, kb, nl)) = alt_commit {
            if let Err(e) = self.runner.exec_commit_tree_b(sl, bp, boff, kb, nl) {
                self.watchdog.inspect_and_trip_if_fatal(&format!("post_spec_commit commit_tree_b failed: {}", e));
            }
        }
        if do_seed {
            if let Err(e) = self.runner.exec_seed_dspark_rows(s_sids, s_poss, s_rows) {
                self.watchdog.inspect_and_trip_if_fatal(&format!("post_spec_commit seed_dspark_rows failed: {}", e));
            }
        }
        if clear_tree_spec {
            if let Err(e) = self.runner.exec_set_tree_spec(false, 0, 0, 0, 0, &[0xFFFFFFFFu32; 16], &[-1i32; 16]) {
                self.watchdog.inspect_and_trip_if_fatal(&format!("post_spec_commit clear_tree_spec failed: {}", e));
            }
        }
    }

    pub fn seed_dspark_explicit_rows(&mut self, sids: &[i32], poss: &[i32], rows: &[i32]) {
        if sids.is_empty() || !self.has_dspark {
            return;
        }
        for s in self.workers.iter_mut() {
            if let Err(e) = send_rpc_seed_dspark_batch(s, &mut self.rpc_tx_buf, sids, poss, rows) {
                self.watchdog.inspect_and_trip_if_fatal(&format!("seed_dspark_explicit_rows rpc failed: {}", e));
            }
        }
        if let Err(e) = self.runner.exec_seed_dspark_rows(sids, poss, rows) {
            self.watchdog.inspect_and_trip_if_fatal(&format!("seed_dspark_explicit_rows exec failed: {}", e));
        }
    }

    ///Adaptive Narrow DSpark (blk=5 bidirectional body, k=1..5 Markov steps!)
    ///For B==1..16 low-acceptance regimes (e.g. Prose), k=3 cuts Markov DRAM + RDMA by 40%!
    pub fn draft_dspark_batch_k(&mut self, items: &[(i32, i32, i32)], k_steps: usize) -> Result<(Vec<i32>, Vec<f32>, f64)> {
        let sp = vec![DsparkSampleParams::greedy(); items.len()];
        let (d, c, _, ms) = self.draft_dspark_batch_k_sampled(items, k_steps, &sp)?;
        Ok((d, c, ms))
    }

    pub fn draft_dspark_batch_k_sampled(
        &mut self,
        items: &[(i32, i32, i32)],
        k_steps: usize,
        sample_params: &[DsparkSampleParams],
    ) -> Result<(Vec<i32>, Vec<f32>, Vec<ValIdPair>, f64)> {
        let tc = &self.cfg.text_config;
        let b = items.len();
        // Keep at least the trained bidirectional diffusion block size (blk>=5), and allow single-pass K=6..8!
        let k = k_steps.clamp(1, 8);
        let blk = k.max(tc.dspark_block_size);
        let h = tc.hidden_size;
        let noise_tok = tc.dspark_noise_token_id;
        let swa = tc.sliding_window as i32;

        let mut slot_ids = Vec::with_capacity(b);
        let mut win_start = Vec::with_capacity(b);
        let mut win_count = Vec::with_capacity(b);
        let mut prev_toks = Vec::with_capacity(b);
        let mut draft_positions = Vec::with_capacity(b * blk);
        let mut embed_bf16 = vec![0u16; b * blk * h];

        for (bi, &(sl, last_tok, anchor_pos)) in items.iter().enumerate() {
            slot_ids.push(sl);
            let wc = (anchor_pos + 1).min(swa);
            let ws = if anchor_pos + 1 <= swa { 0 } else { (anchor_pos + 1) & (swa - 1) };
            win_count.push(wc);
            win_start.push(ws);
            prev_toks.push(last_tok);
            for j in 0..blk {
                draft_positions.push(anchor_pos + 1 + j as i32);
                let tid = if j == 0 { last_tok } else { noise_tok };
                let t = tid.clamp(0, (tc.vocab_size - 1) as i32) as usize;
                let dst_row = bi * blk + j;
                embed_bf16[dst_row * h..(dst_row + 1) * h].copy_from_slice(&self.embed_host[t * h..(t + 1) * h]);
            }
        }

        let max_top32_b = if self.parallel_mode == ParallelMode::Tp4 { 32 } else { 16 };
        let need_top32 = b <= max_top32_b && sample_params.iter().any(|sp| sp.inv_temp > 0.0 && sp.emc_mode != 0);
        let t0 = Instant::now();
        if self.parallel_mode == ParallelMode::Pp2 {
            let s = self.workers.primary_mut().context("rank1_rpc missing")?;
            send_rpc_pp2_draft_dspark(
                s, &mut self.rpc_tx_buf, &slot_ids, &win_start, &win_count,
                &draft_positions, &prev_toks, &embed_bf16, blk as i32, k as i32, self.use_cuda_graph,
            ).context("PP2 DraftDsparkBatch RPC failed")?;
            let mut out_draft = vec![0i32; b * k];
            read_i32_slice_exact(s, &mut out_draft).context("PP2 DraftDsparkBatch recv failed")?;
            return Ok((out_draft, vec![1.0f32; b * k], Vec::new(), t0.elapsed().as_secs_f64() * 1000.0));
        }
        if self.use_local_token_rpc {
            encode_rpc_draft_dspark_local(
                &mut self.rpc_tx_buf, &slot_ids, &win_start, &win_count,
                &draft_positions, &prev_toks, blk as i32, k as i32, 0, self.use_cuda_graph, sample_params,
            );
            self.workers.broadcast_raw(&self.rpc_tx_buf).context("TP4 DraftDsparkBatch broadcast failed")?;
        } else {
            for s in self.workers.iter_mut() {
                send_rpc_draft_dspark(
                    s, &mut self.rpc_tx_buf, &slot_ids, &win_start, &win_count,
                    &draft_positions, &prev_toks, &embed_bf16, blk as i32, k as i32, 0, self.use_cuda_graph, sample_params,
                ).context("Rank 0 DraftDsparkBatch RPC failed")?;
            }
        }
        let mut out_draft = vec![0i32; b * k];
        let mut out_conf = vec![1.0f32; b * k];
        let mut out_top32 = if need_top32 { vec![ValIdPair::default(); b * k * 32] } else { Vec::new() };
        self.runner.exec_draft_dspark(
            &slot_ids, &win_start, &win_count, &draft_positions, &prev_toks,
            &embed_bf16, blk as i32, k as i32, 0, self.use_cuda_graph, sample_params,
            Some(&mut out_draft), Some(&mut out_conf),
            if need_top32 { Some(&mut out_top32) } else { None },
        ).context("Rank 0 exec_draft_dspark batch failed")?;
        Ok((out_draft, out_conf, out_top32, t0.elapsed().as_secs_f64() * 1000.0))
    }

    ///CHAIN2: Dual-Chain Round-2 DSpark drafting (attends to dspark_win_kv + Round-1 chain1_kv + draft_kv!)
    ///Each item is `(slot_id, round1_last_tok, orig_anchor_pos, chain2_anchor_pos)` where `chain2_anchor_pos == orig_anchor_pos + 5`.
    pub fn draft_dspark_batch_chain2(
        &mut self,
        items: &[(i32, i32, i32, i32)],
        sample_params: &[DsparkSampleParams],
    ) -> Result<(Vec<i32>, Vec<f32>, Vec<ValIdPair>, f64)> {
        self.draft_dspark_batch_chain_round(items, sample_params, 1)
    }

    /// Multi-round D-Spark chain drafting (`chain_mode`: 1 = Round-2 [K=10], 3 = Round-3 [K=15], 4 = Round-4 [K=20]).
    pub fn draft_dspark_batch_chain_round(
        &mut self,
        items: &[(i32, i32, i32, i32)],
        sample_params: &[DsparkSampleParams],
        chain_mode: i32,
    ) -> Result<(Vec<i32>, Vec<f32>, Vec<ValIdPair>, f64)> {
        let tc = &self.cfg.text_config;
        let b = items.len();
        let blk = tc.dspark_block_size;
        let k = blk;
        let h = tc.hidden_size;
        let noise_tok = tc.dspark_noise_token_id;
        let swa = tc.sliding_window as i32;

        let mut slot_ids = Vec::with_capacity(b);
        let mut win_start = Vec::with_capacity(b);
        let mut win_count = Vec::with_capacity(b);
        let mut prev_toks = Vec::with_capacity(b);
        let mut draft_positions = Vec::with_capacity(b * blk);
        let mut embed_bf16 = vec![0u16; b * blk * h];

        for (bi, &(sl, r1_last_tok, orig_anchor_pos, c2_anchor_pos)) in items.iter().enumerate() {
            slot_ids.push(sl);
            let wc = (orig_anchor_pos + 1).min(swa);
            let ws = if orig_anchor_pos + 1 <= swa { 0 } else { (orig_anchor_pos + 1) & (swa - 1) };
            win_count.push(wc);
            win_start.push(ws);
            prev_toks.push(r1_last_tok);
            for j in 0..blk {
                draft_positions.push(c2_anchor_pos + 1 + j as i32);
                let tid = if j == 0 { r1_last_tok } else { noise_tok };
                let t = tid.clamp(0, (tc.vocab_size - 1) as i32) as usize;
                let dst_row = bi * blk + j;
                embed_bf16[dst_row * h..(dst_row + 1) * h].copy_from_slice(&self.embed_host[t * h..(t + 1) * h]);
            }
        }

        let max_top32_b = if self.parallel_mode == ParallelMode::Tp4 { 32 } else { 16 };
        let need_top32 = b <= max_top32_b && sample_params.iter().any(|sp| sp.inv_temp > 0.0 && sp.emc_mode != 0);
        let t0 = Instant::now();
        if self.use_local_token_rpc {
            encode_rpc_draft_dspark_local(
                &mut self.rpc_tx_buf, &slot_ids, &win_start, &win_count,
                &draft_positions, &prev_toks, blk as i32, k as i32, chain_mode, self.use_cuda_graph, sample_params,
            );
            self.workers.broadcast_raw(&self.rpc_tx_buf).context("TP4 DraftDsparkChain broadcast failed")?;
        } else {
            for s in self.workers.iter_mut() {
                send_rpc_draft_dspark(
                    s, &mut self.rpc_tx_buf, &slot_ids, &win_start, &win_count,
                    &draft_positions, &prev_toks, &embed_bf16, blk as i32, k as i32, chain_mode, self.use_cuda_graph, sample_params,
                ).context("Rank 0 DraftDsparkChain RPC failed")?;
            }
        }
        let mut out_draft = vec![0i32; b * k];
        let mut out_conf = vec![1.0f32; b * k];
        let mut out_top32 = if need_top32 { vec![ValIdPair::default(); b * k * 32] } else { Vec::new() };
        self.runner.exec_draft_dspark(
            &slot_ids, &win_start, &win_count, &draft_positions, &prev_toks,
            &embed_bf16, blk as i32, k as i32, chain_mode, self.use_cuda_graph, sample_params,
            Some(&mut out_draft), Some(&mut out_conf),
            if need_top32 { Some(&mut out_top32) } else { None },
        ).context("Rank 0 exec_draft_dspark chain failed")?;
        Ok((out_draft, out_conf, out_top32, t0.elapsed().as_secs_f64() * 1000.0))
    }

    pub fn snapshot_kv_batch(&mut self, items: Vec<(i32, i32, i32)>) {
        if items.is_empty() {
            return;
        }
        if items.len() == 1 {
            let (sl, bp, cnt) = items[0];
            self.snapshot_kv(sl, bp, cnt);
            return;
        }
        encode_rpc_snapshot_kv_batch(&mut self.rpc_tx_buf, &items);
        if let Err(e) = self.workers.broadcast_raw(&self.rpc_tx_buf) {
            self.watchdog.inspect_and_trip_if_fatal(&format!("snapshot_kv_batch rpc failed: {}", e));
        }
        for (sl, base_pos, snap_cnt) in items {
            if let Err(e) = self.runner.exec_snapshot_kv(sl, base_pos, snap_cnt) {
                self.watchdog.inspect_and_trip_if_fatal(&format!("snapshot_kv_batch exec failed: {}", e));
            }
        }
    }

    pub fn generate_greedy(&mut self, prompt_tokens: &[i32], max_new_tokens: usize) -> Result<(Vec<i32>, f64, f64, f64, f64)> {
        self.reset_slot(0);
        let pad = self.cfg.pad_token_id;
        let eos = self.cfg.eos_token_id;
        let mut all_tokens = prompt_tokens.to_vec();
        let prompt_len = all_tokens.len();

        let t_prefill = Instant::now();
        let mut logits = Vec::new();
        let chunk_step = if self.parallel_mode == ParallelMode::Pp2 { 32768 } else { self.max_m };
        let mut pos = 0usize;
        while pos < prompt_len {
            let end = (pos + chunk_step).min(prompt_len);
            let chunk_len = end - pos;
            let slot_ids = vec![0i32; chunk_len];
            let positions: Vec<i32> = (pos..end).map(|p| p as i32).collect();
            let mut ctx4 = Vec::with_capacity(chunk_len);
            for p in pos..end {
                ctx4.push([
                    all_tokens[p],
                    if p >= 1 { all_tokens[p - 1] } else { pad },
                    if p >= 2 { all_tokens[p - 2] } else { pad },
                    if p >= 3 { all_tokens[p - 3] } else { pad },
                ]);
            }
            let need_logits = end >= prompt_len;
            let next_ctx4 = if !need_logits {
                let n_end = (end + chunk_step).min(prompt_len);
                let mut nc = Vec::with_capacity(n_end - end);
                for p in end..n_end {
                    nc.push([
                        all_tokens[p],
                        if p >= 1 { all_tokens[p - 1] } else { pad },
                        if p >= 2 { all_tokens[p - 2] } else { pad },
                        if p >= 3 { all_tokens[p - 3] } else { pad },
                    ]);
                }
                Some(nc)
            } else {
                None
            };
            let (yk, ys) = compute_yoco_chunk_plan(pos, end, prompt_len, 0);
            let (lg_opt, _, _) = self.forward_prefill_chunk_yoco(&slot_ids, &all_tokens[pos..end], &positions, &ctx4, need_logits, next_ctx4, yk, ys)?;
            if let Some(lg) = lg_opt {
                logits = lg;
            }
            pos = end;
        }
        let prefill_tps = prompt_len as f64 / t_prefill.elapsed().as_secs_f64().max(1e-9);

        let mut next_tok = logits.iter().enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i as i32)
            .unwrap_or(0);
        let mut generated = Vec::with_capacity(max_new_tokens);
        generated.push(next_tok);
        all_tokens.push(next_tok);

        let mut decode_steps = 0usize;
        let mut tot_engram_ms = 0.0;
        let mut tot_gpu_ms = 0.0;
        let t_decode = Instant::now();
        while generated.len() < max_new_tokens {
            if next_tok == eos { break; }
            let p = all_tokens.len() - 1;
            let ctx4 = [[
                all_tokens[p],
                if p >= 1 { all_tokens[p - 1] } else { pad },
                if p >= 2 { all_tokens[p - 2] } else { pad },
                if p >= 3 { all_tokens[p - 3] } else { pad },
            ]];
            let (ids_out, e_ms, g_ms) = self.forward_all_rows_argmax(&[0], &[next_tok], &[p as i32], &ctx4)?;
            if decode_steps >= 1 {
                tot_engram_ms += e_ms;
                tot_gpu_ms += g_ms;
            }
            next_tok = ids_out[0];
            generated.push(next_tok);
            all_tokens.push(next_tok);
            decode_steps += 1;
        }
        let steady = decode_steps.saturating_sub(1).max(1) as f64;
        let decode_tps = if decode_steps > 1 {
            steady / ((tot_engram_ms + tot_gpu_ms) / 1000.0).max(1e-9)
        } else {
            decode_steps as f64 / t_decode.elapsed().as_secs_f64().max(1e-9)
        };
        Ok((generated, prefill_tps, decode_tps, tot_engram_ms / steady, tot_gpu_ms / steady))
    }

    pub fn generate_dspark_greedy(&mut self, prompt_tokens: &[i32], max_new_tokens: usize) -> Result<(Vec<i32>, DsparkStats)> {
        if !self.has_dspark {
            anyhow::bail!("DSpark weights not loaded");
        }
        if prompt_tokens.is_empty() {
            anyhow::bail!("prompt_tokens must not be empty");
        }
        self.reset_slot(0);
        let pad = self.cfg.pad_token_id;
        let eos = self.cfg.eos_token_id;
        let swa = self.cfg.text_config.sliding_window;
        let k_spec = self.cfg.text_config.dspark_block_size;

        let mut all_tokens = prompt_tokens.to_vec();
        let prompt_len = all_tokens.len();
        let seed_min_pos = prompt_len.saturating_sub(swa);

        let t_prefill = Instant::now();
        let mut logits = Vec::new();
        let chunk_step = if self.parallel_mode == ParallelMode::Pp2 { 32768 } else { self.max_m };
        let mut pos = 0usize;
        while pos < prompt_len {
            let end = (pos + chunk_step).min(prompt_len);
            let chunk_len = end - pos;
            let slot_ids = vec![0i32; chunk_len];
            let positions: Vec<i32> = (pos..end).map(|p| p as i32).collect();
            let mut ctx4 = Vec::with_capacity(chunk_len);
            for p in pos..end {
                ctx4.push([
                    all_tokens[p],
                    if p >= 1 { all_tokens[p - 1] } else { pad },
                    if p >= 2 { all_tokens[p - 2] } else { pad },
                    if p >= 3 { all_tokens[p - 3] } else { pad },
                ]);
            }
            let need_logits = end >= prompt_len;
            let next_ctx4 = if !need_logits {
                let n_end = (end + chunk_step).min(prompt_len);
                let mut nc = Vec::with_capacity(n_end - end);
                for p in end..n_end {
                    nc.push([
                        all_tokens[p],
                        if p >= 1 { all_tokens[p - 1] } else { pad },
                        if p >= 2 { all_tokens[p - 2] } else { pad },
                        if p >= 3 { all_tokens[p - 3] } else { pad },
                    ]);
                }
                Some(nc)
            } else {
                None
            };
            let (yk, ys) = compute_yoco_chunk_plan(pos, end, prompt_len, 0);
            let (lg_opt, _, _) = self.forward_prefill_chunk_yoco(&slot_ids, &all_tokens[pos..end], &positions, &ctx4, need_logits, next_ctx4, yk, ys)?;
            if let Some(lg) = lg_opt {
                logits = lg;
            }
            if end > seed_min_pos {
                let s_pos = pos.max(seed_min_pos);
                let seed_positions: Vec<i32> = (s_pos..end).map(|p| p as i32).collect();
                self.seed_dspark_from_last_batch(0, s_pos - pos, &seed_positions);
            }
            pos = end;
        }
        let prefill_tps = prompt_len as f64 / t_prefill.elapsed().as_secs_f64().max(1e-9);

        let mut root_tok = logits.iter().enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i as i32)
            .unwrap_or(0);
        let mut generated = Vec::with_capacity(max_new_tokens);
        generated.push(root_tok);
        all_tokens.push(root_tok);
        let mut apos = (prompt_len - 1) as i32;

        let (mut steps, mut steady_steps, mut steady_acc, mut tot_acc) = (0usize, 0usize, 0usize, 0usize);
        let (mut tot_draft_ms, mut tot_ver_ms, mut tot_eng_ms, mut steady_wall_s) = (0.0, 0.0, 0.0, 0.0);

        while generated.len() < max_new_tokens {
            if root_tok == eos { break; }
            let t_step = Instant::now();
            let (draft_toks, draft_ms) = self.draft_dspark_block(0, root_tok, apos)?;

            let base_pos = apos + 1;
            let m_ver = k_spec + 1;
            self.snapshot_kv(0, base_pos, m_ver as i32);

            let mut v_toks = Vec::with_capacity(m_ver);
            v_toks.push(root_tok);
            v_toks.extend_from_slice(&draft_toks);

            let v_slots = vec![0i32; m_ver];
            let v_pos: Vec<i32> = (0..m_ver).map(|j| base_pos + j as i32).collect();
            let base_len = all_tokens.len() - 1;
            let get_tok = |idx: isize, vt: &[i32]| -> i32 {
                if idx < 0 { pad } else if (idx as usize) < base_len { all_tokens[idx as usize] } else { vt[(idx as usize) - base_len] }
            };
            let mut v_ctx4 = Vec::with_capacity(m_ver);
            for j in 0..m_ver {
                let p_abs = (base_len + j) as isize;
                v_ctx4.push([get_tok(p_abs, &v_toks), get_tok(p_abs - 1, &v_toks), get_tok(p_abs - 2, &v_toks), get_tok(p_abs - 3, &v_toks)]);
            }

            let (target_toks, eng_ms, ver_ms) = self.forward_all_rows_argmax(&v_slots, &v_toks, &v_pos, &v_ctx4)?;
            let mut k_match = 0usize;
            let mut bonus_tok = target_toks[0];
            while k_match < k_spec {
                if target_toks[k_match] == draft_toks[k_match] {
                    k_match += 1;
                    bonus_tok = target_toks[k_match];
                } else {
                    bonus_tok = target_toks[k_match];
                    break;
                }
            }
            let n_commit = 1 + k_match;
            let new_len = base_pos + n_commit as i32;
            let restore_cnt = (m_ver - n_commit) as i32;
            if restore_cnt > 0 {
                self.rollback_kv(0, base_pos, new_len, restore_cnt);
            }
            let acc_pos: Vec<i32> = (0..n_commit).map(|j| base_pos + j as i32).collect();
            self.seed_dspark_from_last_batch(0, 0, &acc_pos);

            let mut hit_eos = false;
            for j in 0..k_match {
                if generated.len() < max_new_tokens {
                    let t = draft_toks[j];
                    generated.push(t);
                    all_tokens.push(t);
                    if t == eos { hit_eos = true; break; }
                }
            }
            if !hit_eos && generated.len() < max_new_tokens {
                generated.push(bonus_tok);
                all_tokens.push(bonus_tok);
                if bonus_tok == eos { hit_eos = true; }
            }

            let step_new = 1 + k_match;
            tot_acc += step_new;
            if steps >= 1 {
                steady_steps += 1;
                steady_acc += step_new;
                tot_draft_ms += draft_ms;
                tot_ver_ms += ver_ms;
                tot_eng_ms += eng_ms;
                steady_wall_s += t_step.elapsed().as_secs_f64();
            }
            steps += 1;
            apos = new_len - 1;
            root_tok = bonus_tok;
            if hit_eos { break; }
        }

        let d = steady_steps.max(1) as f64;
        let decode_tps = if steady_steps > 0 { steady_acc as f64 / steady_wall_s.max(1e-9) } else { 0.0 };
        Ok((generated, DsparkStats {
            prefill_tps,
            decode_tps,
            mean_accept: tot_acc as f64 / steps.max(1) as f64,
            steps,
            total_accepted: tot_acc,
            mean_draft_ms: tot_draft_ms / d,
            mean_verify_ms: tot_ver_ms / d,
            mean_engram_ms: tot_eng_ms / d,
        }))
    }

    /// Number of expected remote worker ranks (`world_size - 1`, 0 for TP1).
    pub fn workers_expected(&self) -> usize {
        self.workers.len()
    }

    /// Non-blocking TCP liveness count across all connected worker ranks (tolerates half-close FIN).
    pub fn probe_workers_alive(&self) -> usize {
        self.workers.probe_peers_alive()
    }

    /// Active idle keepalive heartbeat across all connected workers; trips `FatalWatchdog` on failure.
    pub fn heartbeat_workers(&mut self) -> Result<()> {
        if self.workers.is_empty() {
            return Ok(());
        }
        if let Err(e) = self.workers.heartbeat_all() {
            self.watchdog.trip(
                naizi_core::FatalFaultKind::WorkerRpcDisconnect,
                format!("Worker idle heartbeat failed: {}", e),
            );
            return Err(e);
        }
        Ok(())
    }
}

impl Drop for NaiZiEngine {
    fn drop(&mut self) {
        self.workers.shutdown_all();
    }
}
