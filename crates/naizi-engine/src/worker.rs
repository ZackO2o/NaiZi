//! Generic N-Rank Worker Daemon (`run_worker` + `run_rank1_worker` compatibility alias).

use crate::engram_worker::AsyncEngramWorker;
use crate::loader::FullModelGpuWeights;
use crate::loader_exl3::recv_full_model_rank1;
use crate::loader_native::{is_native_mxfp_model_dir, load_native_mxfp_local, load_native_mxfp_range};
use crate::rpc::*;
use crate::runner::LocalGpuRunner;
use crate::scratch::{rdma_poller_core, will_sp4_prefill, HeadMode, MAX_HEAD_ROWS, PP2_ACT_BUF_STRIDE};
use anyhow::{bail, Context, Result};
#[cfg(target_os = "linux")]
use naizi_core::FatalFaultKind;
use naizi_core::{FatalWatchdog, ModelConfig};
use naizi_engram::UringEngramEngine;
use naizi_fabric::{add_port_offset, DualRailRdmaAllReduce};
use naizi_ffi::*;
use naizi_kv::{KvRdmaTransport, KvSnapshotLayout, Pp2LocalL2Pool};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::Path;
use std::time::Duration;
use tokenizers::Tokenizer;

#[cfg(target_os = "linux")]
fn read_worker_uma_avail_mib() -> Option<usize> {
    let txt = std::fs::read_to_string("/proc/meminfo").ok()?;
    let mut mem_avail_kb: Option<usize> = None;
    let mut mem_free_kb: Option<usize> = None;
    for line in txt.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            mem_avail_kb = rest.split_whitespace().next().and_then(|s| s.parse().ok());
        } else if let Some(rest) = line.strip_prefix("MemFree:") {
            mem_free_kb = rest.split_whitespace().next().and_then(|s| s.parse().ok());
        }
    }
    let kb = match (mem_avail_kb, mem_free_kb) {
        (Some(a), Some(f)) => a.max(f),
        (Some(a), None) => a,
        (None, Some(f)) => f,
        (None, None) => return None,
    };
    Some(kb / 1024)
}

/// Background GB10 UMA memory watchdog for worker ranks:
/// GB10 cudaMalloc memory is uncharged to cgroups so Linux OOM killer cannot stop a unified-memory freeze.
/// Trips FatalWatchdog(UmaCriticalLow) cleanly if worker UMA stays below critical floor after malloc_trim(0).
fn spawn_worker_uma_watchdog(rank: usize, wd: std::sync::Arc<FatalWatchdog>) {
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (rank, wd);
    }
    #[cfg(target_os = "linux")]
    {
        let crit_mib: usize = std::env::var("NAIZI_WORKER_UMA_CRITICAL_MIB")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1024);
        if crit_mib == 0 {
            return;
        }
        let warn_mib: usize = std::env::var("NAIZI_MIN_FREE_UMA_MIB")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(3072);
        let _ = std::thread::Builder::new()
            .name(format!("naizi-uma-wd-r{}", rank))
            .spawn(move || {
                let mut consecutive_crit = 0u32;
                let mut warned = false;
                loop {
                    std::thread::sleep(Duration::from_secs(2));
                    if wd.is_tripped() {
                        break;
                    }
                    let Some(avail) = read_worker_uma_avail_mib() else { continue; };
                    if avail < crit_mib {
                        // SAFETY: glibc malloc_trim(0) safely returns freed arena pages to the OS.
                        unsafe { libc::malloc_trim(0); }
                        let after = read_worker_uma_avail_mib().unwrap_or(avail);
                        if after < crit_mib {
                            consecutive_crit += 1;
                            if consecutive_crit >= 2 {
                                wd.trip(
                                    FatalFaultKind::UmaCriticalLow,
                                    format!(
                                        "worker rank {} UMA critical low ({} MiB < {} MiB floor after malloc_trim)",
                                        rank, after, crit_mib
                                    ),
                                );
                                break;
                            }
                        } else {
                            consecutive_crit = 0;
                        }
                    } else {
                        consecutive_crit = 0;
                        if avail < warn_mib {
                            if !warned {
                                eprintln!(
                                    "[NaiZi Rank {}] WARNING: worker UMA headroom low ({} MiB < {} MiB)",
                                    rank, avail, warn_mib
                                );
                                warned = true;
                            }
                        } else {
                            warned = false;
                        }
                    }
                }
            });
    }
}

/// Ring-4 dual-rail HCA configuration for switchless 4-node GB10 clusters.
#[derive(Clone, Debug)]
pub struct Ring4Rails {
    pub prev_devs: Vec<String>,
    pub prev_gids: Vec<i32>,
    pub next_devs: Vec<String>,
    pub next_gids: Vec<i32>,
}

/// Default GB10 switchless 4-node dual-rail ring wiring (even ranks swap prev/next vs odd ranks).
pub fn default_ring4_rails_for_rank(rank: usize) -> Ring4Rails {
    if (rank & 1) == 0 {
        Ring4Rails {
            prev_devs: vec!["rocep1s0f0".to_string(), "roceP2p1s0f0".to_string()],
            prev_gids: vec![-1, -1],
            next_devs: vec!["rocep1s0f1".to_string(), "roceP2p1s0f1".to_string()],
            next_gids: vec![-1, -1],
        }
    } else {
        Ring4Rails {
            prev_devs: vec!["rocep1s0f1".to_string(), "roceP2p1s0f1".to_string()],
            prev_gids: vec![-1, -1],
            next_devs: vec!["rocep1s0f0".to_string(), "roceP2p1s0f0".to_string()],
            next_gids: vec![-1, -1],
        }
    }
}

fn gather_embed_local(dst: &mut [u16], embed_host: &[u16], h: usize, vmax: i32, token_ids: &[i32]) {
    let m = token_ids.len();
    if m >= 1024 {
        let base_addr = dst.as_mut_ptr() as usize;
        let n_threads = 4usize;
        let rows_per = (m + n_threads - 1) / n_threads;
        std::thread::scope(|s| {
            for tw in 0..n_threads {
                let r0 = tw * rows_per;
                let r1 = (r0 + rows_per).min(m);
                if r0 >= r1 {
                    continue;
                }
                // SAFETY: Non-overlapping row slices inside `dst` of length `m * h`.
                s.spawn(move || unsafe {
                    let dst_emb = (base_addr as *mut u16).add(r0 * h);
                    for (li, &tid) in token_ids[r0..r1].iter().enumerate() {
                        let t = tid.clamp(0, vmax) as usize;
                        std::ptr::copy_nonoverlapping(
                            embed_host.as_ptr().add(t * h),
                            dst_emb.add(li * h),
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

/// Backward-compatible Rank-1 worker entry point (delegates to generic `run_worker`).
pub fn run_rank1_worker(
    ctrl_master_addr: &str,
    rdma_master_addr: &str,
    rail_devs: &[String],
    gid_indices: &[i32],
    model_dir: Option<&Path>,
    engram_dir: Option<&Path>,
    max_m: usize,
    max_slots: usize,
    max_comp_len: usize,
) -> Result<()> {
    run_worker_with_options(
        1,
        2,
        ctrl_master_addr,
        rdma_master_addr,
        rail_devs,
        gid_indices,
        None,
        model_dir,
        engram_dir,
        512,
        true,
        false,
        max_m,
        max_slots,
        max_comp_len,
    )
}

/// Generic N-rank worker daemon (`rank in 1..world_size`).
pub fn run_worker(
    rank: usize,
    world_size: usize,
    ctrl_master_addr: &str,
    rdma_master_addr: &str,
    rail_devs: &[String],
    gid_indices: &[i32],
    model_dir: Option<&Path>,
    engram_dir: Option<&Path>,
    max_m: usize,
    max_slots: usize,
    max_comp_len: usize,
) -> Result<()> {
    run_worker_with_options(
        rank,
        world_size,
        ctrl_master_addr,
        rdma_master_addr,
        rail_devs,
        gid_indices,
        None,
        model_dir,
        engram_dir,
        512,
        true,
        false,
        max_m,
        max_slots,
        max_comp_len,
    )
}

fn load_worker_weights(
    rank: usize,
    world_size: usize,
    ctrl_master_addr: &str,
    model_dir: Option<&Path>,
    engram_dir: Option<&Path>,
    engram_cache_mib: usize,
    load_dspark: bool,
    is_pp2_stage1: bool,
    rpc: &mut TcpStream,
) -> Result<(ModelConfig, FullModelGpuWeights, Option<crate::loader::NaiziEmbedHost>, Option<AsyncEngramWorker>)> {
    if let Some(mdir) = model_dir {
        if !mdir.exists() {
            bail!("Worker rank {} --model-dir does not exist: {}", rank, mdir.display());
        }
        if is_native_mxfp_model_dir(mdir) {
            eprintln!(
                "[NaiZi Rank {}/{}] Connected to Rank 0 at {}! Loading native lossless weights from {}...",
                rank, world_size, ctrl_master_addr, mdir.display()
            );
            let cfg = ModelConfig::load(mdir)?;
            let local_engram = if !is_pp2_stage1 {
                if let Some(edir) = engram_dir {
                    let tok = Tokenizer::from_file(mdir.join("tokenizer.json"))
                        .map_err(|e| anyhow::anyhow!("Worker rank {} failed loading tokenizer.json: {}", rank, e))?;
                    Some(AsyncEngramWorker::spawn(UringEngramEngine::load(
                        edir,
                        &tok,
                        cfg.text_config.engram_pad_token_id,
                        cfg.text_config.engram_compressed_vocab_size,
                        engram_cache_mib,
                    )?)?)
                } else {
                    None
                }
            } else {
                None
            };
            let (weights, embed_host) = if is_pp2_stage1 {
                load_native_mxfp_range(mdir, &cfg, 0, 1, 20, cfg.text_config.num_hidden_layers, true, load_dspark)?
            } else {
                load_native_mxfp_local(mdir, &cfg, rank, world_size, load_dspark)?
            };
            return Ok((cfg, weights, Some(embed_host), local_engram));
        }
        let is_exl3_dir = crate::loader::SafetensorsIndex::open_lazy(mdir)
            .map(|idx| idx.has("layers.0.attn.wq_a.trellis"))
            .unwrap_or(false);
        if !is_exl3_dir {
            bail!(
                "Worker rank {} --model-dir {} contains neither official MXFP8+MXFP4+BF16 nor EXL3 safetensors weights",
                rank,
                mdir.display()
            );
        }
    }
    if world_size != 2 {
        bail!(
            "Worker rank {} (world_size={}) requires --model-dir with official MXFP8+MXFP4+BF16 weights",
            rank, world_size
        );
    }
    eprintln!(
        "[NaiZi Rank 1/2] Connected to Rank 0 at {}! Receiving zero-disk EXL3 shard over TCP...",
        ctrl_master_addr
    );
    let (cfg, weights) = recv_full_model_rank1(rpc)?;
    Ok((cfg, weights, None, None))
}

fn handle_worker_swap_lora_bytes(rpc: &mut BufferedRpc, runner: &mut LocalGpuRunner, rank: usize) -> Result<()> {
    let name_len = read_u32(rpc)? as usize;
    let mut name_buf = vec![0u8; name_len];
    rpc.read_exact(&mut name_buf)?;
    let name = String::from_utf8(name_buf)?;

    let path_len = read_u32(rpc)? as usize;
    let mut path_buf = vec![0u8; path_len];
    rpc.read_exact(&mut path_buf)?;
    let path_label = String::from_utf8(path_buf)?;

    let cfg_len = read_u32(rpc)? as usize;
    let mut cfg_buf = vec![0u8; cfg_len];
    if cfg_len > 0 {
        rpc.read_exact(&mut cfg_buf)?;
    }
    let st_len = read_u64(rpc)? as usize;
    let mut st_buf = vec![0u8; st_len];
    rpc.read_exact(&mut st_buf)?;

    let cfg_opt = if cfg_len > 0 { Some(cfg_buf.as_slice()) } else { None };
    match runner.exec_swap_lora_bytes(&name, &path_label, cfg_opt, &st_buf) {
        Ok(_) => rpc.write_all(&[0u8])?,
        Err(e) => {
            eprintln!("[NaiZi Worker Rank {}] swap_lora_bytes error: {:#}", rank, e);
            rpc.write_all(&[1u8])?;
        }
    }
    Ok(())
}

/// Extended N-rank worker daemon supporting local lossless NVMe weight loading + zero-disk EXL3 TCP receive.
pub fn run_worker_with_options(
    rank: usize,
    world_size: usize,
    ctrl_master_addr: &str,
    rdma_master_addr: &str,
    rail_devs: &[String],
    gid_indices: &[i32],
    ring4_rails: Option<&Ring4Rails>,
    model_dir: Option<&Path>,
    engram_dir: Option<&Path>,
    engram_cache_mib: usize,
    load_dspark: bool,
    is_pp2_stage1: bool,
    max_m: usize,
    max_slots: usize,
    max_comp_len: usize,
) -> Result<()> {
    if rank == 0 || rank >= world_size {
        anyhow::bail!("Worker rank {} invalid for world_size {}", rank, world_size);
    }
    // SAFETY: All device pointers, stream handles, and dimensions are validated for the active CUDA context.
    cuda_check(unsafe { cudaSetDevice(0) }, "cudaSetDevice(0)")?;

    let mut rpc = if world_size >= 3 {
        WorkerRpcPool::connect_ranked(ctrl_master_addr, rank, world_size)
            .with_context(|| format!("Worker rank {} failed connecting {}", rank, ctrl_master_addr))?
    } else {
        let mut conn = None;
        for attempt in 0..300 {
            match TcpStream::connect(ctrl_master_addr) {
                Ok(s) => { conn = Some(s); break; }
                Err(_) if attempt < 299 => std::thread::sleep(Duration::from_millis(200)),
                Err(e) => return Err(e).with_context(|| format!("Rank {} failed connecting {}", rank, ctrl_master_addr)),
            }
        }
        let s = conn.ok_or_else(|| anyhow::anyhow!("Worker {} connect exhausted retries", rank))?;
        configure_rpc_socket(&s);
        s
    };

    let (cfg, weights, local_embed_host, mut local_engram) = load_worker_weights(
        rank, world_size, ctrl_master_addr, model_dir, engram_dir,
        engram_cache_mib, load_dspark, is_pp2_stage1, &mut rpc,
    )?;
    let mut rpc = BufferedRpc::new(rpc)?;
    let is_pp2 = weights.layer_start > 0;
    let h = cfg.text_config.hidden_size;
    let v_local = weights.vocab_local;
    let vmax = (cfg.text_config.vocab_size - 1) as i32;
    let noise_tok = cfg.text_config.dspark_noise_token_id;
    let kv_pool_enabled = std::env::var("NAIZI_KV_POOL").map(|v| v != "0").unwrap_or(true);
    let min_ratio = cfg.text_config.compress_ratios.iter().copied().filter(|&r| r > 0).min().unwrap_or(1);
    let max_ctx_len = max_comp_len * min_ratio;

    let (mut runner, kv_rdma, pp2_pipe, mut pp2_kv) = if is_pp2 {
        let wd = FatalWatchdog::new(true);
        spawn_worker_uma_watchdog(rank, wd);
        let pipe = KvRdmaTransport::init(1, rdma_master_addr, rail_devs, gid_indices, 200)?;
        let runner = LocalGpuRunner::new(cfg, weights, None, max_m, max_slots, max_comp_len)?;
        let pk = if kv_pool_enabled {
            let l2_mib: usize = std::env::var("NAIZI_PP2_KV_MIB")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(3072);
            Some(Pp2LocalL2Pool::new(l2_mib, max_ctx_len)?)
        } else {
            None
        };
        eprintln!(
            "[NaiZi Rank 1] READY & SERVING (Asymmetric PP2 Stage 1 L20-39 + Full Head + 3L DSpark, 400GbE Pipe, Zero-Hop-KV={})!",
            pk.is_some()
        );
        (runner, None, Some(pipe), pk)
    } else if world_size == 4 {
        let default_r4 = default_ring4_rails_for_rank(rank);
        let r4 = ring4_rails.unwrap_or(&default_r4);
        let max_payload = 80 * 1024 * 1024;
        let poller_core = rdma_poller_core();
        let wd = FatalWatchdog::new(true);
        spawn_worker_uma_watchdog(rank, wd.clone());
        let rdma = DualRailRdmaAllReduce::init_ring4_with_watchdog(
            rank,
            rdma_master_addr,
            &r4.prev_devs,
            &r4.prev_gids,
            &r4.next_devs,
            &r4.next_gids,
            max_payload,
            poller_core,
            Some(wd),
        )?;
        let runner = LocalGpuRunner::new(cfg, weights, Some(rdma), max_m, max_slots, max_comp_len)?;
        eprintln!(
            "[NaiZi Rank {}/4] READY & SERVING (Native Lossless TP4 Ring-4 800GbE, Local-Engram={}, poller core {})!",
            rank,
            local_engram.is_some(),
            poller_core
        );
        (runner, None, None, None)
    } else {
        let max_payload = max_m.min(8192) * cfg.text_config.hidden_size * 2;
        let poller_core = rdma_poller_core();
        let wd = FatalWatchdog::new(true);
        spawn_worker_uma_watchdog(rank, wd.clone());
        let rdma = DualRailRdmaAllReduce::init_with_watchdog(rank, rdma_master_addr, rail_devs, gid_indices, max_payload, poller_core, Some(wd))?;
        let runner = LocalGpuRunner::new(cfg, weights, Some(rdma), max_m, max_slots, max_comp_len)?;

        //Register Rank 1 Remote L2 KV Slab Arena on BOTH 200GbE CX-7 HCAs (0% Rank 1 CPU on RDMA put/get!)
        let kv_rdma = if kv_pool_enabled {
            let remote_mib: usize = std::env::var("NAIZI_KV_L2_REMOTE_MIB")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(4096);
            let kv_rdma_addr = add_port_offset(rdma_master_addr, 2)?;
            Some(KvRdmaTransport::init(1, &kv_rdma_addr, rail_devs, gid_indices, remote_mib)?)
        } else {
            None
        };

        eprintln!("[NaiZi Rank 1] READY & SERVING (Dual-Rail RoCE + Zero-Copy Binary RPC + poller core {}, KV-Pool={})!", poller_core, kv_rdma.is_some());
        (runner, kv_rdma, None, None)
    };

    //Pre-allocated zero-allocation hot-path receive buffers!
    let mut slot_ids = Vec::<i32>::with_capacity(max_m);
    let mut positions = Vec::<i32>::with_capacity(max_m);
    let mut token_ids_rx = Vec::<i32>::with_capacity(max_m);
    let mut ctx4_flat_rx = Vec::<i32>::with_capacity(max_m * 4);
    let mut next_ctx4_flat_rx = Vec::<i32>::with_capacity(max_m * 4);
    let mut win_start = Vec::<i32>::with_capacity(MAX_HEAD_ROWS);
    let mut win_count = Vec::<i32>::with_capacity(MAX_HEAD_ROWS);
    let mut prev_toks = Vec::<i32>::with_capacity(MAX_HEAD_ROWS);
    let mut embed_bf16 = Vec::<u16>::with_capacity(max_m.min(1024) * h);
    let mut engram_bf16 = [Vec::<u16>::with_capacity(max_m.min(1024) * 6144), Vec::<u16>::with_capacity(max_m.min(1024) * 6144)];
    let mut logits_buf = vec![0.0f32; MAX_HEAD_ROWS * v_local];
    let mut argmax_buf = vec![0i32; MAX_HEAD_ROWS];
    let mut draft_out_buf = vec![0i32; MAX_HEAD_ROWS * 8];

    loop {
        match read_rpc_tag(&mut rpc)? {
            RPC_TAG_STEP => {
                let m = read_u32(&mut rpc)? as usize;
                let flags = read_u8(&mut rpc)?;
                let yoco_keep = read_i32(&mut rpc)?;
                let yoco_swa_min_pos = read_i32(&mut rpc)?;
                let use_engram = (flags & 1) != 0;
                let use_cuda_graph = (flags & 2) != 0;
                let has_img_mask = (flags & 0x80) != 0;
                let head_mode = HeadMode::from_u8((flags >> 2) & 7)?;
                read_i32_vec(&mut rpc, &mut slot_ids, m)?;
                read_i32_vec(&mut rpc, &mut positions, m)?;
                read_u16_vec(&mut rpc, &mut embed_bf16, m * h)?;
                if use_engram {
                    let eng_k_full = 6144usize;
                    read_u16_vec(&mut rpc, &mut engram_bf16[0], m * eng_k_full)?;
                    read_u16_vec(&mut rpc, &mut engram_bf16[1], m * eng_k_full)?;
                }
                if has_img_mask {
                    let mut mask_buf = vec![0u8; m];
                    rpc.read_exact(&mut mask_buf)?;
                    runner.set_image_mask(Some(&mask_buf))?;
                }
                match head_mode {
                    HeadMode::LastLogits => {
                        runner.exec_step(&slot_ids, &positions, &embed_bf16, &engram_bf16, use_engram, use_cuda_graph && !has_img_mask, head_mode, yoco_keep, yoco_swa_min_pos, Some(&mut logits_buf[..v_local]), None)?;
                        write_f32_slice(&mut rpc, &logits_buf[..v_local])?;
                    }
                    HeadMode::AllRowsLogits => {
                        if m * v_local > logits_buf.len() {
                            bail!("AllRowsLogits m={} exceeds worker logits buffer capacity", m);
                        }
                        runner.exec_step(&slot_ids, &positions, &embed_bf16, &engram_bf16, use_engram, use_cuda_graph && !has_img_mask, head_mode, yoco_keep, yoco_swa_min_pos, Some(&mut logits_buf[..m * v_local]), None)?;
                        write_f32_slice(&mut rpc, &logits_buf[..m * v_local])?;
                    }
                    HeadMode::AllRowsTop64 => {
                        let mut t64 = vec![ValIdPair::default(); m * 64];
                        runner.exec_step_top64(&slot_ids, &positions, &embed_bf16, &engram_bf16, use_engram, use_cuda_graph && !has_img_mask, &mut t64)?;
                        // SAFETY: Source/destination pointers are valid, non-overlapping, aligned POD buffers within allocated bounds.
                        let raw = unsafe { std::slice::from_raw_parts(t64.as_ptr() as *const u8, t64.len() * std::mem::size_of::<ValIdPair>()) };
                        rpc.write_all(raw)?;
                    }
                    HeadMode::AllRowsArgmax | HeadMode::PrefillOnly => {
                        runner.exec_step(&slot_ids, &positions, &embed_bf16, &engram_bf16, use_engram, use_cuda_graph && !has_img_mask, head_mode, yoco_keep, yoco_swa_min_pos, None, None)?;
                    }
                }
                if has_img_mask {
                    runner.set_image_mask(None)?;
                }
            }
            RPC_TAG_STEP_RDMA => {
                let m = read_u32(&mut rpc)? as usize;
                let flags = read_u8(&mut rpc)?;
                let yoco_keep = read_i32(&mut rpc)?;
                let yoco_swa_min_pos = read_i32(&mut rpc)?;
                let use_engram = (flags & 1) != 0;
                let use_cuda_graph = (flags & 2) != 0;
                let head_mode = HeadMode::from_u8((flags >> 2) & 7)?;
                let want_h2d_ack = (flags & 32) != 0;
                let rs_half_staged = (flags & 64) != 0;
                let split_l0_engram = (flags & 128) != 0;
                read_i32_vec(&mut rpc, &mut slot_ids, m)?;
                read_i32_vec(&mut rpc, &mut positions, m)?;
                let transport = kv_rdma
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("kv_rdma missing on worker for RPC_TAG_STEP_RDMA"))?;
                let base = transport.staging_ptr();
                let stage_rows = if rs_half_staged { m / 2 } else { m };
                let emb_bytes = stage_rows * h * 2;
                let eng_k_full = 6144usize;
                let eng_bytes = stage_rows * eng_k_full * 2;
                let embed_ptr = base as *const u16;
                // SAFETY: Pointer and FFI invariants are upheld by the owning struct's lifecycle and bounds checks.
                let eng0_ptr = if use_engram { unsafe { base.add(emb_bytes) as *const u16 } } else { std::ptr::null() };
                let eng1_ptr = if use_engram { unsafe { base.add(emb_bytes + eng_bytes) as *const u16 } } else { std::ptr::null() };
                if split_l0_engram {
                    let single_slot = slot_ids.first().map(|&s0| slot_ids.iter().all(|&x| x == s0)).unwrap_or(false);
                    runner.exec_split_l0_start(&slot_ids, &positions, embed_ptr, yoco_keep, yoco_swa_min_pos, single_slot)?;
                    let sig1 = read_u8(&mut rpc)?;
                    if sig1 != 0xE1 {
                        bail!("Invalid split_l0 eng0 signal: 0x{:02x}", sig1);
                    }
                    runner.exec_split_l0_mid(m, eng0_ptr, yoco_keep, yoco_swa_min_pos, single_slot)?;
                    let sig2 = read_u8(&mut rpc)?;
                    if sig2 != 0xE2 {
                        bail!("Invalid split_l0 eng1 signal: 0x{:02x}", sig2);
                    }
                    if head_mode == HeadMode::LastLogits {
                        runner.exec_split_l0_finish_with_head(
                            m, eng1_ptr, yoco_keep, yoco_swa_min_pos, single_slot,
                            HeadMode::LastLogits, Some(&mut logits_buf[..v_local]), None::<fn() -> Result<()>>,
                        )?;
                        write_f32_slice(&mut rpc, &logits_buf[..v_local])?;
                    } else if want_h2d_ack {
                        runner.exec_split_l0_finish(
                            m, eng1_ptr, yoco_keep, yoco_swa_min_pos, single_slot,
                            Some(|| { rpc.write_all(&[0xA5u8])?; Ok(()) }),
                        )?;
                    } else {
                        runner.exec_split_l0_finish(
                            m, eng1_ptr, yoco_keep, yoco_swa_min_pos, single_slot, None::<fn() -> Result<()>>,
                        )?;
                    }
                    continue;
                }
                match head_mode {
                    HeadMode::LastLogits => {
                        runner.exec_step_ptrs(&slot_ids, &positions, embed_ptr, eng0_ptr, eng1_ptr, use_engram, use_cuda_graph, head_mode, yoco_keep, yoco_swa_min_pos, rs_half_staged, Some(&mut logits_buf[..v_local]), None)?;
                        write_f32_slice(&mut rpc, &logits_buf[..v_local])?;
                    }
                    HeadMode::AllRowsLogits => {
                        runner.exec_step_ptrs(&slot_ids, &positions, embed_ptr, eng0_ptr, eng1_ptr, use_engram, use_cuda_graph, head_mode, yoco_keep, yoco_swa_min_pos, rs_half_staged, Some(&mut logits_buf[..m * v_local]), None)?;
                        write_f32_slice(&mut rpc, &logits_buf[..m * v_local])?;
                    }
                    HeadMode::AllRowsTop64 => {
                        runner.exec_step_ptrs(&slot_ids, &positions, embed_ptr, eng0_ptr, eng1_ptr, use_engram, use_cuda_graph, head_mode, yoco_keep, yoco_swa_min_pos, rs_half_staged, None, None)?;
                        let mut t64 = vec![ValIdPair::default(); m * 64];
                        runner.read_top64_local(m, &mut t64)?;
                        // SAFETY: Source/destination pointers are valid, non-overlapping, aligned POD buffers within allocated bounds.
                        let raw = unsafe { std::slice::from_raw_parts(t64.as_ptr() as *const u8, t64.len() * std::mem::size_of::<ValIdPair>()) };
                        rpc.write_all(raw)?;
                    }
                    HeadMode::AllRowsArgmax | HeadMode::PrefillOnly => {
                        if want_h2d_ack {
                            runner.exec_step_ptrs_with_h2d_cb(
                                &slot_ids, &positions, embed_ptr, eng0_ptr, eng1_ptr,
                                use_engram, use_cuda_graph, head_mode, yoco_keep, yoco_swa_min_pos,
                                rs_half_staged,
                                None, None, None,
                                Some(|| { rpc.write_all(&[0xA5u8])?; Ok(()) }),
                            )?;
                        } else {
                            runner.exec_step_ptrs(&slot_ids, &positions, embed_ptr, eng0_ptr, eng1_ptr, use_engram, use_cuda_graph, head_mode, yoco_keep, yoco_swa_min_pos, rs_half_staged, None, None)?;
                        }
                    }
                }
            }
            RPC_TAG_SEED_DSPARK_BATCH => {
                let n = read_u32(&mut rpc)? as usize;
                let mut row_ids = Vec::<i32>::with_capacity(n);
                read_i32_vec(&mut rpc, &mut slot_ids, n)?;
                read_i32_vec(&mut rpc, &mut positions, n)?;
                read_i32_vec(&mut rpc, &mut row_ids, n)?;
                runner.exec_seed_dspark_rows(&slot_ids, &positions, &row_ids)?;
            }
            RPC_TAG_SNAPSHOT_KV_BATCH => {
                let n = read_u32(&mut rpc)? as usize;
                for _ in 0..n {
                    let sl = read_i32(&mut rpc)?;
                    let bp = read_i32(&mut rpc)?;
                    let cnt = read_i32(&mut rpc)?;
                    runner.exec_snapshot_kv(sl, bp, cnt)?;
                }
            }
            RPC_TAG_PP2_STAGE1 => {
                let buf_slot = read_u8(&mut rpc)? as usize;
                let m = read_u32(&mut rpc)? as usize;
                let flags = read_u8(&mut rpc)?;
                let use_cuda_graph = (flags & 2) != 0;
                let head_mode = HeadMode::from_u8((flags >> 2) & 7)?;
                read_i32_vec(&mut rpc, &mut slot_ids, m)?;
                read_i32_vec(&mut rpc, &mut positions, m)?;
                let pipe = pp2_pipe
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("pp2_pipe missing on worker for RPC_TAG_PP2_STAGE1"))?;
                // SAFETY: All device pointers, stream handles, and dimensions are validated for the active CUDA context.
                let in_ptr = unsafe { pipe.staging_ptr().add((buf_slot & 1) * PP2_ACT_BUF_STRIDE) as *const u8 };
                match head_mode {
                    HeadMode::PrefillOnly => {
                        runner.exec_pp2_stage1(
                            &slot_ids, &positions, in_ptr, use_cuda_graph, head_mode,
                            || { rpc.write_all(&[1u8])?; Ok(()) },
                            None, None,
                        )?;
                    }
                    HeadMode::LastLogits => {
                        runner.exec_pp2_stage1(
                            &slot_ids, &positions, in_ptr, use_cuda_graph, head_mode,
                            || { rpc.write_all(&[1u8])?; Ok(()) },
                            Some(&mut logits_buf[..v_local]), None,
                        )?;
                        write_f32_slice(&mut rpc, &logits_buf[..v_local])?;
                    }
                    HeadMode::AllRowsLogits => {
                        runner.exec_pp2_stage1(
                            &slot_ids, &positions, in_ptr, use_cuda_graph, head_mode,
                            || { rpc.write_all(&[1u8])?; Ok(()) },
                            Some(&mut logits_buf[..m * v_local]), None,
                        )?;
                        write_f32_slice(&mut rpc, &logits_buf[..m * v_local])?;
                    }
                    HeadMode::AllRowsArgmax => {
                        runner.exec_pp2_stage1(
                            &slot_ids, &positions, in_ptr, use_cuda_graph, head_mode,
                            || { rpc.write_all(&[1u8])?; Ok(()) },
                            None, Some(&mut argmax_buf[..m]),
                        )?;
                        write_i32_slice(&mut rpc, &argmax_buf[..m])?;
                    }
                    HeadMode::AllRowsTop64 => {
                        runner.exec_pp2_stage1(
                            &slot_ids, &positions, in_ptr, use_cuda_graph, head_mode,
                            || { rpc.write_all(&[1u8])?; Ok(()) },
                            None, None,
                        )?;
                        let mut t64 = vec![ValIdPair::default(); m * 64];
                        runner.read_top64_local(m, &mut t64)?;
                        // SAFETY: Source/destination pointers are valid, non-overlapping, aligned POD buffers within allocated bounds.
                        let raw = unsafe { std::slice::from_raw_parts(t64.as_ptr() as *const u8, t64.len() * std::mem::size_of::<ValIdPair>()) };
                        rpc.write_all(raw)?;
                    }
                }
            }
            RPC_TAG_PP2_DRAFT_DSPARK => {
                let b = read_u32(&mut rpc)? as usize;
                let blk = read_i32(&mut rpc)?;
                let k = read_i32(&mut rpc)?;
                let use_cuda_graph = read_u8(&mut rpc)? != 0;
                let m_d = b * (blk as usize);
                let out_n = b * (k as usize);
                read_i32_vec(&mut rpc, &mut slot_ids, b)?;
                read_i32_vec(&mut rpc, &mut win_start, b)?;
                read_i32_vec(&mut rpc, &mut win_count, b)?;
                read_i32_vec(&mut rpc, &mut prev_toks, b)?;
                read_i32_vec(&mut rpc, &mut positions, m_d)?;
                read_u16_vec(&mut rpc, &mut embed_bf16, m_d * h)?;
                let sp_g = vec![DsparkSampleParams::greedy(); b];
                runner.exec_draft_dspark(
                    &slot_ids, &win_start, &win_count, &positions, &prev_toks,
                    &embed_bf16, blk, k, 0, use_cuda_graph, &sp_g, Some(&mut draft_out_buf[..out_n]), None, None,
                )?;
                write_i32_slice(&mut rpc, &draft_out_buf[..out_n])?;
            }
            RPC_TAG_PP2_KV_SAVE => {
                let slot_id = read_i32(&mut rpc)?;
                let seq_len = read_u32(&mut rpc)? as usize;
                let k_hi = read_u64(&mut rpc)? as u128;
                let k_lo = read_u64(&mut rpc)? as u128;
                let key = (k_hi << 64) | k_lo;
                let dspark_valid = read_u8(&mut rpc)? != 0;
                let mut ok = 0u8;
                if let Some(ref mut pk) = pp2_kv {
                    let local_layers = runner.weights.layer_end - runner.weights.layer_start;
                    let layout = KvSnapshotLayout::compute_for_layers(&runner.cfg, seq_len, local_layers);
                    let (has_sp, _) = pk.ensure_space(layout.num_pages, key);
                    if has_sp && runner.exec_export_slot_kv(slot_id, seq_len, pk.staging_ptr(), pk.staging_dev_ptr()).is_ok() {
                        if pk.commit_from_staging(key, seq_len, layout.total_bytes_aligned, dspark_valid, [0; 4], [0; 4]) {
                            ok = 1;
                        }
                    }
                }
                rpc.write_all(&[ok])?;
            }
            RPC_TAG_PP2_KV_RESTORE => {
                let slot_id = read_i32(&mut rpc)?;
                let k_hi = read_u64(&mut rpc)? as u128;
                let k_lo = read_u64(&mut rpc)? as u128;
                let key = (k_hi << 64) | k_lo;
                let mut ok = 0u8;
                if let Some(ref mut pk) = pp2_kv {
                    if let Some((seq_len, _tot, _ds, _us)) = pk.load_to_staging(key) {
                        if runner.exec_import_slot_kv(slot_id, seq_len, pk.staging_ptr(), pk.staging_dev_ptr()).is_ok() {
                            ok = 1;
                        }
                    }
                }
                rpc.write_all(&[ok])?;
            }
            RPC_TAG_PP2_KV_EVICT => {
                let k_hi = read_u64(&mut rpc)? as u128;
                let k_lo = read_u64(&mut rpc)? as u128;
                let key = (k_hi << 64) | k_lo;
                if let Some(ref mut pk) = pp2_kv {
                    pk.evict_key(key);
                }
            }
            RPC_TAG_SEED_DSPARK => {
                let count = read_u32(&mut rpc)? as usize;
                let start_row = read_u64(&mut rpc)? as usize;
                read_i32_vec(&mut rpc, &mut slot_ids, count)?;
                read_i32_vec(&mut rpc, &mut positions, count)?;
                runner.exec_seed_dspark(&slot_ids, &positions, start_row)?;
            }
            RPC_TAG_DRAFT_DSPARK => {
                let b = read_u32(&mut rpc)? as usize;
                let blk = read_i32(&mut rpc)?;
                let k = read_i32(&mut rpc)?;
                let chain_mode = read_i32(&mut rpc)?;
                let use_cuda_graph = read_u8(&mut rpc)? != 0;
                let mut sp_vec = Vec::with_capacity(b);
                for _ in 0..b {
                    sp_vec.push(DsparkSampleParams {
                        seed: read_u64(&mut rpc)?,
                        base_pos: read_i32(&mut rpc)?,
                        inv_temp: f32::from_bits(read_u32(&mut rpc)?),
                        top_p: f32::from_bits(read_u32(&mut rpc)?),
                        top_k: read_i32(&mut rpc)?,
                        q_scale: f32::from_bits(read_u32(&mut rpc)?),
                        emc_mode: read_i32(&mut rpc)?,
                    });
                }
                let m_d = b * (blk as usize);
                read_i32_vec(&mut rpc, &mut slot_ids, b)?;
                read_i32_vec(&mut rpc, &mut win_start, b)?;
                read_i32_vec(&mut rpc, &mut win_count, b)?;
                read_i32_vec(&mut rpc, &mut prev_toks, b)?;
                read_i32_vec(&mut rpc, &mut positions, m_d)?;
                read_u16_vec(&mut rpc, &mut embed_bf16, m_d * h)?;
                runner.exec_draft_dspark(&slot_ids, &win_start, &win_count, &positions, &prev_toks, &embed_bf16, blk, k, chain_mode, use_cuda_graph, &sp_vec, None, None, None)?;
            }
            RPC_TAG_SNAPSHOT_KV => {
                let slot_id = read_i32(&mut rpc)?;
                let base_pos = read_i32(&mut rpc)?;
                let snap_cnt = read_i32(&mut rpc)?;
                runner.exec_snapshot_kv(slot_id, base_pos, snap_cnt)?;
            }
            RPC_TAG_ROLLBACK_KV => {
                let slot_id = read_i32(&mut rpc)?;
                let base_pos = read_i32(&mut rpc)?;
                let new_len = read_i32(&mut rpc)?;
                let restore_cnt = read_i32(&mut rpc)?;
                runner.exec_rollback_kv(slot_id, base_pos, new_len, restore_cnt)?;
            }
            RPC_TAG_RESET_SLOT => {
                let slot = read_i32(&mut rpc)?;
                runner.exec_reset_slot(slot)?;
            }
            RPC_TAG_FORK_SLOT_KV => {
                let src_slot = read_i32(&mut rpc)?;
                let dst_slot = read_i32(&mut rpc)?;
                let seq_len = read_u32(&mut rpc)? as usize;
                let _ = runner.exec_fork_slot_kv(src_slot, dst_slot, seq_len)?;
            }
            RPC_TAG_SET_TREE_SPEC => {
                let active = read_u8(&mut rpc)? != 0;
                let slot_id = read_i32(&mut rpc)?;
                let base_pos = read_i32(&mut rpc)?;
                let k_a = read_i32(&mut rpc)?;
                let k_b = read_i32(&mut rpc)?;
                let mut mask_16 = [0xFFFFFFFFu32; 16];
                let mut b_idx_16 = [-1i32; 16];
                if active {
                    for m in mask_16.iter_mut() { *m = read_u32(&mut rpc)?; }
                    for bi in b_idx_16.iter_mut() { *bi = read_i32(&mut rpc)?; }
                }
                runner.exec_set_tree_spec(active, slot_id, base_pos, k_a, k_b, &mask_16, &b_idx_16)?;
            }
            RPC_TAG_SET_LORA_MASK => {
                let active = read_u8(&mut rpc)? != 0;
                if active {
                    let n = read_u32(&mut rpc)? as usize;
                    let mut rows = vec![0u8; n];
                    rpc.read_exact(&mut rows)?;
                    runner.exec_set_lora_rows(&rows)?;
                } else {
                    runner.exec_set_lora_rows(&[])?;
                }
            }
            RPC_TAG_SWAP_LORA => {
                let n = read_u32(&mut rpc)? as usize;
                let res = if n > 0 {
                    let mut buf = vec![0u8; n];
                    rpc.read_exact(&mut buf)?;
                    let p = String::from_utf8(buf)?;
                    runner.exec_swap_lora(Some(std::path::Path::new(&p)))
                } else {
                    runner.exec_swap_lora(None)
                };
                match res {
                    Ok(_) => rpc.write_all(&[0u8])?,
                    Err(e) => {
                        eprintln!("[NaiZi Worker Rank {}] swap_lora error: {:#}", rank, e);
                        rpc.write_all(&[1u8])?;
                    }
                }
            }
            RPC_TAG_SWAP_LORA_BYTES => {
                handle_worker_swap_lora_bytes(&mut rpc, &mut runner, rank)?;
            }
            RPC_TAG_PROJECT_WOB => {
                let local_lid = read_u32(&mut rpc)? as usize;
                let target_kind = read_u8(&mut rpc)?;
                let rank_r = read_u32(&mut rpc)? as usize;
                let dirs_len = read_u32(&mut rpc)? as usize;
                let mut dirs = vec![0.0f32; dirs_len];
                read_f32_slice(&mut rpc, &mut dirs)?;
                match runner.exec_project_wob_rows(local_lid, target_kind, &dirs, rank_r) {
                    Ok(a_local) => {
                        rpc.write_all(&[0u8])?;
                        rpc.write_all(&(a_local.len() as u32).to_le_bytes())?;
                        write_f32_slice(&mut rpc, &a_local)?;
                    }
                    Err(e) => {
                        eprintln!("[NaiZi Worker Rank {}] project_wob error: {:#}", rank, e);
                        rpc.write_all(&[1u8])?;
                    }
                }
            }
            RPC_TAG_COMMIT_TREE_B => {
                let slot_id = read_i32(&mut rpc)?;
                let base_pos = read_i32(&mut rpc)?;
                let b_offset = read_i32(&mut rpc)?;
                let k_b_acc = read_i32(&mut rpc)?;
                let new_len = read_i32(&mut rpc)?;
                runner.exec_commit_tree_b(slot_id, base_pos, b_offset, k_b_acc, new_len)?;
            }
            RPC_TAG_POST_SPEC_COMMIT => {
                let n_rb = read_u32(&mut rpc)? as usize;
                for _ in 0..n_rb {
                    let sl = read_i32(&mut rpc)?;
                    let bp = read_i32(&mut rpc)?;
                    let nl = read_i32(&mut rpc)?;
                    let rc = read_i32(&mut rpc)?;
                    runner.exec_rollback_kv(sl, bp, nl, rc)?;
                }
                let alt_flags = read_u8(&mut rpc)?;
                let has_alt = (alt_flags & 1) != 0;
                let clear_tree = (alt_flags & 2) != 0;
                if has_alt {
                    let sl = read_i32(&mut rpc)?;
                    let bp = read_i32(&mut rpc)?;
                    let boff = read_i32(&mut rpc)?;
                    let kb = read_i32(&mut rpc)?;
                    let nl = read_i32(&mut rpc)?;
                    runner.exec_commit_tree_b(sl, bp, boff, kb, nl)?;
                }
                let n_seed = read_u32(&mut rpc)? as usize;
                if n_seed > 0 {
                    let mut row_ids = Vec::<i32>::with_capacity(n_seed);
                    read_i32_vec(&mut rpc, &mut slot_ids, n_seed)?;
                    read_i32_vec(&mut rpc, &mut positions, n_seed)?;
                    read_i32_vec(&mut rpc, &mut row_ids, n_seed)?;
                    runner.exec_seed_dspark_rows(&slot_ids, &positions, &row_ids)?;
                }
                if clear_tree {
                    runner.exec_set_tree_spec(false, 0, 0, 0, 0, &[0xFFFFFFFFu32; 16], &[-1i32; 16])?;
                }
            }
            RPC_TAG_KV_IMPORT_STAGING => {
                handle_worker_kv_import_staging(&mut rpc, &mut runner, kv_rdma.as_ref())?;
            }
            RPC_TAG_KV_IMPORT_LOCAL_PAGES => {
                handle_worker_kv_import_local_pages(&mut rpc, &mut runner, kv_rdma.as_ref())?;
            }
            RPC_TAG_STEP_TOKENS => {
                handle_worker_step_tokens(
                    rank, h, v_local, vmax, &mut rpc, &mut runner, local_embed_host.as_deref(),
                    &mut local_engram, &mut slot_ids, &mut positions, &mut token_ids_rx,
                    &mut ctx4_flat_rx, &mut next_ctx4_flat_rx, &mut embed_bf16, &engram_bf16, &mut logits_buf,
                )?;
            }
            RPC_TAG_STEP_TOKENS_COMPACT => {
                handle_worker_step_tokens_compact(
                    rank, h, v_local, vmax, &mut rpc, &mut runner, local_embed_host.as_deref(),
                    &mut local_engram, &mut slot_ids, &mut positions, &mut token_ids_rx,
                    &mut next_ctx4_flat_rx, &mut embed_bf16, &engram_bf16, &mut logits_buf,
                )?;
            }
            RPC_TAG_DRAFT_DSPARK_LOCAL => {
                handle_worker_draft_dspark_local(
                    h, vmax, noise_tok, &mut rpc, &mut runner, local_embed_host.as_deref(),
                    &mut slot_ids, &mut win_start, &mut win_count, &mut prev_toks, &mut positions, &mut embed_bf16,
                )?;
            }
            RPC_TAG_WARM_ENGRAM_L1 => {
                handle_worker_warm_engram_l1(&mut rpc, local_engram.as_ref(), &mut ctx4_flat_rx)?;
            }
            RPC_TAG_VERIFY_SPEC_STEP => {
                handle_worker_verify_spec_step(
                    h, vmax, &mut rpc, &mut runner, local_embed_host.as_deref(),
                    &mut local_engram, &mut slot_ids, &mut positions, &mut token_ids_rx,
                    &mut ctx4_flat_rx, &mut embed_bf16, &engram_bf16,
                )?;
            }
            RPC_TAG_HEARTBEAT => {
                rpc.write_all(&[0xAC])?;
            }
            RPC_TAG_SHUTDOWN => {
                eprintln!("[NaiZi Rank {}] Clean shutdown.", rank);
                break;
            }
            tag => bail!("Unknown binary RPC tag: {}", tag),
        }
    }
    Ok(())
}

fn handle_worker_kv_import_staging(
    rpc: &mut BufferedRpc,
    runner: &mut LocalGpuRunner,
    kv_rdma: Option<&KvRdmaTransport>,
) -> Result<()> {
    let slot_id = read_i32(rpc)?;
    let seq_len = read_u32(rpc)? as usize;
    let kvr = kv_rdma.ok_or_else(|| anyhow::anyhow!("KV RDMA pool not initialized on worker"))?;
    runner.exec_import_slot_kv(slot_id, seq_len, kvr.staging_ptr(), kvr.staging_dev_ptr())?;
    rpc.write_all(&[0xB5u8])?;
    Ok(())
}

fn handle_worker_kv_import_local_pages(
    rpc: &mut BufferedRpc,
    runner: &mut LocalGpuRunner,
    kv_rdma: Option<&KvRdmaTransport>,
) -> Result<()> {
    let slot_id = read_i32(rpc)?;
    let seq_len = read_u32(rpc)? as usize;
    let total_bytes = read_u32(rpc)? as usize;
    let num_pages = read_u32(rpc)? as usize;
    let mut pages = Vec::with_capacity(num_pages);
    for _ in 0..num_pages {
        pages.push(read_u32(rpc)?);
    }
    let kvr = kv_rdma.ok_or_else(|| anyhow::anyhow!("KV RDMA pool not initialized on worker"))?;
    kvr.copy_local_pages_to_staging(&pages, total_bytes);
    runner.exec_import_slot_kv(slot_id, seq_len, kvr.staging_ptr(), kvr.staging_dev_ptr())?;
    rpc.write_all(&[0xB5u8])?;
    Ok(())
}

fn handle_worker_warm_engram_l1(
    rpc: &mut BufferedRpc,
    local_engram: Option<&AsyncEngramWorker>,
    ctx4_flat_rx: &mut Vec<i32>,
) -> Result<()> {
    let n = read_u32(rpc)? as usize;
    if n > 0 {
        read_i32_vec(rpc, ctx4_flat_rx, n * 4)?;
        if let Some(eng) = local_engram {
            // SAFETY: `ctx4_flat_rx` has `n * 4` contiguous i32s with alignment >= 4.
            let ctx4_slice: &[[i32; 4]] = unsafe {
                std::slice::from_raw_parts(ctx4_flat_rx.as_ptr() as *const [i32; 4], n)
            };
            eng.warm_l1_async(ctx4_slice.to_vec());
        }
    }
    Ok(())
}

fn handle_worker_draft_dspark_local(
    h: usize,
    vmax: i32,
    noise_tok: i32,
    rpc: &mut BufferedRpc,
    runner: &mut LocalGpuRunner,
    local_embed_host: Option<&[u16]>,
    slot_ids: &mut Vec<i32>,
    win_start: &mut Vec<i32>,
    win_count: &mut Vec<i32>,
    prev_toks: &mut Vec<i32>,
    positions: &mut Vec<i32>,
    embed_bf16: &mut Vec<u16>,
) -> Result<()> {
    let b = read_u32(rpc)? as usize;
    let blk = read_i32(rpc)?;
    let k = read_i32(rpc)?;
    let chain_mode = read_i32(rpc)?;
    let use_cuda_graph = read_u8(rpc)? != 0;
    let mut sp_vec = Vec::with_capacity(b);
    for _ in 0..b {
        sp_vec.push(DsparkSampleParams {
            seed: read_u64(rpc)?,
            base_pos: read_i32(rpc)?,
            inv_temp: f32::from_bits(read_u32(rpc)?),
            top_p: f32::from_bits(read_u32(rpc)?),
            top_k: read_i32(rpc)?,
            q_scale: f32::from_bits(read_u32(rpc)?),
            emc_mode: read_i32(rpc)?,
        });
    }
    let blk_u = blk as usize;
    let m_d = b * blk_u;
    read_i32_vec(rpc, slot_ids, b)?;
    read_i32_vec(rpc, win_start, b)?;
    read_i32_vec(rpc, win_count, b)?;
    read_i32_vec(rpc, prev_toks, b)?;
    read_i32_vec(rpc, positions, m_d)?;
    let emb_host = local_embed_host
        .ok_or_else(|| anyhow::anyhow!("RPC_TAG_DRAFT_DSPARK_LOCAL requires local embed_host on worker"))?;
    embed_bf16.resize(m_d * h, 0);
    let nt = noise_tok.clamp(0, vmax) as usize;
    for bi in 0..b {
        let t0 = prev_toks[bi].clamp(0, vmax) as usize;
        for j in 0..blk_u {
            let t = if j == 0 { t0 } else { nt };
            let dst_row = bi * blk_u + j;
            embed_bf16[dst_row * h..(dst_row + 1) * h]
                .copy_from_slice(&emb_host[t * h..(t + 1) * h]);
        }
    }
    runner.exec_draft_dspark(
        slot_ids, win_start, win_count, positions, prev_toks,
        &embed_bf16[..m_d * h], blk, k, chain_mode, use_cuda_graph, &sp_vec, None, None, None,
    )
}

fn handle_worker_verify_spec_step(
    h: usize,
    vmax: i32,
    rpc: &mut BufferedRpc,
    runner: &mut LocalGpuRunner,
    local_embed_host: Option<&[u16]>,
    local_engram: &mut Option<AsyncEngramWorker>,
    slot_ids: &mut Vec<i32>,
    positions: &mut Vec<i32>,
    token_ids_rx: &mut Vec<i32>,
    ctx4_flat_rx: &mut Vec<i32>,
    embed_bf16: &mut Vec<u16>,
    engram_bf16: &[Vec<u16>; 2],
) -> Result<()> {
    let m = read_u32(rpc)? as usize;
    let flags = read_u8(rpc)?;
    let use_engram = (flags & 1) != 0;
    let use_cuda_graph = (flags & 2) != 0;
    let head_mode = HeadMode::from_u8((flags >> 2) & 7)?;
    let has_tree = (flags & 32) != 0;
    let split_l0_engram = (flags & 128) != 0;

    let n_snap = read_u32(rpc)? as usize;
    let mut snap_items = Vec::with_capacity(n_snap);
    for _ in 0..n_snap {
        let sl = read_i32(rpc)?;
        let bp = read_i32(rpc)?;
        let cnt = read_i32(rpc)?;
        snap_items.push((sl, bp, cnt));
    }
    let tree_spec = if has_tree {
        let t_sl = read_i32(rpc)?;
        let t_bp = read_i32(rpc)?;
        let t_ka = read_i32(rpc)?;
        let t_kb = read_i32(rpc)?;
        let mut mask_16 = [0xFFFFFFFFu32; 16];
        let mut b_idx_16 = [-1i32; 16];
        for mv in mask_16.iter_mut() { *mv = read_u32(rpc)?; }
        for bi in b_idx_16.iter_mut() { *bi = read_i32(rpc)?; }
        Some((t_sl, t_bp, t_ka, t_kb, mask_16, b_idx_16))
    } else {
        None
    };
    read_i32_vec(rpc, slot_ids, m)?;
    read_i32_vec(rpc, positions, m)?;
    read_i32_vec(rpc, token_ids_rx, m)?;
    if use_engram {
        read_i32_vec(rpc, ctx4_flat_rx, m * 4)?;
    }

    let emb_host = local_embed_host
        .ok_or_else(|| anyhow::anyhow!("RPC_TAG_VERIFY_SPEC_STEP requires local embed_host on worker"))?;
    if split_l0_engram && use_engram && matches!(head_mode, HeadMode::AllRowsArgmax | HeadMode::AllRowsTop64) {
        let eng = local_engram
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("RPC_TAG_VERIFY_SPEC_STEP split_l0_engram missing local Engram"))?;
        // Start L1/L14 Engram NVMe fetch FIRST so it overlaps tree_set + snapshot_kv + gather_embed + Layer 0!
        // SAFETY: `ctx4_flat_rx` has `m * 4` contiguous i32s with alignment >= 4.
        let ctx4_slice: &[[i32; 4]] = unsafe {
            std::slice::from_raw_parts(ctx4_flat_rx.as_ptr() as *const [i32; 4], m)
        };
        eng.start_split_l1_l14(ctx4_slice.to_vec());
        if let Some((t_sl, t_bp, t_ka, t_kb, ref mask_16, ref b_idx_16)) = tree_spec {
            runner.exec_set_tree_spec(true, t_sl, t_bp, t_ka, t_kb, mask_16, b_idx_16)?;
        }
        for &(sl, bp, cnt) in &snap_items {
            runner.exec_snapshot_kv(sl, bp, cnt)?;
        }
        embed_bf16.resize(m * h, 0);
        gather_embed_local(&mut embed_bf16[..m * h], emb_host, h, vmax, &token_ids_rx[..m]);
        let eng_bufs = match head_mode {
            HeadMode::AllRowsTop64 if runner.weights.world_size == 4 && runner.rdma.is_some() => {
                // TP4 Ring-4 RDMA AllGather delivers all 4 ranks' Top64 straight to Rank 0 GPU — zero worker D2H/TCP!
                let (bufs, _, _) = runner.exec_step_split_engram(
                    slot_ids, positions, embed_bf16.as_ptr(), use_cuda_graph,
                    HeadMode::AllRowsTop64, None, None,
                    || eng.recv_split_layer(),
                )?;
                bufs
            }
            HeadMode::AllRowsTop64 => {
                let mut t64 = vec![ValIdPair::default(); m * 64];
                let (bufs, _, _) = runner.exec_step_split_engram(
                    slot_ids, positions, embed_bf16.as_ptr(), use_cuda_graph,
                    HeadMode::AllRowsTop64, None, Some(&mut t64),
                    || eng.recv_split_layer(),
                )?;
                // SAFETY: `ValIdPair` is `#[repr(C)]` POD.
                let raw = unsafe { std::slice::from_raw_parts(t64.as_ptr() as *const u8, t64.len() * std::mem::size_of::<ValIdPair>()) };
                rpc.write_all(raw)?;
                bufs
            }
            _ => {
                let (bufs, _, _) = runner.exec_step_split_engram(
                    slot_ids, positions, embed_bf16.as_ptr(), use_cuda_graph,
                    HeadMode::AllRowsArgmax, None, None,
                    || eng.recv_split_layer(),
                )?;
                bufs
            }
        };
        eng.recycle(eng_bufs);
        return Ok(());
    }

    if let Some((t_sl, t_bp, t_ka, t_kb, ref mask_16, ref b_idx_16)) = tree_spec {
        runner.exec_set_tree_spec(true, t_sl, t_bp, t_ka, t_kb, mask_16, b_idx_16)?;
    }
    for &(sl, bp, cnt) in &snap_items {
        runner.exec_snapshot_kv(sl, bp, cnt)?;
    }
    embed_bf16.resize(m * h, 0);
    gather_embed_local(&mut embed_bf16[..m * h], emb_host, h, vmax, &token_ids_rx[..m]);
    let mut local_eng_opt: Option<[Vec<u16>; 2]> = None;
    let engram_ref: &[Vec<u16>; 2] = if use_engram {
        let eng = local_engram
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("RPC_TAG_VERIFY_SPEC_STEP requested Engram but worker has none"))?;
        // SAFETY: `ctx4_flat_rx` has `m * 4` contiguous i32s with alignment >= 4.
        let ctx4_slice: &[[i32; 4]] = unsafe {
            std::slice::from_raw_parts(ctx4_flat_rx.as_ptr() as *const [i32; 4], m)
        };
        let (full, _) = eng.take_or_fetch(ctx4_slice);
        &*local_eng_opt.insert(full)
    } else {
        engram_bf16
    };
    if head_mode == HeadMode::AllRowsTop64 {
        if runner.weights.world_size == 4 && runner.rdma.is_some() {
            runner.exec_step(slot_ids, positions, &embed_bf16[..m * h], engram_ref, use_engram, use_cuda_graph, HeadMode::AllRowsTop64, -1, 0, None, None)?;
        } else {
            let mut t64 = vec![ValIdPair::default(); m * 64];
            runner.exec_step_top64(slot_ids, positions, &embed_bf16[..m * h], engram_ref, use_engram, use_cuda_graph, &mut t64)?;
            // SAFETY: `ValIdPair` is `#[repr(C)]` POD.
            let raw = unsafe { std::slice::from_raw_parts(t64.as_ptr() as *const u8, t64.len() * std::mem::size_of::<ValIdPair>()) };
            rpc.write_all(raw)?;
        }
    } else {
        runner.exec_step(slot_ids, positions, &embed_bf16[..m * h], engram_ref, use_engram, use_cuda_graph, head_mode, -1, 0, None, None)?;
    }
    if let (Some(eng), Some(full)) = (local_engram.as_ref(), local_eng_opt) {
        eng.recycle(full);
    }
    Ok(())
}

fn handle_worker_step_tokens(
    rank: usize,
    h: usize,
    v_local: usize,
    vmax: i32,
    rpc: &mut BufferedRpc,
    runner: &mut LocalGpuRunner,
    local_embed_host: Option<&[u16]>,
    local_engram: &mut Option<AsyncEngramWorker>,
    slot_ids: &mut Vec<i32>,
    positions: &mut Vec<i32>,
    token_ids_rx: &mut Vec<i32>,
    ctx4_flat_rx: &mut Vec<i32>,
    next_ctx4_flat_rx: &mut Vec<i32>,
    embed_bf16: &mut Vec<u16>,
    engram_bf16: &[Vec<u16>; 2],
    logits_buf: &mut [f32],
) -> Result<()> {
    let m = read_u32(rpc)? as usize;
    let flags = read_u8(rpc)?;
    let yoco_keep = read_i32(rpc)?;
    let yoco_swa_min_pos = read_i32(rpc)?;
    let use_engram = (flags & 1) != 0;
    let use_cuda_graph = (flags & 2) != 0;
    let head_mode = HeadMode::from_u8((flags >> 2) & 7)?;
    let has_next_pf = (flags & 32) != 0;
    let next_is_sp4 = (flags & 64) != 0;
    let split_l0_engram = (flags & 128) != 0;
    read_i32_vec(rpc, slot_ids, m)?;
    read_i32_vec(rpc, positions, m)?;
    read_i32_vec(rpc, token_ids_rx, m)?;
    if use_engram {
        read_i32_vec(rpc, ctx4_flat_rx, m * 4)?;
    }
    let next_m = if has_next_pf {
        let nm = read_u32(rpc)? as usize;
        read_i32_vec(rpc, next_ctx4_flat_rx, nm * 4)?;
        nm
    } else {
        0
    };
    let single_slot = slot_ids.first().map(|&s0| slot_ids.iter().all(|&x| x == s0)).unwrap_or(false);
    let has_sp4 = runner.weights.layers.first().map(|l| l.sp4_full.is_some()).unwrap_or(false);
    let sp4_staged = will_sp4_prefill(
        runner.weights.world_size,
        has_sp4,
        runner.rdma.is_some(),
        runner.weights.layer_start,
        m as i32,
        yoco_keep,
        single_slot,
        head_mode == HeadMode::PrefillOnly,
    );
    let (r_start, stage_rows) = if sp4_staged {
        let m_q = m / 4;
        (rank * m_q, m_q)
    } else {
        (0, m)
    };
    let emb_host = local_embed_host
        .ok_or_else(|| anyhow::anyhow!("RPC_TAG_STEP_TOKENS requires local embed_host on worker"))?;
    if split_l0_engram && use_engram && !sp4_staged && matches!(head_mode, HeadMode::AllRowsArgmax | HeadMode::AllRowsTop64) {
        let eng = local_engram
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("RPC_TAG_STEP_TOKENS split_l0_engram requested but worker has no local Engram"))?;
        // SAFETY: `ctx4_flat_rx` has `m * 4` contiguous i32s with alignment >= 4.
        let ctx4_slice: &[[i32; 4]] = unsafe {
            std::slice::from_raw_parts(ctx4_flat_rx.as_ptr() as *const [i32; 4], m)
        };
        eng.start_split_l1_l14(ctx4_slice.to_vec());
        embed_bf16.resize(m * h, 0);
        gather_embed_local(&mut embed_bf16[..m * h], emb_host, h, vmax, &token_ids_rx[..m]);
        let eng_bufs = match head_mode {
            HeadMode::AllRowsTop64 if runner.weights.world_size == 4 && runner.rdma.is_some() => {
                // TP4 Ring-4 RDMA AllGather delivers all 4 ranks' Top64 straight to Rank 0 GPU — zero worker D2H/TCP!
                let (bufs, _, _) = runner.exec_step_split_engram(
                    slot_ids, positions, embed_bf16.as_ptr(), use_cuda_graph,
                    HeadMode::AllRowsTop64, None, None,
                    || eng.recv_split_layer(),
                )?;
                bufs
            }
            HeadMode::AllRowsTop64 => {
                let mut t64 = vec![ValIdPair::default(); m * 64];
                let (bufs, _, _) = runner.exec_step_split_engram(
                    slot_ids, positions, embed_bf16.as_ptr(), use_cuda_graph,
                    HeadMode::AllRowsTop64, None, Some(&mut t64),
                    || eng.recv_split_layer(),
                )?;
                // SAFETY: `ValIdPair` is `#[repr(C)]` POD.
                let raw = unsafe { std::slice::from_raw_parts(t64.as_ptr() as *const u8, t64.len() * std::mem::size_of::<ValIdPair>()) };
                rpc.write_all(raw)?;
                bufs
            }
            _ => {
                let (bufs, _, _) = runner.exec_step_split_engram(
                    slot_ids, positions, embed_bf16.as_ptr(), use_cuda_graph,
                    HeadMode::AllRowsArgmax, None, None,
                    || eng.recv_split_layer(),
                )?;
                bufs
            }
        };
        eng.recycle(eng_bufs);
        return Ok(());
    }
    embed_bf16.resize(stage_rows * h, 0);
    gather_embed_local(&mut embed_bf16[..stage_rows * h], emb_host, h, vmax, &token_ids_rx[r_start..r_start + stage_rows]);
    let mut local_eng_opt: Option<[Vec<u16>; 2]> = None;
    let engram_ref: &[Vec<u16>; 2] = if use_engram {
        let eng = local_engram
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("RPC_TAG_STEP_TOKENS requested Engram but worker has no local Engram"))?;
        // SAFETY: `ctx4_flat_rx` has `m * 4` contiguous i32s with alignment >= 4.
        let ctx4_slice: &[[i32; 4]] = unsafe {
            std::slice::from_raw_parts(ctx4_flat_rx.as_ptr() as *const [i32; 4], m)
        };
        let (full, _) = eng.take_or_fetch(&ctx4_slice[r_start..r_start + stage_rows]);
        if next_m > 0 {
            // Kick off next chunk's NVMe Engram prefetch BEFORE launching this chunk on GPU!
            // SAFETY: `next_ctx4_flat_rx` has `next_m * 4` contiguous i32s with alignment >= 4.
            let next_slice: &[[i32; 4]] = unsafe {
                std::slice::from_raw_parts(next_ctx4_flat_rx.as_ptr() as *const [i32; 4], next_m)
            };
            let (nr_start, n_rows) = if next_is_sp4 {
                let nm_q = next_m / 4;
                (rank * nm_q, nm_q)
            } else {
                (0, next_m)
            };
            let nxt_vec = next_slice[nr_start..nr_start + n_rows].to_vec();
            if m < 128 && next_is_sp4 && next_m >= 1024 {
                eng.prefetch_split_l1_l14(nxt_vec);
            } else {
                eng.prefetch(nxt_vec);
            }
        }
        local_eng_opt = Some(full);
        local_eng_opt.as_ref().unwrap_or(engram_bf16)
    } else {
        engram_bf16
    };
    let eng0_ptr = if use_engram { engram_ref[0].as_ptr() } else { std::ptr::null() };
    let eng1_ptr = if use_engram { engram_ref[1].as_ptr() } else { std::ptr::null() };
    match head_mode {
        HeadMode::LastLogits => {
            runner.exec_step_ptrs(slot_ids, positions, embed_bf16.as_ptr(), eng0_ptr, eng1_ptr, use_engram, use_cuda_graph, head_mode, yoco_keep, yoco_swa_min_pos, sp4_staged, Some(&mut logits_buf[..v_local]), None)?;
            write_f32_slice(rpc, &logits_buf[..v_local])?;
        }
        HeadMode::AllRowsLogits => {
            if m * v_local > logits_buf.len() {
                bail!("AllRowsLogits m={} exceeds worker logits buffer capacity", m);
            }
            runner.exec_step_ptrs(slot_ids, positions, embed_bf16.as_ptr(), eng0_ptr, eng1_ptr, use_engram, use_cuda_graph, head_mode, yoco_keep, yoco_swa_min_pos, sp4_staged, Some(&mut logits_buf[..m * v_local]), None)?;
            write_f32_slice(rpc, &logits_buf[..m * v_local])?;
        }
        HeadMode::AllRowsTop64 => {
            if sp4_staged || m * h > embed_bf16.len() {
                bail!("AllRowsTop64 invalid staging (sp4_staged={}, m={}, embed_len={})", sp4_staged, m, embed_bf16.len());
            }
            if runner.weights.world_size == 4 && runner.rdma.is_some() {
                runner.exec_step_ptrs(slot_ids, positions, embed_bf16.as_ptr(), eng0_ptr, eng1_ptr, use_engram, use_cuda_graph, HeadMode::AllRowsTop64, yoco_keep, yoco_swa_min_pos, false, None, None)?;
            } else {
                let mut t64 = vec![ValIdPair::default(); m * 64];
                runner.exec_step_top64(slot_ids, positions, &embed_bf16[..m * h], engram_ref, use_engram, use_cuda_graph, &mut t64)?;
                // SAFETY: `ValIdPair` is `#[repr(C)]` POD.
                let raw = unsafe { std::slice::from_raw_parts(t64.as_ptr() as *const u8, t64.len() * std::mem::size_of::<ValIdPair>()) };
                rpc.write_all(raw)?;
            }
        }
        HeadMode::AllRowsArgmax | HeadMode::PrefillOnly => {
            runner.exec_step_ptrs(slot_ids, positions, embed_bf16.as_ptr(), eng0_ptr, eng1_ptr, use_engram, use_cuda_graph, head_mode, yoco_keep, yoco_swa_min_pos, sp4_staged, None, None)?;
        }
    }
    if let (Some(eng), Some(old)) = (local_engram.as_ref(), local_eng_opt) {
        eng.recycle(old);
    }
    Ok(())
}

fn handle_worker_step_tokens_compact(
    rank: usize,
    h: usize,
    v_local: usize,
    vmax: i32,
    rpc: &mut BufferedRpc,
    runner: &mut LocalGpuRunner,
    local_embed_host: Option<&[u16]>,
    local_engram: &mut Option<AsyncEngramWorker>,
    slot_ids: &mut Vec<i32>,
    positions: &mut Vec<i32>,
    token_ids_rx: &mut Vec<i32>,
    next_ctx4_flat_rx: &mut Vec<i32>,
    embed_bf16: &mut Vec<u16>,
    engram_bf16: &[Vec<u16>; 2],
    logits_buf: &mut [f32],
) -> Result<()> {
    let t_rx0 = std::time::Instant::now();
    let m = read_u32(rpc)? as usize;
    let flags = read_u8(rpc)?;
    let yoco_keep = read_i32(rpc)?;
    let yoco_swa_min_pos = read_i32(rpc)?;
    let slot0 = read_i32(rpc)?;
    let start_pos = read_i32(rpc)?;
    let stage_rows = read_u32(rpc)? as usize;
    let use_engram = (flags & 1) != 0;
    let use_cuda_graph = (flags & 2) != 0;
    let head_mode = HeadMode::from_u8((flags >> 2) & 7)?;
    let has_next_pf = (flags & 32) != 0;
    let split_l0_engram = (flags & 128) != 0;
    let mut pre3 = [0i32; 3];
    for p in &mut pre3 {
        *p = read_i32(rpc)?;
    }
    read_i32_vec(rpc, token_ids_rx, stage_rows)?;
    let mut next_pre3 = [0i32; 3];
    let mut next_rows = 0usize;
    if has_next_pf {
        let _next_m = read_u32(rpc)? as usize;
        next_rows = read_u32(rpc)? as usize;
        for p in &mut next_pre3 {
            *p = read_i32(rpc)?;
        }
        read_i32_vec(rpc, next_ctx4_flat_rx, next_rows)?;
    }
    let rx_ms = t_rx0.elapsed().as_secs_f64() * 1000.0;

    slot_ids.clear();
    slot_ids.resize(m, slot0);
    positions.clear();
    positions.reserve(m);
    for i in 0..m {
        positions.push(start_pos + i as i32);
    }

    // Kick off SplitL1L14 Engram NVMe fetch FIRST (matching Rank 0) so NVMe overlaps gather_embed_local + L0!
    if split_l0_engram && use_engram {
        let eng = local_engram
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("split_l0_engram requested but worker has no local Engram"))?;
        let mut my_ctx4 = Vec::<[i32; 4]>::with_capacity(stage_rows);
        let mut h1 = pre3[2];
        let mut h2 = pre3[1];
        let mut h3 = pre3[0];
        for &t in &token_ids_rx[..stage_rows] {
            my_ctx4.push([t, h1, h2, h3]);
            h3 = h2;
            h2 = h1;
            h1 = t;
        }
        eng.start_split_l1_l14(my_ctx4);
        let t_emb = std::time::Instant::now();
        let emb_host = local_embed_host
            .ok_or_else(|| anyhow::anyhow!("RPC_TAG_STEP_TOKENS_COMPACT requires local embed_host on worker"))?;
        embed_bf16.resize(stage_rows * h, 0);
        gather_embed_local(&mut embed_bf16[..stage_rows * h], emb_host, h, vmax, &token_ids_rx[..stage_rows]);
        let _emb_ms = t_emb.elapsed().as_secs_f64() * 1000.0;
        let _ = rx_ms;
        runner.exec_split_l0_start(slot_ids, positions, embed_bf16.as_ptr(), yoco_keep, yoco_swa_min_pos, true)?;
        let e0 = eng.recv_split_layer()?;
        runner.exec_split_l0_mid(m, e0.as_ptr(), yoco_keep, yoco_swa_min_pos, true)?;
        let e1 = eng.recv_split_layer()?;
        if has_next_pf && next_rows > 0 {
            let mut nxt_ctx4 = Vec::<[i32; 4]>::with_capacity(next_rows);
            let mut nh1 = next_pre3[2];
            let mut nh2 = next_pre3[1];
            let mut nh3 = next_pre3[0];
            for &t in &next_ctx4_flat_rx[..next_rows] {
                nxt_ctx4.push([t, nh1, nh2, nh3]);
                nh3 = nh2;
                nh2 = nh1;
                nh1 = t;
            }
            eng.prefetch(nxt_ctx4);
        }
        if head_mode == HeadMode::LastLogits {
            runner.exec_split_l0_finish_with_head(
                m, e1.as_ptr(), yoco_keep, yoco_swa_min_pos, true,
                head_mode, Some(&mut logits_buf[..v_local]), None::<fn() -> Result<()>>,
            )?;
            write_f32_slice(rpc, &logits_buf[..v_local])?;
        } else {
            runner.exec_split_l0_finish_with_head(
                m, e1.as_ptr(), yoco_keep, yoco_swa_min_pos, true,
                head_mode, None, None::<fn() -> Result<()>>,
            )?;
        }
        eng.recycle([e0, e1]);
        return Ok(());
    }

    let t_emb = std::time::Instant::now();
    let emb_host = local_embed_host
        .ok_or_else(|| anyhow::anyhow!("RPC_TAG_STEP_TOKENS_COMPACT requires local embed_host on worker"))?;
    embed_bf16.resize(stage_rows * h, 0);
    gather_embed_local(&mut embed_bf16[..stage_rows * h], emb_host, h, vmax, &token_ids_rx[..stage_rows]);
    let emb_ms = t_emb.elapsed().as_secs_f64() * 1000.0;

    let t_eng = std::time::Instant::now();
    let mut local_eng_opt: Option<[Vec<u16>; 2]> = None;
    let engram_ref: &[Vec<u16>; 2] = if use_engram {
        let eng = local_engram
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("RPC_TAG_STEP_TOKENS_COMPACT requested Engram but worker has no local Engram"))?;
        let mut my_ctx4 = Vec::<[i32; 4]>::with_capacity(stage_rows);
        let mut h1 = pre3[2];
        let mut h2 = pre3[1];
        let mut h3 = pre3[0];
        for &t in &token_ids_rx[..stage_rows] {
            my_ctx4.push([t, h1, h2, h3]);
            h3 = h2;
            h2 = h1;
            h1 = t;
        }
        let (full, _) = eng.take_or_fetch(&my_ctx4);
        if has_next_pf && next_rows > 0 {
            let mut nxt_ctx4 = Vec::<[i32; 4]>::with_capacity(next_rows);
            let mut nh1 = next_pre3[2];
            let mut nh2 = next_pre3[1];
            let mut nh3 = next_pre3[0];
            for &t in &next_ctx4_flat_rx[..next_rows] {
                nxt_ctx4.push([t, nh1, nh2, nh3]);
                nh3 = nh2;
                nh2 = nh1;
                nh1 = t;
            }
            eng.prefetch(nxt_ctx4);
        }
        local_eng_opt = Some(full);
        local_eng_opt.as_ref().unwrap_or(engram_bf16)
    } else {
        engram_bf16
    };
    let eng_ms = t_eng.elapsed().as_secs_f64() * 1000.0;
    if std::env::var("NAIZI_PROFILE").map(|v| v == "1").unwrap_or(false) {
        eprintln!("[W-PREP r={} M={}] rx={:.1}ms emb={:.1}ms eng={:.1}ms", rank, m, rx_ms, emb_ms, eng_ms);
    }

    let eng0_ptr = if use_engram { engram_ref[0].as_ptr() } else { std::ptr::null() };
    let eng1_ptr = if use_engram { engram_ref[1].as_ptr() } else { std::ptr::null() };
    match head_mode {
        HeadMode::LastLogits => {
            runner.exec_step_ptrs(slot_ids, positions, embed_bf16.as_ptr(), eng0_ptr, eng1_ptr, use_engram, use_cuda_graph, head_mode, yoco_keep, yoco_swa_min_pos, true, Some(&mut logits_buf[..v_local]), None)?;
            write_f32_slice(rpc, &logits_buf[..v_local])?;
        }
        HeadMode::AllRowsLogits => {
            runner.exec_step_ptrs(slot_ids, positions, embed_bf16.as_ptr(), eng0_ptr, eng1_ptr, use_engram, use_cuda_graph, head_mode, yoco_keep, yoco_swa_min_pos, true, Some(&mut logits_buf[..m * v_local]), None)?;
            write_f32_slice(rpc, &logits_buf[..m * v_local])?;
        }
        HeadMode::AllRowsTop64 => {
            let mut t64 = vec![ValIdPair::default(); m * 64];
            runner.exec_step_top64(slot_ids, positions, &embed_bf16[..stage_rows * h], engram_ref, use_engram, use_cuda_graph, &mut t64)?;
            // SAFETY: `ValIdPair` is `#[repr(C)]` POD.
            let raw = unsafe { std::slice::from_raw_parts(t64.as_ptr() as *const u8, t64.len() * std::mem::size_of::<ValIdPair>()) };
            rpc.write_all(raw)?;
        }
        HeadMode::AllRowsArgmax | HeadMode::PrefillOnly => {
            runner.exec_step_ptrs(slot_ids, positions, embed_bf16.as_ptr(), eng0_ptr, eng1_ptr, use_engram, use_cuda_graph, head_mode, yoco_keep, yoco_swa_min_pos, true, None, None)?;
        }
    }
    if let (Some(eng), Some(old)) = (local_engram.as_ref(), local_eng_opt) {
        eng.recycle(old);
    }
    Ok(())
}
