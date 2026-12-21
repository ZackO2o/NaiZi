//! Generic N-Rank Worker Daemon (`run_worker` + `run_rank1_worker` compatibility alias).

use crate::loader::recv_full_model_rank1;
use crate::rpc::*;
use crate::runner::LocalGpuRunner;
use crate::scratch::{rdma_poller_core, HeadMode, MAX_HEAD_ROWS, PP2_ACT_BUF_STRIDE};
use anyhow::{bail, Context, Result};
use naizi_core::FatalWatchdog;
use naizi_fabric::{add_port_offset, DualRailRdmaAllReduce};
use naizi_ffi::*;
use naizi_kv::{KvRdmaTransport, KvSnapshotLayout, Pp2LocalL2Pool};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::time::Duration;

/// Backward-compatible Rank-1 worker entry point (delegates to generic `run_worker`).
pub fn run_rank1_worker(
    ctrl_master_addr: &str,
    rdma_master_addr: &str,
    rail_devs: &[String],
    gid_indices: &[i32],
    max_m: usize,
    max_slots: usize,
    max_comp_len: usize,
    has_fp8_overlay: bool,
) -> Result<()> {
    run_worker(1, 2, ctrl_master_addr, rdma_master_addr, rail_devs, gid_indices, max_m, max_slots, max_comp_len, has_fp8_overlay)
}

/// Generic N-rank worker daemon (`rank in 1..world_size`).
pub fn run_worker(
    rank: usize,
    world_size: usize,
    ctrl_master_addr: &str,
    rdma_master_addr: &str,
    rail_devs: &[String],
    gid_indices: &[i32],
    max_m: usize,
    max_slots: usize,
    max_comp_len: usize,
    has_fp8_overlay: bool,
) -> Result<()> {
    if rank == 0 || rank >= world_size {
        anyhow::bail!("Worker rank {} invalid for world_size {}", rank, world_size);
    }
    // SAFETY: All device pointers, stream handles, and dimensions are validated for the active CUDA context.
    cuda_check(unsafe { cudaSetDevice(0) }, "cudaSetDevice(0)")?;

    let mut rpc = {
        let mut conn = None;
        for attempt in 0..300 {
            match TcpStream::connect(ctrl_master_addr) {
                Ok(s) => { conn = Some(s); break; }
                Err(_) if attempt < 299 => std::thread::sleep(Duration::from_millis(200)),
                Err(e) => return Err(e).with_context(|| format!("Rank 1 failed connecting {}", ctrl_master_addr)),
            }
        }
        conn.ok_or_else(|| anyhow::anyhow!("Worker {} connect exhausted retries", rank))?
    };
    rpc.set_nodelay(true)?;
    eprintln!("[NaiZi Rank 1] Connected to Rank 0 at {}! Receiving arenas over 200GbE...", ctrl_master_addr);

    let (cfg, weights) = recv_full_model_rank1(&mut rpc)?;
    let is_pp2 = weights.layer_start > 0;
    let h = cfg.text_config.hidden_size;
    let v_local = weights.vocab_local;
    let kv_pool_enabled = std::env::var("NAIZI_KV_POOL").map(|v| v != "0").unwrap_or(true);
    let min_ratio = cfg.text_config.compress_ratios.iter().copied().filter(|&r| r > 0).min().unwrap_or(1);
    let max_ctx_len = max_comp_len * min_ratio;

    let (mut runner, kv_rdma, pp2_pipe, mut pp2_kv) = if is_pp2 {
        let pipe = KvRdmaTransport::init(1, rdma_master_addr, rail_devs, gid_indices, 200)?;
        let runner = LocalGpuRunner::new(cfg, weights, None, max_m, max_slots, max_comp_len, has_fp8_overlay)?;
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
    } else {
        let max_payload = max_m.min(8192) * cfg.text_config.hidden_size * 2;
        let poller_core = rdma_poller_core();
        let wd = FatalWatchdog::new(true);
        let rdma = DualRailRdmaAllReduce::init_with_watchdog(rank, rdma_master_addr, rail_devs, gid_indices, max_payload, poller_core, Some(wd))?;
        let runner = LocalGpuRunner::new(cfg, weights, Some(rdma), max_m, max_slots, max_comp_len, has_fp8_overlay)?;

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

        eprintln!("[NaiZi Rank 1] READY & SERVING (Dual-Rail RoCE + Zero-Copy Binary RPC + A725 core {}, KV-Pool={})!", poller_core, kv_rdma.is_some());
        (runner, kv_rdma, None, None)
    };

    //Pre-allocated zero-allocation hot-path receive buffers!
    let mut slot_ids = Vec::<i32>::with_capacity(max_m);
    let mut positions = Vec::<i32>::with_capacity(max_m);
    let mut win_start = Vec::<i32>::with_capacity(MAX_HEAD_ROWS);
    let mut win_count = Vec::<i32>::with_capacity(MAX_HEAD_ROWS);
    let mut prev_toks = Vec::<i32>::with_capacity(MAX_HEAD_ROWS);
    let mut embed_bf16 = Vec::<u16>::with_capacity(max_m.min(1024) * h);
    let mut engram_bf16 = [Vec::<u16>::with_capacity(max_m.min(1024) * 6144), Vec::<u16>::with_capacity(max_m.min(1024) * 6144)];
    let mut logits_buf = vec![0.0f32; MAX_HEAD_ROWS * v_local];
    let mut argmax_buf = vec![0i32; MAX_HEAD_ROWS];
    let mut draft_out_buf = vec![0i32; MAX_HEAD_ROWS * 8];

    loop {
        match read_u8(&mut rpc)? {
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
                    if want_h2d_ack {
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
            RPC_TAG_ROLLBACK_KV_BATCH => {
                let n = read_u32(&mut rpc)? as usize;
                for _ in 0..n {
                    let sl = read_i32(&mut rpc)?;
                    let bp = read_i32(&mut rpc)?;
                    let nl = read_i32(&mut rpc)?;
                    let rc = read_i32(&mut rpc)?;
                    runner.exec_rollback_kv(sl, bp, nl, rc)?;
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
                let has_alt = read_u8(&mut rpc)? != 0;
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
            }
            RPC_TAG_KV_IMPORT_STAGING => {
                let slot_id = read_i32(&mut rpc)?;
                let seq_len = read_u32(&mut rpc)? as usize;
                if let Some(ref kvr) = kv_rdma {
                    runner.exec_import_slot_kv(slot_id, seq_len, kvr.staging_ptr(), kvr.staging_dev_ptr())?;
                }
                rpc.write_all(&[0xB5u8])?;
            }
            RPC_TAG_KV_IMPORT_LOCAL_PAGES => {
                let slot_id = read_i32(&mut rpc)?;
                let seq_len = read_u32(&mut rpc)? as usize;
                let total_bytes = read_u32(&mut rpc)? as usize;
                let num_pages = read_u32(&mut rpc)? as usize;
                let mut pages = Vec::with_capacity(num_pages);
                for _ in 0..num_pages {
                    pages.push(read_u32(&mut rpc)?);
                }
                if let Some(ref kvr) = kv_rdma {
                    kvr.copy_local_pages_to_staging(&pages, total_bytes);
                    runner.exec_import_slot_kv(slot_id, seq_len, kvr.staging_ptr(), kvr.staging_dev_ptr())?;
                }
                rpc.write_all(&[0xB5u8])?;
            }
            RPC_TAG_SHUTDOWN => {
                eprintln!("[NaiZi Rank 1] Clean shutdown.");
                break;
            }
            tag => bail!("Unknown binary RPC tag: {}", tag),
        }
    }
    Ok(())
}
