//! NaiZi EXL3 Safetensors Single-Slab GPU Arena Loader & Zero-Disk Rank-1 Streamer.
//!
//! Supports 2× NVIDIA DGX Spark GB10 (TP2 / PP2) for EXL3 checkpoints (`trellis`/`suh`/`svh`):
//! - Zero-fragmentation Single-Slab `GpuArena` per layer + immediate `MADV_DONTNEED` eviction.
//! - Zero-disk Rank 0 -> Rank 1 200GbE TCP single-slab streaming (`node1` needs 0 GiB local model disk).
//! - Optional full Block-32 FP8 replicated Engram WKV loading directly from NVMe shards.

use crate::loader::{
    f16_to_f32, stage_as_bf16, ArenaBuilder, CompressorGpuWeights, DsparkGpuWeights,
    EngramGpuWeights, EngramWkvWeight, Ep2Exl3Experts, Exl3Weight, Fp8Weight, FullModelGpuWeights,
    GpuArena, HeadWeight, IndexerGpuWeights, LayerGpuWeights, LinearWeight, NaiziEmbedHost,
    RoutedExpertsWeight, SafetensorsIndex, Sp2PeerAttnGpu, TensorMeta, WoBWeight,
};
use anyhow::{bail, Context, Result};
use libc::c_void;
use naizi_core::{f32_to_bf16_bits, ModelConfig};
use naizi_ffi::cudaMemGetInfo;
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::net::TcpStream;
#[cfg(unix)]
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::time::Instant;

#[derive(Clone, Copy, Serialize, Deserialize)]
struct Exl3Off {
    trellis_off: usize,
    suh_off: usize,
    svh_off: usize,
    k: i32,
    n: i32,
    rate_x2: i32,
    codebook: i32,
}

impl Exl3Off {
    fn resolve(&self, base: *mut u8) -> Exl3Weight {
        // SAFETY: Pointer and FFI invariants are upheld by the owning struct's lifecycle and bounds checks.
        unsafe {
            Exl3Weight {
                trellis: base.add(self.trellis_off) as *mut u16,
                suh: base.add(self.suh_off) as *mut c_void,
                svh: base.add(self.svh_off) as *mut c_void,
                k: self.k,
                n: self.n,
                rate_x2: self.rate_x2,
                codebook: self.codebook,
            }
        }
    }
}

#[derive(Clone, Copy, Serialize, Deserialize)]
enum WoBOff {
    Exl3(Exl3Off),
    Fp8(usize, usize, i32, i32),
}

#[derive(Clone, Copy, Serialize, Deserialize)]
struct CompressorOff {
    wkv: usize,
    wgate: Option<usize>,
    norm: usize,
}

#[derive(Clone, Copy, Serialize, Deserialize)]
struct IndexerOff {
    wq_b: Exl3Off,
    weights_proj: usize,
    wk: Option<usize>,
    k_norm: Option<usize>,
}

#[derive(Clone, Copy, Serialize, Deserialize)]
enum EngramWkvOff {
    Bf16(usize),
    Fp8(usize, usize),
}

#[derive(Clone, Copy, Serialize, Deserialize)]
struct EngramOff {
    wkv: EngramWkvOff,
    q_weight: usize,
    k_weight: usize,
}

#[derive(Clone, Serialize, Deserialize)]
struct Sp2PeerAttnOff {
    wq_b_off: Exl3Off,
    attn_sink_off: usize,
    wo_a_offs: Vec<Exl3Off>,
    wo_b_off: WoBOff,
}

#[derive(Serialize, Deserialize)]
struct LayerArenaLayout {
    attn_norm_off: usize,
    ffn_norm_off: usize,
    hc_attn_fn_off: usize,
    hc_attn_scale_off: usize,
    hc_attn_base_off: usize,
    hc_ffn_fn_off: usize,
    hc_ffn_scale_off: usize,
    hc_ffn_base_off: usize,
    wq_a_off: Exl3Off,
    q_norm_off: usize,
    wq_b_off: Exl3Off,
    wkv_off: Exl3Off,
    kv_norm_off: usize,
    attn_sink_off: usize,
    wo_a_offs: Vec<Exl3Off>,
    wo_b_off: WoBOff,
    sp2_peer_off: Option<Sp2PeerAttnOff>,
    compressor_off: Option<CompressorOff>,
    indexer_off: Option<IndexerOff>,
    engram_off: Option<EngramOff>,
    gate_w_off: usize,
    gate_bias_off: usize,
    gate_bias_vl_off: Option<usize>,
    sh_w1_off: Exl3Off,
    sh_w3_off: Exl3Off,
    sh_w2_off: Exl3Off,
    exp_start: usize,
    exp_count: usize,
    e1_offs: Vec<Exl3Off>,
    e3_offs: Vec<Exl3Off>,
    e2_offs: Vec<Exl3Off>,
}

#[derive(Serialize, Deserialize)]
struct HeadArenaLayout {
    final_norm_off: usize,
    head_off: Exl3Off,
    inv_freqs_swa_off: usize,
    inv_freqs_comp_off: usize,
    vocab_start: usize,
    vocab_local: usize,
}

#[derive(Serialize, Deserialize)]
struct DsparkMetaLayout {
    main_proj_off: Exl3Off,
    main_norm_off: usize,
    final_norm_off: usize,
    markov_embed_off: usize,
    markov_head_off: usize,
    confidence_proj_off: Option<usize>,
    markov_rank: i32,
}

fn stage_raw(store: &mut SafetensorsIndex, name: &str, arena: &mut ArenaBuilder) -> Result<(usize, TensorMeta)> {
    let (bytes, meta) = store.get_bytes(name)?;
    let off = arena.push_bytes(bytes);
    Ok((off, meta))
}

fn stage_as_f32(store: &mut SafetensorsIndex, name: &str, arena: &mut ArenaBuilder) -> Result<(usize, TensorMeta)> {
    let (raw, meta) = store.get_bytes(name)?;
    if meta.dtype == "F16" {
        let f32s: Vec<f32> = raw
            .chunks_exact(2)
            .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect();
        // SAFETY: `f32s` is a valid contiguous slice reinterpreted as bytes for staging.
        let b = unsafe { std::slice::from_raw_parts(f32s.as_ptr() as *const u8, f32s.len() * 4) };
        Ok((arena.push_bytes(b), meta))
    } else if meta.dtype == "F32" {
        Ok((arena.push_bytes(raw), meta))
    } else {
        bail!("Unsupported dtype {} for F32 tensor {}", meta.dtype, name);
    }
}

fn stage_exl3(store: &mut SafetensorsIndex, prefix: &str, arena: &mut ArenaBuilder) -> Result<Exl3Off> {
    let t_name = format!("{}.trellis", prefix);
    let (t_off, t_meta) = stage_raw(store, &t_name, arena)?;
    if t_meta.shape.len() != 3 {
        bail!("Expected 3D trellis shape for {}, got {:?}", t_name, t_meta.shape);
    }
    let k = (t_meta.shape[0] * 16) as i32;
    let n = (t_meta.shape[1] * 16) as i32;
    let tile_u16 = t_meta.shape[2] as i32;
    let rate_x2 = tile_u16 / 8;
    let (suh_off, _) = stage_raw(store, &format!("{}.suh", prefix), arena)?;
    let (svh_off, _) = stage_raw(store, &format!("{}.svh", prefix), arena)?;
    let codebook = if store.weight_map.contains_key(&format!("{}.mul1", prefix)) {
        2
    } else if store.weight_map.contains_key(&format!("{}.mcg_mult", prefix)) {
        1
    } else {
        0
    };
    Ok(Exl3Off { trellis_off: t_off, suh_off, svh_off, k, n, rate_x2, codebook })
}

fn stage_exl3_col_shard(
    store: &mut SafetensorsIndex,
    prefix: &str,
    arena: &mut ArenaBuilder,
    tp_rank: usize,
    tp_size: usize,
) -> Result<Exl3Off> {
    if tp_size == 1 {
        return stage_exl3(store, prefix, arena);
    }
    let t_name = format!("{}.trellis", prefix);
    let (t_bytes, t_meta) = store.get_bytes(&t_name)?;
    let bk = t_meta.shape[0];
    let bn = t_meta.shape[1];
    let tile_u16 = t_meta.shape[2];
    let bn_local = bn / tp_size;
    let n0_blk = tp_rank * bn_local;
    let row_stride = bn * tile_u16 * 2;
    let slice_bytes = bn_local * tile_u16 * 2;
    let mut sharded = Vec::with_capacity(bk * slice_bytes);
    for kb in 0..bk {
        let off = kb * row_stride + n0_blk * tile_u16 * 2;
        sharded.extend_from_slice(&t_bytes[off..off + slice_bytes]);
    }
    let t_off = arena.push_bytes(&sharded);
    let (suh_off, _) = stage_raw(store, &format!("{}.suh", prefix), arena)?;
    let (svh_bytes, _) = store.get_bytes(&format!("{}.svh", prefix))?;
    let n_local = bn_local * 16;
    let svh_off = arena.push_bytes(&svh_bytes[tp_rank * n_local * 2..(tp_rank + 1) * n_local * 2]);
    let codebook = if store.weight_map.contains_key(&format!("{}.mul1", prefix)) {
        2
    } else if store.weight_map.contains_key(&format!("{}.mcg_mult", prefix)) {
        1
    } else {
        0
    };
    Ok(Exl3Off {
        trellis_off: t_off,
        suh_off,
        svh_off,
        k: (bk * 16) as i32,
        n: n_local as i32,
        rate_x2: (tile_u16 / 8) as i32,
        codebook,
    })
}

fn stage_exl3_row_shard(
    store: &mut SafetensorsIndex,
    prefix: &str,
    arena: &mut ArenaBuilder,
    tp_rank: usize,
    tp_size: usize,
) -> Result<Exl3Off> {
    if tp_size == 1 {
        return stage_exl3(store, prefix, arena);
    }
    let t_name = format!("{}.trellis", prefix);
    let (t_bytes, t_meta) = store.get_bytes(&t_name)?;
    let bk = t_meta.shape[0];
    let bn = t_meta.shape[1];
    let tile_u16 = t_meta.shape[2];
    let bk_local = bk / tp_size;
    let row_bytes = bn * tile_u16 * 2;
    let start_b = tp_rank * bk_local * row_bytes;
    let end_b = (tp_rank + 1) * bk_local * row_bytes;
    let t_off = arena.push_bytes(&t_bytes[start_b..end_b]);
    let (suh_bytes, _) = store.get_bytes(&format!("{}.suh", prefix))?;
    let k_local = bk_local * 16;
    let suh_off = arena.push_bytes(&suh_bytes[tp_rank * k_local * 2..(tp_rank + 1) * k_local * 2]);
    let (svh_off, _) = stage_raw(store, &format!("{}.svh", prefix), arena)?;
    let codebook = if store.weight_map.contains_key(&format!("{}.mul1", prefix)) {
        2
    } else if store.weight_map.contains_key(&format!("{}.mcg_mult", prefix)) {
        1
    } else {
        0
    };
    Ok(Exl3Off {
        trellis_off: t_off,
        suh_off,
        svh_off,
        k: k_local as i32,
        n: (bn * 16) as i32,
        rate_x2: (tile_u16 / 8) as i32,
        codebook,
    })
}

fn read_safetensors_tensor_no_cache(shard_path: &Path, key: &str) -> Result<(Vec<u8>, Vec<usize>)> {
    let mut f = File::open(shard_path)
        .with_context(|| format!("Failed opening {} for {}", shard_path.display(), key))?;
    let mut lb = [0u8; 8];
    f.read_exact(&mut lb)?;
    let hdr_len = u64::from_le_bytes(lb) as usize;
    let mut hdr_bytes = vec![0u8; hdr_len];
    f.read_exact(&mut hdr_bytes)?;
    let hdr: serde_json::Value = serde_json::from_slice(&hdr_bytes)?;
    let entry = hdr.get(key).ok_or_else(|| anyhow::anyhow!("Missing {} in {}", key, shard_path.display()))?;
    let shape: Vec<usize> = entry["shape"]
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("Missing shape for {}", key))?
        .iter()
        .map(|v| {
            v.as_u64()
                .ok_or_else(|| anyhow::anyhow!("Non-u64 dim in shape for {}", key))
                .map(|x| x as usize)
        })
        .collect::<Result<Vec<usize>>>()?;
    let off0 = entry["data_offsets"][0]
        .as_u64()
        .ok_or_else(|| anyhow::anyhow!("Missing data_offsets[0] for {}", key))?;
    let off1 = entry["data_offsets"][1]
        .as_u64()
        .ok_or_else(|| anyhow::anyhow!("Missing data_offsets[1] for {}", key))?;
    let len = (off1 - off0) as usize;
    let abs_off = 8u64 + (hdr_len as u64) + off0;
    f.seek(SeekFrom::Start(abs_off))?;
    let mut buf = vec![0u8; len];
    f.read_exact(&mut buf)?;
    #[cfg(target_os = "linux")]
    // SAFETY: File descriptor and offset are valid for the open shard file.
    unsafe {
        libc::posix_fadvise(f.as_raw_fd(), abs_off as libc::off_t, len as libc::off_t, libc::POSIX_FADV_DONTNEED);
    }
    Ok((buf, shape))
}

fn stage_wob_for_rank(
    store: &mut SafetensorsIndex,
    dwm_overlay: Option<&mut SafetensorsIndex>,
    prefix: &str,
    arena: &mut ArenaBuilder,
    tp_rank: usize,
    tp_size: usize,
) -> Result<WoBOff> {
    if let Some(ov) = dwm_overlay {
        let w_key = format!("{}.attn.wo_b.weight", prefix);
        let s_key = format!("{}.attn.wo_b.scale", prefix);
        if ov.weight_map.contains_key(&w_key) && ov.weight_map.contains_key(&s_key) {
            let (w_off, n, k_local) = {
                let (wb, wm) = ov.get_bytes(&w_key)?;
                let n = wm.shape[0];
                let k = wm.shape[1];
                let k_local = k / tp_size;
                let k0 = tp_rank * k_local;
                let mut w_sh = Vec::with_capacity(n * k_local);
                for r in 0..n {
                    w_sh.extend_from_slice(&wb[r * k + k0..r * k + k0 + k_local]);
                }
                (arena.push_bytes(&w_sh), n, k_local)
            };
            let s_off = {
                let (sb, sm) = ov.get_bytes(&s_key)?;
                let sn = sm.shape[0];
                let sk = sm.shape[1];
                let sk_local = sk / tp_size;
                let sk0 = tp_rank * sk_local;
                let mut s_sh = Vec::with_capacity(sn * sk_local);
                for r in 0..sn {
                    s_sh.extend_from_slice(&sb[r * sk + sk0..r * sk + sk0 + sk_local]);
                }
                arena.push_bytes(&s_sh)
            };
            return Ok(WoBOff::Fp8(w_off, s_off, n as i32, k_local as i32));
        }
    }
    Ok(WoBOff::Exl3(stage_exl3_row_shard(store, &format!("{}.attn.wo_b", prefix), arena, tp_rank, tp_size)?))
}

fn stage_layer_blob(
    store: &mut SafetensorsIndex,
    mut dwm_overlay: Option<&mut SafetensorsIndex>,
    engram_dir: Option<&Path>,
    prefix: &str,
    has_compressor: bool,
    has_indexer: bool,
    has_engram: bool,
    exp_start: usize,
    exp_count: usize,
    tp_moe: bool,
    tp_rank: usize,
    tp_size: usize,
) -> Result<(LayerArenaLayout, Vec<u8>)> {
    let reserve = if has_engram { 2900 * 1024 * 1024 } else { 2500 * 1024 * 1024 };
    let mut arena = ArenaBuilder::new(reserve);

    let attn_norm_off = stage_as_bf16(store, &format!("{}.attn_norm.weight", prefix), &mut arena)?.0;
    let ffn_norm_off = stage_as_bf16(store, &format!("{}.ffn_norm.weight", prefix), &mut arena)?.0;
    let hc_attn_fn_off = stage_as_f32(store, &format!("{}.hc_attn_fn", prefix), &mut arena)?.0;
    let hc_attn_scale_off = stage_as_f32(store, &format!("{}.hc_attn_scale", prefix), &mut arena)?.0;
    let hc_attn_base_off = stage_as_f32(store, &format!("{}.hc_attn_base", prefix), &mut arena)?.0;
    let hc_ffn_fn_off = stage_as_f32(store, &format!("{}.hc_ffn_fn", prefix), &mut arena)?.0;
    let hc_ffn_scale_off = stage_as_f32(store, &format!("{}.hc_ffn_scale", prefix), &mut arena)?.0;
    let hc_ffn_base_off = stage_as_f32(store, &format!("{}.hc_ffn_base", prefix), &mut arena)?.0;

    let wq_a_off = stage_exl3(store, &format!("{}.attn.wq_a", prefix), &mut arena)?;
    let q_norm_off = stage_as_bf16(store, &format!("{}.attn.q_norm.weight", prefix), &mut arena)?.0;
    let wq_b_off = stage_exl3_col_shard(store, &format!("{}.attn.wq_b", prefix), &mut arena, tp_rank, tp_size)?;
    let wkv_off = stage_exl3(store, &format!("{}.attn.wkv", prefix), &mut arena)?;
    let kv_norm_off = stage_as_bf16(store, &format!("{}.attn.kv_norm.weight", prefix), &mut arena)?.0;
    let attn_sink_off = {
        let (raw, _) = store.get_bytes(&format!("{}.attn.attn_sink", prefix))?;
        let h_local = (raw.len() / 4) / tp_size;
        arena.push_bytes(&raw[tp_rank * h_local * 4..(tp_rank + 1) * h_local * 4])
    };

    let g_local = 8 / tp_size;
    let g_start = tp_rank * g_local;
    let mut wo_a_offs = Vec::with_capacity(g_local);
    for g in g_start..(g_start + g_local) {
        wo_a_offs.push(stage_exl3(store, &format!("{}.attn.wo_a.slice.{}", prefix, g), &mut arena)?);
    }
    let wo_b_off = stage_wob_for_rank(store, dwm_overlay.as_deref_mut(), prefix, &mut arena, tp_rank, tp_size)?;

    let layer_id: usize = prefix.rsplit('.').next().and_then(|s| s.parse().ok()).unwrap_or(0);
    let sp2_min_layer: usize = std::env::var("NAIZI_SP2_MIN_LAYER")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let sp2_max_layer: usize = std::env::var("NAIZI_SP2_MAX_LAYER")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(20);
    let sp2_enabled = tp_size == 2
        && !has_compressor
        && !has_indexer
        && layer_id >= sp2_min_layer
        && layer_id < sp2_max_layer
        && std::env::var("NAIZI_SP2_ATTN").map(|v| v != "0").unwrap_or(true);
    let sp2_peer_off = if sp2_enabled {
        let peer_rank = 1 - tp_rank;
        let p_wq_b = stage_exl3_col_shard(store, &format!("{}.attn.wq_b", prefix), &mut arena, peer_rank, tp_size)?;
        let p_attn_sink = {
            let (raw, _) = store.get_bytes(&format!("{}.attn.attn_sink", prefix))?;
            let h_local = (raw.len() / 4) / tp_size;
            arena.push_bytes(&raw[peer_rank * h_local * 4..(peer_rank + 1) * h_local * 4])
        };
        let pg_start = peer_rank * g_local;
        let mut p_wo_a = Vec::with_capacity(g_local);
        for g in pg_start..(pg_start + g_local) {
            p_wo_a.push(stage_exl3(store, &format!("{}.attn.wo_a.slice.{}", prefix, g), &mut arena)?);
        }
        let p_wo_b = stage_wob_for_rank(store, dwm_overlay.as_deref_mut(), prefix, &mut arena, peer_rank, tp_size)?;
        Some(Sp2PeerAttnOff { wq_b_off: p_wq_b, attn_sink_off: p_attn_sink, wo_a_offs: p_wo_a, wo_b_off: p_wo_b })
    } else {
        None
    };

    let compressor_off = if has_compressor {
        let wkv = stage_as_bf16(store, &format!("{}.attn.compressor.wkv.weight", prefix), &mut arena)?.0;
        let wgate_key = format!("{}.attn.compressor.wgate.weight", prefix);
        let wgate = if store.has(&wgate_key) {
            Some(stage_as_bf16(store, &wgate_key, &mut arena)?.0)
        } else {
            None
        };
        let norm = stage_as_bf16(store, &format!("{}.attn.compressor.norm.weight", prefix), &mut arena)?.0;
        Some(CompressorOff { wkv, wgate, norm })
    } else {
        None
    };

    let indexer_off = if has_indexer {
        let wq_b = stage_exl3(store, &format!("{}.attn.indexer.wq_b", prefix), &mut arena)?;
        let weights_proj = stage_as_bf16(store, &format!("{}.attn.indexer.weights_proj.weight", prefix), &mut arena)?.0;
        let wk_key = format!("{}.attn.indexer.wk.weight", prefix);
        let (wk, k_norm) = if store.has(&wk_key) {
            (
                Some(stage_as_bf16(store, &wk_key, &mut arena)?.0),
                Some(stage_as_bf16(store, &format!("{}.attn.indexer.k_norm.weight", prefix), &mut arena)?.0),
            )
        } else {
            (None, None)
        };
        Some(IndexerOff { wq_b, weights_proj, wk, k_norm })
    } else {
        None
    };

    let engram_off = if has_engram {
        let fp8_shard = engram_dir.and_then(|d| {
            let fname = match prefix {
                "layers.1" => "model-00047-of-00048.safetensors",
                "layers.14" => "model-00048-of-00048.safetensors",
                _ => return None,
            };
            let p = d.join(fname);
            let aria2 = d.join(format!("{}.aria2", fname));
            if p.exists() && !aria2.exists() { Some(p) } else { None }
        });
        let wkv = if let Some(shard_p) = fp8_shard {
            let (wb, wm_shape) = read_safetensors_tensor_no_cache(&shard_p, &format!("{}.engram.wkv.weight", prefix))?;
            let (sb, _sm_shape) = read_safetensors_tensor_no_cache(&shard_p, &format!("{}.engram.wkv.scale", prefix))?;
            let (n, k) = (wm_shape[0], wm_shape[1]);
            let w_off = arena.push_bytes(&wb);
            let s_off = arena.push_bytes(&sb);
            if tp_rank == 0 {
                eprintln!(
                    "[NaiZi Engram] Loaded REPLICATED Block-32 FP8 {}.engram.wkv [{}, {}] ({:.1} MiB/node, ZERO RDMA AllReduce!)",
                    prefix, n, k, (wb.len() + sb.len()) as f64 / (1024.0 * 1024.0)
                );
            }
            EngramWkvOff::Fp8(w_off, s_off)
        } else {
            EngramWkvOff::Bf16(stage_as_bf16(store, &format!("{}.engram.wkv.weight", prefix), &mut arena)?.0)
        };
        let q_weight = stage_as_bf16(store, &format!("{}.engram.q_weight", prefix), &mut arena)?.0;
        let k_weight = stage_as_bf16(store, &format!("{}.engram.k_weight", prefix), &mut arena)?.0;
        Some(EngramOff { wkv, q_weight, k_weight })
    } else {
        None
    };

    let gate_w_off = stage_as_bf16(store, &format!("{}.ffn.gate.weight", prefix), &mut arena)?.0;
    let gate_bias_off = stage_as_f32(store, &format!("{}.ffn.gate.bias", prefix), &mut arena)?.0;
    let gate_bias_vl_name = format!("{}.ffn.gate.bias_vl", prefix);
    let gate_bias_vl_off = if store.has(&gate_bias_vl_name) {
        Some(stage_as_f32(store, &gate_bias_vl_name, &mut arena)?.0)
    } else {
        None
    };
    let sh_w1_off = stage_exl3_col_shard(store, &format!("{}.ffn.shared_experts.w1", prefix), &mut arena, tp_rank, tp_size)?;
    let sh_w3_off = stage_exl3_col_shard(store, &format!("{}.ffn.shared_experts.w3", prefix), &mut arena, tp_rank, tp_size)?;
    let sh_w2_off = stage_exl3_row_shard(store, &format!("{}.ffn.shared_experts.w2", prefix), &mut arena, tp_rank, tp_size)?;

    let mut e1_offs = Vec::with_capacity(exp_count);
    let mut e3_offs = Vec::with_capacity(exp_count);
    let mut e2_offs = Vec::with_capacity(exp_count);
    for e in exp_start..(exp_start + exp_count) {
        if tp_moe && tp_size > 1 {
            e1_offs.push(stage_exl3_col_shard(store, &format!("{}.ffn.experts.{}.w1", prefix, e), &mut arena, tp_rank, tp_size)?);
            e3_offs.push(stage_exl3_col_shard(store, &format!("{}.ffn.experts.{}.w3", prefix, e), &mut arena, tp_rank, tp_size)?);
            e2_offs.push(stage_exl3_row_shard(store, &format!("{}.ffn.experts.{}.w2", prefix, e), &mut arena, tp_rank, tp_size)?);
        } else {
            e1_offs.push(stage_exl3(store, &format!("{}.ffn.experts.{}.w1", prefix, e), &mut arena)?);
            e3_offs.push(stage_exl3(store, &format!("{}.ffn.experts.{}.w3", prefix, e), &mut arena)?);
            e2_offs.push(stage_exl3(store, &format!("{}.ffn.experts.{}.w2", prefix, e), &mut arena)?);
        }
    }

    let layout = LayerArenaLayout {
        attn_norm_off, ffn_norm_off, hc_attn_fn_off, hc_attn_scale_off, hc_attn_base_off,
        hc_ffn_fn_off, hc_ffn_scale_off, hc_ffn_base_off, wq_a_off, q_norm_off, wq_b_off,
        wkv_off, kv_norm_off, attn_sink_off, wo_a_offs, wo_b_off, sp2_peer_off,
        compressor_off, indexer_off, engram_off, gate_w_off, gate_bias_off, gate_bias_vl_off,
        sh_w1_off, sh_w3_off, sh_w2_off, exp_start, exp_count, e1_offs, e3_offs, e2_offs,
    };
    Ok((layout, arena.into_vec()))
}

fn materialize_layer(layout: &LayerArenaLayout, slab: &[u8]) -> Result<LayerGpuWeights> {
    let gpu_arena = GpuArena::from_host_slice(slab)?;
    let base = gpu_arena.dev_base;
    let total_gpu_bytes = gpu_arena.size;

    let mut ptr_builder = ArenaBuilder::new(64 * 1024);
    let push_ptrs = |b: &mut ArenaBuilder, offs: &[usize]| -> usize {
        // SAFETY: All offsets reside strictly inside `gpu_arena`.
        let ptrs: Vec<usize> = offs.iter().map(|&o| unsafe { base.add(o) as usize }).collect();
        let raw = unsafe {
            std::slice::from_raw_parts(ptrs.as_ptr() as *const u8, ptrs.len() * std::mem::size_of::<usize>())
        };
        b.push_bytes(raw)
    };
    let wo_a_t_po = push_ptrs(&mut ptr_builder, &layout.wo_a_offs.iter().map(|x| x.trellis_off).collect::<Vec<_>>());
    let wo_a_su_po = push_ptrs(&mut ptr_builder, &layout.wo_a_offs.iter().map(|x| x.suh_off).collect::<Vec<_>>());
    let wo_a_sv_po = push_ptrs(&mut ptr_builder, &layout.wo_a_offs.iter().map(|x| x.svh_off).collect::<Vec<_>>());

    let sp2_wo_a_pos = layout.sp2_peer_off.as_ref().map(|p| {
        let t_po = push_ptrs(&mut ptr_builder, &p.wo_a_offs.iter().map(|x| x.trellis_off).collect::<Vec<_>>());
        let su_po = push_ptrs(&mut ptr_builder, &p.wo_a_offs.iter().map(|x| x.suh_off).collect::<Vec<_>>());
        let sv_po = push_ptrs(&mut ptr_builder, &p.wo_a_offs.iter().map(|x| x.svh_off).collect::<Vec<_>>());
        (t_po, su_po, sv_po)
    });

    let w1_t_po = push_ptrs(&mut ptr_builder, &layout.e1_offs.iter().map(|x| x.trellis_off).collect::<Vec<_>>());
    let w1_su_po = push_ptrs(&mut ptr_builder, &layout.e1_offs.iter().map(|x| x.suh_off).collect::<Vec<_>>());
    let w1_sv_po = push_ptrs(&mut ptr_builder, &layout.e1_offs.iter().map(|x| x.svh_off).collect::<Vec<_>>());
    let w3_t_po = push_ptrs(&mut ptr_builder, &layout.e3_offs.iter().map(|x| x.trellis_off).collect::<Vec<_>>());
    let w3_su_po = push_ptrs(&mut ptr_builder, &layout.e3_offs.iter().map(|x| x.suh_off).collect::<Vec<_>>());
    let w3_sv_po = push_ptrs(&mut ptr_builder, &layout.e3_offs.iter().map(|x| x.svh_off).collect::<Vec<_>>());
    let w2_t_po = push_ptrs(&mut ptr_builder, &layout.e2_offs.iter().map(|x| x.trellis_off).collect::<Vec<_>>());
    let w2_su_po = push_ptrs(&mut ptr_builder, &layout.e2_offs.iter().map(|x| x.suh_off).collect::<Vec<_>>());
    let w2_sv_po = push_ptrs(&mut ptr_builder, &layout.e2_offs.iter().map(|x| x.svh_off).collect::<Vec<_>>());

    let ptr_arena = ptr_builder.finalize()?;
    let pbase = ptr_arena.dev_base;

    let rate_x2 = layout.e1_offs[0].rate_x2;
    let codebook = layout.e1_offs[0].codebook;

    let wo_b = match layout.wo_b_off {
        WoBOff::Exl3(o) => WoBWeight::Exl3(o.resolve(base)),
        // SAFETY: All offsets reside strictly inside `gpu_arena`.
        WoBOff::Fp8(wo, so, n, k) => unsafe {
            WoBWeight::NativeFp8(Fp8Weight { w: base.add(wo), s: base.add(so), n, k })
        },
    };

    // SAFETY: All offsets reside strictly inside `gpu_arena` and `ptr_arena`.
    unsafe {
        let compressor = layout.compressor_off.map(|c| CompressorGpuWeights {
            wkv: base.add(c.wkv) as *mut u16,
            wgate: c.wgate.map(|o| base.add(o) as *mut u16).unwrap_or(std::ptr::null_mut()),
            norm: base.add(c.norm) as *mut u16,
        });
        let indexer = layout.indexer_off.map(|i| IndexerGpuWeights {
            wq_b: LinearWeight::Exl3(i.wq_b.resolve(base)),
            weights_proj: base.add(i.weights_proj) as *mut u16,
            wk: i.wk.map(|o| base.add(o) as *mut u16).unwrap_or(std::ptr::null_mut()),
            k_norm: i.k_norm.map(|o| base.add(o) as *mut u16).unwrap_or(std::ptr::null_mut()),
        });
        let engram = layout.engram_off.map(|e| EngramGpuWeights {
            wkv: match e.wkv {
                EngramWkvOff::Bf16(o) => EngramWkvWeight::Bf16(base.add(o) as *mut u16),
                EngramWkvOff::Fp8(wo, so) => EngramWkvWeight::Fp8 { w: base.add(wo), s: base.add(so) },
            },
            q_weight: base.add(e.q_weight) as *mut u16,
            k_weight: base.add(e.k_weight) as *mut u16,
        });
        let sp2_peer = layout.sp2_peer_off.as_ref().zip(sp2_wo_a_pos).map(|(p, (pt, psu, psv))| {
            let p_wo_b = match p.wo_b_off {
                WoBOff::Exl3(o) => WoBWeight::Exl3(o.resolve(base)),
                WoBOff::Fp8(wo, so, n, k) => WoBWeight::NativeFp8(Fp8Weight { w: base.add(wo), s: base.add(so), n, k }),
            };
            Sp2PeerAttnGpu {
                wq_b: p.wq_b_off.resolve(base),
                attn_sink: base.add(p.attn_sink_off) as *mut f32,
                wo_a_slices: p.wo_a_offs.iter().map(|o| o.resolve(base)).collect(),
                wo_a_trellis_ptrs: pbase.add(pt) as *const *const u16,
                wo_a_suh_ptrs: pbase.add(psu) as *const *const c_void,
                wo_a_svh_ptrs: pbase.add(psv) as *const *const c_void,
                wo_b: p_wo_b,
            }
        });

        Ok(LayerGpuWeights {
            _arena: gpu_arena,
            _ptr_arena: ptr_arena,
            attn_norm: base.add(layout.attn_norm_off) as *mut u16,
            ffn_norm: base.add(layout.ffn_norm_off) as *mut u16,
            hc_attn_fn: base.add(layout.hc_attn_fn_off) as *mut f32,
            hc_attn_scale: base.add(layout.hc_attn_scale_off) as *mut f32,
            hc_attn_base: base.add(layout.hc_attn_base_off) as *mut f32,
            hc_ffn_fn: base.add(layout.hc_ffn_fn_off) as *mut f32,
            hc_ffn_scale: base.add(layout.hc_ffn_scale_off) as *mut f32,
            hc_ffn_base: base.add(layout.hc_ffn_base_off) as *mut f32,
            wq_a: LinearWeight::Exl3(layout.wq_a_off.resolve(base)),
            q_norm: base.add(layout.q_norm_off) as *mut u16,
            wq_b: LinearWeight::Exl3(layout.wq_b_off.resolve(base)),
            wkv: LinearWeight::Exl3(layout.wkv_off.resolve(base)),
            kv_norm: base.add(layout.kv_norm_off) as *mut u16,
            attn_sink: base.add(layout.attn_sink_off) as *mut f32,
            wo_a_slices: layout.wo_a_offs.iter().map(|o| o.resolve(base)).collect(),
            wo_a_trellis_ptrs: pbase.add(wo_a_t_po) as *const *const u16,
            wo_a_suh_ptrs: pbase.add(wo_a_su_po) as *const *const c_void,
            wo_a_svh_ptrs: pbase.add(wo_a_sv_po) as *const *const c_void,
            wo_a_mxfp8: None,
            wo_b,
            sp2_peer,
            sp4_full: None,
            compressor,
            indexer,
            engram,
            gate_w_bf16: base.add(layout.gate_w_off) as *mut u16,
            gate_bias_f32: base.add(layout.gate_bias_off) as *mut f32,
            gate_bias_vl_f32: layout
                .gate_bias_vl_off
                .map(|o| base.add(o) as *mut f32)
                .unwrap_or(std::ptr::null_mut()),
            shared_w1: LinearWeight::Exl3(layout.sh_w1_off.resolve(base)),
            shared_w3: LinearWeight::Exl3(layout.sh_w3_off.resolve(base)),
            shared_w2: LinearWeight::Exl3(layout.sh_w2_off.resolve(base)),
            routed: RoutedExpertsWeight::Exl3(Ep2Exl3Experts {
                exp_start: layout.exp_start as i32,
                exp_count: layout.exp_count as i32,
                rate_x2,
                codebook,
                w1_trellis_ptrs: pbase.add(w1_t_po) as *mut *const u16,
                w1_suh_ptrs: pbase.add(w1_su_po) as *mut *const c_void,
                w1_svh_ptrs: pbase.add(w1_sv_po) as *mut *const c_void,
                w3_trellis_ptrs: pbase.add(w3_t_po) as *mut *const u16,
                w3_suh_ptrs: pbase.add(w3_su_po) as *mut *const c_void,
                w3_svh_ptrs: pbase.add(w3_sv_po) as *mut *const c_void,
                w2_trellis_ptrs: pbase.add(w2_t_po) as *mut *const u16,
                w2_suh_ptrs: pbase.add(w2_su_po) as *mut *const c_void,
                w2_svh_ptrs: pbase.add(w2_sv_po) as *mut *const c_void,
            }),
            total_gpu_bytes,
        })
    }
}

fn send_framed_blob<T: Serialize>(stream: &mut TcpStream, meta: &T, slab: &[u8]) -> Result<()> {
    let jbytes = serde_json::to_vec(meta)?;
    stream.write_all(&(jbytes.len() as u64).to_le_bytes())?;
    stream.write_all(&jbytes)?;
    stream.write_all(&(slab.len() as u64).to_le_bytes())?;
    stream.write_all(slab)?;
    Ok(())
}

fn recv_framed_blob<T: for<'de> Deserialize<'de>>(stream: &mut TcpStream) -> Result<(T, Vec<u8>)> {
    let mut len_b = [0u8; 8];
    stream.read_exact(&mut len_b)?;
    let jlen = u64::from_le_bytes(len_b) as usize;
    let mut jbytes = vec![0u8; jlen];
    stream.read_exact(&mut jbytes)?;
    let meta: T = serde_json::from_slice(&jbytes)?;
    stream.read_exact(&mut len_b)?;
    let slen = u64::from_le_bytes(len_b) as usize;
    let mut slab = vec![0u8; slen];
    stream.read_exact(&mut slab)?;
    Ok((meta, slab))
}

fn stage_head_blob(
    store: &mut SafetensorsIndex,
    cfg: &ModelConfig,
    tp_rank: usize,
    tp_size: usize,
) -> Result<(HeadArenaLayout, Vec<u8>)> {
    let mut arena = ArenaBuilder::new(320 * 1024 * 1024);
    let final_norm_off = stage_as_bf16(store, "norm.weight", &mut arena)?.0;
    let head_off = stage_exl3_col_shard(store, "head", &mut arena, tp_rank, tp_size)?;
    let swa = cfg.compute_rope_inv_freqs(false);
    let comp = cfg.compute_rope_inv_freqs(true);
    // SAFETY: `swa` and `comp` are valid contiguous `Vec<f32>` buffers.
    let inv_freqs_swa_off = arena.push_bytes(unsafe {
        std::slice::from_raw_parts(swa.as_ptr() as *const u8, swa.len() * 4)
    });
    let inv_freqs_comp_off = arena.push_bytes(unsafe {
        std::slice::from_raw_parts(comp.as_ptr() as *const u8, comp.len() * 4)
    });
    let vocab_local = cfg.text_config.vocab_size / tp_size;
    let vocab_start = tp_rank * vocab_local;
    Ok((
        HeadArenaLayout { final_norm_off, head_off, inv_freqs_swa_off, inv_freqs_comp_off, vocab_start, vocab_local },
        arena.into_vec(),
    ))
}

fn stage_markov_matrix_bf16(
    store: &mut SafetensorsIndex,
    name: &str,
    vocab_size: usize,
    markov_rank: usize,
) -> Result<Vec<u16>> {
    let (raw, meta) = store.get_bytes(name)?;
    let u16s: Vec<u16> = raw.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
    let is_f16 = meta.dtype == "F16";
    let conv = |v: u16| -> u16 { if is_f16 { f32_to_bf16_bits(f16_to_f32(v)) } else { v } };
    if meta.shape == vec![vocab_size, markov_rank] {
        Ok(u16s.into_iter().map(conv).collect())
    } else if meta.shape == vec![markov_rank, vocab_size] {
        let mut out = vec![0u16; vocab_size * markov_rank];
        for r in 0..markov_rank {
            for v in 0..vocab_size {
                out[v * markov_rank + r] = conv(u16s[r * vocab_size + v]);
            }
        }
        Ok(out)
    } else {
        bail!("Unexpected Markov matrix shape {:?} for {}", meta.shape, name);
    }
}

fn stage_dspark_meta_blob(
    store: &mut SafetensorsIndex,
    cfg: &ModelConfig,
    tp_rank: usize,
    tp_size: usize,
) -> Result<(DsparkMetaLayout, Vec<u8>)> {
    let tc = &cfg.text_config;
    let last_m = tc.num_nextn_predict_layers - 1;
    let mut arena = ArenaBuilder::new(256 * 1024 * 1024);
    let main_proj_off = stage_exl3(store, "mtp.0.main_proj", &mut arena)?;
    let main_norm_off = stage_as_bf16(store, "mtp.0.main_norm.weight", &mut arena)?.0;
    let final_norm_off = stage_as_bf16(store, &format!("mtp.{}.norm.weight", last_m), &mut arena)?.0;

    let (emb_key, head_key) = if store.has(&format!("mtp.{}.markov_head.embed.weight", last_m)) {
        (
            format!("mtp.{}.markov_head.embed.weight", last_m),
            format!("mtp.{}.markov_head.head.weight", last_m),
        )
    } else {
        (
            format!("mtp.{}.markov_head.markov_w1.weight", last_m),
            format!("mtp.{}.markov_head.markov_w2.weight", last_m),
        )
    };
    let emb_bf16 = stage_markov_matrix_bf16(store, &emb_key, tc.vocab_size, tc.dspark_markov_rank)?;
    let head_bf16 = stage_markov_matrix_bf16(store, &head_key, tc.vocab_size, tc.dspark_markov_rank)?;

    // SAFETY: `emb_bf16` and `head_bf16` are valid contiguous `Vec<u16>` slices.
    let markov_embed_off = arena.push_bytes(unsafe {
        std::slice::from_raw_parts(emb_bf16.as_ptr() as *const u8, emb_bf16.len() * 2)
    });
    let vocab_local = tc.vocab_size / tp_size;
    let vocab_start = tp_rank * vocab_local;
    let head_slice = &head_bf16[vocab_start * tc.dspark_markov_rank..(vocab_start + vocab_local) * tc.dspark_markov_rank];
    let markov_head_off = arena.push_bytes(unsafe {
        std::slice::from_raw_parts(head_slice.as_ptr() as *const u8, head_slice.len() * 2)
    });
    let conf_key = format!("mtp.{}.confidence_head.proj.weight", last_m);
    let confidence_proj_off = if store.has(&conf_key) {
        Some(stage_as_f32(store, &conf_key, &mut arena)?.0)
    } else {
        None
    };

    Ok((
        DsparkMetaLayout {
            main_proj_off, main_norm_off, final_norm_off,
            markov_embed_off, markov_head_off, confidence_proj_off,
            markov_rank: tc.dspark_markov_rank as i32,
        },
        arena.into_vec(),
    ))
}

fn load_embed_host_bf16(store: &mut SafetensorsIndex) -> Result<NaiziEmbedHost> {
    if let Some(mapped) = store.open_tensor_mmap_bf16("embed.weight")? {
        return Ok(mapped);
    }
    let (raw, meta) = store.get_bytes("embed.weight")?;
    if raw.len() % 2 != 0 {
        bail!("Invalid odd byte length {} for embed.weight", raw.len());
    }
    if meta.dtype == "F16" {
        Ok(NaiziEmbedHost::Owned(
            raw.chunks_exact(2)
                .map(|c| f32_to_bf16_bits(f16_to_f32(u16::from_le_bytes([c[0], c[1]]))))
                .collect(),
        ))
    } else {
        let mut out = vec![0u16; raw.len() / 2];
        // SAFETY: `raw.len() == out.len() * 2`, non-overlapping buffers.
        unsafe { std::ptr::copy_nonoverlapping(raw.as_ptr(), out.as_mut_ptr() as *mut u8, raw.len()); }
        Ok(NaiziEmbedHost::Owned(out))
    }
}

/// Rank 0 (`node0`): Single-pass NVMe EXL3 loader that loads Rank 0's 40L + Head + DSpark
/// AND simultaneously streams Rank 1's pre-sharded single-slab arenas over 200GbE TCP.
pub fn load_full_model_rank0_and_stream(
    model_dir: &Path,
    dwm_overlay_dir: Option<&Path>,
    engram_dir: Option<&Path>,
    cfg: &ModelConfig,
    world_size: usize,
    load_dspark: bool,
    mut rank1_stream: Option<&mut TcpStream>,
) -> Result<(FullModelGpuWeights, NaiziEmbedHost)> {
    let t0 = Instant::now();
    let tc = &cfg.text_config;
    let mut store = SafetensorsIndex::open_lazy(model_dir)?;
    let mut ov_store = match dwm_overlay_dir {
        Some(d) => Some(SafetensorsIndex::open_lazy(d)?),
        None => None,
    };

    let embed_host = load_embed_host_bf16(&mut store)?;
    eprintln!(
        "[NaiZi Rank 0] Loaded embed.weight ({:.2} GiB, mode={}) in {:.2}s",
        (embed_host.len() * 2) as f64 / (1024.0 * 1024.0 * 1024.0),
        if embed_host.is_mmap() { "reclaimable file-mmap" } else { "owned Host UMA" },
        t0.elapsed().as_secs_f64()
    );

    let has_dspark = load_dspark && store.has("mtp.0.main_proj.trellis");
    if let Some(s) = rank1_stream.as_deref_mut() {
        let cfg_raw = fs::read(model_dir.join("config.json"))?;
        send_framed_blob(s, &(tc.num_hidden_layers, 0usize, tc.num_hidden_layers, world_size, has_dspark), &cfg_raw)?;
    }

    let mut layers = Vec::with_capacity(tc.num_hidden_layers);
    let mut total_gpu_bytes = 0usize;
    let (r0_es, r0_ec) = (0, tc.n_routed_experts);
    let (r1_es, r1_ec) = (0, tc.n_routed_experts);

    // Pipeline Rank 1 200GbE TCP transfers on a bounded background sender thread so Rank 0's NVMe
    // staging + GPU materialization of layer `lid + 1` overlaps with Rank 1's wire + GPU copy of `lid`.
    // Bounded capacity = 1 strictly caps extra host staging memory to a single layer (~2.4 GiB).
    let (r1_tx, r1_handle): (
        Option<std::sync::mpsc::SyncSender<(LayerArenaLayout, Vec<u8>)>>,
        Option<std::thread::JoinHandle<Result<()>>>,
    ) = if let Some(s) = rank1_stream.as_deref() {
        let mut s_clone = s.try_clone().context("Failed cloning Rank 1 TCP stream for pipelined loader")?;
        let (tx, rx) = std::sync::mpsc::sync_channel::<(LayerArenaLayout, Vec<u8>)>(1);
        let h = std::thread::Builder::new()
            .name("naizi-r1-stream".to_string())
            .spawn(move || -> Result<()> {
                while let Ok((layout, slab)) = rx.recv() {
                    send_framed_blob(&mut s_clone, &layout, &slab)?;
                }
                Ok(())
            })
            .context("Failed spawning Rank 1 pipelined sender thread")?;
        (Some(tx), Some(h))
    } else {
        (None, None)
    };

    for lid in 0..tc.num_hidden_layers {
        let prefix = format!("layers.{}", lid);
        let has_comp = cfg.is_kv_src(lid);
        let has_idx = cfg.is_index_src(lid);
        let has_eng = cfg.engram_idx(lid).is_some();

        let (l0_layout, l0_slab) = stage_layer_blob(
            &mut store, ov_store.as_mut(), engram_dir, &prefix, has_comp, has_idx, has_eng,
            r0_es, r0_ec, true, 0, world_size,
        )?;
        let lw = materialize_layer(&l0_layout, &l0_slab)?;
        total_gpu_bytes += lw.total_gpu_bytes;
        drop(l0_slab);
        layers.push(lw);

        if let Some(ref tx) = r1_tx {
            let (l1_layout, l1_slab) = stage_layer_blob(
                &mut store, ov_store.as_mut(), engram_dir, &prefix, has_comp, has_idx, has_eng,
                r1_es, r1_ec, true, 1, world_size,
            )?;
            if tx.send((l1_layout, l1_slab)).is_err() {
                bail!("Rank 1 pipelined sender channel closed unexpectedly at layer {}", lid);
            }
        }

        store.evict_all_shards();
        if let Some(ov) = ov_store.as_mut() {
            ov.evict_all_shards();
        }

        if (lid + 1) % 5 == 0 || lid + 1 == tc.num_hidden_layers {
            let mut free_b = 0usize;
            let mut tot_b = 0usize;
            // SAFETY: Valid stack pointers passed to cudaMemGetInfo.
            unsafe { cudaMemGetInfo(&mut free_b, &mut tot_b) };
            eprintln!(
                "[NaiZi Rank 0] Layer {:02}/{} loaded{} | GPU={:.2} GiB (Free {:.2} GiB) | {:.1}s",
                lid + 1, tc.num_hidden_layers,
                if r1_tx.is_some() { " + streamed to Rank 1" } else { "" },
                total_gpu_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                free_b as f64 / (1024.0 * 1024.0 * 1024.0),
                t0.elapsed().as_secs_f64()
            );
        }
    }
    drop(r1_tx);
    if let Some(h) = r1_handle {
        h.join().map_err(|_| anyhow::anyhow!("Rank 1 pipelined sender thread panicked"))??;
    }

    let (h0_layout, h0_slab) = stage_head_blob(&mut store, cfg, 0, world_size)?;
    let head_arena = GpuArena::from_host_slice(&h0_slab)?;
    total_gpu_bytes += head_arena.size;
    if let Some(s) = rank1_stream.as_deref_mut() {
        let (h1_layout, h1_slab) = stage_head_blob(&mut store, cfg, 1, world_size)?;
        send_framed_blob(s, &h1_layout, &h1_slab)?;
    }

    let dspark = if has_dspark {
        let (d0_es, d0_ec) = (0, tc.dspark_n_routed_experts);
        let (d1_es, d1_ec) = (0, tc.dspark_n_routed_experts);
        let (dm0, dm0_slab) = stage_dspark_meta_blob(&mut store, cfg, 0, world_size)?;
        let dm0_arena = GpuArena::from_host_slice(&dm0_slab)?;
        let mut d_bytes = dm0_arena.size;
        if let Some(s) = rank1_stream.as_deref_mut() {
            let (dm1, dm1_slab) = stage_dspark_meta_blob(&mut store, cfg, 1, world_size)?;
            send_framed_blob(s, &dm1, &dm1_slab)?;
        }
        let mut d_layers = Vec::with_capacity(tc.num_nextn_predict_layers);
        for m in 0..tc.num_nextn_predict_layers {
            let p = format!("mtp.{}", m);
            let (ml0, ml0_slab) = stage_layer_blob(&mut store, None, None, &p, false, false, false, d0_es, d0_ec, true, 0, world_size)?;
            let lw = materialize_layer(&ml0, &ml0_slab)?;
            d_bytes += lw.total_gpu_bytes;
            d_layers.push(lw);
            if let Some(s) = rank1_stream.as_deref_mut() {
                let (ml1, ml1_slab) = stage_layer_blob(&mut store, None, None, &p, false, false, false, d1_es, d1_ec, true, 1, world_size)?;
                send_framed_blob(s, &ml1, &ml1_slab)?;
            }
        }
        store.evict_all_shards();
        total_gpu_bytes += d_bytes;
        let db = dm0_arena.dev_base;
        eprintln!(
            "[NaiZi Rank 0] Loaded DSpark mtp.0..2 ({:.2} GiB) | Total GPU={:.2} GiB in {:.1}s",
            d_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            total_gpu_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            t0.elapsed().as_secs_f64()
        );
        // SAFETY: All offsets reside strictly inside `dm0_arena`.
        unsafe {
            Some(DsparkGpuWeights {
                _arena: dm0_arena,
                main_proj: LinearWeight::Exl3(dm0.main_proj_off.resolve(db)),
                main_norm: db.add(dm0.main_norm_off) as *mut u16,
                layers: d_layers,
                final_norm: db.add(dm0.final_norm_off) as *mut u16,
                markov_embed: db.add(dm0.markov_embed_off) as *mut u16,
                markov_head: db.add(dm0.markov_head_off) as *mut u16,
                confidence_proj: dm0.confidence_proj_off.map(|o| db.add(o) as *mut f32).unwrap_or(std::ptr::null_mut()),
                markov_rank: dm0.markov_rank,
                total_gpu_bytes: d_bytes,
            })
        }
    } else {
        None
    };

    #[cfg(target_os = "linux")]
    // SAFETY: Returning freed temporary staging arenas to the OS after model load is always safe.
    unsafe { libc::malloc_trim(0); }

    let hb = head_arena.dev_base;
    // SAFETY: All offsets reside strictly inside `head_arena`.
    unsafe {
        Ok((
            FullModelGpuWeights {
                rank: 0,
                world_size,
                layer_start: 0,
                layer_end: tc.num_hidden_layers,
                has_head: true,
                _head_arena: head_arena,
                layers,
                dspark,
                final_norm: hb.add(h0_layout.final_norm_off) as *mut u16,
                head: HeadWeight::Exl3(h0_layout.head_off.resolve(hb)),
                vocab_start: h0_layout.vocab_start,
                vocab_local: h0_layout.vocab_local,
                inv_freqs_swa: hb.add(h0_layout.inv_freqs_swa_off) as *mut f32,
                inv_freqs_comp: hb.add(h0_layout.inv_freqs_comp_off) as *mut f32,
                lora: None,
                total_gpu_bytes,
            },
            embed_host,
        ))
    }
}

/// Asymmetric PP2 EXL3 Loader (20L + 20L): Stage 0 on node0 + zero-disk stream Stage 1 to node1.
pub fn load_full_model_pp2_rank0_and_stream(
    model_dir: &Path,
    dwm_overlay_dir: Option<&Path>,
    engram_dir: Option<&Path>,
    cfg: &ModelConfig,
    split_layer: usize,
    load_dspark: bool,
    rank1_stream: &mut TcpStream,
) -> Result<(FullModelGpuWeights, NaiziEmbedHost, bool)> {
    let t0 = Instant::now();
    let tc = &cfg.text_config;
    let mut store = SafetensorsIndex::open_lazy(model_dir)?;
    let mut ov_store = match dwm_overlay_dir {
        Some(d) => Some(SafetensorsIndex::open_lazy(d)?),
        None => None,
    };

    let embed_host = load_embed_host_bf16(&mut store)?;
    let has_dspark = load_dspark && store.has("mtp.0.main_proj.trellis");
    let r1_layers = tc.num_hidden_layers - split_layer;
    let cfg_raw = fs::read(model_dir.join("config.json"))?;
    send_framed_blob(rank1_stream, &(r1_layers, split_layer, tc.num_hidden_layers, 1usize, has_dspark), &cfg_raw)?;

    let mut layers = Vec::with_capacity(split_layer);
    let mut total_gpu_bytes = 0usize;
    for lid in 0..tc.num_hidden_layers {
        let prefix = format!("layers.{}", lid);
        let has_comp = cfg.is_kv_src(lid);
        let has_idx = cfg.is_index_src(lid);
        let has_eng = cfg.engram_idx(lid).is_some();

        if lid < split_layer {
            let (l0_layout, l0_slab) = stage_layer_blob(
                &mut store, ov_store.as_mut(), engram_dir, &prefix, has_comp, has_idx, has_eng,
                0, tc.n_routed_experts, false, 0, 1,
            )?;
            let lw = materialize_layer(&l0_layout, &l0_slab)?;
            total_gpu_bytes += lw.total_gpu_bytes;
            drop(l0_slab);
            layers.push(lw);
        } else {
            let (l1_layout, l1_slab) = stage_layer_blob(
                &mut store, ov_store.as_mut(), engram_dir, &prefix, has_comp, has_idx, has_eng,
                0, tc.n_routed_experts, false, 0, 1,
            )?;
            send_framed_blob(rank1_stream, &l1_layout, &l1_slab)?;
        }

        store.evict_all_shards();
        if let Some(ov) = ov_store.as_mut() {
            ov.evict_all_shards();
        }
    }

    let mut r0_freq_arena = ArenaBuilder::new(4096);
    let swa_f = cfg.compute_rope_inv_freqs(false);
    let cmp_f = cfg.compute_rope_inv_freqs(true);
    // SAFETY: `swa_f` and `cmp_f` are valid contiguous `Vec<f32>` buffers.
    let swa_off = r0_freq_arena.push_bytes(unsafe { std::slice::from_raw_parts(swa_f.as_ptr() as *const u8, swa_f.len() * 4) });
    let cmp_off = r0_freq_arena.push_bytes(unsafe { std::slice::from_raw_parts(cmp_f.as_ptr() as *const u8, cmp_f.len() * 4) });
    let r0_head_arena = r0_freq_arena.finalize()?;
    total_gpu_bytes += r0_head_arena.size;

    let (h1_layout, h1_slab) = stage_head_blob(&mut store, cfg, 0, 1)?;
    send_framed_blob(rank1_stream, &h1_layout, &h1_slab)?;

    if has_dspark {
        let (dm1, dm1_slab) = stage_dspark_meta_blob(&mut store, cfg, 0, 1)?;
        send_framed_blob(rank1_stream, &dm1, &dm1_slab)?;
        for m in 0..tc.num_nextn_predict_layers {
            let p = format!("mtp.{}", m);
            let (ml1, ml1_slab) = stage_layer_blob(&mut store, None, None, &p, false, false, false, 0, tc.dspark_n_routed_experts, false, 0, 1)?;
            send_framed_blob(rank1_stream, &ml1, &ml1_slab)?;
        }
        store.evict_all_shards();
        eprintln!("[NaiZi PP2] Streamed full 3-Layer DSpark -> Stage 1 (node1) in {:.1}s", t0.elapsed().as_secs_f64());
    }

    let hb = r0_head_arena.dev_base;
    // SAFETY: All offsets reside strictly inside `r0_head_arena`.
    unsafe {
        Ok((
            FullModelGpuWeights {
                rank: 0,
                world_size: 1,
                layer_start: 0,
                layer_end: split_layer,
                has_head: false,
                _head_arena: r0_head_arena,
                layers,
                dspark: None,
                final_norm: std::ptr::null_mut(),
                head: HeadWeight::Exl3(Exl3Weight {
                    trellis: std::ptr::null_mut(),
                    suh: std::ptr::null_mut(),
                    svh: std::ptr::null_mut(),
                    k: 0,
                    n: 0,
                    rate_x2: 0,
                    codebook: 0,
                }),
                vocab_start: 0,
                vocab_local: tc.vocab_size,
                inv_freqs_swa: hb.add(swa_off) as *mut f32,
                inv_freqs_comp: hb.add(cmp_off) as *mut f32,
                lora: None,
                total_gpu_bytes,
            },
            embed_host,
            has_dspark,
        ))
    }
}

/// Rank 1 (`node1`): Receives pre-sharded EXL3 single-slab arenas straight from Rank 0 over 200GbE TCP.
pub fn recv_full_model_rank1(stream: &mut TcpStream) -> Result<(ModelConfig, FullModelGpuWeights)> {
    let t0 = Instant::now();
    let ((num_layers, layer_start, layer_end, tp_world_size, has_dspark), cfg_raw): ((usize, usize, usize, usize, bool), Vec<u8>) = recv_framed_blob(stream)?;
    let cfg: ModelConfig = serde_json::from_slice(&cfg_raw)?;
    let tc = &cfg.text_config;

    let mut layers = Vec::with_capacity(num_layers);
    let mut total_gpu_bytes = 0usize;
    for lid in 0..num_layers {
        let (layout, slab): (LayerArenaLayout, Vec<u8>) = recv_framed_blob(stream)?;
        let lw = materialize_layer(&layout, &slab)?;
        total_gpu_bytes += lw.total_gpu_bytes;
        layers.push(lw);
        if (lid + 1) % 5 == 0 || lid + 1 == num_layers {
            let mut free_b = 0usize;
            let mut tot_b = 0usize;
            // SAFETY: Valid stack pointers passed to cudaMemGetInfo.
            unsafe { cudaMemGetInfo(&mut free_b, &mut tot_b) };
            eprintln!(
                "[NaiZi Rank 1] Received Layer {:02}/{} over 200GbE | GPU={:.2} GiB (Free {:.2} GiB) | {:.1}s",
                lid + 1, num_layers,
                total_gpu_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                free_b as f64 / (1024.0 * 1024.0 * 1024.0),
                t0.elapsed().as_secs_f64()
            );
        }
    }

    let (h_layout, h_slab): (HeadArenaLayout, Vec<u8>) = recv_framed_blob(stream)?;
    let head_arena = GpuArena::from_host_slice(&h_slab)?;
    total_gpu_bytes += head_arena.size;

    let dspark = if has_dspark {
        let (dm, dm_slab): (DsparkMetaLayout, Vec<u8>) = recv_framed_blob(stream)?;
        let dm_arena = GpuArena::from_host_slice(&dm_slab)?;
        let mut d_bytes = dm_arena.size;
        let mut d_layers = Vec::with_capacity(tc.num_nextn_predict_layers);
        for _ in 0..tc.num_nextn_predict_layers {
            let (ml, ml_slab): (LayerArenaLayout, Vec<u8>) = recv_framed_blob(stream)?;
            let lw = materialize_layer(&ml, &ml_slab)?;
            d_bytes += lw.total_gpu_bytes;
            d_layers.push(lw);
        }
        total_gpu_bytes += d_bytes;
        let db = dm_arena.dev_base;
        // SAFETY: All offsets reside strictly inside `dm_arena`.
        unsafe {
            Some(DsparkGpuWeights {
                _arena: dm_arena,
                main_proj: LinearWeight::Exl3(dm.main_proj_off.resolve(db)),
                main_norm: db.add(dm.main_norm_off) as *mut u16,
                layers: d_layers,
                final_norm: db.add(dm.final_norm_off) as *mut u16,
                markov_embed: db.add(dm.markov_embed_off) as *mut u16,
                markov_head: db.add(dm.markov_head_off) as *mut u16,
                confidence_proj: dm.confidence_proj_off.map(|o| db.add(o) as *mut f32).unwrap_or(std::ptr::null_mut()),
                markov_rank: dm.markov_rank,
                total_gpu_bytes: d_bytes,
            })
        }
    } else {
        None
    };

    #[cfg(target_os = "linux")]
    // SAFETY: Returning freed temporary receive arenas to the OS after model load is always safe.
    unsafe { libc::malloc_trim(0); }

    let hb = head_arena.dev_base;
    eprintln!(
        "[NaiZi Rank 1] ALL WEIGHTS RECEIVED ({:.2} GiB) in {:.1}s (0 GiB disk used!)",
        total_gpu_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        t0.elapsed().as_secs_f64()
    );
    // SAFETY: All offsets reside strictly inside `head_arena`.
    unsafe {
        Ok((
            cfg,
            FullModelGpuWeights {
                rank: 1,
                world_size: tp_world_size,
                layer_start,
                layer_end,
                has_head: true,
                _head_arena: head_arena,
                layers,
                dspark,
                final_norm: hb.add(h_layout.final_norm_off) as *mut u16,
                head: HeadWeight::Exl3(h_layout.head_off.resolve(hb)),
                vocab_start: h_layout.vocab_start,
                vocab_local: h_layout.vocab_local,
                inv_freqs_swa: hb.add(h_layout.inv_freqs_swa_off) as *mut f32,
                inv_freqs_comp: hb.add(h_layout.inv_freqs_comp_off) as *mut f32,
                lora: None,
                total_gpu_bytes,
            },
        ))
    }
}
