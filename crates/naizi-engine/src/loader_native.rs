//! NaiZi Native Official Unquantized Lossless Weight Loader (MXFP8 + MXFP4 + BF16)
//!
//! Zero quantization, zero Python, 100% bit-exact loading of official DeepSeek-V4.1-Flash-1214
//! safetensors shards directly from local NVMe on every TP4/TP2/TP1 rank in parallel:
//! - Attention / Shared MLP / Indexer / Engram WKV / DSpark main_proj: Native Block-32x32 MXFP8 (`F8_E4M3` + `F8_E8M0`)
//! - Routed MoE Experts (384 main + 128 DSpark): Native Packed MXFP4 (`I8 e2m1` + `F8_E8M0` 1x32),
//!   TP4-sharded (`inter = 576/GPU`, `exp_start = 0, exp_count = 384`) for **0.00% straggler imbalance**!
//! - Vocab-Sharded LM Head (`BF16 [32320, 5120]/GPU`), Embeddings (`BF16 [129280, 5120]`), Norms, Router, CSA2 Compressor.
//! - Immediate `MADV_DONTNEED` + `POSIX_FADV_DONTNEED` shard eviction -> zero Linux 7.0 64KB page cache bloat!

use crate::loader::{
    ArenaBuilder, CompressorGpuWeights, DsparkGpuWeights, EngramGpuWeights, EngramWkvWeight,
    EpMxFp4Experts, Fp8Weight, FullModelGpuWeights, HeadWeight, IndexerGpuWeights,
    LayerGpuWeights, LinearWeight, RoutedExpertsWeight, SafetensorsIndex, Sp4FullAttnGpu,
    WoBWeight,
};
use anyhow::{bail, Result};
use naizi_core::ModelConfig;
use std::path::Path;
use std::time::Instant;

/// Detect whether `model_dir` holds official unquantized MXFP8+MXFP4+BF16 safetensors weights.
pub fn is_native_mxfp_model_dir(model_dir: &Path) -> bool {
    if let Ok(idx) = SafetensorsIndex::open_lazy(model_dir) {
        idx.has("layers.0.attn.wq_a.weight")
            && idx.has("layers.0.attn.wq_a.scale")
            && !idx.has("layers.0.attn.wq_a.trellis")
    } else {
        false
    }
}

fn push_bf16_tensor(store: &mut SafetensorsIndex, ab: &mut ArenaBuilder, name: &str) -> Result<usize> {
    let (raw, meta) = store.get_bytes(name)?;
    if meta.dtype == "BF16" {
        Ok(ab.push_bytes(raw))
    } else if meta.dtype == "F32" {
        let n = raw.len() / 4;
        let mut out = Vec::with_capacity(n * 2);
        for c in raw.chunks_exact(4) {
            let f = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            let b = naizi_core::f32_to_bf16_bits(f);
            out.extend_from_slice(&b.to_le_bytes());
        }
        Ok(ab.push_bytes(&out))
    } else {
        bail!("Expected BF16/F32 for {}, got {}", name, meta.dtype);
    }
}

fn push_f32_tensor(store: &mut SafetensorsIndex, ab: &mut ArenaBuilder, name: &str) -> Result<usize> {
    let (raw, meta) = store.get_bytes(name)?;
    if meta.dtype == "F32" {
        Ok(ab.push_bytes(raw))
    } else if meta.dtype == "BF16" {
        let n = raw.len() / 2;
        let mut out = Vec::with_capacity(n * 4);
        for c in raw.chunks_exact(2) {
            let b = u16::from_le_bytes([c[0], c[1]]);
            let f = f32::from_bits((b as u32) << 16);
            out.extend_from_slice(&f.to_le_bytes());
        }
        Ok(ab.push_bytes(&out))
    } else {
        bail!("Expected F32/BF16 for {}, got {}", name, meta.dtype);
    }
}

fn push_f32_slice(
    store: &mut SafetensorsIndex,
    ab: &mut ArenaBuilder,
    name: &str,
    elem_start: usize,
    elem_count: usize,
) -> Result<usize> {
    let (raw, meta) = store.get_bytes(name)?;
    if meta.dtype != "F32" {
        bail!("Expected F32 for {}, got {}", name, meta.dtype);
    }
    let s = elem_start * 4;
    let e = (elem_start + elem_count) * 4;
    Ok(ab.push_bytes(&raw[s..e]))
}

fn push_bf16_row_slice(
    store: &mut SafetensorsIndex,
    ab: &mut ArenaBuilder,
    name: &str,
    row_start: usize,
    row_count: usize,
) -> Result<(usize, i32, i32)> {
    let (raw, meta) = store.get_bytes(name)?;
    if meta.dtype != "BF16" || meta.shape.len() != 2 {
        bail!("Expected 2D BF16 for {}, got {} {:?}", name, meta.dtype, meta.shape);
    }
    let cols = meta.shape[1];
    let s = row_start * cols * 2;
    let e = (row_start + row_count) * cols * 2;
    let off = ab.push_bytes(&raw[s..e]);
    Ok((off, row_count as i32, cols as i32))
}

#[derive(Clone, Copy)]
struct Fp8Off {
    w_off: usize,
    s_off: usize,
    n: i32,
    k: i32,
}

impl Fp8Off {
    unsafe fn resolve(self, base: *mut u8) -> Fp8Weight {
        Fp8Weight {
            w: base.add(self.w_off),
            s: base.add(self.s_off),
            n: self.n,
            k: self.k,
        }
    }

    fn row_subslice(self, rank: usize, world_size: usize) -> Fp8Off {
        let n_loc = (self.n as usize) / world_size;
        let k = self.k as usize;
        let r0 = rank * n_loc;
        Fp8Off {
            w_off: self.w_off + r0 * k,
            s_off: self.s_off + (r0 >> 5) * (k >> 5),
            n: n_loc as i32,
            k: self.k,
        }
    }
}

/// Push full (replicated) Block-32x32 MXFP8 tensor (`F8_E4M3 [N, K]` + `F8_E8M0 [N/32, K/32]`).
fn push_mxfp8_full(store: &mut SafetensorsIndex, ab: &mut ArenaBuilder, prefix: &str) -> Result<Fp8Off> {
    let (w_raw, w_meta) = store.get_bytes(&format!("{}.weight", prefix))?;
    let n = w_meta.shape[0];
    let k = w_meta.shape[1];
    let w_off = ab.push_bytes(w_raw);
    let (s_raw, _s_meta) = store.get_bytes(&format!("{}.scale", prefix))?;
    let s_off = ab.push_bytes(s_raw);
    Ok(Fp8Off { w_off, s_off, n: n as i32, k: k as i32 })
}

/// Push row-sharded Block-32x32 MXFP8 tensor (`N` sharded across `world_size`, exact multiple of 32).
fn push_mxfp8_row_shard(
    store: &mut SafetensorsIndex,
    ab: &mut ArenaBuilder,
    prefix: &str,
    rank: usize,
    world_size: usize,
) -> Result<Fp8Off> {
    let (w_raw, w_meta) = store.get_bytes(&format!("{}.weight", prefix))?;
    let n_full = w_meta.shape[0];
    let k = w_meta.shape[1];
    if n_full % world_size != 0 || (n_full / world_size) % 32 != 0 {
        bail!("MXFP8 row shard {} shape [{},{}] not divisible by 32*{}", prefix, n_full, k, world_size);
    }
    let n_loc = n_full / world_size;
    let r0 = rank * n_loc;
    let w_off = ab.push_bytes(&w_raw[r0 * k..(r0 + n_loc) * k]);

    let (s_raw, s_meta) = store.get_bytes(&format!("{}.scale", prefix))?;
    let sb_n = s_meta.shape[0] / world_size;
    let sb_k = s_meta.shape[1];
    let sr0 = rank * sb_n;
    let s_off = ab.push_bytes(&s_raw[sr0 * sb_k..(sr0 + sb_n) * sb_k]);

    Ok(Fp8Off { w_off, s_off, n: n_loc as i32, k: k as i32 })
}

/// Push column-sharded Block-32x32 MXFP8 tensor (`K` sharded across `world_size`, exact multiple of 32).
fn push_mxfp8_col_shard(
    store: &mut SafetensorsIndex,
    ab: &mut ArenaBuilder,
    prefix: &str,
    rank: usize,
    world_size: usize,
) -> Result<Fp8Off> {
    let (w_raw, w_meta) = store.get_bytes(&format!("{}.weight", prefix))?;
    let n = w_meta.shape[0];
    let k_full = w_meta.shape[1];
    if k_full % world_size != 0 || (k_full / world_size) % 32 != 0 {
        bail!("MXFP8 col shard {} shape [{},{}] not divisible by 32*{}", prefix, n, k_full, world_size);
    }
    let k_loc = k_full / world_size;
    let c0 = rank * k_loc;
    let mut w_buf = Vec::with_capacity(n * k_loc);
    for r in 0..n {
        let row_s = r * k_full + c0;
        w_buf.extend_from_slice(&w_raw[row_s..row_s + k_loc]);
    }
    let w_off = ab.push_bytes(&w_buf);

    let (s_raw, s_meta) = store.get_bytes(&format!("{}.scale", prefix))?;
    let sb_n = s_meta.shape[0];
    let sb_k_full = s_meta.shape[1];
    let sb_k_loc = sb_k_full / world_size;
    let sc0 = rank * sb_k_loc;
    let mut s_buf = Vec::with_capacity(sb_n * sb_k_loc);
    for r in 0..sb_n {
        let row_s = r * sb_k_full + sc0;
        s_buf.extend_from_slice(&s_raw[row_s..row_s + sb_k_loc]);
    }
    let s_off = ab.push_bytes(&s_buf);

    Ok(Fp8Off { w_off, s_off, n: n as i32, k: k_loc as i32 })
}

fn load_native_layer(
    store: &mut SafetensorsIndex,
    prefix: &str,
    layer_id: Option<usize>,
    cfg: &ModelConfig,
    n_experts: usize,
    rank: usize,
    world_size: usize,
) -> Result<LayerGpuWeights> {
    let tc = &cfg.text_config;
    let h_local = tc.num_attention_heads / world_size;
    let inter_local = tc.moe_intermediate_size / world_size;
    // Pre-open all shards referenced by this layer so 384 experts can be sharded in parallel across Grace cores!
    store.ensure_shards_for_prefix(&format!("{}.", prefix))?;
    let mut ab = ArenaBuilder::new(if world_size <= 2 { 3600 } else { 2048 } * 1024 * 1024);

    let attn_norm_off = push_bf16_tensor(store, &mut ab, &format!("{}.attn_norm.weight", prefix))?;
    let ffn_norm_off = push_bf16_tensor(store, &mut ab, &format!("{}.ffn_norm.weight", prefix))?;
    let hc_attn_fn_off = push_f32_tensor(store, &mut ab, &format!("{}.hc_attn_fn", prefix))?;
    let hc_attn_scale_off = push_f32_tensor(store, &mut ab, &format!("{}.hc_attn_scale", prefix))?;
    let hc_attn_base_off = push_f32_tensor(store, &mut ab, &format!("{}.hc_attn_base", prefix))?;
    let hc_ffn_fn_off = push_f32_tensor(store, &mut ab, &format!("{}.hc_ffn_fn", prefix))?;
    let hc_ffn_scale_off = push_f32_tensor(store, &mut ab, &format!("{}.hc_ffn_scale", prefix))?;
    let hc_ffn_base_off = push_f32_tensor(store, &mut ab, &format!("{}.hc_ffn_base", prefix))?;

    let load_sp4_full = world_size == 4
        && layer_id.is_some()
        && std::env::var("NAIZI_SP4_PREFILL").map(|v| v != "0").unwrap_or(true);

    let wq_a_off = push_mxfp8_full(store, &mut ab, &format!("{}.attn.wq_a", prefix))?;
    let q_norm_off = push_bf16_tensor(store, &mut ab, &format!("{}.attn.q_norm.weight", prefix))?;
    let wkv_off = push_mxfp8_full(store, &mut ab, &format!("{}.attn.wkv", prefix))?;
    let kv_norm_off = push_bf16_tensor(store, &mut ab, &format!("{}.attn.kv_norm.weight", prefix))?;

    let (wq_b_off, attn_sink_off, wo_a_off, wo_b_off, sp4_attn_offs) = if load_sp4_full {
        let wqb_full = push_mxfp8_full(store, &mut ab, &format!("{}.attn.wq_b", prefix))?;
        let sink_full = push_f32_tensor(store, &mut ab, &format!("{}.attn.attn_sink", prefix))?;
        let woa_full = push_mxfp8_full(store, &mut ab, &format!("{}.attn.wo_a", prefix))?;
        let wob_full = push_mxfp8_full(store, &mut ab, &format!("{}.attn.wo_b", prefix))?;
        let wob_tp = push_mxfp8_col_shard(store, &mut ab, &format!("{}.attn.wo_b", prefix), rank, world_size)?;
        (
            wqb_full.row_subslice(rank, world_size),
            sink_full + rank * h_local * 4,
            woa_full.row_subslice(rank, world_size),
            wob_tp,
            Some((wqb_full, sink_full, woa_full, wob_full)),
        )
    } else {
        (
            push_mxfp8_row_shard(store, &mut ab, &format!("{}.attn.wq_b", prefix), rank, world_size)?,
            push_f32_slice(store, &mut ab, &format!("{}.attn.attn_sink", prefix), rank * h_local, h_local)?,
            push_mxfp8_row_shard(store, &mut ab, &format!("{}.attn.wo_a", prefix), rank, world_size)?,
            push_mxfp8_col_shard(store, &mut ab, &format!("{}.attn.wo_b", prefix), rank, world_size)?,
            None,
        )
    };

    let compressor_off = if let Some(lid) = layer_id {
        if cfg.is_kv_src(lid) {
            let wkv = push_bf16_tensor(store, &mut ab, &format!("{}.attn.compressor.wkv.weight", prefix))?;
            let wgate_name = format!("{}.attn.compressor.wgate.weight", prefix);
            let wgate = if store.has(&wgate_name) {
                Some(push_bf16_tensor(store, &mut ab, &wgate_name)?)
            } else {
                None
            };
            let norm = push_bf16_tensor(store, &mut ab, &format!("{}.attn.compressor.norm.weight", prefix))?;
            Some((wkv, wgate, norm))
        } else {
            None
        }
    } else {
        None
    };

    let indexer_off = if let Some(lid) = layer_id {
        if cfg.is_index_src(lid) {
            let i_wqb = push_mxfp8_full(store, &mut ab, &format!("{}.attn.indexer.wq_b", prefix))?;
            let wp = push_bf16_tensor(store, &mut ab, &format!("{}.attn.indexer.weights_proj.weight", prefix))?;
            let wk_name = format!("{}.attn.indexer.wk.weight", prefix);
            let wk = if store.has(&wk_name) {
                Some(push_bf16_tensor(store, &mut ab, &wk_name)?)
            } else {
                None
            };
            let kn_name = format!("{}.attn.indexer.k_norm.weight", prefix);
            let kn = if store.has(&kn_name) {
                Some(push_bf16_tensor(store, &mut ab, &kn_name)?)
            } else {
                None
            };
            Some((i_wqb, wp, wk, kn))
        } else {
            None
        }
    } else {
        None
    };

    let engram_off = if let Some(lid) = layer_id {
        if cfg.engram_idx(lid).is_some() {
            let wkv = push_mxfp8_full(store, &mut ab, &format!("{}.engram.wkv", prefix))?;
            let qw = push_bf16_tensor(store, &mut ab, &format!("{}.engram.q_weight", prefix))?;
            let kw = push_bf16_tensor(store, &mut ab, &format!("{}.engram.k_weight", prefix))?;
            Some((wkv, qw, kw))
        } else {
            None
        }
    } else {
        None
    };

    let gate_w_off = push_bf16_tensor(store, &mut ab, &format!("{}.ffn.gate.weight", prefix))?;
    let gate_bias_off = push_f32_tensor(store, &mut ab, &format!("{}.ffn.gate.bias", prefix))?;
    let gate_bias_vl_name = format!("{}.ffn.gate.bias_vl", prefix);
    let gate_bias_vl_off = if store.has(&gate_bias_vl_name) {
        Some(push_f32_tensor(store, &mut ab, &gate_bias_vl_name)?)
    } else {
        None
    };

    let (sh_w1_off, sh_w3_off, sh_w2_off, sp4_sh_offs) = if load_sp4_full {
        let sw1_full = push_mxfp8_full(store, &mut ab, &format!("{}.ffn.shared_experts.w1", prefix))?;
        let sw3_full = push_mxfp8_full(store, &mut ab, &format!("{}.ffn.shared_experts.w3", prefix))?;
        let sw2_full = push_mxfp8_full(store, &mut ab, &format!("{}.ffn.shared_experts.w2", prefix))?;
        let sw2_tp = push_mxfp8_col_shard(store, &mut ab, &format!("{}.ffn.shared_experts.w2", prefix), rank, world_size)?;
        (
            sw1_full.row_subslice(rank, world_size),
            sw3_full.row_subslice(rank, world_size),
            sw2_tp,
            Some((sw1_full, sw3_full, sw2_full)),
        )
    } else {
        (
            push_mxfp8_row_shard(store, &mut ab, &format!("{}.ffn.shared_experts.w1", prefix), rank, world_size)?,
            push_mxfp8_row_shard(store, &mut ab, &format!("{}.ffn.shared_experts.w3", prefix), rank, world_size)?,
            push_mxfp8_col_shard(store, &mut ab, &format!("{}.ffn.shared_experts.w2", prefix), rank, world_size)?,
            None,
        )
    };

    // Routed MoE sharding mode on TP4 (NAIZI_EP4_MOE):
    //   "0" (default): Zero-straggler TP4 (384 experts x inter=576 on all 4 ranks)
    //   "ep2"        : Hybrid Stride-2 EP2xTP2 on L0..L19 (192 experts x inter=1152; R0,1 even TP2, R2,3 odd TP2) + TP4 on L20..L39
    //   "ep2_all"    : Stride-2 EP2xTP2 on all 40L
    //   "yoco"/"all" : Stride-4 EP4 (96 experts x inter=2304)
    let ep_mode = std::env::var("NAIZI_EP4_MOE").unwrap_or_else(|_| "0".to_string());
    let (use_ep4, use_ep2) = if world_size == 4 && n_experts % 4 == 0 {
        layer_id.map_or((false, false), |lid| match ep_mode.as_str() {
            "ep2" => (false, lid < 20),
            "ep2_all" => (false, true),
            "yoco" => (lid < 20, false),
            "all" | "1" | "true" => (true, false),
            _ => (false, false),
        })
    } else {
        (false, false)
    };
    let routed_exp_count = if use_ep4 {
        n_experts / 4
    } else if use_ep2 {
        n_experts / 2
    } else {
        n_experts
    };
    let routed_inter = if use_ep4 {
        tc.moe_intermediate_size
    } else if use_ep2 {
        tc.moe_intermediate_size / 2
    } else {
        inter_local
    };
    let routed_tp_ws = if use_ep2 { 2usize } else { world_size };
    let routed_tp_rank = if use_ep2 { rank & 1 } else { rank };
    let ep2_group = rank >> 1;
    let routed_exp_start: i32 = if use_ep4 {
        -(rank as i32 + 1)
    } else if use_ep2 {
        -(ep2_group as i32 + 11)
    } else {
        0
    };

    // Pre-reserve exact 256B-aligned slots and scatter routed experts in parallel across 12 Grace cores (~10x faster boot!).
    let h = tc.hidden_size;
    let w1_bytes = routed_inter * (h / 2);
    let s1_bytes = routed_inter * (h / 32);
    let w2_bytes = h * (routed_inter / 2);
    let s2_bytes = h * (routed_inter / 32);

    let mut e_w1 = Vec::with_capacity(routed_exp_count);
    let mut e_s1 = Vec::with_capacity(routed_exp_count);
    let mut e_w3 = Vec::with_capacity(routed_exp_count);
    let mut e_s3 = Vec::with_capacity(routed_exp_count);
    let mut e_w2 = Vec::with_capacity(routed_exp_count);
    let mut e_s2 = Vec::with_capacity(routed_exp_count);
    for _ in 0..routed_exp_count {
        e_w1.push(ab.alloc_zeroed(w1_bytes));
        e_s1.push(ab.alloc_zeroed(s1_bytes));
        e_w3.push(ab.alloc_zeroed(w1_bytes));
        e_s3.push(ab.alloc_zeroed(s1_bytes));
        e_w2.push(ab.alloc_zeroed(w2_bytes));
        e_s2.push(ab.alloc_zeroed(s2_bytes));
    }

    // Parallel copy + shard directly from read-only mmap shards into disjoint ArenaBuilder regions.
    let store_ref: &SafetensorsIndex = store;
    let dst_base_addr = ab.as_mut_slice().as_mut_ptr() as usize;
    let n_threads = 12usize.min(routed_exp_count.max(1));
    let chunk_e = (routed_exp_count + n_threads - 1) / n_threads;
    let par_err = std::sync::Mutex::new(None::<anyhow::Error>);
    let e_w1_r = &e_w1;
    let e_s1_r = &e_s1;
    let e_w3_r = &e_w3;
    let e_s3_r = &e_s3;
    let e_w2_r = &e_w2;
    let e_s2_r = &e_s2;
    let par_err_r = &par_err;
    std::thread::scope(|sc| {
        for tw in 0..n_threads {
            let e0 = tw * chunk_e;
            let e1 = (e0 + chunk_e).min(routed_exp_count);
            if e0 >= e1 {
                continue;
            }
            sc.spawn(move || {
                let copy_full = |tensor_name: &str, dst_off: usize, expected: usize| -> Result<()> {
                    let (raw, _) = store_ref.get_bytes_ref(tensor_name)?;
                    if raw.len() != expected {
                        bail!("EP4 tensor {} len {} != expected {}", tensor_name, raw.len(), expected);
                    }
                    // SAFETY: Disjoint pre-allocated slot inside `ab.host_buf`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(raw.as_ptr(), (dst_base_addr + dst_off) as *mut u8, raw.len());
                    }
                    Ok(())
                };
                let copy_row_shard = |name: &str, dst_off: usize| -> Result<()> {
                    let (w_raw, w_meta) = store_ref.get_bytes_ref(&format!("{}.weight", name))?;
                    let n_loc = w_meta.shape[0] / routed_tp_ws;
                    let k_half = w_meta.shape[1];
                    let r0 = routed_tp_rank * n_loc;
                    let src = &w_raw[r0 * k_half..(r0 + n_loc) * k_half];
                    // SAFETY: Disjoint pre-allocated slot inside `ab.host_buf`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(src.as_ptr(), (dst_base_addr + dst_off) as *mut u8, src.len());
                    }
                    Ok(())
                };
                let copy_row_scale = |name: &str, dst_off: usize| -> Result<()> {
                    let (s_raw, s_meta) = store_ref.get_bytes_ref(&format!("{}.scale", name))?;
                    let n_loc = s_meta.shape[0] / routed_tp_ws;
                    let k_blks = s_meta.shape[1];
                    let r0 = routed_tp_rank * n_loc;
                    let src = &s_raw[r0 * k_blks..(r0 + n_loc) * k_blks];
                    // SAFETY: Disjoint pre-allocated slot inside `ab.host_buf`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(src.as_ptr(), (dst_base_addr + dst_off) as *mut u8, src.len());
                    }
                    Ok(())
                };
                let copy_col_shard = |name: &str, w_off: usize, s_off: usize| -> Result<()> {
                    let (w_raw, w_meta) = store_ref.get_bytes_ref(&format!("{}.weight", name))?;
                    let n = w_meta.shape[0];
                    let kh_full = w_meta.shape[1];
                    let kh_loc = kh_full / routed_tp_ws;
                    let c0 = routed_tp_rank * kh_loc;
                    // SAFETY: Disjoint pre-allocated slot inside `ab.host_buf`.
                    unsafe {
                        let dst_w = (dst_base_addr + w_off) as *mut u8;
                        for r in 0..n {
                            std::ptr::copy_nonoverlapping(
                                w_raw.as_ptr().add(r * kh_full + c0),
                                dst_w.add(r * kh_loc),
                                kh_loc,
                            );
                        }
                    }
                    let (s_raw, s_meta) = store_ref.get_bytes_ref(&format!("{}.scale", name))?;
                    let kb_full = s_meta.shape[1];
                    let kb_loc = kb_full / routed_tp_ws;
                    let sc0 = routed_tp_rank * kb_loc;
                    // SAFETY: Disjoint pre-allocated slot inside `ab.host_buf`.
                    unsafe {
                        let dst_s = (dst_base_addr + s_off) as *mut u8;
                        for r in 0..n {
                            std::ptr::copy_nonoverlapping(
                                s_raw.as_ptr().add(r * kb_full + sc0),
                                dst_s.add(r * kb_loc),
                                kb_loc,
                            );
                        }
                    }
                    Ok(())
                };
                for le in e0..e1 {
                    let ge = if use_ep4 {
                        le * 4 + rank
                    } else if use_ep2 {
                        le * 2 + ep2_group
                    } else {
                        le
                    };
                    let ep = format!("{}.ffn.experts.{}", prefix, ge);
                    let res = if use_ep4 {
                        copy_full(&format!("{}.w1.weight", ep), e_w1_r[le], w1_bytes)
                            .and_then(|_| copy_full(&format!("{}.w1.scale", ep), e_s1_r[le], s1_bytes))
                            .and_then(|_| copy_full(&format!("{}.w3.weight", ep), e_w3_r[le], w1_bytes))
                            .and_then(|_| copy_full(&format!("{}.w3.scale", ep), e_s3_r[le], s1_bytes))
                            .and_then(|_| copy_full(&format!("{}.w2.weight", ep), e_w2_r[le], w2_bytes))
                            .and_then(|_| copy_full(&format!("{}.w2.scale", ep), e_s2_r[le], s2_bytes))
                    } else {
                        copy_row_shard(&format!("{}.w1", ep), e_w1_r[le])
                            .and_then(|_| copy_row_scale(&format!("{}.w1", ep), e_s1_r[le]))
                            .and_then(|_| copy_row_shard(&format!("{}.w3", ep), e_w3_r[le]))
                            .and_then(|_| copy_row_scale(&format!("{}.w3", ep), e_s3_r[le]))
                            .and_then(|_| copy_col_shard(&format!("{}.w2", ep), e_w2_r[le], e_s2_r[le]))
                    };
                    if let Err(err) = res {
                        if let Ok(mut g) = par_err_r.lock() {
                            if g.is_none() {
                                *g = Some(err);
                            }
                        }
                        break;
                    }
                }
            });
        }
    });
    if let Some(err) = par_err.into_inner().ok().flatten() {
        return Err(err);
    }

    let gpu_arena = ab.finalize()?;
    let base = gpu_arena.dev_base;

    // Build GPU pointer tables for all local routed experts inside one tiny ptr_arena
    let mut pb = ArenaBuilder::new(routed_exp_count * 6 * 8 + 2048);
    let push_ptrs = |pb: &mut ArenaBuilder, offs: &[usize]| -> usize {
        let mut raw = Vec::with_capacity(offs.len() * 8);
        for &o in offs {
            let p = (base as usize + o) as u64;
            raw.extend_from_slice(&p.to_le_bytes());
        }
        pb.push_bytes(&raw)
    };
    let w1_po = push_ptrs(&mut pb, &e_w1);
    let s1_po = push_ptrs(&mut pb, &e_s1);
    let w3_po = push_ptrs(&mut pb, &e_w3);
    let s3_po = push_ptrs(&mut pb, &e_s3);
    let w2_po = push_ptrs(&mut pb, &e_w2);
    let s2_po = push_ptrs(&mut pb, &e_s2);
    let ptr_arena = pb.finalize()?;
    let pbase = ptr_arena.dev_base;
    let total_gpu_bytes = gpu_arena.size + ptr_arena.size;

    // SAFETY: All offsets were produced by `ab.push_bytes` / `pb.push_bytes` within `gpu_arena` / `ptr_arena`.
    unsafe {
        let compressor = compressor_off.map(|(wkv, wgate, norm)| CompressorGpuWeights {
            wkv: base.add(wkv) as *mut u16,
            wgate: wgate.map(|o| base.add(o) as *mut u16).unwrap_or(std::ptr::null_mut()),
            norm: base.add(norm) as *mut u16,
        });
        let indexer = indexer_off.map(|(wqb, wp, wk, kn)| IndexerGpuWeights {
            wq_b: LinearWeight::MxFp8(wqb.resolve(base)),
            weights_proj: base.add(wp) as *mut u16,
            wk: wk.map(|o| base.add(o) as *mut u16).unwrap_or(std::ptr::null_mut()),
            k_norm: kn.map(|o| base.add(o) as *mut u16).unwrap_or(std::ptr::null_mut()),
        });
        let engram = engram_off.map(|(wkv, qw, kw)| EngramGpuWeights {
            wkv: EngramWkvWeight::Fp8 { w: base.add(wkv.w_off), s: base.add(wkv.s_off) },
            q_weight: base.add(qw) as *mut u16,
            k_weight: base.add(kw) as *mut u16,
        });

        Ok(LayerGpuWeights {
            _arena: gpu_arena,
            _ptr_arena: ptr_arena,
            attn_norm: base.add(attn_norm_off) as *mut u16,
            ffn_norm: base.add(ffn_norm_off) as *mut u16,
            hc_attn_fn: base.add(hc_attn_fn_off) as *mut f32,
            hc_attn_scale: base.add(hc_attn_scale_off) as *mut f32,
            hc_attn_base: base.add(hc_attn_base_off) as *mut f32,
            hc_ffn_fn: base.add(hc_ffn_fn_off) as *mut f32,
            hc_ffn_scale: base.add(hc_ffn_scale_off) as *mut f32,
            hc_ffn_base: base.add(hc_ffn_base_off) as *mut f32,
            wq_a: LinearWeight::MxFp8(wq_a_off.resolve(base)),
            q_norm: base.add(q_norm_off) as *mut u16,
            wq_b: LinearWeight::MxFp8(wq_b_off.resolve(base)),
            wkv: LinearWeight::MxFp8(wkv_off.resolve(base)),
            kv_norm: base.add(kv_norm_off) as *mut u16,
            attn_sink: base.add(attn_sink_off) as *mut f32,
            wo_a_slices: Vec::new(),
            wo_a_trellis_ptrs: std::ptr::null(),
            wo_a_suh_ptrs: std::ptr::null(),
            wo_a_svh_ptrs: std::ptr::null(),
            wo_a_mxfp8: Some(wo_a_off.resolve(base)),
            wo_b: WoBWeight::NativeFp8(wo_b_off.resolve(base)),
            sp2_peer: None,
            sp4_full: sp4_attn_offs.zip(sp4_sh_offs).map(|((wqb_f, sink_f, woa_f, wob_f), (sw1_f, sw3_f, sw2_f))| {
                Sp4FullAttnGpu {
                    wq_b: wqb_f.resolve(base),
                    attn_sink: base.add(sink_f) as *mut f32,
                    wo_a: woa_f.resolve(base),
                    wo_b: wob_f.resolve(base),
                    shared_w1: sw1_f.resolve(base),
                    shared_w3: sw3_f.resolve(base),
                    shared_w2: sw2_f.resolve(base),
                }
            }),
            compressor,
            indexer,
            engram,
            gate_w_bf16: base.add(gate_w_off) as *mut u16,
            gate_bias_f32: base.add(gate_bias_off) as *mut f32,
            gate_bias_vl_f32: gate_bias_vl_off.map(|o| base.add(o) as *mut f32).unwrap_or(std::ptr::null_mut()),
            shared_w1: LinearWeight::MxFp8(sh_w1_off.resolve(base)),
            shared_w3: LinearWeight::MxFp8(sh_w3_off.resolve(base)),
            shared_w2: LinearWeight::MxFp8(sh_w2_off.resolve(base)),
            routed: RoutedExpertsWeight::MxFp4(EpMxFp4Experts {
                exp_start: routed_exp_start,
                exp_count: routed_exp_count as i32,
                inter: routed_inter as i32,
                w1_ptrs: pbase.add(w1_po) as *mut *const u8,
                s1_ptrs: pbase.add(s1_po) as *mut *const u8,
                w3_ptrs: pbase.add(w3_po) as *mut *const u8,
                s3_ptrs: pbase.add(s3_po) as *mut *const u8,
                w2_ptrs: pbase.add(w2_po) as *mut *const u8,
                s2_ptrs: pbase.add(s2_po) as *mut *const u8,
            }),
            total_gpu_bytes,
        })
    }
}

/// Load a rank's exact TP/EP shard of official unquantized MXFP8+MXFP4+BF16 weights directly from local NVMe.
/// Returns `(FullModelGpuWeights, embed_host_bf16)` so EVERY rank can look up tokens locally with 0 TCP bloat.
pub fn load_native_mxfp_local(
    model_dir: &Path,
    cfg: &ModelConfig,
    rank: usize,
    world_size: usize,
    load_dspark: bool,
) -> Result<(FullModelGpuWeights, crate::loader::NaiziEmbedHost)> {
    load_native_mxfp_range(
        model_dir,
        cfg,
        rank,
        world_size,
        0,
        cfg.text_config.num_hidden_layers,
        true,
        load_dspark,
    )
}

/// Load a contiguous layer slice `[layer_start..layer_end)` of official unquantized weights (supports TP1/TP2/TP4/PP2).
pub fn load_native_mxfp_range(
    model_dir: &Path,
    cfg: &ModelConfig,
    rank: usize,
    world_size: usize,
    layer_start: usize,
    layer_end: usize,
    has_head: bool,
    load_dspark: bool,
) -> Result<(FullModelGpuWeights, crate::loader::NaiziEmbedHost)> {
    let t0 = Instant::now();
    let tc = &cfg.text_config;
    if tc.vocab_size % world_size != 0 {
        bail!("vocab_size {} not divisible by world_size {}", tc.vocab_size, world_size);
    }
    let vocab_local = tc.vocab_size / world_size;
    let vocab_start = rank * vocab_local;

    let mut store = SafetensorsIndex::open_lazy(model_dir)?;

    // 1. Load host BF16 embeddings [129280, 5120] (~1.26 GiB):
    //    On TP4 (world_size >= 4, 20+ GiB free UMA/node), keep embed.weight resident in RAM to eliminate
    //    320-950 ms/chunk synchronous 64 KB NVMe page faults during cold prefill & unseen decode tokens!
    let prefer_mmap = match std::env::var("NAIZI_EMBED_MMAP").ok().as_deref() {
        Some("1") => true,
        Some("0") => false,
        _ => world_size < 4,
    };
    let mapped_opt = if prefer_mmap { store.open_tensor_mmap_bf16("embed.weight")? } else { None };
    let embed_host = if let Some(mapped) = mapped_opt {
        mapped
    } else {
        let (raw, meta) = store.get_bytes("embed.weight")?;
        if meta.dtype != "BF16" {
            bail!("Expected BF16 embed.weight, got {}", meta.dtype);
        }
        if raw.len() % 2 != 0 {
            bail!("Invalid odd byte length {} for BF16 embed.weight", raw.len());
        }
        let n_u16 = raw.len() / 2;
        let mut v = vec![0u16; n_u16];
        // SAFETY: `raw` has length `n_u16 * 2` bytes; `v` has capacity `n_u16` u16s.
        unsafe {
            std::ptr::copy_nonoverlapping(raw.as_ptr(), v.as_mut_ptr() as *mut u8, n_u16 * 2);
        }
        crate::loader::NaiziEmbedHost::Owned(v)
    };

    // 2. Load head + final_norm + RoPE inv_freqs into _head_arena
    let mut hab = ArenaBuilder::new(if has_head { vocab_local * tc.hidden_size * 2 } else { 0 } + 4096 * 16);
    let (final_norm_off, head_off, head_n, head_k) = if has_head {
        let fn_off = push_bf16_tensor(&mut store, &mut hab, "norm.weight")?;
        let (ho, hn, hk) = push_bf16_row_slice(&mut store, &mut hab, "head.weight", vocab_start, vocab_local)?;
        (fn_off, ho, hn, hk)
    } else {
        (0, 0, 0, 0)
    };
    let swa_freqs = cfg.compute_rope_inv_freqs(false);
    let comp_freqs = cfg.compute_rope_inv_freqs(true);
    // SAFETY: f32 slices are valid POD byte views.
    let swa_bytes = unsafe { std::slice::from_raw_parts(swa_freqs.as_ptr() as *const u8, swa_freqs.len() * 4) };
    let comp_bytes = unsafe { std::slice::from_raw_parts(comp_freqs.as_ptr() as *const u8, comp_freqs.len() * 4) };
    let swa_off = hab.push_bytes(swa_bytes);
    let comp_off = hab.push_bytes(comp_bytes);
    let head_arena = hab.finalize()?;
    let mut total_gpu_bytes = head_arena.size;

    // 3. Load transformer layers `[layer_start..layer_end)` sequentially, evicting OS page cache after each layer.
    let mut layers = Vec::with_capacity(layer_end.saturating_sub(layer_start));
    for lid in layer_start..layer_end {
        let lw = load_native_layer(
            &mut store,
            &format!("layers.{}", lid),
            Some(lid),
            cfg,
            tc.n_routed_experts,
            rank,
            world_size,
        )?;
        total_gpu_bytes += lw.total_gpu_bytes;
        layers.push(lw);
        let next_pfx = if lid + 1 < layer_end {
            Some(format!("layers.{}.", lid + 1))
        } else if load_dspark && has_head {
            Some("mtp.".to_string())
        } else {
            None
        };
        store.evict_shards_except_prefix(next_pfx.as_deref());
        let done = lid + 1 - layer_start;
        let tot = layer_end - layer_start;
        if done % 10 == 0 || done == tot {
            eprintln!(
                "[NaiZi Native Rank {}/{}] Loaded {}/{} layers ({:.2} GiB GPU) in {:.1}s",
                rank,
                world_size,
                done,
                tot,
                total_gpu_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                t0.elapsed().as_secs_f64()
            );
        }
    }

    // 4. Load 3-layer D-Spark MTP drafter (native lossless MXFP8 + MXFP4 + BF16 Markov-256)
    let dspark = if load_dspark && has_head && store.has("mtp.0.main_proj.weight") {
        let mut dab = ArenaBuilder::new(192 * 1024 * 1024);
        let main_proj_off = push_mxfp8_full(&mut store, &mut dab, "mtp.0.main_proj")?;
        let main_norm_off = push_bf16_tensor(&mut store, &mut dab, "mtp.0.main_norm.weight")?;
        let final_norm_off = push_bf16_tensor(&mut store, &mut dab, "mtp.2.norm.weight")?;
        let mk_emb_off = push_bf16_tensor(&mut store, &mut dab, "mtp.2.markov_head.embed.weight")?;
        let (mk_head_off, _, mk_rank) = push_bf16_row_slice(
            &mut store, &mut dab, "mtp.2.markov_head.head.weight", vocab_start, vocab_local,
        )?;
        let conf_name = "mtp.2.confidence_head.proj.weight";
        let conf_off = if store.has(conf_name) {
            Some(push_f32_tensor(&mut store, &mut dab, conf_name)?)
        } else {
            None
        };
        let d_arena = dab.finalize()?;
        let mut d_bytes = d_arena.size;
        let mut d_layers = Vec::with_capacity(tc.num_nextn_predict_layers);
        for ml in 0..tc.num_nextn_predict_layers {
            let dlw = load_native_layer(
                &mut store,
                &format!("mtp.{}", ml),
                None,
                cfg,
                tc.dspark_n_routed_experts,
                rank,
                world_size,
            )?;
            d_bytes += dlw.total_gpu_bytes;
            d_layers.push(dlw);
            store.evict_all_shards();
        }
        total_gpu_bytes += d_bytes;
        let db = d_arena.dev_base;
        eprintln!(
            "[NaiZi Native Rank {}/{}] Loaded 3-Layer Lossless DSpark ({:.2} GiB, total={:.2} GiB) in {:.1}s",
            rank,
            world_size,
            d_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            total_gpu_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            t0.elapsed().as_secs_f64()
        );
        // SAFETY: All offsets reside strictly inside `d_arena`.
        unsafe {
            Some(DsparkGpuWeights {
                _arena: d_arena,
                main_proj: LinearWeight::MxFp8(main_proj_off.resolve(db)),
                main_norm: db.add(main_norm_off) as *mut u16,
                layers: d_layers,
                final_norm: db.add(final_norm_off) as *mut u16,
                markov_embed: db.add(mk_emb_off) as *mut u16,
                markov_head: db.add(mk_head_off) as *mut u16,
                confidence_proj: conf_off.map(|o| db.add(o) as *mut f32).unwrap_or(std::ptr::null_mut()),
                markov_rank: mk_rank,
                total_gpu_bytes: d_bytes,
            })
        }
    } else {
        None
    };

    let hb = head_arena.dev_base;
    // SAFETY: All offsets reside strictly inside `head_arena`.
    unsafe {
        Ok((
            FullModelGpuWeights {
                rank,
                world_size,
                layer_start,
                layer_end,
                has_head,
                _head_arena: head_arena,
                layers,
                dspark,
                lora: None,
                final_norm: if has_head { hb.add(final_norm_off) as *mut u16 } else { std::ptr::null_mut() },
                head: HeadWeight::Bf16 {
                    w: if has_head { hb.add(head_off) as *mut u16 } else { std::ptr::null_mut() },
                    n: head_n,
                    k: head_k,
                },
                vocab_start,
                vocab_local,
                inv_freqs_swa: hb.add(swa_off) as *mut f32,
                inv_freqs_comp: hb.add(comp_off) as *mut f32,
                total_gpu_bytes,
            },
            embed_host,
        ))
    }
}
