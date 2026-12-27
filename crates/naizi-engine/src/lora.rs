//! Zero-Restart Blackwell `sm_121a` Multi-LoRA Loader & GPU Adapter Storage.
//!
//! Supports standard HuggingFace PEFT (`adapter_config.json` + `adapter_model.safetensors`)
//! targeting row-parallel `attn.wo_b` (and optional `shared_experts.w2`).
//!
//! Because both `wo_b` and `shared_experts.w2` are Row-Parallel under TP2/TP4, each rank holds
//! its local slice `A_tp = (alpha/r) * A[:, rank*K_local .. (rank+1)*K_local]` and full `B^T [r, H]`,
//! adding its partial LoRA delta BEFORE the existing Ring-4/TP2 AllReduce — ZERO extra RDMA!
//! For SP4 prefill (where every rank holds full `wo_b` / `shared_w2`), `A_full [r, K_full]` is also stored.

use anyhow::{bail, Context, Result};
use libc::c_void;
use naizi_core::ModelConfig;
use naizi_ffi::{cudaFree, cudaMalloc, cudaMemcpy, cuda_check, CUDA_MEMCPY_HOST_TO_DEVICE};
use serde::Deserialize;
use std::collections::HashMap;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct LoraTargetGpu {
    /// Pre-scaled `[r, k_local]` BF16 for TP-sharded decode/prefill.
    pub a_tp: *mut u16,
    /// Pre-scaled `[r, k_full]` BF16 for SP4 full-width prefill (equals `a_tp` when `world_size == 1`).
    pub a_full: *mut u16,
    /// Transposed `[r, n_out]` BF16 for coalesced BF162 up-projection.
    pub b_t: *mut u16,
    pub rank_r: i32,
    pub k_local: i32,
    pub k_full: i32,
    pub n_out: i32,
}

#[derive(Debug, Default)]
pub struct LayerLoraGpu {
    pub wo_b: Option<LoraTargetGpu>,
    pub shared_w2: Option<LoraTargetGpu>,
}

pub struct LoraAdapterGpu {
    pub name: String,
    pub path: String,
    pub rank_r: usize,
    pub alpha: f32,
    pub num_tensors: usize,
    pub total_gpu_bytes: usize,
    pub layers: Vec<LayerLoraGpu>,
    allocs: Vec<*mut c_void>,
}

// SAFETY: Device buffers are exclusively owned by `LoraAdapterGpu` and accessed under engine synchronization.
unsafe impl Send for LoraAdapterGpu {}
unsafe impl Sync for LoraAdapterGpu {}

impl Drop for LoraAdapterGpu {
    fn drop(&mut self) {
        for &ptr in &self.allocs {
            if !ptr.is_null() {
                // SAFETY: Every pointer in `allocs` was allocated via `cudaMalloc` in `load_peft_adapter`.
                let _ = unsafe { cudaFree(ptr) };
            }
        }
    }
}

#[derive(Debug, Deserialize)]
struct PeftAdapterConfig {
    #[serde(default = "default_r")]
    r: usize,
    #[serde(default = "default_alpha")]
    lora_alpha: f32,
}
fn default_r() -> usize {
    1
}
fn default_alpha() -> f32 {
    1.0
}

#[derive(Debug, Deserialize)]
struct StTensorMeta {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

#[inline]
fn f32_to_bf16_rn(v: f32) -> u16 {
    naizi_core::f32_to_bf16_bits(v)
}

struct LoraAllocGuard(Vec<*mut c_void>);
impl Drop for LoraAllocGuard {
    fn drop(&mut self) {
        for p in self.0.drain(..) {
            if !p.is_null() {
                // SAFETY: Every pointer in `self.0` was allocated via `cudaMalloc` during this load.
                unsafe { let _ = cudaFree(p); }
            }
        }
    }
}

#[inline]
fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[inline]
fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1F) as i32;
    let mant = (h & 0x3FF) as u32;
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign << 31)
        } else {
            let v = (mant as f32) * 2.0f32.powi(-24);
            if sign != 0 { -v } else { v }
        }
    } else if exp == 31 {
        f32::from_bits((sign << 31) | 0x7F80_0000 | (mant << 13))
    } else {
        let e = ((exp - 15 + 127) as u32) << 23;
        f32::from_bits((sign << 31) | e | (mant << 13))
    }
}

fn read_tensor_f32_slice(st_bytes: &[u8], data_base: usize, meta: &StTensorMeta) -> Result<Vec<f32>> {
    if meta.data_offsets[1] < meta.data_offsets[0] {
        bail!("Invalid safetensors data_offsets {:?}", meta.data_offsets);
    }
    let start = data_base.saturating_add(meta.data_offsets[0]);
    let end = data_base.saturating_add(meta.data_offsets[1]);
    if end > st_bytes.len() || start > end {
        bail!("LoRA tensor offset [{}, {}) out of bounds (file {} B)", start, end, st_bytes.len());
    }
    let raw = &st_bytes[start..end];
    let len = raw.len();
    match meta.dtype.as_str() {
        "BF16" => {
            let mut out = Vec::with_capacity(len / 2);
            for ch in raw.chunks_exact(2) {
                out.push(bf16_to_f32(u16::from_le_bytes([ch[0], ch[1]])));
            }
            Ok(out)
        }
        "F16" => {
            let mut out = Vec::with_capacity(len / 2);
            for ch in raw.chunks_exact(2) {
                out.push(f16_to_f32(u16::from_le_bytes([ch[0], ch[1]])));
            }
            Ok(out)
        }
        "F32" => {
            let mut out = Vec::with_capacity(len / 4);
            for ch in raw.chunks_exact(4) {
                out.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
            }
            Ok(out)
        }
        other => bail!("Unsupported LoRA tensor dtype `{}`", other),
    }
}

fn upload_bf16_vec(data: &[u16], allocs: &mut Vec<*mut c_void>, total_bytes: &mut usize) -> Result<*mut u16> {
    let bytes = data.len() * 2;
    let mut ptr: *mut c_void = std::ptr::null_mut();
    // SAFETY: Standard CUDA device allocation & synchronous host-to-device copy during adapter load.
    cuda_check(unsafe { cudaMalloc(&mut ptr, bytes.max(16)) }, "lora cudaMalloc")?;
    allocs.push(ptr);
    *total_bytes += bytes;
    if bytes > 0 {
        cuda_check(
            unsafe { cudaMemcpy(ptr, data.as_ptr() as *const c_void, bytes, CUDA_MEMCPY_HOST_TO_DEVICE) },
            "lora cudaMemcpy",
        )?;
    }
    Ok(ptr as *mut u16)
}

/// Load a standard PEFT LoRA adapter directory (`adapter_config.json` + `adapter_model.safetensors`)
/// sharded cleanly for `(rank, world_size)` across local layers `[layer_start .. layer_end)`.
pub fn load_peft_adapter(
    dir: &Path,
    cfg: &ModelConfig,
    rank: usize,
    world_size: usize,
    layer_start: usize,
    layer_end: usize,
) -> Result<LoraAdapterGpu> {
    let cfg_path = dir.join("adapter_config.json");
    let st_path = dir.join("adapter_model.safetensors");
    if !st_path.exists() {
        bail!("LoRA weights not found at {}", st_path.display());
    }
    let cfg_bytes = if cfg_path.exists() {
        Some(std::fs::read(&cfg_path).with_context(|| format!("Reading {}", cfg_path.display()))?)
    } else {
        None
    };
    let st_bytes = std::fs::read(&st_path).with_context(|| format!("Reading {}", st_path.display()))?;
    let name = dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("lora")
        .to_string();
    let path_label = dir.to_string_lossy().into_owned();
    load_peft_adapter_from_bytes(
        &name,
        &path_label,
        cfg_bytes.as_deref(),
        &st_bytes,
        cfg,
        rank,
        world_size,
        layer_start,
        layer_end,
    )
}

/// Load a PEFT LoRA adapter directly from in-memory bytes (used by zero-disk worker ranks!).
pub fn load_peft_adapter_from_bytes(
    name: &str,
    path_label: &str,
    cfg_json: Option<&[u8]>,
    st_bytes: &[u8],
    cfg: &ModelConfig,
    rank: usize,
    world_size: usize,
    layer_start: usize,
    layer_end: usize,
) -> Result<LoraAdapterGpu> {
    let peft_cfg: PeftAdapterConfig = match cfg_json {
        Some(raw) if !raw.is_empty() => {
            serde_json::from_slice(raw).context("Parsing adapter_config.json bytes")?
        }
        _ => PeftAdapterConfig { r: 1, lora_alpha: 1.0 },
    };
    if peft_cfg.r == 0 || peft_cfg.r > 64 {
        bail!("LoRA rank r={} out of supported range 1..=64", peft_cfg.r);
    }
    if st_bytes.len() < 8 {
        bail!("LoRA safetensors payload truncated ({} B)", st_bytes.len());
    }
    let hlen = u64::from_le_bytes([
        st_bytes[0], st_bytes[1], st_bytes[2], st_bytes[3],
        st_bytes[4], st_bytes[5], st_bytes[6], st_bytes[7],
    ]) as usize;
    let data_base = 8usize.saturating_add(hlen);
    if data_base > st_bytes.len() {
        bail!("LoRA safetensors header length {} exceeds payload {} B", hlen, st_bytes.len());
    }
    let hdr_bytes = &st_bytes[8..data_base];

    let raw_hdr: serde_json::Value = serde_json::from_slice(hdr_bytes)?;
    let obj = raw_hdr.as_object().ok_or_else(|| anyhow::anyhow!("Invalid safetensors header"))?;
    let mut metas: HashMap<String, StTensorMeta> = HashMap::new();
    for (k, v) in obj {
        if k == "__metadata__" {
            continue;
        }
        if let Ok(m) = serde_json::from_value::<StTensorMeta>(v.clone()) {
            metas.insert(k.clone(), m);
        }
    }

    let tc = &cfg.text_config;
    let h = tc.hidden_size;
    let wo_b_k_full = tc.o_groups * tc.o_lora_rank;
    let sh_w2_k_full = tc.moe_intermediate_size;
    let local_layers = layer_end.saturating_sub(layer_start);
    let mut layers: Vec<LayerLoraGpu> = (0..local_layers).map(|_| LayerLoraGpu::default()).collect();
    let mut alloc_guard = LoraAllocGuard(Vec::new());
    let mut total_gpu_bytes: usize = 0;
    let mut num_tensors: usize = 0;

    let find_pair = |metas: &HashMap<String, StTensorMeta>, lid: usize, suffix: &str| -> Option<(String, String)> {
        let prefixes = [
            format!("base_model.model.model.layers.{}.{}", lid, suffix),
            format!("base_model.model.layers.{}.{}", lid, suffix),
            format!("model.layers.{}.{}", lid, suffix),
            format!("layers.{}.{}", lid, suffix),
        ];
        for p in &prefixes {
            let ka = format!("{}.lora_A.weight", p);
            let kb = format!("{}.lora_B.weight", p);
            if metas.contains_key(&ka) && metas.contains_key(&kb) {
                return Some((ka, kb));
            }
            let ka2 = format!("{}.lora_A.default.weight", p);
            let kb2 = format!("{}.lora_B.default.weight", p);
            if metas.contains_key(&ka2) && metas.contains_key(&kb2) {
                return Some((ka2, kb2));
            }
        }
        None
    };

    let build_target = |ka: &str,
                        kb: &str,
                        k_full: usize,
                        n_out: usize,
                        allocs: &mut Vec<*mut c_void>,
                        total_bytes: &mut usize|
     -> Result<LoraTargetGpu> {
        let ma = metas.get(ka).ok_or_else(|| anyhow::anyhow!("Missing {}", ka))?;
        let mb = metas.get(kb).ok_or_else(|| anyhow::anyhow!("Missing {}", kb))?;
        if ma.shape.len() != 2 || mb.shape.len() != 2 {
            bail!("Invalid LoRA rank shape for {} / {}", ka, kb);
        }
        let r = ma.shape[0];
        if r == 0 || r > 64 || ma.shape[1] != k_full || mb.shape[0] != n_out || mb.shape[1] != r {
            bail!(
                "LoRA shape mismatch for {}: A={:?} (expected [r,{}]), B={:?} (expected [{},r])",
                ka, ma.shape, k_full, mb.shape, n_out
            );
        }
        let scale = peft_cfg.lora_alpha / (r as f32);
        let a_f32 = read_tensor_f32_slice(st_bytes, data_base, ma)?;
        let b_f32 = read_tensor_f32_slice(st_bytes, data_base, mb)?;
        if a_f32.len() != r * k_full || b_f32.len() != n_out * r {
            bail!(
                "LoRA tensor byte length mismatch for {}: A={} (expected {}), B={} (expected {})",
                ka, a_f32.len(), r * k_full, b_f32.len(), n_out * r
            );
        }
        if world_size == 0 || k_full % world_size != 0 {
            bail!("LoRA k_full={} is not divisible by world_size={}", k_full, world_size);
        }

        // Pre-scale A by alpha/r and convert to BF16 [r, k_full]
        let a_full_bf16: Vec<u16> = a_f32.iter().map(|&v| f32_to_bf16_rn(v * scale)).collect();
        let k_local = k_full / world_size;
        let k_off = rank * k_local;

        let a_full_ptr = upload_bf16_vec(&a_full_bf16, allocs, total_bytes)?;
        let a_tp_ptr = if world_size == 1 {
            a_full_ptr
        } else {
            let mut a_tp_bf16 = Vec::with_capacity(r * k_local);
            for ri in 0..r {
                let row = &a_full_bf16[ri * k_full + k_off..ri * k_full + k_off + k_local];
                a_tp_bf16.extend_from_slice(row);
            }
            upload_bf16_vec(&a_tp_bf16, allocs, total_bytes)?
        };

        // Transpose B [n_out, r] -> B_T [r, n_out] BF16 for coalesced BF162 reads
        let mut b_t_bf16 = vec![0u16; r * n_out];
        for col in 0..n_out {
            for ri in 0..r {
                b_t_bf16[ri * n_out + col] = f32_to_bf16_rn(b_f32[col * r + ri]);
            }
        }
        let b_t_ptr = upload_bf16_vec(&b_t_bf16, allocs, total_bytes)?;

        Ok(LoraTargetGpu {
            a_tp: a_tp_ptr,
            a_full: a_full_ptr,
            b_t: b_t_ptr,
            rank_r: r as i32,
            k_local: k_local as i32,
            k_full: k_full as i32,
            n_out: n_out as i32,
        })
    };

    for lid in layer_start..layer_end {
        let local_idx = lid - layer_start;
        if let Some((ka, kb)) = find_pair(&metas, lid, "attn.wo_b")
            .or_else(|| find_pair(&metas, lid, "self_attn.wo_b"))
        {
            let tgt = build_target(&ka, &kb, wo_b_k_full, h, &mut alloc_guard.0, &mut total_gpu_bytes)?;
            layers[local_idx].wo_b = Some(tgt);
            num_tensors += 2;
        }
        if let Some((ka, kb)) = find_pair(&metas, lid, "mlp.shared_experts.w2")
            .or_else(|| find_pair(&metas, lid, "ffn.shared_experts.w2"))
        {
            let tgt = build_target(&ka, &kb, sh_w2_k_full, h, &mut alloc_guard.0, &mut total_gpu_bytes)?;
            layers[local_idx].shared_w2 = Some(tgt);
            num_tensors += 2;
        }
    }

    Ok(LoraAdapterGpu {
        name: name.to_string(),
        path: path_label.to_string(),
        rank_r: peft_cfg.r,
        alpha: peft_cfg.lora_alpha,
        num_tensors,
        total_gpu_bytes,
        layers,
        allocs: std::mem::take(&mut alloc_guard.0),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_roundtrip_is_accurate() {
        for &v in &[0.0f32, 1.0, -2.5, 0.03125, -123.5] {
            let b = f32_to_bf16_rn(v);
            assert!((bf16_to_f32(b) - v).abs() <= 1e-2);
        }
    }

    #[test]
    fn f16_decode_handles_normal_and_zero() {
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f16_to_f32(0xC000), -2.0);
    }
}
