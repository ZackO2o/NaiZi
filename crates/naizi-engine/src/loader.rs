//! NaiZi Native Safetensors Single-Slab GPU Arena Loader & BF16 Vision Tower Loader.
//!
//! Hardware-engineered for NVIDIA DGX Spark GB10 Linux (64KB-page UMA):
//! - Single-Slab `GpuArena` allocator: 1 contiguous `cudaMalloc` per layer instead of hundreds of
//!   small allocations, eliminating UVM 2MiB page fragmentation across all 40 layers.
//! - Direct `libc::mmap` with immediate `MADV_DONTNEED` + `POSIX_FADV_DONTNEED` shard eviction
//!   after each layer so OS page cache stays near 0 MiB during boot.
//! - Loads ONLY official unmodified Hugging Face `safetensors` (`MXFP8`, `MXFP4`, `BF16`, `F32`).

use naizi_core::{f32_to_bf16_bits, ModelConfig};
use naizi_ffi::*;
use anyhow::{bail, Context, Result};
use libc::c_void;
use serde::Deserialize;
use std::collections::HashMap;
use std::fs;
#[cfg(unix)]
use std::fs::File;
#[cfg(unix)]
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::time::Instant;

#[derive(Debug, Deserialize)]
struct IndexJson {
    weight_map: HashMap<String, String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TensorMeta {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data_offsets: [usize; 2],
}

#[cfg(unix)]
pub struct RawMmap {
    file: File,
    ptr: *mut u8,
    len: usize,
}

#[cfg(unix)]
// SAFETY: Handle owns exclusive CUDA/RDMA/UMA resources moved between threads under engine synchronization.
unsafe impl Send for RawMmap {}
#[cfg(unix)]
unsafe impl Sync for RawMmap {}

#[cfg(unix)]
impl RawMmap {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("Failed opening {}", path.display()))?;
        let len = file.metadata()?.len() as usize;
        if len < 8 {
            bail!("Truncated safetensors file: {}", path.display());
        }
        // SAFETY: File descriptor and aligned buffer pointers satisfy POSIX/Linux mmap invariants.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            bail!("mmap failed for {}", path.display());
        }
        // SAFETY: Valid mmap region of length `len`.
        unsafe {
            libc::madvise(ptr, len, libc::MADV_SEQUENTIAL);
        }
        Ok(Self {
            file,
            ptr: ptr as *mut u8,
            len,
        })
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: Mapped region is read-only and live for the lifetime of `RawMmap`.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    pub fn drop_page_cache(&self) {
        // SAFETY: Valid mmap region and open file descriptor.
        unsafe {
            libc::madvise(self.ptr as *mut c_void, self.len, libc::MADV_DONTNEED);
            #[cfg(target_os = "linux")]
            libc::posix_fadvise(self.file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
        }
    }

    pub fn advise_random(&self) {
        // SAFETY: Valid mmap region of length `len`.
        unsafe {
            libc::madvise(self.ptr as *mut c_void, self.len, libc::MADV_RANDOM);
        }
    }
}

/// Host BF16 token embedding table (`embed.weight`, ~1.26 GiB).
/// Uses a zero-copy read-only file-backed `mmap` on Linux/Unix when `NAIZI_EMBED_MMAP != 0`
/// (reclaiming ~1.26 GiB of un-reclaimable anonymous Host UMA on GB10!), falling back cleanly
/// to an owned `Vec<u16>` on non-Unix or non-BF16/unaligned checkpoints.
pub enum NaiziEmbedHost {
    Owned(Vec<u16>),
    #[cfg(unix)]
    MmapFile {
        mmap: RawMmap,
        byte_off: usize,
        len_u16: usize,
    },
}

impl std::ops::Deref for NaiziEmbedHost {
    type Target = [u16];

    #[inline]
    fn deref(&self) -> &[u16] {
        match self {
            Self::Owned(v) => v.as_slice(),
            #[cfg(unix)]
            Self::MmapFile { mmap, byte_off, len_u16 } => {
                // SAFETY: `byte_off` was verified 2-byte aligned and `byte_off + len_u16 * 2 <= mmap.len`.
                unsafe {
                    let ptr = mmap.as_slice().as_ptr().add(*byte_off) as *const u16;
                    std::slice::from_raw_parts(ptr, *len_u16)
                }
            }
        }
    }
}

impl NaiziEmbedHost {
    pub fn is_mmap(&self) -> bool {
        match self {
            Self::Owned(_) => false,
            #[cfg(unix)]
            Self::MmapFile { .. } => true,
        }
    }
}

#[cfg(unix)]
impl Drop for RawMmap {
    fn drop(&mut self) {
        // SAFETY: Valid mmap region owned exclusively by `self`.
        unsafe {
            libc::munmap(self.ptr as *mut c_void, self.len);
        }
    }
}

#[cfg(not(unix))]
pub struct RawMmap {
    data: Vec<u8>,
}

#[cfg(not(unix))]
impl RawMmap {
    pub fn open(path: &Path) -> Result<Self> {
        let data = std::fs::read(path).with_context(|| format!("Failed reading {}", path.display()))?;
        if data.len() < 8 {
            bail!("Truncated safetensors file: {}", path.display());
        }
        Ok(Self { data })
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        &self.data
    }

    pub fn drop_page_cache(&self) {}
}

pub struct ShardView {
    pub mmap: RawMmap,
    pub data_base: usize,
    pub metas: HashMap<String, TensorMeta>,
}

impl ShardView {
    pub fn open(path: &Path) -> Result<Self> {
        let mmap = RawMmap::open(path)?;
        let bytes = mmap.as_slice();
        if bytes.len() < 8 {
            bail!("Safetensors shard {} too short (< 8 bytes)", path.display());
        }
        let hdr_len = u64::from_le_bytes(bytes[0..8].try_into()?) as usize;
        let data_base = 8usize
            .checked_add(hdr_len)
            .ok_or_else(|| anyhow::anyhow!("Safetensors header length overflow in {}", path.display()))?;
        let hdr_slice = bytes
            .get(8..data_base)
            .ok_or_else(|| anyhow::anyhow!("Safetensors header truncated in {}", path.display()))?;
        let raw_hdr: serde_json::Value = serde_json::from_slice(hdr_slice)?;
        let mut metas = HashMap::new();
        if let Some(obj) = raw_hdr.as_object() {
            for (k, v) in obj {
                if k == "__metadata__" {
                    continue;
                }
                if let Ok(tm) = serde_json::from_value::<TensorMeta>(v.clone()) {
                    metas.insert(k.clone(), tm);
                }
            }
        }
        Ok(Self {
            mmap,
            data_base,
            metas,
        })
    }

    pub fn get_bytes(&self, name: &str) -> Result<(&[u8], &TensorMeta)> {
        let meta = self
            .metas
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("Tensor not found in shard: {}", name))?;
        let s = self
            .data_base
            .checked_add(meta.data_offsets[0])
            .ok_or_else(|| anyhow::anyhow!("Tensor start offset overflow for {}", name))?;
        let e = self
            .data_base
            .checked_add(meta.data_offsets[1])
            .ok_or_else(|| anyhow::anyhow!("Tensor end offset overflow for {}", name))?;
        let slice = self
            .mmap
            .as_slice()
            .get(s..e)
            .ok_or_else(|| anyhow::anyhow!("Tensor slice {}..{} out of bounds for {}", s, e, name))?;
        Ok((slice, meta))
    }
}

pub struct SafetensorsIndex {
    pub dir: std::path::PathBuf,
    pub weight_map: HashMap<String, String>,
    shards: HashMap<String, ShardView>,
}

impl SafetensorsIndex {
    pub fn open_lazy(model_dir: &Path) -> Result<Self> {
        let idx_str = fs::read_to_string(model_dir.join("model.safetensors.index.json"))?;
        let idx: IndexJson = serde_json::from_str(&idx_str)?;
        Ok(Self {
            dir: model_dir.to_path_buf(),
            weight_map: idx.weight_map,
            shards: HashMap::new(),
        })
    }

    pub fn has(&self, name: &str) -> bool {
        self.weight_map.contains_key(name)
    }

    /// Open a native BF16 tensor directly via a dedicated read-only file-backed `RawMmap`
    /// (`NAIZI_EMBED_MMAP`, default enabled on Unix) so the OS kernel can reclaim cold pages
    /// without pinning anonymous UMA memory.
    #[cfg(unix)]
    pub fn open_tensor_mmap_bf16(&self, name: &str) -> Result<Option<NaiziEmbedHost>> {
        let enabled = std::env::var("NAIZI_EMBED_MMAP").map(|v| v != "0").unwrap_or(true);
        if !enabled {
            return Ok(None);
        }
        let Some(sname) = self.weight_map.get(name) else {
            return Ok(None);
        };
        let view = ShardView::open(&self.dir.join(sname))?;
        let Some(meta) = view.metas.get(name) else {
            return Ok(None);
        };
        if meta.dtype != "BF16" {
            return Ok(None);
        }
        let start = view
            .data_base
            .checked_add(meta.data_offsets[0])
            .ok_or_else(|| anyhow::anyhow!("mmap start overflow for {}", name))?;
        let end = view
            .data_base
            .checked_add(meta.data_offsets[1])
            .ok_or_else(|| anyhow::anyhow!("mmap end overflow for {}", name))?;
        if end > view.mmap.as_slice().len() || end < start || (end - start) % 2 != 0 {
            return Ok(None);
        }
        let base_addr = view.mmap.as_slice().as_ptr() as usize + start;
        if base_addr % std::mem::align_of::<u16>() != 0 {
            return Ok(None);
        }
        view.mmap.advise_random();
        Ok(Some(NaiziEmbedHost::MmapFile {
            mmap: view.mmap,
            byte_off: start,
            len_u16: (end - start) / 2,
        }))
    }

    #[cfg(not(unix))]
    pub fn open_tensor_mmap_bf16(&self, _name: &str) -> Result<Option<NaiziEmbedHost>> {
        Ok(None)
    }

    pub fn get_bytes(&mut self, name: &str) -> Result<(&[u8], TensorMeta)> {
        let sname = self
            .weight_map
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("Tensor not in index: {}", name))?
            .clone();
        if !self.shards.contains_key(&sname) {
            let view = ShardView::open(&self.dir.join(&sname))?;
            self.shards.insert(sname.clone(), view);
        }
        let view = &self.shards[&sname];
        let (bytes, meta) = view.get_bytes(name)?;
        Ok((bytes, meta.clone()))
    }

    pub fn evict_shard(&mut self, shard_name: &str) {
        if let Some(s) = self.shards.remove(shard_name) {
            s.mmap.drop_page_cache();
        }
    }

    pub fn ensure_shards_for_prefix(&mut self, prefix: &str) -> Result<()> {
        let mut needed: Vec<String> = Vec::new();
        for (k, sname) in &self.weight_map {
            if k.starts_with(prefix) && !self.shards.contains_key(sname) && !needed.contains(sname) {
                needed.push(sname.clone());
            }
        }
        for sname in needed {
            let view = ShardView::open(&self.dir.join(&sname))?;
            self.shards.insert(sname, view);
        }
        Ok(())
    }

    pub fn get_bytes_ref(&self, name: &str) -> Result<(&[u8], &TensorMeta)> {
        let sname = self
            .weight_map
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("Tensor not in index: {}", name))?;
        let view = self
            .shards
            .get(sname)
            .ok_or_else(|| anyhow::anyhow!("Shard {} not pre-opened for {}", sname, name))?;
        view.get_bytes(name)
    }

    pub fn evict_shards_except_prefix(&mut self, keep_prefix: Option<&str>) {
        let keys: Vec<String> = self.shards.keys().cloned().collect();
        for k in keys {
            let keep = keep_prefix.is_some_and(|kp| {
                self.weight_map
                    .iter()
                    .any(|(tname, sname)| sname == &k && tname.starts_with(kp))
            });
            if !keep {
                self.evict_shard(&k);
            }
        }
    }

    pub fn evict_all_shards(&mut self) {
        let keys: Vec<String> = self.shards.keys().cloned().collect();
        for k in keys {
            self.evict_shard(&k);
        }
    }
}

/// Zero-fragmentation Single-Slab GPU Arena: packs all layer tensors into ONE `cudaMalloc`
/// (256-byte aligned) using a single host staging buffer + 1 bulk `cudaMemcpy(H2D)`.
pub struct GpuArena {
    pub dev_base: *mut u8,
    pub size: usize,
}

// SAFETY: Handle owns exclusive CUDA/RDMA/UMA resources moved between threads under engine synchronization.
unsafe impl Send for GpuArena {}
unsafe impl Sync for GpuArena {}

impl GpuArena {
    pub fn from_host_slice(slab: &[u8]) -> Result<Self> {
        let size = slab.len().max(256);
        let mut dev_ptr: *mut c_void = std::ptr::null_mut();
        // SAFETY: All device pointers, stream handles, and dimensions are validated for the active CUDA context.
        cuda_check(unsafe { cudaMalloc(&mut dev_ptr, size) }, "GpuArena cudaMalloc")?;
        if !slab.is_empty() {
            if let Err(e) = cuda_check(
                // SAFETY: `dev_ptr` has capacity `size >= slab.len()`.
                unsafe { cudaMemcpy(dev_ptr, slab.as_ptr() as *const c_void, slab.len(), CUDA_MEMCPY_HOST_TO_DEVICE) },
                "GpuArena bulk H2D",
            ) {
                unsafe { let _ = cudaFree(dev_ptr); }
                return Err(e);
            }
        }
        Ok(Self {
            dev_base: dev_ptr as *mut u8,
            size,
        })
    }
}

impl Drop for GpuArena {
    fn drop(&mut self) {
        if !self.dev_base.is_null() {
            // SAFETY: Valid allocation from `cudaMalloc` owned exclusively by `self`.
            unsafe {
                let _ = cudaFree(self.dev_base as *mut c_void);
            }
        }
    }
}

pub(crate) struct ArenaBuilder {
    host_buf: Vec<u8>,
}

impl ArenaBuilder {
    pub(crate) fn new(reserve_bytes: usize) -> Self {
        Self {
            host_buf: Vec::with_capacity(reserve_bytes),
        }
    }

    pub(crate) fn push_bytes(&mut self, data: &[u8]) -> usize {
        let aligned = (self.host_buf.len() + 255) & !255;
        if aligned > self.host_buf.len() {
            self.host_buf.resize(aligned, 0);
        }
        let off = self.host_buf.len();
        self.host_buf.extend_from_slice(data);
        off
    }

    pub(crate) fn alloc_zeroed(&mut self, len: usize) -> usize {
        let aligned = (self.host_buf.len() + 255) & !255;
        let off = aligned;
        self.host_buf.resize(off + len, 0);
        off
    }

    pub(crate) fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.host_buf
    }

    pub(crate) fn finalize(self) -> Result<GpuArena> {
        GpuArena::from_host_slice(&self.host_buf)
    }

    pub(crate) fn into_vec(self) -> Vec<u8> {
        self.host_buf
    }
}

#[derive(Clone, Copy)]
pub struct Exl3Weight {
    pub trellis: *mut u16,
    pub suh: *mut c_void,
    pub svh: *mut c_void,
    pub k: i32,
    pub n: i32,
    pub rate_x2: i32,
    pub codebook: i32,
}

#[derive(Clone, Copy)]
pub struct Fp8Weight {
    pub w: *mut u8,
    pub s: *mut u8,
    pub n: i32,
    pub k: i32,
}

#[derive(Clone, Copy)]
pub enum LinearWeight {
    Exl3(Exl3Weight),
    MxFp8(Fp8Weight),
}

impl LinearWeight {
    #[inline]
    pub fn n(&self) -> i32 {
        match *self {
            Self::Exl3(w) => w.n,
            Self::MxFp8(w) => w.n,
        }
    }
    #[inline]
    pub fn k(&self) -> i32 {
        match *self {
            Self::Exl3(w) => w.k,
            Self::MxFp8(w) => w.k,
        }
    }
}

#[derive(Clone, Copy)]
pub enum HeadWeight {
    Exl3(Exl3Weight),
    Bf16 { w: *mut u16, n: i32, k: i32 },
}

#[derive(Clone, Copy)]
pub enum WoBWeight {
    Exl3(Exl3Weight),
    NativeFp8(Fp8Weight),
}

#[derive(Clone, Copy)]
pub struct CompressorGpuWeights {
    pub wkv: *mut u16,   // BF16 [512, 5120]
    pub wgate: *mut u16, // BF16 [512, 5120] (null if ratio == 1)
    pub norm: *mut u16,  // BF16 [512]
}

#[derive(Clone, Copy)]
pub struct IndexerGpuWeights {
    pub wq_b: LinearWeight,     // EXL3 or Native Block-32x32 MXFP8 [1280 -> 4096]
    pub weights_proj: *mut u16, // BF16 [32, 5120]
    pub wk: *mut u16,           // BF16 [128, 512] (null if not kv_src)
    pub k_norm: *mut u16,       // BF16 [128] (null if not kv_src)
}

#[derive(Clone, Copy)]
pub enum EngramWkvWeight {
    Bf16(*mut u16),
    Fp8 { w: *mut u8, s: *mut u8 },
}

#[derive(Clone, Copy)]
pub struct EngramGpuWeights {
    pub wkv: EngramWkvWeight,
    pub q_weight: *mut u16,   // BF16 [4, 5120]
    pub k_weight: *mut u16,   // BF16 [4, 5120]
}

pub struct Ep2Exl3Experts {
    pub exp_start: i32,
    pub exp_count: i32,
    pub rate_x2: i32,
    pub codebook: i32,
    pub w1_trellis_ptrs: *mut *const u16,
    pub w1_suh_ptrs: *mut *const c_void,
    pub w1_svh_ptrs: *mut *const c_void,
    pub w3_trellis_ptrs: *mut *const u16,
    pub w3_suh_ptrs: *mut *const c_void,
    pub w3_svh_ptrs: *mut *const c_void,
    pub w2_trellis_ptrs: *mut *const u16,
    pub w2_suh_ptrs: *mut *const c_void,
    pub w2_svh_ptrs: *mut *const c_void,
}

pub struct EpMxFp4Experts {
    pub exp_start: i32,
    pub exp_count: i32,
    pub inter: i32,
    pub w1_ptrs: *mut *const u8,
    pub s1_ptrs: *mut *const u8,
    pub w3_ptrs: *mut *const u8,
    pub s3_ptrs: *mut *const u8,
    pub w2_ptrs: *mut *const u8,
    pub s2_ptrs: *mut *const u8,
}

pub enum RoutedExpertsWeight {
    Exl3(Ep2Exl3Experts),
    MxFp4(EpMxFp4Experts),
}

pub struct Sp2PeerAttnGpu {
    pub wq_b: Exl3Weight,
    pub attn_sink: *mut f32,
    pub wo_a_slices: Vec<Exl3Weight>,
    pub wo_a_trellis_ptrs: *const *const u16,
    pub wo_a_suh_ptrs: *const *const c_void,
    pub wo_a_svh_ptrs: *const *const c_void,
    pub wo_b: WoBWeight,
}

// SAFETY: Handle owns exclusive CUDA/RDMA/UMA resources moved between threads under engine synchronization.
unsafe impl Send for Sp2PeerAttnGpu {}
unsafe impl Sync for Sp2PeerAttnGpu {}

/// Full-head Attention + Full-width Shared MLP MXFP8 weights for 4-node Sequence-Parallel (SP4) Prefill.
/// Zero-copy shared with the TP4 row-sharded views (`wq_b`, `attn_sink`, `wo_a`, `shared_w1`, `shared_w3`).
pub struct Sp4FullAttnGpu {
    pub wq_b: Fp8Weight,
    pub attn_sink: *mut f32,
    pub wo_a: Fp8Weight,
    pub wo_b: Fp8Weight,
    pub shared_w1: Fp8Weight,
    pub shared_w3: Fp8Weight,
    pub shared_w2: Fp8Weight,
}

// SAFETY: Device pointers reside inside the owning layer's `GpuArena` for its entire lifetime.
unsafe impl Send for Sp4FullAttnGpu {}
unsafe impl Sync for Sp4FullAttnGpu {}

pub struct LayerGpuWeights {
    pub _arena: GpuArena,
    pub _ptr_arena: GpuArena,
    pub attn_norm: *mut u16,
    pub ffn_norm: *mut u16,
    pub hc_attn_fn: *mut f32,
    pub hc_attn_scale: *mut f32,
    pub hc_attn_base: *mut f32,
    pub hc_ffn_fn: *mut f32,
    pub hc_ffn_scale: *mut f32,
    pub hc_ffn_base: *mut f32,

    pub wq_a: LinearWeight,
    pub q_norm: *mut u16,
    pub wq_b: LinearWeight,
    pub wkv: LinearWeight,
    pub kv_norm: *mut u16,
    pub attn_sink: *mut f32,
    pub wo_a_slices: Vec<Exl3Weight>,
    pub wo_a_trellis_ptrs: *const *const u16,
    pub wo_a_suh_ptrs: *const *const c_void,
    pub wo_a_svh_ptrs: *const *const c_void,
    pub wo_a_mxfp8: Option<Fp8Weight>,
    pub wo_b: WoBWeight,
    pub sp2_peer: Option<Sp2PeerAttnGpu>,
    pub sp4_full: Option<Sp4FullAttnGpu>,

    pub compressor: Option<CompressorGpuWeights>,
    pub indexer: Option<IndexerGpuWeights>,
    pub engram: Option<EngramGpuWeights>,

    pub gate_w_bf16: *mut u16,
    pub gate_bias_f32: *mut f32,
    pub gate_bias_vl_f32: *mut f32,
    pub shared_w1: LinearWeight,
    pub shared_w3: LinearWeight,
    pub shared_w2: LinearWeight,
    pub routed: RoutedExpertsWeight,
    pub total_gpu_bytes: usize,
}

// SAFETY: Handle owns exclusive CUDA/RDMA/UMA resources moved between threads under engine synchronization.
unsafe impl Send for LayerGpuWeights {}
unsafe impl Sync for LayerGpuWeights {}

pub struct DsparkGpuWeights {
    pub _arena: GpuArena,
    pub main_proj: LinearWeight,
    pub main_norm: *mut u16,
    pub layers: Vec<LayerGpuWeights>,
    pub final_norm: *mut u16,
    pub markov_embed: *mut u16,    // BF16 [vocab_full, 256]
    pub markov_head: *mut u16,     // BF16 [vocab_local, 256] (TP sharded)
    pub confidence_proj: *mut f32, // FP32 [hidden + markov_rank] (nullable if absent)
    pub markov_rank: i32,
    pub total_gpu_bytes: usize,
}

// SAFETY: Handle owns exclusive CUDA/RDMA/UMA resources moved between threads under engine synchronization.
unsafe impl Send for DsparkGpuWeights {}
unsafe impl Sync for DsparkGpuWeights {}

pub struct FullModelGpuWeights {
    pub rank: usize,
    pub world_size: usize,
    pub layer_start: usize,
    pub layer_end: usize,
    pub has_head: bool,
    pub _head_arena: GpuArena,
    pub layers: Vec<LayerGpuWeights>,
    pub dspark: Option<DsparkGpuWeights>,
    pub lora: Option<crate::lora::LoraAdapterGpu>,
    pub final_norm: *mut u16,
    pub head: HeadWeight,
    pub vocab_start: usize,
    pub vocab_local: usize,
    pub inv_freqs_swa: *mut f32,
    pub inv_freqs_comp: *mut f32,
    pub total_gpu_bytes: usize,
}

impl FullModelGpuWeights {
    #[inline]
    pub fn is_native_mxfp(&self) -> bool {
        self.layers.first().map_or(false, |l| matches!(l.wq_a, LinearWeight::MxFp8(_)))
    }
}

// SAFETY: Handle owns exclusive CUDA/RDMA/UMA resources moved between threads under engine synchronization.
unsafe impl Send for FullModelGpuWeights {}
unsafe impl Sync for FullModelGpuWeights {}

#[inline]
pub(crate) fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as i32;
    let mant = (h & 0x3ff) as u32;
    let v = if exp == 0 {
        if mant == 0 { 0.0f32 } else { (mant as f32) * 2.0f32.powi(-24) }
    } else if exp == 31 {
        if mant == 0 { f32::INFINITY } else { f32::NAN }
    } else {
        (1.0f32 + (mant as f32) / 1024.0f32) * 2.0f32.powi(exp - 15)
    };
    if sign != 0 { -v } else { v }
}

/// Auto-converts F16 tensors to BF16 during arena staging; passes BF16 straight through.
pub(crate) fn stage_as_bf16(store: &mut SafetensorsIndex, name: &str, arena: &mut ArenaBuilder) -> Result<(usize, TensorMeta)> {
    let (raw, meta) = store.get_bytes(name)?;
    if meta.dtype == "F16" {
        let bf16s: Vec<u16> = raw
            .chunks_exact(2)
            .map(|c| f32_to_bf16_bits(f16_to_f32(u16::from_le_bytes([c[0], c[1]]))))
            .collect();
        // SAFETY: `bf16s` is a valid contiguous `Vec<u16>` reinterpreted as bytes for staging.
        let b = unsafe { std::slice::from_raw_parts(bf16s.as_ptr() as *const u8, bf16s.len() * 2) };
        Ok((arena.push_bytes(b), meta))
    } else if meta.dtype == "BF16" {
        Ok((arena.push_bytes(raw), meta))
    } else {
        bail!("Unsupported dtype {} for BF16 tensor {}", meta.dtype, name);
    }
}

pub struct VisionGpuWeights {
    pub _arena: GpuArena,
    pub blocks: Vec<VisionBlockWeightsC>,
    pub patch_w: *const c_void,
    pub patch_b: *const c_void,
    pub norm: *const c_void,
    pub aligner_w1_w: *const c_void,
    pub aligner_w1_b: *const c_void,
    pub aligner_w2_w: *const c_void,
    pub aligner_w2_b: *const c_void,
    pub image_start_bf16: Vec<u16>,
    pub image_newline_bf16: Vec<u16>,
    pub image_end_bf16: Vec<u16>,
    pub total_gpu_bytes: usize,
}

// SAFETY: Handle owns exclusive CUDA/RDMA/UMA resources moved between threads under engine synchronization.
unsafe impl Send for VisionGpuWeights {}
unsafe impl Sync for VisionGpuWeights {}

fn read_tensor_as_bf16_vec(store: &mut SafetensorsIndex, name: &str) -> Result<Vec<u16>> {
    let (raw, meta) = store.get_bytes(name)?;
    match meta.dtype.as_str() {
        "BF16" => {
            let mut out = vec![0u16; raw.len() / 2];
            for (i, ch) in raw.chunks_exact(2).enumerate() {
                out[i] = u16::from_le_bytes([ch[0], ch[1]]);
            }
            Ok(out)
        }
        "F32" => {
            let mut out = vec![0u16; raw.len() / 4];
            for (i, ch) in raw.chunks_exact(4).enumerate() {
                let v = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                out[i] = f32_to_bf16_bits(v);
            }
            Ok(out)
        }
        other => bail!("Unsupported dtype {} for vision delimiter {}", other, name),
    }
}

/// Load full lossless BF16 ViT + 3x3 Aligner (~926 MiB) on Rank 0 GPU ONLY (0 B extra VRAM on workers).
pub fn load_vision_weights(model_dir: &Path, cfg: &ModelConfig) -> Result<Option<VisionGpuWeights>> {
    let vc = match &cfg.vision_config {
        Some(v) if v.num_hidden_layers > 0 => v,
        _ => return Ok(None),
    };
    let mut store = SafetensorsIndex::open_lazy(model_dir)?;
    if !store.has("vision.patch_embed.proj.weight") || !store.has("aligner.w1.weight") {
        return Ok(None);
    }
    let t0 = Instant::now();
    let mut arena = ArenaBuilder::new(980 * 1024 * 1024);

    let patch_w_off = stage_as_bf16(&mut store, "vision.patch_embed.proj.weight", &mut arena)?.0;
    let patch_b_off = stage_as_bf16(&mut store, "vision.patch_embed.proj.bias", &mut arena)?.0;

    let mut blk_offs = Vec::with_capacity(vc.num_hidden_layers);
    for l in 0..vc.num_hidden_layers {
        let p = format!("vision.blocks.{}", l);
        let n1 = stage_as_bf16(&mut store, &format!("{}.norm1.weight", p), &mut arena)?.0;
        let qkvw = stage_as_bf16(&mut store, &format!("{}.attn.wqkv.weight", p), &mut arena)?.0;
        let qkvb = stage_as_bf16(&mut store, &format!("{}.attn.wqkv.bias", p), &mut arena)?.0;
        let wow = stage_as_bf16(&mut store, &format!("{}.attn.wo.weight", p), &mut arena)?.0;
        let wob = stage_as_bf16(&mut store, &format!("{}.attn.wo.bias", p), &mut arena)?.0;
        let n2 = stage_as_bf16(&mut store, &format!("{}.norm2.weight", p), &mut arena)?.0;
        let m1 = stage_as_bf16(&mut store, &format!("{}.mlp.w1.weight", p), &mut arena)?.0;
        let m2 = stage_as_bf16(&mut store, &format!("{}.mlp.w2.weight", p), &mut arena)?.0;
        blk_offs.push((n1, qkvw, qkvb, wow, wob, n2, m1, m2));
    }

    let norm_off = stage_as_bf16(&mut store, "vision.norm.weight", &mut arena)?.0;
    let a1w_off = stage_as_bf16(&mut store, "aligner.w1.weight", &mut arena)?.0;
    let a1b_off = stage_as_bf16(&mut store, "aligner.w1.bias", &mut arena)?.0;
    let a2w_off = stage_as_bf16(&mut store, "aligner.w2.weight", &mut arena)?.0;
    let a2b_off = stage_as_bf16(&mut store, "aligner.w2.bias", &mut arena)?.0;

    let image_start_bf16 = read_tensor_as_bf16_vec(&mut store, "image_start")?;
    let image_newline_bf16 = read_tensor_as_bf16_vec(&mut store, "image_newline")?;
    let image_end_bf16 = read_tensor_as_bf16_vec(&mut store, "image_end")?;
    store.evict_all_shards();

    let gpu_arena = arena.finalize()?;
    let base = gpu_arena.dev_base;
    let total_gpu_bytes = gpu_arena.size;

    let mut blocks = Vec::with_capacity(blk_offs.len());
    // SAFETY: All offsets reside strictly inside `gpu_arena`.
    unsafe {
        for (n1, qkvw, qkvb, wow, wob, n2, m1, m2) in blk_offs {
            blocks.push(VisionBlockWeightsC {
                norm1_bf16: base.add(n1) as *const c_void,
                wqkv_w_bf16: base.add(qkvw) as *const c_void,
                wqkv_b_bf16: base.add(qkvb) as *const c_void,
                wo_w_bf16: base.add(wow) as *const c_void,
                wo_b_bf16: base.add(wob) as *const c_void,
                norm2_bf16: base.add(n2) as *const c_void,
                mlp_w1_bf16: base.add(m1) as *const c_void,
                mlp_w2_bf16: base.add(m2) as *const c_void,
            });
        }
        eprintln!(
            "[NaiZi Vision] Loaded {}-layer ViT + 3x3 Aligner ({:.1} MiB BF16, Rank 0 only) in {:.2}s",
            vc.num_hidden_layers,
            total_gpu_bytes as f64 / (1024.0 * 1024.0),
            t0.elapsed().as_secs_f64()
        );
        Ok(Some(VisionGpuWeights {
            _arena: gpu_arena,
            blocks,
            patch_w: base.add(patch_w_off) as *const c_void,
            patch_b: base.add(patch_b_off) as *const c_void,
            norm: base.add(norm_off) as *const c_void,
            aligner_w1_w: base.add(a1w_off) as *const c_void,
            aligner_w1_b: base.add(a1b_off) as *const c_void,
            aligner_w2_w: base.add(a2w_off) as *const c_void,
            aligner_w2_b: base.add(a2b_off) as *const c_void,
            image_start_bf16,
            image_newline_bf16,
            image_end_bf16,
            total_gpu_bytes,
        }))
    }
}
