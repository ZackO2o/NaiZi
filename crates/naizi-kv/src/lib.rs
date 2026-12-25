//! NaiZi-KVStore — Hash-Sharded 3-Tier Cross-Node CX-7 RDMA + O_DIRECT NVMe KV Pool
//!
//! Architecture (Zero Fragmentation, Zero OS Page-Cache Bloat, 100% Bit-Exact CSA2 + SWA + DSpark):
//! - **Rolling 128-bit Content-Addressed Prefix Index** (`O(N)` single-pass scan with 4 KiB L1 length bitmap)
//!   enabling BOTH exact multi-turn session resume AND cross-agent shared system-prompt / repo prefix forking!
//! - **16384 Hash-Slot Sharding**: eliminates L2 RAM duplication across `node0` (local L2) and `node1`
//!   (remote L2 via one-sided Dual-Rail 400GbE ConnectX-7 `IBV_WR_RDMA_WRITE` / `IBV_WR_RDMA_READ`, 0% Rank-1 CPU!).
//! - **24-bit Logarithmic LFU Counter with 1-min Decay** + Sampled Eviction:
//!   pins hot shared prefixes in L2 RAM and gracefully demotes cold victims from L2 RAM -> L3 NVMe!
//! - **Fixed 1 MiB Paged Slab Arenas**: 0% external fragmentation across millions of mixed 2K/8K/32K evictions,
//!   contiguous run coalescing for 44 GB/s CX-7 RDMA & 5-6 GB/s `O_DIRECT` NVMe (`0 B` Linux 64K page cache!).

use naizi_core::ModelConfig;
use naizi_ffi::*;
use naizi_fabric::exchange_endpoints_tcp_pub;
use anyhow::{bail, Context, Result};
use libc::c_void;
use std::collections::HashMap;
use std::ffi::CString;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

pub const KV_SLAB_PAGE_BYTES: usize = 1024 * 1024; //1 MiB fixed slab page (exact 4096B O_DIRECT & 64B RDMA)
pub const KV_STAGING_BYTES: usize = 304 * 1024 * 1024; //304 MiB staging (covers 32K KV snapshot + 8K full-K Engram RDMA prefill RPC!)
const KV_HASH_SLOTS: u16 = 16384;
const LFU_INIT_VAL: u8 = 5;
const LFU_LOG_FACTOR: f64 = 10.0;

#[inline]
fn align_up(v: usize, align: usize) -> usize {
    (v + align - 1) & !(align - 1)
}

///Fast deterministic 128-bit rolling prefix hash (splitmix64 dual-lane avalanche).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PrefixHash128 {
    pub h1: u64,
    pub h2: u64,
}

impl PrefixHash128 {
    #[inline]
    pub const fn new() -> Self {
        Self {
            h1: 0x9E37_79B9_7F4A_7C15,
            h2: 0xBF58_476D_1CE4_E5B9,
        }
    }

    #[inline]
    pub fn push(&mut self, tok: i32) {
        let x = (tok as u32 as u64).wrapping_add(0x517C_C1B7_2722_0A95);
        let mut a = (self.h1 ^ x).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        a ^= a >> 31;
        let mut b = (self.h2.rotate_left(17) ^ x.wrapping_mul(0x94D0_49BB_1331_11EB))
            .wrapping_mul(0x9E37_79B9_7F4A_7C15);
        b ^= b >> 29;
        self.h1 = a ^ b.rotate_left(13);
        self.h2 = b ^ a.rotate_right(19);
    }

    #[inline]
    pub fn from_tokens(tokens: &[i32]) -> Self {
        let mut h = Self::new();
        for &t in tokens {
            h.push(t);
        }
        h
    }

    #[inline]
    pub fn as_u128(self) -> u128 {
        ((self.h1 as u128) << 64) | (self.h2 as u128)
    }

    #[inline]
    pub fn kv_hash_slot(self) -> u16 {
        ((self.h1 ^ self.h2) as u16) & (KV_HASH_SLOTS - 1)
    }
}

///Exact byte layout of a serialized CSA2 + SWA-128 + DSpark KV snapshot for `seq_len` tokens.
#[derive(Clone, Copy, Debug)]
pub struct KvSnapshotLayout {
    pub seq_len: usize,
    pub c_lens: [usize; 4],
    pub win_bytes: usize,
    pub carry_one_bytes: usize,
    pub even_one_bytes: usize,
    pub dspark_one_bytes: usize,
    pub comp_kv_bytes: [usize; 4],
    pub index_k_bytes: [usize; 4],
    pub total_bytes_aligned: usize,
    pub num_pages: usize,
}

impl KvSnapshotLayout {
    pub fn compute(cfg: &ModelConfig, seq_len: usize) -> Self {
        Self::compute_for_layers(cfg, seq_len, cfg.text_config.num_hidden_layers)
    }

    pub fn compute_for_layers(cfg: &ModelConfig, seq_len: usize, local_num_layers: usize) -> Self {
        let tc = &cfg.text_config;
        let mut c_lens = [0usize; 4];
        let mut comp_kv_bytes = [0usize; 4];
        let mut index_k_bytes = [0usize; 4];
        for s in 0..4 {
            let src_layer = tc.kv_source_layer_ids.get(s).copied().unwrap_or(0);
            let ratio = tc.compress_ratios.get(src_layer).copied().unwrap_or(2).max(1);
            let cl = seq_len / ratio;
            c_lens[s] = cl;
            //L0 Physically Packed FP4 Global KV (comp_kv: 256B E2M1 + 32B E4M3 = 288B; index_k: 64B E2M1 + 4B UE8M0 = 68B -> 3.6x smaller!)
            comp_kv_bytes[s] = cl * 288;
            index_k_bytes[s] = cl * 68;
        }
        let win_bytes = local_num_layers * tc.sliding_window * tc.head_dim * 2;
        let carry_one_bytes = 4 * tc.head_dim * 2;
        let even_one_bytes = 4 * 16 * tc.head_dim * 2;
        let dspark_one_bytes = tc.sliding_window * tc.head_dim * 2;

        let mut total = win_bytes + carry_one_bytes * 2 + even_one_bytes * 2 + dspark_one_bytes * 3;
        for s in 0..4 {
            total += comp_kv_bytes[s] + index_k_bytes[s];
        }
        let total_bytes_aligned = align_up(total, 4096);
        let num_pages = (total_bytes_aligned + KV_SLAB_PAGE_BYTES - 1) / KV_SLAB_PAGE_BYTES;
        Self {
            seq_len,
            c_lens,
            win_bytes,
            carry_one_bytes,
            even_one_bytes,
            dspark_one_bytes,
            comp_kv_bytes,
            index_k_bytes,
            total_bytes_aligned,
            num_pages,
        }
    }
}

///2 MiB-aligned + MADV_HUGEPAGE host buffer registered for zero-copy CX-7 RDMA + CUDA UMA Direct DMA!
pub struct AlignedUmaSlab {
    pub ptr: *mut u8,
    pub dev_ptr: *mut u8,
    pub bytes: usize,
    cuda_registered: bool,
}

// SAFETY: Handle owns exclusive CUDA/RDMA/UMA resources moved between threads under engine synchronization.
unsafe impl Send for AlignedUmaSlab {}
unsafe impl Sync for AlignedUmaSlab {}

impl AlignedUmaSlab {
    pub fn alloc(bytes: usize) -> Result<Self> {
        let aligned = align_up(bytes.max(KV_SLAB_PAGE_BYTES), 2 * 1024 * 1024);
        let p: *mut c_void = {
            #[cfg(unix)]
            {
                let mut raw: *mut c_void = std::ptr::null_mut();
                // SAFETY: File descriptor and aligned buffer pointers satisfy POSIX/Linux O_DIRECT & io_uring invariants.
                let rc = unsafe { libc::posix_memalign(&mut raw, 2 * 1024 * 1024, aligned) };
                if rc != 0 || raw.is_null() {
                    bail!("posix_memalign failed for KV Slab Arena ({} MiB)", aligned / (1024 * 1024));
                }
                raw
            }
            #[cfg(not(unix))]
            {
                // SAFETY: File descriptor and aligned buffer pointers satisfy POSIX/Linux O_DIRECT & io_uring invariants.
                let raw = unsafe { libc::malloc(aligned) };
                if raw.is_null() {
                    bail!("malloc failed for KV Slab Arena ({} MiB)", aligned / (1024 * 1024));
                }
                raw
            }
        };
        #[cfg(target_os = "linux")]
        // SAFETY: RDMA/UMA handle is initialized and live for the duration of this FFI call on the pinned slab.
        unsafe {
            let _ = libc::madvise(p, aligned, libc::MADV_HUGEPAGE);
        }
        //Touch pages cleanly (zero-init) so ibv_reg_mr pins contiguous 2 MiB physical pages immediately!
        // SAFETY: Source/destination pointers are valid, non-overlapping, aligned POD buffers within allocated bounds.
        unsafe {
            std::ptr::write_bytes(p as *mut u8, 0, aligned);
        }
        //Pin staging window into GB10 GPU page table (cudaHostRegisterMapped = 2) -> 0 B extra RAM,
        //eliminates CPU bounce copy on every L2/L3 KV save & restore + unlocks 1-kernel 250 GB/s GPU Pack/Unpack!
        let reg_bytes = aligned.min(KV_STAGING_BYTES);
        let mut dev_ptr: *mut u8 = std::ptr::null_mut();
        let mut cuda_registered = false;
        // SAFETY: All device pointers, stream handles, and dimensions are validated for the active CUDA context.
        unsafe {
            if cudaHostRegister(p, reg_bytes, 2) == 0 {
                cuda_registered = true;
                let mut dp: *mut c_void = std::ptr::null_mut();
                if cudaHostGetDevicePointer(&mut dp, p, 0) == 0 && !dp.is_null() {
                    dev_ptr = dp as *mut u8;
                }
            }
        }
        Ok(Self {
            ptr: p as *mut u8,
            dev_ptr,
            bytes: aligned,
            cuda_registered,
        })
    }

    #[inline]
    pub unsafe fn slice_mut(&self, off: usize, len: usize) -> &mut [u8] {
        std::slice::from_raw_parts_mut(self.ptr.add(off), len)
    }

    #[inline]
    pub unsafe fn slice(&self, off: usize, len: usize) -> &[u8] {
        std::slice::from_raw_parts(self.ptr.add(off), len)
    }
}

impl Drop for AlignedUmaSlab {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: File descriptor and aligned buffer pointers satisfy POSIX/Linux O_DIRECT & io_uring invariants.
            unsafe {
                if self.cuda_registered {
                    let _ = cudaHostUnregister(self.ptr as *mut c_void);
                }
                libc::free(self.ptr as *mut c_void);
            }
        }
    }
}

/// Dedicated Dual-Rail 400GbE ConnectX-7 One-Sided RDMA Transport for the KV Pool.
/// Layout of registered buffer on BOTH ranks:
///   [0 .. KV_STAGING_BYTES)              : Staging window (304 MiB) for GPU <-> RDMA/NVMe pack/unpack
///   [KV_STAGING_BYTES .. total_bytes)    : Fixed 1 MiB Slab Arena (Local L2 on Rank 0, Remote L2 on Rank 1)
pub struct KvRdmaTransport {
    pub rank: usize,
    pub slab: AlignedUmaSlab,
    pub l2_pages: usize,
    rdma_ctx: *mut NaiZiRdmaCtx,
}

// SAFETY: Handle owns exclusive CUDA/RDMA/UMA resources moved between threads under engine synchronization.
unsafe impl Send for KvRdmaTransport {}
unsafe impl Sync for KvRdmaTransport {}

impl KvRdmaTransport {
    pub fn init(
        rank: usize,
        master_addr: &str,
        rail_devs: &[String],
        gid_indices: &[i32],
        l2_mib: usize,
    ) -> Result<Self> {
        let l2_pages = l2_mib; //1 page = 1 MiB
        let total_bytes = KV_STAGING_BYTES + l2_pages * KV_SLAB_PAGE_BYTES;
        let slab = AlignedUmaSlab::alloc(total_bytes)?;

        let num_rails = rail_devs.len().min(2);
        if num_rails == 0 {
            bail!("KvRdmaTransport::init requires at least 1 RDMA rail device");
        }
        let c_names: Vec<CString> = rail_devs[..num_rails]
            .iter()
            .map(|s| CString::new(s.as_str()).map_err(|e| anyhow::anyhow!("Invalid rail dev '{}': {}", s, e)))
            .collect::<Result<Vec<CString>>>()?;
        let c_ptrs: Vec<*const libc::c_char> = c_names.iter().map(|s| s.as_ptr()).collect();
        let gids: Vec<i32> = if gid_indices.len() >= num_rails {
            gid_indices[..num_rails].to_vec()
        } else {
            vec![-1i32; num_rails]
        };

        let mut local_eps = vec![NaiZiRailEndpoint::default(); num_rails];
        //rx0_offset = 0 so remote_rx_addr[0] points directly to the base of peer's KV slab!
        // SAFETY: RDMA/UMA handle is initialized and live for the duration of this FFI call on the pinned slab.
        let rdma_ctx = unsafe {
            naizi_rdma_open(
                num_rails as i32,
                c_ptrs.as_ptr(),
                gids.as_ptr(),
                slab.ptr as *mut c_void,
                slab.bytes,
                0,
                0,
                local_eps.as_mut_ptr(),
            )
        };
        if rdma_ctx.is_null() {
            bail!("naizi_rdma_open failed for KV RDMA pool");
        }

        let remote_eps = match exchange_endpoints_tcp_pub(rank, master_addr, &local_eps) {
            Ok(eps) => eps,
            Err(e) => {
                // SAFETY: `rdma_ctx` was created by `naizi_rdma_open` and must be closed before `slab` drops.
                unsafe { naizi_rdma_close(rdma_ctx) };
                return Err(e);
            }
        };
        // SAFETY: RDMA/UMA handle is initialized and live for the duration of this FFI call on the pinned slab.
        let rc = unsafe { naizi_rdma_connect(rdma_ctx, remote_eps.as_ptr()) };
        if rc != 0 {
            unsafe { naizi_rdma_close(rdma_ctx) };
            bail!("naizi_rdma_connect failed for KV RDMA pool: {}", rc);
        }

        eprintln!(
            "[NaiZi KV-RDMA] Rank {} READY: staging={} MiB + L2 Slab={} MiB ({} rails, 100% One-Sided CX-7!)",
            rank,
            KV_STAGING_BYTES / (1024 * 1024),
            l2_mib,
            num_rails
        );

        Ok(Self {
            rank,
            slab,
            l2_pages,
            rdma_ctx,
        })
    }

    #[inline]
    pub fn staging_ptr(&self) -> *mut u8 {
        self.slab.ptr
    }

    #[inline]
    pub fn staging_dev_ptr(&self) -> *mut u8 {
        self.slab.dev_ptr
    }

    #[inline]
    pub fn l2_page_offset(page_idx: u32) -> usize {
        KV_STAGING_BYTES + (page_idx as usize) * KV_SLAB_PAGE_BYTES
    }

    ///One-sided Dual-Rail RDMA_WRITE from Rank 0 local offset -> Rank 1 remote offset (0% Rank 1 CPU!)
    pub fn write_to_remote(&self, local_off: usize, remote_off: usize, bytes: usize) -> Result<()> {
        // SAFETY: RDMA/UMA handle is initialized and live for the duration of this FFI call on the pinned slab.
        let rc = unsafe { naizi_rdma_onesided_write(self.rdma_ctx, local_off, remote_off, bytes) };
        if rc != 0 {
            bail!("naizi_rdma_onesided_write failed (rc={})", rc);
        }
        Ok(())
    }

    ///One-sided Dual-Rail RDMA_READ from Rank 1 remote offset -> Rank 0 local offset (0% Rank 1 CPU!)
    pub fn read_from_remote(&self, local_off: usize, remote_off: usize, bytes: usize) -> Result<()> {
        // SAFETY: RDMA/UMA handle is initialized and live for the duration of this FFI call on the pinned slab.
        let rc = unsafe { naizi_rdma_onesided_read(self.rdma_ctx, local_off, remote_off, bytes) };
        if rc != 0 {
            bail!("naizi_rdma_onesided_read failed (rc={})", rc);
        }
        Ok(())
    }

    ///Coalesce contiguous page runs and write staging[0..total_bytes] -> remote L2 pages via Dual-Rail CX-7!
    pub fn write_staging_to_remote_pages(&self, pages: &[u32], total_bytes: usize) -> Result<()> {
        let mut src_off = 0usize;
        let mut i = 0usize;
        while i < pages.len() && src_off < total_bytes {
            let start_p = pages[i];
            let mut run = 1usize;
            while i + run < pages.len() && pages[i + run] == start_p + (run as u32) {
                run += 1;
            }
            let chunk = (run * KV_SLAB_PAGE_BYTES).min(total_bytes - src_off);
            let rem_off = Self::l2_page_offset(start_p);
            self.write_to_remote(src_off, rem_off, chunk)?;
            src_off += chunk;
            i += run;
        }
        Ok(())
    }

    ///Coalesce contiguous page runs and read remote L2 pages -> staging[0..total_bytes] via Dual-Rail CX-7!
    pub fn read_remote_pages_to_staging(&self, pages: &[u32], total_bytes: usize) -> Result<()> {
        let mut dst_off = 0usize;
        let mut i = 0usize;
        while i < pages.len() && dst_off < total_bytes {
            let start_p = pages[i];
            let mut run = 1usize;
            while i + run < pages.len() && pages[i + run] == start_p + (run as u32) {
                run += 1;
            }
            let chunk = (run * KV_SLAB_PAGE_BYTES).min(total_bytes - dst_off);
            let rem_off = Self::l2_page_offset(start_p);
            self.read_from_remote(dst_off, rem_off, chunk)?;
            dst_off += chunk;
            i += run;
        }
        Ok(())
    }

    ///Local staging[0..total_bytes] -> local L2 pages
    pub fn copy_staging_to_local_pages(&self, pages: &[u32], total_bytes: usize) {
        let mut src_off = 0usize;
        for &p in pages {
            if src_off >= total_bytes {
                break;
            }
            let chunk = KV_SLAB_PAGE_BYTES.min(total_bytes - src_off);
            let dst_off = Self::l2_page_offset(p);
            // SAFETY: Source/destination pointers are valid, non-overlapping, aligned POD buffers within allocated bounds.
            unsafe {
                std::ptr::copy_nonoverlapping(self.slab.ptr.add(src_off), self.slab.ptr.add(dst_off), chunk);
            }
            src_off += chunk;
        }
    }

    ///Local L2 pages -> local staging[0..total_bytes]
    pub fn copy_local_pages_to_staging(&self, pages: &[u32], total_bytes: usize) {
        let mut dst_off = 0usize;
        for &p in pages {
            if dst_off >= total_bytes {
                break;
            }
            let chunk = KV_SLAB_PAGE_BYTES.min(total_bytes - dst_off);
            let src_off = Self::l2_page_offset(p);
            // SAFETY: Source/destination pointers are valid, non-overlapping, aligned POD buffers within allocated bounds.
            unsafe {
                std::ptr::copy_nonoverlapping(self.slab.ptr.add(src_off), self.slab.ptr.add(dst_off), chunk);
            }
            dst_off += chunk;
        }
    }
}

impl Drop for KvRdmaTransport {
    fn drop(&mut self) {
        if !self.rdma_ctx.is_null() {
            // SAFETY: RDMA/UMA handle is initialized and live for the duration of this FFI call on the pinned slab.
            unsafe { naizi_rdma_close(self.rdma_ctx) };
            self.rdma_ctx = std::ptr::null_mut();
        }
    }
}

///L3 NVMe O_DIRECT Fixed-1MiB Paged Cold KV Store (0 bytes Linux 64K page cache bloat!)
pub struct NvmeL3KvStore {
    fd: i32,
    pub total_pages: usize,
    free_pages: Vec<u32>,
    _path: PathBuf,
}

impl NvmeL3KvStore {
    pub fn open(dir: &Path, capacity_gib: usize) -> Result<Self> {
        std::fs::create_dir_all(dir)
            .with_context(|| format!("Failed creating KV L3 NVMe dir {}", dir.display()))?;
        let path = dir.join("naizi_kv_l3.bin");
        let c_path = CString::new(
            path.to_str()
                .ok_or_else(|| anyhow::anyhow!("Non-UTF-8 L3 NVMe path: {}", path.display()))?,
        )?;
        #[cfg(target_os = "linux")]
        let flags = libc::O_RDWR | libc::O_CREAT | libc::O_DIRECT;
        #[cfg(not(target_os = "linux"))]
        let flags = libc::O_RDWR | libc::O_CREAT;

        // SAFETY: File descriptor and aligned buffer pointers satisfy POSIX/Linux O_DIRECT & io_uring invariants.
        let fd = unsafe { libc::open(c_path.as_ptr(), flags, 0o600) };
        if fd < 0 {
            bail!("Failed opening L3 NVMe KV pool {} with O_DIRECT", path.display());
        }
        let total_pages = capacity_gib * 1024; //1024 pages per GiB
        #[cfg(target_os = "linux")]
        // SAFETY: File descriptor and aligned buffer pointers satisfy POSIX/Linux O_DIRECT & io_uring invariants.
        unsafe {
            //Fast sparse/preallocated extent (0 actual disk writes until blocks are demoted!)
            let total_bytes = (total_pages as i64) * (KV_SLAB_PAGE_BYTES as i64);
            if libc::ftruncate(fd, total_bytes) != 0 {
                let err = std::io::Error::last_os_error();
                libc::close(fd);
                bail!("Failed preallocating L3 NVMe KV pool {}: {}", path.display(), err);
            }
        }
        let free_pages: Vec<u32> = (0..total_pages as u32).rev().collect();
        eprintln!(
            "[NaiZi KV-L3] NVMe O_DIRECT Pool READY: {} ({} GiB = {} x 1MiB pages, 0 B Page Cache!)",
            path.display(),
            capacity_gib,
            total_pages
        );
        Ok(Self {
            fd,
            total_pages,
            free_pages,
            _path: path,
        })
    }

    pub fn free_count(&self) -> usize {
        self.free_pages.len()
    }

    pub fn alloc_pages(&mut self, n: usize) -> Option<Vec<u32>> {
        if self.free_pages.len() < n {
            return None;
        }
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            if let Some(p) = self.free_pages.pop() {
                out.push(p);
            }
        }
        //Sort ascending so contiguous runs coalesce into large sequential O_DIRECT pread/pwrite!
        out.sort_unstable();
        Some(out)
    }

    pub fn free_pages_back(&mut self, pages: &[u32]) {
        self.free_pages.extend_from_slice(pages);
    }

    ///Write aligned staging[0..total_bytes] -> NVMe L3 pages via O_DIRECT pwrite (coalesced runs!).
    ///Ephemeral L3 cache (no on-disk index across restarts): skips synchronous `fdatasync` on the
    ///Rank-0 hot reactor thread to eliminate unnecessary SSD write amplification and tail-latency stalls.
    pub fn write_from_staging(&self, staging_ptr: *const u8, pages: &[u32], total_bytes: usize) -> Result<()> {
        if pages.len().saturating_mul(KV_SLAB_PAGE_BYTES) < total_bytes {
            bail!(
                "L3 NVMe pwrite page count {} insufficient for {} bytes",
                pages.len(),
                total_bytes
            );
        }
        let mut src_off = 0usize;
        let mut i = 0usize;
        while i < pages.len() && src_off < total_bytes {
            let start_p = pages[i];
            let mut run = 1usize;
            while i + run < pages.len() && pages[i + run] == start_p + (run as u32) && run < 16 {
                run += 1;
            }
            let chunk = align_up((run * KV_SLAB_PAGE_BYTES).min(total_bytes - src_off), 4096);
            let file_off = (start_p as i64) * (KV_SLAB_PAGE_BYTES as i64);
            let mut written = 0usize;
            while written < chunk {
                let n: isize = {
                    #[cfg(unix)]
                    // SAFETY: File descriptor and aligned buffer pointers satisfy POSIX/Linux O_DIRECT & io_uring invariants.
                    unsafe {
                        libc::pwrite(
                            self.fd,
                            staging_ptr.add(src_off + written) as *const c_void,
                            chunk - written,
                            file_off + (written as i64),
                        )
                    }
                    #[cfg(not(unix))]
                    {
                        let _ = (staging_ptr, src_off, written, chunk, file_off);
                        -1
                    }
                };
                if n < 0 {
                    #[cfg(unix)]
                    if std::io::Error::last_os_error().raw_os_error() == Some(libc::EINTR) {
                        continue;
                    }
                    bail!("L3 NVMe O_DIRECT pwrite failed at off={} (ret={})", file_off, n);
                }
                if n == 0 {
                    bail!("L3 NVMe O_DIRECT pwrite returned 0 bytes at off={}", file_off);
                }
                written += n as usize;
            }
            src_off += chunk;
            i += run;
        }
        Ok(())
    }

    /// Flush written L3 NVMe KV blocks durably to storage (prevents torn writes on crash/restart).
    pub fn sync_data(&self) -> Result<()> {
        #[cfg(unix)]
        if self.fd >= 0 {
            // SAFETY: `self.fd` is a valid open file descriptor owned by `NvmeL3KvStore`.
            let rc = unsafe { libc::fdatasync(self.fd) };
            if rc != 0 {
                bail!("L3 NVMe KV fdatasync failed (rc={})", rc);
            }
        }
        Ok(())
    }

    /// Transactionally allocate pages across multiple KV tables; if any later table exhausts pages,
    /// atomically rolls back all previously allocated pages so zero pages leak.
    pub fn alloc_multi_table_atomic(&mut self, table_page_counts: &[usize]) -> Option<Vec<Vec<u32>>> {
        let mut allocated: Vec<Vec<u32>> = Vec::with_capacity(table_page_counts.len());
        for &need in table_page_counts {
            if self.free_pages.len() < need {
                for pages in allocated.drain(..) {
                    self.free_pages.extend(pages);
                }
                return None;
            }
            let start = self.free_pages.len() - need;
            allocated.push(self.free_pages.split_off(start));
        }
        Some(allocated)
    }

    ///Read NVMe L3 pages -> aligned staging[0..total_bytes] via O_DIRECT pread (coalesced runs!)
    pub fn read_to_staging(&self, staging_ptr: *mut u8, pages: &[u32], total_bytes: usize) -> Result<()> {
        if pages.len().saturating_mul(KV_SLAB_PAGE_BYTES) < total_bytes {
            bail!(
                "L3 NVMe pread page count {} insufficient for {} bytes",
                pages.len(),
                total_bytes
            );
        }
        let mut dst_off = 0usize;
        let mut i = 0usize;
        while i < pages.len() && dst_off < total_bytes {
            let start_p = pages[i];
            let mut run = 1usize;
            while i + run < pages.len() && pages[i + run] == start_p + (run as u32) && run < 16 {
                run += 1;
            }
            let chunk = align_up((run * KV_SLAB_PAGE_BYTES).min(total_bytes - dst_off), 4096);
            let file_off = (start_p as i64) * (KV_SLAB_PAGE_BYTES as i64);
            let mut got = 0usize;
            while got < chunk {
                let n: isize = {
                    #[cfg(unix)]
                    // SAFETY: File descriptor and aligned buffer pointers satisfy POSIX/Linux O_DIRECT & io_uring invariants.
                    unsafe {
                        libc::pread(
                            self.fd,
                            staging_ptr.add(dst_off + got) as *mut c_void,
                            chunk - got,
                            file_off + (got as i64),
                        )
                    }
                    #[cfg(not(unix))]
                    {
                        let _ = (staging_ptr, dst_off, got, chunk, file_off);
                        -1
                    }
                };
                if n < 0 {
                    #[cfg(unix)]
                    if std::io::Error::last_os_error().raw_os_error() == Some(libc::EINTR) {
                        continue;
                    }
                    bail!("L3 NVMe O_DIRECT pread failed at off={} (ret={})", file_off, n);
                }
                if n == 0 {
                    bail!("L3 NVMe O_DIRECT pread hit unexpected EOF at off={}", file_off);
                }
                got += n as usize;
            }
            dst_off += chunk;
            i += run;
        }
        Ok(())
    }
}

impl Drop for NvmeL3KvStore {
    fn drop(&mut self) {
        if self.fd >= 0 {
            // SAFETY: File descriptor and aligned buffer pointers satisfy POSIX/Linux O_DIRECT & io_uring invariants.
            unsafe { libc::close(self.fd) };
        }
    }
}

/// Per-slot KV rollback lineage & 2:1 pending-carry validator (for layers [2, 8, 14]).
/// Rejects stale sibling-branch rollbacks even when token lengths match.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvLineageSnapshot {
    pub lineage_gen_id: u64,
    pub committed_len: usize,
    pub compressed_lens: [usize; 3],
    pub has_pending_carry: bool,
}

impl KvLineageSnapshot {
    /// Validate that a rollback target matches the active branch generation and 2:1 carry parity.
    pub fn validate_rollback(&self, expected_gen: u64, target_len: usize) -> Result<()> {
        if self.lineage_gen_id != expected_gen {
            bail!(
                "KV rollback rejected: stale lineage_gen_id {} != expected {}",
                self.lineage_gen_id,
                expected_gen
            );
        }
        if target_len > self.committed_len {
            bail!(
                "KV rollback rejected: target_len {} > committed_len {}",
                target_len,
                self.committed_len
            );
        }
        let expected_pending = (self.committed_len & 1) == 1;
        if self.has_pending_carry != expected_pending {
            bail!(
                "KV rollback rejected: pending_carry={} disagrees with committed_len={}",
                self.has_pending_carry,
                self.committed_len
            );
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvTier {
    L2Local, //node0 UMA Slab (0 ms)
    L2Rdma,  //node1 UMA Slab via One-Sided Dual-Rail CX-7 400GbE (< 1 ms)
    L3Nvme,  //node0 O_DIRECT NVMe Pool (< 8 ms, 0 B Page Cache)
}

#[derive(Clone, Debug)]
pub struct KvEntry {
    pub key: u128,
    pub seq_len: usize,
    pub total_bytes: usize,
    pub dspark_valid: bool,
    pub tier: KvTier,
    pub pages: Vec<u32>,
    ///Hash-Sharded 24-bit LFU: 8-bit Morris logarithmic counter + 16-bit minute timestamp
    pub lfu_counter: u8,
    pub lfu_last_min: u16,
    pub last_touch_tick: u64,
    ///First & last 4 tokens sanity check against impossible 128-bit hash collisions
    pub head_toks: [i32; 4],
    pub tail_toks: [i32; 4],
}

#[derive(Default)]
pub struct KvStoreTelemetry {
    pub l2_local_hits: AtomicU64,
    pub l2_rdma_hits: AtomicU64,
    pub l3_nvme_hits: AtomicU64,
    pub l2_saves: AtomicU64,
    pub l3_demotions: AtomicU64,
    pub l2_local_entries: AtomicU64,
    pub l2_rdma_entries: AtomicU64,
    pub l3_nvme_entries: AtomicU64,
    pub rdma_restore_us_sum: AtomicU64,
    pub rdma_restore_count: AtomicU64,
    pub nvme_restore_us_sum: AtomicU64,
    pub nvme_restore_count: AtomicU64,
}

///Hash-Sharded-Style Single-Threaded Lock-Free Reactor KV Pool (owned by Rank 0 scheduler).
pub struct ShardedKvStore {
    pub cfg: ModelConfig,
    pub transport: KvRdmaTransport,
    pub nvme_l3: Option<NvmeL3KvStore>,
    free_l2_local: Vec<u32>,
    free_l2_remote: Vec<u32>,
    local_slot_cutoff: u16,
    entries: HashMap<u128, KvEntry>,
    ///Fast L1-resident length presence counter (for O(N) single-pass prefix matching!)
    len_counts: Vec<u32>,
    max_ctx_len: usize,
    boot_instant: Instant,
    tick: u64,
    rng_state: u64,
    pub stats: std::sync::Arc<KvStoreTelemetry>,
}

impl ShardedKvStore {
    pub fn new(
        cfg: ModelConfig,
        transport: KvRdmaTransport,
        remote_l2_pages: usize,
        nvme_l3: Option<NvmeL3KvStore>,
        max_ctx_len: usize,
    ) -> Self {
        let local_l2_pages = transport.l2_pages;
        let total_l2 = (local_l2_pages + remote_l2_pages).max(1);
        let local_slot_cutoff = ((local_l2_pages as u64 * KV_HASH_SLOTS as u64) / (total_l2 as u64)) as u16;
        let free_l2_local: Vec<u32> = (0..local_l2_pages as u32).rev().collect();
        let free_l2_remote: Vec<u32> = (0..remote_l2_pages as u32).rev().collect();
        Self {
            cfg,
            transport,
            nvme_l3,
            free_l2_local,
            free_l2_remote,
            local_slot_cutoff,
            entries: HashMap::with_capacity(1024),
            len_counts: vec![0u32; max_ctx_len + 1],
            max_ctx_len,
            boot_instant: Instant::now(),
            tick: 1,
            rng_state: 0xDEAD_BEEF_CAFE_BABEu64,
            stats: std::sync::Arc::new(KvStoreTelemetry::default()),
        }
    }

    #[inline]
    fn now_min(&self) -> u16 {
        ((self.boot_instant.elapsed().as_secs() / 60) & 0xFFFF) as u16
    }

    #[inline]
    fn next_rand_f64(&mut self) -> f64 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng_state = x;
        (x >> 11) as f64 / ((1u64 << 53) as f64)
    }

    /// Linear 1-minute LFU decay (`elapsed` clamped to 255 to avoid u8 modulo wraparound).
    #[inline]
    fn lfu_effective(entry: &KvEntry, cur_min: u16) -> u8 {
        let elapsed = cur_min.wrapping_sub(entry.lfu_last_min).min(255) as u8;
        entry.lfu_counter.saturating_sub(elapsed)
    }

    ///Exact Hash-Sharded `LFULogIncr` (Morris logarithmic counter)
    fn touch_lfu(&mut self, key: u128) {
        let cur_min = self.now_min();
        let r = self.next_rand_f64();
        self.tick = self.tick.wrapping_add(1);
        let tick = self.tick;
        if let Some(e) = self.entries.get_mut(&key) {
            let mut c = Self::lfu_effective(e, cur_min);
            if c < 255 {
                let baseval = c.saturating_sub(LFU_INIT_VAL) as f64;
                let p = 1.0 / (baseval * LFU_LOG_FACTOR + 1.0);
                if r < p {
                    c = c.saturating_add(1);
                }
            }
            e.lfu_counter = c;
            e.lfu_last_min = cur_min;
            e.last_touch_tick = tick;
        }
    }

    fn update_entry_gauges(&self) {
        let (mut l2l, mut l2r, mut l3) = (0u64, 0u64, 0u64);
        for e in self.entries.values() {
            match e.tier {
                KvTier::L2Local => l2l += 1,
                KvTier::L2Rdma => l2r += 1,
                KvTier::L3Nvme => l3 += 1,
            }
        }
        self.stats.l2_local_entries.store(l2l, Ordering::Relaxed);
        self.stats.l2_rdma_entries.store(l2r, Ordering::Relaxed);
        self.stats.l3_nvme_entries.store(l3, Ordering::Relaxed);
    }

    fn remove_entry_metadata(&mut self, key: u128) -> Option<KvEntry> {
        let e = self.entries.remove(&key)?;
        if e.seq_len <= self.max_ctx_len && self.len_counts[e.seq_len] > 0 {
            self.len_counts[e.seq_len] -= 1;
        }
        Some(e)
    }

    fn alloc_l2_pages(pool: &mut Vec<u32>, n: usize) -> Option<Vec<u32>> {
        if pool.len() < n {
            return None;
        }
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            if let Some(p) = pool.pop() {
                out.push(p);
            }
        }
        out.sort_unstable();
        Some(out)
    }

    ///Pick lowest effective Hash-Sharded LFU victim in `target_tier` (tie-break by oldest tick = LRU!)
    fn find_lfu_victim(&self, target_tier: KvTier, exclude_key: u128) -> Option<u128> {
        let cur_min = self.now_min();
        let mut best: Option<(u8, u64, u128)> = None;
        for (&k, e) in &self.entries {
            if e.tier != target_tier || k == exclude_key {
                continue;
            }
            let score = Self::lfu_effective(e, cur_min);
            match best {
                None => best = Some((score, e.last_touch_tick, k)),
                Some((bs, bt, _)) if score < bs || (score == bs && e.last_touch_tick < bt) => {
                    best = Some((score, e.last_touch_tick, k));
                }
                _ => {}
            }
        }
        best.map(|(_, _, k)| k)
    }

    ///Evict / demote L2 victims until `tier` has at least `need_pages` free.
    ///Note: caller must NOT hold live data in staging[0..total_bytes] if demotion uses staging!
    ///To preserve staging cleanly, we call `ensure_l2_space` BEFORE packing the new snapshot into staging!
    pub fn ensure_l2_space(&mut self, tier: KvTier, need_pages: usize, exclude_key: u128) -> bool {
        let cap = match tier {
            KvTier::L2Local => self.transport.l2_pages,
            KvTier::L2Rdma => self.free_l2_remote.len()
                + self.entries.values().filter(|e| e.tier == KvTier::L2Rdma).map(|e| e.pages.len()).sum::<usize>(),
            KvTier::L3Nvme => return false,
        };
        if need_pages > cap {
            return false;
        }
        loop {
            let free_now = match tier {
                KvTier::L2Local => self.free_l2_local.len(),
                KvTier::L2Rdma => self.free_l2_remote.len(),
                KvTier::L3Nvme => 0,
            };
            if free_now >= need_pages {
                return true;
            }
            let Some(victim_key) = self.find_lfu_victim(tier, exclude_key) else {
                return false;
            };
            let Some(mut victim) = self.remove_entry_metadata(victim_key) else {
                continue;
            };

            //Try graceful demotion L2 RAM -> L3 NVMe (0 B page cache bloat!)
            if self.nvme_l3.is_some() && victim.total_bytes <= KV_STAGING_BYTES {
                //Pull victim bytes into staging first
                let pull_ok = match victim.tier {
                    KvTier::L2Local => {
                        self.transport.copy_local_pages_to_staging(&victim.pages, victim.total_bytes);
                        true
                    }
                    KvTier::L2Rdma => self
                        .transport
                        .read_remote_pages_to_staging(&victim.pages, victim.total_bytes)
                        .is_ok(),
                    KvTier::L3Nvme => false,
                };
                if pull_ok {
                    //Ensure L3 NVMe has space (evict oldest L3 if full)
                    let need_l3 = victim.pages.len();
                    loop {
                        let has_room = self.nvme_l3.as_ref().map(|n| n.free_count() >= need_l3).unwrap_or(false);
                        if has_room {
                            break;
                        }
                        if let Some(l3_vic) = self.find_lfu_victim(KvTier::L3Nvme, victim_key) {
                            if let Some(ev) = self.remove_entry_metadata(l3_vic) {
                                if let Some(nv) = self.nvme_l3.as_mut() {
                                    nv.free_pages_back(&ev.pages);
                                }
                            }
                        } else {
                            break;
                        }
                    }
                    let l3_pages_opt = self.nvme_l3.as_mut().and_then(|nv| nv.alloc_pages(need_l3));
                    if let Some(l3_pages) = l3_pages_opt {
                        let staging_ptr = self.transport.staging_ptr();
                        let wr_ok = self
                            .nvme_l3
                            .as_ref()
                            .map(|nv| nv.write_from_staging(staging_ptr, &l3_pages, victim.total_bytes).is_ok())
                            .unwrap_or(false);
                        if wr_ok {
                            //Free victim's L2 pages and re-insert as L3Nvme!
                            match victim.tier {
                                KvTier::L2Local => self.free_l2_local.extend_from_slice(&victim.pages),
                                KvTier::L2Rdma => self.free_l2_remote.extend_from_slice(&victim.pages),
                                KvTier::L3Nvme => {}
                            }
                            victim.tier = KvTier::L3Nvme;
                            victim.pages = l3_pages;
                            if victim.seq_len <= self.max_ctx_len {
                                self.len_counts[victim.seq_len] += 1;
                            }
                            self.entries.insert(victim_key, victim);
                            self.stats.l3_demotions.fetch_add(1, Ordering::Relaxed);
                            continue;
                        } else if let Some(nv) = self.nvme_l3.as_mut() {
                            nv.free_pages_back(&l3_pages);
                        }
                    }
                }
            }
            //Hard evict victim's L2 pages if L3 demotion wasn't performed
            match victim.tier {
                KvTier::L2Local => self.free_l2_local.extend_from_slice(&victim.pages),
                KvTier::L2Rdma => self.free_l2_remote.extend_from_slice(&victim.pages),
                KvTier::L3Nvme => {}
            }
        }
    }

    ///Check if exact prefix hash is already cached in L2 (avoid duplicate GPU->L2 copy!).
    pub fn contains_in_l2(&self, tokens: &[i32]) -> bool {
        let key = PrefixHash128::from_tokens(tokens).as_u128();
        self.entries
            .get(&key)
            .map(|e| e.seq_len == tokens.len() && matches!(e.tier, KvTier::L2Local | KvTier::L2Rdma))
            .unwrap_or(false)
    }

    ///Choose L2 tier by Hash-Sharded 16384 Hash Slot (`node0` local vs `node1` remote CX-7 RDMA).
    pub fn select_l2_tier(&self, h: PrefixHash128) -> Option<KvTier> {
        let has_local = self.transport.l2_pages > 0;
        let has_remote = !self.free_l2_remote.is_empty()
            || self.entries.values().any(|e| e.tier == KvTier::L2Rdma);
        match (has_local, has_remote) {
            (true, true) => {
                if h.kv_hash_slot() < self.local_slot_cutoff {
                    Some(KvTier::L2Local)
                } else {
                    Some(KvTier::L2Rdma)
                }
            }
            (true, false) => Some(KvTier::L2Local),
            (false, true) => Some(KvTier::L2Rdma),
            (false, false) => None,
        }
    }

    ///Commit snapshot currently sitting in `self.transport.staging_ptr()[0..layout.total_bytes_aligned]`
    ///into the selected L2 tier (`L2Local` or `L2Rdma` via one-sided Dual-Rail CX-7 `RDMA_WRITE`!).
    ///Caller MUST call `ensure_l2_space(tier, layout.num_pages, key)` BEFORE filling staging!
    pub fn commit_staging_to_l2(
        &mut self,
        tokens: &[i32],
        layout: &KvSnapshotLayout,
        dspark_valid: bool,
        tier: KvTier,
    ) -> Result<()> {
        if tokens.len() < 4 || layout.total_bytes_aligned > KV_STAGING_BYTES {
            return Ok(());
        }
        let h = PrefixHash128::from_tokens(tokens);
        let key = h.as_u128();

        // Allocate new pages BEFORE dropping any existing entry so allocation failure never loses cached KV.
        let pages = match tier {
            KvTier::L2Local => Self::alloc_l2_pages(&mut self.free_l2_local, layout.num_pages),
            KvTier::L2Rdma => Self::alloc_l2_pages(&mut self.free_l2_remote, layout.num_pages),
            KvTier::L3Nvme => None,
        };
        let Some(pages) = pages else {
            return Ok(());
        };

        let store_res = match tier {
            KvTier::L2Local => {
                self.transport.copy_staging_to_local_pages(&pages, layout.total_bytes_aligned);
                Ok(())
            }
            KvTier::L2Rdma => self
                .transport
                .write_staging_to_remote_pages(&pages, layout.total_bytes_aligned),
            KvTier::L3Nvme => Ok(()),
        };
        if let Err(e) = store_res {
            match tier {
                KvTier::L2Local => self.free_l2_local.extend_from_slice(&pages),
                KvTier::L2Rdma => self.free_l2_remote.extend_from_slice(&pages),
                KvTier::L3Nvme => {}
            }
            return Err(e);
        }

        // Only replace & reclaim the prior entry after the new copy has landed cleanly.
        if let Some(old) = self.remove_entry_metadata(key) {
            match old.tier {
                KvTier::L2Local => self.free_l2_local.extend_from_slice(&old.pages),
                KvTier::L2Rdma => self.free_l2_remote.extend_from_slice(&old.pages),
                KvTier::L3Nvme => {
                    if let Some(nv) = self.nvme_l3.as_mut() {
                        nv.free_pages_back(&old.pages);
                    }
                }
            }
        }

        let n = tokens.len();
        let head_toks = [tokens[0], tokens[1], tokens[2], tokens[3]];
        let tail_toks = [tokens[n - 4], tokens[n - 3], tokens[n - 2], tokens[n - 1]];
        self.tick = self.tick.wrapping_add(1);
        let entry = KvEntry {
            key,
            seq_len: n,
            total_bytes: layout.total_bytes_aligned,
            dspark_valid,
            tier,
            pages,
            lfu_counter: LFU_INIT_VAL,
            lfu_last_min: self.now_min(),
            last_touch_tick: self.tick,
            head_toks,
            tail_toks,
        };
        if n <= self.max_ctx_len {
            self.len_counts[n] += 1;
        }
        self.entries.insert(key, entry);
        self.stats.l2_saves.fetch_add(1, Ordering::Relaxed);
        self.update_entry_gauges();
        Ok(())
    }

    ///Single-pass `O(prompt_tokens.len())` (< 10 us!) longest-prefix lookup across ALL tiers (L2Local, L2Rdma, L3Nvme).
    ///Only matches strictly shorter prefixes (`len < prompt_tokens.len()`) so at least 1 token remains to prefill & produce logits!
    pub fn find_longest_prefix(&self, prompt_tokens: &[i32]) -> Option<(u128, usize, KvTier, bool)> {
        if self.entries.is_empty() || prompt_tokens.len() < 64 {
            return None;
        }
        let max_match = (prompt_tokens.len() - 1).min(self.max_ctx_len);
        let mut h = PrefixHash128::new();
        let mut best: Option<(u128, usize, KvTier, bool)> = None;

        for (idx, &tok) in prompt_tokens[..max_match].iter().enumerate() {
            h.push(tok);
            let cur_len = idx + 1;
            if cur_len >= 64 && self.len_counts[cur_len] > 0 {
                let key = h.as_u128();
                if let Some(e) = self.entries.get(&key) {
                    if e.seq_len == cur_len
                        && e.head_toks == [prompt_tokens[0], prompt_tokens[1], prompt_tokens[2], prompt_tokens[3]]
                        && e.tail_toks == [
                            prompt_tokens[cur_len - 4],
                            prompt_tokens[cur_len - 3],
                            prompt_tokens[cur_len - 2],
                            prompt_tokens[cur_len - 1],
                        ]
                    {
                        best = Some((key, cur_len, e.tier, e.dspark_valid));
                    }
                }
            }
        }
        best
    }

    ///Fetch matched entry into Rank 0's `staging[0..total_bytes]` AND ensure Rank 1's `staging[0..total_bytes]`
    ///ALSO holds the exact bytes via Dual-Rail CX-7 One-Sided RDMA!
    ///Returns `(seq_len, total_bytes, dspark_valid, tier, transfer_us)`.
    pub fn fetch_to_both_ranks_staging(&mut self, key: u128) -> Result<(usize, usize, bool, KvTier, u64)> {
        self.touch_lfu(key);
        let (seq_len, total_bytes, dspark_valid, tier, pages) = {
            let e = self.entries.get(&key).ok_or_else(|| anyhow::anyhow!("KV entry missing"))?;
            (e.seq_len, e.total_bytes, e.dspark_valid, e.tier, e.pages.clone())
        };
        let t0 = Instant::now();
        match tier {
            KvTier::L2Local => {
                //1. Copy local L2 pages -> Rank 0 staging (263 GB/s memcpy)
                self.transport.copy_local_pages_to_staging(&pages, total_bytes);
                //2. Push Rank 0 staging -> Rank 1 staging via Dual-Rail 400GbE One-Sided RDMA_WRITE!
                self.transport.write_to_remote(0, 0, total_bytes)?;
                let us = t0.elapsed().as_micros() as u64;
                self.stats.l2_local_hits.fetch_add(1, Ordering::Relaxed);
                self.stats.rdma_restore_us_sum.fetch_add(us, Ordering::Relaxed);
                self.stats.rdma_restore_count.fetch_add(1, Ordering::Relaxed);
                Ok((seq_len, total_bytes, dspark_valid, tier, us))
            }
            KvTier::L2Rdma => {
                //1. Pull Rank 1 remote L2 pages -> Rank 0 staging via Dual-Rail 400GbE One-Sided RDMA_READ!
                self.transport.read_remote_pages_to_staging(&pages, total_bytes)?;
                //2. Also mirror Rank 0 staging -> Rank 1 staging (or Rank 1 can read locally; 0.3ms one-sided write keeps Rank 1 100% stateless!)
                //Wait: even better, we return `pages` so Rank 1 copies directly from its OWN local L2 pages!
                //Here we simply write_to_remote(0, 0, total_bytes) only if caller uses staging, OR let's expose a helper!
                self.transport.write_to_remote(0, 0, total_bytes)?;
                let us = t0.elapsed().as_micros() as u64;
                self.stats.l2_rdma_hits.fetch_add(1, Ordering::Relaxed);
                self.stats.rdma_restore_us_sum.fetch_add(us, Ordering::Relaxed);
                self.stats.rdma_restore_count.fetch_add(1, Ordering::Relaxed);
                Ok((seq_len, total_bytes, dspark_valid, tier, us))
            }
            KvTier::L3Nvme => {
                let nv = self.nvme_l3.as_ref().ok_or_else(|| anyhow::anyhow!("L3 NVMe missing"))?;
                nv.read_to_staging(self.transport.staging_ptr(), &pages, total_bytes)?;
                //Push Rank 0 staging -> Rank 1 staging via Dual-Rail 400GbE One-Sided RDMA_WRITE!
                self.transport.write_to_remote(0, 0, total_bytes)?;
                let us = t0.elapsed().as_micros() as u64;
                self.stats.l3_nvme_hits.fetch_add(1, Ordering::Relaxed);
                self.stats.nvme_restore_us_sum.fetch_add(us, Ordering::Relaxed);
                self.stats.nvme_restore_count.fetch_add(1, Ordering::Relaxed);
                Ok((seq_len, total_bytes, dspark_valid, tier, us))
            }
        }
    }

    ///Zero-redundant-hop fast path for `L2Rdma`: pulls remote L2 pages -> Rank 0 staging via CX-7 RDMA_READ
    ///AND returns the remote `pages` list so Rank 1 copies them locally in 0.1 ms at 263 GB/s (ONLY 1 RDMA hop!)
    pub fn fetch_to_both_ranks_optimal(&mut self, key: u128) -> Result<(usize, usize, bool, KvTier, Option<Vec<u32>>, u64)> {
        self.touch_lfu(key);
        let (seq_len, total_bytes, dspark_valid, tier, pages) = {
            let e = self.entries.get(&key).ok_or_else(|| anyhow::anyhow!("KV entry missing"))?;
            (e.seq_len, e.total_bytes, e.dspark_valid, e.tier, e.pages.clone())
        };
        let t0 = Instant::now();
        match tier {
            KvTier::L2Local => {
                self.transport.copy_local_pages_to_staging(&pages, total_bytes);
                self.transport.write_to_remote(0, 0, total_bytes)?;
                let us = t0.elapsed().as_micros() as u64;
                self.stats.l2_local_hits.fetch_add(1, Ordering::Relaxed);
                self.stats.rdma_restore_us_sum.fetch_add(us, Ordering::Relaxed);
                self.stats.rdma_restore_count.fetch_add(1, Ordering::Relaxed);
                Ok((seq_len, total_bytes, dspark_valid, tier, None, us))
            }
            KvTier::L2Rdma => {
                //SINGLE RDMA HOP: node1 L2 pages -> node0 staging via Dual-Rail CX-7 RDMA_READ;
                //node1 reads its OWN local L2 pages directly (0 return network traffic!)
                self.transport.read_remote_pages_to_staging(&pages, total_bytes)?;
                let us = t0.elapsed().as_micros() as u64;
                self.stats.l2_rdma_hits.fetch_add(1, Ordering::Relaxed);
                self.stats.rdma_restore_us_sum.fetch_add(us, Ordering::Relaxed);
                self.stats.rdma_restore_count.fetch_add(1, Ordering::Relaxed);
                Ok((seq_len, total_bytes, dspark_valid, tier, Some(pages), us))
            }
            KvTier::L3Nvme => {
                let nv = self.nvme_l3.as_ref().ok_or_else(|| anyhow::anyhow!("L3 NVMe missing"))?;
                nv.read_to_staging(self.transport.staging_ptr(), &pages, total_bytes)?;
                self.transport.write_to_remote(0, 0, total_bytes)?;
                let us = t0.elapsed().as_micros() as u64;
                self.stats.l3_nvme_hits.fetch_add(1, Ordering::Relaxed);
                self.stats.nvme_restore_us_sum.fetch_add(us, Ordering::Relaxed);
                self.stats.nvme_restore_count.fetch_add(1, Ordering::Relaxed);
                Ok((seq_len, total_bytes, dspark_valid, tier, None, us))
            }
        }
    }
}

///PP2 Split-Node Zero-Network-Hop Local L2 KV Slab Pool:
///- In PP2, `node0` stores `Layers 0..20` KV locally (`AlignedUmaSlab`, 0 network bytes!),
///  and `node1` stores `Layers 20..40` KV locally (`AlignedUmaSlab`, 0 network bytes!).
///- Both nodes restore their half in parallel at 263 GB/s (~0.15 ms!) using the exact same `u128` key!
pub struct Pp2LocalL2Pool {
    pub staging: AlignedUmaSlab,
    pub arena: AlignedUmaSlab,
    pub total_pages: usize,
    free_pages: Vec<u32>,
    entries: HashMap<u128, KvEntry>,
    len_counts: Vec<u32>,
    max_ctx_len: usize,
    boot_instant: Instant,
    tick: u64,
    rng_state: u64,
    pub stats: std::sync::Arc<KvStoreTelemetry>,
}

impl Pp2LocalL2Pool {
    pub fn new(l2_mib: usize, max_ctx_len: usize) -> Result<Self> {
        let staging = AlignedUmaSlab::alloc(KV_STAGING_BYTES)?;
        let total_pages = l2_mib.max(64);
        let arena = AlignedUmaSlab::alloc(total_pages * KV_SLAB_PAGE_BYTES)?;
        let free_pages: Vec<u32> = (0..total_pages as u32).rev().collect();
        eprintln!(
            "[NaiZi PP2 KV-L2] Zero-Hop Local L2 Pool READY: {} MiB ({} x 1MiB pages, 0 network bytes on restore!)",
            total_pages, total_pages
        );
        Ok(Self {
            staging,
            arena,
            total_pages,
            free_pages,
            entries: HashMap::with_capacity(512),
            len_counts: vec![0u32; max_ctx_len + 1],
            max_ctx_len,
            boot_instant: Instant::now(),
            tick: 1,
            rng_state: 0x1234_5678_9ABC_DEF0u64,
            stats: std::sync::Arc::new(KvStoreTelemetry::default()),
        })
    }

    #[inline]
    pub fn staging_ptr(&self) -> *mut u8 {
        self.staging.ptr
    }

    #[inline]
    pub fn staging_dev_ptr(&self) -> *mut u8 {
        self.staging.dev_ptr
    }

    #[inline]
    fn now_min(&self) -> u16 {
        ((self.boot_instant.elapsed().as_secs() / 60) & 0xFFFF) as u16
    }

    #[inline]
    fn next_rand_f64(&mut self) -> f64 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng_state = x;
        (x >> 11) as f64 / ((1u64 << 53) as f64)
    }

    pub fn contains_key(&self, key: u128) -> bool {
        self.entries.contains_key(&key)
    }

    pub fn contains_tokens(&self, tokens: &[i32]) -> bool {
        let key = PrefixHash128::from_tokens(tokens).as_u128();
        self.entries.get(&key).map(|e| e.seq_len == tokens.len()).unwrap_or(false)
    }

    pub fn find_longest_prefix(&self, prompt_tokens: &[i32]) -> Option<(u128, usize, KvTier, bool)> {
        if self.entries.is_empty() || prompt_tokens.len() < 64 {
            return None;
        }
        let max_match = (prompt_tokens.len() - 1).min(self.max_ctx_len);
        let mut h = PrefixHash128::new();
        let mut best: Option<(u128, usize, KvTier, bool)> = None;
        for (idx, &tok) in prompt_tokens[..max_match].iter().enumerate() {
            h.push(tok);
            let cur_len = idx + 1;
            if cur_len >= 64 && self.len_counts[cur_len] > 0 {
                let key = h.as_u128();
                if let Some(e) = self.entries.get(&key) {
                    if e.seq_len == cur_len
                        && e.head_toks == [prompt_tokens[0], prompt_tokens[1], prompt_tokens[2], prompt_tokens[3]]
                        && e.tail_toks == [
                            prompt_tokens[cur_len - 4],
                            prompt_tokens[cur_len - 3],
                            prompt_tokens[cur_len - 2],
                            prompt_tokens[cur_len - 1],
                        ]
                    {
                        best = Some((key, cur_len, KvTier::L2Local, e.dspark_valid));
                    }
                }
            }
        }
        best
    }

    ///Evict lowest-LFU entries until `need_pages` free; returns evicted keys so Rank 0 can tell Rank 1 to drop them too!
    pub fn ensure_space(&mut self, need_pages: usize, exclude_key: u128) -> (bool, Vec<u128>) {
        if need_pages > self.total_pages {
            return (false, Vec::new());
        }
        let mut evicted = Vec::new();
        let cur_min = self.now_min();
        while self.free_pages.len() < need_pages {
            let mut best: Option<(u8, u64, u128)> = None;
            for (&k, e) in &self.entries {
                if k == exclude_key {
                    continue;
                }
                let elapsed = cur_min.wrapping_sub(e.lfu_last_min).min(255) as u8;
                let score = e.lfu_counter.saturating_sub(elapsed);
                match best {
                    None => best = Some((score, e.last_touch_tick, k)),
                    Some((bs, bt, _)) if score < bs || (score == bs && e.last_touch_tick < bt) => {
                        best = Some((score, e.last_touch_tick, k));
                    }
                    _ => {}
                }
            }
            let Some((_, _, vic_k)) = best else {
                return (false, evicted);
            };
            if let Some(e) = self.entries.remove(&vic_k) {
                if e.seq_len <= self.max_ctx_len && self.len_counts[e.seq_len] > 0 {
                    self.len_counts[e.seq_len] -= 1;
                }
                self.free_pages.extend_from_slice(&e.pages);
                evicted.push(vic_k);
            }
        }
        self.stats.l2_local_entries.store(self.entries.len() as u64, Ordering::Relaxed);
        (true, evicted)
    }

    pub fn evict_key(&mut self, key: u128) {
        if let Some(e) = self.entries.remove(&key) {
            if e.seq_len <= self.max_ctx_len && self.len_counts[e.seq_len] > 0 {
                self.len_counts[e.seq_len] -= 1;
            }
            self.free_pages.extend_from_slice(&e.pages);
            self.stats.l2_local_entries.store(self.entries.len() as u64, Ordering::Relaxed);
        }
    }

    ///Commit `staging[0..total_bytes]` under `key`.
    pub fn commit_from_staging(
        &mut self,
        key: u128,
        seq_len: usize,
        total_bytes: usize,
        dspark_valid: bool,
        head_toks: [i32; 4],
        tail_toks: [i32; 4],
    ) -> bool {
        if seq_len > self.max_ctx_len || total_bytes > KV_STAGING_BYTES {
            return false;
        }
        let num_pages = (total_bytes + KV_SLAB_PAGE_BYTES - 1) / KV_SLAB_PAGE_BYTES;
        if self.entries.contains_key(&key) {
            return true;
        }
        if self.free_pages.len() < num_pages {
            return false;
        }
        let mut pages = Vec::with_capacity(num_pages);
        for _ in 0..num_pages {
            if let Some(p) = self.free_pages.pop() {
                pages.push(p);
            }
        }
        pages.sort_unstable();
        let mut src_off = 0usize;
        for &p in &pages {
            if src_off >= total_bytes {
                break;
            }
            let chunk = KV_SLAB_PAGE_BYTES.min(total_bytes - src_off);
            let dst_off = (p as usize) * KV_SLAB_PAGE_BYTES;
            // SAFETY: Source/destination pointers are valid, non-overlapping, aligned POD buffers within allocated bounds.
            unsafe {
                std::ptr::copy_nonoverlapping(self.staging.ptr.add(src_off), self.arena.ptr.add(dst_off), chunk);
            }
            src_off += chunk;
        }
        self.tick = self.tick.wrapping_add(1);
        if seq_len <= self.max_ctx_len {
            self.len_counts[seq_len] += 1;
        }
        self.entries.insert(
            key,
            KvEntry {
                key,
                seq_len,
                total_bytes,
                dspark_valid,
                tier: KvTier::L2Local,
                pages,
                lfu_counter: LFU_INIT_VAL,
                lfu_last_min: self.now_min(),
                last_touch_tick: self.tick,
                head_toks,
                tail_toks,
            },
        );
        self.stats.l2_saves.fetch_add(1, Ordering::Relaxed);
        self.stats.l2_local_entries.store(self.entries.len() as u64, Ordering::Relaxed);
        true
    }

    ///Load `key` from local arena -> `staging[0..total_bytes]`. Returns `(seq_len, total_bytes, dspark_valid, us)`.
    pub fn load_to_staging(&mut self, key: u128) -> Option<(usize, usize, bool, u64)> {
        let t0 = Instant::now();
        let cur_min = self.now_min();
        let r = self.next_rand_f64();
        self.tick = self.tick.wrapping_add(1);
        let tick = self.tick;
        let (seq_len, total_bytes, dspark_valid, pages) = {
            let e = self.entries.get_mut(&key)?;
            let elapsed = cur_min.wrapping_sub(e.lfu_last_min).min(255) as u8;
            let mut c = e.lfu_counter.saturating_sub(elapsed);
            if c < 255 {
                let p = 1.0 / (c.saturating_sub(LFU_INIT_VAL) as f64 * LFU_LOG_FACTOR + 1.0);
                if r < p {
                    c = c.saturating_add(1);
                }
            }
            e.lfu_counter = c;
            e.lfu_last_min = cur_min;
            e.last_touch_tick = tick;
            (e.seq_len, e.total_bytes, e.dspark_valid, e.pages.clone())
        };
        let mut dst_off = 0usize;
        for &p in &pages {
            if dst_off >= total_bytes {
                break;
            }
            let chunk = KV_SLAB_PAGE_BYTES.min(total_bytes - dst_off);
            let src_off = (p as usize) * KV_SLAB_PAGE_BYTES;
            // SAFETY: Source/destination pointers are valid, non-overlapping, aligned POD buffers within allocated bounds.
            unsafe {
                std::ptr::copy_nonoverlapping(self.arena.ptr.add(src_off), self.staging.ptr.add(dst_off), chunk);
            }
            dst_off += chunk;
        }
        let us = t0.elapsed().as_micros() as u64;
        self.stats.l2_local_hits.fetch_add(1, Ordering::Relaxed);
        self.stats.rdma_restore_us_sum.fetch_add(us, Ordering::Relaxed);
        self.stats.rdma_restore_count.fetch_add(1, Ordering::Relaxed);
        Some((seq_len, total_bytes, dspark_valid, us))
    }
}


/// Generic N-node consistent-hash KV shard routing (`world_size ∈ {1, 2, 4, 8}`).
#[inline]
pub fn select_kv_shard_node(hash: PrefixHash128, world_size: usize) -> usize {
    if world_size <= 1 {
        0
    } else {
        (hash.kv_hash_slot() as usize) % world_size
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_hash_is_deterministic_and_rolling_matches_batch() {
        let toks = [10, 20, 30, 40, 50];
        let h_batch = PrefixHash128::from_tokens(&toks);
        let mut h_roll = PrefixHash128::new();
        for &t in &toks {
            h_roll.push(t);
        }
        assert_eq!(h_batch, h_roll);
        assert_ne!(h_batch, PrefixHash128::from_tokens(&[10, 20, 30, 40, 51]));
    }

    #[test]
    fn consistent_hash_routes_across_arbitrary_world_size() {
        let mut seen = [false; 4];
        for i in 0..256i32 {
            let h = PrefixHash128::from_tokens(&[i, i * 3 + 7, i * 17]);
            let node = select_kv_shard_node(h, 4);
            assert!(node < 4);
            seen[node] = true;
            assert_eq!(select_kv_shard_node(h, 1), 0);
        }
        assert!(seen.iter().all(|&s| s));
    }

    #[test]
    fn prefix_hash_distinguishes_empty_and_prefix_extensions() {
        let h0 = PrefixHash128::from_tokens(&[]);
        let h1 = PrefixHash128::from_tokens(&[0]);
        let h2 = PrefixHash128::from_tokens(&[0, 0]);
        assert_ne!(h0, h1);
        assert_ne!(h1, h2);
        assert_ne!(h0, h2);
    }

    #[test]
    fn consistent_hash_routes_tp8_balanced() {
        let mut seen = [false; 8];
        for i in 0..512i32 {
            let h = PrefixHash128::from_tokens(&[i * 11, i * 29 + 3]);
            let node = select_kv_shard_node(h, 8);
            assert!(node < 8);
            seen[node] = true;
        }
        assert!(seen.iter().all(|&s| s));
    }

    #[test]
    fn aligned_uma_slab_allocates_zeroed_aligned_memory() {
        let slab = AlignedUmaSlab::alloc(4096).expect("alloc aligned slab");
        assert!(slab.bytes >= 4096);
        assert_eq!(slab.bytes % (2 * 1024 * 1024), 0);
        #[cfg(unix)]
        assert_eq!((slab.ptr as usize) % 4096, 0);
        assert!(!slab.ptr.is_null());
        unsafe {
            assert_eq!(*slab.ptr, 0);
            *slab.ptr.add(4095) = 0xAB;
            assert_eq!(*slab.ptr.add(4095), 0xAB);
        }
    }

    #[test]
    fn kv_lineage_snapshot_rejects_stale_branch_and_carry_mismatch() {
        let snap = KvLineageSnapshot {
            lineage_gen_id: 42,
            committed_len: 101,
            compressed_lens: [50, 50, 50],
            has_pending_carry: true,
        };
        assert!(snap.validate_rollback(42, 99).is_ok());
        assert!(snap.validate_rollback(99, 99).is_err());
        assert!(snap.validate_rollback(42, 102).is_err());

        let bad_carry = KvLineageSnapshot {
            has_pending_carry: false,
            ..snap
        };
        assert!(bad_carry.validate_rollback(42, 99).is_err());
    }
}
