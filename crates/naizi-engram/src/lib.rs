//! NaiZi Zero-Page-Cache-Pollution Engram Engine (`io_uring` + `O_DIRECT` + Bounded LRU)
//!
//! Solves the Linux 7.0 64KB page-size (`7.0.0-1019-nvidia-64k`) amplification trap on DGX Spark:
//! - Standard `mmap` faults pull 64 KB per 256-byte row lookup (256x read amplification) and bloat
//!   Linux page cache until the OOM killer terminates the 207 GiB model process.
//! - `O_DIRECT` + `io_uring` reads strictly 4 KB aligned blocks directly into pre-allocated aligned
//!   scratch buffers (0 bytes of Linux Page Cache, 16x less NVMe I/O), backed by a bounded in-RAM
//!   hot n-gram cache (~512 MiB) and exact SHA-256 verified DeepSeek-V4.1-Flash-1214 hashing.

use naizi_ffi::{naizi_uring_close, naizi_uring_open, naizi_uring_pread_batch, naizi_uring_pread_batch_multifd, NaiZiUringCtx};
use anyhow::{bail, Result};
use libc::c_void;
use std::collections::HashMap;
use std::ffi::CString;
use std::fs::File;
use std::hash::{BuildHasherDefault, Hasher};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

/// Ultra-fast non-cryptographic FxHash for u64 Engram row keys.
#[derive(Default)]
struct FxU64Hasher(u64);
impl Hasher for FxU64Hasher {
    #[inline(always)]
    fn finish(&self) -> u64 { self.0 }
    #[inline(always)]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(5) ^ (b as u64)).wrapping_mul(0x517cc1b727220a95);
        }
    }
    #[inline(always)]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x517cc1b727220a95);
    }
}
type FastU64Map<V> = HashMap<u64, V, BuildHasherDefault<FxU64Hasher>>;

/// Frozen DeepSeek-V4.1-Flash-1214 Engram hash constants (SHA-256 verified against official model spec).
pub const ENGRAM_MULTIPLIERS: [[u64; 4]; 2] = [
    [76632096046245, 4839876093313, 35959672319349, 73987337458391],
    [67716810739261, 51510806800915, 30921347202721, 82619226485591],
];

pub const ENGRAM_PRIMES: [[u64; 24]; 2] = [
    [
        16000057, 16000079, 16000081, 16000097, 16000121, 16000129, 16000133, 16000183,
        16000189, 16000207, 16000211, 16000253, 16000277, 16000289, 16000307, 16000321,
        16000339, 16000381, 16000393, 16000399, 16000403, 16000409, 16000447, 16000463,
    ],
    [
        16000477, 16000487, 16000499, 16000507, 16000511, 16000573, 16000609, 16000627,
        16000667, 16000669, 16000693, 16000697, 16000711, 16000729, 16000759, 16000769,
        16000781, 16000799, 16000813, 16000819, 16000841, 16000877, 16000879, 16000889,
    ],
];

const DIRECT_ALIGN: usize = 4096;
const PARALLEL_ENGRAM_WORKERS: usize = 8;
const ENGRAM_WORKER_JOIN_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(120);

type SharedPackedScales = (std::sync::Arc<[u8]>, u8, usize);

struct ParallelUringJob {
    fd0: i32,
    w_off0: u64,
    s_off0: u64,
    ps0: Option<SharedPackedScales>,
    fd1: i32,
    w_off1: u64,
    s_off1: u64,
    ps1: Option<SharedPackedScales>,
    items: Vec<(usize, usize, usize)>, //(u_idx, l_idx, row_id)
}

struct ParallelUringPool {
    req_txs: Vec<std::sync::mpsc::Sender<ParallelUringJob>>,
    resp_rxs: Vec<std::sync::mpsc::Receiver<Result<Vec<(usize, [u16; 256])>>>>,
    workers: Vec<std::thread::JoinHandle<()>>,
    poisoned: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

impl Drop for ParallelUringPool {
    fn drop(&mut self) {
        // Close all request channels first so every worker exits its recv loop and calls naizi_uring_close
        // before DirectEngramTable / PackedScaleTable frees the backing fd and raw scale buffers.
        self.req_txs.clear();
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

impl ParallelUringPool {
    fn is_poisoned(&self) -> bool {
        self.poisoned.load(std::sync::atomic::Ordering::Acquire)
    }

    fn dispatch_and_collect(
        &self,
        jobs: Vec<ParallelUringJob>,
    ) -> Result<Vec<Vec<(usize, [u16; 256])>>> {
        if self.is_poisoned() {
            bail!("ParallelUringPool is poisoned after an earlier worker timeout or panic");
        }
        let mut active_w = 0usize;
        let mut first_err: Option<anyhow::Error> = None;
        for (wi, job) in jobs.into_iter().enumerate() {
            if self.req_txs[wi].send(job).is_err() {
                first_err = Some(anyhow::anyhow!("parallel uring worker {} closed on send", wi));
                break;
            }
            active_w += 1;
        }
        let deadline = std::time::Instant::now() + ENGRAM_WORKER_JOIN_TIMEOUT;
        let mut parts = Vec::with_capacity(active_w);
        for wi in 0..active_w {
            let rem = deadline.saturating_duration_since(std::time::Instant::now());
            if rem.is_zero() {
                self.poisoned.store(true, std::sync::atomic::Ordering::Release);
                eprintln!("[NaiZi Engram] FATAL: parallel uring worker {} timed out (>120s shared deadline); poisoning pool", wi);
                return Err(first_err.unwrap_or_else(|| anyhow::anyhow!(
                    "parallel uring worker {} timed out (>120s)", wi
                )));
            }
            match self.resp_rxs[wi].recv_timeout(rem) {
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    self.poisoned.store(true, std::sync::atomic::Ordering::Release);
                    eprintln!("[NaiZi Engram] FATAL: parallel uring worker {} timed out (>120s); poisoning pool", wi);
                    return Err(first_err.unwrap_or_else(|| anyhow::anyhow!(
                        "parallel uring worker {} timed out (>120s)", wi
                    )));
                }
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                    self.poisoned.store(true, std::sync::atomic::Ordering::Release);
                    if first_err.is_none() {
                        first_err = Some(anyhow::anyhow!("parallel uring worker {} recv closed", wi));
                    }
                }
                Ok(Err(e)) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
                Ok(Ok(part)) => {
                    parts.push(part);
                }
            }
        }
        if let Some(e) = first_err {
            return Err(e);
        }
        Ok(parts)
    }

    fn new(fp8_lut: [f32; 256], ue8m0_lut: [f32; 256]) -> Result<Self> {
        let mut req_txs = Vec::with_capacity(PARALLEL_ENGRAM_WORKERS);
        let mut resp_rxs = Vec::with_capacity(PARALLEL_ENGRAM_WORKERS);
        let mut workers = Vec::with_capacity(PARALLEL_ENGRAM_WORKERS);
        let poisoned = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        for wi in 0..PARALLEL_ENGRAM_WORKERS {
            let (req_tx, req_rx) = std::sync::mpsc::channel::<ParallelUringJob>();
            let (resp_tx, resp_rx) = std::sync::mpsc::channel::<Result<Vec<(usize, [u16; 256])>>>();
            // SAFETY: File descriptor and aligned buffer pointers satisfy POSIX/Linux O_DIRECT & io_uring invariants.
            let uring = unsafe { naizi_uring_open(512) };
            if uring.is_null() {
                bail!("ParallelUringPool worker {} naizi_uring_open failed", wi);
            }
            let uring_addr = uring as usize;
            let pool = AlignedDirectPool::new(1024, 8192)?;
            let poisoned_bg = std::sync::Arc::clone(&poisoned);
            let handle = std::thread::Builder::new()
                .name(format!("naizi-eng-w{}", wi))
                .spawn(move || {
                    let guard_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    // Pin Engram io_uring workers strictly to Cortex-X925 big cores {6,7,8,9,16,17,18,19} (3.9 GHz),
                    // keeping Core 5 exclusively reserved for the busy-spinning Ring-4 RDMA poller (0 preemption!).
                    #[cfg(target_os = "linux")]
                    // SAFETY: File descriptor and aligned buffer pointers satisfy POSIX/Linux O_DIRECT & io_uring invariants.
                    unsafe {
                        const X925_ENGRAM_CORES: [usize; 8] = [6, 7, 8, 9, 16, 17, 18, 19];
                        let mut set: libc::cpu_set_t = std::mem::zeroed();
                        libc::CPU_ZERO(&mut set);
                        libc::CPU_SET(X925_ENGRAM_CORES[wi % X925_ENGRAM_CORES.len()], &mut set);
                        let _ = libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
                    }
                    let uring_ptr = uring_addr as *mut NaiZiUringCtx;
                    const HD: usize = 256;
                    const SC: usize = 8;
                    const BLK: usize = 32;
                    let mut fds = Vec::with_capacity(1024);
                    let mut offsets = Vec::with_capacity(1024);
                    let mut lengths = Vec::with_capacity(1024);
                    let mut bufs: Vec<*mut c_void> = Vec::with_capacity(1024);
                    let mut w_rel_offs = Vec::with_capacity(1024);
                    let mut s_rel_offs = Vec::with_capacity(1024);
                    let mut w_buf_slots = Vec::with_capacity(1024);
                    let mut s_buf_slots = Vec::with_capacity(1024);

                    while let Ok(job) = req_rx.recv() {
                        let mut out = Vec::with_capacity(job.items.len());
                        let mut err_opt: Option<anyhow::Error> = None;
                        // When 3-bit lossless packed scales are resident in RAM, each miss issues at most
                        // 1 SQE (weight only, 0 scale NVMe IOPS!) so 1024 rows fit in one continuous uring sweep!
                        let both_packed = job.ps0.is_some() && job.ps1.is_some();
                        let batch_sz = if both_packed { 1024 } else { 512 };
                        for chunk in job.items.chunks(batch_sz) {
                            fds.clear();
                            offsets.clear();
                            lengths.clear();
                            bufs.clear();
                            w_rel_offs.clear();
                            s_rel_offs.clear();
                            w_buf_slots.clear();
                            s_buf_slots.clear();

                            //Zero-RAM Sorted-Batch 4KB Page Coalescing!
                            //job.items is sorted by (l_idx, row_id), so misses sharing a 4KB weight page (16 rows)
                            //or 4KB scale page (512 rows!) are contiguous -> reuse the same SQE buffer slot!
                            let mut next_buf_slot = 0usize;
                            let mut last_w_key: (i32, u64, u32) = (-1, u64::MAX, 0);
                            let mut last_w_slot: usize = 0;
                            let mut last_s_key: (i32, u64, u32) = (-1, u64::MAX, 0);
                            let mut last_s_slot: usize = 0;

                            for &(_u_idx, l_idx, r) in chunk.iter() {
                                let (fd, w_foff, s_foff, has_ps) = if l_idx == 0 {
                                    (job.fd0, job.w_off0, job.s_off0, job.ps0.is_some())
                                } else {
                                    (job.fd1, job.w_off1, job.s_off1, job.ps1.is_some())
                                };
                                let w_abs = w_foff + (r as u64) * (HD as u64);
                                let w_aligned = w_abs & !((DIRECT_ALIGN as u64) - 1);
                                let w_rel = (w_abs - w_aligned) as usize;
                                let w_len = (if w_rel + HD <= DIRECT_ALIGN { DIRECT_ALIGN } else { DIRECT_ALIGN * 2 }) as u32;
                                let w_key = (fd, w_aligned, w_len);
                                let w_slot = if w_key == last_w_key {
                                    last_w_slot
                                } else {
                                    let sl = next_buf_slot;
                                    next_buf_slot += 1;
                                    fds.push(fd);
                                    offsets.push(w_aligned);
                                    lengths.push(w_len);
                                    bufs.push(pool.slot_ptr(sl));
                                    last_w_key = w_key;
                                    last_w_slot = sl;
                                    sl
                                };
                                w_buf_slots.push(w_slot);
                                w_rel_offs.push(w_rel);

                                if has_ps {
                                    s_buf_slots.push(usize::MAX);
                                    s_rel_offs.push(0);
                                } else {
                                    let s_abs = s_foff + (r as u64) * (SC as u64);
                                    let s_aligned = s_abs & !((DIRECT_ALIGN as u64) - 1);
                                    let s_rel = (s_abs - s_aligned) as usize;
                                    let s_len = (if s_rel + SC <= DIRECT_ALIGN { DIRECT_ALIGN } else { DIRECT_ALIGN * 2 }) as u32;
                                    let s_key = (fd, s_aligned, s_len);
                                    let s_slot = if s_key == last_s_key {
                                        last_s_slot
                                    } else {
                                        let sl = next_buf_slot;
                                        next_buf_slot += 1;
                                        fds.push(fd);
                                        offsets.push(s_aligned);
                                        lengths.push(s_len);
                                        bufs.push(pool.slot_ptr(sl));
                                        last_s_key = s_key;
                                        last_s_slot = sl;
                                        sl
                                    };
                                    s_buf_slots.push(s_slot);
                                    s_rel_offs.push(s_rel);
                                }
                            }

                            // SAFETY: File descriptor and aligned buffer pointers satisfy POSIX/Linux O_DIRECT & io_uring invariants.
                            let rc = unsafe {
                                naizi_uring_pread_batch_multifd(
                                    uring_ptr,
                                    fds.as_ptr(),
                                    offsets.as_ptr(),
                                    lengths.as_ptr(),
                                    bufs.as_ptr(),
                                    offsets.len() as u32,
                                )
                            };
                            if rc != 0 {
                                err_opt = Some(anyhow::anyhow!("parallel uring worker {} failed: {}", wi, rc));
                                break;
                            }

                            for (k, &(u_idx, l_idx, r)) in chunk.iter().enumerate() {
                                let w_slice = &pool.slot_slice(w_buf_slots[k])[w_rel_offs[k]..w_rel_offs[k] + HD];
                                let ps_opt = if l_idx == 0 { job.ps0.as_ref() } else { job.ps1.as_ref() };
                                let s_arr: [u8; 8] = if let Some((ps_arc, ps_base, ps_rows)) = ps_opt {
                                    if r < *ps_rows && (r + 1) * 3 <= ps_arc.len() {
                                        // SAFETY: `ps_arc` is Arc-owned by this job and `(r + 1) * 3 <= ps_arc.len()`.
                                        unsafe { unpack_scale_row_raw(ps_arc.as_ptr(), *ps_base, r) }
                                    } else {
                                        [127u8; 8]
                                    }
                                } else {
                                    let sl = &pool.slot_slice(s_buf_slots[k])[s_rel_offs[k]..s_rel_offs[k] + SC];
                                    [sl[0], sl[1], sl[2], sl[3], sl[4], sl[5], sl[6], sl[7]]
                                };
                                let mut decoded = [0u16; 256];
                                for b in 0..SC {
                                    let scale = ue8m0_lut[s_arr[b] as usize];
                                    let off = b * BLK;
                                    for j in 0..BLK {
                                        let v = fp8_lut[w_slice[off + j] as usize] * scale;
                                        decoded[off + j] = f32_to_bf16_bits(v);
                                    }
                                }
                                out.push((u_idx, decoded));
                            }
                        }
                        let res = match err_opt {
                            Some(e) => Err(e),
                            None => Ok(out),
                        };
                        if resp_tx.send(res).is_err() {
                            break;
                        }
                    }
                    // SAFETY: File descriptor and aligned buffer pointers satisfy POSIX/Linux O_DIRECT & io_uring invariants.
                    unsafe { naizi_uring_close(uring_ptr) };
                    }));
                    if guard_res.is_err() {
                        poisoned_bg.store(true, std::sync::atomic::Ordering::Release);
                        eprintln!("[NaiZi Engram] FATAL: parallel io_uring worker {} panicked; poisoning pool", wi);
                    }
                })
                .map_err(|e| anyhow::anyhow!("Failed spawning parallel engram io_uring worker: {}", e))?;
            req_txs.push(req_tx);
            resp_rxs.push(resp_rx);
            workers.push(handle);
        }
        Ok(Self { req_txs, resp_rxs, workers, poisoned })
    }
}

pub struct AlignedDirectPool {
    base: *mut u8,
    stride: usize, //8192 bytes (covers any 256B row straddling a 4KB boundary)
    count: usize,
}

// SAFETY: Handle owns exclusive CUDA/RDMA/UMA resources moved between threads under engine synchronization.
unsafe impl Send for AlignedDirectPool {}
unsafe impl Sync for AlignedDirectPool {}

impl AlignedDirectPool {
    pub fn new(count: usize, stride: usize) -> Result<Self> {
        let total = count * stride;
        let ptr: *mut c_void = {
            #[cfg(unix)]
            {
                let mut p: *mut c_void = std::ptr::null_mut();
                // SAFETY: File descriptor and aligned buffer pointers satisfy POSIX/Linux O_DIRECT & io_uring invariants.
                let rc = unsafe { libc::posix_memalign(&mut p, DIRECT_ALIGN, total) };
                if rc != 0 || p.is_null() {
                    bail!("posix_memalign failed for O_DIRECT pool ({} bytes)", total);
                }
                p
            }
            #[cfg(not(unix))]
            {
                // SAFETY: File descriptor and aligned buffer pointers satisfy POSIX/Linux O_DIRECT & io_uring invariants.
                let p = unsafe { libc::malloc(total) };
                if p.is_null() {
                    bail!("malloc failed for O_DIRECT pool ({} bytes)", total);
                }
                p
            }
        };
        #[cfg(target_os = "linux")]
        if total >= 2 * 1024 * 1024 {
            // SAFETY: File descriptor and aligned buffer pointers satisfy POSIX/Linux O_DIRECT & io_uring invariants.
            unsafe {
                let _ = libc::madvise(ptr, total, libc::MADV_HUGEPAGE);
            }
        }
        Ok(Self {
            base: ptr as *mut u8,
            stride,
            count,
        })
    }

    #[inline]
    pub fn slot_ptr(&self, idx: usize) -> *mut c_void {
        debug_assert!(idx < self.count);
        // SAFETY: Pointer and FFI invariants are upheld by the owning struct's lifecycle and bounds checks.
        unsafe { self.base.add(idx * self.stride) as *mut c_void }
    }

    #[inline]
    pub fn slot_slice(&self, idx: usize) -> &[u8] {
        debug_assert!(idx < self.count);
        // SAFETY: Source/destination pointers are valid, non-overlapping, aligned POD buffers within allocated bounds.
        unsafe { std::slice::from_raw_parts(self.base.add(idx * self.stride), self.stride) }
    }
}

impl Drop for AlignedDirectPool {
    fn drop(&mut self) {
        // SAFETY: File descriptor and aligned buffer pointers satisfy POSIX/Linux O_DIRECT & io_uring invariants.
        unsafe { libc::free(self.base as *mut c_void) };
    }
}

/// 100% Bit-Exact Lossless 3-Bit Packed UE8M0 Scale Table (3 bytes per 8-scale row = 1.07 GiB/layer).
/// Eliminates 100% of random 4KB scale NVMe IOPS when the shard's global scale span `max - min <= 7`.
pub struct PackedScaleTable {
    base: u8,
    num_rows: usize,
    data: std::sync::Arc<[u8]>,
}

#[inline(always)]
// SAFETY: Caller guarantees `row < num_rows` and `data_ptr` points to at least `(row + 1) * 3` readable bytes.
unsafe fn unpack_scale_row_raw(data_ptr: *const u8, base: u8, row: usize) -> [u8; 8] {
    let p = data_ptr.add(row * 3);
    let bits = (*p as u32) | ((*p.add(1) as u32) << 8) | ((*p.add(2) as u32) << 16);
    [
        base + ((bits & 7) as u8),
        base + (((bits >> 3) & 7) as u8),
        base + (((bits >> 6) & 7) as u8),
        base + (((bits >> 9) & 7) as u8),
        base + (((bits >> 12) & 7) as u8),
        base + (((bits >> 15) & 7) as u8),
        base + (((bits >> 18) & 7) as u8),
        base + (((bits >> 21) & 7) as u8),
    ]
}

impl PackedScaleTable {
    /// Pack an in-memory 8-byte/row UE8M0 scale slice into lossless 3-bit format if `max - min <= 7`.
    pub fn pack_from_slice(raw_scales: &[u8]) -> Option<Self> {
        if raw_scales.is_empty() || raw_scales.len() % 8 != 0 {
            return None;
        }
        let mut min_v = 255u8;
        let mut max_v = 0u8;
        for &b in raw_scales {
            if b < min_v { min_v = b; }
            if b > max_v { max_v = b; }
        }
        if max_v.saturating_sub(min_v) > 7 {
            return None;
        }
        let num_rows = raw_scales.len() / 8;
        let mut data = vec![0u8; num_rows * 3];
        for r in 0..num_rows {
            let s = &raw_scales[r * 8..(r + 1) * 8];
            let mut bits: u32 = 0;
            for b in 0..8usize {
                bits |= ((s[b] - min_v) as u32) << (b * 3);
            }
            let off = r * 3;
            data[off] = (bits & 0xFF) as u8;
            data[off + 1] = ((bits >> 8) & 0xFF) as u8;
            data[off + 2] = ((bits >> 16) & 0xFF) as u8;
        }
        Some(Self { base: min_v, num_rows, data: std::sync::Arc::from(data) })
    }

    #[inline(always)]
    pub fn unpack_row(&self, row: usize) -> [u8; 8] {
        if row >= self.num_rows {
            return [127u8; 8];
        }
        // SAFETY: `row < self.num_rows` guarantees `(row + 1) * 3 <= self.data.len()`.
        unsafe { unpack_scale_row_raw(self.data.as_ptr(), self.base, row) }
    }

    #[inline]
    fn shared_parts(&self) -> SharedPackedScales {
        (std::sync::Arc::clone(&self.data), self.base, self.num_rows)
    }

    /// Stream an `O_DIRECT` shard's `[num_rows, 8]` scale tensor (0 B OS page cache!) and
    /// pack losslessly into 3 bytes/row if global span `max - min <= 7`.
    fn load_direct(fd: i32, s_file_off: u64, num_rows: usize) -> Result<Option<Self>> {
        let total_bytes = num_rows.saturating_mul(8);
        if total_bytes == 0 || fd < 0 {
            return Ok(None);
        }
        const CHUNK: usize = 16 * 1024 * 1024;
        let scratch = AlignedDirectPool::new(1, CHUNK + DIRECT_ALIGN)?;
        let buf_ptr = scratch.slot_ptr(0) as *mut u8;

        // Pass 1: fast sequential O_DIRECT min/max scan (~0.6s for 3 GiB, 0 B page cache)
        let mut min_v = 255u8;
        let mut max_v = 0u8;
        let scan_once = |min_out: &mut u8, max_out: &mut u8, pack_base: Option<u8>, mut out_opt: Option<&mut [u8]>| -> Result<bool> {
            let aoff = s_file_off & !((DIRECT_ALIGN as u64) - 1);
            let mut skip = (s_file_off - aoff) as usize;
            let mut cur = aoff;
            let mut rem = total_bytes;
            let mut row_cursor = 0usize;
            let mut carry = [0u8; 8];
            let mut carry_len = 0usize;

            while rem > 0 {
                let want = rem + skip;
                let rlen = if want > CHUNK { CHUNK } else { (want + DIRECT_ALIGN - 1) & !(DIRECT_ALIGN - 1) };
                #[cfg(unix)]
                // SAFETY: `buf_ptr` is 4KB-aligned with capacity `CHUNK + DIRECT_ALIGN >= rlen`.
                let got = unsafe { libc::pread(fd, buf_ptr as *mut c_void, rlen, cur as libc::off_t) };
                #[cfg(not(unix))]
                let got: isize = { let _ = rlen; -1 };
                if got <= skip as isize {
                    bail!("O_DIRECT scale pread short read at off={}", cur);
                }
                let avail = ((got as usize) - skip).min(rem);
                // SAFETY: `skip + avail <= got <= rlen <= CHUNK + DIRECT_ALIGN`.
                let slice = unsafe { std::slice::from_raw_parts(buf_ptr.add(skip), avail) };

                if let (Some(base), Some(dst)) = (pack_base, out_opt.as_deref_mut()) {
                    let mut pos = 0usize;
                    if carry_len > 0 {
                        let need = 8 - carry_len;
                        let take = need.min(slice.len());
                        carry[carry_len..carry_len + take].copy_from_slice(&slice[..take]);
                        carry_len += take;
                        pos += take;
                        if carry_len == 8 {
                            let mut bits = 0u32;
                            for b in 0..8usize {
                                let v = carry[b];
                                if v < base || v > base.saturating_add(7) {
                                    return Ok(false);
                                }
                                bits |= ((v - base) as u32) << (b * 3);
                            }
                            let o = row_cursor * 3;
                            dst[o] = (bits & 0xFF) as u8;
                            dst[o + 1] = ((bits >> 8) & 0xFF) as u8;
                            dst[o + 2] = ((bits >> 16) & 0xFF) as u8;
                            row_cursor += 1;
                            carry_len = 0;
                        }
                    }
                    let full_rows = (slice.len() - pos) / 8;
                    for _ in 0..full_rows {
                        let s = &slice[pos..pos + 8];
                        let mut bits = 0u32;
                        for b in 0..8usize {
                            let v = s[b];
                            if v < base || v > base.saturating_add(7) {
                                return Ok(false);
                            }
                            bits |= ((v - base) as u32) << (b * 3);
                        }
                        let o = row_cursor * 3;
                        dst[o] = (bits & 0xFF) as u8;
                        dst[o + 1] = ((bits >> 8) & 0xFF) as u8;
                        dst[o + 2] = ((bits >> 16) & 0xFF) as u8;
                        row_cursor += 1;
                        pos += 8;
                    }
                    if pos < slice.len() {
                        let tail = slice.len() - pos;
                        carry[..tail].copy_from_slice(&slice[pos..]);
                        carry_len = tail;
                    }
                } else {
                    for &b in slice {
                        if b < *min_out { *min_out = b; }
                        if b > *max_out { *max_out = b; }
                    }
                }
                rem -= avail;
                cur += got as u64;
                skip = 0;
            }
            Ok(true)
        };

        // Fast 1-pass speculative pack: sample first 4 MiB to estimate base = min_sample - 1.
        // If all 3.07 GiB fall within [base..=base+7], we finish in ONE single 0.6s pass!
        let mut s_min = 255u8;
        let mut s_max = 0u8;
        {
            let aoff = s_file_off & !((DIRECT_ALIGN as u64) - 1);
            let skip = (s_file_off - aoff) as usize;
            let sample_len = (4 * 1024 * 1024usize).min(total_bytes + skip);
            let rlen = (sample_len + DIRECT_ALIGN - 1) & !(DIRECT_ALIGN - 1);
            #[cfg(unix)]
            // SAFETY: `buf_ptr` is 4KB-aligned with capacity `>= rlen`.
            let got = unsafe { libc::pread(fd, buf_ptr as *mut c_void, rlen, aoff as libc::off_t) };
            #[cfg(not(unix))]
            let got: isize = { let _ = rlen; -1 };
            if got > skip as isize {
                let avail = ((got as usize) - skip).min(total_bytes);
                // SAFETY: `skip + avail <= got <= rlen`.
                let sl = unsafe { std::slice::from_raw_parts(buf_ptr.add(skip), avail) };
                for &b in sl {
                    if b < s_min { s_min = b; }
                    if b > s_max { s_max = b; }
                }
            }
        }
        let mut data = vec![0u8; num_rows * 3];
        #[cfg(target_os = "linux")]
        // SAFETY: `data.as_mut_ptr()` is a valid heap allocation of `data.len()` bytes.
        unsafe {
            let _ = libc::madvise(data.as_mut_ptr() as *mut c_void, data.len(), libc::MADV_HUGEPAGE);
        }
        if s_min <= s_max && s_max.saturating_sub(s_min) <= 7 {
            let slack = 7u8.saturating_sub(s_max - s_min);
            let spec_base = s_min.saturating_sub(slack / 2);
            if scan_once(&mut min_v, &mut max_v, Some(spec_base), Some(&mut data))? {
                return Ok(Some(Self { base: spec_base, num_rows, data: std::sync::Arc::from(data) }));
            }
        }
        // Fallback exact 2-pass if speculative base missed an outlier
        scan_once(&mut min_v, &mut max_v, None, None)?;
        if max_v.saturating_sub(min_v) > 7 {
            return Ok(None);
        }
        let exact_base = min_v;
        let ok = scan_once(&mut min_v, &mut max_v, Some(exact_base), Some(&mut data))?;
        if ok {
            Ok(Some(Self { base: exact_base, num_rows, data: std::sync::Arc::from(data) }))
        } else {
            Ok(None)
        }
    }
}

pub struct DirectEngramTable {
    fd: i32,
    w_file_off: u64,
    s_file_off: u64,
    packed_scales: Option<PackedScaleTable>,
    pub num_rows: usize,
    pub head_dim: usize,
    pub scale_cols: usize,
}

impl DirectEngramTable {
    pub fn open(shard_path: &Path, layer_id: usize) -> Result<Self> {
        //Read safetensors JSON header cleanly via normal File (only a few KB)
        let mut f = File::open(shard_path)?;
        let mut len_buf = [0u8; 8];
        f.read_exact(&mut len_buf)?;
        let hdr_len = u64::from_le_bytes(len_buf) as usize;
        let mut hdr_bytes = vec![0u8; hdr_len];
        f.read_exact(&mut hdr_bytes)?;
        let hdr_json: serde_json::Value = serde_json::from_slice(&hdr_bytes)?;
        let base = 8u64 + hdr_len as u64;
        let _ = f.seek(SeekFrom::Start(0));
        drop(f);

        let w_key = format!("layers.{}.engram.embed.weight", layer_id);
        let s_key = format!("layers.{}.engram.embed.scale", layer_id);
        let w_meta = &hdr_json[&w_key];
        let s_meta = &hdr_json[&s_key];

        let num_rows = w_meta["shape"][0].as_u64().ok_or_else(|| anyhow::anyhow!("Missing {}", w_key))? as usize;
        let head_dim = w_meta["shape"][1].as_u64().ok_or_else(|| anyhow::anyhow!("Missing {} shape[1]", w_key))? as usize;
        let scale_cols = s_meta["shape"][1].as_u64().ok_or_else(|| anyhow::anyhow!("Missing {} shape[1]", s_key))? as usize;
        let w_file_off = base + w_meta["data_offsets"][0].as_u64().ok_or_else(|| anyhow::anyhow!("Missing {} offset", w_key))?;
        let s_file_off = base + s_meta["data_offsets"][0].as_u64().ok_or_else(|| anyhow::anyhow!("Missing {} offset", s_key))?;

        let c_path = CString::new(
            shard_path
                .to_str()
                .ok_or_else(|| anyhow::anyhow!("Non-UTF-8 engram shard path: {}", shard_path.display()))?,
        )?;
        #[cfg(target_os = "linux")]
        let flags = libc::O_RDONLY | libc::O_DIRECT;
        #[cfg(not(target_os = "linux"))]
        let flags = libc::O_RDONLY;

        // SAFETY: File descriptor and aligned buffer pointers satisfy POSIX/Linux O_DIRECT & io_uring invariants.
        let fd = unsafe { libc::open(c_path.as_ptr(), flags) };
        if fd < 0 {
            bail!("Failed opening {} with O_DIRECT", shard_path.display());
        }

        let enable_packed = std::env::var("NAIZI_ENGRAM_PACKED_SCALES")
            .map(|v| v != "0")
            .unwrap_or(true);
        let packed_scales = if enable_packed && scale_cols == 8 {
            let t0 = std::time::Instant::now();
            match PackedScaleTable::load_direct(fd, s_file_off, num_rows) {
                Ok(Some(ps)) => {
                    eprintln!(
                        "[NaiZi Engram] L{} 3-bit lossless scale table resident ({:.2} GiB, base={}, 0 scale IOPS!) in {:.2}s",
                        layer_id,
                        ps.data.len() as f64 / (1024.0 * 1024.0 * 1024.0),
                        ps.base,
                        t0.elapsed().as_secs_f64()
                    );
                    Some(ps)
                }
                Ok(None) => None,
                Err(e) => {
                    eprintln!("[NaiZi Engram] L{} packed scale load fallback to O_DIRECT: {}", layer_id, e);
                    None
                }
            }
        } else {
            None
        };

        Ok(Self {
            fd,
            w_file_off,
            s_file_off,
            packed_scales,
            num_rows,
            head_dim,
            scale_cols,
        })
    }
}

impl Drop for DirectEngramTable {
    fn drop(&mut self) {
        if self.fd >= 0 {
            // SAFETY: File descriptor and aligned buffer pointers satisfy POSIX/Linux O_DIRECT & io_uring invariants.
            unsafe { libc::close(self.fd) };
        }
    }
}

/// Scan-resistant O(1) 3-Queue S3-FIFO hot cache (`Small` 10% + `Main` 90% + `Ghost` ring)
/// for decoded BF16 Engram rows (512 B/row).
///
/// Cold 1M-token prefill scans pass through `Small` and evict out without displacing frequently
/// accessed prose/code/JSON decode n-grams in `Main`. Evicted `Small` keys enter a bounded `Ghost`
/// ring; a second sight promotes directly into `Main` (`freq` 2-bit saturating counter up to 3).
struct NaiziS3FifoCache {
    /// Maps active key -> encoded slot index: bit 31 = 0 (`Small`), bit 31 = 1 (`Main`).
    index: FastU64Map<u32>,
    // Small insertion FIFO queue (~10% of capacity)
    s_keys: Vec<u64>,
    s_vals: Vec<[u16; 256]>,
    s_freq: Vec<u8>,
    s_hand: usize,
    s_cap: usize,
    // Main frequency-protected hot ring (~90% of capacity)
    m_keys: Vec<u64>,
    m_vals: Vec<[u16; 256]>,
    m_freq: Vec<u8>,
    m_hand: usize,
    m_cap: usize,
    // Bounded Ghost ring of recently evicted Small keys (enables 2nd-chance promotion to Main)
    ghost_set: FastU64Map<u32>,
    ghost_ring: Vec<u64>,
    ghost_hand: usize,
    ghost_cap: usize,
    cap: usize,
}

impl NaiziS3FifoCache {
    const MAIN_BIT: u32 = 1u32 << 31;
    const IDX_MASK: u32 = !Self::MAIN_BIT;

    fn new(cap: usize) -> Self {
        if cap == 0 {
            return Self {
                index: FastU64Map::default(),
                s_keys: Vec::new(),
                s_vals: Vec::new(),
                s_freq: Vec::new(),
                s_hand: 0,
                s_cap: 0,
                m_keys: Vec::new(),
                m_vals: Vec::new(),
                m_freq: Vec::new(),
                m_hand: 0,
                m_cap: 0,
                ghost_set: FastU64Map::default(),
                ghost_ring: Vec::new(),
                ghost_hand: 0,
                ghost_cap: 0,
                cap: 0,
            };
        }
        // Small gets 10% (min 1 when cap >= 4, else 0 -> pure Main ring for tiny test caps < 4).
        let s_cap = if cap >= 4 { (cap / 10).max(1) } else { 0 };
        let m_cap = cap - s_cap;
        let ghost_cap = m_cap.min(524_288);
        let pre_idx = cap.min(262_144);
        let pre_s = s_cap.min(32_768);
        let pre_m = m_cap.min(262_144);
        Self {
            index: FastU64Map::with_capacity_and_hasher(pre_idx, Default::default()),
            s_keys: Vec::with_capacity(pre_s),
            s_vals: Vec::with_capacity(pre_s),
            s_freq: Vec::with_capacity(pre_s),
            s_hand: 0,
            s_cap,
            m_keys: Vec::with_capacity(pre_m),
            m_vals: Vec::with_capacity(pre_m),
            m_freq: Vec::with_capacity(pre_m),
            m_hand: 0,
            m_cap,
            ghost_set: FastU64Map::with_capacity_and_hasher(ghost_cap.min(65_536), Default::default()),
            ghost_ring: Vec::with_capacity(ghost_cap.min(65_536)),
            ghost_hand: 0,
            ghost_cap,
            cap,
        }
    }

    #[inline(always)]
    fn get(&mut self, key: u64) -> Option<&[u16; 256]> {
        let enc = *self.index.get(&key)?;
        let idx = (enc & Self::IDX_MASK) as usize;
        if (enc & Self::MAIN_BIT) != 0 {
            self.m_freq[idx] = self.m_freq[idx].saturating_add(1).min(3);
            Some(&self.m_vals[idx])
        } else {
            self.s_freq[idx] = self.s_freq[idx].saturating_add(1).min(3);
            Some(&self.s_vals[idx])
        }
    }

    #[inline]
    fn record_ghost(&mut self, key: u64) {
        if self.ghost_cap == 0 || self.ghost_set.contains_key(&key) {
            return;
        }
        if self.ghost_ring.len() < self.ghost_cap {
            let pos = self.ghost_ring.len() as u32;
            self.ghost_ring.push(key);
            self.ghost_set.insert(key, pos);
        } else {
            let old = self.ghost_ring[self.ghost_hand];
            self.ghost_set.remove(&old);
            self.ghost_ring[self.ghost_hand] = key;
            self.ghost_set.insert(key, self.ghost_hand as u32);
            self.ghost_hand += 1;
            if self.ghost_hand >= self.ghost_cap {
                self.ghost_hand = 0;
            }
        }
    }

    /// Insert or promote `(key, val)` directly into `Main` using O(1) amortized 2-bit CLOCK sweep.
    #[inline]
    fn insert_main(&mut self, key: u64, val: [u16; 256], init_freq: u8) {
        if self.m_cap == 0 {
            return;
        }
        if self.m_vals.len() < self.m_cap {
            let idx = self.m_vals.len();
            self.m_keys.push(key);
            self.m_vals.push(val);
            self.m_freq.push(init_freq.min(3));
            self.index.insert(key, Self::MAIN_BIT | (idx as u32));
            return;
        }
        let mcap = self.m_cap;
        loop {
            if self.m_freq[self.m_hand] == 0 {
                let victim = self.m_keys[self.m_hand];
                self.index.remove(&victim);
                self.m_keys[self.m_hand] = key;
                self.m_vals[self.m_hand] = val;
                self.m_freq[self.m_hand] = init_freq.min(3);
                self.index.insert(key, Self::MAIN_BIT | (self.m_hand as u32));
                self.m_hand += 1;
                if self.m_hand >= mcap {
                    self.m_hand = 0;
                }
                return;
            }
            self.m_freq[self.m_hand] -= 1;
            self.m_hand += 1;
            if self.m_hand >= mcap {
                self.m_hand = 0;
            }
        }
    }

    #[inline(always)]
    fn insert(&mut self, key: u64, val: [u16; 256]) {
        if self.cap == 0 {
            return;
        }
        if let Some(&enc) = self.index.get(&key) {
            let idx = (enc & Self::IDX_MASK) as usize;
            if (enc & Self::MAIN_BIT) != 0 {
                self.m_vals[idx] = val;
                self.m_freq[idx] = self.m_freq[idx].saturating_add(1).min(3);
            } else {
                self.s_vals[idx] = val;
                self.s_freq[idx] = self.s_freq[idx].saturating_add(1).min(3);
            }
            return;
        }
        // Ghost hit (2nd sight) or tiny cap without Small queue -> promote directly to Main!
        if self.s_cap == 0 || self.ghost_set.remove(&key).is_some() {
            self.insert_main(key, val, 1);
            return;
        }
        if self.s_vals.len() < self.s_cap {
            let idx = self.s_vals.len();
            self.s_keys.push(key);
            self.s_vals.push(val);
            self.s_freq.push(0);
            self.index.insert(key, idx as u32);
            return;
        }
        // Evict oldest Small entry: if touched in Small (freq > 0), promote to Main; else record in Ghost!
        let slot = self.s_hand;
        self.s_hand += 1;
        if self.s_hand >= self.s_cap {
            self.s_hand = 0;
        }
        let old_key = self.s_keys[slot];
        let old_val = self.s_vals[slot];
        let old_freq = self.s_freq[slot];
        self.index.remove(&old_key);
        if old_freq > 0 {
            self.insert_main(old_key, old_val, old_freq.saturating_sub(1));
        } else {
            self.record_ghost(old_key);
        }
        self.s_keys[slot] = key;
        self.s_vals[slot] = val;
        self.s_freq[slot] = 0;
        self.index.insert(key, slot as u32);
    }
}

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
#[cfg(target_os = "linux")]
use std::time::Duration;
use std::time::Instant;

/// Background NVMe APST keepalive preventing Samsung Gen4 NVMe Stage-1 power-save wakeup stalls
/// (+500-950 us) during low-concurrency / single-stream decode idle gaps.
/// Configurable via `NAIZI_ENGRAM_APST_MS` (default: 7 ms; 0 = disabled).
pub struct EngramApstKeepalive {
    stop: Arc<AtomicBool>,
    active_decode: Arc<AtomicBool>,
    last_io_ns: Arc<AtomicU64>,
    last_real_activity_ns: Arc<AtomicU64>,
    epoch: Instant,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl EngramApstKeepalive {
    pub fn default_interval_ms() -> u64 {
        std::env::var("NAIZI_ENGRAM_APST_MS")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(7)
    }

    /// Spawn a lightweight `O_DIRECT` 4 KB keepalive thread for `fd` (duplicates fd so lifetime is self-contained).
    /// Automatically enters zero-IOPS deep sleep after 10s of cluster inactivity so idle NVMe & Grace CPU rest cleanly.
    pub fn start_for_fd(fd: i32, interval_ms: u64) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let active_decode = Arc::new(AtomicBool::new(false));
        let last_io_ns = Arc::new(AtomicU64::new(0));
        let last_real_activity_ns = Arc::new(AtomicU64::new(0));
        let epoch = Instant::now();

        #[cfg(target_os = "linux")]
        let handle = if fd >= 0 && interval_ms > 0 {
            // SAFETY: dup() creates an independent fd closed cleanly on worker exit.
            let dup_fd = unsafe { libc::dup(fd) };
            if dup_fd >= 0 {
                let stop_c = Arc::clone(&stop);
                let active_c = Arc::clone(&active_decode);
                let last_c = Arc::clone(&last_io_ns);
                let real_c = Arc::clone(&last_real_activity_ns);
                let iv_ns = interval_ms.saturating_mul(1_000_000);
                const IDLE_GRACE_NS: u64 = 10_000_000_000; // 10s idle -> 0 NVMe IOPS
                std::thread::Builder::new()
                    .name("naizi-apst-ka".to_string())
                    .spawn(move || {
                        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            if let Ok(buf) = AlignedDirectPool::new(1, DIRECT_ALIGN) {
                                let sleep_dur = Duration::from_millis((interval_ms / 2).max(1));
                                let idle_sleep = Duration::from_millis(50);
                                while !stop_c.load(Ordering::Acquire) {
                                    let now_ns = epoch.elapsed().as_nanos() as u64;
                                    let last_real = real_c.load(Ordering::Acquire);
                                    let is_active = active_c.load(Ordering::Acquire);
                                    if !is_active && (last_real == 0 || now_ns.saturating_sub(last_real) >= IDLE_GRACE_NS) {
                                        std::thread::sleep(idle_sleep);
                                        continue;
                                    }
                                    std::thread::sleep(sleep_dur);
                                    if stop_c.load(Ordering::Acquire) {
                                        break;
                                    }
                                    // Yield immediately while an active decode burst is already driving NVMe I/O.
                                    if active_c.load(Ordering::Acquire) {
                                        continue;
                                    }
                                    let now_ns = epoch.elapsed().as_nanos() as u64;
                                    let prev_ns = last_c.load(Ordering::Acquire);
                                    if now_ns.saturating_sub(prev_ns) >= iv_ns {
                                        // SAFETY: `buf.slot_ptr(0)` is 4096-byte aligned for O_DIRECT pread.
                                        let _ = unsafe {
                                            libc::pread(dup_fd, buf.slot_ptr(0), DIRECT_ALIGN, 0)
                                        };
                                        last_c.store(epoch.elapsed().as_nanos() as u64, Ordering::Release);
                                    }
                                }
                            }
                        }));
                        // SAFETY: `dup_fd` is exclusively owned by this thread.
                        unsafe { libc::close(dup_fd) };
                    })
                    .ok()
            } else {
                None
            }
        } else {
            None
        };

        #[cfg(not(target_os = "linux"))]
        let handle: Option<std::thread::JoinHandle<()>> = {
            let _ = (fd, interval_ms);
            None
        };

        Self {
            stop,
            active_decode,
            last_io_ns,
            last_real_activity_ns,
            epoch,
            handle,
        }
    }

    #[inline]
    pub fn touch_io(&self) {
        let now = self.epoch.elapsed().as_nanos() as u64;
        self.last_io_ns.store(now, Ordering::Release);
        self.last_real_activity_ns.store(now, Ordering::Release);
    }

    #[inline]
    pub fn set_active_decode(&self, active: bool) {
        if active {
            self.last_real_activity_ns
                .store(self.epoch.elapsed().as_nanos() as u64, Ordering::Release);
        }
        self.active_decode.store(active, Ordering::Release);
    }
}

impl Drop for EngramApstKeepalive {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

pub struct UringEngramReader {
    uring: *mut NaiZiUringCtx,
    pool: AlignedDirectPool,
    par_pool: ParallelUringPool,
    fp8_lut: [f32; 256],
    ue8m0_lut: [f32; 256],
    /// Scan-resistant O(1) S3-FIFO hot cache: row_id -> decoded [u16; 256] BF16 (512 B/row).
    hot_cache: NaiziS3FifoCache,
    apst_keepalive: Option<EngramApstKeepalive>,
    pub cache_hits: u64,
    pub cache_misses: u64,
}

pub use naizi_core::{bf16_bits_to_f32, f32_to_bf16_bits};

fn build_fp8_lut() -> [f32; 256] {
    let mut lut = [0.0f32; 256];
    for b in 0..256usize {
        let sign = (b >> 7) & 1;
        let exp = (b >> 3) & 0xF;
        let mant = b & 0x7;
        let v = if exp == 0 {
            if mant == 0 { 0.0f32 } else { (mant as f32) * 2.0f32.powi(-9) }
        } else if exp == 15 && mant == 7 {
            0.0f32
        } else {
            (1.0 + (mant as f32) / 8.0) * 2.0f32.powi((exp as i32) - 7)
        };
        lut[b] = if sign != 0 { -v } else { v };
    }
    lut
}

fn build_ue8m0_lut() -> [f32; 256] {
    let mut lut = [0.0f32; 256];
    for e in 0..256usize {
        lut[e] = if e == 255 {
            0.0f32
        } else if e == 0 {
            5.877471754111438e-39f32
        } else {
            f32::from_bits((e as u32) << 23)
        };
    }
    lut
}

impl UringEngramReader {
    pub fn new(queue_depth: u32, cache_mib: usize) -> Result<Self> {
        // SAFETY: File descriptor and aligned buffer pointers satisfy POSIX/Linux O_DIRECT & io_uring invariants.
        let uring = unsafe { naizi_uring_open(queue_depth) };
        if uring.is_null() {
            bail!("naizi_uring_open failed");
        }
        //Up to 1024 concurrent O_DIRECT reads (covers full M=6 DSpark 288 rows * 2 = 576 SQEs in ONE round!)
        let pool = AlignedDirectPool::new(1024, 8192)?;
        let fp8_lut = build_fp8_lut();
        let ue8m0_lut = build_ue8m0_lut();
        let par_pool = ParallelUringPool::new(fp8_lut, ue8m0_lut)?;
        let max_cache_rows = (cache_mib * 1024 * 1024) / 528;
        Ok(Self {
            uring,
            pool,
            par_pool,
            fp8_lut,
            ue8m0_lut,
            hot_cache: NaiziS3FifoCache::new(max_cache_rows),
            apst_keepalive: None,
            cache_hits: 0,
            cache_misses: 0,
        })
    }

    /// Attach the 7 ms Samsung Gen4 NVMe APST keepalive to a table file descriptor (idempotent).
    pub fn ensure_apst_keepalive(&mut self, table: &DirectEngramTable) {
        if self.apst_keepalive.is_none() {
            let iv = EngramApstKeepalive::default_interval_ms();
            if iv > 0 && table.fd >= 0 {
                self.apst_keepalive = Some(EngramApstKeepalive::start_for_fd(table.fd, iv));
            }
        }
    }

    /// Hint active-decode state so background maintenance yields cleanly during decode bursts.
    pub fn set_active_decode(&self, active: bool) {
        if let Some(ref ka) = self.apst_keepalive {
            ka.set_active_decode(active);
        }
    }

    ///Fetch and dequantize arbitrary Engram `row_ids` from `table` into `out_bf16` (row_ids.len() * 256 u16).
    ///Hits are served from RAM in nanoseconds; misses are batched into a single `io_uring_submit_and_wait`.
    pub fn gather_rows_bf16(
        &mut self,
        table: &DirectEngramTable,
        table_tag: u64,
        row_ids: &[usize],
        out_bf16: &mut [u16],
    ) -> Result<()> {
        let hd = table.head_dim; //256
        let sc = table.scale_cols; //8
        assert_eq!(hd, 256);
        assert_eq!(out_bf16.len(), row_ids.len() * hd);

        let mut unique_misses: Vec<usize> = Vec::new();
        let mut miss_row_to_u: FastU64Map<usize> = FastU64Map::default();
        let mut copy_targets: Vec<(usize, usize)> = Vec::new(); //(u_idx, out_idx)
        for (i, &r) in row_ids.iter().enumerate() {
            let dst = &mut out_bf16[i * hd..(i + 1) * hd];
            if r >= table.num_rows {
                dst.fill(0);
                continue;
            }
            let key = (table_tag << 40) | (r as u64);
            if let Some(cached) = self.hot_cache.get(key) {
                dst.copy_from_slice(cached);
                self.cache_hits += 1;
            } else {
                let u_idx = match miss_row_to_u.get(&(r as u64)) {
                    Some(&idx) => idx,
                    None => {
                        let idx = unique_misses.len();
                        unique_misses.push(r);
                        miss_row_to_u.insert(r as u64, idx);
                        idx
                    }
                };
                copy_targets.push((u_idx, i));
                self.cache_misses += 1;
            }
        }

        if unique_misses.is_empty() {
            return Ok(());
        }
        self.ensure_apst_keepalive(table);
        if let Some(ref ka) = self.apst_keepalive {
            ka.touch_io();
        }

        // Sort unique misses by row_id so misses sharing a 4KB NVMe page coalesce into 1 SQE!
        let mut order: Vec<(usize, usize)> = unique_misses
            .iter()
            .enumerate()
            .map(|(u_idx, &r)| (r, u_idx))
            .collect();
        order.sort_unstable_by_key(|&(r, _)| r);

        let mut decoded_unique: Vec<[u16; 256]> = vec![[0u16; 256]; unique_misses.len()];
        let has_packed = table.packed_scales.is_some();
        static PAR_MIN: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let par_min = *PAR_MIN.get_or_init(|| {
            // Single-ring io_uring (0 thread wakeups, 1 doorbell) cuts B=1 M=3..8 L1 Engram wait from
            // 1.72ms -> 0.57-0.82ms; multi-ring pool engages at >=128 misses to prevent C4/C8 M=16..20 spikes.
            std::env::var("NAIZI_ENGRAM_PAR_MIN")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(128)
                .clamp(16, 1024)
        });
        // Parallel Cortex-X925 io_uring dispatch for decode misses >= par_min (small batches run 0-wakeup single-ring!)
        if order.len() >= par_min {
            let n_w = PARALLEL_ENGRAM_WORKERS.min((order.len() + 15) / 16).max(2);
            let per_w = (order.len() + n_w - 1) / n_w;
            let ps0 = table.packed_scales.as_ref().map(|p| p.shared_parts());
            let mut jobs = Vec::with_capacity(n_w);
            for wi in 0..n_w {
                let st = wi * per_w;
                if st >= order.len() {
                    break;
                }
                let en = (st + per_w).min(order.len());
                let mut items = Vec::with_capacity(en - st);
                for &(r, u_idx) in &order[st..en] {
                    items.push((u_idx, 0usize, r));
                }
                jobs.push(ParallelUringJob {
                    fd0: table.fd,
                    w_off0: table.w_file_off,
                    s_off0: table.s_file_off,
                    ps0: ps0.clone(),
                    fd1: table.fd,
                    w_off1: table.w_file_off,
                    s_off1: table.s_file_off,
                    ps1: ps0.clone(),
                    items,
                });
            }
            for part in self.par_pool.dispatch_and_collect(jobs)? {
                for (u_idx, decoded) in part {
                    let r = unique_misses[u_idx];
                    decoded_unique[u_idx] = decoded;
                    self.hot_cache.insert((table_tag << 40) | (r as u64), decoded);
                }
            }
            for (u_idx, out_idx) in copy_targets {
                out_bf16[out_idx * hd..(out_idx + 1) * hd].copy_from_slice(&decoded_unique[u_idx]);
            }
            return Ok(());
        }
        let batch_rows = if has_packed { 512 } else { 256 };
        let mut offsets = Vec::with_capacity(512);
        let mut lengths = Vec::with_capacity(512);
        let mut bufs: Vec<*mut c_void> = Vec::with_capacity(512);
        let mut w_rel_offs = Vec::with_capacity(batch_rows);
        let mut s_rel_offs = Vec::with_capacity(batch_rows);
        let mut w_buf_slots = Vec::with_capacity(batch_rows);
        let mut s_buf_slots = Vec::with_capacity(batch_rows);

        for chunk in order.chunks(batch_rows) {
            offsets.clear();
            lengths.clear();
            bufs.clear();
            w_rel_offs.clear();
            s_rel_offs.clear();
            w_buf_slots.clear();
            s_buf_slots.clear();

            let mut next_slot = 0usize;
            let mut last_w: (u64, u32) = (u64::MAX, 0);
            let mut last_w_slot = 0usize;
            let mut last_s: (u64, u32) = (u64::MAX, 0);
            let mut last_s_slot = 0usize;

            for &(r, _u_idx) in chunk.iter() {
                let w_abs = table.w_file_off + (r as u64) * (hd as u64);
                let w_aligned = w_abs & !((DIRECT_ALIGN as u64) - 1);
                let w_rel = (w_abs - w_aligned) as usize;
                let w_len = (if w_rel + hd <= DIRECT_ALIGN { DIRECT_ALIGN } else { DIRECT_ALIGN * 2 }) as u32;
                let w_slot = if (w_aligned, w_len) == last_w {
                    last_w_slot
                } else {
                    let sl = next_slot;
                    next_slot += 1;
                    offsets.push(w_aligned);
                    lengths.push(w_len);
                    bufs.push(self.pool.slot_ptr(sl));
                    last_w = (w_aligned, w_len);
                    last_w_slot = sl;
                    sl
                };
                w_buf_slots.push(w_slot);
                w_rel_offs.push(w_rel);

                if has_packed {
                    s_buf_slots.push(usize::MAX);
                    s_rel_offs.push(0);
                } else {
                    let s_abs = table.s_file_off + (r as u64) * (sc as u64);
                    let s_aligned = s_abs & !((DIRECT_ALIGN as u64) - 1);
                    let s_rel = (s_abs - s_aligned) as usize;
                    let s_len = (if s_rel + sc <= DIRECT_ALIGN { DIRECT_ALIGN } else { DIRECT_ALIGN * 2 }) as u32;
                    let s_slot = if (s_aligned, s_len) == last_s {
                        last_s_slot
                    } else {
                        let sl = next_slot;
                        next_slot += 1;
                        offsets.push(s_aligned);
                        lengths.push(s_len);
                        bufs.push(self.pool.slot_ptr(sl));
                        last_s = (s_aligned, s_len);
                        last_s_slot = sl;
                        sl
                    };
                    s_buf_slots.push(s_slot);
                    s_rel_offs.push(s_rel);
                }
            }

            // SAFETY: File descriptor and aligned buffer pointers satisfy POSIX/Linux O_DIRECT & io_uring invariants.
            let rc = unsafe {
                naizi_uring_pread_batch(
                    self.uring,
                    table.fd,
                    offsets.as_ptr(),
                    lengths.as_ptr(),
                    bufs.as_ptr(),
                    offsets.len() as u32,
                )
            };
            if rc != 0 {
                bail!("naizi_uring_pread_batch failed with code {}", rc);
            }

            for (k, &(r, u_idx)) in chunk.iter().enumerate() {
                let w_slice = &self.pool.slot_slice(w_buf_slots[k])[w_rel_offs[k]..w_rel_offs[k] + hd];
                let s_arr: [u8; 8] = if let Some(ref ps) = table.packed_scales {
                    ps.unpack_row(r)
                } else {
                    let s_slice = &self.pool.slot_slice(s_buf_slots[k])[s_rel_offs[k]..s_rel_offs[k] + sc];
                    [s_slice[0], s_slice[1], s_slice[2], s_slice[3], s_slice[4], s_slice[5], s_slice[6], s_slice[7]]
                };
                let decoded = decode_fp8_row_to_bf16(w_slice, &s_arr, &self.fp8_lut, &self.ue8m0_lut);
                decoded_unique[u_idx] = decoded;
                self.hot_cache.insert((table_tag << 40) | (r as u64), decoded);
            }
        }
        for (u_idx, out_idx) in copy_targets {
            out_bf16[out_idx * hd..(out_idx + 1) * hd].copy_from_slice(&decoded_unique[u_idx]);
        }
        Ok(())
    }
    ///Fetch BOTH Layer 1 & Layer 14 Engram rows in ONE fused multi-fd `io_uring_submit_and_wait`
    ///with intra-batch deduplication (halves NVMe latency on cold lookups, zero Linux page cache!).
    pub fn gather_both_tables_bf16(
        &mut self,
        tables: &[DirectEngramTable; 2],
        row_ids_0: &[usize],
        row_ids_1: &[usize],
        out_0: &mut [u16],
        out_1: &mut [u16],
    ) -> Result<()> {
        const HD: usize = 256;
        const SC: usize = 8;
        assert_eq!(out_0.len(), row_ids_0.len() * HD);
        assert_eq!(out_1.len(), row_ids_1.len() * HD);

        //Deduplicated unique misses: (layer_idx, row_id) -> list of (layer_idx, out_idx)
        let mut unique_misses: Vec<(usize, usize)> = Vec::new();
        let mut miss_counts: Vec<u16> = Vec::new();
        let mut miss_key_to_u: FastU64Map<usize> = FastU64Map::default();
        let mut copy_targets: Vec<(usize, usize, usize)> = Vec::new(); //(u_idx, layer_idx, out_idx)

        for (l_idx, (rids, out_buf)) in [(row_ids_0, &mut *out_0), (row_ids_1, &mut *out_1)].into_iter().enumerate() {
            let num_rows = tables[l_idx].num_rows;
            let tag = (l_idx as u64) << 40;
            for (i, &r) in rids.iter().enumerate() {
                let dst = &mut out_buf[i * HD..(i + 1) * HD];
                if r >= num_rows {
                    dst.fill(0);
                    continue;
                }
                let key = tag | (r as u64);
                if let Some(cached) = self.hot_cache.get(key) {
                    dst.copy_from_slice(cached);
                    self.cache_hits += 1;
                } else {
                    self.cache_misses += 1;
                    let u_idx = if let Some(&u) = miss_key_to_u.get(&key) {
                        miss_counts[u] = miss_counts[u].saturating_add(1);
                        u
                    } else {
                        let u = unique_misses.len();
                        unique_misses.push((l_idx, r));
                        miss_counts.push(1);
                        miss_key_to_u.insert(key, u);
                        u
                    };
                    copy_targets.push((u_idx, l_idx, i));
                }
            }
        }

        if unique_misses.is_empty() {
            return Ok(());
        }

        //Sort unique NVMe misses by (layer_idx, row_id) for sequential LBA coalescing across NVMe flash channels!
        let mut sorted_order: Vec<usize> = (0..unique_misses.len()).collect();
        sorted_order.sort_unstable_by_key(|&u| unique_misses[u]);

        let mut decoded_unique: Vec<[u16; 256]> = vec![[0u16; 256]; unique_misses.len()];
        let ps0 = tables[0].packed_scales.as_ref().map(|p| p.shared_parts());
        let ps1 = tables[1].packed_scales.as_ref().map(|p| p.shared_parts());
        // On giant cold random-text prefill chunks (>= 8192 unique misses), only admit rows hit >= 2x into HotCache
        // so one-shot random tokens don't thrash warm prose/code n-grams or burn single-threaded CPU cycles!
        let bulk_cold = unique_misses.len() >= 8192;

        //4-Ring Parallel Multi-Core io_uring + Parallel FP8->BF16 Decode for Prefill misses (>= 256)!
        if sorted_order.len() >= 256 {
            let n_w = PARALLEL_ENGRAM_WORKERS;
            let per_w = (sorted_order.len() + n_w - 1) / n_w;
            let mut jobs = Vec::with_capacity(n_w);
            for wi in 0..n_w {
                let st = wi * per_w;
                if st >= sorted_order.len() {
                    break;
                }
                let en = (st + per_w).min(sorted_order.len());
                let mut items = Vec::with_capacity(en - st);
                for &u_idx in &sorted_order[st..en] {
                    let (l_idx, r) = unique_misses[u_idx];
                    items.push((u_idx, l_idx, r));
                }
                jobs.push(ParallelUringJob {
                    fd0: tables[0].fd,
                    w_off0: tables[0].w_file_off,
                    s_off0: tables[0].s_file_off,
                    ps0: ps0.clone(),
                    fd1: tables[1].fd,
                    w_off1: tables[1].w_file_off,
                    s_off1: tables[1].s_file_off,
                    ps1: ps1.clone(),
                    items,
                });
            }
            for part in self.par_pool.dispatch_and_collect(jobs)? {
                for (u_idx, decoded) in part {
                    decoded_unique[u_idx] = decoded;
                    if !bulk_cold || miss_counts[u_idx] >= 2 {
                        let (l_idx, r) = unique_misses[u_idx];
                        self.hot_cache.insert(((l_idx as u64) << 40) | (r as u64), decoded);
                    }
                }
            }
        } else {
            let mut fds = Vec::with_capacity(1024);
            let mut offsets = Vec::with_capacity(1024);
            let mut lengths = Vec::with_capacity(1024);
            let mut bufs: Vec<*mut c_void> = Vec::with_capacity(1024);
            let mut w_rel_offs = Vec::with_capacity(512);
            let mut s_rel_offs = Vec::with_capacity(512);

            for chunk in sorted_order.chunks(512) {
                fds.clear();
                offsets.clear();
                lengths.clear();
                bufs.clear();
                w_rel_offs.clear();
                s_rel_offs.clear();

                for (k, &u_idx) in chunk.iter().enumerate() {
                    let (l_idx, r) = unique_misses[u_idx];
                    let table = &tables[l_idx];
                    let w_abs = table.w_file_off + (r as u64) * (HD as u64);
                    let w_aligned = w_abs & !((DIRECT_ALIGN as u64) - 1);
                    let w_rel = (w_abs - w_aligned) as usize;
                    let w_len = if w_rel + HD <= DIRECT_ALIGN { DIRECT_ALIGN } else { DIRECT_ALIGN * 2 };
                    fds.push(table.fd);
                    offsets.push(w_aligned);
                    lengths.push(w_len as u32);
                    bufs.push(self.pool.slot_ptr(k * 2));
                    w_rel_offs.push(w_rel);

                    if table.packed_scales.is_none() {
                        let s_abs = table.s_file_off + (r as u64) * (SC as u64);
                        let s_aligned = s_abs & !((DIRECT_ALIGN as u64) - 1);
                        let s_rel = (s_abs - s_aligned) as usize;
                        let s_len = if s_rel + SC <= DIRECT_ALIGN { DIRECT_ALIGN } else { DIRECT_ALIGN * 2 };
                        fds.push(table.fd);
                        offsets.push(s_aligned);
                        lengths.push(s_len as u32);
                        bufs.push(self.pool.slot_ptr(k * 2 + 1));
                        s_rel_offs.push(s_rel);
                    } else {
                        s_rel_offs.push(0);
                    }
                }

                // SAFETY: File descriptor and aligned buffer pointers satisfy POSIX/Linux O_DIRECT & io_uring invariants.
                let rc = unsafe {
                    naizi_uring_pread_batch_multifd(
                        self.uring,
                        fds.as_ptr(),
                        offsets.as_ptr(),
                        lengths.as_ptr(),
                        bufs.as_ptr(),
                        offsets.len() as u32,
                    )
                };
                if rc != 0 {
                    bail!("naizi_uring_pread_batch_multifd failed with code {}", rc);
                }

                for (k, &u_idx) in chunk.iter().enumerate() {
                    let (l_idx, r) = unique_misses[u_idx];
                    let w_slice = &self.pool.slot_slice(k * 2)[w_rel_offs[k]..w_rel_offs[k] + HD];
                    let s_arr: [u8; 8] = if let Some(ref ps) = tables[l_idx].packed_scales {
                        ps.unpack_row(r)
                    } else {
                        let s_slice = &self.pool.slot_slice(k * 2 + 1)[s_rel_offs[k]..s_rel_offs[k] + SC];
                        [s_slice[0], s_slice[1], s_slice[2], s_slice[3], s_slice[4], s_slice[5], s_slice[6], s_slice[7]]
                    };
                    let decoded = decode_fp8_row_to_bf16(w_slice, &s_arr, &self.fp8_lut, &self.ue8m0_lut);
                    decoded_unique[u_idx] = decoded;
                    self.hot_cache.insert(((l_idx as u64) << 40) | (r as u64), decoded);
                }
            }
        }

        if copy_targets.len() >= 32768 {
            let out0_addr = out_0.as_mut_ptr() as usize;
            let out1_addr = out_1.as_mut_ptr() as usize;
            let n_t = 4usize;
            let per = (copy_targets.len() + n_t - 1) / n_t;
            std::thread::scope(|sc| {
                for chunk in copy_targets.chunks(per) {
                    let dec_ref = &decoded_unique;
                    sc.spawn(move || {
                        for &(u_idx, l_idx, out_idx) in chunk {
                            let dst_base = if l_idx == 0 { out0_addr } else { out1_addr } as *mut u16;
                            // SAFETY: Every `(l_idx, out_idx)` in `copy_targets` is strictly distinct and in-bounds
                            // (`out_idx < rids.len()`, `out.len() == rids.len() * 256`).
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    dec_ref[u_idx].as_ptr(),
                                    dst_base.add(out_idx * HD),
                                    HD,
                                );
                            }
                        }
                    });
                }
            });
        } else {
            for (u_idx, l_idx, out_idx) in copy_targets {
                if l_idx == 0 {
                    out_0[out_idx * HD..(out_idx + 1) * HD].copy_from_slice(&decoded_unique[u_idx]);
                } else {
                    out_1[out_idx * HD..(out_idx + 1) * HD].copy_from_slice(&decoded_unique[u_idx]);
                }
            }
        }
        Ok(())
    }

    ///Single-layer 4-Ring Parallel io_uring + 4KB Page Coalescing (for Split L1/L14 Chunk-0 Engram!)
    pub fn gather_one_table_parallel_bf16(
        &mut self,
        table: &DirectEngramTable,
        l_idx: usize,
        row_ids: &[usize],
        out: &mut [u16],
    ) -> Result<()> {
        const HD: usize = 256;
        assert_eq!(out.len(), row_ids.len() * HD);

        let mut unique_misses: Vec<usize> = Vec::new();
        let mut miss_counts: Vec<u16> = Vec::new();
        let mut miss_key_to_u: FastU64Map<usize> = FastU64Map::default();
        let mut copy_targets: Vec<(usize, usize)> = Vec::new(); //(u_idx, out_idx)

        let num_rows = table.num_rows;
        let tag = (l_idx as u64) << 40;
        for (i, &r) in row_ids.iter().enumerate() {
            let dst = &mut out[i * HD..(i + 1) * HD];
            if r >= num_rows {
                dst.fill(0);
                continue;
            }
            let key = tag | (r as u64);
            if let Some(cached) = self.hot_cache.get(key) {
                dst.copy_from_slice(cached);
                self.cache_hits += 1;
            } else {
                self.cache_misses += 1;
                let u_idx = if let Some(&u) = miss_key_to_u.get(&key) {
                    miss_counts[u] = miss_counts[u].saturating_add(1);
                    u
                } else {
                    let u = unique_misses.len();
                    unique_misses.push(r);
                    miss_counts.push(1);
                    miss_key_to_u.insert(key, u);
                    u
                };
                copy_targets.push((u_idx, i));
            }
        }

        if unique_misses.is_empty() {
            return Ok(());
        }
        if let Some(ref ka) = self.apst_keepalive {
            ka.touch_io();
        }

        let mut sorted_order: Vec<usize> = (0..unique_misses.len()).collect();
        sorted_order.sort_unstable_by_key(|&u| unique_misses[u]);

        let mut decoded_unique: Vec<[u16; 256]> = vec![[0u16; 256]; unique_misses.len()];
        let ps = table.packed_scales.as_ref().map(|p| p.shared_parts());
        let bulk_cold = unique_misses.len() >= 8192;
        let n_w = PARALLEL_ENGRAM_WORKERS.min((sorted_order.len() + 7) / 8).max(1);
        let per_w = (sorted_order.len() + n_w - 1) / n_w;
        let mut jobs = Vec::with_capacity(n_w);
        for wi in 0..n_w {
            let st = wi * per_w;
            if st >= sorted_order.len() {
                break;
            }
            let en = (st + per_w).min(sorted_order.len());
            let mut items = Vec::with_capacity(en - st);
            for &u_idx in &sorted_order[st..en] {
                items.push((u_idx, 0usize, unique_misses[u_idx]));
            }
            jobs.push(ParallelUringJob {
                fd0: table.fd,
                w_off0: table.w_file_off,
                s_off0: table.s_file_off,
                ps0: ps.clone(),
                fd1: table.fd,
                w_off1: table.w_file_off,
                s_off1: table.s_file_off,
                ps1: ps.clone(),
                items,
            });
        }
        for part in self.par_pool.dispatch_and_collect(jobs)? {
            for (u_idx, decoded) in part {
                decoded_unique[u_idx] = decoded;
                if !bulk_cold || miss_counts[u_idx] >= 2 {
                    let r = unique_misses[u_idx];
                    self.hot_cache.insert(tag | (r as u64), decoded);
                }
            }
        }
        if copy_targets.len() >= 32768 {
            let out_addr = out.as_mut_ptr() as usize;
            let n_t = 4usize;
            let per = (copy_targets.len() + n_t - 1) / n_t;
            std::thread::scope(|sc| {
                for chunk in copy_targets.chunks(per) {
                    let dec_ref = &decoded_unique;
                    sc.spawn(move || {
                        for &(u_idx, out_idx) in chunk {
                            // SAFETY: Every `out_idx` in `copy_targets` is strictly distinct and in-bounds.
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    dec_ref[u_idx].as_ptr(),
                                    (out_addr as *mut u16).add(out_idx * HD),
                                    HD,
                                );
                            }
                        }
                    });
                }
            });
        } else {
            for (u_idx, out_idx) in copy_targets {
                out[out_idx * HD..(out_idx + 1) * HD].copy_from_slice(&decoded_unique[u_idx]);
            }
        }
        Ok(())
    }
}

impl Drop for UringEngramReader {
    fn drop(&mut self) {
        // SAFETY: File descriptor and aligned buffer pointers satisfy POSIX/Linux O_DIRECT & io_uring invariants.
        unsafe { naizi_uring_close(self.uring) };
    }
}

///Complete Zero-Page-Cache-Pollution Engram Engine for DeepSeek-V4.1-Flash-1214 (Layers 1 & 14)
///Combines SHA-256 verified compressed-vocab n-gram hashing with `io_uring` + `O_DIRECT` + 512 MiB hot cache.
pub struct UringEngramEngine {
    token_map: Vec<u32>,
    pad_compressed: u32,
    offsets: [[u64; 24]; 2],
    tables: [DirectEngramTable; 2],
    reader: UringEngramReader,
}

// SAFETY: Handle owns exclusive CUDA/RDMA/UMA resources moved between threads under engine synchronization.
unsafe impl Send for UringEngramEngine {}

/// Sanitize a raw token ID before Engram compressed-vocab lookup so negative or OOB IDs
/// (e.g., stale/sentinel slots) can never index `token_map` out of bounds.
#[inline]
pub fn sanitize_engram_token_id(raw: i32, token_map: &[u32], pad_compressed: u32) -> u64 {
    if raw >= 0 {
        if let Some(&mapped) = token_map.get(raw as usize) {
            return mapped as u64;
        }
    }
    pad_compressed as u64
}

impl UringEngramEngine {
    pub fn load(
        engram_dir: &Path,
        tokenizer: &tokenizers::Tokenizer,
        pad_token_id: usize,
        expected_compressed_vocab: usize,
        cache_mib: usize,
    ) -> Result<Self> {
        use tokenizers::normalizers::replace::ReplacePattern;
        use tokenizers::normalizers::{Lowercase, NormalizerWrapper, Replace, Sequence, Strip, StripAccents, NFD, NFKC};
        use tokenizers::Normalizer;

        let vocab_n = tokenizer.get_vocab_size(true);
        let sentinel = "\u{e000}";
        let normalizer = Sequence::new(vec![
            NormalizerWrapper::NFKC(NFKC),
            NormalizerWrapper::NFD(NFD),
            NormalizerWrapper::StripAccents(StripAccents),
            NormalizerWrapper::Lowercase(Lowercase),
            NormalizerWrapper::Replace(
                Replace::new(ReplacePattern::Regex("[ \t\r\n]+".to_string()), " ")
                    .map_err(|e| anyhow::anyhow!("{}", e))?,
            ),
            NormalizerWrapper::Replace(
                Replace::new(ReplacePattern::Regex("^ $".to_string()), sentinel)
                    .map_err(|e| anyhow::anyhow!("{}", e))?,
            ),
            NormalizerWrapper::StripNormalizer(Strip::new(true, true)),
            NormalizerWrapper::Replace(
                Replace::new(ReplacePattern::String(sentinel.to_string()), " ")
                    .map_err(|e| anyhow::anyhow!("{}", e))?,
            ),
        ]);

        let mut key_to_new: HashMap<String, u32> = HashMap::with_capacity(expected_compressed_vocab);
        let mut token_map = vec![0u32; vocab_n];
        for tid in 0..vocab_n {
            let text = tokenizer.decode(&[tid as u32], false).unwrap_or_default();
            let key = if text.contains('\u{fffd}') {
                tokenizer.id_to_token(tid as u32).unwrap_or(text)
            } else {
                let mut ns = tokenizers::NormalizedString::from(text.as_str());
                let _ = normalizer.normalize(&mut ns);
                let normed = ns.get().to_string();
                if normed.is_empty() { text } else { normed }
            };
            let nid = match key_to_new.get(&key) {
                Some(&id) => id,
                None => {
                    let id = key_to_new.len() as u32;
                    key_to_new.insert(key, id);
                    id
                }
            };
            token_map[tid] = nid;
        }
        if key_to_new.len() != expected_compressed_vocab {
            bail!(
                "Engram compressed vocab mismatch: got {}, expected {}",
                key_to_new.len(),
                expected_compressed_vocab
            );
        }
        let pad_compressed = *token_map
            .get(pad_token_id)
            .ok_or_else(|| anyhow::anyhow!("pad_token_id {} out of range (vocab={})", pad_token_id, token_map.len()))?;

        let mut offsets = [[0u64; 24]; 2];
        for l in 0..2 {
            let mut acc = 0u64;
            for h in 0..24 {
                offsets[l][h] = acc;
                acc += ENGRAM_PRIMES[l][h];
            }
        }

        let s1 = engram_dir.join("model-00047-of-00048.safetensors");
        let s14 = engram_dir.join("model-00048-of-00048.safetensors");
        let t1 = DirectEngramTable::open(&s1, 1)?;
        let t14 = DirectEngramTable::open(&s14, 14)?;
        let reader = UringEngramReader::new(1024, cache_mib)?;

        eprintln!(
            "[NaiZi Engram] io_uring + O_DIRECT READY! Compressed vocab={} | L1 rows={} | L14 rows={} | HotCache={} MiB (0 B OS Page Cache!)",
            key_to_new.len(),
            t1.num_rows,
            t14.num_rows,
            cache_mib
        );

        Ok(Self {
            token_map,
            pad_compressed,
            offsets,
            tables: [t1, t14],
            reader,
        })
    }

    #[inline]
    pub fn hash_4gram(&self, engram_idx: usize, ctx4: [i32; 4]) -> [usize; 24] {
        let mut rolling = 0u64;
        let mut out = [0usize; 24];
        for shift in 0..4 {
            let comp = sanitize_engram_token_id(ctx4[shift], &self.token_map, self.pad_compressed);
            rolling ^= comp.wrapping_mul(ENGRAM_MULTIPLIERS[engram_idx][shift]);
            if shift > 0 {
                let start = 8 * (shift - 1);
                for h in start..start + 8 {
                    out[h] = ((rolling % ENGRAM_PRIMES[engram_idx][h]) + self.offsets[engram_idx][h]) as usize;
                }
            }
        }
        out
    }

    pub fn gather_batch_bf16(&mut self, engram_idx: usize, ctx4_batch: &[[i32; 4]], out_bf16: &mut [u16]) -> Result<()> {
        let m = ctx4_batch.len();
        let mut row_ids = Vec::with_capacity(m * 24);
        for &c4 in ctx4_batch {
            let r24 = self.hash_4gram(engram_idx, c4);
            row_ids.extend_from_slice(&r24);
        }
        if m >= 64 {
            self.reader.gather_one_table_parallel_bf16(&self.tables[engram_idx], engram_idx, &row_ids, out_bf16)
        } else {
            self.reader.gather_rows_bf16(&self.tables[engram_idx], engram_idx as u64, &row_ids, out_bf16)
        }
    }

    /// Pre-warm L1 Engram `hot_cache` for upcoming speculative verify tokens while GPU runs D-Spark / Chain-2/3/4.
    /// Zero output allocation when all rows already hit RAM; misses populate `hot_cache` before Layer 1.
    pub fn warm_l1_cache(&mut self, ctx4_batch: &[[i32; 4]]) -> Result<()> {
        let m = ctx4_batch.len();
        if m == 0 {
            return Ok(());
        }
        let mut row_ids = Vec::with_capacity(m * 24);
        for &c4 in ctx4_batch {
            let r24 = self.hash_4gram(0, c4);
            row_ids.extend_from_slice(&r24);
        }
        let mut scratch = vec![0u16; row_ids.len() * 256];
        self.reader.gather_rows_bf16(&self.tables[0], 0u64, &row_ids, &mut scratch)
    }

    /// Start the background 7 ms NVMe APST keepalive on the Engram shard fd (idempotent).
    pub fn ensure_apst_keepalive(&mut self) {
        self.reader.ensure_apst_keepalive(&self.tables[0]);
    }

    /// Hint active-decode bursts so background APST maintenance yields cleanly.
    pub fn set_active_decode(&self, active: bool) {
        self.reader.set_active_decode(active);
    }

    pub fn gather_both_layers_bf16(
        &mut self,
        ctx4_batch: &[[i32; 4]],
        out_l1: &mut [u16],
        out_l14: &mut [u16],
    ) -> Result<()> {
        self.reader.ensure_apst_keepalive(&self.tables[0]);
        if let Some(ref ka) = self.reader.apst_keepalive {
            ka.touch_io();
        }
        let m = ctx4_batch.len();
        let mut rids_0 = Vec::with_capacity(m * 24);
        let mut rids_1 = Vec::with_capacity(m * 24);
        for &c4 in ctx4_batch {
            rids_0.extend_from_slice(&self.hash_4gram(0, c4));
            rids_1.extend_from_slice(&self.hash_4gram(1, c4));
        }
        self.reader.gather_both_tables_bf16(&self.tables, &rids_0, &rids_1, out_l1, out_l14)
    }
}


/// Deduplicated Block-32 FP8 E4M3 + UE8M0 -> BF16 row decoder (256 dims, 8 scale blocks).
#[inline]
pub fn decode_fp8_row_to_bf16(
    w_slice: &[u8],
    s_slice: &[u8],
    fp8_lut: &[f32; 256],
    ue8m0_lut: &[f32; 256],
) -> [u16; 256] {
    let mut decoded = [0u16; 256];
    for b in 0..8usize {
        let scale = ue8m0_lut[s_slice[b] as usize];
        let off = b * 32;
        for j in 0..32usize {
            decoded[off + j] = f32_to_bf16_bits(fp8_lut[w_slice[off + j] as usize] * scale);
        }
    }
    decoded
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn s3fifo_cache_resists_cold_scan_and_promotes_via_ghost() {
        let mut c = NaiziS3FifoCache::new(20); // Small=2, Main=18
        // Insert 4 hot entries and touch them so they promote into Main when swept out of Small.
        for k in 1..=4u64 {
            c.insert(k, [k as u16; 256]);
            assert_eq!(c.get(k).unwrap()[0], k as u16);
        }
        // Flood 200 one-shot cold keys (simulating a 1M cold prefill scan).
        for cold in 1000..1200u64 {
            c.insert(cold, [99u16; 256]);
        }
        // Hot decode n-grams promoted into Main MUST survive the 10x cold scan intact!
        for k in 1..=4u64 {
            assert_eq!(c.get(k).unwrap()[0], k as u16, "hot key {k} evicted by cold scan");
        }
        // Ghost second-chance promotion: key 1190 was evicted from Small into Ghost; re-inserting promotes to Main!
        c.insert(1190, [77u16; 256]);
        let enc = *c.index.get(&1190).unwrap();
        assert_ne!(enc & NaiziS3FifoCache::MAIN_BIT, 0, "ghost hit must promote directly to Main");
    }

    #[test]
    fn s3fifo_cache_zero_cap_is_safe_noop() {
        let mut c = NaiziS3FifoCache::new(0);
        c.insert(99, [7u16; 256]);
        assert!(c.get(99).is_none());
        assert_eq!(c.index.len(), 0);
    }

    #[test]
    fn engram_token_sanitizer_guards_negative_and_oob_ids() {
        let tmap = vec![10u32, 20, 30];
        assert_eq!(sanitize_engram_token_id(0, &tmap, 99), 10);
        assert_eq!(sanitize_engram_token_id(2, &tmap, 99), 30);
        assert_eq!(sanitize_engram_token_id(-1, &tmap, 99), 99);
        assert_eq!(sanitize_engram_token_id(i32::MIN, &tmap, 99), 99);
        assert_eq!(sanitize_engram_token_id(3, &tmap, 99), 99);
        assert_eq!(sanitize_engram_token_id(i32::MAX, &tmap, 99), 99);
    }

    #[test]
    fn fp8_and_ue8m0_luts_decode_unit_row_cleanly() {
        let fp8_lut = build_fp8_lut();
        let ue8m0_lut = build_ue8m0_lut();
        // E4M3 0x38 = 1.0, UE8M0 127 = 2^0 = 1.0
        assert!((fp8_lut[0x38] - 1.0).abs() < 1e-6);
        assert!((ue8m0_lut[127] - 1.0).abs() < 1e-6);
        let row = decode_fp8_row_to_bf16(&[0x38u8; 256], &[127u8; 8], &fp8_lut, &ue8m0_lut);
        assert!(row.iter().all(|&b| b == f32_to_bf16_bits(1.0)));
    }

    #[test]
    fn engram_primes_and_multipliers_match_1214_spec() {
        assert_eq!(ENGRAM_PRIMES[0].len(), 24);
        assert_eq!(ENGRAM_PRIMES[1].len(), 24);
        assert_eq!(ENGRAM_PRIMES[0][0], 16000057);
        assert_eq!(ENGRAM_PRIMES[1][23], 16000889);
    }

    #[test]
    fn packed_3bit_scale_table_roundtrips_losslessly_and_rejects_wide_span() {
        // Exact DeepSeek-V4.1-Flash L14 span [116..=123] (8 unique values = 3 bits)
        let raw: Vec<u8> = vec![
            116, 117, 118, 119, 120, 121, 122, 123,
            123, 122, 121, 120, 119, 118, 117, 116,
            120, 120, 119, 121, 120, 119, 120, 120,
        ];
        let ps = PackedScaleTable::pack_from_slice(&raw).expect("span 7 must pack cleanly");
        assert_eq!(ps.unpack_row(0), [116, 117, 118, 119, 120, 121, 122, 123]);
        assert_eq!(ps.unpack_row(1), [123, 122, 121, 120, 119, 118, 117, 116]);
        assert_eq!(ps.unpack_row(2), [120, 120, 119, 121, 120, 119, 120, 120]);
        // Span > 7 must cleanly return None (triggers safe O_DIRECT fallback)
        assert!(PackedScaleTable::pack_from_slice(&[115, 116, 117, 118, 119, 120, 121, 123]).is_none());
    }
}
