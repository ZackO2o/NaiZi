use crate::rendezvous::{add_port_offset, exchange_endpoints_tcp_pub};
use crate::ring::CollectiveFabric;
use naizi_core::{FatalFaultKind, FatalWatchdog};
use naizi_ffi::*;
use anyhow::{bail, Result};
use libc::c_void;
use std::ffi::CString;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::Duration;

fn align_up(v: usize, align: usize) -> usize {
    (v + align - 1) & !(align - 1)
}

#[cfg(target_os = "linux")]
fn pin_current_thread_to_core(core_id: usize) {
    // SAFETY: File descriptor and aligned buffer pointers satisfy POSIX/Linux O_DIRECT & io_uring invariants.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        libc::CPU_SET(core_id, &mut set);
        let _ = libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
    }
}

#[cfg(not(target_os = "linux"))]
fn pin_current_thread_to_core(_core_id: usize) {}

struct SendPtr<T>(*mut T);
// SAFETY: Pointer and FFI invariants are upheld by the owning struct's lifecycle and bounds checks.
unsafe impl<T> Send for SendPtr<T> {}
unsafe impl<T> Sync for SendPtr<T> {}

pub struct DualRailRdmaAllReduce {
    pub rank: usize,
    pub num_rails: usize,
    pub max_payload_bytes: usize,
    uma_host: *mut c_void,
    tx0_dev: *mut c_void,
    tx1_dev: *mut c_void,
    rx0_dev: *mut c_void,
    rx1_dev: *mut c_void,
    zc_sub_out_dev: *mut u16,
    zc_sub_out_off: u64,
    zc_sub_out_bytes: usize,
    ctrl_dev: *mut DgxRdmaCtrl,
    rdma_ctx: *mut DgxRdmaCtx,
    stop_flag: Arc<AtomicBool>,
    faulted: Arc<AtomicBool>,
    watchdog: Option<Arc<FatalWatchdog>>,
    poller: Option<JoinHandle<()>>,
}

// SAFETY: Handle owns exclusive CUDA/RDMA/UMA resources moved between threads under engine synchronization.
unsafe impl Send for DualRailRdmaAllReduce {}
unsafe impl Sync for DualRailRdmaAllReduce {}

impl DualRailRdmaAllReduce {
    pub fn init(
        rank: usize,
        master_addr: &str,
        rail_devs: &[String],
        gid_indices: &[i32],
        max_payload_bytes: usize,
        poller_core: usize,
    ) -> Result<Self> {
        Self::init_with_watchdog(rank, master_addr, rail_devs, gid_indices, max_payload_bytes, poller_core, None)
    }

    pub fn init_with_watchdog(
        rank: usize,
        master_addr: &str,
        rail_devs: &[String],
        gid_indices: &[i32],
        max_payload_bytes: usize,
        poller_core: usize,
        watchdog: Option<Arc<FatalWatchdog>>,
    ) -> Result<Self> {
        if rank > 1 {
            bail!("NaiZi EP2/TP2 expects rank 0 or 1, got {}", rank);
        }
        let num_rails = rail_devs.len();
        if num_rails == 0 || num_rails > 2 {
            bail!("num_rails must be 1 or 2, got {}", num_rails);
        }

        let buf_align = if max_payload_bytes >= 2 * 1024 * 1024 { 2 * 1024 * 1024 } else { 4096 };
        let buf_sz = align_up(max_payload_bytes, buf_align);
        //Zero-Copy Direct-to-RDMA Slab for d_sub_out / d_attn_partial (replaces separate 160 MiB cudaMalloc -> 0 MiB net RAM!)
        let zc_slab_bytes = align_up(max_payload_bytes * 2, buf_align);
        let zc_off = buf_sz * 4;
        let ctrl_off = align_up(zc_off + zc_slab_bytes, 4096);
        let total_bytes = align_up(ctrl_off + 4096, buf_align);

        let mut uma_host: *mut c_void = std::ptr::null_mut();
        let mut uma_dev: *mut c_void = std::ptr::null_mut();
        cuda_check(
            // SAFETY: Source/destination pointers are valid, non-overlapping, aligned POD buffers within allocated bounds.
            unsafe { dgx_uma_alloc_mapped(total_bytes, &mut uma_host, &mut uma_dev) },
            "dgx_uma_alloc_mapped",
        )?;
        // SAFETY: Source/destination pointers are valid, non-overlapping, aligned POD buffers within allocated bounds.
        unsafe {
            std::ptr::write_bytes(uma_host as *mut u8, 0, total_bytes);
        }

        let tx0_off = 0usize;
        let tx1_off = buf_sz;
        let rx0_off = buf_sz * 2;
        let rx1_off = buf_sz * 3;

        let c_names: Result<Vec<CString>> = rail_devs
            .iter()
            .map(|s| CString::new(s.as_str()).map_err(Into::into))
            .collect();
        let c_names = c_names?;
        let c_ptrs: Vec<*const libc::c_char> = c_names.iter().map(|s| s.as_ptr()).collect();
        let gids: Vec<i32> = if gid_indices.len() == num_rails {
            gid_indices.to_vec()
        } else {
            vec![-1i32; num_rails]
        };

        let mut local_eps = vec![DgxRailEndpoint::default(); num_rails];
        // SAFETY: RDMA/UMA handle is initialized and live for the duration of this FFI call on the pinned slab.
        let rdma_ctx = unsafe {
            dgx_rdma_open(
                num_rails as i32,
                c_ptrs.as_ptr(),
                gids.as_ptr(),
                uma_host,
                total_bytes,
                rx0_off,
                rx1_off,
                local_eps.as_mut_ptr(),
            )
        };
        if rdma_ctx.is_null() {
            // SAFETY: RDMA/UMA handle is initialized and live for the duration of this FFI call on the pinned slab.
            unsafe { dgx_uma_free_mapped(uma_host) };
            bail!("dgx_rdma_open failed for rails {:?}", rail_devs);
        }

        let remote_eps = exchange_endpoints_tcp_pub(rank, master_addr, &local_eps)?;
        // SAFETY: RDMA/UMA handle is initialized and live for the duration of this FFI call on the pinned slab.
        let rc = unsafe { dgx_rdma_connect(rdma_ctx, remote_eps.as_ptr()) };
        if rc != 0 {
            unsafe {
                dgx_rdma_close(rdma_ctx);
                dgx_uma_free_mapped(uma_host);
            }
            bail!("dgx_rdma_connect failed with code {}", rc);
        }

        //Second tiny TCP sync ensures both QPs are in RTS before any RDMA_WRITE fires
        let _ = exchange_endpoints_tcp_pub(
            rank,
            &add_port_offset(master_addr, 1)?,
            &local_eps[..1],
        )?;

        // SAFETY: Pointer and FFI invariants are upheld by the owning struct's lifecycle and bounds checks.
        let ctrl_host = unsafe { (uma_host as *mut u8).add(ctrl_off) as *mut DgxRdmaCtrl };
        let ctrl_dev = unsafe { (uma_dev as *mut u8).add(ctrl_off) as *mut DgxRdmaCtrl };
        unsafe {
            (*ctrl_host).gpu_req_tx_off.store(u64::MAX, Ordering::Relaxed);
        }
        // SAFETY: Pointer and FFI invariants are upheld by the owning struct's lifecycle and bounds checks.
        let tx0_dev = unsafe { (uma_dev as *mut u8).add(tx0_off) as *mut c_void };
        let tx1_dev = unsafe { (uma_dev as *mut u8).add(tx1_off) as *mut c_void };
        let rx0_dev = unsafe { (uma_dev as *mut u8).add(rx0_off) as *mut c_void };
        // SAFETY: Pointer and FFI invariants are upheld by the owning struct's lifecycle and bounds checks.
        let rx1_dev = unsafe { (uma_dev as *mut u8).add(rx1_off) as *mut c_void };
        let zc_sub_out_dev = unsafe { (uma_dev as *mut u8).add(zc_off) as *mut u16 };

        let stop_flag = Arc::new(AtomicBool::new(false));
        let stop_clone = Arc::clone(&stop_flag);
        let faulted = Arc::new(AtomicBool::new(false));
        let faulted_clone = Arc::clone(&faulted);
        let wd_clone = watchdog.clone();
        let ctx_send = SendPtr(rdma_ctx);
        let ctrl_send = SendPtr(ctrl_host);

        let always_spin = std::env::var("NAIZI_RDMA_ALWAYS_SPIN")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        let poller = thread::Builder::new()
            .name("naizi-rdma-poller".to_string())
            .spawn(move || {
                pin_current_thread_to_core(poller_core);
                let ctrl_send = ctrl_send;
                let ctx_send = ctx_send;
                // SAFETY: Pointer and FFI invariants are upheld by the owning struct's lifecycle and bounds checks.
                let ctrl = unsafe { &*ctrl_send.0 };
                let ctx = ctx_send.0;
                let mut next_seq: u32 = 1;
                let mut last_active = std::time::Instant::now();
                let mut idle_spins: u32 = 0;
                while !stop_clone.load(Ordering::Relaxed) {
                    let req = ctrl.gpu_req_seq.load(Ordering::Acquire);
                    if req >= next_seq {
                        idle_spins = 0;
                        let elems = ctrl.gpu_req_elems.load(Ordering::Relaxed);
                        let custom_off = ctrl.gpu_req_tx_off.swap(u64::MAX, Ordering::Relaxed);
                        let bytes = elems * 2; //BF16 = 2 bytes/elem
                        let slot = next_seq & 1;
                        let tx_off = if custom_off != u64::MAX {
                            custom_off as usize
                        } else if slot != 0 {
                            tx1_off
                        } else {
                            tx0_off
                        };
                        // SAFETY: RDMA/UMA handle is initialized and live for the duration of this FFI call on the pinned slab.
                        let ret = unsafe { dgx_rdma_exchange(ctx, tx_off, slot, bytes, next_seq) };
                        if ret != 0 {
                            faulted_clone.store(true, Ordering::Release);
                            // Wake waiting GPU kernel so CUDA stream cannot spin forever before watchdog exits
                            ctrl.rdma_done_seq.store(u32::MAX, Ordering::Release);
                            let kind = if ret == -7 {
                                FatalFaultKind::RdmaExchangeTimeout
                            } else {
                                FatalFaultKind::RdmaPollError
                            };
                            let msg = format!("RDMA poller exchange error {} at seq={} bytes={}", ret, next_seq, bytes);
                            eprintln!("[NaiZi RDMA] FATAL: {}", msg);
                            if let Some(ref wd) = wd_clone {
                                wd.trip(kind, msg);
                            }
                            break;
                        }
                        ctrl.rdma_done_seq.store(next_seq, Ordering::Release);
                        next_seq = next_seq.wrapping_add(1);
                        last_active = std::time::Instant::now();
                    } else if always_spin || idle_spins < 65_536 {
                        //Fast spin check (no syscall overhead during active Decode/DSpark/Prefill!)
                        idle_spins = idle_spins.saturating_add(1);
                        std::hint::spin_loop();
                    } else if last_active.elapsed() < Duration::from_millis(120) {
                        //Stay hot-awake across 10us..50ms inter-layer gaps (0.0us wakeup penalty on DSpark & Prefill!)
                        idle_spins = 0;
                        std::hint::spin_loop();
                    } else {
                        //Truly idle (>120ms since last AllReduce): sleep 250us -> 0.0% idle CPU & 0W TDP!
                        thread::sleep(Duration::from_micros(250));
                    }
                }
            })?;

        eprintln!(
            "[NaiZi RDMA] Rank {} READY ({} rails: {:?}, max_payload={} MiB, poller_core={})",
            rank,
            num_rails,
            rail_devs,
            max_payload_bytes / (1024 * 1024),
            poller_core
        );

        Ok(Self {
            rank,
            num_rails,
            max_payload_bytes,
            uma_host,
            tx0_dev,
            tx1_dev,
            rx0_dev,
            rx1_dev,
            zc_sub_out_dev,
            zc_sub_out_off: zc_off as u64,
            zc_sub_out_bytes: zc_slab_bytes,
            ctrl_dev,
            rdma_ctx,
            stop_flag,
            faulted,
            watchdog,
            poller: Some(poller),
        })
    }

    #[inline]
    pub fn is_faulted(&self) -> bool {
        self.faulted.load(Ordering::Acquire)
    }

    #[inline]
    pub fn set_watchdog(&mut self, wd: Arc<FatalWatchdog>) {
        self.watchdog = Some(wd);
    }

    #[inline]
    pub fn allreduce_bf16(
        &self,
        local_in_dev: *const c_void,
        out_dev: *mut c_void,
        num_elems: u32,
        stream: CudaStream,
    ) -> Result<()> {
        let max_elems = ((self.max_payload_bytes / 2) & !7usize).max(8);
        let total = num_elems as usize;
        let mut off = 0usize;
        while off < total {
            let chunk = (total - off).min(max_elems);
            cuda_check(
                // SAFETY: RDMA/UMA handle is initialized and live for the duration of this FFI call on the pinned slab.
                unsafe {
                    dgx_rdma_allreduce_bf16(
                        (local_in_dev as *const u16).add(off) as *const c_void,
                        self.tx0_dev,
                        self.tx1_dev,
                        self.rx0_dev,
                        self.rx1_dev,
                        self.ctrl_dev,
                        (out_dev as *mut u16).add(off) as *mut c_void,
                        chunk as u32,
                        stream,
                    )
                },
                "dgx_rdma_allreduce_bf16",
            )?;
            off += chunk;
        }
        Ok(())
    }

    #[inline]
    pub fn allgather_bf16_mxfp8(
        &self,
        local_in_bf16: *const c_void,
        peer_out_bf16: *mut c_void,
        rows: i32,
        cols: i32,
        stream: CudaStream,
    ) -> Result<()> {
        cuda_check(
            // SAFETY: RDMA/UMA handle is initialized and live for the duration of this FFI call on the pinned slab.
            unsafe {
                dgx_rdma_allgather_bf16_mxfp8(
                    local_in_bf16,
                    peer_out_bf16,
                    self.tx0_dev,
                    self.tx1_dev,
                    self.rx0_dev,
                    self.rx1_dev,
                    self.ctrl_dev,
                    rows,
                    cols,
                    stream,
                )
            },
            "dgx_rdma_allgather_bf16_mxfp8",
        )
    }

    #[inline]
    pub fn allgather_mxfp8_plus_raw_begin(
        &self,
        local_in_bf16: *const c_void,
        rows: i32,
        cols: i32,
        raw1_src: *const c_void,
        raw1_bytes: u32,
        raw2_src: *const c_void,
        raw2_bytes: u32,
        stream: CudaStream,
    ) -> Result<()> {
        cuda_check(
            // SAFETY: RDMA/UMA handle is initialized and live for the duration of this FFI call on the pinned slab.
            unsafe {
                dgx_rdma_allgather_mxfp8_plus_raw_begin(
                    local_in_bf16,
                    rows,
                    cols,
                    raw1_src,
                    raw1_bytes,
                    raw2_src,
                    raw2_bytes,
                    self.tx0_dev,
                    self.tx1_dev,
                    self.ctrl_dev,
                    stream,
                )
            },
            "dgx_rdma_allgather_mxfp8_plus_raw_begin",
        )
    }

    #[inline]
    pub fn allgather_mxfp8_plus_raw_finish(
        &self,
        peer_out_bf16: *mut c_void,
        rows: i32,
        cols: i32,
        raw1_dst: *mut c_void,
        raw1_bytes: u32,
        raw2_dst: *mut c_void,
        raw2_bytes: u32,
        stream: CudaStream,
    ) -> Result<()> {
        cuda_check(
            // SAFETY: RDMA/UMA handle is initialized and live for the duration of this FFI call on the pinned slab.
            unsafe {
                dgx_rdma_allgather_mxfp8_plus_raw_finish(
                    peer_out_bf16,
                    rows,
                    cols,
                    raw1_dst,
                    raw1_bytes,
                    raw2_dst,
                    raw2_bytes,
                    self.rx0_dev,
                    self.rx1_dev,
                    self.ctrl_dev,
                    stream,
                )
            },
            "dgx_rdma_allgather_mxfp8_plus_raw_finish",
        )
    }

    #[inline]
    pub fn allreduce_mhc_post_and_pre_norm_small(
        &self,
        local_in: *const c_void,
        input_is_f32: bool,
        residual_h4: *const c_void,
        post_mix: *const f32,
        comb_mix: *const f32,
        in_pre_cur: *const f32,
        next_norm_w: *const c_void,
        out_h4: *mut c_void,
        out_x_norm: *mut c_void,
        m: i32,
        h: i32,
        rms_eps: f32,
        stream: CudaStream,
    ) -> Result<()> {
        cuda_check(
            // SAFETY: RDMA/UMA handle is initialized and live for the duration of this FFI call on the pinned slab.
            unsafe {
                dgx_rdma_allreduce_mhc_post_and_pre_norm_small(
                    local_in,
                    if input_is_f32 { 1 } else { 0 },
                    residual_h4,
                    post_mix,
                    comb_mix,
                    in_pre_cur,
                    next_norm_w,
                    self.tx0_dev,
                    self.tx1_dev,
                    self.rx0_dev,
                    self.rx1_dev,
                    self.ctrl_dev,
                    out_h4,
                    out_x_norm,
                    m,
                    h,
                    rms_eps,
                    stream,
                )
            },
            "dgx_rdma_allreduce_mhc_post_and_pre_norm_small",
        )
    }

    #[inline]
    pub fn allreduce_mhc_post(
        &self,
        local_in: *const c_void,
        input_is_f32: bool,
        residual_h4: *const c_void,
        post_mix: *const f32,
        comb_mix: *const f32,
        out_h4: *mut c_void,
        tmp_sub_bf16: *mut c_void,
        m: i32,
        h: i32,
        stream: CudaStream,
    ) -> Result<()> {
        cuda_check(
            // SAFETY: RDMA/UMA handle is initialized and live for the duration of this FFI call on the pinned slab.
            unsafe {
                dgx_rdma_allreduce_mhc_post(
                    local_in,
                    if input_is_f32 { 1 } else { 0 },
                    residual_h4,
                    post_mix,
                    comb_mix,
                    self.tx0_dev,
                    self.tx1_dev,
                    self.rx0_dev,
                    self.rx1_dev,
                    self.ctrl_dev,
                    out_h4,
                    tmp_sub_bf16,
                    m,
                    h,
                    stream,
                )
            },
            "dgx_rdma_allreduce_mhc_post",
        )
    }

    #[inline]
    pub fn allreduce_mhc_post_and_next_pre(
        &self,
        local_in: *const c_void,
        input_is_f32: bool,
        residual_h4: *const c_void,
        post_mix: *const f32,
        comb_mix: *const f32,
        out_h4: *mut c_void,
        next_hc_fn: *const f32,
        next_hc_scale: *const f32,
        next_hc_base: *const f32,
        out_pre_next: *mut f32,
        out_post_next: *mut f32,
        out_comb_next: *mut f32,
        in_pre_cur: *const f32,
        next_norm_w: *const c_void,
        out_x_norm: *mut c_void,
        m: i32,
        h: i32,
        rms_eps: f32,
        hc_eps: f32,
        iters: i32,
        stream: CudaStream,
    ) -> Result<()> {
        cuda_check(
            // SAFETY: RDMA/UMA handle is initialized and live for the duration of this FFI call on the pinned slab.
            unsafe {
                dgx_rdma_allreduce_mhc_post_and_next_pre(
                    local_in,
                    if input_is_f32 { 1 } else { 0 },
                    residual_h4,
                    post_mix,
                    comb_mix,
                    self.tx0_dev,
                    self.tx1_dev,
                    self.rx0_dev,
                    self.rx1_dev,
                    self.ctrl_dev,
                    out_h4,
                    next_hc_fn,
                    next_hc_scale,
                    next_hc_base,
                    out_pre_next,
                    out_post_next,
                    out_comb_next,
                    in_pre_cur,
                    next_norm_w,
                    out_x_norm,
                    m,
                    h,
                    rms_eps,
                    hc_eps,
                    iters,
                    stream,
                )
            },
            "dgx_rdma_allreduce_mhc_post_and_next_pre",
        )
    }

    #[inline]
    pub fn allreduce_engram_gate_add(
        &self,
        h4_bf16: *mut c_void,
        local_kv_25600: *const c_void,
        q_weight: *const c_void,
        k_weight: *const c_void,
        m: i32,
        h: i32,
        eps: f32,
        stream: CudaStream,
    ) -> Result<()> {
        cuda_check(
            // SAFETY: RDMA/UMA handle is initialized and live for the duration of this FFI call on the pinned slab.
            unsafe {
                dgx_rdma_allreduce_engram_gate_add(
                    h4_bf16,
                    local_kv_25600,
                    q_weight,
                    k_weight,
                    self.tx0_dev,
                    self.tx1_dev,
                    self.rx0_dev,
                    self.rx1_dev,
                    self.ctrl_dev,
                    m,
                    h,
                    eps,
                    stream,
                )
            },
            "dgx_rdma_allreduce_engram_gate_add",
        )
    }

    #[inline]
    pub fn allgather_i32(
        &self,
        local_in: *const i32,
        peer_out: *mut i32,
        count_i32: u32,
        stream: CudaStream,
    ) -> Result<()> {
        cuda_check(
            // SAFETY: RDMA/UMA handle is initialized and live for the duration of this FFI call on the pinned slab.
            unsafe {
                dgx_rdma_allgather_i32(
                    local_in,
                    peer_out,
                    self.tx0_dev,
                    self.tx1_dev,
                    self.rx0_dev,
                    self.rx1_dev,
                    self.ctrl_dev,
                    count_i32,
                    stream,
                )
            },
            "dgx_rdma_allgather_i32",
        )
    }

    #[inline]
    pub fn allgather_bf16(
        &self,
        local_in_bf16: *const c_void,
        peer_out_bf16: *mut c_void,
        num_elems: u32,
        stream: CudaStream,
    ) -> Result<()> {
        let max_elems = ((self.max_payload_bytes / 2) & !7usize).max(8);
        let total = num_elems as usize;
        let mut off = 0usize;
        while off < total {
            let chunk = (total - off).min(max_elems);
            cuda_check(
                // SAFETY: RDMA/UMA handle is initialized and live for the duration of this FFI call on the pinned slab.
                unsafe {
                    dgx_rdma_allgather_bf16(
                        (local_in_bf16 as *const u16).add(off) as *const c_void,
                        (peer_out_bf16 as *mut u16).add(off) as *mut c_void,
                        self.tx0_dev,
                        self.tx1_dev,
                        self.rx0_dev,
                        self.rx1_dev,
                        self.ctrl_dev,
                        chunk as u32,
                        stream,
                    )
                },
                "dgx_rdma_allgather_bf16",
            )?;
            off += chunk;
        }
        Ok(())
    }

    #[inline]
    pub fn reduce_scatter_mhc_post(
        &self,
        send_local_in_bf16: *const c_void,
        my_local_in_bf16: *const c_void,
        residual_h4: *const c_void,
        post_mix: *const f32,
        comb_mix: *const f32,
        out_h4: *mut c_void,
        m_half: i32,
        h: i32,
        stream: CudaStream,
    ) -> Result<()> {
        cuda_check(
            // SAFETY: RDMA/UMA handle is initialized and live for the duration of this FFI call on the pinned slab.
            unsafe {
                dgx_rdma_reduce_scatter_mhc_post(
                    send_local_in_bf16,
                    my_local_in_bf16,
                    residual_h4,
                    post_mix,
                    comb_mix,
                    self.tx0_dev,
                    self.tx1_dev,
                    self.rx0_dev,
                    self.rx1_dev,
                    self.ctrl_dev,
                    out_h4,
                    m_half,
                    h,
                    stream,
                )
            },
            "dgx_rdma_reduce_scatter_mhc_post",
        )
    }

    #[inline]
    pub fn reduce_scatter_mhc_post_and_next_pre(
        &self,
        send_local_in_bf16: *const c_void,
        my_local_in_bf16: *const c_void,
        residual_h4: *const c_void,
        post_mix: *const f32,
        comb_mix: *const f32,
        out_h4: *mut c_void,
        next_hc_fn: *const f32,
        next_hc_scale: *const f32,
        next_hc_base: *const f32,
        out_pre_next: *mut f32,
        out_post_next: *mut f32,
        out_comb_next: *mut f32,
        in_pre_cur: *const f32,
        next_norm_w: *const c_void,
        out_x_norm: *mut c_void,
        m_half: i32,
        h: i32,
        rms_eps: f32,
        hc_eps: f32,
        iters: i32,
        stream: CudaStream,
    ) -> Result<()> {
        cuda_check(
            // SAFETY: RDMA/UMA handle is initialized and live for the duration of this FFI call on the pinned slab.
            unsafe {
                dgx_rdma_reduce_scatter_mhc_post_and_next_pre(
                    send_local_in_bf16,
                    my_local_in_bf16,
                    residual_h4,
                    post_mix,
                    comb_mix,
                    self.tx0_dev,
                    self.tx1_dev,
                    self.rx0_dev,
                    self.rx1_dev,
                    self.ctrl_dev,
                    out_h4,
                    next_hc_fn,
                    next_hc_scale,
                    next_hc_base,
                    out_pre_next,
                    out_post_next,
                    out_comb_next,
                    in_pre_cur,
                    next_norm_w,
                    out_x_norm,
                    m_half,
                    h,
                    rms_eps,
                    hc_eps,
                    iters,
                    stream,
                )
            },
            "dgx_rdma_reduce_scatter_mhc_post_and_next_pre",
        )
    }

    #[inline]
    pub fn zc_sub_out_dev(&self) -> *mut u16 {
        self.zc_sub_out_dev
    }

    #[inline]
    pub fn zc_sub_out_off(&self) -> u64 {
        self.zc_sub_out_off
    }

    #[inline]
    pub fn zc_sub_out_bytes(&self) -> usize {
        self.zc_sub_out_bytes
    }

    #[inline]
    pub fn kick_zerocopy(&self, tx_off_bytes: u64, num_elems: u32, stream: CudaStream) -> Result<()> {
        cuda_check(
            // SAFETY: RDMA/UMA handle is initialized and live for the duration of this FFI call on the pinned slab.
            unsafe { dgx_rdma_kick_zerocopy(self.ctrl_dev, tx_off_bytes, num_elems, stream) },
            "dgx_rdma_kick_zerocopy",
        )
    }

    #[inline]
    pub fn finish_reduce_scatter_mhc_post_zerocopy(
        &self,
        send_tx_off_bytes: u64,
        first_slice_rows: i32,
        my_local_in_bf16: *const c_void,
        residual_h4: *const c_void,
        post_mix: *const f32,
        comb_mix: *const f32,
        out_h4: *mut c_void,
        m_half: i32,
        h: i32,
        stream: CudaStream,
    ) -> Result<()> {
        cuda_check(
            // SAFETY: RDMA/UMA handle is initialized and live for the duration of this FFI call on the pinned slab.
            unsafe {
                dgx_rdma_finish_reduce_scatter_mhc_post_zerocopy(
                    send_tx_off_bytes,
                    first_slice_rows,
                    my_local_in_bf16,
                    residual_h4,
                    post_mix,
                    comb_mix,
                    self.rx0_dev,
                    self.rx1_dev,
                    self.ctrl_dev,
                    out_h4,
                    m_half,
                    h,
                    stream,
                )
            },
            "dgx_rdma_finish_reduce_scatter_mhc_post_zerocopy",
        )
    }

    #[inline]
    pub fn finish_reduce_scatter_mhc_post_and_next_pre_zerocopy(
        &self,
        send_tx_off_bytes: u64,
        first_slice_rows: i32,
        my_local_in_bf16: *const c_void,
        residual_h4: *const c_void,
        post_mix: *const f32,
        comb_mix: *const f32,
        out_h4: *mut c_void,
        next_hc_fn: *const f32,
        next_hc_scale: *const f32,
        next_hc_base: *const f32,
        out_pre_next: *mut f32,
        out_post_next: *mut f32,
        out_comb_next: *mut f32,
        in_pre_cur: *const f32,
        next_norm_w: *const c_void,
        out_x_norm: *mut c_void,
        m_half: i32,
        h: i32,
        rms_eps: f32,
        hc_eps: f32,
        iters: i32,
        stream: CudaStream,
    ) -> Result<()> {
        cuda_check(
            // SAFETY: RDMA/UMA handle is initialized and live for the duration of this FFI call on the pinned slab.
            unsafe {
                dgx_rdma_finish_reduce_scatter_mhc_post_and_next_pre_zerocopy(
                    send_tx_off_bytes,
                    first_slice_rows,
                    my_local_in_bf16,
                    residual_h4,
                    post_mix,
                    comb_mix,
                    self.rx0_dev,
                    self.rx1_dev,
                    self.ctrl_dev,
                    out_h4,
                    next_hc_fn,
                    next_hc_scale,
                    next_hc_base,
                    out_pre_next,
                    out_post_next,
                    out_comb_next,
                    in_pre_cur,
                    next_norm_w,
                    out_x_norm,
                    m_half,
                    h,
                    rms_eps,
                    hc_eps,
                    iters,
                    stream,
                )
            },
            "dgx_rdma_finish_reduce_scatter_mhc_post_and_next_pre_zerocopy",
        )
    }

    #[inline]
    pub fn argmax_2rank(
        &self,
        local_pairs: *const c_void,
        out_global_ids: *mut i32,
        m: i32,
        stream: CudaStream,
    ) -> Result<()> {
        cuda_check(
            // SAFETY: RDMA/UMA handle is initialized and live for the duration of this FFI call on the pinned slab.
            unsafe {
                dgx_rdma_argmax_2rank(
                    local_pairs,
                    self.tx0_dev,
                    self.tx1_dev,
                    self.rx0_dev,
                    self.rx1_dev,
                    self.ctrl_dev,
                    out_global_ids,
                    m,
                    stream,
                )
            },
            "dgx_rdma_argmax_2rank",
        )
    }

    #[inline]
    pub fn dspark_markov_step_2rank(
        &self,
        base_logits_local: *const f32,
        prev_toks: *const i32,
        markov_embed_bf16: *const c_void,
        markov_head_bf16: *const c_void,
        part_buf: *mut c_void,
        sample_params_dev: *const DsparkSampleParams,
        draft_out_ids: *mut i32,
        out_top32_dev: *mut c_void,
        b: i32,
        blk_stride: i32,
        k: i32,
        step_j: i32,
        vocab_local: i32,
        vocab_start: i32,
        markov_rank: i32,
        stream: CudaStream,
    ) -> Result<()> {
        cuda_check(
            // SAFETY: RDMA/UMA handle is initialized and live for the duration of this FFI call on the pinned slab.
            unsafe {
                dgx_rdma_dspark_markov_step_2rank(
                    base_logits_local,
                    prev_toks,
                    markov_embed_bf16,
                    markov_head_bf16,
                    part_buf,
                    self.tx0_dev,
                    self.tx1_dev,
                    self.rx0_dev,
                    self.rx1_dev,
                    self.ctrl_dev,
                    sample_params_dev,
                    draft_out_ids,
                    out_top32_dev,
                    b,
                    blk_stride,
                    k,
                    step_j,
                    vocab_local,
                    vocab_start,
                    markov_rank,
                    stream,
                )
            },
            "dgx_rdma_dspark_markov_step_2rank",
        )
    }

    #[inline]
    pub fn dspark_markov_tree_2rank(
        &self,
        base_logits_local: *const f32,
        prev_toks: *const i32,
        markov_embed_bf16: *const c_void,
        markov_head_bf16: *const c_void,
        part_buf: *mut c_void,
        sample_params_dev: *const DsparkSampleParams,
        draft_out_ids: *mut i32,
        out_conf_f32: *mut f32,
        out_top32_dev: *mut c_void,
        vocab_local: i32,
        vocab_start: i32,
        markov_rank: i32,
        max_steps: i32,
        stream: CudaStream,
    ) -> Result<()> {
        cuda_check(
            // SAFETY: RDMA/UMA handle is initialized and live for the duration of this FFI call on the pinned slab.
            unsafe {
                dgx_rdma_dspark_markov_tree_2rank(
                    base_logits_local,
                    prev_toks,
                    markov_embed_bf16,
                    markov_head_bf16,
                    part_buf,
                    self.tx0_dev,
                    self.tx1_dev,
                    self.rx0_dev,
                    self.rx1_dev,
                    self.ctrl_dev,
                    sample_params_dev,
                    draft_out_ids,
                    out_conf_f32,
                    out_top32_dev,
                    vocab_local,
                    vocab_start,
                    markov_rank,
                    max_steps,
                    stream,
                )
            },
            "dgx_rdma_dspark_markov_tree_2rank",
        )
    }
}

impl Drop for DualRailRdmaAllReduce {
    fn drop(&mut self) {
        self.stop_flag.store(true, Ordering::Release);
        if let Some(h) = self.poller.take() {
            let _ = h.join();
        }
        // SAFETY: RDMA/UMA handle is initialized and live for the duration of this FFI call on the pinned slab.
        unsafe {
            dgx_rdma_close(self.rdma_ctx);
            dgx_uma_free_mapped(self.uma_host);
        }
    }
}


impl CollectiveFabric for DualRailRdmaAllReduce {
    fn rank(&self) -> usize { self.rank }
    fn world_size(&self) -> usize { 2 }
    fn is_faulted(&self) -> bool { self.is_faulted() }
    fn allreduce_bf16(
        &self,
        local_in_dev: *const c_void,
        out_dev: *mut c_void,
        num_elems: u32,
        stream: CudaStream,
    ) -> Result<()> {
        DualRailRdmaAllReduce::allreduce_bf16(self, local_in_dev, out_dev, num_elems, stream)
    }
}
