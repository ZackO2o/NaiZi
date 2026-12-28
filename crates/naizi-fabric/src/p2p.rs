use crate::rendezvous::{add_port_offset, exchange_endpoints_tcp_pub, rendezvous_ring_endpoints_tcp};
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
    // SAFETY: `cpu_set_t` is zero-initialized POD and `pid=0` targets the calling thread.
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
    pub world_size: usize,
    pub num_rails: usize,
    pub max_payload_bytes: usize,
    uma_host: *mut c_void,
    tx0_dev: *mut c_void,
    tx1_dev: *mut c_void,
    rx0_dev: *mut c_void,
    rx1_dev: *mut c_void,
    rx_next0_dev: *mut c_void,
    rx_next1_dev: *mut c_void,
    rx_opp0_dev: *mut c_void,
    rx_opp1_dev: *mut c_void,
    rs_tx_prev_dev: *mut c_void,
    rs_tx_next_dev: *mut c_void,
    rs_tx_opp_dev: *mut c_void,
    rs_tx_half_bytes: usize,
    zc_sub_out_dev: *mut u16,
    zc_sub_out_off: u64,
    zc_sub_out_bytes: usize,
    ctrl_dev: *mut NaiZiRdmaCtrl,
    rdma_ctx: *mut NaiZiRdmaCtx,
    ring4_ctx: *mut NaiZiRing4Ctx,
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
            unsafe { naizi_uma_alloc_mapped(total_bytes, &mut uma_host, &mut uma_dev) },
            "naizi_uma_alloc_mapped",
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

        let mut local_eps = vec![NaiZiRailEndpoint::default(); num_rails];
        // SAFETY: RDMA/UMA handle is initialized and live for the duration of this FFI call on the pinned slab.
        let rdma_ctx = unsafe {
            naizi_rdma_open(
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
            unsafe { naizi_uma_free_mapped(uma_host) };
            bail!("naizi_rdma_open failed for rails {:?}", rail_devs);
        }

        let remote_eps = match exchange_endpoints_tcp_pub(rank, master_addr, &local_eps) {
            Ok(v) => v,
            Err(e) => {
                unsafe {
                    naizi_rdma_close(rdma_ctx);
                    naizi_uma_free_mapped(uma_host);
                }
                return Err(e);
            }
        };
        // SAFETY: RDMA/UMA handle is initialized and live for the duration of this FFI call on the pinned slab.
        let rc = unsafe { naizi_rdma_connect(rdma_ctx, remote_eps.as_ptr()) };
        if rc != 0 {
            unsafe {
                naizi_rdma_close(rdma_ctx);
                naizi_uma_free_mapped(uma_host);
            }
            bail!("naizi_rdma_connect failed with code {}", rc);
        }

        //Second tiny TCP sync ensures both QPs are in RTS before any RDMA_WRITE fires
        let sync_res = add_port_offset(master_addr, 1)
            .and_then(|addr| exchange_endpoints_tcp_pub(rank, &addr, &local_eps[..1]));
        if let Err(e) = sync_res {
            unsafe {
                naizi_rdma_close(rdma_ctx);
                naizi_uma_free_mapped(uma_host);
            }
            return Err(e);
        }

        // SAFETY: Pointer and FFI invariants are upheld by the owning struct's lifecycle and bounds checks.
        let ctrl_host = unsafe { (uma_host as *mut u8).add(ctrl_off) as *mut NaiZiRdmaCtrl };
        let ctrl_dev = unsafe { (uma_dev as *mut u8).add(ctrl_off) as *mut NaiZiRdmaCtrl };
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
        let deep_idle_ms: u64 = std::env::var("NAIZI_RDMA_IDLE_MS")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .map(|v| v.clamp(1, 20))
            .unwrap_or(2);
        let poller = thread::Builder::new()
            .name("naizi-rdma-poller".to_string())
            .spawn(move || {
                pin_current_thread_to_core(poller_core);
                let ctrl_send = ctrl_send;
                let ctx_send = ctx_send;
                // SAFETY: Pointer and FFI invariants are upheld by the owning struct's lifecycle and bounds checks.
                let ctrl = unsafe { &*ctrl_send.0 };
                let ctx = ctx_send.0;
                let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let mut next_seq: u32 = 1;
                    let mut last_active = std::time::Instant::now();
                    let mut idle_spins: u32 = 0;
                    while !stop_clone.load(Ordering::Relaxed) {
                        let req = ctrl.gpu_req_seq.load(Ordering::Acquire);
                        if req != u32::MAX && (req.wrapping_sub(next_seq) as i32) >= 0 {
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
                            let ret = unsafe { naizi_rdma_exchange(ctx, tx_off, slot, bytes, next_seq) };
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
                        } else if last_active.elapsed() < Duration::from_millis(500) {
                            thread::sleep(Duration::from_micros(250));
                        } else if last_active.elapsed() < Duration::from_secs(10) {
                            thread::sleep(Duration::from_millis(deep_idle_ms));
                        } else if last_active.elapsed() < Duration::from_secs(30) {
                            thread::sleep(Duration::from_millis(deep_idle_ms.max(25)));
                        } else {
                            // Tier-3 deep idle backoff (>30s idle -> 20 wakeups/s, ~0% idle CPU, 0.00% active penalty).
                            thread::sleep(Duration::from_millis(deep_idle_ms.max(50)));
                        }
                    }
                }));
                if res.is_err() {
                    faulted_clone.store(true, Ordering::Release);
                    ctrl.rdma_done_seq.store(u32::MAX, Ordering::Release);
                    let msg = "naizi-rdma-poller thread panicked".to_string();
                    eprintln!("[NaiZi RDMA] FATAL: {}", msg);
                    if let Some(ref wd) = wd_clone {
                        wd.trip(FatalFaultKind::RdmaPollError, msg);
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
            world_size: 2,
            num_rails,
            max_payload_bytes,
            uma_host,
            tx0_dev,
            tx1_dev,
            rx0_dev,
            rx1_dev,
            rx_next0_dev: std::ptr::null_mut(),
            rx_next1_dev: std::ptr::null_mut(),
            rx_opp0_dev: std::ptr::null_mut(),
            rx_opp1_dev: std::ptr::null_mut(),
            rs_tx_prev_dev: std::ptr::null_mut(),
            rs_tx_next_dev: std::ptr::null_mut(),
            rs_tx_opp_dev: std::ptr::null_mut(),
            rs_tx_half_bytes: 0,
            zc_sub_out_dev,
            zc_sub_out_off: zc_off as u64,
            zc_sub_out_bytes: zc_slab_bytes,
            ctrl_dev,
            rdma_ctx,
            ring4_ctx: std::ptr::null_mut(),
            stop_flag,
            faulted,
            watchdog,
            poller: Some(poller),
        })
    }

    /// Initialize 4-Node Switchless Dual-Rail 800GbE Bidirectional Ring (`TP4/EP4`).
    /// Opens `num_rails` (2 × 200GbE) to `prev = (rank+3)%4` and `num_rails` (2 × 200GbE) to `next = (rank+1)%4`.
    pub fn init_ring4_with_watchdog(
        rank: usize,
        master_addr: &str,
        prev_devs: &[String],
        prev_gids: &[i32],
        next_devs: &[String],
        next_gids: &[i32],
        max_payload_bytes: usize,
        poller_core: usize,
        watchdog: Option<Arc<FatalWatchdog>>,
    ) -> Result<Self> {
        if rank >= 4 {
            bail!("NaiZi Ring4 TP4 expects rank 0..3, got {}", rank);
        }
        let num_rails = prev_devs.len();
        if num_rails == 0 || num_rails > 2 || next_devs.len() != num_rails {
            bail!(
                "Ring4 prev_devs ({}) and next_devs ({}) must both have 1 or 2 rails",
                prev_devs.len(),
                next_devs.len()
            );
        }

        let buf_align = if max_payload_bytes >= 2 * 1024 * 1024 { 2 * 1024 * 1024 } else { 4096 };
        let buf_sz = align_up(max_payload_bytes, buf_align);
        let tx0_off = 0usize;
        let tx1_off = buf_sz;
        let rx_prev0_off = buf_sz * 2;
        let rx_prev1_off = buf_sz * 3;
        let rx_next0_off = buf_sz * 4;
        let rx_next1_off = buf_sz * 5;
        let rx_opp0_off = buf_sz * 6;
        let rx_opp1_off = buf_sz * 7;
        let rs_tx_prev_off = buf_sz * 8;
        let rs_tx_next_off = buf_sz * 9;
        let rs_tx_opp_off = buf_sz * 10;
        // Slots 11..14 hold dedicated ping-pong relay_prev[0/1] & relay_next[0/1] for 0-race 800GbE RS 2-hop!
        let ctrl_off = align_up(buf_sz * 15, 4096);
        let total_bytes = align_up(ctrl_off + 4096, buf_align);

        let mut uma_host: *mut c_void = std::ptr::null_mut();
        let mut uma_dev: *mut c_void = std::ptr::null_mut();
        cuda_check(
            // SAFETY: Allocates coherent mapped UMA slab for GPU + ConnectX-7 NICs.
            unsafe { naizi_uma_alloc_mapped(total_bytes, &mut uma_host, &mut uma_dev) },
            "naizi_uma_alloc_mapped (ring4)",
        )?;
        // SAFETY: Newly allocated slab of `total_bytes` is owned exclusively here.
        unsafe {
            std::ptr::write_bytes(uma_host as *mut u8, 0, total_bytes);
        }

        let c_prev: Result<Vec<CString>> = prev_devs.iter().map(|s| CString::new(s.as_str()).map_err(Into::into)).collect();
        let c_next: Result<Vec<CString>> = next_devs.iter().map(|s| CString::new(s.as_str()).map_err(Into::into)).collect();
        let c_prev = c_prev?;
        let c_next = c_next?;
        let p_ptrs: Vec<*const libc::c_char> = c_prev.iter().map(|s| s.as_ptr()).collect();
        let n_ptrs: Vec<*const libc::c_char> = c_next.iter().map(|s| s.as_ptr()).collect();
        let p_gids: Vec<i32> = if prev_gids.len() == num_rails { prev_gids.to_vec() } else { vec![-1i32; num_rails] };
        let n_gids: Vec<i32> = if next_gids.len() == num_rails { next_gids.to_vec() } else { vec![-1i32; num_rails] };

        let mut out_prev_eps = vec![NaiZiRailEndpoint::default(); num_rails];
        let mut out_next_eps = vec![NaiZiRailEndpoint::default(); num_rails];
        // SAFETY: All pointers and offsets are valid inside the mapped UMA slab.
        let ring4_ctx = unsafe {
            naizi_ring4_open(
                rank as i32,
                num_rails as i32,
                p_ptrs.as_ptr(),
                p_gids.as_ptr(),
                n_ptrs.as_ptr(),
                n_gids.as_ptr(),
                uma_host,
                total_bytes,
                rx_prev0_off,
                rx_prev1_off,
                rx_next0_off,
                rx_next1_off,
                rx_opp0_off,
                rx_opp1_off,
                out_prev_eps.as_mut_ptr(),
                out_next_eps.as_mut_ptr(),
            )
        };
        if ring4_ctx.is_null() {
            // SAFETY: Free mapped slab on open failure.
            unsafe { naizi_uma_free_mapped(uma_host) };
            bail!("naizi_ring4_open failed for prev={:?} next={:?}", prev_devs, next_devs);
        }

        // rendezvous_ring_endpoints_tcp layout: slot 0 = to_next, slot 1 = to_prev
        let mut local_pair = Vec::with_capacity(num_rails * 2);
        local_pair.extend_from_slice(&out_next_eps);
        local_pair.extend_from_slice(&out_prev_eps);
        let remote_pair = match rendezvous_ring_endpoints_tcp(rank, 4, num_rails, master_addr, &local_pair) {
            Ok(v) => v,
            Err(e) => {
                // SAFETY: Clean up Ring-4 RDMA handle and mapped UMA slab on rendezvous failure.
                unsafe {
                    naizi_ring4_close(ring4_ctx);
                    naizi_uma_free_mapped(uma_host);
                }
                return Err(e);
            }
        };
        let remote_next_eps = &remote_pair[0..num_rails];
        let remote_prev_eps = &remote_pair[num_rails..2 * num_rails];

        // SAFETY: Connects both prev and next Dual-Rail QPs to matched ring neighbors.
        let rc = unsafe { naizi_ring4_connect(ring4_ctx, remote_prev_eps.as_ptr(), remote_next_eps.as_ptr()) };
        if rc != 0 {
            // SAFETY: Clean up handles on connect failure.
            unsafe {
                naizi_ring4_close(ring4_ctx);
                naizi_uma_free_mapped(uma_host);
            }
            bail!("naizi_ring4_connect failed with code {}", rc);
        }

        // Synchronized 4-rank RTS barrier before any RDMA_WRITE fires
        let sync_res = add_port_offset(master_addr, 1)
            .and_then(|addr| rendezvous_ring_endpoints_tcp(rank, 4, num_rails, &addr, &local_pair));
        if let Err(e) = sync_res {
            // SAFETY: Clean up handles on post-connect barrier failure.
            unsafe {
                naizi_ring4_close(ring4_ctx);
                naizi_uma_free_mapped(uma_host);
            }
            return Err(e);
        }

        // SAFETY: Offsets lie strictly within `total_bytes`.
        let ctrl_host = unsafe { (uma_host as *mut u8).add(ctrl_off) as *mut NaiZiRdmaCtrl };
        let ctrl_dev = unsafe { (uma_dev as *mut u8).add(ctrl_off) as *mut NaiZiRdmaCtrl };
        unsafe {
            (*ctrl_host).gpu_req_tx_off.store(u64::MAX, Ordering::Relaxed);
        }
        // SAFETY: All 8 ring buffer device pointers lie within the mapped UMA slab.
        let tx0_dev = unsafe { (uma_dev as *mut u8).add(tx0_off) as *mut c_void };
        let tx1_dev = unsafe { (uma_dev as *mut u8).add(tx1_off) as *mut c_void };
        let rx0_dev = unsafe { (uma_dev as *mut u8).add(rx_prev0_off) as *mut c_void };
        let rx1_dev = unsafe { (uma_dev as *mut u8).add(rx_prev1_off) as *mut c_void };
        let rx_next0_dev = unsafe { (uma_dev as *mut u8).add(rx_next0_off) as *mut c_void };
        let rx_next1_dev = unsafe { (uma_dev as *mut u8).add(rx_next1_off) as *mut c_void };
        let rx_opp0_dev = unsafe { (uma_dev as *mut u8).add(rx_opp0_off) as *mut c_void };
        let rx_opp1_dev = unsafe { (uma_dev as *mut u8).add(rx_opp1_off) as *mut c_void };
        let rs_tx_prev_dev = unsafe { (uma_dev as *mut u8).add(rs_tx_prev_off) as *mut c_void };
        let rs_tx_next_dev = unsafe { (uma_dev as *mut u8).add(rs_tx_next_off) as *mut c_void };
        let rs_tx_opp_dev = unsafe { (uma_dev as *mut u8).add(rs_tx_opp_off) as *mut c_void };

        let stop_flag = Arc::new(AtomicBool::new(false));
        let stop_clone = Arc::clone(&stop_flag);
        let faulted = Arc::new(AtomicBool::new(false));
        let faulted_clone = Arc::clone(&faulted);
        let wd_clone = watchdog.clone();
        let ctx_send = SendPtr(ring4_ctx);
        let ctrl_send = SendPtr(ctrl_host);

        let always_spin = std::env::var("NAIZI_RDMA_ALWAYS_SPIN")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        let deep_idle_ms: u64 = std::env::var("NAIZI_RDMA_IDLE_MS")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .map(|v| v.clamp(1, 20))
            .unwrap_or(2);
        let poller = thread::Builder::new()
            .name("naizi-ring4-poller".to_string())
            .spawn(move || {
                pin_current_thread_to_core(poller_core);
                #[cfg(target_os = "linux")]
                {
                    let rt_prio = std::env::var("NAIZI_RING4_RT_PRIO")
                        .ok()
                        .and_then(|s| s.trim().parse::<i32>().ok())
                        .unwrap_or(10);
                    if rt_prio > 0 {
                        let param = libc::sched_param { sched_priority: rt_prio.clamp(1, 50) };
                        // Best-effort SCHED_FIFO to prevent OS preemption jitter on 200GbE Ring-4 polls.
                        unsafe {
                            let _ = libc::sched_setscheduler(0, libc::SCHED_FIFO, &param);
                        }
                    }
                }
                let ctrl_send = ctrl_send;
                let ctx_send = ctx_send;
                // SAFETY: `ctrl_host` and `ring4_ctx` remain alive until after `poller.join()` in `Drop`.
                let ctrl = unsafe { &*ctrl_send.0 };
                let ctx = ctx_send.0;
                let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let mut next_seq: u32 = 1;
                    let mut last_active = std::time::Instant::now();
                    let mut idle_spins: u32 = 0;
                    while !stop_clone.load(Ordering::Relaxed) {
                        let req = ctrl.gpu_req_seq.load(Ordering::Acquire);
                        if req != u32::MAX && (req.wrapping_sub(next_seq) as i32) >= 0 {
                            idle_spins = 0;
                            let req_raw = ctrl.gpu_req_elems.load(Ordering::Relaxed);
                            let is_large = (req_raw & NAIZI_RING4_OP_LARGE_AR) != 0;
                            let is_rs2hop = (req_raw & NAIZI_RING4_OP_RS_2HOP) != 0;
                            let is_rs_dblbuf = (req_raw & NAIZI_RING4_OP_RS_DBLBUF) != 0;
                            let elems = req_raw & !(NAIZI_RING4_OP_LARGE_AR | NAIZI_RING4_OP_RS_2HOP | NAIZI_RING4_OP_RS_DBLBUF);
                            let slot = next_seq & 1;
                            let tx_off = if slot != 0 { tx1_off } else { tx0_off };
                            let rx_p_off = if slot != 0 { rx_prev1_off } else { rx_prev0_off };
                            let seq_tag = ((next_seq & 0x0FFF_FFFF).max(1)) * 8;
                            // SAFETY: `ring4_ctx` is live and UMA offsets are bounds-checked by max_payload_bytes.
                            let ret = unsafe {
                                if is_rs2hop {
                                    let rs_half_off = if is_rs_dblbuf && slot != 0 { buf_sz / 2 } else { 0 };
                                    naizi_ring4_reduce_scatter_2hop(
                                        ctx,
                                        rs_tx_prev_off + rs_half_off,
                                        rs_tx_next_off + rs_half_off,
                                        rs_tx_opp_off + rs_half_off,
                                        slot,
                                        elems * 2,
                                        seq_tag,
                                    )
                                } else if is_large {
                                    naizi_ring4_allreduce_large_bf16(
                                        ctx, tx_off, rx_prev0_off, rx_next0_off, elems, seq_tag,
                                    )
                                } else {
                                    naizi_ring4_exchange_2hop(ctx, tx_off, rx_p_off, slot, elems * 2, seq_tag)
                                }
                            };
                            if ret != 0 {
                                faulted_clone.store(true, Ordering::Release);
                                ctrl.rdma_done_seq.store(u32::MAX, Ordering::Release);
                                let kind = if ret == -7 {
                                    FatalFaultKind::RdmaExchangeTimeout
                                } else {
                                    FatalFaultKind::RdmaPollError
                                };
                                let msg = format!(
                                    "Ring4 RDMA poller error {} at seq={} large={} elems={}",
                                    ret, next_seq, is_large, elems
                                );
                                eprintln!("[NaiZi Ring4] FATAL: {}", msg);
                                if let Some(ref wd) = wd_clone {
                                    wd.trip(kind, msg);
                                }
                                break;
                            }
                            ctrl.rdma_done_seq.store(next_seq, Ordering::Release);
                            next_seq = next_seq.wrapping_add(1);
                            last_active = std::time::Instant::now();
                        } else if always_spin || idle_spins < 65_536 {
                            idle_spins = idle_spins.saturating_add(1);
                            std::hint::spin_loop();
                        } else if last_active.elapsed() < Duration::from_millis(120) {
                            idle_spins = 0;
                            std::hint::spin_loop();
                        } else if last_active.elapsed() < Duration::from_millis(500) {
                            thread::sleep(Duration::from_micros(250));
                        } else if last_active.elapsed() < Duration::from_secs(10) {
                            thread::sleep(Duration::from_millis(deep_idle_ms));
                        } else if last_active.elapsed() < Duration::from_secs(30) {
                            thread::sleep(Duration::from_millis(deep_idle_ms.max(25)));
                        } else {
                            // Tier-3 deep idle backoff (>30s idle -> 20 wakeups/s, ~0% idle CPU, 0.00% active penalty).
                            thread::sleep(Duration::from_millis(deep_idle_ms.max(50)));
                        }
                    }
                }));
                if res.is_err() {
                    faulted_clone.store(true, Ordering::Release);
                    ctrl.rdma_done_seq.store(u32::MAX, Ordering::Release);
                    let msg = "naizi-ring4-poller thread panicked".to_string();
                    eprintln!("[NaiZi Ring4] FATAL: {}", msg);
                    if let Some(ref wd) = wd_clone {
                        wd.trip(FatalFaultKind::RdmaPollError, msg);
                    }
                }
            })?;

        eprintln!(
            "[NaiZi Ring4] Rank {}/4 READY (prev={:?}, next={:?}, 800GbE/node, max_payload={} MiB, poller_core={})",
            rank,
            prev_devs,
            next_devs,
            max_payload_bytes / (1024 * 1024),
            poller_core
        );

        Ok(Self {
            rank,
            world_size: 4,
            num_rails,
            max_payload_bytes,
            uma_host,
            tx0_dev,
            tx1_dev,
            rx0_dev,
            rx1_dev,
            rx_next0_dev,
            rx_next1_dev,
            rx_opp0_dev,
            rx_opp1_dev,
            rs_tx_prev_dev,
            rs_tx_next_dev,
            rs_tx_opp_dev,
            rs_tx_half_bytes: buf_sz / 2,
            zc_sub_out_dev: std::ptr::null_mut(),
            zc_sub_out_off: 0,
            zc_sub_out_bytes: 0,
            ctrl_dev,
            rdma_ctx: std::ptr::null_mut(),
            ring4_ctx,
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
    fn check_healthy(&self) -> Result<()> {
        if self.is_faulted() {
            bail!("RDMA fabric is faulted (rank={} world_size={})", self.rank, self.world_size);
        }
        Ok(())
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
        self.check_healthy()?;
        let max_elems = ((self.max_payload_bytes / 2) & !7usize).max(8);
        if self.world_size == 4 {
            return cuda_check(
                // SAFETY: Ring4 UMA slab and device pointers are live for this call.
                unsafe {
                    naizi_ring4_allreduce_bf16(
                        local_in_dev,
                        self.tx0_dev,
                        self.tx1_dev,
                        self.rx0_dev,
                        self.rx1_dev,
                        self.rx_next0_dev,
                        self.rx_next1_dev,
                        self.rx_opp0_dev,
                        self.rx_opp1_dev,
                        self.ctrl_dev,
                        out_dev,
                        num_elems,
                        max_elems as u32,
                        stream,
                    )
                },
                "naizi_ring4_allreduce_bf16",
            );
        }
        let total = num_elems as usize;
        let mut off = 0usize;
        while off < total {
            let chunk = (total - off).min(max_elems);
            cuda_check(
                // SAFETY: RDMA/UMA handle is initialized and live for the duration of this FFI call on the pinned slab.
                unsafe {
                    naizi_rdma_allreduce_bf16(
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
                "naizi_rdma_allreduce_bf16",
            )?;
            off += chunk;
        }
        Ok(())
    }

    #[inline]
    pub fn allgather_bf16_4rank(
        &self,
        local_in_bf16: *const c_void,
        out_all_bf16: *mut c_void,
        chunk_elems: u32,
        stream: CudaStream,
    ) -> Result<()> {
        self.check_healthy()?;
        cuda_check(
            // SAFETY: Ring4 UMA slab and output buffer [4 * chunk_elems] are live.
            unsafe {
                naizi_ring4_allgather_bf16(
                    local_in_bf16,
                    out_all_bf16,
                    self.tx0_dev,
                    self.tx1_dev,
                    self.rx0_dev,
                    self.rx1_dev,
                    self.rx_next0_dev,
                    self.rx_next1_dev,
                    self.rx_opp0_dev,
                    self.rx_opp1_dev,
                    self.ctrl_dev,
                    self.rank as i32,
                    chunk_elems,
                    stream,
                )
            },
            "naizi_ring4_allgather_bf16",
        )
    }

    #[inline]
    pub fn allgather_qkv_unpack_norm_rope_4rank(
        &self,
        local_in_bf16: *const c_void,
        q_norm_bf16: *const c_void,
        kv_norm_bf16: *const c_void,
        positions: *const i32,
        freqs32: *const f32,
        qr_out_bf16: *mut c_void,
        kv_out_bf16: *mut c_void,
        m: i32,
        n_qa: i32,
        eps: f32,
        stream: CudaStream,
    ) -> Result<()> {
        self.check_healthy()?;
        cuda_check(
            // SAFETY: Ring4 UMA slabs and Q/KV buffers are live for the active CUDA stream.
            unsafe {
                naizi_ring4_allgather_qkv_unpack_norm_rope_bf16(
                    local_in_bf16,
                    self.tx0_dev,
                    self.tx1_dev,
                    self.rx0_dev,
                    self.rx1_dev,
                    self.rx_next0_dev,
                    self.rx_next1_dev,
                    self.rx_opp0_dev,
                    self.rx_opp1_dev,
                    self.ctrl_dev,
                    q_norm_bf16,
                    kv_norm_bf16,
                    positions,
                    freqs32,
                    qr_out_bf16,
                    kv_out_bf16,
                    self.rank as i32,
                    m,
                    n_qa,
                    eps,
                    stream,
                )
            },
            "naizi_ring4_allgather_qkv_unpack_norm_rope_bf16",
        )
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
        self.check_healthy()?;
        cuda_check(
            // SAFETY: RDMA/UMA handle is initialized and live for the duration of this FFI call on the pinned slab.
            unsafe {
                naizi_rdma_allgather_bf16_mxfp8(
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
            "naizi_rdma_allgather_bf16_mxfp8",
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
        self.check_healthy()?;
        cuda_check(
            // SAFETY: RDMA/UMA handle is initialized and live for the duration of this FFI call on the pinned slab.
            unsafe {
                naizi_rdma_allgather_mxfp8_plus_raw_begin(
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
            "naizi_rdma_allgather_mxfp8_plus_raw_begin",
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
        self.check_healthy()?;
        cuda_check(
            // SAFETY: RDMA/UMA handle is initialized and live for the duration of this FFI call on the pinned slab.
            unsafe {
                naizi_rdma_allgather_mxfp8_plus_raw_finish(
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
            "naizi_rdma_allgather_mxfp8_plus_raw_finish",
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
        self.check_healthy()?;
        if self.world_size == 4 {
            return cuda_check(
                // SAFETY: Ring4 UMA slab and device pointers are live for this call.
                unsafe {
                    naizi_ring4_allreduce_mhc_post_and_pre_norm_small(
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
                        self.rx_next0_dev,
                        self.rx_next1_dev,
                        self.rx_opp0_dev,
                        self.rx_opp1_dev,
                        self.ctrl_dev,
                        out_h4,
                        out_x_norm,
                        m,
                        h,
                        rms_eps,
                        stream,
                    )
                },
                "naizi_ring4_allreduce_mhc_post_and_pre_norm_small",
            );
        }
        cuda_check(
            // SAFETY: RDMA/UMA handle is initialized and live for the duration of this FFI call on the pinned slab.
            unsafe {
                naizi_rdma_allreduce_mhc_post_and_pre_norm_small(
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
            "naizi_rdma_allreduce_mhc_post_and_pre_norm_small",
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
        self.check_healthy()?;
        if self.world_size == 4 {
            let max_elems = ((self.max_payload_bytes / 2) & !7usize).max(8) as u32;
            return cuda_check(
                // SAFETY: Ring4 UMA slab and device pointers are live for this call.
                unsafe {
                    naizi_ring4_allreduce_mhc_post(
                        local_in,
                        if input_is_f32 { 1 } else { 0 },
                        residual_h4,
                        post_mix,
                        comb_mix,
                        self.tx0_dev,
                        self.tx1_dev,
                        self.rx0_dev,
                        self.rx1_dev,
                        self.rx_next0_dev,
                        self.rx_next1_dev,
                        self.rx_opp0_dev,
                        self.rx_opp1_dev,
                        self.ctrl_dev,
                        out_h4,
                        m,
                        h,
                        max_elems,
                        stream,
                    )
                },
                "naizi_ring4_allreduce_mhc_post",
            );
        }
        cuda_check(
            // SAFETY: RDMA/UMA handle is initialized and live for the duration of this FFI call on the pinned slab.
            unsafe {
                naizi_rdma_allreduce_mhc_post(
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
            "naizi_rdma_allreduce_mhc_post",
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
        self.check_healthy()?;
        if self.world_size == 4 {
            let max_elems = ((self.max_payload_bytes / 2) & !7usize).max(8) as u32;
            return cuda_check(
                // SAFETY: Ring4 UMA slab and device pointers are live for this call.
                unsafe {
                    naizi_ring4_allreduce_mhc_post_and_next_pre(
                        local_in,
                        if input_is_f32 { 1 } else { 0 },
                        residual_h4,
                        post_mix,
                        comb_mix,
                        self.tx0_dev,
                        self.tx1_dev,
                        self.rx0_dev,
                        self.rx1_dev,
                        self.rx_next0_dev,
                        self.rx_next1_dev,
                        self.rx_opp0_dev,
                        self.rx_opp1_dev,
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
                        max_elems,
                        stream,
                    )
                },
                "naizi_ring4_allreduce_mhc_post_and_next_pre",
            );
        }
        cuda_check(
            // SAFETY: RDMA/UMA handle is initialized and live for the duration of this FFI call on the pinned slab.
            unsafe {
                naizi_rdma_allreduce_mhc_post_and_next_pre(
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
            "naizi_rdma_allreduce_mhc_post_and_next_pre",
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
        self.check_healthy()?;
        cuda_check(
            // SAFETY: RDMA/UMA handle is initialized and live for the duration of this FFI call on the pinned slab.
            unsafe {
                naizi_rdma_allreduce_engram_gate_add(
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
            "naizi_rdma_allreduce_engram_gate_add",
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
        self.check_healthy()?;
        cuda_check(
            // SAFETY: RDMA/UMA handle is initialized and live for the duration of this FFI call on the pinned slab.
            unsafe {
                naizi_rdma_allgather_i32(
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
            "naizi_rdma_allgather_i32",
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
        self.check_healthy()?;
        let max_elems = ((self.max_payload_bytes / 2) & !7usize).max(8);
        let total = num_elems as usize;
        let mut off = 0usize;
        while off < total {
            let chunk = (total - off).min(max_elems);
            cuda_check(
                // SAFETY: RDMA/UMA handle is initialized and live for the duration of this FFI call on the pinned slab.
                unsafe {
                    naizi_rdma_allgather_bf16(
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
                "naizi_rdma_allgather_bf16",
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
        self.check_healthy()?;
        cuda_check(
            // SAFETY: RDMA/UMA handle is initialized and live for the duration of this FFI call on the pinned slab.
            unsafe {
                naizi_rdma_reduce_scatter_mhc_post(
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
            "naizi_rdma_reduce_scatter_mhc_post",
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
        self.check_healthy()?;
        cuda_check(
            // SAFETY: RDMA/UMA handle is initialized and live for the duration of this FFI call on the pinned slab.
            unsafe {
                naizi_rdma_reduce_scatter_mhc_post_and_next_pre(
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
            "naizi_rdma_reduce_scatter_mhc_post_and_next_pre",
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
        self.check_healthy()?;
        cuda_check(
            // SAFETY: RDMA/UMA handle is initialized and live for the duration of this FFI call on the pinned slab.
            unsafe { naizi_rdma_kick_zerocopy(self.ctrl_dev, tx_off_bytes, num_elems, stream) },
            "naizi_rdma_kick_zerocopy",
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
        self.check_healthy()?;
        cuda_check(
            // SAFETY: RDMA/UMA handle is initialized and live for the duration of this FFI call on the pinned slab.
            unsafe {
                naizi_rdma_finish_reduce_scatter_mhc_post_zerocopy(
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
            "naizi_rdma_finish_reduce_scatter_mhc_post_zerocopy",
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
        self.check_healthy()?;
        cuda_check(
            // SAFETY: RDMA/UMA handle is initialized and live for the duration of this FFI call on the pinned slab.
            unsafe {
                naizi_rdma_finish_reduce_scatter_mhc_post_and_next_pre_zerocopy(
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
            "naizi_rdma_finish_reduce_scatter_mhc_post_and_next_pre_zerocopy",
        )
    }

    #[inline]
    pub fn allgather_4buf_4rank_begin(
        &self,
        in0: *const c_void, b0: u32,
        in1: *const c_void, b1: u32,
        in2: *const c_void, b2: u32,
        in3: *const c_void, b3: u32,
        stream: CudaStream,
    ) -> Result<()> {
        self.check_healthy()?;
        cuda_check(
            // SAFETY: Ring4 UMA slab and 4 input device buffers are live and 16B-aligned.
            unsafe {
                naizi_ring4_allgather_4buf_begin(
                    in0, b0, in1, b1, in2, b2, in3, b3,
                    self.tx0_dev, self.tx1_dev, self.ctrl_dev, stream,
                )
            },
            "naizi_ring4_allgather_4buf_begin",
        )
    }

    #[inline]
    pub fn allgather_4buf_4rank_finish(
        &self,
        in0: *const c_void, b0: u32, out0: *mut c_void,
        in1: *const c_void, b1: u32, out1: *mut c_void,
        in2: *const c_void, b2: u32, out2: *mut c_void,
        in3: *const c_void, b3: u32, out3: *mut c_void,
        stream: CudaStream,
    ) -> Result<()> {
        self.check_healthy()?;
        cuda_check(
            // SAFETY: Ring4 UMA slab and 4 input/output device buffers are live and 16B-aligned.
            unsafe {
                naizi_ring4_allgather_4buf_finish(
                    in0, b0, out0, in1, b1, out1, in2, b2, out2, in3, b3, out3,
                    self.rx0_dev, self.rx1_dev,
                    self.rx_next0_dev, self.rx_next1_dev,
                    self.rx_opp0_dev, self.rx_opp1_dev,
                    self.ctrl_dev, self.rank as i32, stream,
                )
            },
            "naizi_ring4_allgather_4buf_finish",
        )
    }

    #[inline]
    pub fn allgather_4buf_4rank(
        &self,
        in0: *const c_void, b0: u32, out0: *mut c_void,
        in1: *const c_void, b1: u32, out1: *mut c_void,
        in2: *const c_void, b2: u32, out2: *mut c_void,
        in3: *const c_void, b3: u32, out3: *mut c_void,
        stream: CudaStream,
    ) -> Result<()> {
        self.check_healthy()?;
        cuda_check(
            // SAFETY: Ring4 UMA slab and 4 input/output device buffers are live and 16B-aligned.
            unsafe {
                naizi_ring4_allgather_4buf(
                    in0, b0, out0, in1, b1, out1, in2, b2, out2, in3, b3, out3,
                    self.tx0_dev, self.tx1_dev,
                    self.rx0_dev, self.rx1_dev,
                    self.rx_next0_dev, self.rx_next1_dev,
                    self.rx_opp0_dev, self.rx_opp1_dev,
                    self.ctrl_dev, self.rank as i32, stream,
                )
            },
            "naizi_ring4_allgather_4buf",
        )
    }

    #[inline]
    pub fn ag_tx_ptrs_and_ctrl(&self) -> (*mut c_void, *mut c_void, *const NaiZiRdmaCtrl) {
        (self.tx0_dev, self.tx1_dev, self.ctrl_dev as *const NaiZiRdmaCtrl)
    }

    #[inline]
    pub fn ag_rx_ptrs_and_ctrl(
        &self,
    ) -> (*const c_void, *const c_void, *const c_void, *const c_void, *const c_void, *const c_void, *const c_void) {
        (
            self.rx0_dev as *const c_void,
            self.rx1_dev as *const c_void,
            self.rx_next0_dev as *const c_void,
            self.rx_next1_dev as *const c_void,
            self.rx_opp0_dev as *const c_void,
            self.rx_opp1_dev as *const c_void,
            self.ctrl_dev as *const c_void,
        )
    }

    #[inline]
    pub fn rs_tx_ptrs_and_ctrl(&self) -> (*mut c_void, *mut c_void, *mut c_void, *const c_void, usize) {
        (
            self.rs_tx_prev_dev,
            self.rs_tx_next_dev,
            self.rs_tx_opp_dev,
            self.ctrl_dev as *const c_void,
            self.rs_tx_half_bytes,
        )
    }

    #[inline]
    pub fn rs_mxfp8_signal_only(&self, rows: i32, h: i32, stream: CudaStream) -> Result<()> {
        self.check_healthy()?;
        cuda_check(
            // SAFETY: Ring4 UMA ctrl block is live for this call.
            unsafe { naizi_ring4_rs_mxfp8_signal_only(self.ctrl_dev, rows, h, stream) },
            "naizi_ring4_rs_mxfp8_signal_only",
        )
    }

    #[inline]
    pub fn rs_bf16_signal_only(&self, rows: i32, h: i32, stream: CudaStream) -> Result<()> {
        cuda_check(
            // SAFETY: Ring4 UMA ctrl block is live for this call.
            unsafe { naizi_ring4_rs_bf16_signal_only(self.ctrl_dev, rows, h, stream) },
            "naizi_ring4_rs_bf16_signal_only",
        )
    }

    #[inline]
    pub fn rs_mxfp8_wait_only(&self, stream: CudaStream) -> Result<()> {
        self.check_healthy()?;
        cuda_check(
            // SAFETY: Ring4 UMA ctrl block is live for this call.
            unsafe { naizi_ring4_rs_mxfp8_wait_only(self.ctrl_dev, stream) },
            "naizi_ring4_rs_mxfp8_wait_only",
        )
    }

    #[inline]
    pub fn rs_mxfp8_mhc_post_slice(
        &self,
        my_local_bf16: *const c_void,
        shared_my_bf16: *const c_void,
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
        out_x_fp8: *mut u8,
        out_x_fp8_sf: *mut u8,
        fp8_row_off: i32,
        skip_bf16_x: i32,
        rows: i32,
        h: i32,
        rms_eps: f32,
        hc_eps: f32,
        iters: i32,
        slot_xor: i32,
        stream: CudaStream,
    ) -> Result<()> {
        self.check_healthy()?;
        cuda_check(
            // SAFETY: Ring4 UMA slab and device pointers are live for this call.
            unsafe {
                naizi_ring4_rs_mxfp8_mhc_post_slice(
                    my_local_bf16, shared_my_bf16, residual_h4, post_mix, comb_mix,
                    self.rx0_dev, self.rx1_dev,
                    self.rx_next0_dev, self.rx_next1_dev,
                    self.rx_opp0_dev, self.rx_opp1_dev,
                    self.ctrl_dev, out_h4,
                    next_hc_fn, next_hc_scale, next_hc_base,
                    out_pre_next, out_post_next, out_comb_next,
                    in_pre_cur, next_norm_w, out_x_norm,
                    out_x_fp8, out_x_fp8_sf, fp8_row_off, skip_bf16_x,
                    rows, h, rms_eps, hc_eps, iters, slot_xor, stream,
                )
            },
            "naizi_ring4_rs_mxfp8_mhc_post_slice",
        )
    }

    #[inline]
    pub fn rs_bf16_mhc_post_slice(
        &self,
        my_local_bf16: *const c_void,
        shared_my_bf16: *const c_void,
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
        out_x_fp8: *mut u8,
        out_x_fp8_sf: *mut u8,
        fp8_row_off: i32,
        skip_bf16_x: i32,
        rows: i32,
        h: i32,
        rms_eps: f32,
        hc_eps: f32,
        iters: i32,
        slot_xor: i32,
        stream: CudaStream,
    ) -> Result<()> {
        cuda_check(
            // SAFETY: Ring4 UMA slab and device pointers are live for this call.
            unsafe {
                naizi_ring4_rs_bf16_mhc_post_slice(
                    my_local_bf16, shared_my_bf16, residual_h4, post_mix, comb_mix,
                    self.rx0_dev, self.rx1_dev,
                    self.rx_next0_dev, self.rx_next1_dev,
                    self.rx_opp0_dev, self.rx_opp1_dev,
                    self.ctrl_dev, out_h4,
                    next_hc_fn, next_hc_scale, next_hc_base,
                    out_pre_next, out_post_next, out_comb_next,
                    in_pre_cur, next_norm_w, out_x_norm,
                    out_x_fp8, out_x_fp8_sf, fp8_row_off, skip_bf16_x,
                    rows, h, rms_eps, hc_eps, iters, slot_xor, stream,
                )
            },
            "naizi_ring4_rs_bf16_mhc_post_slice",
        )
    }

    #[inline]
    pub fn reduce_scatter_4rank_mhc_post_and_next_pre(
        &self,
        local_all_bf16: *const c_void,
        shared_my_bf16: *const c_void,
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
        m_q: i32,
        h: i32,
        rms_eps: f32,
        hc_eps: f32,
        iters: i32,
        stream: CudaStream,
    ) -> Result<()> {
        self.check_healthy()?;
        let max_elems = ((self.max_payload_bytes / 2) & !7usize).max(8) as u32;
        cuda_check(
            // SAFETY: Ring4 UMA slab and device pointers are live for this SP4 Reduce-Scatter call.
            unsafe {
                naizi_ring4_reduce_scatter_mhc_post_and_next_pre(
                    local_all_bf16, shared_my_bf16, residual_h4, post_mix, comb_mix,
                    self.rs_tx_prev_dev, self.rs_tx_next_dev, self.rs_tx_opp_dev,
                    self.rx0_dev, self.rx1_dev,
                    self.rx_next0_dev, self.rx_next1_dev,
                    self.rx_opp0_dev, self.rx_opp1_dev,
                    self.ctrl_dev, out_h4,
                    next_hc_fn, next_hc_scale, next_hc_base,
                    out_pre_next, out_post_next, out_comb_next,
                    in_pre_cur, next_norm_w, out_x_norm,
                    self.rank as i32, m_q, h, rms_eps, hc_eps, iters, max_elems, stream,
                )
            },
            "naizi_ring4_reduce_scatter_mhc_post_and_next_pre",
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
        self.check_healthy()?;
        if self.world_size == 4 {
            return cuda_check(
                // SAFETY: Ring4 UMA slab and device pointers are live for this call.
                unsafe {
                    naizi_ring4_argmax_4rank(
                        local_pairs,
                        self.tx0_dev,
                        self.tx1_dev,
                        self.rx0_dev,
                        self.rx1_dev,
                        self.rx_next0_dev,
                        self.rx_next1_dev,
                        self.rx_opp0_dev,
                        self.rx_opp1_dev,
                        self.ctrl_dev,
                        out_global_ids,
                        m,
                        stream,
                    )
                },
                "naizi_ring4_argmax_4rank",
            );
        }
        cuda_check(
            // SAFETY: RDMA/UMA handle is initialized and live for the duration of this FFI call on the pinned slab.
            unsafe {
                naizi_rdma_argmax_2rank(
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
            "naizi_rdma_argmax_2rank",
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
        self.check_healthy()?;
        if self.world_size == 4 {
            return cuda_check(
                // SAFETY: Ring4 UMA slab and device pointers are live for this call.
                unsafe {
                    naizi_ring4_dspark_markov_step_4rank(
                        base_logits_local,
                        prev_toks,
                        markov_embed_bf16,
                        markov_head_bf16,
                        part_buf,
                        self.tx0_dev,
                        self.tx1_dev,
                        self.rx0_dev,
                        self.rx1_dev,
                        self.rx_next0_dev,
                        self.rx_next1_dev,
                        self.rx_opp0_dev,
                        self.rx_opp1_dev,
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
                "naizi_ring4_dspark_markov_step_4rank",
            );
        }
        cuda_check(
            // SAFETY: RDMA/UMA handle is initialized and live for the duration of this FFI call on the pinned slab.
            unsafe {
                naizi_rdma_dspark_markov_step_2rank(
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
            "naizi_rdma_dspark_markov_step_2rank",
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
        self.check_healthy()?;
        if self.world_size == 4 {
            return cuda_check(
                // SAFETY: Ring4 UMA slab and device pointers are live for this call.
                unsafe {
                    naizi_ring4_dspark_markov_tree_4rank(
                        base_logits_local,
                        prev_toks,
                        markov_embed_bf16,
                        markov_head_bf16,
                        part_buf,
                        self.tx0_dev,
                        self.tx1_dev,
                        self.rx0_dev,
                        self.rx1_dev,
                        self.rx_next0_dev,
                        self.rx_next1_dev,
                        self.rx_opp0_dev,
                        self.rx_opp1_dev,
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
                "naizi_ring4_dspark_markov_tree_4rank",
            );
        }
        cuda_check(
            // SAFETY: RDMA/UMA handle is initialized and live for the duration of this FFI call on the pinned slab.
            unsafe {
                naizi_rdma_dspark_markov_tree_2rank(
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
            "naizi_rdma_dspark_markov_tree_2rank",
        )
    }
}

impl Drop for DualRailRdmaAllReduce {
    fn drop(&mut self) {
        self.stop_flag.store(true, Ordering::Release);
        if let Some(h) = self.poller.take() {
            let _ = h.join();
        }
        // SAFETY: RDMA/UMA handles are initialized and live until drop.
        unsafe {
            if !self.ring4_ctx.is_null() {
                naizi_ring4_close(self.ring4_ctx);
            }
            if !self.rdma_ctx.is_null() {
                naizi_rdma_close(self.rdma_ctx);
            }
            if !self.uma_host.is_null() {
                naizi_uma_free_mapped(self.uma_host);
            }
        }
    }
}


impl CollectiveFabric for DualRailRdmaAllReduce {
    fn rank(&self) -> usize { self.rank }
    fn world_size(&self) -> usize { self.world_size }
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

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_fabric(faulted: bool) -> DualRailRdmaAllReduce {
        DualRailRdmaAllReduce {
            rank: 0,
            world_size: 2,
            num_rails: 2,
            max_payload_bytes: 1024,
            uma_host: std::ptr::null_mut(),
            tx0_dev: std::ptr::null_mut(),
            tx1_dev: std::ptr::null_mut(),
            rx0_dev: std::ptr::null_mut(),
            rx1_dev: std::ptr::null_mut(),
            rx_next0_dev: std::ptr::null_mut(),
            rx_next1_dev: std::ptr::null_mut(),
            rx_opp0_dev: std::ptr::null_mut(),
            rx_opp1_dev: std::ptr::null_mut(),
            rs_tx_prev_dev: std::ptr::null_mut(),
            rs_tx_next_dev: std::ptr::null_mut(),
            rs_tx_opp_dev: std::ptr::null_mut(),
            rs_tx_half_bytes: 0,
            zc_sub_out_dev: std::ptr::null_mut(),
            zc_sub_out_off: 0,
            zc_sub_out_bytes: 0,
            ctrl_dev: std::ptr::null_mut(),
            rdma_ctx: std::ptr::null_mut(),
            ring4_ctx: std::ptr::null_mut(),
            stop_flag: Arc::new(AtomicBool::new(true)),
            faulted: Arc::new(AtomicBool::new(faulted)),
            watchdog: None,
            poller: None,
        }
    }

    #[test]
    fn faulted_fabric_fails_fast_before_gpu_launch() {
        let healthy = dummy_fabric(false);
        assert!(healthy.check_healthy().is_ok());
        let broken = dummy_fabric(true);
        let err = broken
            .allreduce_bf16(std::ptr::null(), std::ptr::null_mut(), 16, std::ptr::null_mut())
            .unwrap_err();
        assert!(err.to_string().contains("RDMA fabric is faulted"));
    }
}
