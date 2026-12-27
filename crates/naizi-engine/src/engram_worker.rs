//! Asynchronous background Engram `io_uring` + `O_DIRECT` prefetch worker thread.

use naizi_engram::UringEngramEngine;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

const ENGRAM_RECV_TIMEOUT: Duration = Duration::from_secs(120);

pub struct DsparkStats {
    pub prefill_tps: f64,
    pub decode_tps: f64,
    pub mean_accept: f64,
    pub steps: usize,
    pub total_accepted: usize,
    pub mean_draft_ms: f64,
    pub mean_verify_ms: f64,
    pub mean_engram_ms: f64,
}

enum EngramWorkerReq {
    Both(Vec<[i32; 4]>),
    SplitL1L14(Vec<[i32; 4]>),
    WarmL1(Vec<[i32; 4]>),
}

pub(crate) struct AsyncEngramWorker {
    req_tx: std::sync::mpsc::Sender<EngramWorkerReq>,
    resp_rx: std::sync::mpsc::Receiver<([Vec<u16>; 2], f64)>,
    split_rx: std::sync::mpsc::Receiver<Vec<u16>>,
    recycle_tx: std::sync::mpsc::SyncSender<[Vec<u16>; 2]>,
    io_error: Arc<AtomicBool>,
    in_flight: Option<Vec<[i32; 4]>>,
    in_flight_split: Option<Vec<[i32; 4]>>,
}

impl AsyncEngramWorker {
    pub(crate) fn spawn(mut engram: UringEngramEngine) -> anyhow::Result<Self> {
        let (req_tx, req_rx) = std::sync::mpsc::channel::<EngramWorkerReq>();
        let (resp_tx, resp_rx) = std::sync::mpsc::channel::<([Vec<u16>; 2], f64)>();
        let (split_tx, split_rx) = std::sync::mpsc::channel::<Vec<u16>>();
        let (recycle_tx, recycle_rx) = std::sync::mpsc::sync_channel::<[Vec<u16>; 2]>(2);
        let io_error = Arc::new(AtomicBool::new(false));
        let io_err_bg = Arc::clone(&io_error);
        std::thread::Builder::new()
            .name("naizi-engram".to_string())
            .spawn(move || {
                let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    // Pin Engram coordinator to Cortex-X925 big core 15 (3.9 GHz, separate from RDMA core 5 & A725 little core 10)
                    #[cfg(target_os = "linux")]
                    // SAFETY: Valid cpu_set_t passed to sched_setaffinity for current thread (pid=0).
                    unsafe {
                        let mut set: libc::cpu_set_t = std::mem::zeroed();
                        libc::CPU_ZERO(&mut set);
                        libc::CPU_SET(15, &mut set);
                        let _ = libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
                    }
                    engram.ensure_apst_keepalive();
                    while let Ok(req) = req_rx.recv() {
                        engram.set_active_decode(true);
                        match req {
                            EngramWorkerReq::Both(ctx4_batch) => {
                                let t0 = Instant::now();
                                let need = ctx4_batch.len() * 6144;
                                let [mut e0, mut e1] = recycle_rx.try_recv().unwrap_or_else(|_| [Vec::new(), Vec::new()]);
                                e0.resize(need, 0u16);
                                e1.resize(need, 0u16);
                                if let Err(err) = engram.gather_both_layers_bf16(&ctx4_batch, &mut e0, &mut e1) {
                                    eprintln!("[NaiZi Engram] FATAL gather_both_layers_bf16 error: {}", err);
                                    io_err_bg.store(true, Ordering::Release);
                                    e0.fill(0);
                                    e1.fill(0);
                                }
                                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                                engram.set_active_decode(false);
                                if resp_tx.send(([e0, e1], ms)).is_err() {
                                    break;
                                }
                            }
                            EngramWorkerReq::SplitL1L14(ctx4_batch) => {
                                let need = ctx4_batch.len() * 6144;
                                let [mut e0, mut e1] = recycle_rx.try_recv().unwrap_or_else(|_| [Vec::new(), Vec::new()]);
                                e0.resize(need, 0u16);
                                e1.resize(need, 0u16);
                                if let Err(err) = engram.gather_batch_bf16(0, &ctx4_batch, &mut e0) {
                                    eprintln!("[NaiZi Engram] FATAL gather_batch_bf16(L1) error: {}", err);
                                    io_err_bg.store(true, Ordering::Release);
                                    e0.fill(0);
                                }
                                if split_tx.send(e0).is_err() {
                                    engram.set_active_decode(false);
                                    break;
                                }
                                if let Err(err) = engram.gather_batch_bf16(1, &ctx4_batch, &mut e1) {
                                    eprintln!("[NaiZi Engram] FATAL gather_batch_bf16(L14) error: {}", err);
                                    io_err_bg.store(true, Ordering::Release);
                                    e1.fill(0);
                                }
                                engram.set_active_decode(false);
                                if split_tx.send(e1).is_err() {
                                    break;
                                }
                            }
                            EngramWorkerReq::WarmL1(ctx4_batch) => {
                                if let Err(err) = engram.warm_l1_cache(&ctx4_batch) {
                                    eprintln!("[NaiZi Engram] FATAL warm_l1_cache error: {}", err);
                                    io_err_bg.store(true, Ordering::Release);
                                }
                                engram.set_active_decode(false);
                            }
                        }
                    }
                }));
                if res.is_err() {
                    eprintln!("[NaiZi Engram] FATAL: naizi-engram coordinator thread panicked");
                    io_err_bg.store(true, Ordering::Release);
                }
            })
            .map_err(|e| anyhow::anyhow!("Failed spawning naizi-engram prefetch thread: {}", e))?;
        Ok(Self { req_tx, resp_rx, split_rx, recycle_tx, io_error, in_flight: None, in_flight_split: None })
    }

    pub(crate) fn take_io_error(&self) -> bool {
        self.io_error.swap(false, Ordering::AcqRel)
    }

    pub(crate) fn is_prefetched(&self, ctx4: &[[i32; 4]]) -> bool {
        self.in_flight.as_deref() == Some(ctx4)
    }

    fn drain_stale_split(&mut self) {
        if self.in_flight_split.take().is_some() {
            match (
                self.split_rx.recv_timeout(ENGRAM_RECV_TIMEOUT),
                self.split_rx.recv_timeout(ENGRAM_RECV_TIMEOUT),
            ) {
                (Ok(e0), Ok(e1)) => self.recycle([e0, e1]),
                _ => {
                    eprintln!("[NaiZi Engram] FATAL: timeout/disconnect draining stale split prefetch");
                    self.io_error.store(true, Ordering::Release);
                }
            }
        }
    }

    pub(crate) fn prefetch(&mut self, ctx4: Vec<[i32; 4]>) {
        if self.in_flight.is_none() && self.in_flight_split.is_none() && !ctx4.is_empty() {
            if self.req_tx.send(EngramWorkerReq::Both(ctx4.clone())).is_ok() {
                self.in_flight = Some(ctx4);
            }
        }
    }

    pub(crate) fn prefetch_split_l1_l14(&mut self, ctx4: Vec<[i32; 4]>) {
        if self.in_flight.is_none() && self.in_flight_split.is_none() && !ctx4.is_empty() {
            if self.req_tx.send(EngramWorkerReq::SplitL1L14(ctx4.clone())).is_ok() {
                self.in_flight_split = Some(ctx4);
            }
        }
    }

    pub(crate) fn warm_l1_async(&self, ctx4: Vec<[i32; 4]>) {
        if !ctx4.is_empty() && self.in_flight.is_none() && self.in_flight_split.is_none() {
            let _ = self.req_tx.send(EngramWorkerReq::WarmL1(ctx4));
        }
    }

    pub(crate) fn start_split_l1_l14(&mut self, ctx4: Vec<[i32; 4]>) {
        if self.in_flight_split.as_deref() == Some(ctx4.as_slice()) {
            self.in_flight_split = None;
            return;
        }
        self.drain_stale_split();
        if let Some(_pending) = self.in_flight.take() {
            match self.resp_rx.recv_timeout(ENGRAM_RECV_TIMEOUT) {
                Ok((old, _)) => self.recycle(old),
                Err(_) => {
                    eprintln!("[NaiZi Engram] FATAL: timeout/disconnect draining pending prefetch");
                    self.io_error.store(true, Ordering::Release);
                }
            }
        }
        let _ = self.req_tx.send(EngramWorkerReq::SplitL1L14(ctx4));
    }

    pub(crate) fn recv_split_layer(&mut self) -> anyhow::Result<Vec<u16>> {
        self.split_rx.recv_timeout(ENGRAM_RECV_TIMEOUT).map_err(|e| {
            self.io_error.store(true, Ordering::Release);
            anyhow::anyhow!("engram worker timeout/closed during split: {}", e)
        })
    }

    pub(crate) fn recycle(&self, bufs: [Vec<u16>; 2]) {
        if bufs[0].capacity() >= 6144 * 4 {
            let _ = self.recycle_tx.try_send(bufs);
        }
    }

    pub(crate) fn take_or_fetch(&mut self, ctx4: &[[i32; 4]]) -> ([Vec<u16>; 2], f64) {
        let t_wait = Instant::now();
        if self.in_flight_split.as_deref() == Some(ctx4) {
            self.in_flight_split = None;
            if let (Ok(e0), Ok(e1)) = (
                self.split_rx.recv_timeout(ENGRAM_RECV_TIMEOUT),
                self.split_rx.recv_timeout(ENGRAM_RECV_TIMEOUT),
            ) {
                return ([e0, e1], t_wait.elapsed().as_secs_f64() * 1000.0);
            }
            self.io_error.store(true, Ordering::Release);
            return ([Vec::new(), Vec::new()], t_wait.elapsed().as_secs_f64() * 1000.0);
        } else {
            self.drain_stale_split();
        }
        if let Some(pending) = self.in_flight.take() {
            match self.resp_rx.recv_timeout(ENGRAM_RECV_TIMEOUT) {
                Ok(res) => {
                    if pending.as_slice() == ctx4 {
                        return (res.0, t_wait.elapsed().as_secs_f64() * 1000.0);
                    }
                    self.recycle(res.0);
                }
                Err(_) => {
                    eprintln!("[NaiZi Engram] FATAL: timeout/disconnect waiting for prefetched engram");
                    self.io_error.store(true, Ordering::Release);
                    return ([Vec::new(), Vec::new()], t_wait.elapsed().as_secs_f64() * 1000.0);
                }
            }
        }
        if self.req_tx.send(EngramWorkerReq::Both(ctx4.to_vec())).is_err() {
            eprintln!("[NaiZi Engram] Worker channel closed on send");
            self.io_error.store(true, Ordering::Release);
            return ([Vec::new(), Vec::new()], t_wait.elapsed().as_secs_f64() * 1000.0);
        }
        match self.resp_rx.recv_timeout(ENGRAM_RECV_TIMEOUT) {
            Ok((full, _work_ms)) => (full, t_wait.elapsed().as_secs_f64() * 1000.0),
            Err(e) => {
                eprintln!("[NaiZi Engram] FATAL: worker timeout/closed on recv: {}", e);
                self.io_error.store(true, Ordering::Release);
                ([Vec::new(), Vec::new()], t_wait.elapsed().as_secs_f64() * 1000.0)
            }
        }
    }
}

