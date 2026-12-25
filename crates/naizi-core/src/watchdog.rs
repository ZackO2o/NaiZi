//! 12-Path Cluster Fatal Watchdog for Production Self-Healing (`systemd` clean restart on exit code 2).

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Sentinel score emitted by sampling kernels when a row's hidden-state norm or logits are non-finite.
/// Every cross-rank max-reduction keeps the larger score, so a fault on any rank automatically
/// wins and reaches Rank 0 with zero extra collective fields or kernel launches.
pub const FAULT_SCORE_F64: f64 = f64::INFINITY;

/// Per-slot sticky numerical quarantine ledger (zero hot-path overhead, lock-free).
/// Isolates a corrupted/NaN request so it never pollutes shared prefix caches or healthy concurrent slots.
pub struct NaiziSlotQuarantine {
    bits: AtomicU64,
}

impl NaiziSlotQuarantine {
    pub const MAX_SLOTS: usize = 64;

    pub const fn new() -> Self {
        Self {
            bits: AtomicU64::new(0),
        }
    }

    #[inline]
    pub fn is_score_faulted(score: f64) -> bool {
        !(score > -1.0e299 && score < 1.0e300)
    }

    #[inline]
    pub fn row_norm_ok(x_norm: f32) -> bool {
        x_norm.is_finite() && x_norm > 1.0e-30
    }

    #[inline]
    pub fn mark_faulted(&self, slot: usize) {
        if slot < Self::MAX_SLOTS {
            self.bits.fetch_or(1u64 << slot, Ordering::Release);
        }
    }

    #[inline]
    pub fn is_faulted(&self, slot: usize) -> bool {
        slot < Self::MAX_SLOTS && (self.bits.load(Ordering::Acquire) & (1u64 << slot)) != 0
    }

    #[inline]
    pub fn clear(&self, slot: usize) {
        if slot < Self::MAX_SLOTS {
            self.bits.fetch_and(!(1u64 << slot), Ordering::Release);
        }
    }

    /// Quarantined slots are strictly barred from shared prefix cache adoption.
    #[inline]
    pub fn can_adopt_prefix_cache(&self, slot: usize) -> bool {
        !self.is_faulted(slot)
    }
}

impl Default for NaiziSlotQuarantine {
    fn default() -> Self {
        Self::new()
    }
}

/// Grace ARM64 thermal-friendly spin-then-park wait helper.
/// Keeps hot decode bursts in pure spin (`spin_grace_us`, default 500 us) and parks gently
/// during idle gaps (`park_us`, default 2 us) to avoid LPDDR5X coherence heat & GPU clock throttling.
#[derive(Clone, Copy, Debug)]
pub struct NaiziGraceWait {
    spin_grace: Duration,
    park_step: Duration,
}

impl NaiziGraceWait {
    pub fn from_env() -> Self {
        let spin_us = std::env::var("NAIZI_GRACE_SPIN_US")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(500)
            .min(1_000);
        let park_us = std::env::var("NAIZI_GRACE_PARK_US")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(2)
            .clamp(1, 50);
        Self {
            spin_grace: Duration::from_micros(spin_us),
            park_step: Duration::from_micros(park_us),
        }
    }

    #[inline]
    pub fn pause_step(&self, wait_start: Instant) {
        if wait_start.elapsed() < self.spin_grace {
            std::hint::spin_loop();
        } else {
            std::thread::sleep(self.park_step);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum FatalFaultKind {
    CudaXidOrStickyError = 0,
    CudaIllegalAddress = 1,
    CudaOom = 2,
    RdmaPollError = 3,
    RdmaExchangeTimeout = 4,
    WorkerRpcDisconnect = 5,
    KvPoolExhausted = 6,
    UmaCriticalLow = 7,
    ThermalShutdown = 8,
    GraphCaptureFailure = 9,
    EngramIoFailure = 10,
    SchedulerInvariantViolation = 11,
}

impl FatalFaultKind {
    pub const COUNT: usize = 12;

    pub fn as_str(self) -> &'static str {
        match self {
            Self::CudaXidOrStickyError => "cuda_xid_or_sticky_error",
            Self::CudaIllegalAddress => "cuda_illegal_address",
            Self::CudaOom => "cuda_oom",
            Self::RdmaPollError => "rdma_poll_error",
            Self::RdmaExchangeTimeout => "rdma_exchange_timeout",
            Self::WorkerRpcDisconnect => "worker_rpc_disconnect",
            Self::KvPoolExhausted => "kv_pool_exhausted",
            Self::UmaCriticalLow => "uma_critical_low",
            Self::ThermalShutdown => "thermal_shutdown",
            Self::GraphCaptureFailure => "graph_capture_failure",
            Self::EngramIoFailure => "engram_io_failure",
            Self::SchedulerInvariantViolation => "scheduler_invariant_violation",
        }
    }

    /// Classify CUDA/RDMA/RPC error strings into one of the 12 fatal fault paths.
    pub fn classify(err_msg: &str) -> Option<Self> {
        let lower = err_msg.to_ascii_lowercase();
        if lower.contains("uma critical") {
            return Some(Self::UmaCriticalLow);
        }
        if lower.contains("illegal memory access") || lower.contains("misaligned address") {
            return Some(Self::CudaIllegalAddress);
        }
        if lower.contains("out of memory")
            || lower.contains("cudaerrormemoryallocation")
            || lower.contains("cuda oom")
            || lower.contains("oom killer")
        {
            return Some(Self::CudaOom);
        }
        if lower.contains("xid")
            || lower.contains("launch failure")
            || lower.contains("hardware stack error")
            || lower.contains("ecc error")
            || lower.contains("device-side assert")
            || lower.contains("cudastatus")
        {
            return Some(Self::CudaXidOrStickyError);
        }
        if lower.contains("rdma") && (lower.contains("timeout") || lower.contains("timed out")) {
            return Some(Self::RdmaExchangeTimeout);
        }
        if lower.contains("rdma") || lower.contains("ibv_") || lower.contains("wc error") {
            return Some(Self::RdmaPollError);
        }
        if lower.contains("broken pipe")
            || lower.contains("connection reset")
            || lower.contains("unexpected eof")
            || lower.contains("worker rpc")
            || (lower.contains("rank ") && (lower.contains("disconnect") || lower.contains("closed") || lower.contains("failed")))
        {
            return Some(Self::WorkerRpcDisconnect);
        }
        if lower.contains("kv pool exhausted") || lower.contains("no free kv pages") {
            return Some(Self::KvPoolExhausted);
        }
        if lower.contains("thermal") && lower.contains("shutdown") {
            return Some(Self::ThermalShutdown);
        }
        if lower.contains("graph capture") || lower.contains("cudagraph") {
            return Some(Self::GraphCaptureFailure);
        }
        if lower.contains("uring") || lower.contains("engram") {
            return Some(Self::EngramIoFailure);
        }
        if lower.contains("scheduler invariant") || lower.contains("invariant violation") {
            return Some(Self::SchedulerInvariantViolation);
        }
        None
    }
}

/// Progressive thermal-first idle backoff for Grace ARM polling loops (scheduler & RDMA proxy).
/// Yields CPU cores smoothly during idle intervals (`200 us -> 2 ms -> NAIZI_IDLE_BACKOFF_MS`, default 15 ms)
/// to minimize cluster idle power and prevent thermal throttling, waking immediately on any work arrival.
#[derive(Debug, Clone)]
pub struct NaiziThermalBackoff {
    idle_polls: u32,
    deep_sleep_ms: u64,
}

impl NaiziThermalBackoff {
    pub fn from_env() -> Self {
        let deep_sleep_ms = std::env::var("NAIZI_IDLE_BACKOFF_MS")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .map(|v| v.clamp(1, 100))
            .unwrap_or(15);
        Self { idle_polls: 0, deep_sleep_ms }
    }

    pub fn new(deep_sleep_ms: u64) -> Self {
        Self { idle_polls: 0, deep_sleep_ms: deep_sleep_ms.clamp(1, 100) }
    }

    #[inline]
    pub fn reset(&mut self) {
        self.idle_polls = 0;
    }

    #[inline]
    pub fn next_sleep_duration(&mut self) -> std::time::Duration {
        self.idle_polls = self.idle_polls.saturating_add(1);
        if self.idle_polls <= 50 {
            std::time::Duration::from_micros(200)
        } else if self.idle_polls <= 200 {
            std::time::Duration::from_millis(2)
        } else {
            std::time::Duration::from_millis(self.deep_sleep_ms)
        }
    }

    #[inline]
    pub fn sleep_once(&mut self) {
        std::thread::sleep(self.next_sleep_duration());
    }
}

/// Fail-closed RDMA control channel poison latch & 12-path fatal fault watchdog.
pub struct FatalWatchdog {
    tripped: AtomicBool,
    exit_on_trip: AtomicBool,
    /// Fail-closed RDMA control channel poison latch: once poisoned, callers MUST NOT fall back to TCP.
    rdma_ctrl_poisoned: AtomicBool,
    /// Atomic First-Fault code (0 = healthy, 1..=COUNT = first root-cause fault kind, latched via CAS).
    first_fault_code: AtomicU32,
    counts: [AtomicU64; FatalFaultKind::COUNT],
    first_reason: Mutex<Option<(FatalFaultKind, String)>>,
    last_reason: Mutex<Option<(FatalFaultKind, String)>>,
}

impl FatalWatchdog {
    pub fn new(exit_on_trip: bool) -> Arc<Self> {
        Arc::new(Self {
            tripped: AtomicBool::new(false),
            exit_on_trip: AtomicBool::new(exit_on_trip),
            rdma_ctrl_poisoned: AtomicBool::new(false),
            first_fault_code: AtomicU32::new(0),
            counts: std::array::from_fn(|_| AtomicU64::new(0)),
            first_reason: Mutex::new(None),
            last_reason: Mutex::new(None),
        })
    }

    pub fn is_tripped(&self) -> bool {
        self.tripped.load(Ordering::Acquire)
    }

    /// Permanently poison the RDMA control channel (fail-closed: never fall back to out-of-order TCP).
    pub fn poison_rdma_ctrl(&self, detail: impl Into<String>) {
        self.rdma_ctrl_poisoned.store(true, Ordering::Release);
        self.trip(FatalFaultKind::RdmaExchangeTimeout, detail);
    }

    pub fn is_rdma_ctrl_poisoned(&self) -> bool {
        self.rdma_ctrl_poisoned.load(Ordering::Acquire)
    }

    pub fn total_trips(&self) -> u64 {
        self.counts.iter().map(|c| c.load(Ordering::Relaxed)).sum()
    }

    pub fn fault_count(&self, kind: FatalFaultKind) -> u64 {
        self.counts[kind as usize].load(Ordering::Relaxed)
    }

    /// Returns the latched first root-cause fault code (1-indexed), or 0 if healthy.
    pub fn first_fault_code(&self) -> u32 {
        self.first_fault_code.load(Ordering::Acquire)
    }

    /// Returns the preserved first root-cause reason (never overwritten by cascading secondary faults).
    pub fn first_reason(&self) -> Option<(FatalFaultKind, String)> {
        self.first_reason.lock().ok().and_then(|g| g.clone())
    }

    pub fn last_reason(&self) -> Option<(FatalFaultKind, String)> {
        self.last_reason.lock().ok().and_then(|g| g.clone())
    }

    /// Record a fatal fault using atomic CAS to latch the first root cause; if `exit_on_trip` is true,
    /// flushes diagnostics and exits with code 2 for clean systemd recovery.
    pub fn trip(&self, kind: FatalFaultKind, detail: impl Into<String>) {
        let msg = detail.into();
        self.counts[kind as usize].fetch_add(1, Ordering::Relaxed);
        let code = (kind as u32) + 1;
        let latched_first = self
            .first_fault_code
            .compare_exchange(0, code, Ordering::AcqRel, Ordering::Acquire)
            .is_ok();
        if latched_first {
            if let Ok(mut g) = self.first_reason.lock() {
                *g = Some((kind, msg.clone()));
            }
        }
        if let Ok(mut g) = self.last_reason.lock() {
            *g = Some((kind, msg.clone()));
        }
        let first = !self.tripped.swap(true, Ordering::AcqRel);
        if first {
            eprintln!(
                "[NaiZi FATAL WATCHDOG] path={} detail={} — {}",
                kind.as_str(),
                msg,
                if self.exit_on_trip.load(Ordering::Relaxed) {
                    "exiting(2) for clean systemd recovery"
                } else {
                    "tripped (exit disabled)"
                }
            );
            if self.exit_on_trip.load(Ordering::Relaxed) {
                std::process::exit(2);
            }
        }
    }

    /// Inspect an error message; if it matches any fatal fault pattern, trip the watchdog.
    pub fn inspect_and_trip_if_fatal(&self, err_msg: &str) -> bool {
        if let Some(kind) = FatalFaultKind::classify(err_msg) {
            self.trip(kind, err_msg);
            true
        } else {
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn watchdog_classifies_all_12_fault_paths() {
        assert_eq!(
            FatalFaultKind::classify("CUDA illegal memory access at 0x0"),
            Some(FatalFaultKind::CudaIllegalAddress)
        );
        assert_eq!(
            FatalFaultKind::classify("NVRM: Xid 13 graphics exception"),
            Some(FatalFaultKind::CudaXidOrStickyError)
        );
        assert_eq!(
            FatalFaultKind::classify("cudaMalloc failed: out of memory"),
            Some(FatalFaultKind::CudaOom)
        );
        assert_eq!(
            FatalFaultKind::classify("RDMA WC error status=12 on rail 0"),
            Some(FatalFaultKind::RdmaPollError)
        );
        assert_eq!(
            FatalFaultKind::classify("RDMA exchange timeout after 5000ms"),
            Some(FatalFaultKind::RdmaExchangeTimeout)
        );
        assert_eq!(
            FatalFaultKind::classify("Worker RPC failed: broken pipe"),
            Some(FatalFaultKind::WorkerRpcDisconnect)
        );
        assert_eq!(
            FatalFaultKind::classify("KV pool exhausted during prefill"),
            Some(FatalFaultKind::KvPoolExhausted)
        );
        assert_eq!(
            FatalFaultKind::classify("UMA critical headroom < 512 MiB"),
            Some(FatalFaultKind::UmaCriticalLow)
        );
        assert_eq!(
            FatalFaultKind::classify("TGPU thermal shutdown at 95C"),
            Some(FatalFaultKind::ThermalShutdown)
        );
        assert_eq!(
            FatalFaultKind::classify("cudaGraph capture failed"),
            Some(FatalFaultKind::GraphCaptureFailure)
        );
        assert_eq!(
            FatalFaultKind::classify("parallel uring worker 2 failed: -5"),
            Some(FatalFaultKind::EngramIoFailure)
        );
        assert_eq!(
            FatalFaultKind::classify("scheduler invariant violation: slot table corrupted"),
            Some(FatalFaultKind::SchedulerInvariantViolation)
        );
        assert_eq!(FatalFaultKind::classify("benign validation error"), None);
    }

    #[test]
    fn watchdog_inspect_ignores_benign_and_tracks_multiple_fault_paths() {
        let wd = FatalWatchdog::new(false);
        assert!(!wd.inspect_and_trip_if_fatal("HTTP 400 unknown model"));
        assert!(!wd.is_tripped());
        assert_eq!(wd.total_trips(), 0);

        assert!(wd.inspect_and_trip_if_fatal("NVRM: Xid 13 fault"));
        assert!(wd.inspect_and_trip_if_fatal("RDMA exchange timeout 15000ms"));
        assert!(wd.is_tripped());
        assert_eq!(wd.total_trips(), 2);
        assert_eq!(wd.fault_count(FatalFaultKind::CudaXidOrStickyError), 1);
        assert_eq!(wd.fault_count(FatalFaultKind::RdmaExchangeTimeout), 1);
    }

    #[test]
    fn watchdog_records_trip_without_exiting_in_test_mode() {
        let wd = FatalWatchdog::new(false);
        assert!(!wd.is_tripped());
        assert!(wd.inspect_and_trip_if_fatal("RDMA exchange timeout"));
        assert!(wd.is_tripped());
        assert_eq!(wd.fault_count(FatalFaultKind::RdmaExchangeTimeout), 1);
        assert_eq!(wd.total_trips(), 1);
        assert_eq!(wd.last_reason().unwrap().0, FatalFaultKind::RdmaExchangeTimeout);
    }

    #[test]
    fn watchdog_latches_first_fault_cas_and_poisons_rdma_ctrl() {
        let wd = FatalWatchdog::new(false);
        assert_eq!(wd.first_fault_code(), 0);
        assert!(!wd.is_rdma_ctrl_poisoned());

        wd.trip(FatalFaultKind::CudaXidOrStickyError, "root xid 13");
        wd.poison_rdma_ctrl("cascading rdma timeout");

        assert!(wd.is_rdma_ctrl_poisoned());
        assert_eq!(wd.first_reason().unwrap().0, FatalFaultKind::CudaXidOrStickyError);
        assert_eq!(wd.last_reason().unwrap().0, FatalFaultKind::RdmaExchangeTimeout);
        assert_eq!(wd.first_fault_code(), (FatalFaultKind::CudaXidOrStickyError as u32) + 1);
    }

    #[test]
    fn slot_quarantine_isolates_faulted_slots_and_detects_inf_score() {
        let q = NaiziSlotQuarantine::new();
        assert!(NaiziSlotQuarantine::is_score_faulted(FAULT_SCORE_F64));
        assert!(NaiziSlotQuarantine::is_score_faulted(f64::NAN));
        assert!(!NaiziSlotQuarantine::is_score_faulted(12.5));
        assert!(NaiziSlotQuarantine::row_norm_ok(1.0));
        assert!(!NaiziSlotQuarantine::row_norm_ok(f32::NAN));
        assert!(!NaiziSlotQuarantine::row_norm_ok(0.0));

        assert!(q.can_adopt_prefix_cache(3));
        q.mark_faulted(3);
        assert!(q.is_faulted(3));
        assert!(!q.can_adopt_prefix_cache(3));
        assert!(q.can_adopt_prefix_cache(4));
        q.clear(3);
        assert!(q.can_adopt_prefix_cache(3));
    }

    #[test]
    fn thermal_backoff_escalates_and_resets_cleanly() {
        let mut tb = NaiziThermalBackoff::new(15);
        assert_eq!(tb.next_sleep_duration(), std::time::Duration::from_micros(200));
        for _ in 0..50 {
            let _ = tb.next_sleep_duration();
        }
        assert_eq!(tb.next_sleep_duration(), std::time::Duration::from_millis(2));
        for _ in 0..160 {
            let _ = tb.next_sleep_duration();
        }
        assert_eq!(tb.next_sleep_duration(), std::time::Duration::from_millis(15));
        tb.reset();
        assert_eq!(tb.next_sleep_duration(), std::time::Duration::from_micros(200));
    }
}
