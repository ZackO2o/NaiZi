//! 12-Path Cluster Fatal Watchdog for Production Self-Healing (`systemd` clean restart on exit code 2).

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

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

pub struct FatalWatchdog {
    tripped: AtomicBool,
    exit_on_trip: AtomicBool,
    counts: [AtomicU64; FatalFaultKind::COUNT],
    last_reason: Mutex<Option<(FatalFaultKind, String)>>,
}

impl FatalWatchdog {
    pub fn new(exit_on_trip: bool) -> Arc<Self> {
        Arc::new(Self {
            tripped: AtomicBool::new(false),
            exit_on_trip: AtomicBool::new(exit_on_trip),
            counts: std::array::from_fn(|_| AtomicU64::new(0)),
            last_reason: Mutex::new(None),
        })
    }

    pub fn is_tripped(&self) -> bool {
        self.tripped.load(Ordering::Acquire)
    }

    pub fn total_trips(&self) -> u64 {
        self.counts.iter().map(|c| c.load(Ordering::Relaxed)).sum()
    }

    pub fn fault_count(&self, kind: FatalFaultKind) -> u64 {
        self.counts[kind as usize].load(Ordering::Relaxed)
    }

    pub fn last_reason(&self) -> Option<(FatalFaultKind, String)> {
        self.last_reason.lock().ok().and_then(|g| g.clone())
    }

    /// Record a fatal fault; if `exit_on_trip` is true, flushes diagnostics and exits with code 2
    /// so `systemd` cleanly restarts the node pair without hanging clients.
    pub fn trip(&self, kind: FatalFaultKind, detail: impl Into<String>) {
        let msg = detail.into();
        self.counts[kind as usize].fetch_add(1, Ordering::Relaxed);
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
}
