//! Prometheus `GET /metrics` Exposition Endpoint (`text/plain; version=0.0.4`).

use crate::AppState;
use axum::{
    extract::State,
    http::{header, StatusCode},
    response::IntoResponse,
};
use naizi_core::FatalFaultKind;
use naizi_guard::{read_thermal_zone_c, read_uma_mem_available_mib};
use std::fmt::Write as _;
use std::sync::atomic::Ordering;
use std::sync::Arc;

pub(crate) fn render_prometheus_metrics(st: &AppState) -> String {
    let mut out = String::with_capacity(4096);
    let _ = writeln!(out, "# HELP naizi_requests_active Currently active in-flight inference requests.");
    let _ = writeln!(out, "# TYPE naizi_requests_active gauge");
    let _ = writeln!(out, "naizi_requests_active {}", st.active_count.load(Ordering::Relaxed));

    let _ = writeln!(out, "# HELP naizi_requests_waiting Requests waiting in scheduler admission queue.");
    let _ = writeln!(out, "# TYPE naizi_requests_waiting gauge");
    let _ = writeln!(out, "naizi_requests_waiting {}", st.waiting_count.load(Ordering::Relaxed));

    let _ = writeln!(out, "# HELP naizi_requests_total Total inference requests accepted.");
    let _ = writeln!(out, "# TYPE naizi_requests_total counter");
    let _ = writeln!(out, "naizi_requests_total {}", st.req_counter.load(Ordering::Relaxed));

    let _ = writeln!(out, "# HELP naizi_prefix_cache_hits_total Prefix cache hits across L0/L2/L3.");
    let _ = writeln!(out, "# TYPE naizi_prefix_cache_hits_total counter");
    let _ = writeln!(out, "naizi_prefix_cache_hits_total {}", st.prefix_cache_hits.load(Ordering::Relaxed));

    let _ = writeln!(out, "# HELP naizi_prefix_tokens_saved_total Prompt tokens skipped via prefix caching.");
    let _ = writeln!(out, "# TYPE naizi_prefix_tokens_saved_total counter");
    let _ = writeln!(out, "naizi_prefix_tokens_saved_total {}", st.prefix_tokens_saved.load(Ordering::Relaxed));

    let _ = writeln!(out, "# HELP naizi_cow_fork_hits_total Zero-copy CoW slot fork hits.");
    let _ = writeln!(out, "# TYPE naizi_cow_fork_hits_total counter");
    let _ = writeln!(out, "naizi_cow_fork_hits_total {}", st.cow_fork_hits.load(Ordering::Relaxed));

    let _ = writeln!(out, "# HELP naizi_cow_pages_shared_total Total FP4 KV pages shared via CoW.");
    let _ = writeln!(out, "# TYPE naizi_cow_pages_shared_total counter");
    let _ = writeln!(out, "naizi_cow_pages_shared_total {}", st.cow_pages_shared.load(Ordering::Relaxed));

    let _ = writeln!(out, "# HELP naizi_kv_pool_used_pages Active physical FP4 KV pages in L0 pool.");
    let _ = writeln!(out, "# TYPE naizi_kv_pool_used_pages gauge");
    let _ = writeln!(out, "naizi_kv_pool_used_pages {}", st.kv_pool_used_pages.load(Ordering::Relaxed));

    let _ = writeln!(out, "# HELP naizi_kv_pool_total_pages Total physical FP4 KV pages in L0 pool.");
    let _ = writeln!(out, "# TYPE naizi_kv_pool_total_pages gauge");
    let _ = writeln!(out, "naizi_kv_pool_total_pages {}", st.kv_pool_total_pages);

    let _ = writeln!(out, "# HELP naizi_thinking_forced_closes_total Forced </think> closes by ThinkingGuard.");
    let _ = writeln!(out, "# TYPE naizi_thinking_forced_closes_total counter");
    let _ = writeln!(out, "naizi_thinking_forced_closes_total {}", st.thinking_forced_closes.load(Ordering::Relaxed));

    let _ = writeln!(out, "# HELP naizi_loop_breaks_total Repetition/spiral loop breaks triggered.");
    let _ = writeln!(out, "# TYPE naizi_loop_breaks_total counter");
    let _ = writeln!(out, "naizi_loop_breaks_total {}", st.loop_breaks.load(Ordering::Relaxed));

    if let Some(uma) = read_uma_mem_available_mib() {
        let _ = writeln!(out, "# HELP naizi_uma_available_mib Available unified memory headroom in MiB.");
        let _ = writeln!(out, "# TYPE naizi_uma_available_mib gauge");
        let _ = writeln!(out, "naizi_uma_available_mib {}", uma);
    }
    if let Some(tgpu) = read_thermal_zone_c("TGPU", 1) {
        let _ = writeln!(out, "# HELP naizi_gpu_temp_celsius Current GPU thermal zone temperature (C).");
        let _ = writeln!(out, "# TYPE naizi_gpu_temp_celsius gauge");
        let _ = writeln!(out, "naizi_gpu_temp_celsius {:.1}", tgpu);
    }
    if let Some(ref kt) = st.kv_telemetry {
        let _ = writeln!(out, "# TYPE naizi_kv_l2_local_hits_total counter");
        let _ = writeln!(out, "naizi_kv_l2_local_hits_total {}", kt.l2_local_hits.load(Ordering::Relaxed));
        let _ = writeln!(out, "# TYPE naizi_kv_l2_rdma_hits_total counter");
        let _ = writeln!(out, "naizi_kv_l2_rdma_hits_total {}", kt.l2_rdma_hits.load(Ordering::Relaxed));
        let _ = writeln!(out, "# TYPE naizi_kv_l3_nvme_hits_total counter");
        let _ = writeln!(out, "naizi_kv_l3_nvme_hits_total {}", kt.l3_nvme_hits.load(Ordering::Relaxed));
        let _ = writeln!(out, "# TYPE naizi_kv_l2_saves_total counter");
        let _ = writeln!(out, "naizi_kv_l2_saves_total {}", kt.l2_saves.load(Ordering::Relaxed));
    }

    let _ = writeln!(out, "# HELP naizi_watchdog_tripped Whether the 12-path fatal watchdog has tripped (0/1).");
    let _ = writeln!(out, "# TYPE naizi_watchdog_tripped gauge");
    let _ = writeln!(out, "naizi_watchdog_tripped {}", usize::from(st.watchdog.is_tripped()));

    let _ = writeln!(out, "# HELP naizi_watchdog_faults_total Fatal watchdog faults by fault path.");
    let _ = writeln!(out, "# TYPE naizi_watchdog_faults_total counter");
    let all_kinds = [
        FatalFaultKind::CudaXidOrStickyError,
        FatalFaultKind::CudaIllegalAddress,
        FatalFaultKind::CudaOom,
        FatalFaultKind::RdmaPollError,
        FatalFaultKind::RdmaExchangeTimeout,
        FatalFaultKind::WorkerRpcDisconnect,
        FatalFaultKind::KvPoolExhausted,
        FatalFaultKind::UmaCriticalLow,
        FatalFaultKind::ThermalShutdown,
        FatalFaultKind::GraphCaptureFailure,
        FatalFaultKind::EngramIoFailure,
        FatalFaultKind::SchedulerInvariantViolation,
    ];
    for kind in all_kinds {
        let _ = writeln!(
            out,
            "naizi_watchdog_faults_total{{kind=\"{}\"}} {}",
            kind.as_str(),
            st.watchdog.fault_count(kind)
        );
    }
    out
}

pub(crate) async fn metrics_handler(State(st): State<Arc<AppState>>) -> impl IntoResponse {
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "text/plain; version=0.0.4; charset=utf-8")],
        render_prometheus_metrics(&st),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ServerConfig;
    use naizi_core::{FatalWatchdog, ParallelMode};
    use std::sync::atomic::{AtomicBool, AtomicU64};

    fn dummy_state() -> AppState {
        let (req_tx, _rx) = tokio::sync::mpsc::unbounded_channel();
        let model = tokenizers::models::wordlevel::WordLevel::builder().build().unwrap();
        let tokenizer = tokenizers::Tokenizer::new(model);
        AppState {
            cfg: ServerConfig {
                host: "127.0.0.1".into(),
                port: 8100,
                model_name: "DeepSeek-V4.1-Flash".into(),
                enable_dspark: true,
            },
            tokenizer,
            bos_id: 0,
            eos_id: 1,
            image_token_id: 2,
            vision_config: None,
            has_vision: false,
            max_ctx: 1_048_576,
            max_slots: 16,
            parallel_mode: ParallelMode::Tp2,
            world_size: 2,
            has_dspark: true,
            engram_warm: Arc::new(AtomicBool::new(true)),
            req_tx,
            req_counter: AtomicU64::new(42),
            active_count: Arc::new(AtomicU64::new(3)),
            waiting_count: Arc::new(AtomicU64::new(1)),
            thinking_forced_closes: Arc::new(AtomicU64::new(2)),
            loop_breaks: Arc::new(AtomicU64::new(1)),
            prefix_cache_hits: Arc::new(AtomicU64::new(17)),
            prefix_tokens_saved: Arc::new(AtomicU64::new(65536)),
            cow_fork_hits: Arc::new(AtomicU64::new(5)),
            cow_pages_shared: Arc::new(AtomicU64::new(128)),
            kv_pool_used_pages: Arc::new(AtomicU64::new(512)),
            kv_pool_total_pages: 65536,
            kv_telemetry: None,
            watchdog: FatalWatchdog::new(false),
            server_started_at: 1_700_000_000,
        }
    }

    #[test]
    fn prometheus_metrics_exports_gauges_counters_and_all_12_watchdog_paths() {
        let st = dummy_state();
        st.watchdog.trip(FatalFaultKind::RdmaExchangeTimeout, "test timeout");
        let text = render_prometheus_metrics(&st);
        assert!(text.contains("naizi_requests_active 3"));
        assert!(text.contains("naizi_requests_waiting 1"));
        assert!(text.contains("naizi_requests_total 42"));
        assert!(text.contains("naizi_prefix_cache_hits_total 17"));
        assert!(text.contains("naizi_kv_pool_total_pages 65536"));
        assert!(text.contains("naizi_watchdog_tripped 1"));
        assert!(text.contains("naizi_watchdog_faults_total{kind=\"rdma_exchange_timeout\"} 1"));
        assert!(text.contains("naizi_watchdog_faults_total{kind=\"cuda_xid_or_sticky_error\"} 0"));
        assert!(text.contains("naizi_watchdog_faults_total{kind=\"scheduler_invariant_violation\"} 0"));
    }

    #[test]
    fn prometheus_metrics_includes_l2_l3_kv_telemetry_when_enabled() {
        let mut st = dummy_state();
        let kt = Arc::new(naizi_kv::KvStoreTelemetry::default());
        kt.l2_local_hits.store(9, Ordering::Relaxed);
        kt.l3_nvme_hits.store(4, Ordering::Relaxed);
        st.kv_telemetry = Some(kt);
        let text = render_prometheus_metrics(&st);
        assert!(text.contains("naizi_kv_l2_local_hits_total 9"));
        assert!(text.contains("naizi_kv_l3_nvme_hits_total 4"));
    }
}
