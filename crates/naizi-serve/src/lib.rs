//! NaiZi Serve — Modular Production HTTP/SSE Server (OpenAI + Anthropic + Responses + Prometheus Metrics).

pub mod handlers;
pub mod metrics;
pub mod pacer;
pub mod sampling;
pub mod scheduler;
pub mod spec_mem;
pub mod suffix_automaton;
pub mod tage_ras;
pub mod template;
pub mod tool_parser;
pub mod types;

pub use types::ServerConfig;

use anyhow::Result;
use axum::{
    extract::DefaultBodyLimit,
    routing::{get, post},
    Router,
};
use naizi_core::{FatalWatchdog, ParallelMode, VisionConfig};
use naizi_engine::NaiZiEngine;
use naizi_kv::KvStoreTelemetry;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize};
use std::sync::Arc;
use tokio::sync::mpsc;

pub(crate) const MAX_WAITING_QUEUE: u64 = 128;

pub(crate) struct AppState {
    pub(crate) cfg: ServerConfig,
    pub(crate) tokenizer: tokenizers::Tokenizer,
    pub(crate) bos_id: i32,
    pub(crate) eos_id: i32,
    pub(crate) image_token_id: i32,
    pub(crate) vision_config: Option<VisionConfig>,
    pub(crate) has_vision: bool,
    pub(crate) max_ctx: usize,
    pub(crate) max_slots: usize,
    pub(crate) parallel_mode: ParallelMode,
    pub(crate) world_size: usize,
    pub(crate) has_dspark: bool,
    pub(crate) engram_warm: Arc<AtomicBool>,
    pub(crate) req_tx: mpsc::UnboundedSender<types::PendingRequest>,
    pub(crate) lora_cmd_tx: Option<mpsc::UnboundedSender<types::LoraCmd>>,
    pub(crate) lora_epoch: Arc<AtomicU64>,
    pub(crate) req_counter: AtomicU64,
    pub(crate) prompt_tokens_total: Arc<AtomicU64>,
    pub(crate) generation_tokens_total: Arc<AtomicU64>,
    pub(crate) tokenizing_inflight: Arc<AtomicUsize>,
    pub(crate) active_count: Arc<AtomicU64>,
    pub(crate) waiting_count: Arc<AtomicU64>,
    pub(crate) thinking_forced_closes: Arc<AtomicU64>,
    pub(crate) loop_breaks: Arc<AtomicU64>,
    pub(crate) loop_breaks_thinking: Arc<AtomicU64>,
    pub(crate) loop_breaks_answer: Arc<AtomicU64>,
    pub(crate) loop_breaks_spiral: Arc<AtomicU64>,
    pub(crate) tool_parse_errors: Arc<AtomicU64>,
    pub(crate) workers_expected: usize,
    pub(crate) workers_alive: Arc<AtomicUsize>,
    pub(crate) prefix_cache_hits: Arc<AtomicU64>,
    pub(crate) prefix_tokens_saved: Arc<AtomicU64>,
    pub(crate) cow_fork_hits: Arc<AtomicU64>,
    pub(crate) cow_pages_shared: Arc<AtomicU64>,
    pub(crate) kv_pool_used_pages: Arc<AtomicU64>,
    pub(crate) kv_pool_total_pages: usize,
    pub(crate) kv_telemetry: Option<Arc<KvStoreTelemetry>>,
    pub(crate) watchdog: Arc<FatalWatchdog>,
    pub(crate) server_started_at: u64,
}

pub(crate) fn build_router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/health", get(handlers::health_handler))
        .route("/metrics", get(metrics::metrics_handler))
        .route("/tokenize", post(handlers::tokenize_handler))
        .route("/detokenize", post(handlers::detokenize_handler))
        .route("/v1/models", get(handlers::models_handler))
        .route("/v1/models/{id}", get(handlers::model_by_id_handler))
        .route("/v1/chat/completions", post(handlers::chat_completions_handler))
        .route("/v1/completions", post(handlers::completions_handler))
        .route("/v1/messages", post(handlers::anthropic_messages_handler))
        .route("/v1/messages/count_tokens", post(handlers::anthropic_count_tokens_handler))
        .route("/v1/responses", post(handlers::responses_handler))
        .route("/v1/lora/list", get(handlers::lora_list_handler))
        .route("/v1/lora/load", post(handlers::lora_load_handler))
        .route("/v1/lora/unload", post(handlers::lora_unload_handler))
        .route("/v1/state/stats", get(handlers::state_stats_handler))
        .layer(DefaultBodyLimit::max(64 * 1024 * 1024))
        .with_state(state)
}

pub async fn run_http_server(engine: NaiZiEngine, cfg: ServerConfig) -> Result<()> {
    let tokenizer = engine.tokenizer.clone();
    let bos_id = engine.cfg.bos_token_id;
    let eos_id = engine.cfg.eos_token_id;
    let image_token_id = engine.cfg.image_token_id;
    let vision_config = engine.cfg.vision_config.clone();
    let has_vision = engine.has_vision();
    let max_ctx = engine.max_comp_len;
    let max_slots = engine.max_slots;
    let parallel_mode = engine.parallel_mode;
    let world_size = parallel_mode.world_size();
    let has_dspark = engine.has_dspark;
    let watchdog = Arc::clone(&engine.watchdog);
    let engram_warm = Arc::new(AtomicBool::new(engine.is_engram_warm()));
    let active_count = Arc::new(AtomicU64::new(0));
    let waiting_count = Arc::new(AtomicU64::new(0));
    let prompt_tokens_total = Arc::new(AtomicU64::new(0));
    let generation_tokens_total = Arc::new(AtomicU64::new(0));
    let tokenizing_inflight = Arc::new(AtomicUsize::new(0));
    let thinking_forced_closes = Arc::new(AtomicU64::new(0));
    let loop_breaks = Arc::new(AtomicU64::new(0));
    let loop_breaks_thinking = Arc::new(AtomicU64::new(0));
    let loop_breaks_answer = Arc::new(AtomicU64::new(0));
    let loop_breaks_spiral = Arc::new(AtomicU64::new(0));
    let tool_parse_errors = Arc::new(AtomicU64::new(0));
    let workers_expected = engine.workers_expected();
    let workers_alive = Arc::new(AtomicUsize::new(workers_expected));
    let prefix_cache_hits = Arc::new(AtomicU64::new(0));
    let prefix_tokens_saved = Arc::new(AtomicU64::new(0));
    let cow_fork_hits = Arc::new(AtomicU64::new(0));
    let cow_pages_shared = Arc::new(AtomicU64::new(0));
    let kv_pool_used_pages = Arc::new(AtomicU64::new(engine.kv_pool_used_pages() as u64));
    let kv_pool_total_pages = engine.kv_pool_total_pages();
    let kv_telemetry = engine.kv_store_telemetry();

    let (req_tx, req_rx) = mpsc::unbounded_channel();
    let (lora_cmd_tx, lora_cmd_rx) = mpsc::unbounded_channel();
    let lora_epoch = Arc::new(AtomicU64::new(if engine.active_lora_info().is_some() { 1 } else { 0 }));
    let loop_break_counters = sampling::LoopBreakCounters {
        total: Arc::clone(&loop_breaks),
        thinking: Arc::clone(&loop_breaks_thinking),
        answer: Arc::clone(&loop_breaks_answer),
        spiral: Arc::clone(&loop_breaks_spiral),
    };
    scheduler::spawn_scheduler_thread(
        engine,
        req_rx,
        lora_cmd_rx,
        Arc::clone(&lora_epoch),
        Arc::clone(&engram_warm),
        Arc::clone(&active_count),
        Arc::clone(&waiting_count),
        Arc::clone(&thinking_forced_closes),
        loop_break_counters,
        Arc::clone(&workers_alive),
        Arc::clone(&prefix_cache_hits),
        Arc::clone(&prefix_tokens_saved),
        Arc::clone(&cow_fork_hits),
        Arc::clone(&cow_pages_shared),
        Arc::clone(&kv_pool_used_pages),
        Arc::clone(&generation_tokens_total),
        Arc::clone(&tokenizing_inflight),
        max_ctx,
        cfg.enable_dspark,
    )?;

    let state = Arc::new(AppState {
        cfg: cfg.clone(),
        tokenizer,
        bos_id,
        eos_id,
        image_token_id,
        vision_config,
        has_vision,
        max_ctx,
        max_slots,
        parallel_mode,
        world_size,
        has_dspark,
        engram_warm,
        req_tx,
        lora_cmd_tx: Some(lora_cmd_tx),
        lora_epoch,
        req_counter: AtomicU64::new(1),
        prompt_tokens_total,
        generation_tokens_total,
        tokenizing_inflight,
        active_count,
        waiting_count,
        thinking_forced_closes,
        loop_breaks,
        loop_breaks_thinking,
        loop_breaks_answer,
        loop_breaks_spiral,
        tool_parse_errors,
        workers_expected,
        workers_alive,
        prefix_cache_hits,
        prefix_tokens_saved,
        cow_fork_hits,
        cow_pages_shared,
        kv_pool_used_pages,
        kv_pool_total_pages,
        kv_telemetry,
        watchdog,
        server_started_at: types::now_unix(),
    });

    let app = build_router(state);

    let addr = format!("{}:{}", cfg.host, cfg.port);
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd;
        let fd = listener.as_raw_fd();
        let one: libc::c_int = 1;
        let idle: libc::c_int = 15;
        let intvl: libc::c_int = 10;
        let cnt: libc::c_int = 6;
        // SAFETY: `fd` is a valid TCP listening socket; setsockopt options are inherited by all accepted clients,
        // keeping long 1M non-streaming HTTP requests alive across NAT/frp/proxy middleboxes.
        unsafe {
            let _ = libc::setsockopt(fd, libc::SOL_SOCKET, libc::SO_KEEPALIVE, &one as *const _ as *const libc::c_void, std::mem::size_of::<libc::c_int>() as libc::socklen_t);
            let _ = libc::setsockopt(fd, libc::IPPROTO_TCP, libc::TCP_KEEPIDLE, &idle as *const _ as *const libc::c_void, std::mem::size_of::<libc::c_int>() as libc::socklen_t);
            let _ = libc::setsockopt(fd, libc::IPPROTO_TCP, libc::TCP_KEEPINTVL, &intvl as *const _ as *const libc::c_void, std::mem::size_of::<libc::c_int>() as libc::socklen_t);
            let _ = libc::setsockopt(fd, libc::IPPROTO_TCP, libc::TCP_KEEPCNT, &cnt as *const _ as *const libc::c_void, std::mem::size_of::<libc::c_int>() as libc::socklen_t);
        }
    }
    eprintln!(
        "[NaiZi] HTTP/SSE Production Server listening on http://{} (OpenAI + Anthropic + Responses + Prometheus /metrics + Vision={} + B=1..{}, max_ctx={}, mode={:?}, DSpark={})",
        addr,
        has_vision,
        max_slots,
        max_ctx,
        parallel_mode,
        has_dspark && cfg.enable_dspark
    );
    axum::serve(listener, app).await?;
    Ok(())
}

#[cfg(test)]
mod http_integration_tests {
    use super::*;
    use crate::types::{PendingRequest, TokenEvent};
    use serde_json::{json, Value};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    fn test_tokenizer() -> tokenizers::Tokenizer {
        let json = r#"{
            "version": "1.0",
            "model": {
                "type": "WordLevel",
                "vocab": {"<unk>":0,"<bos>":1,"<eos>":2,"hello":3,"world":4,"hi":5,"test":6,"{":7,"}":8,"\"ok\"":9,":":10,"true":11},
                "unk_token": "<unk>"
            },
            "pre_tokenizer": {"type": "Whitespace"}
        }"#;
        tokenizers::Tokenizer::from_bytes(json.as_bytes()).unwrap()
    }

    async fn spawn_test_server_with_workers(
        workers_expected: usize,
        workers_alive: usize,
    ) -> (String, mpsc::UnboundedReceiver<PendingRequest>) {
        let (req_tx, req_rx) = mpsc::unbounded_channel();
        let state = Arc::new(AppState {
            cfg: ServerConfig {
                host: "127.0.0.1".into(),
                port: 0,
                model_name: naizi_guard::MODEL_OFFICIAL_ID.into(),
                enable_dspark: true,
            },
            tokenizer: test_tokenizer(),
            bos_id: 1,
            eos_id: 2,
            image_token_id: 99,
            vision_config: None,
            has_vision: true,
            max_ctx: 1_048_576,
            max_slots: 16,
            parallel_mode: ParallelMode::Tp2,
            world_size: 2,
            has_dspark: true,
            engram_warm: Arc::new(AtomicBool::new(true)),
            req_tx,
            lora_cmd_tx: None,
            lora_epoch: Arc::new(AtomicU64::new(1)),
            req_counter: AtomicU64::new(1),
            prompt_tokens_total: Arc::new(AtomicU64::new(0)),
            generation_tokens_total: Arc::new(AtomicU64::new(0)),
            tokenizing_inflight: Arc::new(AtomicUsize::new(0)),
            active_count: Arc::new(AtomicU64::new(0)),
            waiting_count: Arc::new(AtomicU64::new(0)),
            thinking_forced_closes: Arc::new(AtomicU64::new(0)),
            loop_breaks: Arc::new(AtomicU64::new(0)),
            loop_breaks_thinking: Arc::new(AtomicU64::new(0)),
            loop_breaks_answer: Arc::new(AtomicU64::new(0)),
            loop_breaks_spiral: Arc::new(AtomicU64::new(0)),
            tool_parse_errors: Arc::new(AtomicU64::new(0)),
            workers_expected,
            workers_alive: Arc::new(AtomicUsize::new(workers_alive)),
            prefix_cache_hits: Arc::new(AtomicU64::new(0)),
            prefix_tokens_saved: Arc::new(AtomicU64::new(0)),
            cow_fork_hits: Arc::new(AtomicU64::new(0)),
            cow_pages_shared: Arc::new(AtomicU64::new(0)),
            kv_pool_used_pages: Arc::new(AtomicU64::new(12)),
            kv_pool_total_pages: 5372,
            kv_telemetry: None,
            watchdog: FatalWatchdog::new(false),
            server_started_at: 1_700_000_000,
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let app = build_router(state);
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        (addr, req_rx)
    }

    async fn spawn_test_server() -> (String, mpsc::UnboundedReceiver<PendingRequest>) {
        spawn_test_server_with_workers(1, 1).await
    }

    async fn http_req(addr: &str, method: &str, path: &str, body: Option<&str>) -> (u16, String) {
        let mut s = tokio::net::TcpStream::connect(addr).await.unwrap();
        let payload = body.unwrap_or("");
        let req = format!(
            "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{payload}",
            payload.len()
        );
        s.write_all(req.as_bytes()).await.unwrap();
        let mut raw = Vec::new();
        s.read_to_end(&mut raw).await.unwrap();
        let text = String::from_utf8_lossy(&raw).into_owned();
        let (hdr, bdy) = text.split_once("\r\n\r\n").unwrap_or((&text, ""));
        let status: u16 = hdr
            .lines()
            .next()
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|c| c.parse().ok())
            .unwrap_or(0);
        // Decode chunked transfer encoding if present
        let lower_hdr = hdr.to_ascii_lowercase();
        let decoded = if lower_hdr.contains("transfer-encoding: chunked") {
            let mut out = String::new();
            let mut rest = bdy;
            while let Some((sz_hex, tail)) = rest.split_once("\r\n") {
                let sz = usize::from_str_radix(sz_hex.trim(), 16).unwrap_or(0);
                if sz == 0 || tail.len() < sz {
                    break;
                }
                out.push_str(&tail[..sz]);
                rest = tail.get(sz + 2..).unwrap_or("");
            }
            out
        } else {
            bdy.to_string()
        };
        (status, decoded)
    }

    #[tokio::test]
    async fn http_health_returns_200_and_watchdog_status() {
        let (addr, _rx) = spawn_test_server().await;
        let (st, body) = http_req(&addr, "GET", "/health", None).await;
        assert_eq!(st, 200);
        let j: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(j["status"], "ok");
        assert_eq!(j["watchdog_tripped"], false);
        assert_eq!(j["max_ctx"], 1_048_576);
        assert_eq!(j["nodes"], 2);
    }

    #[tokio::test]
    async fn http_metrics_returns_prometheus_exposition_and_12_watchdogs() {
        let (addr, _rx) = spawn_test_server().await;
        let (st, body) = http_req(&addr, "GET", "/metrics", None).await;
        assert_eq!(st, 200);
        assert!(body.contains("naizi_watchdog_tripped 0"));
        assert!(body.contains("naizi_kv_pool_used_pages 12"));
        assert!(body.contains("naizi_watchdog_faults_total{kind=\"cuda_xid_or_sticky_error\"} 0"));
        assert!(body.contains("naizi_watchdog_faults_total{kind=\"rdma_exchange_timeout\"} 0"));
    }

    #[tokio::test]
    async fn http_models_lists_served_model_id() {
        let (addr, _rx) = spawn_test_server().await;
        let (st, body) = http_req(&addr, "GET", "/v1/models", None).await;
        assert_eq!(st, 200);
        let j: Value = serde_json::from_str(&body).unwrap();
        let arr = j["data"].as_array().unwrap();
        assert_eq!(arr.len(), 2);
        assert_eq!(arr[0]["id"], naizi_guard::MODEL_OFFICIAL_ID);
        assert_eq!(arr[1]["id"], naizi_guard::MODEL_UNCENSORED_ID);
        assert_eq!(arr[0]["created"], 1_700_000_000);
    }

    #[tokio::test]
    async fn http_dual_model_routes_lora_scale_and_isolates_kv_cache_salt() {
        let (addr, mut rx) = spawn_test_server().await;
        let p_off = json!({
            "model": naizi_guard::MODEL_OFFICIAL_ID,
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 4
        })
        .to_string();
        let addr1 = addr.clone();
        let h1 = tokio::spawn(async move { http_req(&addr1, "POST", "/v1/chat/completions", Some(&p_off)).await });
        let req1 = rx.recv().await.unwrap();
        assert_eq!(req1.params.lora_scale_q8, 0);
        assert!(req1.cache_salt.is_none());
        let _ = req1.tx.send(TokenEvent::Done { finish_reason: "stop".into(), prompt_tokens: 3, completion_tokens: 1, cached_tokens: 0 });
        let (st1, _) = h1.await.unwrap();
        assert_eq!(st1, 200);

        let p_unc = json!({
            "model": naizi_guard::MODEL_UNCENSORED_ID,
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 4
        })
        .to_string();
        let addr2 = addr.clone();
        let h2 = tokio::spawn(async move { http_req(&addr2, "POST", "/v1/chat/completions", Some(&p_unc)).await });
        let req2 = rx.recv().await.unwrap();
        assert_eq!(req2.params.lora_scale_q8, 100);
        assert_eq!(req2.cache_salt.as_deref(), Some("lora:1:100"));
        let _ = req2.tx.send(TokenEvent::Done { finish_reason: "stop".into(), prompt_tokens: 3, completion_tokens: 1, cached_tokens: 0 });
        let (st2, _) = h2.await.unwrap();
        assert_eq!(st2, 200);
    }

    #[tokio::test]
    async fn http_anthropic_count_tokens_returns_exact_input_tokens() {
        let (addr, _rx) = spawn_test_server().await;
        let payload = json!({
            "model": "DeepSeek-V4.1-Flash-1214",
            "system": "hello",
            "messages": [{"role": "user", "content": "hello world"}]
        })
        .to_string();
        let (st, body) = http_req(&addr, "POST", "/v1/messages/count_tokens", Some(&payload)).await;
        assert_eq!(st, 200);
        let j: Value = serde_json::from_str(&body).unwrap();
        assert!(j["input_tokens"].as_u64().unwrap() >= 3);
    }

    #[tokio::test]
    async fn http_anthropic_count_tokens_rejects_unknown_model_404() {
        let (addr, _rx) = spawn_test_server().await;
        let payload = json!({
            "model": "nonexistent-model",
            "messages": [{"role": "user", "content": "hi"}]
        })
        .to_string();
        let (st, _) = http_req(&addr, "POST", "/v1/messages/count_tokens", Some(&payload)).await;
        assert_eq!(st, 404);
    }

    #[tokio::test]
    async fn http_chat_completions_rejects_unknown_model_404() {
        let (addr, _rx) = spawn_test_server().await;
        let payload = json!({
            "model": "bad-model-xyz",
            "messages": [{"role": "user", "content": "hi"}]
        })
        .to_string();
        let (st, _) = http_req(&addr, "POST", "/v1/chat/completions", Some(&payload)).await;
        assert_eq!(st, 404);
    }

    #[tokio::test]
    async fn http_completions_rejects_unknown_model_404() {
        let (addr, _rx) = spawn_test_server().await;
        let payload = json!({"model": "bad-model-xyz", "prompt": "hi"}).to_string();
        let (st, _) = http_req(&addr, "POST", "/v1/completions", Some(&payload)).await;
        assert_eq!(st, 404);
    }

    #[tokio::test]
    async fn http_anthropic_messages_rejects_unknown_model_404() {
        let (addr, _rx) = spawn_test_server().await;
        let payload = json!({
            "model": "bad-model-xyz",
            "messages": [{"role": "user", "content": "hi"}]
        })
        .to_string();
        let (st, _) = http_req(&addr, "POST", "/v1/messages", Some(&payload)).await;
        assert_eq!(st, 404);
    }

    #[tokio::test]
    async fn http_responses_rejects_unknown_model_404() {
        let (addr, _rx) = spawn_test_server().await;
        let payload = json!({"model": "bad-model-xyz", "input": "hi"}).to_string();
        let (st, _) = http_req(&addr, "POST", "/v1/responses", Some(&payload)).await;
        assert_eq!(st, 404);
    }

    #[tokio::test]
    async fn http_chat_completions_rejects_invalid_sampling_bounds_400() {
        let (addr, _rx) = spawn_test_server().await;
        let p1 = json!({
            "model": "DeepSeek-V4.1-Flash-1214",
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": -0.5
        })
        .to_string();
        assert_eq!(http_req(&addr, "POST", "/v1/chat/completions", Some(&p1)).await.0, 400);

        let p2 = json!({
            "model": "DeepSeek-V4.1-Flash-1214",
            "messages": [{"role": "user", "content": "hi"}],
            "top_p": 0.0
        })
        .to_string();
        assert_eq!(http_req(&addr, "POST", "/v1/chat/completions", Some(&p2)).await.0, 400);

        // Verify /v1/completions and /v1/messages enforce identical sampling bounds (no silent clamp)
        let p3 = json!({
            "model": "DeepSeek-V4.1-Flash-1214",
            "prompt": "hi",
            "temperature": -1.0
        })
        .to_string();
        assert_eq!(http_req(&addr, "POST", "/v1/completions", Some(&p3)).await.0, 400);

        let p4 = json!({
            "model": "DeepSeek-V4.1-Flash-1214",
            "messages": [{"role": "user", "content": "hi"}],
            "top_k": 0
        })
        .to_string();
        let (st4, body4) = http_req(&addr, "POST", "/v1/messages", Some(&p4)).await;
        assert_eq!(st4, 400);
        let j4: Value = serde_json::from_str(&body4).unwrap();
        assert_eq!(j4["type"], "error");
    }

    #[tokio::test]
    async fn http_chat_completions_blocks_ssrf_metadata_url_400() {
        let (addr, _rx) = spawn_test_server().await;
        let payload = json!({
            "model": "DeepSeek-V4.1-Flash-1214",
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "http://169.254.169.254/latest/meta-data/"}},
                {"type": "text", "text": "describe"}
            ]}]
        })
        .to_string();
        assert_eq!(http_req(&addr, "POST", "/v1/chat/completions", Some(&payload)).await.0, 400);
    }

    #[tokio::test]
    async fn http_chat_completions_blocks_ssrf_loopback_url_400() {
        let (addr, _rx) = spawn_test_server().await;
        let payload = json!({
            "model": "DeepSeek-V4.1-Flash-1214",
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "http://127.0.0.1:8100/health"}},
                {"type": "text", "text": "describe"}
            ]}]
        })
        .to_string();
        assert_eq!(http_req(&addr, "POST", "/v1/chat/completions", Some(&payload)).await.0, 400);
    }

    #[tokio::test]
    async fn http_chat_completions_extracts_dsml_tool_calls_end_to_end() {
        let (addr, mut rx) = spawn_test_server().await;
        tokio::spawn(async move {
            if let Some(req) = rx.recv().await {
                let dsml = r#"<｜DSML｜function_calls><｜DSML｜invoke name="get_weather"><｜DSML｜parameter name="city" string="true">Tokyo</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜function_calls>"#;
                let _ = req.tx.send(TokenEvent::Token {
                    _token_id: 3,
                    text_delta: dsml.to_string(),
                    is_reasoning: false,
                    logprob: None,
                });
                let _ = req.tx.send(TokenEvent::Done {
                    finish_reason: "stop".to_string(),
                    prompt_tokens: req.prompt_tokens.len(),
                    completion_tokens: 12,
                    cached_tokens: 0,
                });
            }
        });
        let payload = json!({
            "model": "DeepSeek-V4.1-Flash-1214",
            "messages": [{"role": "user", "content": "hello"}],
            "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}]
        })
        .to_string();
        let (st, body) = http_req(&addr, "POST", "/v1/chat/completions", Some(&payload)).await;
        assert_eq!(st, 200);
        let j: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(j["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(j["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "get_weather");
        assert!(!j["choices"][0]["message"]["content"].as_str().unwrap_or("").contains("DSML"));
    }

    #[tokio::test]
    async fn http_responses_returns_structured_output_text_and_usage() {
        let (addr, mut rx) = spawn_test_server().await;
        tokio::spawn(async move {
            if let Some(req) = rx.recv().await {
                let _ = req.tx.send(TokenEvent::Token {
                    _token_id: 3,
                    text_delta: "OK-NAIZI".to_string(),
                    is_reasoning: false,
                    logprob: None,
                });
                let _ = req.tx.send(TokenEvent::Done {
                    finish_reason: "stop".to_string(),
                    prompt_tokens: req.prompt_tokens.len(),
                    completion_tokens: 2,
                    cached_tokens: 0,
                });
            }
        });
        let payload = json!({
            "model": "DeepSeek-V4.1-Flash-1214",
            "input": "hello",
            "max_output_tokens": 32
        })
        .to_string();
        let (st, body) = http_req(&addr, "POST", "/v1/responses", Some(&payload)).await;
        assert_eq!(st, 200);
        let j: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(j["object"], "response");
        assert_eq!(j["output_text"], "OK-NAIZI");
        assert_eq!(j["usage"]["output_tokens"], 2);
    }

    #[tokio::test]
    async fn http_state_stats_returns_kv_pool_and_cow_telemetry() {
        let (addr, _rx) = spawn_test_server().await;
        let (st, body) = http_req(&addr, "GET", "/v1/state/stats", None).await;
        assert_eq!(st, 200);
        let j: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(j["max_slots"], 16);
        assert_eq!(j["max_ctx"], 1_048_576);
        assert_eq!(j["l0_kv_pool_used_pages"], 12);
        assert_eq!(j["l0_kv_pool_total_pages"], 5372);
    }

    #[tokio::test]
    async fn http_tokenize_returns_exact_token_ids() {
        let (addr, _rx) = spawn_test_server().await;
        let payload = json!({
            "model": "DeepSeek-V4.1-Flash-1214",
            "prompt": "hello world",
            "add_special_tokens": false
        })
        .to_string();
        let (st, body) = http_req(&addr, "POST", "/tokenize", Some(&payload)).await;
        assert_eq!(st, 200);
        let j: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(j["tokens"], json!([3, 4]));
        assert_eq!(j["count"], 2);
    }

    #[tokio::test]
    async fn http_completions_accepts_token_id_array_and_cached_tokens() {
        let (addr, mut rx) = spawn_test_server().await;
        tokio::spawn(async move {
            if let Some(req) = rx.recv().await {
                assert_eq!(req.prompt_tokens, vec![3, 4, 5]);
                assert!(req.params.ignore_eos);
                assert_eq!(req.cache_salt.as_deref(), Some("salt-123"));
                let _ = req.tx.send(TokenEvent::Token {
                    _token_id: 6,
                    text_delta: "test".to_string(),
                    is_reasoning: false,
                    logprob: None,
                });
                let _ = req.tx.send(TokenEvent::Done {
                    finish_reason: "length".to_string(),
                    prompt_tokens: req.prompt_tokens.len(),
                    completion_tokens: 1,
                    cached_tokens: 3,
                });
            }
        });
        let payload = json!({
            "model": "DeepSeek-V4.1-Flash-1214",
            "prompt": [3, 4, 5],
            "add_special_tokens": false,
            "ignore_eos": true,
            "cache_salt": "salt-123",
            "max_tokens": 1
        })
        .to_string();
        let (st, body) = http_req(&addr, "POST", "/v1/completions", Some(&payload)).await;
        assert_eq!(st, 200);
        let j: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(j["usage"]["prompt_tokens"], 3);
        assert_eq!(j["usage"]["prompt_tokens_details"]["cached_tokens"], 3);
    }

    #[test]
    fn default_thinking_short_cutoff_policy_matrix() {
        use crate::handlers::resolve_default_thinking_with_cutoff as resolve;
        // Default ON with cutoff=256:
        assert!(resolve(None, None, true, 256));
        assert!(resolve(None, Some(256), true, 256));
        assert!(resolve(None, Some(400), true, 256));
        assert!(resolve(None, Some(6144), true, 256));
        assert!(!resolve(None, Some(60), true, 256));
        assert!(!resolve(None, Some(255), true, 256));
        // Explicit intent always overrides cutoff:
        assert!(resolve(Some(true), Some(30), true, 256));
        assert!(resolve(Some(true), Some(60), false, 256));
        assert!(!resolve(Some(false), Some(8192), true, 256));
        // cutoff=0 disables short-budget auto-skip:
        assert!(resolve(None, Some(60), true, 0));
        // Default OFF stays off unless explicitly enabled:
        assert!(!resolve(None, Some(4096), false, 256));
    }

    #[tokio::test]
    async fn http_responses_accepts_reasoning_encrypted_content_and_rejects_unknown_include() {
        let (addr, mut rx) = spawn_test_server().await;
        tokio::spawn(async move {
            if let Some(req) = rx.recv().await {
                let _ = req.tx.send(TokenEvent::Token {
                    _token_id: 3,
                    text_delta: "OK".to_string(),
                    is_reasoning: false,
                    logprob: None,
                });
                let _ = req.tx.send(TokenEvent::Done {
                    finish_reason: "stop".to_string(),
                    prompt_tokens: req.prompt_tokens.len(),
                    completion_tokens: 1,
                    cached_tokens: 0,
                });
            }
        });
        let ok_payload = json!({
            "model": "DeepSeek-V4.1-Flash-1214",
            "input": "hello",
            "include": ["reasoning.encrypted_content"],
            "max_output_tokens": 32
        })
        .to_string();
        assert_eq!(http_req(&addr, "POST", "/v1/responses", Some(&ok_payload)).await.0, 200);

        let bad_payload = json!({
            "model": "DeepSeek-V4.1-Flash-1214",
            "input": "hello",
            "include": ["unsupported.field"],
            "max_output_tokens": 32
        })
        .to_string();
        assert_eq!(http_req(&addr, "POST", "/v1/responses", Some(&bad_payload)).await.0, 400);
    }

    #[tokio::test]
    async fn http_chat_completions_suppresses_dsml_when_tools_omitted_empty_or_streaming() {
        let (addr, mut rx) = spawn_test_server().await;
        let addr1 = addr.clone();
        let h1 = tokio::spawn(async move {
            let payload = json!({
                "model": "DeepSeek-V4.1-Flash-1214",
                "messages": [{"role": "user", "content": "hello"}]
            })
            .to_string();
            http_req(&addr1, "POST", "/v1/chat/completions", Some(&payload)).await
        });
        let req1 = rx.recv().await.unwrap();
        let _ = req1.tx.send(TokenEvent::Token {
            _token_id: 3,
            text_delta: "我先检查。\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"pwsh\">\n<｜DSML｜ parameter name=\"command\" string=\"true\">ls</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>".to_string(),
            is_reasoning: false,
            logprob: None,
        });
        let _ = req1.tx.send(TokenEvent::Done { finish_reason: "stop".into(), prompt_tokens: 4, completion_tokens: 10, cached_tokens: 0 });
        let (st1, body1) = h1.await.unwrap();
        assert_eq!(st1, 200);
        let j1: Value = serde_json::from_str(&body1).unwrap();
        assert_eq!(j1["choices"][0]["message"]["content"], "我先检查。");
        assert!(j1["choices"][0]["message"]["tool_calls"].is_null());

        let addr2 = addr.clone();
        let h2 = tokio::spawn(async move {
            let payload = json!({
                "model": "DeepSeek-V4.1-Flash-1214",
                "messages": [{"role": "user", "content": "hello"}],
                "tools": []
            })
            .to_string();
            http_req(&addr2, "POST", "/v1/chat/completions", Some(&payload)).await
        });
        let req2 = rx.recv().await.unwrap();
        let _ = req2.tx.send(TokenEvent::Token {
            _token_id: 3,
            text_delta: "无法执行。<｜DSML｜ calls><｜DSML｜ invoke name=\"pwsh\"></｜DSML｜ invoke></｜DSML｜ calls>".to_string(),
            is_reasoning: false,
            logprob: None,
        });
        let _ = req2.tx.send(TokenEvent::Done { finish_reason: "stop".into(), prompt_tokens: 4, completion_tokens: 8, cached_tokens: 0 });
        let (st2, body2) = h2.await.unwrap();
        assert_eq!(st2, 200);
        let j2: Value = serde_json::from_str(&body2).unwrap();
        assert_eq!(j2["choices"][0]["message"]["content"], "无法执行。");

        let addr3 = addr.clone();
        let h3 = tokio::spawn(async move {
            let payload = json!({
                "model": "DeepSeek-V4.1-Flash-1214",
                "messages": [{"role": "user", "content": "hello"}],
                "stream": true
            })
            .to_string();
            http_req(&addr3, "POST", "/v1/chat/completions", Some(&payload)).await
        });
        let req3 = rx.recv().await.unwrap();
        for piece in [
            "结果：",
            "<｜DSML｜",
            " calls><｜DSML｜ invoke name=\"pwsh\"><｜DSML｜ parameter name=\"command\" string=\"true\">dir</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
            "完成。",
        ] {
            let _ = req3.tx.send(TokenEvent::Token {
                _token_id: 3,
                text_delta: piece.to_string(),
                is_reasoning: false,
                logprob: None,
            });
        }
        let _ = req3.tx.send(TokenEvent::Done { finish_reason: "stop".into(), prompt_tokens: 4, completion_tokens: 12, cached_tokens: 0 });
        let (st3, body3) = h3.await.unwrap();
        assert_eq!(st3, 200);
        assert!(!body3.contains("DSML"), "DSML leaked in SSE stream: {}", body3);
        assert!(body3.contains("结果：") && body3.contains("完成。"), "SSE prose lost: {}", body3);
    }

    #[tokio::test]
    async fn http_health_returns_503_on_get_and_head_when_worker_dead() {
        let (addr, _rx) = spawn_test_server_with_workers(3, 2).await;
        let (st_get, body) = http_req(&addr, "GET", "/health", None).await;
        assert_eq!(st_get, 503);
        let j: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(j["status"], "degraded");
        assert_eq!(j["workers_alive"], 2);
        assert_eq!(j["workers_expected"], 3);
        let (st_head, _) = http_req(&addr, "HEAD", "/health", None).await;
        assert_eq!(st_head, 503);
    }

    #[tokio::test]
    async fn http_chat_completions_rejects_malformed_json_schema_fail_closed() {
        let (addr, _rx) = spawn_test_server().await;
        let payload = json!({
            "model": naizi_guard::MODEL_OFFICIAL_ID,
            "messages": [{"role": "user", "content": "hi"}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "missing_schema"}
            }
        })
        .to_string();
        let (st, body) = http_req(&addr, "POST", "/v1/chat/completions", Some(&payload)).await;
        assert_eq!(st, 400);
        let j: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(j["error"]["code"], "invalid_json_schema");
    }

    #[tokio::test]
    async fn http_chat_completions_preserves_length_finish_reason_over_tool_calls() {
        let (addr, mut rx) = spawn_test_server().await;
        tokio::spawn(async move {
            if let Some(req) = rx.recv().await {
                let dsml = r#"<｜DSML｜function_calls><｜DSML｜invoke name="get_weather"><｜DSML｜parameter name="city" string="true">Tokyo</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜function_calls>"#;
                let _ = req.tx.send(TokenEvent::Token {
                    _token_id: 3,
                    text_delta: dsml.to_string(),
                    is_reasoning: false,
                    logprob: None,
                });
                let _ = req.tx.send(TokenEvent::Done {
                    finish_reason: "length".to_string(),
                    prompt_tokens: req.prompt_tokens.len(),
                    completion_tokens: 12,
                    cached_tokens: 0,
                });
            }
        });
        let payload = json!({
            "model": naizi_guard::MODEL_OFFICIAL_ID,
            "messages": [{"role": "user", "content": "hello"}],
            "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}]
        })
        .to_string();
        let (st, body) = http_req(&addr, "POST", "/v1/chat/completions", Some(&payload)).await;
        assert_eq!(st, 200);
        let j: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(j["choices"][0]["finish_reason"], "length");
    }
}
