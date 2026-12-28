//! HTTP/SSE API Handlers: `/health`, `/v1/models`, `/v1/chat/completions`, `/v1/completions`,
//! `/v1/messages` (Anthropic), and `/v1/responses` (OpenAI Responses).

use crate::template::{
    collect_message_images, format_deepseek_chat_tokens, format_deepseek_chat_tokens_with_effort,
    map_reasoning_effort_budget,
};
use crate::tool_parser::{
    extract_tool_schema_hints, parse_tool_calls_checked, strip_reasoning_tool_markup,
    strip_suppressed_dsml, ParsedToolCall, StreamDsmlSuppressor, StreamToolParser,
};
use crate::types::{
    merge_lora_cache_salt, now_unix, parse_stop, resolve_lora_scale_q8, AnthropicCountTokensReq,
    AnthropicReq, ChatCompletionReq, ChatMessage, GenParams, LoraCmd, LoraLoadReq, PendingRequest,
    RawCompletionReq, ResponsesReq, TokenEvent, TokenizeReq,
};
use crate::{AppState, MAX_WAITING_QUEUE};
use anyhow::Result;
use axum::{
    extract::State,
    http::{header, HeaderValue, StatusCode},
    response::{
        sse::{Event, KeepAlive, Sse},
        IntoResponse, Response,
    },
    Json,
};

/// Attach `X-Accel-Buffering: no` + `Cache-Control: no-cache` on SSE responses so nginx/reverse proxies
/// never buffer 5s keepalive comments during long prefills.
fn sse_no_buffer_response(resp: Response) -> Response {
    let mut resp = resp;
    resp.headers_mut().insert(
        header::HeaderName::from_static("x-accel-buffering"),
        HeaderValue::from_static("no"),
    );
    resp.headers_mut().insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static("no-cache"),
    );
    resp
}

/// Tokenize optional OpenAI Predicted Outputs (`prediction: {"type": "content", "content": ...}`)
/// into a bounded token vector used solely as a lossless external speculative-copy oracle.
fn extract_prediction_tokens(tokenizer: &tokenizers::Tokenizer, pred: Option<&Value>) -> Vec<i32> {
    static MAX_PRED_TOKS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let max_toks = *MAX_PRED_TOKS.get_or_init(|| {
        std::env::var("NAIZI_PREDICTION_MAX_TOKENS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(65_536)
    });
    if max_toks == 0 {
        return Vec::new();
    }
    let Some(v) = pred else {
        return Vec::new();
    };
    let mut text = String::new();
    match v {
        Value::String(s) => text.push_str(s),
        Value::Object(map) => {
            if let Some(c) = map.get("content") {
                match c {
                    Value::String(s) => text.push_str(s),
                    Value::Array(arr) => {
                        for item in arr {
                            if let Some(t) = item.get("text").and_then(|x| x.as_str()) {
                                text.push_str(t);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        _ => {}
    }
    if text.is_empty() || text.len() > 4 * 1024 * 1024 {
        return Vec::new();
    }
    let mut ids = Vec::new();
    if crate::template::encode_text_chunked_fast(tokenizer, &text, &mut ids).is_err() {
        return Vec::new();
    }
    if ids.len() > max_toks {
        ids.truncate(max_toks);
    }
    ids
}

/// Normalize Anthropic `tool_choice` (`{"type":"none"|"auto"|"any"|"tool","name":...}`) to OpenAI format.
fn normalize_anthropic_tool_choice(tc: Option<&Value>) -> Option<Value> {
    let v = tc?;
    if let Some(s) = v.as_str() {
        return Some(Value::String(s.to_string()));
    }
    match v.get("type").and_then(|t| t.as_str()) {
        Some("none") => Some(Value::String("none".to_string())),
        Some("auto") => Some(Value::String("auto".to_string())),
        Some("any") => Some(Value::String("required".to_string())),
        Some("tool") => v
            .get("name")
            .and_then(|n| n.as_str())
            .map(|name| json!({"type": "function", "function": {"name": name}})),
        _ => None,
    }
}
use naizi_core::ParallelMode;
use naizi_guard::{
    classify_answer_reserve_profile, read_thermal_zone_c, read_uma_mem_available_mib,
    resolve_thinking_budget_for_profile, resolve_valid_model, AnswerReserveProfile,
    uma_guard_min_mib, validate_response_format_strict, validate_responses_text_format,
    validate_tools_array_strict, SchemaValidationError,
};
use serde_json::{json, Value};
use std::convert::Infallible;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use tokio::sync::mpsc;
use tokio_stream::wrappers::UnboundedReceiverStream;

pub(crate) async fn tokenize_handler(
    State(st): State<Arc<AppState>>,
    Json(req): Json<TokenizeReq>,
) -> Response {
    if let Some(m) = req.model.as_deref() {
        if resolve_valid_model(Some(m), &st.cfg.model_name).is_none() {
            return (StatusCode::NOT_FOUND, Json(json!({
                "error": {
                    "message": format!("The model `{}` does not exist", m),
                    "type": "invalid_request_error",
                    "param": "model",
                    "code": "model_not_found"
                }
            }))).into_response();
        }
    }
    let add_special = req.add_special_tokens.unwrap_or(false);
    let mut ids: Vec<i32> = Vec::with_capacity(req.prompt.len() / 4 + 4);
    if add_special {
        ids.push(st.bos_id);
    }
    if let Err(e) = crate::template::encode_text_chunked_fast(&st.tokenizer, req.prompt.as_str(), &mut ids) {
        return (StatusCode::BAD_REQUEST, Json(json!({"error": e.to_string()}))).into_response();
    }
    Json(json!({
        "tokens": ids,
        "count": ids.len(),
        "max_model_len": st.max_ctx
    }))
    .into_response()
}

pub(crate) async fn health_handler(State(st): State<Arc<AppState>>) -> impl IntoResponse {
    let kv_json = if let Some(ref kt) = st.kv_telemetry {
        let rc = kt.rdma_restore_count.load(Ordering::Relaxed);
        let nc = kt.nvme_restore_count.load(Ordering::Relaxed);
        json!({
            "enabled": true,
            "l2_local_hits": kt.l2_local_hits.load(Ordering::Relaxed),
            "l2_rdma_hits": kt.l2_rdma_hits.load(Ordering::Relaxed),
            "l3_nvme_hits": kt.l3_nvme_hits.load(Ordering::Relaxed),
            "l2_saves": kt.l2_saves.load(Ordering::Relaxed),
            "l3_demotions": kt.l3_demotions.load(Ordering::Relaxed),
            "l2_local_entries": kt.l2_local_entries.load(Ordering::Relaxed),
            "l2_rdma_entries": kt.l2_rdma_entries.load(Ordering::Relaxed),
            "l3_nvme_entries": kt.l3_nvme_entries.load(Ordering::Relaxed),
            "rdma_restore_avg_ms": if rc > 0 { (kt.rdma_restore_us_sum.load(Ordering::Relaxed) as f64 / rc as f64) / 1000.0 } else { 0.0 },
            "nvme_restore_avg_ms": if nc > 0 { (kt.nvme_restore_us_sum.load(Ordering::Relaxed) as f64 / nc as f64) / 1000.0 } else { 0.0 },
        })
    } else {
        json!({"enabled": false})
    };
    let tripped = st.watchdog.is_tripped();
    let workers_alive = st.workers_alive.load(Ordering::Relaxed);
    let workers_expected = st.workers_expected;
    let degraded = tripped || workers_alive < workers_expected;
    let status_code = if degraded { StatusCode::SERVICE_UNAVAILABLE } else { StatusCode::OK };
    let mut body = json!({
        "status": if degraded { "degraded" } else { "ok" },
        "engine": concat!("NaiZi v", env!("CARGO_PKG_VERSION"), " (Pure Rust + CUDA sm_121a)"),
        "model": st.cfg.model_name,
        "nodes": st.world_size,
        "gpus": st.world_size,
        "workers_alive": workers_alive,
        "workers_expected": workers_expected,
        "watchdog_tripped": tripped,
        "watchdog_total_trips": st.watchdog.total_trips(),
        "watchdog_first_fault_code": st.watchdog.first_fault_code(),
        "watchdog_rdma_ctrl_poisoned": st.watchdog.is_rdma_ctrl_poisoned(),
        "topology": match st.parallel_mode {
            ParallelMode::Tp1 => "1x NVIDIA DGX Spark GB10 Single-Node TP1",
            ParallelMode::Tp2 => "2x NVIDIA DGX Spark GB10 Full-Symmetric TP2 + Dual-Rail 200GbE ConnectX-7 RoCEv2",
            ParallelMode::Tp4 => "4x NVIDIA DGX Spark GB10 Multi-Peer Ring TP4 + Dual-Rail 200GbE ConnectX-7 RoCEv2",
            ParallelMode::Tp8 => "8x NVIDIA DGX Spark GB10 Multi-Peer Ring TP8 + Dual-Rail 200GbE ConnectX-7 RoCEv2",
            ParallelMode::Pp2 => "2x NVIDIA DGX Spark GB10 Asymmetric PP2 (L0-19+Engram / L20-39+Head+DSpark) + Dual-Rail 200GbE CX-7 Pipeline",
        },
        "dspark_enabled": st.has_dspark && st.cfg.enable_dspark,
        "strict_bf16": std::env::var("NAIZI_STRICT_BF16_ATTN").map(|v| !v.is_empty() && v != "0").unwrap_or(false),
        "engram_uring_ready": st.engram_warm.load(Ordering::Relaxed),
        "vision_enabled": st.has_vision,
        "max_slots": st.max_slots,
        "max_ctx": st.max_ctx,
        "active_requests": st.active_count.load(Ordering::Relaxed),
        "waiting_requests": st.waiting_count.load(Ordering::Relaxed),
        "total_requests": st.req_counter.load(Ordering::Relaxed).saturating_sub(1),
        "thinking_forced_closes": st.thinking_forced_closes.load(Ordering::Relaxed),
        "default_thinking": default_thinking_enabled(),
        "default_thinking_min_max_tokens": default_thinking_min_max_tokens(),
        "default_thinking_short_cutoff": default_thinking_short_cutoff(),
        "loop_breaks": st.loop_breaks.load(Ordering::Relaxed),
        "loop_breaks_thinking": st.loop_breaks_thinking.load(Ordering::Relaxed),
        "loop_breaks_answer": st.loop_breaks_answer.load(Ordering::Relaxed),
        "loop_breaks_spiral": st.loop_breaks_spiral.load(Ordering::Relaxed),
        "tool_parse_errors": st.tool_parse_errors.load(Ordering::Relaxed),
        "prefix_cache_hits": st.prefix_cache_hits.load(Ordering::Relaxed),
        "prefix_tokens_saved": st.prefix_tokens_saved.load(Ordering::Relaxed),
        "cow_fork_hits": st.cow_fork_hits.load(Ordering::Relaxed),
        "cow_pages_shared": st.cow_pages_shared.load(Ordering::Relaxed),
        "kv_pool_used_pages": st.kv_pool_used_pages.load(Ordering::Relaxed),
        "kv_pool_total_pages": st.kv_pool_total_pages,
        "uma_available_mib": read_uma_mem_available_mib(),
        "uma_guard_min_mib": uma_guard_min_mib(),
        "gpu_temp_c": read_thermal_zone_c("TGPU", 5),
        "uncore_temp_c": read_thermal_zone_c("TUNC", 6),
        "kv_store": kv_json,
    });
    if let Some(map) = body.as_object_mut() {
        map.insert("default_reasoning_effort".into(), json!(crate::template::default_reasoning_effort_budget()));
        map.insert("default_thinking_budget".into(), json!(naizi_guard::ThinkingGuardConfig::default().default_budget));
    }
    (status_code, Json(body))
}

pub(crate) async fn models_handler(State(st): State<Arc<AppState>>) -> impl IntoResponse {
    let created = st.server_started_at;
    let modalities = if st.has_vision { json!(["text", "image"]) } else { json!(["text"]) };
    let caps = json!({
        "vision": st.has_vision,
        "tools": true,
        "thinking": true,
        "streaming": true,
        "json_mode": true,
        "prediction": true,
    });
    let supported_thinking = json!([
        "thinking",
        "enable_thinking",
        "reasoning_effort",
        "max_thinking_tokens",
        "thinking_budget",
    ]);
    let max_output = st.max_ctx.min(naizi_guard::max_output_tokens_limit());
    let make_entry = |id: &str| {
        json!({
            "id": id,
            "object": "model",
            "created": created,
            "owned_by": "NaiZi",
            "max_model_len": st.max_ctx,
            "max_input_tokens": st.max_ctx,
            "max_output_tokens": max_output,
            "modalities": modalities,
            "capabilities": caps,
            "supported_thinking_params": supported_thinking,
        })
    };
    let mut entries = vec![make_entry(&st.cfg.model_name)];
    if st.cfg.model_name == naizi_guard::MODEL_OFFICIAL_ID {
        entries.push(make_entry(naizi_guard::MODEL_UNCENSORED_ID));
    } else if !st.cfg.model_name.to_ascii_lowercase().ends_with("-uncensored") {
        let unc_id = format!("{}-Uncensored", st.cfg.model_name);
        entries.push(make_entry(&unc_id));
    }
    Json(json!({
        "object": "list",
        "data": entries,
    }))
}

pub(crate) async fn model_by_id_handler(
    State(st): State<Arc<AppState>>,
    axum::extract::Path(id): axum::extract::Path<String>,
) -> Response {
    if id.trim().is_empty() {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({"error": {"message": format!("Model '{}' not found", id), "type": "invalid_request_error", "code": "model_not_found"}})),
        )
            .into_response();
    }
    let Some(resolved) = resolve_valid_model(Some(&id), &st.cfg.model_name) else {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({"error": {"message": format!("Model '{}' not found", id), "type": "invalid_request_error", "code": "model_not_found"}})),
        )
            .into_response();
    };
    let max_output = st.max_ctx.min(naizi_guard::max_output_tokens_limit());
    Json(json!({
        "id": resolved,
        "object": "model",
        "created": st.server_started_at,
        "owned_by": "NaiZi",
        "max_model_len": st.max_ctx,
        "max_input_tokens": st.max_ctx,
        "max_output_tokens": max_output,
        "modalities": if st.has_vision { json!(["text", "image"]) } else { json!(["text"]) },
        "capabilities": {
            "vision": st.has_vision,
            "tools": true,
            "thinking": true,
            "streaming": true,
            "json_mode": true,
            "prediction": true,
        },
        "supported_thinking_params": [
            "thinking",
            "enable_thinking",
            "reasoning_effort",
            "max_thinking_tokens",
            "thinking_budget",
        ],
    }))
    .into_response()
}

pub(crate) async fn detokenize_handler(
    State(st): State<Arc<AppState>>,
    Json(req): Json<crate::types::DetokenizeReq>,
) -> Response {
    if req.tokens.len() > st.max_ctx {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": {"message": format!("tokens length {} exceeds max_ctx {}", req.tokens.len(), st.max_ctx), "type": "invalid_request_error"}})),
        )
            .into_response();
    }
    let vocab_size = st.tokenizer.get_vocab_size(true);
    let mut ids_u32: Vec<u32> = Vec::with_capacity(req.tokens.len());
    for &id in &req.tokens {
        if id < 0 || (id as usize) >= vocab_size {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"error": {"message": format!("Token id {} is out of vocabulary range [0, {})", id, vocab_size), "type": "invalid_request_error"}})),
            )
                .into_response();
        }
        ids_u32.push(id as u32);
    }
    let skip_special = req.skip_special_tokens.unwrap_or(false);
    let count = ids_u32.len();
    match st.tokenizer.decode(&ids_u32, skip_special) {
        Ok(text) => Json(json!({"text": text, "count": count})).into_response(),
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": {"message": e.to_string(), "type": "invalid_request_error"}})),
        )
            .into_response(),
    }
}

pub(crate) async fn lora_list_handler(State(st): State<Arc<AppState>>) -> Response {
    let Some(ref tx) = st.lora_cmd_tx else {
        return Json(json!({"active": null, "epoch": st.lora_epoch.load(Ordering::Relaxed)})).into_response();
    };
    let (rtx, rrx) = tokio::sync::oneshot::channel();
    if tx.send(LoraCmd::List(rtx)).is_err() {
        return (StatusCode::SERVICE_UNAVAILABLE, Json(json!({"error": "Scheduler unavailable"}))).into_response();
    }
    match rrx.await {
        Ok(v) => Json(v).into_response(),
        Err(_) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": "LoRA status channel dropped"}))).into_response(),
    }
}

pub(crate) async fn lora_load_handler(
    State(st): State<Arc<AppState>>,
    Json(req): Json<LoraLoadReq>,
) -> Response {
    let Some(ref tx) = st.lora_cmd_tx else {
        return (StatusCode::SERVICE_UNAVAILABLE, Json(json!({"error": "LoRA control unavailable"}))).into_response();
    };
    let (rtx, rrx) = tokio::sync::oneshot::channel();
    if tx.send(LoraCmd::Load(req.path, rtx)).is_err() {
        return (StatusCode::SERVICE_UNAVAILABLE, Json(json!({"error": "Scheduler unavailable"}))).into_response();
    }
    match rrx.await {
        Ok(Ok(v)) => Json(v).into_response(),
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, Json(json!({"error": e}))).into_response(),
        Err(_) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": "LoRA load channel dropped"}))).into_response(),
    }
}

pub(crate) async fn lora_unload_handler(State(st): State<Arc<AppState>>) -> Response {
    let Some(ref tx) = st.lora_cmd_tx else {
        return (StatusCode::SERVICE_UNAVAILABLE, Json(json!({"error": "LoRA control unavailable"}))).into_response();
    };
    let (rtx, rrx) = tokio::sync::oneshot::channel();
    if tx.send(LoraCmd::Unload(rtx)).is_err() {
        return (StatusCode::SERVICE_UNAVAILABLE, Json(json!({"error": "Scheduler unavailable"}))).into_response();
    }
    match rrx.await {
        Ok(Ok(v)) => Json(v).into_response(),
        Ok(Err(e)) => (StatusCode::BAD_REQUEST, Json(json!({"error": e}))).into_response(),
        Err(_) => (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": "LoRA unload channel dropped"}))).into_response(),
    }
}

struct TokenizingGuard(Arc<std::sync::atomic::AtomicUsize>);

impl TokenizingGuard {
    fn enter(c: &Arc<std::sync::atomic::AtomicUsize>) -> Self {
        c.fetch_add(1, Ordering::AcqRel);
        Self(Arc::clone(c))
    }
}

impl Drop for TokenizingGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

fn api_err(status: StatusCode, err_type: &str, msg: impl Into<String>, anthropic: bool) -> Response {
    let message = msg.into();
    if anthropic {
        (status, Json(json!({"type": "error", "error": {"type": err_type, "message": message}}))).into_response()
    } else {
        (status, Json(json!({"error": {"message": message, "type": err_type}}))).into_response()
    }
}

fn default_thinking_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("NAIZI_DEFAULT_THINKING")
            .map(|v| {
                let s = v.trim();
                s == "1"
                    || s.eq_ignore_ascii_case("on")
                    || s.eq_ignore_ascii_case("true")
                    || s.eq_ignore_ascii_case("enabled")
            })
            .unwrap_or(false)
    })
}

fn default_thinking_min_max_tokens() -> usize {
    static MIN_TOKS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MIN_TOKS.get_or_init(|| {
        std::env::var("NAIZI_DEFAULT_THINKING_MIN_MAX_TOKENS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(6144)
    })
}

fn default_thinking_short_cutoff() -> usize {
    static CUTOFF: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CUTOFF.get_or_init(|| {
        std::env::var("NAIZI_DEFAULT_THINKING_SHORT_CUTOFF")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(256)
    })
}

#[inline]
pub(crate) fn resolve_default_thinking_with_cutoff(
    explicit_thinking: Option<bool>,
    requested_max_tokens: Option<usize>,
    default_on: bool,
    short_cutoff: usize,
) -> bool {
    if let Some(flag) = explicit_thinking {
        return flag;
    }
    if !default_on {
        return false;
    }
    match requested_max_tokens {
        Some(mt) if short_cutoff > 0 && mt < short_cutoff => false,
        _ => true,
    }
}

#[inline]
fn resolve_default_thinking(
    explicit_thinking: Option<bool>,
    requested_max_tokens: Option<usize>,
) -> bool {
    resolve_default_thinking_with_cutoff(
        explicit_thinking,
        requested_max_tokens,
        default_thinking_enabled(),
        default_thinking_short_cutoff(),
    )
}

fn infer_reserve_profile(messages: &[ChatMessage]) -> AnswerReserveProfile {
    let Some(msg) = messages.iter().rev().find(|m| m.role == "user") else {
        return AnswerReserveProfile::Standard;
    };
    match &msg.content {
        Value::String(s) => classify_answer_reserve_profile(s),
        Value::Array(parts) => {
            let mut text = String::new();
            for p in parts {
                if let Some(t) = p.get("text").and_then(|v| v.as_str()) {
                    if !text.is_empty() {
                        text.push(' ');
                    }
                    text.push_str(t);
                    if text.len() > 4096 {
                        return AnswerReserveProfile::Standard;
                    }
                }
            }
            classify_answer_reserve_profile(&text)
        }
        _ => AnswerReserveProfile::Standard,
    }
}

fn schema_err_resp(err: SchemaValidationError, anthropic: bool) -> Response {
    if anthropic {
        (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "type": "error",
                "error": {
                    "type": "invalid_request_error",
                    "code": err.code,
                    "param": err.param,
                    "message": err.message
                }
            })),
        )
            .into_response()
    } else {
        (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "error": {
                    "message": err.message,
                    "type": "invalid_request_error",
                    "param": err.param,
                    "code": err.code
                }
            })),
        )
            .into_response()
    }
}

fn tool_parse_err_resp(msg: String, anthropic: bool) -> Response {
    let mut resp = if anthropic {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({
                "type": "error",
                "error": {
                    "type": "api_error",
                    "code": "tool_parse_error",
                    "message": msg
                }
            })),
        )
            .into_response()
    } else {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({
                "error": {
                    "message": msg,
                    "type": "server_error",
                    "code": "tool_parse_error"
                }
            })),
        )
            .into_response()
    };
    resp.headers_mut().insert("x-should-retry", HeaderValue::from_static("false"));
    resp
}
/// Shared admission check (queue cap + UMA OOM floor + model validation) across all inference endpoints.
fn admit_and_resolve_model(
    st: &Arc<AppState>,
    requested_model: Option<&str>,
    anthropic: bool,
) -> std::result::Result<(TokenizingGuard, String), Response> {
    if st.waiting_count.load(Ordering::Relaxed) >= MAX_WAITING_QUEUE {
        return Err(api_err(
            StatusCode::TOO_MANY_REQUESTS,
            if anthropic { "overloaded_error" } else { "rate_limit_error" },
            "Server queue full, please retry",
            anthropic,
        ));
    }
    if let Some(avail_mib) = read_uma_mem_available_mib() {
        let floor = naizi_guard::oom_floor_mib();
        if naizi_guard::check_oom_floor_admission(avail_mib, floor).is_err() {
            // Self-healing glibc arena trim before rejecting low-UMA admission.
            #[cfg(target_os = "linux")]
            // SAFETY: glibc malloc_trim(0) safely returns freed arena pages to the OS.
            unsafe { libc::malloc_trim(0); }
            let after_mib = read_uma_mem_available_mib().unwrap_or(avail_mib);
            if let Err((code, msg)) = naizi_guard::check_oom_floor_admission(after_mib, floor) {
                let sc = StatusCode::from_u16(code).unwrap_or(StatusCode::SERVICE_UNAVAILABLE);
                return Err(api_err(sc, "overloaded_error", msg, anthropic));
            }
        }
    }
    let tok_guard = TokenizingGuard::enter(&st.tokenizing_inflight);
    let Some(model) = resolve_valid_model(requested_model, &st.cfg.model_name) else {
        let bad = requested_model.unwrap_or("");
        if anthropic {
            return Err(api_err(StatusCode::NOT_FOUND, "not_found_error", format!("model: {}", bad), true));
        }
        return Err((StatusCode::NOT_FOUND, Json(json!({
            "error": {
                "message": format!("The model `{}` does not exist", bad),
                "type": "invalid_request_error",
                "param": "model",
                "code": "model_not_found"
            }
        }))).into_response());
    };
    Ok((tok_guard, model))
}

async fn prepare_request_images(
    st: &Arc<AppState>,
    raw_imgs: Vec<naizi_vision::ImageSource>,
    anthropic: bool,
) -> std::result::Result<Vec<naizi_vision::PreparedImage>, Response> {
    if raw_imgs.is_empty() {
        return Ok(Vec::new());
    }
    let Some(vc) = st.vision_config.clone() else {
        return Err(api_err(StatusCode::BAD_REQUEST, "invalid_request_error", "Vision tower is not configured on this model", anthropic));
    };
    if !st.has_vision {
        return Err(api_err(StatusCode::BAD_REQUEST, "invalid_request_error", "Vision tower weights are not loaded", anthropic));
    }
    match tokio::task::spawn_blocking(move || -> Result<Vec<naizi_vision::PreparedImage>> {
        let mut out = Vec::with_capacity(raw_imgs.len());
        for src in &raw_imgs {
            out.push(naizi_vision::prepare_image(src, &vc)?);
        }
        Ok(out)
    }).await {
        Ok(Ok(v)) => Ok(v),
        Ok(Err(e)) => Err(api_err(StatusCode::BAD_REQUEST, "invalid_request_error", format!("Image preprocessing failed: {}", e), anthropic)),
        Err(e) => Err(api_err(
            StatusCode::INTERNAL_SERVER_ERROR,
            if anthropic { "api_error" } else { "server_error" },
            format!("Image worker failed: {}", e),
            anthropic,
        )),
    }
}

pub(crate) async fn chat_completions_handler(
    State(st): State<Arc<AppState>>,
    Json(req): Json<ChatCompletionReq>,
) -> Response {
    let (_tok_guard, model) = match admit_and_resolve_model(&st, req.model.as_deref(), false) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let validated_json_mode = match validate_response_format_strict(req.response_format.as_ref()) {
        Ok(m) => m,
        Err(e) => return schema_err_resp(e, false),
    };
    if let Err(e) = validate_tools_array_strict(req.tools.as_ref(), false) {
        return schema_err_resp(e, false);
    }

    let thinking_obj_flag = req.thinking.as_ref().and_then(|v| match v {
        Value::Bool(b) => Some(*b),
        Value::Object(map) => map.get("type").and_then(|t| t.as_str()).map(|s| {
            !s.eq_ignore_ascii_case("disabled") && !s.eq_ignore_ascii_case("none") && !s.eq_ignore_ascii_case("off")
        }),
        Value::String(s) => Some(
            !s.eq_ignore_ascii_case("disabled") && !s.eq_ignore_ascii_case("none") && !s.eq_ignore_ascii_case("off")
        ),
        _ => None,
    });
    let thinking_obj_budget = req
        .thinking
        .as_ref()
        .and_then(|v| v.get("budget_tokens"))
        .and_then(|v| v.as_u64())
        .map(|v| v as usize);
    let effort_str_owned: Option<String> = req.reasoning_effort.as_ref().and_then(|v| match v {
        Value::String(s) => Some(s.clone()),
        Value::Number(n) => n.as_u64().map(|u| {
            if u <= 50 { "low".to_string() } else if u >= 90 { "max".to_string() } else { "high".to_string() }
        }),
        _ => None,
    });
    let explicit_thinking = thinking_obj_flag
        .or(req.enable_thinking)
        .or_else(|| {
            req.chat_template_kwargs
                .as_ref()
                .and_then(|v| v.get("thinking").or_else(|| v.get("enable_thinking")))
                .and_then(|v| v.as_bool())
        })
        .or_else(|| {
            req.reasoning_effort.as_ref().map(|v| match v {
                Value::String(e) => {
                    let t = e.trim();
                    !t.is_empty()
                        && !t.eq_ignore_ascii_case("none")
                        && !t.eq_ignore_ascii_case("off")
                        && !t.eq_ignore_ascii_case("disabled")
                }
                Value::Number(n) => n.as_u64().unwrap_or(0) > 0,
                _ => false,
            })
        });
    let enable_thinking = resolve_default_thinking(
        explicit_thinking,
        req.max_completion_tokens.or(req.max_tokens),
    );
    let effort_budget = map_reasoning_effort_budget(req.reasoning_effort.as_ref());
    let tools_disabled = req
        .tool_choice
        .as_ref()
        .map(|v| {
            v.as_str().map(|s| s.eq_ignore_ascii_case("none")).unwrap_or(false)
                || v.get("type")
                    .and_then(|t| t.as_str())
                    .map(|s| s.eq_ignore_ascii_case("none"))
                    .unwrap_or(false)
        })
        .unwrap_or(false);

    let prepared_images = match prepare_request_images(&st, collect_message_images(&req.messages), false).await {
        Ok(v) => v,
        Err(resp) => return resp,
    };

    let (prompt_tokens, shared_prefix_len, images) = match format_deepseek_chat_tokens_with_effort(
        &st.tokenizer,
        st.bos_id,
        st.eos_id,
        st.image_token_id,
        &req.messages,
        &prepared_images,
        req.tools.as_ref(),
        req.tool_choice.as_ref(),
        req.response_format.as_ref(),
        enable_thinking,
        effort_budget,
    ) {
        Ok(v) => v,
        Err(e) => {
            return (StatusCode::BAD_REQUEST, Json(json!({"error": {"message": e.to_string(), "type": "invalid_request_error"}}))).into_response();
        }
    };
    if prompt_tokens.len() >= st.max_ctx {
        return (StatusCode::BAD_REQUEST, Json(json!({
            "error": {
                "message": format!("Prompt length {} exceeds max context window {}", prompt_tokens.len(), st.max_ctx),
                "type": "invalid_request_error",
                "code": "context_length_exceeded"
            }
        }))).into_response();
    }

    let avail = st.max_ctx.saturating_sub(prompt_tokens.len()).max(1);
    let default_max_toks = if enable_thinking && default_thinking_enabled() {
        default_thinking_min_max_tokens()
    } else {
        1024
    };
    let max_tokens = match naizi_guard::validate_max_tokens_bounds(
        req.max_completion_tokens.or(req.max_tokens),
        default_max_toks,
        avail,
    ) {
        Ok(v) => v,
        Err(e) => {
            return (StatusCode::BAD_REQUEST, Json(json!({
                "error": {
                    "message": e.to_string(),
                    "type": "invalid_request_error",
                    "param": "max_tokens"
                }
            }))).into_response();
        }
    };
    let reserve_profile = infer_reserve_profile(&req.messages);
    let max_thinking_tokens = resolve_thinking_budget_for_profile(
        enable_thinking,
        max_tokens,
        req.max_thinking_tokens.or(req.thinking_budget).or(thinking_obj_budget),
        effort_str_owned.as_deref(),
        reserve_profile,
    );
    let samp = match naizi_guard::validate_sampling_bounds(req.temperature, req.top_p, req.top_k, req.repetition_penalty) {
        Ok(s) => s,
        Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({"error": {"message": e.to_string(), "type": "invalid_request_error"}}))).into_response(),
    };
    let lora_scale_q8 = resolve_lora_scale_q8(&model, req.lora_scale);
    let user_salt = req.cache_salt.or(req.prompt_cache_key);
    let eff_cache_salt = merge_lora_cache_salt(user_salt, st.lora_epoch.load(Ordering::Relaxed), lora_scale_q8);
    let params = GenParams {
        max_tokens,
        max_thinking_tokens,
        temperature: samp.temperature,
        top_p: samp.top_p,
        top_k: samp.top_k,
        repetition_penalty: samp.repetition_penalty,
        stop: parse_stop(req.stop.as_ref()),
        seed: req.seed.unwrap_or(0),
        explicit_seed: req.seed.is_some(),
        start_in_thinking: enable_thinking,
        json_mode: validated_json_mode,
        json_schema: naizi_guard::CompiledSchema::from_response_format(req.response_format.as_ref()),
        logprobs: req.logprobs.unwrap_or(false),
        top_logprobs: req.top_logprobs.unwrap_or(0).min(20),
        ignore_eos: false,
        prompt_echo_logprobs: false,
        lora_scale_q8,
    };
    let want_logprobs = params.logprobs;
    let st_lp = Arc::clone(&st);

    let (tx, mut rx) = mpsc::unbounded_channel();
    let p_tok_cnt = prompt_tokens.len() as u64;
    let prediction_tokens = extract_prediction_tokens(&st.tokenizer, req.prediction.as_ref());
    if st.req_tx.send(PendingRequest { prompt_tokens, prediction_tokens, shared_prefix_len, cache_salt: eff_cache_salt, images, params, tx }).is_err() {
        return (StatusCode::SERVICE_UNAVAILABLE, Json(json!({"error": "Engine unavailable"}))).into_response();
    }
    drop(_tok_guard);
    st.prompt_tokens_total.fetch_add(p_tok_cnt, Ordering::Relaxed);

    let req_id = format!("chatcmpl-nz-{}", st.req_counter.fetch_add(1, Ordering::Relaxed));
    let created = now_unix();
    let is_stream = req.stream.unwrap_or(false);
    let has_tools = !tools_disabled && req.tools.as_ref().and_then(|t| t.as_array()).map(|a| !a.is_empty()).unwrap_or(false);
    let tool_hints = if tools_disabled { Vec::new() } else { extract_tool_schema_hints(req.tools.as_ref()) };

    if is_stream {
        let (sse_tx, sse_rx) = mpsc::unbounded_channel::<Result<Event, Infallible>>();
        tokio::spawn(async move {
            let mut parser = StreamToolParser::with_hints(has_tools, tool_hints);
            let mut dsml_suppressor = StreamDsmlSuppressor::new();
            let mut reasoning_dsml_suppressor = StreamDsmlSuppressor::new();
            let mut total_tool_calls = 0usize;
            let mut r_toks = 0usize;
            let mut last_was_reasoning = false;
            let allow_stream_tools = has_tools && !tools_disabled;
            let make_chunk = |delta: Value, finish_reason: Value, usage: Option<Value>, lp_val: Option<Value>| -> Event {
                let mut choice = json!({
                    "index": 0,
                    "delta": delta,
                    "finish_reason": finish_reason
                });
                if let Some(lp) = lp_val {
                    choice["logprobs"] = lp;
                }
                let mut obj = json!({
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [choice]
                });
                if let Some(u) = usage {
                    obj["usage"] = u;
                }
                Event::default().data(obj.to_string())
            };
            let fmt_lp = |tok_text: &str, lp_opt: Option<crate::types::TokenLogprob>| -> Option<Value> {
                let lp = lp_opt?;
                let top_arr: Vec<Value> = lp.top_logprobs.iter().map(|&(tid, lpv)| {
                    let ts = st_lp.tokenizer.decode(&[tid as u32], false).unwrap_or_default();
                    let bs: Vec<u8> = ts.as_bytes().to_vec();
                    json!({"token": ts, "logprob": lpv, "bytes": bs})
                }).collect();
                let bs: Vec<u8> = tok_text.as_bytes().to_vec();
                Some(json!({"content": [{"token": tok_text, "logprob": lp.logprob, "bytes": bs, "top_logprobs": top_arr}]}))
            };

            loop {
                let ev = tokio::select! {
                    biased;
                    _ = sse_tx.closed() => return,
                    opt = rx.recv() => match opt {
                        Some(ev) => ev,
                        None => break,
                    },
                };
                match ev {
                    TokenEvent::Token { text_delta, is_reasoning, logprob, .. } => {
                        let lp_json = if want_logprobs && !is_reasoning && !text_delta.is_empty() {
                            fmt_lp(&text_delta, logprob)
                        } else {
                            None
                        };
                        if is_reasoning {
                            r_toks += 1;
                        }
                        if !allow_stream_tools {
                            let clean_delta = if is_reasoning {
                                reasoning_dsml_suppressor.push(&text_delta)
                            } else {
                                let r_tail = reasoning_dsml_suppressor.finish();
                                if !r_tail.is_empty()
                                    && sse_tx.send(Ok(make_chunk(json!({"reasoning_content": r_tail}), Value::Null, None, None))).is_err()
                                {
                                    return;
                                }
                                dsml_suppressor.push(&text_delta)
                            };
                            let d = if is_reasoning {
                                json!({"reasoning_content": clean_delta})
                            } else {
                                json!({"content": clean_delta})
                            };
                            if !clean_delta.is_empty() && sse_tx.send(Ok(make_chunk(d, Value::Null, None, lp_json))).is_err() {
                                return;
                            }
                        } else if is_reasoning {
                            last_was_reasoning = true;
                            let emit_r = parser.push_reasoning(&text_delta);
                            if !emit_r.is_empty()
                                && sse_tx.send(Ok(make_chunk(json!({"reasoning_content": emit_r}), Value::Null, None, lp_json))).is_err()
                            {
                                return;
                            }
                        } else {
                            if last_was_reasoning {
                                last_was_reasoning = false;
                                let r_tail = parser.flush_reasoning_boundary();
                                if !r_tail.is_empty()
                                    && sse_tx.send(Ok(make_chunk(json!({"reasoning_content": r_tail}), Value::Null, None, None))).is_err()
                                {
                                    return;
                                }
                            }
                            let (emit_text, emit_calls) = parser.push_text(&text_delta);
                            if let Some(err_msg) = parser.take_parse_error() {
                                st_lp.tool_parse_errors.fetch_add(1, Ordering::Relaxed);
                                let err_ev = json!({
                                    "error": {
                                        "message": err_msg,
                                        "type": "server_error",
                                        "code": "tool_parse_error"
                                    }
                                });
                                let _ = sse_tx.send(Ok(Event::default().data(err_ev.to_string())));
                                return;
                            }
                            if !emit_text.is_empty()
                                && sse_tx.send(Ok(make_chunk(json!({"content": emit_text}), Value::Null, None, lp_json))).is_err()
                            {
                                return;
                            }
                            for tc in emit_calls {
                                total_tool_calls += 1;
                                let delta = json!({
                                    "tool_calls": [{
                                        "index": tc.index,
                                        "id": tc.id,
                                        "type": "function",
                                        "function": {
                                            "name": tc.name,
                                            "arguments": tc.arguments
                                        }
                                    }]
                                });
                                if sse_tx.send(Ok(make_chunk(delta, Value::Null, None, None))).is_err() {
                                    return;
                                }
                            }
                        }
                    }
                    TokenEvent::PromptLogprobs { .. } => {}
                    TokenEvent::Done { finish_reason, prompt_tokens, completion_tokens, cached_tokens } => {
                        let hit_length = finish_reason == "length";
                        if allow_stream_tools {
                            let (tail_text, tail_calls, tail_err) = parser.finish_with_mode(hit_length);
                            if let Some(err_msg) = tail_err {
                                st_lp.tool_parse_errors.fetch_add(1, Ordering::Relaxed);
                                let err_ev = json!({
                                    "error": {
                                        "message": err_msg,
                                        "type": "server_error",
                                        "code": "tool_parse_error"
                                    }
                                });
                                let _ = sse_tx.send(Ok(Event::default().data(err_ev.to_string())));
                                return;
                            }
                            if !tail_text.is_empty() {
                                let d = if last_was_reasoning {
                                    json!({"reasoning_content": tail_text})
                                } else {
                                    json!({"content": tail_text})
                                };
                                if sse_tx.send(Ok(make_chunk(d, Value::Null, None, None))).is_err() {
                                    return;
                                }
                            }
                            for tc in tail_calls {
                                total_tool_calls += 1;
                                let delta = json!({
                                    "tool_calls": [{
                                        "index": tc.index,
                                        "id": tc.id,
                                        "type": "function",
                                        "function": {
                                            "name": tc.name,
                                            "arguments": tc.arguments
                                        }
                                    }]
                                });
                                if sse_tx.send(Ok(make_chunk(delta, Value::Null, None, None))).is_err() {
                                    return;
                                }
                            }
                        } else {
                            let r_tail = reasoning_dsml_suppressor.finish();
                            if !r_tail.is_empty()
                                && sse_tx.send(Ok(make_chunk(json!({"reasoning_content": r_tail}), Value::Null, None, None))).is_err()
                            {
                                return;
                            }
                            let tail_text = dsml_suppressor.finish();
                            if !tail_text.is_empty()
                                && sse_tx.send(Ok(make_chunk(json!({"content": tail_text}), Value::Null, None, None))).is_err()
                            {
                                return;
                            }
                        }
                        let final_fr = if hit_length {
                            "length".to_string()
                        } else if total_tool_calls > 0 {
                            "tool_calls".to_string()
                        } else {
                            finish_reason
                        };
                        let usage = json!({
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": completion_tokens,
                            "total_tokens": prompt_tokens + completion_tokens,
                            "reasoning_tokens": r_toks,
                            "prompt_tokens_details": {
                                "cached_tokens": cached_tokens
                            },
                            "completion_tokens_details": {
                                "reasoning_tokens": r_toks
                            }
                        });
                        let _ = sse_tx.send(Ok(make_chunk(json!({}), Value::String(final_fr), Some(usage), None)));
                        let _ = sse_tx.send(Ok(Event::default().data("[DONE]")));
                        return;
                    }
                }
            }
        });
        return sse_no_buffer_response(
            Sse::new(UnboundedReceiverStream::new(sse_rx))
                .keep_alive(KeepAlive::new().interval(std::time::Duration::from_secs(5)))
                .into_response(),
        );
    }

    let mut content = String::new();
    let mut reasoning = String::new();
    let mut finish_reason = "stop".to_string();
    let mut p_toks = 0usize;
    let mut c_toks = 0usize;
    let mut r_toks = 0usize;
    let mut cached_toks = 0usize;

    let mut lp_content: Vec<Value> = Vec::new();
    while let Some(ev) = rx.recv().await {
        match ev {
            TokenEvent::Token { text_delta, is_reasoning, logprob, .. } => {
                if want_logprobs && !is_reasoning && !text_delta.is_empty() {
                    if let Some(lp) = logprob {
                        let top_arr: Vec<Value> = lp.top_logprobs.iter().map(|&(tid, lpv)| {
                            let ts = st_lp.tokenizer.decode(&[tid as u32], false).unwrap_or_default();
                            let bs: Vec<u8> = ts.as_bytes().to_vec();
                            json!({"token": ts, "logprob": lpv, "bytes": bs})
                        }).collect();
                        let bs: Vec<u8> = text_delta.as_bytes().to_vec();
                        lp_content.push(json!({"token": text_delta, "logprob": lp.logprob, "bytes": bs, "top_logprobs": top_arr}));
                    }
                }
                if is_reasoning {
                    r_toks += 1;
                    reasoning.push_str(&text_delta);
                } else {
                    content.push_str(&text_delta);
                }
            }
            TokenEvent::PromptLogprobs { .. } => {}
            TokenEvent::Done { finish_reason: fr, prompt_tokens, completion_tokens, cached_tokens } => {
                finish_reason = fr;
                p_toks = prompt_tokens;
                c_toks = completion_tokens;
                cached_toks = cached_tokens;
                break;
            }
        }
    }

    if !reasoning.is_empty() {
        reasoning = strip_reasoning_tool_markup(&reasoning);
    }
    let hit_length = finish_reason == "length";
    let (clean_content, tool_calls) = if tools_disabled || !has_tools {
        if !reasoning.is_empty() {
            reasoning = strip_suppressed_dsml(&reasoning);
        }
        (strip_suppressed_dsml(&content), None)
    } else {
        match parse_tool_calls_checked(&content, &tool_hints, hit_length) {
            Ok(v) => v,
            Err(err_msg) => {
                st.tool_parse_errors.fetch_add(1, Ordering::Relaxed);
                return tool_parse_err_resp(err_msg, false);
            }
        }
    };
    if tool_calls.is_some() && !hit_length {
        finish_reason = "tool_calls".to_string();
    }
    let mut msg = json!({
        "role": "assistant",
        "content": if clean_content.is_empty() && tool_calls.is_some() { Value::Null } else { Value::String(clean_content) },
    });
    if !reasoning.is_empty() {
        msg["reasoning_content"] = Value::String(reasoning);
    }
    if let Some(tc) = tool_calls {
        msg["tool_calls"] = tc;
    }

    let mut choice0 = json!({
        "index": 0,
        "message": msg,
        "finish_reason": finish_reason
    });
    if want_logprobs {
        choice0["logprobs"] = json!({"content": lp_content});
    }

    Json(json!({
        "id": req_id,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [choice0],
        "usage": {
            "prompt_tokens": p_toks,
            "completion_tokens": c_toks,
            "total_tokens": p_toks + c_toks,
            "reasoning_tokens": r_toks,
            "prompt_tokens_details": {
                "cached_tokens": cached_toks
            },
            "completion_tokens_details": {
                "reasoning_tokens": r_toks
            }
        }
    }))
    .into_response()
}

pub(crate) async fn completions_handler(
    State(st): State<Arc<AppState>>,
    Json(req): Json<RawCompletionReq>,
) -> Response {
    let (_tok_guard, model) = match admit_and_resolve_model(&st, req.model.as_deref(), false) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let echo_prompt_str: Option<String> = match &req.prompt {
        Value::String(s) => Some(s.clone()),
        Value::Array(arr) if arr.first().and_then(|v| v.as_str()).is_some() => {
            arr.first().and_then(|v| v.as_str()).map(|s| s.to_string())
        }
        _ => None,
    };
    let mut prompt_tokens: Vec<i32> = Vec::new();
    match &req.prompt {
        Value::Array(arr) if arr.first().and_then(|v| v.as_i64()).is_some() => {
            if req.add_special_tokens.unwrap_or(false) {
                prompt_tokens.push(st.bos_id);
            }
            let vocab_size = st.tokenizer.get_vocab_size(true);
            prompt_tokens.reserve(arr.len());
            for v in arr {
                let Some(tid) = v.as_i64() else {
                    return (StatusCode::BAD_REQUEST, Json(json!({"error": "prompt token array must contain integers"}))).into_response();
                };
                if tid < 0 || (tid as usize) >= vocab_size {
                    return (
                        StatusCode::BAD_REQUEST,
                        Json(json!({"error": {"message": format!("prompt token id {} is out of vocabulary range [0, {})", tid, vocab_size), "type": "invalid_request_error"}})),
                    )
                        .into_response();
                }
                prompt_tokens.push(tid as i32);
            }
        }
        Value::String(s) => {
            prompt_tokens.reserve(s.len() / 4 + 8);
            let add_bos = req.add_special_tokens.unwrap_or(true);
            if let Err(e) = crate::template::encode_text_chunked_fast(&st.tokenizer, s.as_str(), &mut prompt_tokens) {
                return (StatusCode::BAD_REQUEST, Json(json!({"error": e.to_string()}))).into_response();
            }
            if add_bos && prompt_tokens.first().copied() != Some(st.bos_id) {
                prompt_tokens.insert(0, st.bos_id);
            }
        }
        Value::Array(arr) => {
            let s = arr.first().and_then(|v| v.as_str()).unwrap_or("");
            prompt_tokens.reserve(s.len() / 4 + 8);
            let add_bos = req.add_special_tokens.unwrap_or(true);
            if let Err(e) = crate::template::encode_text_chunked_fast(&st.tokenizer, s, &mut prompt_tokens) {
                return (StatusCode::BAD_REQUEST, Json(json!({"error": e.to_string()}))).into_response();
            }
            if add_bos && prompt_tokens.first().copied() != Some(st.bos_id) {
                prompt_tokens.insert(0, st.bos_id);
            }
        }
        _ => {}
    }

    if prompt_tokens.is_empty() {
        return (StatusCode::BAD_REQUEST, Json(json!({"error": "Prompt cannot be empty"}))).into_response();
    }
    if prompt_tokens.len() >= st.max_ctx {
        return (StatusCode::BAD_REQUEST, Json(json!({
            "error": {
                "message": format!("Prompt length {} exceeds max context window {}", prompt_tokens.len(), st.max_ctx),
                "type": "invalid_request_error",
                "code": "context_length_exceeded"
            }
        }))).into_response();
    }
    let avail = st.max_ctx.saturating_sub(prompt_tokens.len()).max(1);
    let want_echo = req.echo.unwrap_or(false);
    let want_lp = match &req.logprobs {
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_u64().unwrap_or(0) > 0,
        _ => false,
    };
    let prompt_echo_logprobs = want_echo && want_lp;
    let lora_scale_q8 = resolve_lora_scale_q8(&model, req.lora_scale);
    let user_salt = req.cache_salt.or(req.prompt_cache_key);
    let eff_cache_salt = merge_lora_cache_salt(user_salt, st.lora_epoch.load(Ordering::Relaxed), lora_scale_q8);
    let max_tokens = match naizi_guard::validate_max_tokens_bounds(req.max_tokens, 128, avail) {
        Ok(v) => v,
        Err(e) => {
            return (StatusCode::BAD_REQUEST, Json(json!({
                "error": {
                    "message": e.to_string(),
                    "type": "invalid_request_error",
                    "param": "max_tokens"
                }
            }))).into_response();
        }
    };
    let samp = match naizi_guard::validate_sampling_bounds(req.temperature, req.top_p, req.top_k, None) {
        Ok(s) => s,
        Err(e) => return api_err(StatusCode::BAD_REQUEST, "invalid_request_error", e.to_string(), false),
    };
    let want_lp_top: usize = match &req.logprobs {
        Some(Value::Number(n)) => n.as_u64().unwrap_or(0).min(20) as usize,
        _ => 0,
    };
    let params = GenParams {
        max_tokens,
        max_thinking_tokens: 0,
        temperature: samp.temperature,
        top_p: samp.top_p,
        top_k: samp.top_k,
        repetition_penalty: 1.0,
        stop: parse_stop(req.stop.as_ref()),
        seed: req.seed.unwrap_or(0),
        explicit_seed: req.seed.is_some(),
        start_in_thinking: false,
        json_mode: None,
        json_schema: None,
        logprobs: want_lp,
        top_logprobs: want_lp_top,
        ignore_eos: req.ignore_eos.unwrap_or(false),
        prompt_echo_logprobs,
        lora_scale_q8,
    };

    let (tx, mut rx) = mpsc::unbounded_channel();
    let p_tok_cnt = prompt_tokens.len() as u64;
    let (echo_tok_strs, echo_tok_offs) = if prompt_echo_logprobs {
        let mut ts = Vec::with_capacity(prompt_tokens.len());
        let mut offs = Vec::with_capacity(prompt_tokens.len());
        let mut cur_off = 0usize;
        for &tid in &prompt_tokens {
            let s = st.tokenizer.decode(&[tid as u32], false).unwrap_or_default();
            offs.push(cur_off);
            cur_off += s.len();
            ts.push(s);
        }
        (ts, offs)
    } else {
        (Vec::new(), Vec::new())
    };
    let prediction_tokens = extract_prediction_tokens(&st.tokenizer, req.prediction.as_ref());
    if st.req_tx.send(PendingRequest { prompt_tokens, prediction_tokens, shared_prefix_len: None, cache_salt: eff_cache_salt, images: Vec::new(), params, tx }).is_err() {
        return (StatusCode::SERVICE_UNAVAILABLE, Json(json!({"error": "Engine unavailable"}))).into_response();
    }
    drop(_tok_guard);
    st.prompt_tokens_total.fetch_add(p_tok_cnt, Ordering::Relaxed);

    let req_id = format!("cmpl-nz-{}", st.req_counter.fetch_add(1, Ordering::Relaxed));
    let created = now_unix();

    if req.stream.unwrap_or(false) {
        let st_s = Arc::clone(&st);
        let echo_s = if want_echo { echo_prompt_str.clone() } else { None };
        let (sse_tx, sse_rx) = mpsc::unbounded_channel::<Result<Event, Infallible>>();
        tokio::spawn(async move {
            let mut byte_off = 0usize;
            if let Some(ref ps) = echo_s {
                if !prompt_echo_logprobs && !ps.is_empty() {
                    let chunk = json!({
                        "id": req_id, "object": "text_completion", "created": created, "model": model,
                        "choices": [{"text": ps, "index": 0, "logprobs": Value::Null, "finish_reason": Value::Null}]
                    });
                    byte_off = ps.len();
                    let _ = sse_tx.send(Ok(Event::default().data(chunk.to_string())));
                }
            }
            loop {
                let ev = tokio::select! {
                    _ = sse_tx.closed() => break,
                    maybe_ev = rx.recv() => match maybe_ev {
                        Some(ev) => ev,
                        None => break,
                    }
                };
                match ev {
                    TokenEvent::Token { text_delta, logprob, .. } => {
                        let lp_json = if want_lp {
                            logprob.map(|lp| {
                                let mut top_map = serde_json::Map::new();
                                for (tid, lpv) in &lp.top_logprobs {
                                    let tstr = st_s.tokenizer.decode(&[*tid as u32], false).unwrap_or_default();
                                    top_map.insert(tstr, json!(lpv));
                                }
                                json!({
                                    "tokens": [&text_delta],
                                    "token_logprobs": [lp.logprob],
                                    "top_logprobs": if top_map.is_empty() { Value::Null } else { json!([Value::Object(top_map)]) },
                                    "text_offset": [byte_off],
                                })
                            }).unwrap_or(Value::Null)
                        } else {
                            Value::Null
                        };
                        byte_off += text_delta.len();
                        let chunk = json!({
                            "id": req_id, "object": "text_completion", "created": created, "model": model,
                            "choices": [{"text": text_delta, "index": 0, "logprobs": lp_json, "finish_reason": Value::Null}]
                        });
                        if sse_tx.send(Ok(Event::default().data(chunk.to_string()))).is_err() {
                            break;
                        }
                    }
                    TokenEvent::PromptLogprobs { token_logprobs } => {
                        let echo_txt = echo_s.as_deref().unwrap_or("");
                        byte_off += echo_txt.len();
                        let mut lp_obj = json!({
                            "tokens": echo_tok_strs,
                            "token_logprobs": token_logprobs,
                            "text_offset": echo_tok_offs,
                        });
                        if want_lp_top > 0 {
                            lp_obj["top_logprobs"] = json!(vec![Value::Null; token_logprobs.len()]);
                        }
                        let chunk = json!({
                            "id": req_id, "object": "text_completion", "created": created, "model": model,
                            "choices": [{"text": echo_txt, "index": 0, "logprobs": lp_obj, "finish_reason": Value::Null}]
                        });
                        let _ = sse_tx.send(Ok(Event::default().data(chunk.to_string())));
                    }
                    TokenEvent::Done { finish_reason, prompt_tokens, completion_tokens, cached_tokens } => {
                        let chunk = json!({
                            "id": req_id, "object": "text_completion", "created": created, "model": model,
                            "choices": [{"text": "", "index": 0, "finish_reason": finish_reason}],
                            "usage": {
                                "prompt_tokens": prompt_tokens,
                                "completion_tokens": completion_tokens,
                                "total_tokens": prompt_tokens + completion_tokens,
                                "prompt_tokens_details": {"cached_tokens": cached_tokens}
                            }
                        });
                        let _ = sse_tx.send(Ok(Event::default().data(chunk.to_string())));
                        let _ = sse_tx.send(Ok(Event::default().data("[DONE]")));
                        break;
                    }
                }
            }
        });
        return sse_no_buffer_response(
            Sse::new(UnboundedReceiverStream::new(sse_rx))
                .keep_alive(KeepAlive::new().interval(std::time::Duration::from_secs(5)))
                .into_response(),
        );
    }

    let mut text = String::new();
    let mut finish_reason = "stop".to_string();
    let mut p_toks = 0usize;
    let mut c_toks = 0usize;
    let mut cached_toks = 0usize;
    let mut echoed_lps: Option<Vec<Option<f32>>> = None;
    let mut gen_tokens: Vec<String> = Vec::new();
    let mut gen_lps: Vec<Option<f32>> = Vec::new();
    let mut gen_tops: Vec<Value> = Vec::new();
    let mut gen_offsets: Vec<usize> = Vec::new();
    let base_off = if want_echo { echo_prompt_str.as_ref().map(|s| s.len()).unwrap_or(0) } else { 0 };
    while let Some(ev) = rx.recv().await {
        match ev {
            TokenEvent::Token { text_delta, logprob, .. } => {
                if want_lp {
                    gen_offsets.push(base_off + text.len());
                    gen_tokens.push(text_delta.clone());
                    if let Some(lp) = logprob {
                        gen_lps.push(Some(lp.logprob));
                        if want_lp_top > 0 {
                            let mut top_map = serde_json::Map::new();
                            for (tid, lpv) in &lp.top_logprobs {
                                let tstr = st.tokenizer.decode(&[*tid as u32], false).unwrap_or_default();
                                top_map.insert(tstr, json!(lpv));
                            }
                            gen_tops.push(Value::Object(top_map));
                        }
                    } else {
                        gen_lps.push(None);
                        if want_lp_top > 0 {
                            gen_tops.push(Value::Null);
                        }
                    }
                }
                text.push_str(&text_delta);
            }
            TokenEvent::PromptLogprobs { token_logprobs } => echoed_lps = Some(token_logprobs),
            TokenEvent::Done { finish_reason: fr, prompt_tokens, completion_tokens, cached_tokens } => {
                finish_reason = fr;
                p_toks = prompt_tokens;
                c_toks = completion_tokens;
                cached_toks = cached_tokens;
                break;
            }
        }
    }
    if want_echo {
        if let Some(ref ps) = echo_prompt_str {
            text.insert_str(0, ps);
        }
    }
    let mut choice0 = json!({"text": text, "index": 0, "finish_reason": finish_reason});
    if let Some(mut lps) = echoed_lps {
        let n_echo = lps.len();
        let mut all_tokens = echo_tok_strs;
        all_tokens.resize(n_echo, String::new());
        all_tokens.extend(gen_tokens);
        let mut all_offsets = echo_tok_offs;
        all_offsets.resize(n_echo, base_off);
        all_offsets.extend(gen_offsets);
        lps.extend(gen_lps);
        let mut lp_obj = json!({
            "tokens": all_tokens,
            "token_logprobs": lps,
            "text_offset": all_offsets,
        });
        if want_lp_top > 0 {
            let mut all_tops = vec![Value::Null; n_echo];
            all_tops.extend(gen_tops);
            lp_obj["top_logprobs"] = json!(all_tops);
        }
        choice0["logprobs"] = lp_obj;
    } else if want_lp {
        let mut lp_obj = json!({
            "tokens": gen_tokens,
            "token_logprobs": gen_lps,
            "text_offset": gen_offsets,
        });
        if want_lp_top > 0 {
            lp_obj["top_logprobs"] = json!(gen_tops);
        }
        choice0["logprobs"] = lp_obj;
    }
    Json(json!({
        "id": req_id,
        "object": "text_completion",
        "created": created,
        "model": model,
        "choices": [choice0],
        "usage": {
            "prompt_tokens": p_toks,
            "completion_tokens": c_toks,
            "total_tokens": p_toks + c_toks,
            "prompt_tokens_details": {"cached_tokens": cached_toks}
        }
    }))
    .into_response()
}

pub(crate) async fn anthropic_messages_handler(
    State(st): State<Arc<AppState>>,
    Json(req): Json<AnthropicReq>,
) -> Response {
    let (_tok_guard, model) = match admit_and_resolve_model(&st, req.model.as_deref(), true) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    if let Err(e) = validate_tools_array_strict(req.tools.as_ref(), true) {
        return schema_err_resp(e, true);
    }
    let mut all_msgs = Vec::with_capacity(req.messages.len() + 1);
    if let Some(sys) = req.system {
        all_msgs.push(ChatMessage {
            role: "system".to_string(),
            content: sys,
            name: None,
            tool_call_id: None,
            tool_calls: None,
        });
    }
    all_msgs.extend(req.messages);

    let explicit_thinking = req
        .thinking
        .as_ref()
        .and_then(|v| v.get("type").and_then(|t| t.as_str()))
        .map(|t| t == "enabled");
    let enable_thinking = resolve_default_thinking(explicit_thinking, req.max_tokens);
    let explicit_budget = req
        .thinking
        .as_ref()
        .and_then(|v| v.get("budget_tokens").and_then(|b| b.as_u64()))
        .map(|b| b as usize);

    let prepared_images = match prepare_request_images(&st, collect_message_images(&all_msgs), true).await {
        Ok(v) => v,
        Err(resp) => return resp,
    };

    let norm_tool_choice = normalize_anthropic_tool_choice(req.tool_choice.as_ref());
    let tools_disabled = norm_tool_choice
        .as_ref()
        .and_then(|v| v.as_str())
        .map(|s| s.eq_ignore_ascii_case("none"))
        .unwrap_or(false);

    let (prompt_tokens, shared_prefix_len, images) = match format_deepseek_chat_tokens(
        &st.tokenizer,
        st.bos_id,
        st.eos_id,
        st.image_token_id,
        &all_msgs,
        &prepared_images,
        req.tools.as_ref(),
        norm_tool_choice.as_ref(),
        None,
        enable_thinking,
    ) {
        Ok(v) => v,
        Err(e) => return api_err(StatusCode::BAD_REQUEST, "invalid_request_error", e.to_string(), true),
    };
    if prompt_tokens.len() >= st.max_ctx {
        return api_err(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!("Prompt length {} exceeds max context window {}", prompt_tokens.len(), st.max_ctx),
            true,
        );
    }

    let avail = st.max_ctx.saturating_sub(prompt_tokens.len()).max(1);
    let default_max_toks = if enable_thinking && default_thinking_enabled() {
        default_thinking_min_max_tokens()
    } else {
        1024
    };
    let max_tokens = match naizi_guard::validate_max_tokens_bounds(req.max_tokens, default_max_toks, avail) {
        Ok(v) => v,
        Err(e) => return api_err(StatusCode::BAD_REQUEST, "invalid_request_error", e.to_string(), true),
    };
    let samp = match naizi_guard::validate_sampling_bounds(req.temperature, req.top_p, req.top_k, None) {
        Ok(s) => s,
        Err(e) => return api_err(StatusCode::BAD_REQUEST, "invalid_request_error", e.to_string(), true),
    };
    let reserve_profile = infer_reserve_profile(&all_msgs);
    let max_thinking_tokens = resolve_thinking_budget_for_profile(
        enable_thinking,
        max_tokens,
        explicit_budget,
        None,
        reserve_profile,
    );
    let lora_scale_q8 = resolve_lora_scale_q8(&model, req.lora_scale);
    let user_salt = req.cache_salt.or(req.prompt_cache_key);
    let eff_cache_salt = merge_lora_cache_salt(user_salt, st.lora_epoch.load(Ordering::Relaxed), lora_scale_q8);
    let params = GenParams {
        max_tokens,
        max_thinking_tokens,
        temperature: samp.temperature,
        top_p: samp.top_p,
        top_k: samp.top_k,
        repetition_penalty: 1.0,
        stop: req.stop_sequences.unwrap_or_default(),
        seed: 0,
        explicit_seed: false,
        start_in_thinking: enable_thinking,
        json_mode: None,
        json_schema: None,
        logprobs: false,
        top_logprobs: 0,
        ignore_eos: false,
        prompt_echo_logprobs: false,
        lora_scale_q8,
    };

    let (tx, mut rx) = mpsc::unbounded_channel();
    let p_tok_cnt = prompt_tokens.len() as u64;
    let prediction_tokens = extract_prediction_tokens(&st.tokenizer, req.prediction.as_ref());
    if st.req_tx.send(PendingRequest { prompt_tokens, prediction_tokens, shared_prefix_len, cache_salt: eff_cache_salt, images, params, tx }).is_err() {
        return api_err(StatusCode::SERVICE_UNAVAILABLE, "overloaded_error", "Engine unavailable", true);
    }
    drop(_tok_guard);
    st.prompt_tokens_total.fetch_add(p_tok_cnt, Ordering::Relaxed);

    let msg_id = format!("msg_nz_{}", st.req_counter.fetch_add(1, Ordering::Relaxed));
    let has_tools = !tools_disabled && req.tools.as_ref().and_then(|t| t.as_array()).map(|a| !a.is_empty()).unwrap_or(false);
    let tool_hints = if has_tools { extract_tool_schema_hints(req.tools.as_ref()) } else { Vec::new() };

    if req.stream.unwrap_or(false) {
        let st_stream = Arc::clone(&st);
        let (sse_tx, sse_rx) = mpsc::unbounded_channel::<Result<Event, Infallible>>();
        tokio::spawn(async move {
            let mut parser = StreamToolParser::with_hints(has_tools, tool_hints);
            let mut dsml_suppressor = StreamDsmlSuppressor::new();
            let mut reasoning_dsml_suppressor = StreamDsmlSuppressor::new();
            let allow_stream_tools = has_tools && !tools_disabled;
            let mut open_block: Option<(usize, &'static str)> = None;
            let mut next_block_idx = 0usize;
            let mut total_tool_calls = 0usize;

            let send_ev = |name: &'static str, payload: Value| -> bool {
                sse_tx.send(Ok(Event::default().event(name).data(payload.to_string()))).is_ok()
            };

            if !send_ev("message_start", json!({
                "type": "message_start",
                "message": {
                    "id": msg_id,
                    "type": "message",
                    "role": "assistant",
                    "model": model,
                    "content": [],
                    "stop_reason": Value::Null,
                    "stop_sequence": Value::Null,
                    "usage": {"input_tokens": p_tok_cnt, "output_tokens": 0}
                }
            })) {
                return;
            }

            let close_open = |open: &mut Option<(usize, &'static str)>| -> bool {
                if let Some((idx, _)) = open.take() {
                    return send_ev("content_block_stop", json!({"type": "content_block_stop", "index": idx}));
                }
                true
            };

            let emit_text_or_thinking = |kind: &'static str, delta: &str, open: &mut Option<(usize, &'static str)>, next_idx: &mut usize| -> bool {
                if delta.is_empty() {
                    return true;
                }
                let block_idx = match *open {
                    Some((idx, k)) if k == kind => idx,
                    _ => {
                        if !close_open(open) {
                            return false;
                        }
                        let idx = *next_idx;
                        *next_idx += 1;
                        let cb = if kind == "thinking" {
                            json!({"type": "thinking", "thinking": ""})
                        } else {
                            json!({"type": "text", "text": ""})
                        };
                        if !send_ev("content_block_start", json!({"type": "content_block_start", "index": idx, "content_block": cb})) {
                            return false;
                        }
                        *open = Some((idx, kind));
                        idx
                    }
                };
                let d_obj = if kind == "thinking" {
                    json!({"type": "thinking_delta", "thinking": delta})
                } else {
                    json!({"type": "text_delta", "text": delta})
                };
                send_ev("content_block_delta", json!({"type": "content_block_delta", "index": block_idx, "delta": d_obj}))
            };

            let emit_tool_use = |tc: ParsedToolCall, open: &mut Option<(usize, &'static str)>, next_idx: &mut usize| -> bool {
                if !close_open(open) {
                    return false;
                }
                let idx = *next_idx;
                *next_idx += 1;
                let tid = tc.id.replace("call_nz_", "toolu_nz_");
                if !send_ev("content_block_start", json!({
                    "type": "content_block_start",
                    "index": idx,
                    "content_block": {"type": "tool_use", "id": tid, "name": tc.name, "input": {}}
                })) {
                    return false;
                }
                if !send_ev("content_block_delta", json!({
                    "type": "content_block_delta",
                    "index": idx,
                    "delta": {"type": "input_json_delta", "partial_json": tc.arguments}
                })) {
                    return false;
                }
                send_ev("content_block_stop", json!({"type": "content_block_stop", "index": idx}))
            };

            let mut last_was_reasoning = false;
            loop {
                let ev = tokio::select! {
                    biased;
                    _ = sse_tx.closed() => return,
                    opt = rx.recv() => match opt {
                        Some(ev) => ev,
                        None => break,
                    },
                };
                match ev {
                    TokenEvent::Token { text_delta, is_reasoning, .. } => {
                        if !allow_stream_tools {
                            let clean_delta = if is_reasoning {
                                reasoning_dsml_suppressor.push(&text_delta)
                            } else {
                                let r_tail = reasoning_dsml_suppressor.finish();
                                if !r_tail.is_empty()
                                    && !emit_text_or_thinking("thinking", &r_tail, &mut open_block, &mut next_block_idx)
                                {
                                    return;
                                }
                                dsml_suppressor.push(&text_delta)
                            };
                            let kind = if is_reasoning { "thinking" } else { "text" };
                            if !emit_text_or_thinking(kind, &clean_delta, &mut open_block, &mut next_block_idx) {
                                return;
                            }
                        } else if is_reasoning {
                            last_was_reasoning = true;
                            let emit_r = parser.push_reasoning(&text_delta);
                            if !emit_text_or_thinking("thinking", &emit_r, &mut open_block, &mut next_block_idx) {
                                return;
                            }
                        } else {
                            if last_was_reasoning {
                                last_was_reasoning = false;
                                let r_tail = parser.flush_reasoning_boundary();
                                if !emit_text_or_thinking("thinking", &r_tail, &mut open_block, &mut next_block_idx) {
                                    return;
                                }
                            }
                            let (emit_text, emit_calls) = parser.push_text(&text_delta);
                            if let Some(err_msg) = parser.take_parse_error() {
                                st_stream.tool_parse_errors.fetch_add(1, Ordering::Relaxed);
                                let _ = close_open(&mut open_block);
                                let _ = send_ev("error", json!({
                                    "type": "error",
                                    "error": {
                                        "type": "api_error",
                                        "code": "tool_parse_error",
                                        "message": err_msg
                                    }
                                }));
                                return;
                            }
                            if !emit_text_or_thinking("text", &emit_text, &mut open_block, &mut next_block_idx) {
                                return;
                            }
                            for tc in emit_calls {
                                total_tool_calls += 1;
                                if !emit_tool_use(tc, &mut open_block, &mut next_block_idx) {
                                    return;
                                }
                            }
                        }
                    }
                    TokenEvent::PromptLogprobs { .. } => {}
                    TokenEvent::Done { finish_reason, prompt_tokens, completion_tokens, cached_tokens } => {
                        let hit_length = finish_reason == "length";
                        if allow_stream_tools {
                            let (tail_text, tail_calls, tail_err) = parser.finish_with_mode(hit_length);
                            if let Some(err_msg) = tail_err {
                                st_stream.tool_parse_errors.fetch_add(1, Ordering::Relaxed);
                                let _ = close_open(&mut open_block);
                                let _ = send_ev("error", json!({
                                    "type": "error",
                                    "error": {
                                        "type": "api_error",
                                        "code": "tool_parse_error",
                                        "message": err_msg
                                    }
                                }));
                                return;
                            }
                            let tail_kind = if last_was_reasoning { "thinking" } else { "text" };
                            if !emit_text_or_thinking(tail_kind, &tail_text, &mut open_block, &mut next_block_idx) {
                                return;
                            }
                            for tc in tail_calls {
                                total_tool_calls += 1;
                                if !emit_tool_use(tc, &mut open_block, &mut next_block_idx) {
                                    return;
                                }
                            }
                        } else {
                            let r_tail = reasoning_dsml_suppressor.finish();
                            if !r_tail.is_empty()
                                && !emit_text_or_thinking("thinking", &r_tail, &mut open_block, &mut next_block_idx)
                            {
                                return;
                            }
                            let tail_text = dsml_suppressor.finish();
                            if !emit_text_or_thinking("text", &tail_text, &mut open_block, &mut next_block_idx) {
                                return;
                            }
                        }
                        if !close_open(&mut open_block) {
                            return;
                        }
                        let sr = if hit_length {
                            "max_tokens"
                        } else if total_tool_calls > 0 {
                            "tool_use"
                        } else {
                            "end_turn"
                        };
                        let _ = send_ev("message_delta", json!({
                            "type": "message_delta",
                            "delta": {"stop_reason": sr, "stop_sequence": Value::Null},
                            "usage": {
                                "input_tokens": prompt_tokens,
                                "output_tokens": completion_tokens,
                                "cache_read_input_tokens": cached_tokens
                            }
                        }));
                        let _ = send_ev("message_stop", json!({"type": "message_stop"}));
                        return;
                    }
                }
            }
        });
        return sse_no_buffer_response(
            Sse::new(UnboundedReceiverStream::new(sse_rx))
                .keep_alive(KeepAlive::new().interval(std::time::Duration::from_secs(5)))
                .into_response(),
        );
    }

    let mut text = String::new();
    let mut thinking = String::new();
    let mut stop_reason = "end_turn".to_string();
    let mut p_toks = 0usize;
    let mut c_toks = 0usize;
    let mut cached_toks = 0usize;
    while let Some(ev) = rx.recv().await {
        match ev {
            TokenEvent::Token { text_delta, is_reasoning, .. } => {
                if is_reasoning {
                    thinking.push_str(&text_delta);
                } else {
                    text.push_str(&text_delta);
                }
            }
            TokenEvent::PromptLogprobs { .. } => {}
            TokenEvent::Done { finish_reason, prompt_tokens, completion_tokens, cached_tokens } => {
                stop_reason = if finish_reason == "length" { "max_tokens".to_string() } else { "end_turn".to_string() };
                p_toks = prompt_tokens;
                c_toks = completion_tokens;
                cached_toks = cached_tokens;
                break;
            }
        }
    }

    if !thinking.is_empty() {
        thinking = strip_reasoning_tool_markup(&thinking);
    }
    let hit_length = stop_reason == "max_tokens";
    let (clean_text, parsed_tcs) = if !has_tools {
        if !thinking.is_empty() {
            thinking = strip_suppressed_dsml(&thinking);
        }
        (strip_suppressed_dsml(&text), None)
    } else {
        match parse_tool_calls_checked(&text, &tool_hints, hit_length) {
            Ok(v) => v,
            Err(err_msg) => {
                st.tool_parse_errors.fetch_add(1, Ordering::Relaxed);
                return tool_parse_err_resp(err_msg, true);
            }
        }
    };
    let mut content_blocks = Vec::new();
    if !thinking.is_empty() {
        content_blocks.push(json!({"type": "thinking", "thinking": thinking}));
    }
    if !clean_text.is_empty() || parsed_tcs.is_none() {
        content_blocks.push(json!({"type": "text", "text": clean_text}));
    }
    if let Some(Value::Array(arr)) = parsed_tcs {
        if !arr.is_empty() {
            if !hit_length {
                stop_reason = "tool_use".to_string();
            }
            for item in arr {
                let id = item
                    .get("id")
                    .and_then(|v| v.as_str())
                    .unwrap_or("toolu_nz_0")
                    .replace("call_nz_", "toolu_nz_");
                let name = item
                    .pointer("/function/name")
                    .and_then(|v| v.as_str())
                    .unwrap_or("unknown");
                let args_str = item
                    .pointer("/function/arguments")
                    .and_then(|v| v.as_str())
                    .unwrap_or("{}");
                let input = serde_json::from_str::<Value>(args_str).unwrap_or_else(|_| json!({}));
                content_blocks.push(json!({
                    "type": "tool_use",
                    "id": id,
                    "name": name,
                    "input": input
                }));
            }
        }
    }

    Json(json!({
        "id": msg_id,
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content_blocks,
        "stop_reason": stop_reason,
        "stop_sequence": Value::Null,
        "usage": {
            "input_tokens": p_toks,
            "output_tokens": c_toks,
            "cache_read_input_tokens": cached_toks
        }
    }))
    .into_response()
}


pub(crate) async fn responses_handler(
    State(st): State<Arc<AppState>>,
    Json(req): Json<ResponsesReq>,
) -> Response {
    let (_tok_guard, model) = match admit_and_resolve_model(&st, req.model.as_deref(), false) {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let validated_json_mode = match validate_responses_text_format(req.text.as_ref()) {
        Ok(m) => m,
        Err(e) => return schema_err_resp(e, false),
    };
    let compiled_resp_schema: Option<Arc<naizi_guard::CompiledSchema>> = req
        .text
        .as_ref()
        .and_then(|t| t.get("format"))
        .and_then(|f| {
            let ft = f.get("type").and_then(|v| v.as_str()).unwrap_or("");
            if ft == "json_schema" {
                f.get("schema")
                    .or_else(|| f.get("json_schema").and_then(|j| j.get("schema")))
                    .map(|s| Arc::new(naizi_guard::CompiledSchema::compile(s)))
            } else {
                None
            }
        });
    let synth_response_format: Option<Value> = req.text.as_ref().and_then(|t| t.get("format")).and_then(|f| {
        let ft = f.get("type").and_then(|v| v.as_str()).unwrap_or("");
        if ft == "json_object" {
            Some(json!({"type": "json_object"}))
        } else if ft == "json_schema" {
            let inner = f.get("json_schema").unwrap_or(f);
            Some(json!({"type": "json_schema", "json_schema": inner}))
        } else {
            None
        }
    });
    let normalized_tools: Option<Value> = req.tools.as_ref().and_then(|ts| {
        let arr = ts.as_array()?;
        if arr.is_empty() {
            return None;
        }
        let mapped: Vec<Value> = arr
            .iter()
            .map(|t| {
                if t.get("function").is_some() {
                    t.clone()
                } else {
                    json!({
                        "type": "function",
                        "function": {
                            "name": t.get("name").cloned().unwrap_or(json!("tool")),
                            "description": t.get("description").cloned().unwrap_or(json!("")),
                            "parameters": t.get("parameters").cloned().unwrap_or(json!({"type":"object"})),
                        }
                    })
                }
            })
            .collect();
        Some(Value::Array(mapped))
    });
    if let Err(e) = validate_tools_array_strict(normalized_tools.as_ref(), false) {
        return schema_err_resp(e, false);
    }
    let samp = match naizi_guard::validate_sampling_bounds(req.temperature, req.top_p, None, None) {
        Ok(s) => s,
        Err(e) => return api_err(StatusCode::BAD_REQUEST, "invalid_request_error", e.to_string(), false),
    };

    let mut msgs: Vec<ChatMessage> = Vec::new();
    if let Some(inst) = req.instructions {
        if !inst.trim().is_empty() {
            msgs.push(ChatMessage {
                role: "system".to_string(),
                content: Value::String(inst),
                name: None,
                tool_call_id: None,
                tool_calls: None,
            });
        }
    }
    match req.input {
        Value::String(s) => msgs.push(ChatMessage {
            role: "user".to_string(),
            content: Value::String(s),
            name: None,
            tool_call_id: None,
            tool_calls: None,
        }),
        Value::Array(arr) => {
            for item in arr {
                let item_type = item.get("type").and_then(|v| v.as_str()).unwrap_or("");
                if item_type == "function_call_output" {
                    let call_id = item.get("call_id").and_then(|v| v.as_str()).map(|s| s.to_string());
                    let out_str = match item.get("output") {
                        Some(Value::String(s)) => s.clone(),
                        Some(other) => other.to_string(),
                        None => String::new(),
                    };
                    msgs.push(ChatMessage {
                        role: "tool".to_string(),
                        content: Value::String(out_str),
                        name: None,
                        tool_call_id: call_id,
                        tool_calls: None,
                    });
                } else if item_type == "function_call" {
                    let cid = item.get("call_id").and_then(|v| v.as_str()).unwrap_or("call_nz");
                    let name = item.get("name").and_then(|v| v.as_str()).unwrap_or("");
                    let args = match item.get("arguments") {
                        Some(Value::String(s)) => s.clone(),
                        Some(other) => other.to_string(),
                        None => "{}".to_string(),
                    };
                    let tc_arr = json!([{
                        "id": cid,
                        "type": "function",
                        "function": {"name": name, "arguments": args}
                    }]);
                    msgs.push(ChatMessage {
                        role: "assistant".to_string(),
                        content: Value::String(String::new()),
                        name: None,
                        tool_call_id: None,
                        tool_calls: Some(tc_arr),
                    });
                } else {
                    let role = item.get("role").and_then(|v| v.as_str()).unwrap_or("user").to_string();
                    let content = item.get("content").cloned().unwrap_or(Value::String(String::new()));
                    let tool_call_id = item.get("tool_call_id").and_then(|v| v.as_str()).map(|s| s.to_string());
                    let tool_calls = item.get("tool_calls").cloned();
                    msgs.push(ChatMessage { role, content, name: None, tool_call_id, tool_calls });
                }
            }
        }
        other => msgs.push(ChatMessage {
            role: "user".to_string(),
            content: Value::String(other.to_string()),
            name: None,
            tool_call_id: None,
            tool_calls: None,
        }),
    }

    let effort_val = req.reasoning.as_ref().and_then(|r| r.get("effort"));
    let effort = effort_val.and_then(|v| v.as_str());
    let explicit_thinking = effort.map(|e| {
        let t = e.trim();
        !t.is_empty()
            && !t.eq_ignore_ascii_case("none")
            && !t.eq_ignore_ascii_case("off")
            && !t.eq_ignore_ascii_case("disabled")
    });
    let enable_thinking = resolve_default_thinking(explicit_thinking, req.max_output_tokens);
    let effort_budget = map_reasoning_effort_budget(effort_val);
    let prepared_images = match prepare_request_images(&st, collect_message_images(&msgs), false).await {
        Ok(v) => v,
        Err(resp) => return resp,
    };

    let (prompt_tokens, shared_prefix_len, images) = match format_deepseek_chat_tokens_with_effort(
        &st.tokenizer, st.bos_id, st.eos_id, st.image_token_id,
        &msgs, &prepared_images, normalized_tools.as_ref(), req.tool_choice.as_ref(),
        synth_response_format.as_ref(), enable_thinking, effort_budget,
    ) {
        Ok(v) => v,
        Err(e) => return api_err(StatusCode::BAD_REQUEST, "invalid_request_error", e.to_string(), false),
    };
    let avail = match naizi_guard::validate_prompt_budget(prompt_tokens.len(), st.max_ctx) {
        Ok(a) => a,
        Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({"error": {"message": e.to_string(), "type": "invalid_request_error", "code": "context_length_exceeded"}}))).into_response(),
    };

    let default_max_toks = if enable_thinking && default_thinking_enabled() {
        default_thinking_min_max_tokens()
    } else {
        1024
    };
    let max_tokens = match naizi_guard::validate_max_tokens_bounds(req.max_output_tokens, default_max_toks, avail) {
        Ok(v) => v,
        Err(e) => {
            return (StatusCode::BAD_REQUEST, Json(json!({
                "error": {
                    "message": e.to_string(),
                    "type": "invalid_request_error",
                    "param": "max_output_tokens"
                }
            }))).into_response();
        }
    };
    let reserve_profile = infer_reserve_profile(&msgs);
    let max_thinking_tokens = resolve_thinking_budget_for_profile(
        enable_thinking,
        max_tokens,
        None,
        effort,
        reserve_profile,
    );
    let lora_scale_q8 = resolve_lora_scale_q8(&model, req.lora_scale);
    let user_salt = req.cache_salt.or(req.prompt_cache_key);
    let eff_cache_salt = merge_lora_cache_salt(user_salt, st.lora_epoch.load(Ordering::Relaxed), lora_scale_q8);
    let params = GenParams {
        max_tokens,
        max_thinking_tokens,
        temperature: samp.temperature,
        top_p: samp.top_p,
        top_k: samp.top_k,
        repetition_penalty: samp.repetition_penalty,
        stop: Vec::new(),
        seed: 0,
        explicit_seed: false,
        start_in_thinking: enable_thinking,
        json_mode: validated_json_mode,
        json_schema: compiled_resp_schema,
        logprobs: false,
        top_logprobs: 0,
        ignore_eos: false,
        prompt_echo_logprobs: false,
        lora_scale_q8,
    };

    // Accept `include: ["reasoning.encrypted_content"]` sent by OpenAI Responses-API clients (e.g. Pi/Codex).
    if let Some(inc) = req.include.as_ref() {
        if let Some(arr) = inc.as_array() {
            for item in arr {
                if let Some(s) = item.as_str() {
                    if s != "reasoning.encrypted_content" {
                        return api_err(
                            StatusCode::BAD_REQUEST,
                            "invalid_request_error",
                            format!("Unsupported responses include item `{}`", s),
                            false,
                        );
                    }
                }
            }
        }
    }
    let (tx, mut rx) = mpsc::unbounded_channel();
    let p_tok_cnt = prompt_tokens.len() as u64;
    let prediction_tokens = extract_prediction_tokens(&st.tokenizer, req.prediction.as_ref());
    if st.req_tx.send(PendingRequest { prompt_tokens, prediction_tokens, shared_prefix_len, cache_salt: eff_cache_salt, images, params, tx }).is_err() {
        return (StatusCode::SERVICE_UNAVAILABLE, Json(json!({"error": {"message": "Engine unavailable"}}))).into_response();
    }
    drop(_tok_guard);
    st.prompt_tokens_total.fetch_add(p_tok_cnt, Ordering::Relaxed);
    let resp_id = format!("resp_nz_{}", st.req_counter.fetch_add(1, Ordering::Relaxed));
    let created_at = now_unix();
    let tools_disabled = req
        .tool_choice
        .as_ref()
        .and_then(|v| v.as_str())
        .map(|s| s.eq_ignore_ascii_case("none"))
        .unwrap_or(false);
    let has_tools = normalized_tools.is_some() && !tools_disabled;
    let tool_hints = extract_tool_schema_hints(if has_tools { normalized_tools.as_ref() } else { None });
    let st_resp = Arc::clone(&st);

    if req.stream.unwrap_or(false) {
        let (sse_tx, sse_rx) = mpsc::unbounded_channel::<Result<Event, Infallible>>();
        tokio::spawn(async move {
            let mut parser = StreamToolParser::with_hints(has_tools, tool_hints);
            let mut dsml_sup = StreamDsmlSuppressor::new();
            let mut r_sup = StreamDsmlSuppressor::new();
            let mut full_text = String::new();
            let mut full_reason = String::new();
            let mut r_toks = 0usize;
            let mut last_was_reasoning = false;
            let mut tool_calls_emitted: Vec<ParsedToolCall> = Vec::new();
            let init_ev = json!({"type": "response.created", "response": {"id": resp_id, "object": "response", "created_at": created_at, "status": "in_progress", "model": model}});
            let _ = sse_tx.send(Ok(Event::default().event("response.created").data(init_ev.to_string())));
            loop {
                let ev = tokio::select! {
                    _ = sse_tx.closed() => break,
                    maybe_ev = rx.recv() => match maybe_ev {
                        Some(ev) => ev,
                        None => break,
                    }
                };
                match ev {
                    TokenEvent::Token { text_delta, is_reasoning, .. } => {
                        if is_reasoning {
                            last_was_reasoning = true;
                            r_toks += 1;
                            let r_clean = if has_tools { parser.push_reasoning(&text_delta) } else { r_sup.push(&text_delta) };
                            if !r_clean.is_empty() {
                                full_reason.push_str(&r_clean);
                                let d = json!({"type": "response.reasoning_summary_text.delta", "delta": r_clean});
                                if sse_tx.send(Ok(Event::default().event("response.reasoning_summary_text.delta").data(d.to_string()))).is_err() {
                                    break;
                                }
                            }
                        } else {
                            if last_was_reasoning {
                                last_was_reasoning = false;
                                let r_tail = if has_tools { parser.flush_reasoning_boundary() } else { r_sup.finish() };
                                if !r_tail.is_empty() {
                                    full_reason.push_str(&r_tail);
                                    let d = json!({"type": "response.reasoning_summary_text.delta", "delta": r_tail});
                                    if sse_tx.send(Ok(Event::default().event("response.reasoning_summary_text.delta").data(d.to_string()))).is_err() {
                                        break;
                                    }
                                }
                            }
                            if has_tools {
                                let (vis, calls) = parser.push_text(&text_delta);
                                if let Some(_err_msg) = parser.take_parse_error() {
                                    st_resp.tool_parse_errors.fetch_add(1, Ordering::Relaxed);
                                }
                                if !vis.is_empty() {
                                    full_text.push_str(&vis);
                                    let d = json!({"type": "response.output_text.delta", "delta": vis});
                                    if sse_tx.send(Ok(Event::default().event("response.output_text.delta").data(d.to_string()))).is_err() {
                                        break;
                                    }
                                }
                                tool_calls_emitted.extend(calls);
                            } else {
                                let vis = dsml_sup.push(&text_delta);
                                if !vis.is_empty() {
                                    full_text.push_str(&vis);
                                    let d = json!({"type": "response.output_text.delta", "delta": vis});
                                    if sse_tx.send(Ok(Event::default().event("response.output_text.delta").data(d.to_string()))).is_err() {
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    TokenEvent::PromptLogprobs { .. } => {}
                    TokenEvent::Done { finish_reason, prompt_tokens, completion_tokens, cached_tokens } => {
                        if has_tools {
                            if last_was_reasoning {
                                let r_tail = parser.flush_reasoning_boundary();
                                if !r_tail.is_empty() {
                                    full_reason.push_str(&r_tail);
                                    let d = json!({"type": "response.reasoning_summary_text.delta", "delta": r_tail});
                                    let _ = sse_tx.send(Ok(Event::default().event("response.reasoning_summary_text.delta").data(d.to_string())));
                                }
                            }
                            let (tail_txt, tail_calls, tail_err) = parser.finish_with_mode(finish_reason == "length");
                            if tail_err.is_some() {
                                st_resp.tool_parse_errors.fetch_add(1, Ordering::Relaxed);
                            }
                            if !tail_txt.is_empty() {
                                full_text.push_str(&tail_txt);
                                let d = json!({"type": "response.output_text.delta", "delta": tail_txt});
                                let _ = sse_tx.send(Ok(Event::default().event("response.output_text.delta").data(d.to_string())));
                            }
                            tool_calls_emitted.extend(tail_calls);
                        } else {
                            let r_tail = r_sup.finish();
                            if !r_tail.is_empty() {
                                full_reason.push_str(&r_tail);
                                let d = json!({"type": "response.reasoning_summary_text.delta", "delta": r_tail});
                                let _ = sse_tx.send(Ok(Event::default().event("response.reasoning_summary_text.delta").data(d.to_string())));
                            }
                            let tail_txt = dsml_sup.finish();
                            if !tail_txt.is_empty() {
                                full_text.push_str(&tail_txt);
                                let d = json!({"type": "response.output_text.delta", "delta": tail_txt});
                                let _ = sse_tx.send(Ok(Event::default().event("response.output_text.delta").data(d.to_string())));
                            }
                        }
                        let resp_status = if finish_reason == "length" { "incomplete" } else { "completed" };
                        let mut out_items = Vec::new();
                        if !full_reason.is_empty() {
                            out_items.push(json!({"type": "reasoning", "summary": [{"type": "summary_text", "text": full_reason}]}));
                        }
                        for tc in &tool_calls_emitted {
                            out_items.push(json!({"type": "function_call", "call_id": tc.id, "name": tc.name, "arguments": tc.arguments}));
                        }
                        if !full_text.is_empty() || tool_calls_emitted.is_empty() {
                            out_items.push(json!({"type": "message", "role": "assistant", "status": resp_status, "content": [{"type": "output_text", "text": full_text}]}));
                        }
                        let comp = json!({
                            "type": "response.completed",
                            "response": {
                                "id": resp_id, "object": "response", "created_at": created_at,
                                "status": resp_status, "model": model, "output": out_items, "output_text": full_text,
                                "usage": {
                                    "input_tokens": prompt_tokens, "output_tokens": completion_tokens,
                                    "total_tokens": prompt_tokens + completion_tokens,
                                    "input_tokens_details": {"cached_tokens": cached_tokens},
                                    "output_tokens_details": {"reasoning_tokens": r_toks}
                                }
                            }
                        });
                        let _ = sse_tx.send(Ok(Event::default().event("response.completed").data(comp.to_string())));
                        break;
                    }
                }
            }
        });
        return sse_no_buffer_response(
            Sse::new(UnboundedReceiverStream::new(sse_rx))
                .keep_alive(KeepAlive::new().interval(std::time::Duration::from_secs(5)))
                .into_response(),
        );
    }

    let mut content = String::new();
    let mut reasoning = String::new();
    let mut p_toks = 0usize;
    let mut c_toks = 0usize;
    let mut r_toks = 0usize;
    let mut cached_toks = 0usize;
    let mut finish_reason = "stop".to_string();
    while let Some(ev) = rx.recv().await {
        match ev {
            TokenEvent::Token { text_delta, is_reasoning, .. } => {
                if is_reasoning { r_toks += 1; reasoning.push_str(&text_delta); } else { content.push_str(&text_delta); }
            }
            TokenEvent::PromptLogprobs { .. } => {}
            TokenEvent::Done { finish_reason: fr, prompt_tokens, completion_tokens, cached_tokens } => {
                finish_reason = fr;
                p_toks = prompt_tokens;
                c_toks = completion_tokens;
                cached_toks = cached_tokens;
                break;
            }
        }
    }
    let mut fn_call_items: Vec<Value> = Vec::new();
    let content = if has_tools {
        match parse_tool_calls_checked(&content, &tool_hints, finish_reason == "length") {
            Ok((clean, Some(Value::Array(arr)))) => {
                for tc in arr {
                    let cid = tc.get("id").and_then(|v| v.as_str()).unwrap_or("call_nz").to_string();
                    let name = tc.get("function").and_then(|f| f.get("name")).and_then(|v| v.as_str()).unwrap_or("").to_string();
                    let args = tc.get("function").and_then(|f| f.get("arguments")).and_then(|v| v.as_str()).unwrap_or("{}").to_string();
                    fn_call_items.push(json!({"type": "function_call", "call_id": cid, "name": name, "arguments": args}));
                }
                clean
            }
            Ok((clean, _)) => clean,
            Err(_) => {
                st.tool_parse_errors.fetch_add(1, Ordering::Relaxed);
                strip_suppressed_dsml(&content)
            }
        }
    } else {
        strip_suppressed_dsml(&content)
    };
    if !reasoning.is_empty() {
        reasoning = strip_suppressed_dsml(&strip_reasoning_tool_markup(&reasoning));
    }
    let resp_status = if finish_reason == "length" { "incomplete" } else { "completed" };
    let mut out_items = Vec::new();
    if !reasoning.is_empty() {
        out_items.push(json!({"type": "reasoning", "summary": [{"type": "summary_text", "text": reasoning}]}));
    }
    out_items.extend(fn_call_items.iter().cloned());
    if !content.is_empty() || fn_call_items.is_empty() {
        out_items.push(json!({
            "type": "message",
            "role": "assistant",
            "status": resp_status,
            "content": [{"type": "output_text", "text": content}]
        }));
    }
    Json(json!({
        "id": resp_id,
        "object": "response",
        "created_at": created_at,
        "status": resp_status,
        "model": model,
        "output": out_items,
        "output_text": content,
        "usage": {
            "input_tokens": p_toks,
            "output_tokens": c_toks,
            "total_tokens": p_toks + c_toks,
            "input_tokens_details": {"cached_tokens": cached_toks},
            "output_tokens_details": {"reasoning_tokens": r_toks}
        }
    }))
    .into_response()
}

/// Anthropic SDK Official Token Counting Endpoint (`POST /v1/messages/count_tokens`).
pub(crate) async fn anthropic_count_tokens_handler(
    State(st): State<Arc<AppState>>,
    Json(req): Json<AnthropicCountTokensReq>,
) -> Response {
    if resolve_valid_model(req.model.as_deref(), &st.cfg.model_name).is_none() {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({"type": "error", "error": {"type": "not_found_error", "message": format!("Unknown model '{}'", req.model.as_deref().unwrap_or(""))}})),
        )
            .into_response();
    }
    let mut messages = Vec::with_capacity(req.messages.len() + 1);
    if let Some(sys) = req.system {
        messages.push(ChatMessage {
            role: "system".to_string(),
            content: sys,
            name: None,
            tool_call_id: None,
            tool_calls: None,
        });
    }
    messages.extend(req.messages);
    let prepared_images = match prepare_request_images(&st, collect_message_images(&messages), true).await {
        Ok(v) => v,
        Err(resp) => return resp,
    };
    let (prompt_tokens, _, _) = match format_deepseek_chat_tokens(
        &st.tokenizer,
        st.bos_id,
        st.eos_id,
        st.image_token_id,
        &messages,
        &prepared_images,
        req.tools.as_ref(),
        None,
        None,
        false,
    ) {
        Ok(v) => v,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"type": "error", "error": {"type": "invalid_request_error", "message": e.to_string()}})),
            )
                .into_response();
        }
    };
    Json(json!({ "input_tokens": prompt_tokens.len() })).into_response()
}

/// Session & 3-Tier KV Cache State Telemetry Endpoint (`GET /v1/state/stats`).
pub(crate) async fn state_stats_handler(State(st): State<Arc<AppState>>) -> impl IntoResponse {
    let kv_store = if let Some(ref kt) = st.kv_telemetry {
        json!({
            "enabled": true,
            "l2_local_entries": kt.l2_local_entries.load(Ordering::Relaxed),
            "l2_rdma_entries": kt.l2_rdma_entries.load(Ordering::Relaxed),
            "l3_nvme_entries": kt.l3_nvme_entries.load(Ordering::Relaxed),
            "l2_local_hits": kt.l2_local_hits.load(Ordering::Relaxed),
            "l2_rdma_hits": kt.l2_rdma_hits.load(Ordering::Relaxed),
            "l3_nvme_hits": kt.l3_nvme_hits.load(Ordering::Relaxed),
            "l2_saves": kt.l2_saves.load(Ordering::Relaxed),
            "l3_demotions": kt.l3_demotions.load(Ordering::Relaxed),
        })
    } else {
        json!({ "enabled": false })
    };
    Json(json!({
        "max_slots": st.max_slots,
        "max_ctx": st.max_ctx,
        "active_requests": st.active_count.load(Ordering::Relaxed),
        "waiting_requests": st.waiting_count.load(Ordering::Relaxed),
        "l0_kv_pool_used_pages": st.kv_pool_used_pages.load(Ordering::Relaxed),
        "l0_kv_pool_total_pages": st.kv_pool_total_pages,
        "cow_fork_hits": st.cow_fork_hits.load(Ordering::Relaxed),
        "cow_pages_shared": st.cow_pages_shared.load(Ordering::Relaxed),
        "prefix_cache_hits": st.prefix_cache_hits.load(Ordering::Relaxed),
        "prefix_tokens_saved": st.prefix_tokens_saved.load(Ordering::Relaxed),
        "kv_store": kv_store,
    }))
}
