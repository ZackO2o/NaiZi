//! Shared HTTP API request/response types, scheduler message events, and token ID constants.

use serde::Deserialize;
use serde_json::Value;
use tokio::sync::mpsc;

pub(crate) const TOK_SYSTEM: i32 = 128799;
pub(crate) const TOK_USER: i32 = 128803;
pub(crate) const TOK_ASSISTANT: i32 = 128804;
pub(crate) const TOK_EOT: i32 = 128805;
pub(crate) const TOK_THINK_START: i32 = 128821;
pub(crate) const TOK_THINK_END: i32 = 128822;

#[derive(Clone)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub model_name: String,
    pub enable_dspark: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct TokenLogprob {
    pub(crate) logprob: f32,
    pub(crate) top_logprobs: Vec<(i32, f32)>,
}

#[derive(Debug, Clone)]
pub(crate) struct GenParams {
    pub(crate) max_tokens: usize,
    pub(crate) max_thinking_tokens: usize,
    pub(crate) temperature: f32,
    pub(crate) top_p: f32,
    pub(crate) top_k: usize,
    pub(crate) repetition_penalty: f32,
    pub(crate) stop: Vec<String>,
    pub(crate) seed: u64,
    pub(crate) explicit_seed: bool,
    pub(crate) start_in_thinking: bool,
    pub(crate) json_mode: Option<bool>,
    pub(crate) json_schema: Option<std::sync::Arc<naizi_guard::CompiledSchema>>,
    pub(crate) logprobs: bool,
    pub(crate) top_logprobs: usize,
    pub(crate) ignore_eos: bool,
    pub(crate) prompt_echo_logprobs: bool,
    pub(crate) lora_scale_q8: u8,
}

impl GenParams {
    pub(crate) fn build_json_grammar(&self) -> Option<naizi_guard::JsonGrammarState> {
        if let Some(ref schema) = self.json_schema {
            Some(naizi_guard::JsonGrammarState::from_schema(std::sync::Arc::clone(schema)))
        } else {
            self.json_mode.map(naizi_guard::JsonGrammarState::new)
        }
    }
}

pub(crate) enum LoraCmd {
    List(tokio::sync::oneshot::Sender<Value>),
    Load(String, tokio::sync::oneshot::Sender<std::result::Result<Value, String>>),
    Unload(tokio::sync::oneshot::Sender<std::result::Result<Value, String>>),
}

#[derive(Debug, Deserialize)]
pub(crate) struct LoraLoadReq {
    pub(crate) path: String,
}

fn default_uncensored_lora_scale_q8() -> u8 {
    static SCALE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *SCALE.get_or_init(|| {
        std::env::var("NAIZI_UNCENSORED_SCALE_Q8")
            .ok()
            .and_then(|s| s.trim().parse::<u16>().ok())
            .map(|v| v.clamp(1, 255) as u8)
            .unwrap_or(100)
    })
}

#[inline]
pub(crate) fn resolve_lora_scale_q8(model: &str, explicit: Option<f32>) -> u8 {
    if let Some(s) = explicit {
        if !s.is_finite() || s <= 0.0 {
            return 0;
        }
        return (s * 100.0).round().clamp(0.0, 255.0) as u8;
    }
    if naizi_guard::is_uncensored_model(model) {
        default_uncensored_lora_scale_q8()
    } else {
        0
    }
}

#[inline]
pub(crate) fn merge_lora_cache_salt(base: Option<String>, epoch: u64, scale_q8: u8) -> Option<String> {
    if scale_q8 == 0 {
        return base;
    }
    match base {
        Some(b) if !b.is_empty() => Some(format!("{}|lora:{}:{}", b, epoch, scale_q8)),
        _ => Some(format!("lora:{}:{}", epoch, scale_q8)),
    }
}

pub(crate) enum TokenEvent {
    Token {
        _token_id: i32,
        text_delta: String,
        is_reasoning: bool,
        logprob: Option<TokenLogprob>,
    },
    PromptLogprobs {
        token_logprobs: Vec<Option<f32>>,
    },
    Done {
        finish_reason: String,
        prompt_tokens: usize,
        completion_tokens: usize,
        cached_tokens: usize,
    },
}

pub(crate) struct PendingRequest {
    pub(crate) prompt_tokens: Vec<i32>,
    pub(crate) prediction_tokens: Vec<i32>,
    pub(crate) shared_prefix_len: Option<usize>,
    pub(crate) cache_salt: Option<String>,
    pub(crate) images: Vec<(usize, naizi_vision::PreparedImage)>,
    pub(crate) params: GenParams,
    pub(crate) tx: mpsc::UnboundedSender<TokenEvent>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct ChatMessage {
    pub(crate) role: String,
    #[serde(default)]
    pub(crate) content: Value,
    #[serde(default)]
    pub(crate) name: Option<String>,
    #[serde(default)]
    pub(crate) tool_call_id: Option<String>,
    #[serde(default)]
    pub(crate) tool_calls: Option<Value>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct ChatCompletionReq {
    #[serde(default)]
    pub(crate) model: Option<String>,
    pub(crate) messages: Vec<ChatMessage>,
    #[serde(default)]
    pub(crate) max_tokens: Option<usize>,
    #[serde(default)]
    pub(crate) max_completion_tokens: Option<usize>,
    #[serde(default)]
    pub(crate) temperature: Option<f32>,
    #[serde(default)]
    pub(crate) top_p: Option<f32>,
    #[serde(default)]
    pub(crate) top_k: Option<usize>,
    #[serde(default)]
    pub(crate) stream: Option<bool>,
    #[serde(default)]
    pub(crate) stop: Option<Value>,
    #[serde(default)]
    pub(crate) seed: Option<u64>,
    #[serde(default)]
    pub(crate) tools: Option<Value>,
    #[serde(default)]
    pub(crate) tool_choice: Option<Value>,
    #[serde(default)]
    pub(crate) response_format: Option<Value>,
    #[serde(default)]
    pub(crate) chat_template_kwargs: Option<Value>,
    #[serde(default)]
    pub(crate) thinking: Option<Value>,
    #[serde(default)]
    pub(crate) enable_thinking: Option<bool>,
    #[serde(default)]
    pub(crate) max_thinking_tokens: Option<usize>,
    #[serde(default)]
    pub(crate) thinking_budget: Option<usize>,
    #[serde(default)]
    pub(crate) reasoning_effort: Option<Value>,
    #[serde(default)]
    pub(crate) repetition_penalty: Option<f32>,
    #[serde(default)]
    pub(crate) logprobs: Option<bool>,
    #[serde(default)]
    pub(crate) top_logprobs: Option<usize>,
    #[serde(default)]
    pub(crate) cache_salt: Option<String>,
    #[serde(default)]
    pub(crate) prompt_cache_key: Option<String>,
    #[serde(default)]
    pub(crate) prediction: Option<Value>,
    #[serde(default)]
    pub(crate) lora_scale: Option<f32>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct TokenizeReq {
    #[serde(default)]
    pub(crate) model: Option<String>,
    pub(crate) prompt: String,
    #[serde(default)]
    pub(crate) add_special_tokens: Option<bool>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct RawCompletionReq {
    #[serde(default)]
    pub(crate) model: Option<String>,
    pub(crate) prompt: Value,
    #[serde(default)]
    pub(crate) max_tokens: Option<usize>,
    #[serde(default)]
    pub(crate) temperature: Option<f32>,
    #[serde(default)]
    pub(crate) top_p: Option<f32>,
    #[serde(default)]
    pub(crate) top_k: Option<usize>,
    #[serde(default)]
    pub(crate) stream: Option<bool>,
    #[serde(default)]
    pub(crate) stop: Option<Value>,
    #[serde(default)]
    pub(crate) seed: Option<u64>,
    #[serde(default)]
    pub(crate) add_special_tokens: Option<bool>,
    #[serde(default)]
    pub(crate) ignore_eos: Option<bool>,
    #[serde(default)]
    pub(crate) echo: Option<bool>,
    #[serde(default)]
    pub(crate) logprobs: Option<Value>,
    #[serde(default)]
    pub(crate) cache_salt: Option<String>,
    #[serde(default)]
    pub(crate) prompt_cache_key: Option<String>,
    #[serde(default)]
    pub(crate) prediction: Option<Value>,
    #[serde(default)]
    pub(crate) lora_scale: Option<f32>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct AnthropicReq {
    #[serde(default)]
    pub(crate) model: Option<String>,
    #[serde(default)]
    pub(crate) system: Option<Value>,
    pub(crate) messages: Vec<ChatMessage>,
    #[serde(default)]
    pub(crate) max_tokens: Option<usize>,
    #[serde(default)]
    pub(crate) temperature: Option<f32>,
    #[serde(default)]
    pub(crate) top_p: Option<f32>,
    #[serde(default)]
    pub(crate) top_k: Option<usize>,
    #[serde(default)]
    pub(crate) stream: Option<bool>,
    #[serde(default)]
    pub(crate) stop_sequences: Option<Vec<String>>,
    #[serde(default)]
    pub(crate) thinking: Option<Value>,
    #[serde(default)]
    pub(crate) tools: Option<Value>,
    #[serde(default)]
    pub(crate) tool_choice: Option<Value>,
    #[serde(default)]
    pub(crate) cache_salt: Option<String>,
    #[serde(default)]
    pub(crate) prompt_cache_key: Option<String>,
    #[serde(default)]
    pub(crate) prediction: Option<Value>,
    #[serde(default)]
    pub(crate) lora_scale: Option<f32>,
}

#[derive(Debug, Deserialize)]
pub(crate) struct AnthropicCountTokensReq {
    #[serde(default)]
    pub(crate) model: Option<String>,
    #[serde(default)]
    pub(crate) system: Option<Value>,
    pub(crate) messages: Vec<ChatMessage>,
    #[serde(default)]
    pub(crate) tools: Option<Value>,
}

pub(crate) fn parse_stop(v: Option<&Value>) -> Vec<String> {
    match v {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(arr)) => arr.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect(),
        _ => Vec::new(),
    }
}

#[derive(Debug, Deserialize)]
pub(crate) struct ResponsesReq {
    #[serde(default)]
    pub(crate) model: Option<String>,
    pub(crate) input: Value,
    #[serde(default)]
    pub(crate) instructions: Option<String>,
    #[serde(default)]
    pub(crate) max_output_tokens: Option<usize>,
    #[serde(default)]
    pub(crate) temperature: Option<f32>,
    #[serde(default)]
    pub(crate) top_p: Option<f32>,
    #[serde(default)]
    pub(crate) stream: Option<bool>,
    #[serde(default)]
    pub(crate) tools: Option<Value>,
    #[serde(default)]
    pub(crate) tool_choice: Option<Value>,
    #[serde(default)]
    pub(crate) reasoning: Option<Value>,
    #[serde(default)]
    pub(crate) include: Option<Value>,
    #[serde(default)]
    pub(crate) text: Option<Value>,
    #[serde(default)]
    pub(crate) cache_salt: Option<String>,
    #[serde(default)]
    pub(crate) prompt_cache_key: Option<String>,
    #[serde(default)]
    pub(crate) prediction: Option<Value>,
    #[serde(default)]
    pub(crate) lora_scale: Option<f32>,
}

#[derive(Deserialize)]
pub(crate) struct DetokenizeReq {
    #[serde(default)]
    pub(crate) tokens: Vec<i32>,
    #[serde(default)]
    pub(crate) skip_special_tokens: Option<bool>,
}

pub(crate) fn now_unix() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parse_stop_handles_string_array_and_null() {
        assert_eq!(parse_stop(Some(&json!("END"))), vec!["END"]);
        assert_eq!(parse_stop(Some(&json!(["A", "B", 123]))), vec!["A", "B"]);
        assert!(parse_stop(None).is_empty());
        assert!(parse_stop(Some(&json!(null))).is_empty());
    }

    #[test]
    fn responses_req_deserializes_openai_responses_payload() {
        let raw = r#"{"model":"DeepSeek-V4.1-Flash","input":"Hi","instructions":"Be terse","max_output_tokens":64,"temperature":0.2}"#;
        let req: ResponsesReq = serde_json::from_str(raw).unwrap();
        assert_eq!(req.model.as_deref(), Some("DeepSeek-V4.1-Flash"));
        assert_eq!(req.instructions.as_deref(), Some("Be terse"));
        assert_eq!(req.max_output_tokens, Some(64));
        assert!((req.temperature.unwrap() - 0.2).abs() < 1e-6);
    }

    #[test]
    fn chat_completion_req_defaults_optional_fields() {
        let raw = r#"{"messages":[{"role":"user","content":"Hello"}]}"#;
        let req: ChatCompletionReq = serde_json::from_str(raw).unwrap();
        assert_eq!(req.messages.len(), 1);
        assert!(req.model.is_none());
        assert!(req.stream.is_none());
        assert!(req.enable_thinking.is_none());
    }
}
