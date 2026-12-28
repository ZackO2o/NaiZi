//! NaiZi Guard — Thinking-Loop & Fuzzy-Spiral Detection, GB10 UMA/Thermal Guards, and Input Validators.

pub mod input;
pub mod json_grammar;
pub mod schema;
pub mod system;
pub mod thinking;

pub use input::{
    check_oom_floor_admission, is_uncensored_model, max_output_tokens_limit,
    neutralize_injected_control_tokens, oom_floor_mib, resolve_valid_model,
    validate_max_tokens_bounds, validate_prompt_budget, validate_sampling_bounds,
    ValidatedSampling, MODEL_OFFICIAL_ID, MODEL_UNCENSORED_ID,
};
pub use json_grammar::{response_format_json_mode, CompiledSchema, JsonGrammarState};
pub use schema::{
    validate_response_format_strict, validate_responses_text_format,
    validate_strict_json_schema, validate_tools_array_strict, SchemaValidationError,
};
pub use system::{
    clamp_gb10_min_free_kbytes, read_thermal_zone_c, read_uma_mem_available_mib,
    should_clamp_min_free_kbytes, uma_guard_min_mib,
};
pub use thinking::{
    classify_answer_reserve_profile, has_fuzzy_thinking_spiral, has_repetition_loop,
    has_word_trigram_soft_loop, resolve_thinking_budget, resolve_thinking_budget_for_profile,
    should_break_repetition_loop, AnswerReserveProfile, ThinkingGuard, ThinkingGuardConfig,
};
