//! NaiZi Guard — Thinking-Loop & Fuzzy-Spiral Detection, GB10 UMA/Thermal Guards, and Input Validators.

pub mod input;
pub mod json_grammar;
pub mod system;
pub mod thinking;

pub use input::{
    is_uncensored_model, resolve_valid_model, validate_prompt_budget, validate_sampling_bounds,
    ValidatedSampling, MODEL_OFFICIAL_ID, MODEL_UNCENSORED_ID,
};
pub use json_grammar::{response_format_json_mode, JsonGrammarState};
pub use system::{
    clamp_gb10_min_free_kbytes, read_thermal_zone_c, read_uma_mem_available_mib,
    should_clamp_min_free_kbytes, uma_guard_min_mib,
};
pub use thinking::{
    has_fuzzy_thinking_spiral, has_repetition_loop, resolve_thinking_budget, ThinkingGuard,
    ThinkingGuardConfig,
};
