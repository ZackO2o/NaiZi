//! Strict OpenAI / Anthropic / Responses request boundary validators.

use anyhow::{bail, Result};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ValidatedSampling {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub repetition_penalty: f32,
}

pub const MODEL_OFFICIAL_ID: &str = "DeepSeek-V4.1-Flash-1214-0104";
pub const MODEL_UNCENSORED_ID: &str = "DeepSeek-V4.1-Flash-1214-DGX0104-Uncensored";

/// Returns `true` when the requested model ID selects the LoRA Uncensored model variant.
pub fn is_uncensored_model(model: &str) -> bool {
    let t = model.trim();
    t.eq_ignore_ascii_case(MODEL_UNCENSORED_ID)
}

/// Validate requested model name against configured model + canonical NaiZi dual-model IDs.
/// Returns `None` for unknown model IDs (handlers return HTTP 404).
pub fn resolve_valid_model(requested: Option<&str>, configured: &str) -> Option<String> {
    match requested {
        None => Some(configured.to_string()),
        Some(m) => {
            let trimmed = m.trim();
            if trimmed.is_empty()
                || trimmed.eq_ignore_ascii_case(configured)
                || trimmed.eq_ignore_ascii_case(MODEL_OFFICIAL_ID)
                || trimmed.eq_ignore_ascii_case(MODEL_UNCENSORED_ID)
                || trimmed.eq_ignore_ascii_case("deepseek-flash")
                || trimmed.eq_ignore_ascii_case("deepseek-v4.1-flash")
                || trimmed.eq_ignore_ascii_case("deepseek-v4.1-flash-1214")
                || trimmed.eq_ignore_ascii_case("deepseek-v4.1-flash-1214-tp4")
                || trimmed.eq_ignore_ascii_case("deepseek-v4.1-flash-1214-tp2")
                || trimmed.eq_ignore_ascii_case("naizi")
            {
                Some(if trimmed.is_empty() {
                    configured.to_string()
                } else {
                    trimmed.to_string()
                })
            } else {
                None
            }
        }
    }
}

/// Strict finite + range validation for sampling parameters (rejects NaN/Inf/negative values).
pub fn validate_sampling_bounds(
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<usize>,
    repetition_penalty: Option<f32>,
) -> Result<ValidatedSampling> {
    let temp = temperature.unwrap_or(0.0);
    if !temp.is_finite() || !(0.0..=2.0).contains(&temp) {
        bail!("temperature must be finite and in [0.0, 2.0], got {}", temp);
    }
    let tp = top_p.unwrap_or(0.95);
    if !tp.is_finite() || !(0.01..=1.0).contains(&tp) {
        bail!("top_p must be finite and in [0.01, 1.0], got {}", tp);
    }
    let tk = top_k.unwrap_or(64);
    if tk == 0 || tk > 256 {
        bail!("top_k must be in [1, 256], got {}", tk);
    }
    let rp = repetition_penalty.unwrap_or(1.0);
    if !rp.is_finite() || !(1.0..=2.0).contains(&rp) {
        bail!("repetition_penalty must be finite and in [1.0, 2.0], got {}", rp);
    }
    Ok(ValidatedSampling {
        temperature: temp,
        top_p: tp,
        top_k: tk.min(64),
        repetition_penalty: rp,
    })
}

/// Validate prompt token length fits within `max_ctx` with >= 8 tokens reserve.
pub fn validate_prompt_budget(prompt_len: usize, max_ctx: usize) -> Result<usize> {
    if prompt_len == 0 {
        bail!("Prompt cannot be empty");
    }
    if prompt_len >= max_ctx.saturating_sub(8) {
        bail!(
            "Prompt length {} exceeds max context window {}",
            prompt_len,
            max_ctx
        );
    }
    Ok(max_ctx.saturating_sub(prompt_len).max(1))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_validation_accepts_aliases_and_rejects_unknown() {
        assert_eq!(
            resolve_valid_model(None, "DeepSeek-V4.1-Flash-1214").as_deref(),
            Some("DeepSeek-V4.1-Flash-1214")
        );
        assert!(resolve_valid_model(Some("deepseek-v4.1-flash"), "M").is_some());
        assert!(resolve_valid_model(Some("DeepSeek-V4.1-Flash-1214-TP2"), "M").is_some());
        assert!(resolve_valid_model(Some("totally-unknown-model-xyz"), "M").is_none());
    }

    #[test]
    fn sampling_validator_rejects_nan_inf_and_out_of_range() {
        assert!(validate_sampling_bounds(Some(0.7), Some(0.9), Some(40), Some(1.1)).is_ok());
        assert!(validate_sampling_bounds(Some(f32::NAN), None, None, None).is_err());
        assert!(validate_sampling_bounds(Some(-0.1), None, None, None).is_err());
        assert!(validate_sampling_bounds(Some(2.5), None, None, None).is_err());
        assert!(validate_sampling_bounds(None, Some(0.0), None, None).is_err());
        assert!(validate_sampling_bounds(None, None, Some(0), None).is_err());
        assert!(validate_sampling_bounds(None, None, None, Some(0.5)).is_err());
    }

    #[test]
    fn prompt_budget_enforces_context_ceiling() {
        assert_eq!(validate_prompt_budget(1000, 1048576).unwrap(), 1047576);
        assert!(validate_prompt_budget(0, 1048576).is_err());
        assert!(validate_prompt_budget(1048570, 1048576).is_err());
    }
}
