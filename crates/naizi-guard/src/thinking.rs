//! Thinking budget resolution, exact N-gram repetition loop breaker, and fuzzy 3-gram spiral detector.

use std::collections::HashSet;

#[derive(Clone, Copy, Debug)]
pub struct ThinkingGuardConfig {
    pub default_budget: usize,
    pub low_budget: usize,
    pub medium_budget: usize,
    pub high_budget: usize,
    pub answer_reserve_ratio_num: usize,
    pub answer_reserve_ratio_den: usize,
    pub min_answer_reserve: usize,
    pub spiral_window: usize,
    pub spiral_min_unique_trigrams: usize,
}

impl Default for ThinkingGuardConfig {
    fn default() -> Self {
        Self {
            // DeepSeek-V4.1-Flash natively obeys in-template `reasoning_effort` (50/75/100);
            // keep all default safety ceilings aligned at 12288 (bounded by max_tokens - reserve)
            // so long multi-step reasoning chains are never severed mid-sentence at 3500 tokens.
            default_budget: 12288,
            low_budget: 12288,
            medium_budget: 12288,
            high_budget: 12288,
            answer_reserve_ratio_num: 1,
            answer_reserve_ratio_den: 4,
            min_answer_reserve: 32,
            spiral_window: 256,
            spiral_min_unique_trigrams: 48, // <19% unique 3-grams over 256 tokens
        }
    }
}

/// Resolve safe thinking token budget, always reserving >=25% (min 32) of `max_tokens` for the final answer.
pub fn resolve_thinking_budget(
    enable_thinking: bool,
    max_tokens: usize,
    explicit: Option<usize>,
    reasoning_effort: Option<&str>,
) -> usize {
    ThinkingGuard::new(ThinkingGuardConfig::default()).resolve_budget(
        enable_thinking,
        max_tokens,
        explicit,
        reasoning_effort,
    )
}

pub struct ThinkingGuard {
    cfg: ThinkingGuardConfig,
}

impl ThinkingGuard {
    pub fn new(cfg: ThinkingGuardConfig) -> Self {
        Self { cfg }
    }

    pub fn resolve_budget(
        &self,
        enable_thinking: bool,
        max_tokens: usize,
        explicit: Option<usize>,
        reasoning_effort: Option<&str>,
    ) -> usize {
        if !enable_thinking || max_tokens == 0 {
            return 0;
        }
        let raw = if let Some(b) = explicit {
            b
        } else {
            match reasoning_effort.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
                Some("minimal") | Some("low") => self.cfg.low_budget,
                Some("medium") => self.cfg.medium_budget,
                Some("high") | Some("xhigh") => self.cfg.high_budget,
                Some("max") => usize::MAX,
                _ => self.cfg.default_budget,
            }
        };
        // Monotonically non-decreasing answer reserve & thinking cap across all max_tokens when no
        // explicit thinking budget was requested:
        //   - M <= 1280      : 50% answer reserve (cap grows 0 -> 640, reserve grows 0 -> 640)
        //   - 1280 < M <= 4736: cap stays 640 while reserve grows 640 -> 4096 (at 4096: 640 think / 3456 answer)
        //   - 4736 < M <= 16384: reserve stays 4096 while cap grows 640 -> 12288 (at 8192: 4096 think / 4096 answer)
        //   - M > 16384      : default 25% answer reserve (reserve >= 4096, cap >= 12288)
        let base_reserve = (max_tokens * self.cfg.answer_reserve_ratio_num)
            / self.cfg.answer_reserve_ratio_den.max(1);
        let target_reserve = if explicit.is_some() || max_tokens < 256 {
            base_reserve
        } else if max_tokens <= 1280 {
            base_reserve.max(max_tokens / 2)
        } else if max_tokens <= 4736 {
            base_reserve.max(max_tokens.saturating_sub(640))
        } else if max_tokens <= 16384 {
            base_reserve.max(4096)
        } else {
            base_reserve
        };
        let reserve = target_reserve
            .max(self.cfg.min_answer_reserve)
            .min(max_tokens.saturating_sub(1));
        let cap = max_tokens.saturating_sub(reserve);
        raw.min(cap).max(16).min(max_tokens)
    }

    pub fn should_force_close(
        &self,
        in_thinking: bool,
        thinking_tokens: usize,
        max_thinking_tokens: usize,
        generated_ids: &[i32],
    ) -> bool {
        if !in_thinking {
            return false;
        }
        if max_thinking_tokens > 0 && thinking_tokens >= max_thinking_tokens {
            return true;
        }
        has_repetition_loop(generated_ids, true)
            || has_fuzzy_thinking_spiral(generated_ids, self.cfg.spiral_window, self.cfg.spiral_min_unique_trigrams)
    }
}

/// Guarded repetition loop trigger combining exact cycle detection, long-visible paraphrase
/// spiral protection, and short-visible exemption.
/// Inside `<think>`, loops are always caught so reasoning closes cleanly; in visible answer text,
/// short completions (`max_tokens <= 1024`) are exempt so valid repetitive JSON/SQL/code templates
/// are never prematurely terminated, while long completions (`max_tokens > 1024`) catch both
/// exact cycles and severe low-entropy paraphrase spirals (`< 48` unique 3-grams over 384 tokens).
pub fn should_break_repetition_loop(ids: &[i32], in_thinking: bool, max_tokens: usize) -> bool {
    if !in_thinking && max_tokens <= 1024 {
        return false;
    }
    if has_repetition_loop(ids, in_thinking) {
        return true;
    }
    if !in_thinking && max_tokens > 1024 && ids.len() >= 512 {
        return has_fuzzy_thinking_spiral(ids, 384, 48);
    }
    false
}

/// Detect exact periodic repetition loops (`period 1..=64`) over generated token IDs.
pub fn has_repetition_loop(ids: &[i32], in_thinking: bool) -> bool {
    let n = ids.len();
    if n < 32 {
        return false;
    }
    for period in 1..=64usize {
        let min_reps = if period <= 2 {
            if in_thinking { 16 } else { 20 }
        } else if period <= 8 {
            if in_thinking { 8 } else { 10 }
        } else {
            // Require 6 consecutive exact repeats in both thinking and answer phases so valid
            // structured SVG/CSS/code planning inside `<think>` is never falsely severed at 3 repeats.
            6
        };
        let check_len = period * min_reps;
        if n < check_len {
            continue;
        }
        let tail = &ids[n - check_len..];
        let pat = &tail[check_len - period..];
        if tail.chunks_exact(period).all(|c| c == pat) {
            return true;
        }
    }
    false
}

/// Detect fuzzy semantic/token-level reasoning spirals where a trailing window has collapsed
/// below a minimum count of unique 3-grams (default: `<48` unique 3-grams over 256 tokens, `<19%`).
/// Uses a zero-allocation stack open-addressed table for standard windows (`<= 512`), eliminating
/// per-token `HashSet` heap allocations on the decode hot path.
pub fn has_fuzzy_thinking_spiral(ids: &[i32], window: usize, min_unique_trigrams: usize) -> bool {
    if ids.len() < window || window < 16 {
        return false;
    }
    let tail = &ids[ids.len() - window..];
    if window <= 512 {
        const CAP: usize = 1024;
        const MASK: usize = CAP - 1;
        let mut keys = [(0i32, 0i32, 0i32); CAP];
        let mut used = [false; CAP];
        let mut unique = 0usize;
        for w in tail.windows(3) {
            let k = (w[0], w[1], w[2]);
            let h = (k.0 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ (k.1 as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
                ^ (k.2 as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
            let mut slot = ((h ^ (h >> 32)) as usize) & MASK;
            loop {
                if !used[slot] {
                    used[slot] = true;
                    keys[slot] = k;
                    unique += 1;
                    if unique >= min_unique_trigrams {
                        return false;
                    }
                    break;
                }
                if keys[slot] == k {
                    break;
                }
                slot = (slot + 1) & MASK;
            }
        }
        return unique < min_unique_trigrams;
    }
    let mut seen: HashSet<(i32, i32, i32)> = HashSet::with_capacity(window);
    for w in tail.windows(3) {
        seen.insert((w[0], w[1], w[2]));
        if seen.len() >= min_unique_trigrams {
            return false;
        }
    }
    seen.len() < min_unique_trigrams
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thinking_budget_respects_efforts_and_reserves_answer_space() {
        assert_eq!(resolve_thinking_budget(false, 1024, None, Some("high")), 0);
        // For max_tokens = 4096 (no explicit budget), reserve 3456 answer tokens (640 think)
        // so both Base & LoRA models cleanly close long standalone XML/SVG/code in high effort mode.
        assert_eq!(resolve_thinking_budget(true, 4096, None, Some("low")), 640);
        assert_eq!(resolve_thinking_budget(true, 4096, None, Some("high")), 640);
        // Explicit thinking budget still honors 25% answer reserve.
        assert_eq!(resolve_thinking_budget(true, 4096, Some(3072), Some("high")), 3072);
        assert_eq!(resolve_thinking_budget(true, 8192, None, Some("low")), 4096);
        assert_eq!(resolve_thinking_budget(true, 8192, None, Some("high")), 4096);
        assert_eq!(resolve_thinking_budget(true, 16384, None, Some("low")), 12288);
        assert_eq!(resolve_thinking_budget(true, 16384, None, Some("high")), 12288);
        assert_eq!(resolve_thinking_budget(true, 64, None, None), 32);
        assert_eq!(resolve_thinking_budget(true, 12, None, None), 12);
        // Verify strict monotonicity of both thinking budget and reserved answer space across 256..=32768
        let mut prev_t = 0usize;
        let mut prev_a = 0usize;
        for m in [256usize, 400, 512, 1024, 1280, 2048, 4096, 4736, 6144, 8192, 12288, 16384, 32768] {
            let t = resolve_thinking_budget(true, m, None, Some("high"));
            let a = m.saturating_sub(t);
            assert!(t >= prev_t, "thinking budget dropped at m={m}: {t} < {prev_t}");
            assert!(a >= prev_a, "answer reserve dropped at m={m}: {a} < {prev_a}");
            prev_t = t;
            prev_a = a;
        }
    }

    #[test]
    fn repetition_loop_catches_exact_cycles_without_false_positives() {
        let normal: Vec<i32> = (0..120).collect();
        assert!(!has_repetition_loop(&normal, true));
        assert!(!has_repetition_loop(&normal, false));

        // 16-token cycle repeated 3x is allowed in both thinking & answer modes (prevents SVG/CSS false cuts)
        let mut cyc16 = Vec::new();
        for _ in 0..3 {
            cyc16.extend(100..116);
        }
        assert!(!has_repetition_loop(&cyc16, true));
        assert!(!has_repetition_loop(&cyc16, false));
        // 6x exact repeats -> caught in both thinking and answer modes
        for _ in 0..3 {
            cyc16.extend(100..116);
        }
        assert!(has_repetition_loop(&cyc16, true));
        assert!(has_repetition_loop(&cyc16, false));
    }

    #[test]
    fn fuzzy_thinking_spiral_detects_low_entropy_paraphrase_loops() {
        let diverse: Vec<i32> = (0..220).collect();
        assert!(!has_fuzzy_thinking_spiral(&diverse, 192, 57));

        // Slightly perturbed repeating 10-token phrases -> low unique trigrams (<57)
        let mut spiral = Vec::with_capacity(200);
        for i in 0..20 {
            spiral.extend_from_slice(&[10, 11, 12, 13, 14, 15, 16, 17, 18, 19 + (i % 2)]);
        }
        assert!(has_fuzzy_thinking_spiral(&spiral, 192, 57));
    }

    #[test]
    fn thinking_guard_forces_close_on_budget_and_stutter() {
        let g = ThinkingGuard::new(ThinkingGuardConfig::default());
        assert!(!g.should_force_close(false, 9999, 100, &[77; 40]));
        assert!(g.should_force_close(true, 100, 100, &[1, 2, 3, 4]));
        // Single-token stutter >= 32 total tokens (16 repeats at period=1)
        let stutter = vec![77; 36];
        assert!(has_repetition_loop(&stutter, false));
        assert!(g.should_force_close(true, 10, 500, &stutter));
        // Short 2-token phrase stutter >= 16 repeats (32 tokens)
        let phrase: Vec<i32> = [11, 22].into_iter().cycle().take(36).collect();
        assert!(has_repetition_loop(&phrase, true));
        // Short visible completions (max_tokens <= 1024) are exempt from visible loop abort,
        // while thinking mode and long visible completions (> 1024) remain strictly guarded.
        assert!(!should_break_repetition_loop(&stutter, false, 400));
        assert!(!should_break_repetition_loop(&stutter, false, 1024));
        assert!(should_break_repetition_loop(&stutter, false, 2048));
        assert!(should_break_repetition_loop(&stutter, true, 400));
        // Long visible fuzzy paraphrase spiral (like Collatz post-answer loop) caught at >=512 tokens.
        let mut visible_spiral = Vec::with_capacity(560);
        for i in 0..56 {
            visible_spiral.extend_from_slice(&[100, 101, 102, 103, 104, 105, 106, 107, 108, 109 + (i % 3)]);
        }
        assert!(!should_break_repetition_loop(&visible_spiral, false, 1024));
        assert!(should_break_repetition_loop(&visible_spiral, false, 8192));
        // Diverse long visible output (e.g., SVG/code/prose) never false-triggers.
        let diverse_long: Vec<i32> = (0..600).collect();
        assert!(!should_break_repetition_loop(&diverse_long, false, 8192));
    }

    #[test]
    fn thinking_budget_disabled_or_zero_max_tokens_returns_zero() {
        assert_eq!(resolve_thinking_budget(false, 2048, None, None), 0);
        assert_eq!(resolve_thinking_budget(true, 0, Some(512), None), 0);
        assert_eq!(resolve_thinking_budget(true, 2048, Some(0), None), 16);
        assert!(
            resolve_thinking_budget(true, 32768, None, Some("max"))
                > resolve_thinking_budget(true, 32768, None, Some("low"))
        );
    }
}
