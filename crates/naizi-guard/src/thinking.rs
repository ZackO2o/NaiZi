//! Thinking budget resolution, exact N-gram repetition loop breaker, and fuzzy 3-gram spiral detector.

use std::collections::HashSet;
use std::sync::OnceLock;

/// Output-length profile controlling how implicit thinking budget balances `<think>` vs visible answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AnswerReserveProfile {
    /// General reasoning, math, QA, concise code, and tool calls:
    /// reserves 25% of `max_tokens` (min 32) so thinking can use up to 75% (e.g., 3072 at 4096).
    Standard,
    /// Long standalone structured-artifact generation (SVG, standalone HTML/Canvas/WebGL):
    /// reserves enough answer space (e.g., 3456 at 4096, 4096 at 8192) so complete markup closes cleanly.
    LongMarkup,
}

fn contains_ascii_word(haystack_lower: &str, needle: &str) -> bool {
    let bytes = haystack_lower.as_bytes();
    let nlen = needle.len();
    let mut off = 0usize;
    while let Some(rel) = haystack_lower[off..].find(needle) {
        let start = off + rel;
        let end = start + nlen;
        let left_ok = start == 0 || !bytes[start - 1].is_ascii_alphanumeric();
        let right_ok = end == bytes.len() || !bytes[end].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return true;
        }
        off = start + 1;
    }
    false
}

/// Classify whether the latest user prompt requests a long standalone markup/vector artifact
/// that requires a larger visible-answer reserve when `max_tokens` is moderate (e.g., 4096..8192).
pub fn classify_answer_reserve_profile(last_user_prompt: &str) -> AnswerReserveProfile {
    let trimmed = last_user_prompt.trim();
    if trimmed.is_empty() || trimmed.len() > 4096 {
        return AnswerReserveProfile::Standard;
    }
    let lower = trimmed.to_ascii_lowercase();
    if contains_ascii_word(&lower, "svg")
        || lower.contains("single-file html")
        || lower.contains("standalone html")
        || lower.contains("complete html")
        || lower.contains("html page")
        || lower.contains("html5 canvas")
        || contains_ascii_word(&lower, "webgl")
    {
        return AnswerReserveProfile::LongMarkup;
    }
    AnswerReserveProfile::Standard
}

fn env_thinking_max_pct() -> Option<usize> {
    static PCT: OnceLock<Option<usize>> = OnceLock::new();
    *PCT.get_or_init(|| {
        std::env::var("NAIZI_THINKING_MAX_PCT")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&v| (1..=95).contains(&v))
    })
}

fn env_default_thinking_budget() -> Option<usize> {
    static BUDGET: OnceLock<Option<usize>> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        std::env::var("NAIZI_DEFAULT_THINKING_BUDGET")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&v| v >= 64)
    })
}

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
            // Effort-tiered thinking safety ceilings (always bounded by `max_tokens - answer_reserve`):
            // - minimal/low: 4096 (prevents low-effort agent turns from spiraling into 12K dumps)
            // - medium:      8192
            // - high:        12288
            // - default:     NAIZI_DEFAULT_THINKING_BUDGET (default 12288; e.g. 2048 for snappy default UX)
            // - max:         usize::MAX (bounded only by answer reserve)
            default_budget: env_default_thinking_budget().unwrap_or(12288),
            low_budget: 4096,
            medium_budget: 8192,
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
    resolve_thinking_budget_for_profile(
        enable_thinking,
        max_tokens,
        explicit,
        reasoning_effort,
        AnswerReserveProfile::Standard,
    )
}

/// Resolve safe thinking token budget tailored to the prompt's `AnswerReserveProfile`.
pub fn resolve_thinking_budget_for_profile(
    enable_thinking: bool,
    max_tokens: usize,
    explicit: Option<usize>,
    reasoning_effort: Option<&str>,
    profile: AnswerReserveProfile,
) -> usize {
    ThinkingGuard::new(ThinkingGuardConfig::default()).resolve_budget_for_profile(
        enable_thinking,
        max_tokens,
        explicit,
        reasoning_effort,
        profile,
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
        self.resolve_budget_for_profile(
            enable_thinking,
            max_tokens,
            explicit,
            reasoning_effort,
            AnswerReserveProfile::Standard,
        )
    }

    pub fn resolve_budget_for_profile(
        &self,
        enable_thinking: bool,
        max_tokens: usize,
        explicit: Option<usize>,
        reasoning_effort: Option<&str>,
        profile: AnswerReserveProfile,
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
        let base_reserve = (max_tokens * self.cfg.answer_reserve_ratio_num)
            / self.cfg.answer_reserve_ratio_den.max(1);
        let target_reserve = if explicit.is_some() || max_tokens < 256 {
            base_reserve
        } else if let Some(pct) = env_thinking_max_pct() {
            let max_think = (max_tokens.saturating_mul(pct)) / 100;
            base_reserve.max(max_tokens.saturating_sub(max_think))
        } else {
            match profile {
                // Standard reasoning/math/code: preserve 25% answer reserve so thinking gets up to 75%
                // (e.g., 384/128 at 512, 3072/1024 at 4096, 6144/2048 at 8192).
                AnswerReserveProfile::Standard => base_reserve,
                // Long standalone markup (SVG/HTML/WebGL): monotonically non-decreasing curve that keeps
                // >=3712 answer tokens at 4096 (384 think) and >=4096 at 6144..16384 so rich markup closes cleanly.
                AnswerReserveProfile::LongMarkup => {
                    if max_tokens <= 768 {
                        base_reserve.max(max_tokens / 2)
                    } else if max_tokens <= 4480 {
                        base_reserve.max(max_tokens.saturating_sub(384))
                    } else if max_tokens <= 16384 {
                        base_reserve.max(4096)
                    } else {
                        base_reserve
                    }
                }
            }
        };
        let reserve = target_reserve
            .max(self.cfg.min_answer_reserve)
            .min(max_tokens.saturating_sub(1));
        let cap = max_tokens.saturating_sub(reserve);
        raw.min(cap).max(16.min(cap))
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

/// Detect exact periodic repetition loops (`period 1..=192`) over generated token IDs.
pub fn has_repetition_loop(ids: &[i32], in_thinking: bool) -> bool {
    let n = ids.len();
    if n < 32 {
        return false;
    }
    for period in 1..=192usize {
        let min_reps = if period <= 2 {
            if in_thinking { 16 } else { 20 }
        } else if period <= 8 {
            if in_thinking { 8 } else { 10 }
        } else if period <= 64 {
            // Require 6 consecutive exact repeats in both thinking and answer phases so valid
            // structured SVG/CSS/code planning inside `<think>` is never falsely severed at 3 repeats.
            6
        } else {
            // Long paragraph/table cycles (65..=192 tokens): 4 consecutive exact repeats = 260..768 tokens.
            4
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

/// Normalized word-trigram soft-loop detector for `<think>` reasoning pivots.
/// Catches semantic paraphrasing / self-recheck spinning ("Wait, let me check line 12...
/// Hold on, let me check line 13...") that evades raw BPE token-trigram checks because digits
/// and whitespace split differently. Normalizes ASCII/Unicode words to lowercase and collapses
/// digit runs to `#`; triggers ONLY on clear low-entropy spinning over >=220 trailing words
/// so legitimate deep reasoning / math proofs are never falsely pivoted.
pub fn has_word_trigram_soft_loop(text: &str) -> bool {
    if text.len() < 700 {
        return false;
    }
    let mut words: Vec<String> = Vec::with_capacity(256);
    let mut cur = String::new();
    for ch in text.chars() {
        if ch.is_alphanumeric() || ch == '_' {
            // Treat CJK ideographs (Unified + Ext A) and Japanese Hiragana/Katakana individually
            // so Chinese and Japanese semantic loops are caught accurately without whitespace.
            if matches!(
                ch,
                '\u{3400}'..='\u{4DBF}'
                    | '\u{4E00}'..='\u{9FFF}'
                    | '\u{3040}'..='\u{309F}'
                    | '\u{30A0}'..='\u{30FF}'
            ) {
                if !cur.is_empty() {
                    let w = std::mem::take(&mut cur);
                    words.push(if w.bytes().all(|b| b.is_ascii_digit()) { "#".to_string() } else { w });
                }
                words.push(ch.to_string());
            } else {
                for lc in ch.to_lowercase() {
                    cur.push(lc);
                }
            }
        } else if !cur.is_empty() {
            let w = std::mem::take(&mut cur);
            words.push(if w.bytes().all(|b| b.is_ascii_digit()) { "#".to_string() } else { w });
        }
    }
    if !cur.is_empty() {
        words.push(if cur.bytes().all(|b| b.is_ascii_digit()) { "#".to_string() } else { cur });
    }
    const MIN_WORDS: usize = 260;
    const WINDOW: usize = 220;
    if words.len() < MIN_WORDS {
        return false;
    }
    let tail = &words[words.len() - WINDOW..];
    let mut counts: std::collections::HashMap<(&str, &str, &str), u16> =
        std::collections::HashMap::with_capacity(WINDOW);
    let mut max_rep: u16 = 0;
    for w in tail.windows(3) {
        let entry = counts.entry((w[0].as_str(), w[1].as_str(), w[2].as_str())).or_insert(0);
        *entry = entry.saturating_add(1);
        if *entry > max_rep {
            max_rep = *entry;
        }
    }
    let total = WINDOW - 2;
    let unique = counts.len();
    // Trigger soft `</think>` pivot ONLY on genuine low-entropy spinning (<30% unique word 3-grams
    // over 220 trailing words, OR a single 3-word phrase repeating >=14 times inside 220 words).
    unique * 100 < total * 30 || max_rep >= 14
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
        // Standard profile: 75% thinking / 25% answer reserve so math/reasoning/code gets full CoT room.
        assert_eq!(resolve_thinking_budget(true, 512, None, Some("high")), 384);
        assert_eq!(resolve_thinking_budget(true, 4096, None, Some("low")), 3072);
        assert_eq!(resolve_thinking_budget(true, 4096, None, Some("high")), 3072);
        assert_eq!(resolve_thinking_budget(true, 8192, None, Some("low")), 4096);
        assert_eq!(resolve_thinking_budget(true, 8192, None, Some("medium")), 6144);
        assert_eq!(resolve_thinking_budget(true, 8192, None, Some("high")), 6144);
        assert_eq!(resolve_thinking_budget(true, 16384, None, Some("low")), 4096);
        assert_eq!(resolve_thinking_budget(true, 16384, None, Some("medium")), 8192);
        assert_eq!(resolve_thinking_budget(true, 16384, None, Some("high")), 12288);
        assert_eq!(resolve_thinking_budget(true, 64, None, None), 32);
        // Tiny max_tokens <= 16 still reserves answer space (< max_tokens) so content is never empty
        assert_eq!(resolve_thinking_budget(true, 12, None, None), 1);
        // LongMarkup profile: reserve 3712 answer tokens at 4096 (384 think) and 4096 at 8192
        // so both Base & LoRA models cleanly close standalone SVG/HTML in high effort mode.
        assert_eq!(
            resolve_thinking_budget_for_profile(true, 4096, None, Some("low"), AnswerReserveProfile::LongMarkup),
            384
        );
        assert_eq!(
            resolve_thinking_budget_for_profile(true, 4096, None, Some("high"), AnswerReserveProfile::LongMarkup),
            384
        );
        assert_eq!(
            resolve_thinking_budget_for_profile(true, 4096, Some(3072), Some("high"), AnswerReserveProfile::LongMarkup),
            3072
        );
        assert_eq!(
            resolve_thinking_budget_for_profile(true, 8192, None, Some("high"), AnswerReserveProfile::LongMarkup),
            4096
        );
        assert_eq!(
            resolve_thinking_budget_for_profile(true, 16384, None, Some("high"), AnswerReserveProfile::LongMarkup),
            12288
        );
        // Verify strict monotonicity of both thinking budget and reserved answer space for both profiles.
        for profile in [AnswerReserveProfile::Standard, AnswerReserveProfile::LongMarkup] {
            let mut prev_t = 0usize;
            let mut prev_a = 0usize;
            for m in [256usize, 400, 512, 1024, 1280, 2048, 4096, 4736, 6144, 8192, 12288, 16384, 32768] {
                let t = resolve_thinking_budget_for_profile(true, m, None, Some("high"), profile);
                let a = m.saturating_sub(t);
                assert!(t >= prev_t, "thinking budget dropped ({profile:?}) at m={m}: {t} < {prev_t}");
                assert!(a >= prev_a, "answer reserve dropped ({profile:?}) at m={m}: {a} < {prev_a}");
                prev_t = t;
                prev_a = a;
            }
        }
    }

    #[test]
    fn classify_answer_reserve_profile_distinguishes_markup_from_reasoning() {
        assert_eq!(
            classify_answer_reserve_profile("Generate an SVG of a pelican riding a bicycle."),
            AnswerReserveProfile::LongMarkup
        );
        assert_eq!(
            classify_answer_reserve_profile("Create a standalone HTML page with an interactive clock."),
            AnswerReserveProfile::LongMarkup
        );
        assert_eq!(
            classify_answer_reserve_profile("How many integers from 1 to 1000 reach 16 in their Collatz sequence?"),
            AnswerReserveProfile::Standard
        );
        assert_eq!(
            classify_answer_reserve_profile("Write a Python one-liner that prints the 10th Fibonacci number."),
            AnswerReserveProfile::Standard
        );
        // Long documents mentioning "svg" stay Standard to avoid throttling long-context QA.
        let long_doc = format!("{} svg {}", "x ".repeat(2500), "end");
        assert_eq!(classify_answer_reserve_profile(&long_doc), AnswerReserveProfile::Standard);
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
    fn word_trigram_soft_loop_catches_digit_drifting_recheck_spin_without_false_positives() {
        // Legitimate varied reasoning (~240 words) must NEVER trigger
        let mut varied = String::new();
        for i in 0..80 {
            varied.push_str(&format!("step_{i} analyzes component_{i} invariant_{i} cleanly "));
        }
        assert!(!has_word_trigram_soft_loop(&varied));

        // Digit-drifting self-doubt spin ("Wait let me double check line 12 again...")
        let mut spin = String::new();
        for i in 1..=45 {
            spin.push_str(&format!(
                "Wait let me double check line {i} again to be sure line {i} is redacted properly. "
            ));
        }
        assert!(has_word_trigram_soft_loop(&spin));

        // Japanese Hiragana/Katakana/Kanji semantic spin without spaces
        let mut jp_spin = String::new();
        for i in 1..=45 {
            jp_spin.push_str(&format!(
                "ちょっと待ってください、行{i}をもう一度確認します、行{i}が正しいか再確認します。"
            ));
        }
        assert!(has_word_trigram_soft_loop(&jp_spin));
    }

    #[test]
    fn thinking_budget_disabled_or_zero_max_tokens_returns_zero() {
        assert_eq!(resolve_thinking_budget(false, 2048, None, None), 0);
        assert_eq!(resolve_thinking_budget(true, 0, Some(512), None), 0);
        assert_eq!(resolve_thinking_budget(true, 2048, Some(0), None), 16);
        // Tiny max_tokens <= 16 must STILL reserve answer space (< max_tokens) so visible output is never empty!
        assert!(resolve_thinking_budget(true, 16, None, Some("low")) < 16);
        assert!(resolve_thinking_budget(true, 8, Some(100), None) < 8);
        assert!(
            resolve_thinking_budget(true, 32768, None, Some("max"))
                > resolve_thinking_budget(true, 32768, None, Some("low"))
        );
    }
}
