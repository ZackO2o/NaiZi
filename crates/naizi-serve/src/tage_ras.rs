//! Original Zero-GPU-Cost Multi-Order Geometric Context Predictor & Structural Stack (TAGE-RAS).
//!
//! 100% lossless speculative drafting aid: every proposed token is verified token-for-token by
//! the exact target model (`0-ULP` impact on output distribution).
//! - **Geometric Tagged Context Tables** (`orders = [1, 2, 3, 5, 8, 12]`, `6 x 1024` flat slots = `48 KiB`,
//!   L1/L2 cache-resident, zero heap allocations on hot query) capture short/medium idioms,
//!   JSON punctuation transitions, and recurring code tokens missed by >=4-token Suffix Automaton.
//! - **Structural Delimiter Stack (RAS)** tracks nested `{` / `[` / `(` scopes and recent learned
//!   closing-token IDs to assist block-boundary continuations.

const NUM_TABLES: usize = 6;
const TABLE_SLOTS: usize = 1024;
const TABLE_MASK: usize = TABLE_SLOTS - 1;
const ORDERS: [usize; NUM_TABLES] = [1, 2, 3, 5, 8, 12];
const MAX_ORDER: usize = 12;

#[derive(Clone, Copy, Default)]
struct TageEntry {
    /// Bits [31:3]: 29-bit tag, Bits [2:1]: 2-bit saturating confidence (0..3), Bit [0]: valid.
    meta: u32,
    next_tok: i32,
}

impl TageEntry {
    #[inline]
    fn is_valid(self) -> bool {
        (self.meta & 1) != 0
    }

    #[inline]
    fn tag(self) -> u32 {
        self.meta >> 3
    }

    #[inline]
    fn conf(self) -> u8 {
        ((self.meta >> 1) & 3) as u8
    }

    #[inline]
    fn pack(tag29: u32, conf: u8, next_tok: i32) -> Self {
        let meta = ((tag29 & 0x1FFF_FFFF) << 3) | (((conf & 3) as u32) << 1) | 1;
        Self { meta, next_tok }
    }
}

#[inline]
fn hash_context_order(ctx: &[i32], order: usize) -> (usize, u32) {
    let n = ctx.len();
    let start = n - order;
    let mut h: u64 = (order as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x517C_C1B7_2722_0A95;
    for &t in &ctx[start..] {
        h ^= (t as u32 as u64).wrapping_add(0x9E37_79B9);
        h = h.rotate_left(17).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    }
    h ^= h >> 33;
    h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 29;
    let idx = (h as usize) & TABLE_MASK;
    let tag29 = ((h >> 12) as u32) & 0x1FFF_FFFF;
    (idx, tag29)
}

/// Per-slot lightweight TAGE + Structural Return-Address Stack drafter (`~48 KiB` flat heap buffer).
pub(crate) struct NaiziTageRas {
    tables: Box<[[TageEntry; TABLE_SLOTS]; NUM_TABLES]>,
    indexed_len: usize,
    /// Compact structural scope depth tracker (`{`=1, `[`=2, `(`=3), capped at 64 nested levels.
    scope_stack: [u8; 64],
    scope_depth: usize,
    /// Learned token IDs for closing delimiters (`}`, `]`, `)`) observed in this session.
    learned_close_tok: [i32; 4],
}

impl NaiziTageRas {
    pub(crate) fn new() -> Self {
        Self {
            tables: Box::new([[TageEntry::default(); TABLE_SLOTS]; NUM_TABLES]),
            indexed_len: 0,
            scope_stack: [0u8; 64],
            scope_depth: 0,
            learned_close_tok: [-1i32; 4],
        }
    }

    /// Incrementally index all newly committed tokens up to `all_tokens.len() - 1` (O(1)/token).
    pub(crate) fn update(&mut self, all_tokens: &[i32]) {
        let n = all_tokens.len();
        if n < 2 {
            return;
        }
        // Target transitions are `all_tokens[..pos] -> all_tokens[pos]` for `pos in start..n`.
        let start = self.indexed_len.max(1).max(n.saturating_sub(32768));
        if start >= n {
            return;
        }
        for pos in start..n {
            let next_tok = all_tokens[pos];
            if next_tok < 0 {
                continue;
            }
            let prefix = &all_tokens[..pos];
            for (ti, &ord) in ORDERS.iter().enumerate() {
                if pos < ord {
                    break;
                }
                let (idx, tag29) = hash_context_order(prefix, ord);
                let slot = &mut self.tables[ti][idx];
                if slot.is_valid() && slot.tag() == tag29 {
                    if slot.next_tok == next_tok {
                        let new_c = slot.conf().saturating_add(1).min(3);
                        *slot = TageEntry::pack(tag29, new_c, next_tok);
                    } else if slot.conf() == 0 {
                        *slot = TageEntry::pack(tag29, 1, next_tok);
                    } else {
                        let new_c = slot.conf() - 1;
                        *slot = TageEntry::pack(tag29, new_c, slot.next_tok);
                    }
                } else if !slot.is_valid() || slot.conf() == 0 {
                    *slot = TageEntry::pack(tag29, 1, next_tok);
                } else {
                    // Gently age out colliding low-usefulness entries
                    let new_c = slot.conf() - 1;
                    *slot = TageEntry::pack(slot.tag(), new_c, slot.next_tok);
                }
            }
        }
        self.indexed_len = n;
    }

    /// Observe a decoded visible text piece + its token ID to track structural nesting (`{`, `[`, `(`).
    pub(crate) fn observe_piece(&mut self, tok: i32, piece: &str) {
        if tok < 0 || piece.is_empty() {
            return;
        }
        let trimmed = piece.trim();
        if trimmed == "}" {
            self.learned_close_tok[1] = tok;
        } else if trimmed == "]" {
            self.learned_close_tok[2] = tok;
        } else if trimmed == ")" {
            self.learned_close_tok[3] = tok;
        }
        for b in piece.bytes() {
            match b {
                b'{' => {
                    if self.scope_depth < self.scope_stack.len() {
                        self.scope_stack[self.scope_depth] = 1;
                        self.scope_depth += 1;
                    }
                }
                b'[' => {
                    if self.scope_depth < self.scope_stack.len() {
                        self.scope_stack[self.scope_depth] = 2;
                        self.scope_depth += 1;
                    }
                }
                b'(' => {
                    if self.scope_depth < self.scope_stack.len() {
                        self.scope_stack[self.scope_depth] = 3;
                        self.scope_depth += 1;
                    }
                }
                b'}' | b']' | b')' => {
                    let want = match b {
                        b'}' => 1u8,
                        b']' => 2u8,
                        _ => 3u8,
                    };
                    if self.scope_depth > 0 && self.scope_stack[self.scope_depth - 1] == want {
                        self.scope_depth -= 1;
                    }
                }
                _ => {}
            }
        }
    }

    /// Single-step longest-matching TAGE prediction from a small sliding window.
    /// Returns `Some((next_tok, matched_order, conf))`.
    #[inline]
    fn predict_one(&self, win: &[i32], min_order: usize, min_conf: u8) -> Option<(i32, usize, u8)> {
        let len = win.len();
        for ti in (0..NUM_TABLES).rev() {
            let ord = ORDERS[ti];
            if ord < min_order || len < ord {
                continue;
            }
            let (idx, tag29) = hash_context_order(win, ord);
            let e = self.tables[ti][idx];
            if e.is_valid() && e.tag() == tag29 && e.conf() >= min_conf && e.next_tok >= 0 {
                return Some((e.next_tok, ord, e.conf()));
            }
        }
        None
    }

    /// Predict a zero-GPU-cost continuation chain starting from `all_tokens`.
    /// Returns `(tokens, max_matched_order)`.
    #[cfg(test)]
    pub(crate) fn query_chain(
        &mut self,
        all_tokens: &[i32],
        max_len: usize,
        min_order: usize,
        min_conf: u8,
        eos: i32,
        eot: i32,
    ) -> (Vec<i32>, usize) {
        self.update(all_tokens);
        if all_tokens.is_empty() || max_len == 0 {
            return (Vec::new(), 0);
        }
        let mut win = [0i32; MAX_ORDER];
        let mut wlen = all_tokens.len().min(MAX_ORDER);
        win[..wlen].copy_from_slice(&all_tokens[all_tokens.len() - wlen..]);
        let mut out = Vec::with_capacity(max_len);
        let mut best_ord = 0usize;
        for step in 0..max_len {
            let req_ord = if step == 0 { min_order } else { min_order.min(2) };
            let req_conf = if step == 0 { min_conf } else { 2 };
            let Some((tok, ord, _c)) = self.predict_one(&win[..wlen], req_ord, req_conf) else {
                break;
            };
            if tok == eos || tok == eot {
                break;
            }
            if ord > best_ord {
                best_ord = ord;
            }
            out.push(tok);
            if wlen < MAX_ORDER {
                win[wlen] = tok;
                wlen += 1;
            } else {
                win.copy_within(1..MAX_ORDER, 0);
                win[MAX_ORDER - 1] = tok;
            }
        }
        (out, best_ord)
    }

    /// Extend an existing D-Spark draft sequence using high-confidence TAGE predictions
    /// (`order >= 3 && conf >= 2`) to cheaply stretch high-certainty code/JSON tails.
    pub(crate) fn extend_after_draft(
        &mut self,
        all_tokens: &[i32],
        drafts: &[i32],
        max_ext: usize,
        eos: i32,
        eot: i32,
    ) -> (Vec<i32>, usize) {
        self.update(all_tokens);
        if drafts.is_empty() || max_ext == 0 {
            return (Vec::new(), 0);
        }
        let mut win = [0i32; MAX_ORDER];
        let mut wlen = 0usize;
        let total = all_tokens.len() + drafts.len();
        let skip = total.saturating_sub(MAX_ORDER);
        for pos in skip..total {
            let t = if pos < all_tokens.len() {
                all_tokens[pos]
            } else {
                drafts[pos - all_tokens.len()]
            };
            win[wlen] = t;
            wlen += 1;
        }
        let mut out = Vec::with_capacity(max_ext);
        let mut best_ord = 0usize;
        for _ in 0..max_ext {
            let Some((tok, ord, _c)) = self.predict_one(&win[..wlen], 3, 2) else {
                break;
            };
            if tok == eos || tok == eot {
                break;
            }
            if ord > best_ord {
                best_ord = ord;
            }
            out.push(tok);
            if wlen < MAX_ORDER {
                win[wlen] = tok;
                wlen += 1;
            } else {
                win.copy_within(1..MAX_ORDER, 0);
                win[MAX_ORDER - 1] = tok;
            }
        }
        (out, best_ord)
    }

    /// Return the learned closing-delimiter token for the innermost open scope, if known.
    #[cfg(test)]
    pub(crate) fn top_expected_close_tok(&self) -> Option<i32> {
        if self.scope_depth == 0 {
            return None;
        }
        let kind = self.scope_stack[self.scope_depth - 1] as usize;
        let tok = *self.learned_close_tok.get(kind)?;
        if tok >= 0 { Some(tok) } else { None }
    }
}

/// Generalized Hardware Stride / Order-0..2 Polynomial Value Predictor over Repeating Record Skeletons.
///
/// Purely structural and domain-agnostic (zero hardcoded schemas or strings):
/// - Collapses contiguous ASCII digit runs in the recent token tail into `<INT>` wildcard spans.
/// - Detects the shortest repeating skeleton period `P in 3..=64` confirmed across `>= 3` consecutive records.
/// - Predicts each `<INT>` slot via strictly-confirmed finite differences:
///   - Order 0/1 (`d2 == 0`): confirmed across 3 consecutive records (constants, counters, arithmetic strides).
///   - Order 2 (`d2 != 0`): confirmed ONLY when 4 consecutive records satisfy `d2_cur == d2_prev` (quadratic/triangular).
/// - All predicted tokens are verified by the unmodified target model (`0-ULP`, `KL = 0`, 100% lossless).
#[derive(Clone, Debug, PartialEq, Eq)]
enum PatternSpan {
    Tok(i32),
    Int { val: i64, leading_space: bool, pad_width: u8 },
}

#[inline]
fn skeleton_eq(a: &PatternSpan, b: &PatternSpan) -> bool {
    match (a, b) {
        (PatternSpan::Tok(x), PatternSpan::Tok(y)) => x == y,
        (
            PatternSpan::Int { leading_space: s1, pad_width: p1, .. },
            PatternSpan::Int { leading_space: s2, pad_width: p2, .. },
        ) => s1 == s2 && p1 == p2,
        _ => false,
    }
}

#[inline]
fn infer_pad_width(digits: &str) -> u8 {
    if digits.len() >= 2 && digits.as_bytes()[0] == b'0' {
        digits.len().min(16) as u8
    } else {
        0
    }
}

#[inline]
fn format_pattern_int(val: i64, pad_width: u8) -> Option<String> {
    if pad_width > 0 {
        if val < 0 {
            return None;
        }
        Some(format!("{:0width$}", val, width = pad_width as usize))
    } else {
        Some(val.to_string())
    }
}

fn parse_digit_piece(piece: &str) -> Option<(bool, &str)> {
    if piece.is_empty() {
        return None;
    }
    if let Some(rest) = piece.strip_prefix(' ') {
        if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()) {
            return Some((true, rest));
        }
        return None;
    }
    if piece.bytes().all(|b| b.is_ascii_digit()) {
        return Some((false, piece));
    }
    None
}

fn predict_next_int_val(spans: &[PatternSpan], idx: usize, period: usize) -> Option<i64> {
    if idx < 3 * period {
        return None;
    }
    let v1 = match spans[idx - period] { PatternSpan::Int { val, .. } => val, _ => return None };
    let v2 = match spans[idx - 2 * period] { PatternSpan::Int { val, .. } => val, _ => return None };
    let v3 = match spans[idx - 3 * period] { PatternSpan::Int { val, .. } => val, _ => return None };
    let d1_a = v1.checked_sub(v2)?;
    let d1_b = v2.checked_sub(v3)?;
    let d2_a = d1_a.checked_sub(d1_b)?;
    if d2_a == 0 {
        return v1.checked_add(d1_a);
    }
    // Order-2 polynomial requires a 4th historical record confirming constant 2nd difference.
    if idx < 4 * period {
        return None;
    }
    let v4 = match spans[idx - 4 * period] { PatternSpan::Int { val, .. } => val, _ => return None };
    let d1_c = v3.checked_sub(v4)?;
    let d2_b = d1_b.checked_sub(d1_c)?;
    if d2_a != d2_b {
        return None;
    }
    v1.checked_add(d1_a.checked_add(d2_a)?)
}

fn predict_spans_core<FDec, FEnc>(
    history: &[i32],
    max_draft: usize,
    eos: i32,
    eot: i32,
    decode_tok: FDec,
    encode_str: FEnc,
) -> Option<Vec<i32>>
where
    FDec: Fn(i32) -> Option<String>,
    FEnc: Fn(&str) -> Option<Vec<i32>>,
{
    const TAIL_WIN: usize = 320;
    if history.len() < 12 || max_draft < 4 {
        return None;
    }
    let start = history.len().saturating_sub(TAIL_WIN);
    let tail = &history[start..];

    let mut spans: Vec<PatternSpan> = Vec::with_capacity(tail.len());
    let mut cur_digits = String::new();
    let mut cur_lead_sp = false;
    let mut in_num = false;

    let flush_num = |in_num: &mut bool, cur_digits: &mut String, cur_lead_sp: &mut bool, spans: &mut Vec<PatternSpan>| -> bool {
        if *in_num {
            *in_num = false;
            if cur_digits.len() > 16 {
                cur_digits.clear();
                return false;
            }
            if let Ok(v) = cur_digits.parse::<i64>() {
                let pad_width = infer_pad_width(cur_digits.as_str());
                spans.push(PatternSpan::Int { val: v, leading_space: *cur_lead_sp, pad_width });
            } else {
                cur_digits.clear();
                return false;
            }
            cur_digits.clear();
            *cur_lead_sp = false;
        }
        true
    };

    for &tid in tail {
        if tid < 0 || tid == eos || tid == eot {
            if !flush_num(&mut in_num, &mut cur_digits, &mut cur_lead_sp, &mut spans) {
                return None;
            }
            spans.push(PatternSpan::Tok(tid));
            continue;
        }
        let piece = decode_tok(tid)?;
        if let Some((lead_sp, digs)) = parse_digit_piece(&piece) {
            if in_num && !lead_sp {
                cur_digits.push_str(digs);
            } else {
                if !flush_num(&mut in_num, &mut cur_digits, &mut cur_lead_sp, &mut spans) {
                    return None;
                }
                in_num = true;
                cur_lead_sp = lead_sp;
                cur_digits.push_str(digs);
            }
        } else {
            if !flush_num(&mut in_num, &mut cur_digits, &mut cur_lead_sp, &mut spans) {
                return None;
            }
            spans.push(PatternSpan::Tok(tid));
        }
    }
    let tail_digits_raw = if in_num { Some((cur_lead_sp, cur_digits.clone())) } else { None };
    if !flush_num(&mut in_num, &mut cur_digits, &mut cur_lead_sp, &mut spans) {
        return None;
    }

    let n = spans.len();
    if n < 12 {
        return None;
    }

    // Find shortest repeating skeleton period P in 3..=64 confirmed over >= 3 consecutive records.
    let max_p = (n / 3).min(64);
    let mut found_p = 0usize;
    for p in 3..=max_p {
        let mut ok = true;
        let mut has_int = false;
        let mut has_tok = false;
        for k in 0..(2 * p) {
            let a = &spans[n - 1 - k];
            let b = &spans[n - 1 - k - p];
            let eq = if k == 0 && tail_digits_raw.is_some() {
                match (a, b) {
                    (
                        PatternSpan::Int { leading_space: s1, .. },
                        PatternSpan::Int { leading_space: s2, .. },
                    ) => s1 == s2,
                    _ => false,
                }
            } else {
                skeleton_eq(a, b)
            };
            if !eq {
                ok = false;
                break;
            }
            if k < p {
                match a {
                    PatternSpan::Int { .. } => has_int = true,
                    PatternSpan::Tok(_) => has_tok = true,
                }
            }
        }
        if ok && has_int && has_tok {
            found_p = p;
            break;
        }
    }
    if found_p == 0 {
        return None;
    }

    let mut out: Vec<i32> = Vec::with_capacity(max_draft);

    // Handle mid-integer split BPE boundary cleanly when the tail ends inside an integer span.
    if let Some((lead_sp, cur_str)) = tail_digits_raw {
        let cur_idx = n - 1;
        let expected = predict_next_int_val(&spans, cur_idx, found_p)?;
        let prev_pad_width = match spans[cur_idx - found_p] {
            PatternSpan::Int { pad_width, .. } => pad_width,
            _ => 0,
        };
        let exp_str = format_pattern_int(expected, prev_pad_width)?;
        if cur_str != exp_str {
            if let Some(rem_digits) = exp_str.strip_prefix(cur_str.as_str()) {
                let rem_toks = encode_str(rem_digits)?;
                if rem_toks.is_empty() {
                    return None;
                }
                for t in rem_toks {
                    if t == eos || t == eot {
                        return None;
                    }
                    out.push(t);
                    if out.len() >= max_draft {
                        return Some(out);
                    }
                }
                spans[cur_idx] = PatternSpan::Int {
                    val: expected,
                    leading_space: lead_sp,
                    pad_width: prev_pad_width,
                };
            } else {
                return None;
            }
        }
    }

    // Roll forward along the confirmed repeating skeleton up to max_draft tokens.
    let mut step = 0usize;
    while out.len() < max_draft && step < max_draft + 8 {
        let next_idx = spans.len();
        match spans[next_idx - found_p] {
            PatternSpan::Tok(tid) => {
                if tid < 0 || tid == eos || tid == eot {
                    break;
                }
                out.push(tid);
                spans.push(PatternSpan::Tok(tid));
            }
            PatternSpan::Int { leading_space, pad_width, .. } => {
                let Some(v_next) = predict_next_int_val(&spans, next_idx, found_p) else {
                    break;
                };
                // Guard sign flips after a standalone `-` token (e.g. countdown `-3, -2, -1`
                // crossing 0 into `v_next < 0` would otherwise emit `--1`).
                if v_next < 0 {
                    if let Some(PatternSpan::Tok(prev_tid)) = spans.last() {
                        if decode_tok(*prev_tid).map(|p| p.ends_with('-')).unwrap_or(false) {
                            break;
                        }
                    }
                }
                let Some(num_str) = format_pattern_int(v_next, pad_width) else {
                    break;
                };
                let text = if leading_space {
                    format!(" {}", num_str)
                } else {
                    num_str
                };
                let Some(toks) = encode_str(&text) else {
                    break;
                };
                if toks.is_empty() || toks.iter().any(|&t| t < 0 || t == eos || t == eot) {
                    break;
                }
                for t in toks {
                    out.push(t);
                    if out.len() >= max_draft {
                        break;
                    }
                }
                spans.push(PatternSpan::Int { val: v_next, leading_space, pad_width });
            }
        }
        step += 1;
    }

    if out.len() >= 4 {
        Some(out)
    } else {
        None
    }
}

/// Public entry point called from scheduler speculative lookup for repeating structured/numeric streams.
pub(crate) fn predict_structured_numeric_draft(
    history: &[i32],
    tokenizer: &tokenizers::Tokenizer,
    max_draft: usize,
    eos: i32,
    eot: i32,
) -> Option<Vec<i32>> {
    predict_spans_core(
        history,
        max_draft,
        eos,
        eot,
        |tid| tokenizer.decode(&[tid as u32], false).ok(),
        |s| {
            let enc = tokenizer.encode(s, false).ok()?;
            Some(enc.get_ids().iter().map(|&id| id as i32).collect())
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tage_ras_learns_multi_order_pattern_and_extends_drafts() {
        let mut tr = NaiziTageRas::new();
        // Repeat a JSON-like token sequence 3 times to build confidence >= 2
        let pat = [10, 20, 30, 40, 50, 60, 70, 80];
        let mut hist = Vec::new();
        for _ in 0..3 {
            hist.extend_from_slice(&pat);
        }
        // Prompt tip ends at [10, 20, 30]
        hist.extend_from_slice(&[10, 20, 30]);
        let (cont, ord) = tr.query_chain(&hist, 5, 2, 2, 1, 2);
        assert!(ord >= 3, "expected order >= 3, got {}", ord);
        assert_eq!(cont, vec![40, 50, 60, 70, 80]);

        // Post-draft extension from DSpark drafting [40, 50] wraps cleanly into next cycle [60, 70, 80, 10]
        let (ext, eord) = tr.extend_after_draft(&hist, &[40, 50], 4, 1, 2);
        assert!(eord >= 3);
        assert_eq!(ext, vec![60, 70, 80, 10]);
    }

    #[test]
    fn tage_ras_tracks_nested_structural_delimiters() {
        let mut tr = NaiziTageRas::new();
        tr.observe_piece(901, "}");
        tr.observe_piece(902, "]");
        tr.observe_piece(100, "{");
        assert_eq!(tr.top_expected_close_tok(), Some(901));
        tr.observe_piece(101, "[");
        assert_eq!(tr.top_expected_close_tok(), Some(902));
        tr.observe_piece(902, "]");
        assert_eq!(tr.top_expected_close_tok(), Some(901));
        tr.observe_piece(901, "}");
        assert_eq!(tr.top_expected_close_tok(), None);
    }

    #[test]
    fn pattern_spec_predicts_linear_and_quadratic_records_and_mid_digit_splits() {
        // Synthetic single-digit vocab: 100..=109 => '0'..='9', 200='{"a":', 201=',"b":', 202='},'
        let dec = |tid: i32| -> Option<String> {
            match tid {
                100..=109 => Some(((b'0' + (tid - 100) as u8) as char).to_string()),
                200 => Some("{\"a\":".to_string()),
                201 => Some(",\"b\":".to_string()),
                202 => Some("},".to_string()),
                _ => None,
            }
        };
        let enc = |s: &str| -> Option<Vec<i32>> {
            let mut out = Vec::new();
            for b in s.bytes() {
                if b.is_ascii_digit() {
                    out.push(100 + (b - b'0') as i32);
                } else {
                    return None;
                }
            }
            Some(out)
        };
        let push_int = |v: &mut Vec<i32>, n: i64| {
            for b in n.to_string().bytes() {
                v.push(100 + (b - b'0') as i32);
            }
        };

        // 4 records: (1,1), (2,4), (3,9), (4,16) -> next must be (5,25), (6,36)!
        let mut hist = Vec::new();
        for i in 1..=4i64 {
            hist.push(200);
            push_int(&mut hist, i);
            hist.push(201);
            push_int(&mut hist, i * i);
            hist.push(202);
        }
        let pred = predict_spans_core(&hist, 12, 1, 2, dec, enc).unwrap();
        // {"a": 5 ,"b": 2 5 }, {"a": 6 ,"b": 3 6 },
        assert_eq!(pred, vec![200, 105, 201, 102, 105, 202, 200, 106, 201, 103, 106, 202]);

        // Mid-number split boundary: tip ends with {"a": 5 ,"b": 2 (first digit of 25!)
        hist.extend_from_slice(&[200, 105, 201, 102]);
        let pred_mid = predict_spans_core(&hist, 8, 1, 2, dec, enc).unwrap();
        // Must complete '5' then "}," then {"a": 6 ,"b": 3 6 },
        assert_eq!(pred_mid, vec![105, 202, 200, 106, 201, 103, 106, 202]);
    }

    #[test]
    fn pattern_spec_bails_on_non_polynomial_values() {
        let dec = |tid: i32| -> Option<String> {
            match tid {
                100..=109 => Some(((b'0' + (tid - 100) as u8) as char).to_string()),
                200 => Some("id=".to_string()),
                201 => Some(";".to_string()),
                _ => None,
            }
        };
        let enc = |s: &str| -> Option<Vec<i32>> {
            Some(s.bytes().map(|b| 100 + (b - b'0') as i32).collect())
        };
        // Non-polynomial sequence: 1, 2, 4, 8 (exponential: d2_a=2 != d2_b=1) -> must NOT hallucinate!
        let mut hist = Vec::new();
        for &v in &[1i64, 2, 4, 8] {
            hist.push(200);
            for b in v.to_string().bytes() {
                hist.push(100 + (b - b'0') as i32);
            }
            hist.push(201);
        }
        assert!(predict_spans_core(&hist, 8, 1, 2, dec, enc).is_none());
    }

    #[test]
    fn pattern_spec_preserves_zero_padded_records_and_mid_splits() {
        let dec = |tid: i32| -> Option<String> {
            match tid {
                100..=109 => Some(((b'0' + (tid - 100) as u8) as char).to_string()),
                200 => Some("{\"id\":\"".to_string()),
                201 => Some("\"},".to_string()),
                _ => None,
            }
        };
        let enc = |s: &str| -> Option<Vec<i32>> {
            let mut out = Vec::new();
            for b in s.bytes() {
                if b.is_ascii_digit() {
                    out.push(100 + (b - b'0') as i32);
                } else {
                    return None;
                }
            }
            Some(out)
        };
        // 4 zero-padded records: "001", "002", "003", "004" -> next MUST be "005", "006" (NOT "5", "6")
        let mut hist = Vec::new();
        for i in 1..=4 {
            hist.push(200);
            for b in format!("{:03}", i).bytes() {
                hist.push(100 + (b - b'0') as i32);
            }
            hist.push(201);
        }
        let pred = predict_spans_core(&hist, 10, 1, 2, dec, enc).unwrap();
        assert_eq!(pred, vec![200, 100, 100, 105, 201, 200, 100, 100, 106, 201]);

        // Mid-number split boundary: tip ends with {"id":"00 -> must emit '5', '"},', ...
        hist.extend_from_slice(&[200, 100, 100]);
        let pred_mid = predict_spans_core(&hist, 7, 1, 2, dec, enc).unwrap();
        assert_eq!(pred_mid, vec![105, 201, 200, 100, 100, 106, 201]);

        // Single leading zero mid-split: tip ends with {"id":"0 -> must emit '0', '5', '"},', ...
        hist.pop();
        let pred_mid1 = predict_spans_core(&hist, 8, 1, 2, dec, enc).unwrap();
        assert_eq!(pred_mid1, vec![100, 105, 201, 200, 100, 100, 106, 201]);
    }

    #[test]
    fn pattern_spec_bails_before_double_minus_on_negative_countdown() {
        // Vocab: 100..=109 => '0'..='9', 200 => "v=-", 201 => ",", 202 => "-"
        let dec = |tid: i32| -> Option<String> {
            match tid {
                100..=109 => Some(((b'0' + (tid - 100) as u8) as char).to_string()),
                200 => Some("v=-".to_string()),
                201 => Some(",".to_string()),
                202 => Some("-".to_string()),
                _ => None,
            }
        };
        let enc = |s: &str| -> Option<Vec<i32>> {
            let mut out = Vec::new();
            for b in s.bytes() {
                if b.is_ascii_digit() {
                    out.push(100 + (b - b'0') as i32);
                } else if b == b'-' {
                    out.push(202);
                } else {
                    return None;
                }
            }
            Some(out)
        };
        // v=-3, v=-2, v=-1, v=-0 -> next arithmetic value would be -1 after "v=-" => MUST bail before "--1"!
        let mut hist = Vec::new();
        for d in [3, 2, 1, 0] {
            hist.push(200);
            hist.push(100 + d);
            hist.push(201);
        }
        assert!(predict_spans_core(&hist, 8, 1, 2, dec, enc).is_none());
    }
}
