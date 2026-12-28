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
    pub(crate) fn top_expected_close_tok(&self) -> Option<i32> {
        if self.scope_depth == 0 {
            return None;
        }
        let kind = self.scope_stack[self.scope_depth - 1] as usize;
        let tok = *self.learned_close_tok.get(kind)?;
        if tok >= 0 { Some(tok) } else { None }
    }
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
}
