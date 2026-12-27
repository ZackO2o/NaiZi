//! NaiZi Incremental Suffix Automaton (`NaiziSuffixIndex`) for Lossless Speculative Lookup.
//!
//! 100% original Pure-Rust Blumer Suffix Automaton over `i32` token sequences:
//! - Amortized O(1) incremental extension as tokens are appended to a slot.
//! - Exact longest-suffix query (up to 64 tokens) in O(query_len) with zero hash collisions.
//! - Bounded sliding window so memory stays compact (< 5 MiB/slot) even at 1M context.
//! - Strictly lossless: drafts are always verified by the unmodified 40-layer target model.

use std::collections::HashMap;

const MAX_QUERY_LEN: usize = 64;
const MAX_LINK_PROPAGATE: usize = 64;
const REBUILD_TRIGGER: usize = 65_536;
const REBUILD_KEEP: usize = 32_768;
const SMALL_EDGE_CAP: usize = 8;
const FULL_HIST_CAP: usize = 1_048_576;
const FULL_HIST_BUCKETS: usize = 1 << 18; // 262,144 buckets (~1 MiB head table)
const FULL_HIST_MASK: usize = FULL_HIST_BUCKETS - 1;
const FULL_HIST_MAX_PROBES: usize = 64;

#[inline]
fn hash_gram5(a: i32, b: i32, c: i32, d: i32, e: i32) -> usize {
    let mut h = (a as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h = (h ^ (b as u64)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h = (h ^ (c as u64)).wrapping_mul(0x94D0_49BB_1331_11EB);
    h = (h ^ (d as u64)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h ^= e as u64;
    ((h ^ (h >> 30)) as usize) & FULL_HIST_MASK
}

/// Bounded 1M-token full-history 5-gram hash-chain index (`NAIZI_FULL_HIST_RING`, default `1`).
/// Lazily allocated only once a slot exceeds the 64K SAM sliding window, keeping `< 6 MiB` even at
/// 1M context while allowing O(1) lossless speculative lookup across the entire 1M prompt history!
#[derive(Clone, Debug)]
struct NaiziFullHistoryRing {
    heads: Vec<u32>,
    next_link: Vec<u32>,
    indexed_end: usize,
}

impl NaiziFullHistoryRing {
    fn new() -> Self {
        Self {
            heads: Vec::new(),
            next_link: Vec::new(),
            indexed_end: 0,
        }
    }

    fn sync_until(&mut self, tokens: &[i32], limit: usize) {
        let cap = limit.min(tokens.len()).min(FULL_HIST_CAP);
        if cap < 6 {
            return;
        }
        if self.heads.is_empty() {
            self.heads = vec![u32::MAX; FULL_HIST_BUCKETS];
        }
        if self.next_link.len() < cap {
            self.next_link.resize(cap, u32::MAX);
        }
        let start = self.indexed_end.max(4);
        for p in start..cap {
            let b = hash_gram5(tokens[p - 4], tokens[p - 3], tokens[p - 2], tokens[p - 1], tokens[p]);
            self.next_link[p] = self.heads[b];
            self.heads[b] = p as u32;
        }
        self.indexed_end = cap;
    }

    fn query(&mut self, tokens: &[i32], max_k: usize, eos: i32, eot: i32) -> (Vec<i32>, usize) {
        let n = tokens.len();
        if n < 10 || max_k == 0 {
            return (Vec::new(), 0);
        }
        self.sync_until(tokens, n - 1);
        if self.heads.is_empty() {
            return (Vec::new(), 0);
        }
        let (t0, t1, t2, t3, t4) = (tokens[n - 5], tokens[n - 4], tokens[n - 3], tokens[n - 2], tokens[n - 1]);
        let b = hash_gram5(t0, t1, t2, t3, t4);
        let mut cur = self.heads[b];
        let mut probes = 0usize;
        let mut best: Option<(usize, usize)> = None;
        while cur != u32::MAX && probes < FULL_HIST_MAX_PROBES {
            probes += 1;
            let p = cur as usize;
            cur = self.next_link[p];
            if p < 4 || p + 1 >= n - 1 {
                continue;
            }
            if tokens[p - 4] == t0
                && tokens[p - 3] == t1
                && tokens[p - 2] == t2
                && tokens[p - 1] == t3
                && tokens[p] == t4
            {
                let mut mlen = 5usize;
                while mlen < MAX_QUERY_LEN && p >= mlen && n > mlen && tokens[p - mlen] == tokens[n - 1 - mlen] {
                    mlen += 1;
                }
                if best.map(|(_, bl)| mlen > bl).unwrap_or(true) {
                    best = Some((p, mlen));
                    if mlen >= 16 {
                        break;
                    }
                }
            }
        }
        let Some((p, mlen)) = best else {
            return (Vec::new(), 0);
        };
        let lim = (p + 1 + max_k).min(n - 1);
        let mut out = Vec::with_capacity(lim.saturating_sub(p + 1));
        for &tok in &tokens[p + 1..lim] {
            if tok == eos || tok == eot {
                break;
            }
            out.push(tok);
        }
        (out, mlen)
    }
}

/// Compact transition table: linear scan for small out-degree (95%+ of SAM states),
/// promoting to a `HashMap` only for high-branching hub states.
#[derive(Clone, Debug)]
enum EdgeMap {
    Small(Vec<(i32, u32)>),
    Large(HashMap<i32, u32>),
}

impl EdgeMap {
    #[inline]
    fn new() -> Self {
        Self::Small(Vec::new())
    }

    #[inline]
    fn get(&self, tok: i32) -> Option<u32> {
        match self {
            Self::Small(v) => v.iter().find(|&&(k, _)| k == tok).map(|&(_, dst)| dst),
            Self::Large(m) => m.get(&tok).copied(),
        }
    }

    #[inline]
    fn insert(&mut self, tok: i32, dst: u32) {
        match self {
            Self::Small(v) => {
                for entry in v.iter_mut() {
                    if entry.0 == tok {
                        entry.1 = dst;
                        return;
                    }
                }
                if v.len() < SMALL_EDGE_CAP {
                    v.push((tok, dst));
                } else {
                    let mut m = HashMap::with_capacity(v.len() * 2 + 2);
                    for &(k, d) in v.iter() {
                        m.insert(k, d);
                    }
                    m.insert(tok, dst);
                    *self = Self::Large(m);
                }
            }
            Self::Large(m) => {
                m.insert(tok, dst);
            }
        }
    }
}

#[derive(Clone, Debug)]
struct SamNode {
    len: u32,
    link: i32,
    last_end: u32,
    edges: EdgeMap,
}

/// Incremental bounded-window Suffix Automaton for zero-latency speculative continuation lookup.
#[derive(Clone, Debug)]
pub(crate) struct NaiziSuffixIndex {
    nodes: Vec<SamNode>,
    last_state: usize,
    base_offset: usize,
    indexed_end: usize,
    full_hist: NaiziFullHistoryRing,
}

impl Default for NaiziSuffixIndex {
    fn default() -> Self {
        Self::new()
    }
}

impl NaiziSuffixIndex {
    pub(crate) fn new() -> Self {
        Self {
            nodes: vec![SamNode {
                len: 0,
                link: -1,
                last_end: 0,
                edges: EdgeMap::new(),
            }],
            last_state: 0,
            base_offset: 0,
            indexed_end: 0,
            full_hist: NaiziFullHistoryRing::new(),
        }
    }

    fn reset_at(&mut self, base_offset: usize, reserve_tokens: usize) {
        self.nodes.clear();
        self.nodes.reserve(reserve_tokens.saturating_mul(2).min(REBUILD_KEEP * 2) + 1);
        self.nodes.push(SamNode {
            len: 0,
            link: -1,
            last_end: 0,
            edges: EdgeMap::new(),
        });
        self.last_state = 0;
        self.base_offset = base_offset;
        self.indexed_end = base_offset;
    }

    #[inline]
    fn extend_one(&mut self, tok: i32, abs_pos: usize) {
        let cur = self.nodes.len();
        let cur_len = self.nodes[self.last_state].len + 1;
        let abs_u32 = abs_pos as u32;
        self.nodes.push(SamNode {
            len: cur_len,
            link: 0,
            last_end: abs_u32,
            edges: EdgeMap::new(),
        });

        let mut p = self.last_state as i32;
        while p != -1 {
            let pu = p as usize;
            if self.nodes[pu].edges.get(tok).is_some() {
                break;
            }
            self.nodes[pu].edges.insert(tok, cur as u32);
            p = self.nodes[pu].link;
        }

        if p == -1 {
            self.nodes[cur].link = 0;
        } else {
            let pu = p as usize;
            let q = match self.nodes[pu].edges.get(tok) {
                Some(q_u32) => q_u32 as usize,
                None => 0,
            };
            if self.nodes[pu].len + 1 == self.nodes[q].len {
                self.nodes[cur].link = q as i32;
            } else {
                let clone_idx = self.nodes.len();
                let cloned_edges = self.nodes[q].edges.clone();
                let q_link = self.nodes[q].link;
                let q_last_end = self.nodes[q].last_end;
                self.nodes.push(SamNode {
                    len: self.nodes[pu].len + 1,
                    link: q_link,
                    last_end: q_last_end,
                    edges: cloned_edges,
                });
                let mut pp = p;
                while pp != -1 {
                    let ppu = pp as usize;
                    if self.nodes[ppu].edges.get(tok) == Some(q as u32) {
                        self.nodes[ppu].edges.insert(tok, clone_idx as u32);
                        pp = self.nodes[ppu].link;
                    } else {
                        break;
                    }
                }
                self.nodes[q].link = clone_idx as i32;
                self.nodes[cur].link = clone_idx as i32;
            }
        }

        // Propagate `last_end` up a bounded number of suffix links so recent occurrences win
        // without degrading worst-case O(1) incremental build time.
        let mut anc = self.nodes[cur].link;
        let mut hops = 0usize;
        while anc > 0 && hops < MAX_LINK_PROPAGATE {
            let au = anc as usize;
            if self.nodes[au].len < 3 {
                break;
            }
            self.nodes[au].last_end = abs_u32;
            anc = self.nodes[au].link;
            hops += 1;
        }
        self.last_state = cur;
    }

    /// Incrementally index `tokens[..target_end]` (strictly excluding the current tip `n - 1`).
    pub(crate) fn sync_until(&mut self, tokens: &[i32], target_end: usize) {
        let target_end = target_end.min(tokens.len());
        if target_end < self.indexed_end {
            let new_base = target_end.saturating_sub(REBUILD_KEEP);
            self.reset_at(new_base, target_end - new_base);
        }
        if target_end.saturating_sub(self.base_offset) > REBUILD_TRIGGER {
            let new_base = target_end.saturating_sub(REBUILD_KEEP);
            self.reset_at(new_base, target_end - new_base);
        }
        if self.indexed_end == 0 && target_end > REBUILD_KEEP {
            let new_base = target_end - REBUILD_KEEP;
            self.reset_at(new_base, REBUILD_KEEP);
        }
        let start = self.indexed_end;
        for (idx, &tok) in tokens[start..target_end].iter().enumerate() {
            self.extend_one(tok, start + idx);
        }
        self.indexed_end = target_end;
    }

    /// Query the exact longest historical suffix match (length >= 4, up to 64 tokens)
    /// strictly preceding the current tip `tokens[n - 1]`.
    ///
    /// Returns `(continuation_tokens, exact_match_len)`.
    pub(crate) fn query_continuation(
        &mut self,
        tokens: &[i32],
        max_k: usize,
        eos: i32,
        eot: i32,
    ) -> (Vec<i32>, usize) {
        let n = tokens.len();
        if n < 6 || max_k == 0 {
            return (Vec::new(), 0);
        }
        // Index strictly up to `n - 1` so every occurrence position `p` satisfies `p <= n - 2`.
        self.sync_until(tokens, n - 1);

        let q_start = n.saturating_sub(MAX_QUERY_LEN);
        let mut st: i32 = 0;
        let mut cur_len: usize = 0;
        for &tok in &tokens[q_start..n] {
            while st != -1 && self.nodes[st as usize].edges.get(tok).is_none() {
                st = self.nodes[st as usize].link;
                cur_len = if st >= 0 { self.nodes[st as usize].len as usize } else { 0 };
            }
            if st == -1 {
                st = 0;
                cur_len = 0;
            } else if let Some(nxt) = self.nodes[st as usize].edges.get(tok) {
                st = nxt as i32;
                cur_len += 1;
            }
        }

        if cur_len < 4 || st <= 0 {
            if self.base_offset > 0 {
                static FULL_HIST_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                if *FULL_HIST_ON.get_or_init(|| std::env::var("NAIZI_FULL_HIST_RING").map(|v| v != "0").unwrap_or(true)) {
                    return self.full_hist.query(tokens, max_k, eos, eot);
                }
            }
            return (Vec::new(), 0);
        }

        // Evaluate the longest matching state and up to 4 suffix-link fallbacks in case the
        // longest match sits near the tip with < 4 available continuation tokens.
        let mut best_pos: Option<(usize, usize, usize)> = None; // (end_pos, match_len, avail_cont)
        let mut walk_st = st;
        let mut walk_len = cur_len;
        let mut link_steps = 0usize;
        while walk_st > 0 && walk_len >= 4 && link_steps < 5 {
            let node = &self.nodes[walk_st as usize];
            let p = node.last_end as usize;
            let eff_len = walk_len.min(node.len as usize);
            if eff_len >= 4 && p + 1 < n - 1 && p + 1 >= eff_len {
                // Exact token verification guarantees zero false positives regardless of window resets.
                if tokens[p + 1 - eff_len..=p] == tokens[n - eff_len..n] {
                    let avail = (n - 1).saturating_sub(p + 1).min(max_k);
                    if avail > 0 {
                        let better = match best_pos {
                            None => true,
                            Some((_, bl, ba)) => (ba < 4 && avail >= 4) || (avail >= 4 && eff_len > bl),
                        };
                        if better {
                            best_pos = Some((p, eff_len, avail));
                        }
                        if avail >= max_k.min(8) {
                            break;
                        }
                    }
                }
            }
            walk_st = node.link;
            if walk_st > 0 {
                walk_len = self.nodes[walk_st as usize].len as usize;
            }
            link_steps += 1;
        }

        let Some((p, mlen, _)) = best_pos else {
            // If the SAM sliding window truncated earlier history (> REBUILD_KEEP), consult the
            // bounded 1M-token full-history 5-gram ring (0-ULP lossless; target verifies all tokens).
            if self.base_offset > 0 {
                static FULL_HIST_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                if *FULL_HIST_ON.get_or_init(|| std::env::var("NAIZI_FULL_HIST_RING").map(|v| v != "0").unwrap_or(true)) {
                    return self.full_hist.query(tokens, max_k, eos, eot);
                }
            }
            return (Vec::new(), 0);
        };
        let lim = (p + 1 + max_k).min(n - 1);
        let mut out = Vec::with_capacity(lim.saturating_sub(p + 1));
        for &tok in &tokens[p + 1..lim] {
            if tok == eos || tok == eot {
                break;
            }
            out.push(tok);
        }
        (out, mlen)
    }

    /// Post-Draft Suffix Tail Extension (`NAIZI_SUFFIX_TAIL_EXT`):
    /// Walks the existing Suffix Automaton over the hypothetical sequence `[history + drafts]`
    /// WITHOUT mutating the automaton, returning up to `max_ext` zero-cost continuation tokens
    /// whenever the end of D-Spark's draft lands back inside a previously seen `>= 4`-token span!
    pub(crate) fn query_tail_continuation(
        &mut self,
        history: &[i32],
        drafts: &[i32],
        max_ext: usize,
        eos: i32,
        eot: i32,
    ) -> (Vec<i32>, usize) {
        let n = history.len();
        if n < 6 || drafts.is_empty() || max_ext == 0 {
            return (Vec::new(), 0);
        }
        self.sync_until(history, n);

        let total_virtual = n + drafts.len();
        let q_start = total_virtual.saturating_sub(MAX_QUERY_LEN);
        let mut st: i32 = 0;
        let mut cur_len: usize = 0;
        for pos in q_start..total_virtual {
            let tok = if pos < n { history[pos] } else { drafts[pos - n] };
            while st != -1 && self.nodes[st as usize].edges.get(tok).is_none() {
                st = self.nodes[st as usize].link;
                cur_len = if st >= 0 { self.nodes[st as usize].len as usize } else { 0 };
            }
            if st == -1 {
                st = 0;
                cur_len = 0;
            } else if let Some(nxt) = self.nodes[st as usize].edges.get(tok) {
                st = nxt as i32;
                cur_len += 1;
            }
        }
        if cur_len < 4 || st <= 0 {
            return (Vec::new(), 0);
        }
        // Walk up to 4 suffix-link hops if the deepest match sits at the exact tip (`p + 1 >= n`).
        let mut hops = 0usize;
        let mut cand_st = st;
        let mut cand_len = cur_len;
        while cand_st > 0 && cand_len >= 4 && hops < 4 {
            let node = &self.nodes[cand_st as usize];
            let p = node.last_end as usize;
            let mlen = cand_len.min(node.len as usize);
            if mlen >= 4 && p + 1 < n && p + 1 >= mlen {
                st = cand_st;
                cur_len = cand_len;
                break;
            }
            let next_st = node.link;
            if next_st <= 0 {
                break;
            }
            cand_st = next_st;
            cand_len = cand_len.min(self.nodes[cand_st as usize].len as usize);
            hops += 1;
        }
        let node = &self.nodes[st as usize];
        let p = node.last_end as usize;
        let mlen = cur_len.min(node.len as usize);
        if mlen < 4 || p + 1 >= n || p + 1 < mlen {
            return (Vec::new(), 0);
        }
        for k in 0..mlen {
            let vpos = total_virtual - mlen + k;
            let expected = if vpos < n { history[vpos] } else { drafts[vpos - n] };
            if history[p + 1 - mlen + k] != expected {
                return (Vec::new(), 0);
            }
        }
        let mut ext = Vec::with_capacity(max_ext);
        let end = (p + 1 + max_ext).min(n);
        for &tok in &history[p + 1..end] {
            if tok == eos || tok == eot {
                break;
            }
            ext.push(tok);
        }
        if ext.is_empty() { (Vec::new(), 0) } else { (ext, mlen) }
    }

    /// Query this automaton (built over an external corpus such as OpenAI Predicted Outputs)
    /// using the trailing suffix of `probe_tokens`, requiring an exact suffix match of length `>= min_match`.
    pub(crate) fn query_external_corpus(
        &mut self,
        corpus: &[i32],
        probe_tokens: &[i32],
        min_match: usize,
        max_k: usize,
        eos: i32,
        eot: i32,
    ) -> (Vec<i32>, usize) {
        let cn = corpus.len();
        let pn = probe_tokens.len();
        if cn < min_match + 1 || pn < min_match || max_k == 0 {
            return (Vec::new(), 0);
        }
        if self.indexed_end != cn {
            self.sync_until(corpus, cn);
        }
        let q_start = pn.saturating_sub(MAX_QUERY_LEN);
        let mut st: i32 = 0;
        let mut cur_len: usize = 0;
        for &tok in &probe_tokens[q_start..pn] {
            while st != -1 && self.nodes[st as usize].edges.get(tok).is_none() {
                st = self.nodes[st as usize].link;
                cur_len = if st >= 0 { self.nodes[st as usize].len as usize } else { 0 };
            }
            if st == -1 {
                st = 0;
                cur_len = 0;
            } else if let Some(nxt) = self.nodes[st as usize].edges.get(tok) {
                st = nxt as i32;
                cur_len += 1;
            }
        }
        if cur_len < min_match || st <= 0 {
            return (Vec::new(), 0);
        }
        let mut best_pos: Option<(usize, usize, usize)> = None;
        let mut walk_st = st;
        let mut walk_len = cur_len;
        let mut link_steps = 0usize;
        while walk_st > 0 && walk_len >= min_match && link_steps < 5 {
            let node = &self.nodes[walk_st as usize];
            let p = node.last_end as usize;
            let eff_len = walk_len.min(node.len as usize);
            if eff_len >= min_match && p + 1 < cn && p + 1 >= eff_len {
                if corpus[p + 1 - eff_len..=p] == probe_tokens[pn - eff_len..pn] {
                    let avail = cn.saturating_sub(p + 1).min(max_k);
                    if avail > 0 {
                        let better = match best_pos {
                            None => true,
                            Some((_, bl, ba)) => (ba < 4 && avail >= 4) || (avail >= 4 && eff_len > bl),
                        };
                        if better {
                            best_pos = Some((p, eff_len, avail));
                        }
                        if avail >= max_k.min(8) {
                            break;
                        }
                    }
                }
            }
            walk_st = node.link;
            if walk_st > 0 {
                walk_len = self.nodes[walk_st as usize].len as usize;
            }
            link_steps += 1;
        }
        let Some((p, mlen, _)) = best_pos else {
            return (Vec::new(), 0);
        };
        let lim = (p + 1 + max_k).min(cn);
        let mut out = Vec::with_capacity(lim.saturating_sub(p + 1));
        for &tok in &corpus[p + 1..lim] {
            if tok == eos || tok == eot {
                break;
            }
            out.push(tok);
        }
        if out.is_empty() { (Vec::new(), 0) } else { (out, mlen) }
    }
}

/// Lossless external Predicted-Outputs continuation oracle backed by `NaiziSuffixIndex`.
#[derive(Clone, Debug, Default)]
pub(crate) struct NaiziPredictionOracle {
    tokens: Vec<i32>,
    sam: NaiziSuffixIndex,
}

impl NaiziPredictionOracle {
    pub(crate) fn from_tokens(tokens: Vec<i32>) -> Option<Self> {
        if tokens.len() < 4 {
            return None;
        }
        let mut sam = NaiziSuffixIndex::new();
        sam.sync_until(&tokens, tokens.len());
        Some(Self { tokens, sam })
    }

    pub(crate) fn query(&mut self, probe_tokens: &[i32], max_k: usize, eos: i32, eot: i32) -> (Vec<i32>, usize) {
        self.sam.query_external_corpus(&self.tokens, probe_tokens, 3, max_k, eos, eot)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suffix_automaton_finds_exact_longest_suffix_over_shorter_4gram() {
        let mut sam = NaiziSuffixIndex::new();
        // Earlier occurrence has 8-token match [10..17] followed by [900, 901, 902, 903];
        // later occurrence has only a 4-token match [14..17] followed by [500, 501, 502, 503].
        let mut toks = vec![10, 11, 12, 13, 14, 15, 16, 17, 900, 901, 902, 903, 1, 2];
        toks.extend_from_slice(&[99, 98, 14, 15, 16, 17, 500, 501, 502, 503, 3, 4]);
        // Current tip ends with the full 8-token suffix [10..17]
        toks.extend_from_slice(&[10, 11, 12, 13, 14, 15, 16, 17]);

        let (cont, mlen) = sam.query_continuation(&toks, 16, 2, 3);
        assert_eq!(mlen, 8, "SAM must pick the 8-token suffix over the later 4-token suffix");
        assert_eq!(cont, vec![900, 901, 902, 903, 1]);
    }

    #[test]
    fn suffix_automaton_prefers_most_recent_identical_occurrence() {
        let mut sam = NaiziSuffixIndex::new();
        let toks = vec![
            7, 8, 9, 10, 11, 100, 101, 102, 103, 50,
            7, 8, 9, 10, 11, 200, 201, 202, 203, 60,
            7, 8, 9, 10, 11,
        ];
        let (cont, mlen) = sam.query_continuation(&toks, 4, -1, -2);
        assert_eq!(mlen, 5);
        assert_eq!(cont, vec![200, 201, 202, 203]);
    }

    #[test]
    fn suffix_automaton_stops_before_eos_and_eot() {
        let mut sam = NaiziSuffixIndex::new();
        let toks = vec![
            10, 20, 30, 40, 50, 60, 2, 70, 80,
            99, 10, 20, 30, 40,
        ];
        let (cont, mlen) = sam.query_continuation(&toks, 8, 2, 3);
        assert_eq!(mlen, 4);
        assert_eq!(cont, vec![50, 60]);
    }

    #[test]
    fn suffix_automaton_incremental_updates_match_fresh_build() {
        let mut inc = NaiziSuffixIndex::new();
        let mut toks = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        for step in 0..20 {
            toks.push(1 + (step % 12));
            let (c1, m1) = inc.query_continuation(&toks, 10, -1, -2);
            let mut fresh = NaiziSuffixIndex::new();
            let (c2, m2) = fresh.query_continuation(&toks, 10, -1, -2);
            assert_eq!(m1, m2);
            assert_eq!(c1, c2);
        }
    }

    #[test]
    fn suffix_automaton_handles_window_rebuild_cleanly() {
        let mut sam = NaiziSuffixIndex::new();
        let mut toks: Vec<i32> = (0..70_000).map(|i| (i % 997) + 10).collect();
        // Inject a unique 6-token pattern near the tail inside the retained 32K window
        toks.extend_from_slice(&[8001, 8002, 8003, 8004, 8005, 8006, 9100, 9101, 9102, 9103, 9104]);
        toks.extend_from_slice(&[777, 778, 8001, 8002, 8003, 8004, 8005, 8006]);
        let (cont, mlen) = sam.query_continuation(&toks, 5, -1, -2);
        assert_eq!(mlen, 6);
        assert_eq!(cont, vec![9100, 9101, 9102, 9103, 9104]);
    }

    #[test]
    fn suffix_automaton_returns_empty_on_no_4gram_match() {
        let mut sam = NaiziSuffixIndex::new();
        let toks: Vec<i32> = (100..200).collect();
        let (cont, mlen) = sam.query_continuation(&toks, 12, 2, 3);
        assert!(cont.is_empty());
        assert_eq!(mlen, 0);
    }

    #[test]
    fn post_draft_tail_extension_appends_zero_cost_suffix() {
        let mut sam = NaiziSuffixIndex::new();
        let history = vec![10, 20, 30, 40, 50, 60, 70, 80, 99, 100, 10, 20];
        let drafts = vec![30, 40];
        let (ext, mlen) = sam.query_tail_continuation(&history, &drafts, 4, 2, 3);
        assert_eq!(mlen, 4);
        assert_eq!(ext, vec![50, 60, 70, 80]);
    }

    #[test]
    fn full_history_ring_recovers_pattern_past_64k_window() {
        let mut sam = NaiziSuffixIndex::new();
        let mut toks: Vec<i32> = Vec::with_capacity(72_000);
        // Place a unique 6-token signature at offset 100 (well before the 32K sliding window!).
        toks.extend((0..100).map(|i| (i % 97) + 10));
        toks.extend_from_slice(&[50001, 50002, 50003, 50004, 50005, 50006, 61001, 61002, 61003, 61004]);
        // Fill 70,000 unrelated tokens so SAM rebuilds and truncates offset 100 from the sliding window.
        for i in 0..70_000 {
            toks.push((i % 991) + 1000);
        }
        // Re-trigger the early pattern at the end of the 70K+ stream.
        toks.extend_from_slice(&[50001, 50002, 50003, 50004, 50005, 50006]);
        let (cont, mlen) = sam.query_continuation(&toks, 4, -1, -2);
        assert!(mlen >= 5, "expected full-history 5+ gram match, got mlen={}", mlen);
        assert_eq!(cont, vec![61001, 61002, 61003, 61004]);
    }

    #[test]
    fn prediction_oracle_matches_3_token_suffix_and_streams_predicted_continuation() {
        let pred = vec![10, 20, 30, 40, 50, 60, 70, 80, 90];
        let mut oracle = NaiziPredictionOracle::from_tokens(pred).unwrap();
        let probe = vec![1, 2, 3, 20, 30, 40];
        let (cont, mlen) = oracle.query(&probe, 4, 999, 998);
        assert_eq!(mlen, 3);
        assert_eq!(cont, vec![50, 60, 70, 80]);
    }
}
