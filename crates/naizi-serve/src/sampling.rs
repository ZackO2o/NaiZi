//! Per-slot generation state, unified top-k/top-p/Gumbel-Max sampling, and N-gram lookup.

use crate::types::{GenParams, TokenEvent, TokenLogprob, TOK_EOT, TOK_THINK_END, TOK_THINK_START};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use tokio::sync::mpsc;

/// Split loop-breaker telemetry counters (total + per-phase breakdown).
#[derive(Clone)]
pub(crate) struct LoopBreakCounters {
    pub(crate) total: Arc<AtomicU64>,
    pub(crate) thinking: Arc<AtomicU64>,
    pub(crate) answer: Arc<AtomicU64>,
    pub(crate) spiral: Arc<AtomicU64>,
}

/// Live closed-form throughput-optimal speculative draft-width controller (`NAIZI_DRAFT_WIDTH_GUARD`).
///
/// Tracks an unbiased geometric acceptance estimator strictly on D-Spark drafts (excluding Suffix
/// Automaton / SpecMem copy hits) where fully accepted short drafts never add false rejections,
/// and chooses `k` maximizing `(1 + p + ... + p^k) / verify_ms(k + 1)` with dwell hysteresis.
#[derive(Debug, Clone)]
pub(crate) struct NaiziDraftWidthGuard {
    acc_w: f64,
    rej_w: f64,
    cur_k: usize,
    dwell: u32,
}

impl NaiziDraftWidthGuard {
    pub(crate) fn new(k_max: usize) -> Self {
        Self {
            acc_w: 0.0,
            rej_w: 0.0,
            cur_k: k_max.max(2),
            dwell: 0,
        }
    }

    #[inline]
    pub(crate) fn expected_tokens(p: f64, k: usize) -> f64 {
        let mut tot = 1.0f64;
        let mut reach = 1.0f64;
        for _ in 0..k {
            reach *= p;
            tot += reach;
        }
        tot
    }

    /// Observe one completed D-Spark verification round (`is_lookup_hit == false`).
    pub(crate) fn observe_dspark(&mut self, accepted: usize, proposed: usize, k_max: usize, ver_ms_by_m: &[f32]) {
        if proposed == 0 || k_max <= 2 {
            return;
        }
        let acc = accepted.min(proposed);
        self.acc_w = 0.93 * self.acc_w + (acc as f64);
        // Unbiased geometric failure indicator: full acceptance on a short draft records ZERO rejection!
        self.rej_w = 0.93 * self.rej_w + if acc < proposed { 1.0 } else { 0.0 };
        self.dwell = self.dwell.saturating_add(1);
        if self.dwell < 10 {
            return;
        }
        let p = ((self.acc_w + 0.5) / (self.acc_w + self.rej_w + 1.0)).clamp(0.05, 0.98);
        let rate_at = |k: usize| -> f64 {
            let m = (k + 1).min(ver_ms_by_m.len().saturating_sub(1));
            let ms = (ver_ms_by_m.get(m).copied().unwrap_or(20.0).max(4.0)) as f64;
            Self::expected_tokens(p, k) / ms
        };
        let r_max = rate_at(k_max);
        let k_mid = 3usize.min(k_max);
        let k_short = 2usize.min(k_max);
        let r_mid = rate_at(k_mid);
        let r_short = rate_at(k_short);
        let best_short_k = if r_short >= r_mid { k_short } else { k_mid };
        let best_short_r = r_short.max(r_mid);
        // Strict asymmetric guard: only narrow on sustained low-acceptance prose (p < 0.35 && >= 22% win)
        // so structured/code/JSON streams never lose Chain-2 K=8 bursts!
        let next_k = if p < 0.35 && best_short_r > 1.22 * r_max {
            best_short_k
        } else {
            k_max
        };
        if next_k != self.cur_k {
            self.cur_k = next_k;
            self.dwell = 0;
        }
    }

    #[inline]
    pub(crate) fn current_k(&self, k_max: usize) -> usize {
        self.cur_k.clamp(2.min(k_max), k_max)
    }
}

pub(crate) struct ActiveSlot {
    pub(crate) slot_id: i32,
    pub(crate) all_tokens: Vec<i32>,
    pub(crate) prompt_len: usize,
    pub(crate) cached_tokens: usize,
    pub(crate) cache_salt: Option<String>,
    pub(crate) prompt_sig: u64,
    pub(crate) shared_prefix_len: Option<usize>,
    pub(crate) image_spans: Vec<(usize, std::sync::Arc<[u16]>)>,
    pub(crate) image_sigs: Vec<(usize, usize, u128)>,
    pub(crate) has_images: bool,
    pub(crate) prefill_pos: usize,
    pub(crate) yoco_swa_floor: usize,
    pub(crate) apos: i32,
    pub(crate) root_tok: i32,
    pub(crate) dspark_seeded: bool,
    pub(crate) generated_ids: Vec<i32>,
    pub(crate) phase_tok_start: usize,
    pub(crate) decoded_len: usize,
    pub(crate) decode_tok_anchor: usize,
    pub(crate) stop_tail: String,
    pub(crate) in_thinking: bool,
    pub(crate) force_close_think: bool,
    pub(crate) thinking_tokens: usize,
    pub(crate) params: GenParams,
    pub(crate) rng_state: u64,
    pub(crate) conf_calib: f32,
    // Incremental Suffix Automaton + Optional External Prediction Oracle + O(1) 4-gram/3-gram Lookup Index + TAGE-RAS
    pub(crate) suffix_idx: crate::suffix_automaton::NaiziSuffixIndex,
    pub(crate) tage_ras: crate::tage_ras::NaiziTageRas,
    pub(crate) prediction_oracle: Option<crate::suffix_automaton::NaiziPredictionOracle>,
    pub(crate) ngram4: std::collections::HashMap<u64, usize>,
    pub(crate) ngram3: std::collections::HashMap<u64, usize>,
    pub(crate) ngram_indexed_len: usize,
    pub(crate) accept_ema: f32,
    pub(crate) draft_width_guard: NaiziDraftWidthGuard,
    // Rejection-Posterior Feedback (`NAIZI_REJECT_FEEDBACK`): target tokens emitted past the last miss
    pub(crate) reject_hint_pos: i32,
    pub(crate) reject_hint_toks: [i32; 4],
    pub(crate) reject_hint_len: usize,
    pub(crate) json_grammar: Option<naizi_guard::JsonGrammarState>,
    pub(crate) tx: mpsc::UnboundedSender<TokenEvent>,
}

impl ActiveSlot {
    pub(crate) fn is_prefilling(&self) -> bool {
        self.prefill_pos < self.prompt_len
    }

    #[inline]
    pub(crate) fn hash_ngram4(a: i32, b: i32, c: i32, d: i32) -> u64 {
        let mut h = (a as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h = (h ^ (b as u64)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h = (h ^ (c as u64)).wrapping_mul(0x94D0_49BB_1331_11EB);
        h ^ (d as u64)
    }

    #[inline]
    pub(crate) fn hash_ngram3(a: i32, b: i32, c: i32) -> u64 {
        let mut h = (a as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h = (h ^ (b as u64)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^ (c as u64)
    }

    /// Record up to 4 target tokens produced past a rejected draft position (`0` GPU cost).
    #[inline]
    pub(crate) fn record_rejection_hints(&mut self, start_pos: i32, post_miss_target_toks: &[i32]) {
        let n = post_miss_target_toks.len().min(4);
        self.reject_hint_pos = start_pos;
        self.reject_hint_len = n;
        for i in 0..n {
            self.reject_hint_toks[i] = post_miss_target_toks[i];
        }
    }

    #[inline]
    pub(crate) fn clear_rejection_hints(&mut self) {
        self.reject_hint_len = 0;
    }

    /// Calibrated Bayesian confidence boost when next-step drafts agree with post-miss target outputs.
    /// Never alters target verification distribution (`KL = 0`).
    pub(crate) fn apply_rejection_posterior(
        &self,
        next_pos: i32,
        drafts: &[i32],
        confs: &mut [f32],
        tree_b0: i32,
        tree_b0_conf: &mut f32,
    ) {
        if self.reject_hint_len == 0 {
            return;
        }
        const OWN_BOOST: [f32; 4] = [0.070, 0.058, 0.046, 0.035];
        const ALT_BOOST: [f32; 4] = [0.120, 0.098, 0.078, 0.060];
        let n_d = drafts.len().min(confs.len()).min(4);
        for j in 0..n_d {
            let pos = next_pos + (j as i32);
            if pos >= self.reject_hint_pos {
                let off = (pos - self.reject_hint_pos) as usize;
                if off < self.reject_hint_len {
                    let hint = self.reject_hint_toks[off];
                    if drafts[j] == hint {
                        confs[j] = (confs[j] + OWN_BOOST[j]).min(0.94f32);
                    } else if j == 0 && tree_b0 >= 0 && tree_b0 == hint {
                        *tree_b0_conf = (*tree_b0_conf + ALT_BOOST[0]).min(0.48f32);
                    }
                }
            }
        }
    }

    /// Post-Draft Suffix Automaton tail continuation (`NAIZI_SUFFIX_TAIL_EXT`).
    pub(crate) fn lookup_post_draft_tail(&mut self, drafts: &[i32], max_ext: usize, eos: i32) -> (Vec<i32>, usize) {
        if let Some(ref mut oracle) = self.prediction_oracle {
            let mut probe = Vec::with_capacity(64);
            let hist_keep = self.all_tokens.len().min(64usize.saturating_sub(drafts.len()));
            probe.extend_from_slice(&self.all_tokens[self.all_tokens.len() - hist_keep..]);
            probe.extend_from_slice(drafts);
            let (pred_ext, pred_mlen) = oracle.query(&probe, max_ext, eos, TOK_EOT);
            if pred_mlen >= 3 && !pred_ext.is_empty() {
                return (pred_ext, pred_mlen);
            }
        }
        let (sam_ext, sam_mlen) = self.suffix_idx
            .query_tail_continuation(&self.all_tokens, drafts, max_ext, eos, TOK_EOT);
        if sam_mlen >= 3 && !sam_ext.is_empty() {
            return (sam_ext, sam_mlen);
        }
        let (tage_ext, tage_ord) = self.tage_ras.extend_after_draft(&self.all_tokens, drafts, max_ext, eos, TOK_EOT);
        if tage_ord >= 3 && !tage_ext.is_empty() {
            return (tage_ext, tage_ord);
        }
        (sam_ext, sam_mlen)
    }

    /// Incremental Suffix Automaton + External Prediction Oracle + O(1) 4-gram/3-gram continuation lookup.
    /// Returns `(continuation_tokens, high_conf_flag, matched_prefix_len)`.
    pub(crate) fn lookup_draft(&mut self, max_len: usize, eos: i32) -> (Vec<i32>, bool, usize) {
        let n = self.all_tokens.len();
        if n < 5 || max_len == 0 {
            return (Vec::new(), false, 0);
        }
        // 0. Highest-priority lossless oracle: OpenAI Predicted Outputs (`prediction` field)
        if let Some(ref mut oracle) = self.prediction_oracle {
            let (pred_cont, pred_mlen) = oracle.query(&self.all_tokens, max_len, eos, TOK_EOT);
            if pred_mlen >= 3 && !pred_cont.is_empty() {
                return (pred_cont, true, pred_mlen.max(8));
            }
        }
        // 1. Primary path: Exact Blumer Suffix Automaton (finds longest suffix up to 64 tokens, 0 collisions!)
        let (sam_cont, sam_mlen) = self.suffix_idx.query_continuation(&self.all_tokens, max_len, eos, TOK_EOT);
        if sam_mlen >= 4 && !sam_cont.is_empty() {
            return (sam_cont, true, sam_mlen);
        }
        // 2. Fallback: O(1) 3-gram/4-gram hash map (captures short 3-gram structural repeats)
        // Index all positions up to n - 2 so a match p_hit strictly precedes the current tip (n - 1)!
        let target_end = n - 1;
        let start_i = self.ngram_indexed_len.max(2);
        if start_i < target_end {
            //Cap indexed history to last 65536 tokens to keep O(1) map tiny & cache-hot even on 1M prompts!
            let lo = start_i.max(target_end.saturating_sub(65536));
            for i in lo..target_end {
                let k3 = Self::hash_ngram3(self.all_tokens[i - 2], self.all_tokens[i - 1], self.all_tokens[i]);
                self.ngram3.insert(k3, i);
                if i >= 3 {
                    let k4 = Self::hash_ngram4(
                        self.all_tokens[i - 3],
                        self.all_tokens[i - 2],
                        self.all_tokens[i - 1],
                        self.all_tokens[i],
                    );
                    self.ngram4.insert(k4, i);
                }
            }
            self.ngram_indexed_len = target_end;
        }

        let t0 = self.all_tokens[n - 4];
        let t1 = self.all_tokens[n - 3];
        let t2 = self.all_tokens[n - 2];
        let t3 = self.all_tokens[n - 1];

        let extract_cont = |p: usize, cap: usize| -> Vec<i32> {
            let mut out = Vec::with_capacity(cap);
            let lim = (p + 1 + cap).min(n - 1);
            for j in (p + 1)..lim {
                let tok = self.all_tokens[j];
                if tok == eos || tok == TOK_EOT {
                    break;
                }
                out.push(tok);
            }
            out
        };

        let mut hit4: Option<(usize, usize, Vec<i32>)> = None;
        let k4 = Self::hash_ngram4(t0, t1, t2, t3);
        if let Some(&p) = self.ngram4.get(&k4) {
            if p >= 3 && p + 1 < n - 1
                && self.all_tokens[p - 3] == t0
                && self.all_tokens[p - 2] == t1
                && self.all_tokens[p - 1] == t2
                && self.all_tokens[p] == t3
            {
                // Walk backwards to measure exact suffix match length (up to 16 tokens)
                let mut mlen = 4usize;
                while mlen < 16 && p >= mlen && n >= mlen + 1 && self.all_tokens[p - mlen] == self.all_tokens[n - 1 - mlen] {
                    mlen += 1;
                }
                let out4 = extract_cont(p, max_len);
                if !out4.is_empty() {
                    hit4 = Some((p, mlen, out4));
                }
            }
        }
        // Non-shadowing fallback: if 4-gram missed OR yielded a short (<4 tok) continuation near tail/EOS,
        // also check 3-gram and pick it when it provides a strictly longer continuation.
        let need_3gram = match &hit4 {
            None => true,
            Some((_, _, out4)) => out4.len() < 4 && max_len >= 4,
        };
        if need_3gram {
            let k3 = Self::hash_ngram3(t1, t2, t3);
            if let Some(&p3) = self.ngram3.get(&k3) {
                if p3 >= 2 && p3 + 1 < n - 1
                    && self.all_tokens[p3 - 2] == t1
                    && self.all_tokens[p3 - 1] == t2
                    && self.all_tokens[p3] == t3
                {
                    let out3 = extract_cont(p3, max_len.min(6));
                    let beats_4 = match &hit4 {
                        None => !out3.is_empty(),
                        Some((_, _, out4)) => out3.len() > out4.len(),
                    };
                    if beats_4 {
                        let high_conf = p3 >= self.prompt_len && out3.len() >= 5;
                        return (out3, high_conf, 3);
                    }
                }
            }
        }
        if let Some((_p, mlen, out4)) = hit4 {
            return (out4, true, mlen);
        }
        // 3. Fallback: Multi-order TAGE geometric predictor (captures 2..12-tok idioms & repeating JSON/code patterns)
        let (tage_cont, tage_ord) = self.tage_ras.query_chain(&self.all_tokens, max_len.min(8), 2, 2, eos, TOK_EOT);
        if tage_ord >= 3 && tage_cont.len() >= 3 {
            return (tage_cont, tage_ord >= 5, tage_ord);
        }
        if let Some(close_tok) = self.tage_ras.top_expected_close_tok() {
            let _ = close_tok;
        }
        (Vec::new(), false, 0)
    }

    #[inline]
    pub(crate) fn naizi_uniform_f64(seed: u64, abs_pos: usize, salt: u32) -> f64 {
        let mut z = seed
            .wrapping_add((abs_pos as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
            .wrapping_add((salt as u64).wrapping_mul(0xBF58_476D1CE4_E5B9));
        z ^= z >> 30;
        z = z.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z ^= z >> 27;
        z = z.wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (((z >> 11) as f64) + 0.5) * (1.0 / 9007199254740992.0)
    }

    #[inline]
    pub(crate) fn naizi_gumbel_noise(seed: u64, abs_pos: usize, tok_id: i32) -> f64 {
        // Stateless counter-based Gumbel-Max PRNG keyed purely by (seed, abs_pos, tok_id),
        // ensuring bit-identical draws across variable speculation widths and prefix caches.
        let mut z = seed
            .wrapping_add((abs_pos as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
            .wrapping_add((tok_id as u32 as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
        z ^= z >> 30;
        z = z.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z ^= z >> 27;
        z = z.wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let u = (((z >> 11) as f64) + 0.5) * (1.0 / 9007199254740992.0);
        -(-u.ln()).ln()
    }

    pub(crate) fn next_rand_f32(&mut self) -> f32 {
        //xorshift64*
        let mut x = self.rng_state;
        if x == 0 {
            x = 0x9E37_79B9_7F4A_7C15;
        }
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng_state = x;
        let v = x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40;
        (v as f32) / ((1u32 << 24) as f32)
    }

    pub(crate) fn sample_from_logits(&mut self, logits: &[f32], abs_pos: usize) -> i32 {
        let temp = self.params.temperature;
        let rep_pen = self.params.repetition_penalty;
        let apply_rep = (rep_pen - 1.0).abs() > 1e-3 && !self.generated_ids.is_empty();

        // Optional repetition penalty over the last 256 generated tokens (applied at most once per unique token)
        let penalized: Vec<f32>;
        let logits_ref: &[f32] = if apply_rep {
            let mut p = logits.to_vec();
            let start = self.generated_ids.len().saturating_sub(256);
            let mut seen: Vec<i32> = self.generated_ids[start..].to_vec();
            seen.sort_unstable();
            seen.dedup();
            for tid in seen {
                if let Some(v) = p.get_mut(tid as usize) {
                    if *v > 0.0 { *v /= rep_pen; } else { *v *= rep_pen; }
                }
            }
            penalized = p;
            &penalized
        } else {
            logits
        };

        if temp <= 0.01 {
            let mut best_i = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for (i, &v) in logits_ref.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best_i = i;
                }
            }
            return best_i as i32;
        }

        let inv_t = 1.0 / temp;
        let mut max_v = f32::NEG_INFINITY;
        for &v in logits_ref {
            if v > max_v {
                max_v = v;
            }
        }
        //Top-k=64 + Top-p nucleus sampling (fast O(V) single pass!)
        let mut top: Vec<(i32, f32, f32)> = Vec::with_capacity(128);
        let cutoff = max_v - 12.0 * temp; //exp(-12) < 6e-6
        for (i, &v) in logits_ref.iter().enumerate() {
            if v >= cutoff {
                top.push((i as i32, v, ((v - max_v) * inv_t).exp()));
            }
        }
        if top.is_empty() {
            return 0;
        }
        top.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let k_lim = self.params.top_k.clamp(1, 64);
        if top.len() > k_lim {
            top.truncate(k_lim);
        }
        let sum_all: f32 = top.iter().map(|x| x.2).sum();
        let top_p = self.params.top_p.clamp(0.01, 1.0);
        let mut cum = 0.0f32;
        let mut keep = top.len();
        for (idx, &(_, _, p)) in top.iter().enumerate() {
            cum += p / sum_all;
            if cum >= top_p {
                keep = idx + 1;
                break;
            }
        }
        top.truncate(keep.max(1));
        if self.params.seed != 0 {
            let seed = self.params.seed;
            let inv_td = 1.0 / (temp as f64);
            let max_vd = max_v as f64;
            let mut best_id = top[0].0;
            let mut best_score = f64::NEG_INFINITY;
            for &(id, v, _) in &top {
                let sc = ((v as f64) - max_vd) * inv_td + Self::naizi_gumbel_noise(seed, abs_pos, id);
                if sc > best_score || (sc == best_score && id < best_id) {
                    best_score = sc;
                    best_id = id;
                }
            }
            return best_id;
        }
        let sum_k: f32 = top.iter().map(|x| x.2).sum();
        let r = self.next_rand_f32() * sum_k;
        let mut acc = 0.0f32;
        for &(id, _, p) in &top {
            acc += p;
            if acc >= r {
                return id;
            }
        }
        top[0].0
    }

    /// Sample from Top-64 with optional RFC 8259 JSON Grammar Constraint (`response_format`).
    /// Zero overhead when `self.json_grammar` is `None` or while inside `<think>...</think>`.
    pub(crate) fn sample_from_top64_constrained(
        &mut self,
        pairs: &[(i32, f32)],
        abs_pos: usize,
        eos: i32,
        tokenizer: &tokenizers::Tokenizer,
    ) -> i32 {
        if !self.in_thinking {
            if let Some(ref g) = self.json_grammar {
                let mut allowed: Vec<(i32, f32)> = Vec::with_capacity(pairs.len());
                for &(id, logit) in pairs {
                    if id == eos || id == TOK_EOT {
                        if g.can_finish() {
                            allowed.push((id, logit));
                        }
                        continue;
                    }
                    if id < 0 {
                        continue;
                    }
                    if let Ok(piece) = tokenizer.decode(&[id as u32], true) {
                        if !piece.is_empty() && g.try_advance_str(&piece).is_some() {
                            allowed.push((id, logit));
                        }
                    }
                }
                if !allowed.is_empty() {
                    return self.sample_from_top64(&allowed, abs_pos);
                }
            }
        }
        self.sample_from_top64(pairs, abs_pos)
    }

    /// Exact lossless Top-64 constrained sampler for speculative verification (supports both
    /// RFC 8259 `json_grammar` and `repetition_penalty` with hypothetical accepted `extra_gen` tokens).
    pub(crate) fn sample_from_top64_spec_constrained(
        &mut self,
        pairs: &[(i32, f32)],
        abs_pos: usize,
        eos: i32,
        tokenizer: &tokenizers::Tokenizer,
        grammar: Option<&naizi_guard::JsonGrammarState>,
        in_thinking_sim: bool,
        extra_gen: &[i32],
    ) -> i32 {
        let rp = self.params.repetition_penalty;
        let apply_rp = (rp - 1.0).abs() > 1e-3 && (!self.generated_ids.is_empty() || !extra_gen.is_empty());
        let penalized: Vec<(i32, f32)>;
        let work_pairs: &[(i32, f32)] = if apply_rp {
            let start = self.generated_ids.len().saturating_sub(256);
            let mut seen: Vec<i32> = Vec::with_capacity((self.generated_ids.len() - start) + extra_gen.len());
            seen.extend_from_slice(&self.generated_ids[start..]);
            seen.extend_from_slice(extra_gen);
            seen.sort_unstable();
            seen.dedup();
            penalized = pairs
                .iter()
                .map(|&(id, raw_v)| {
                    if seen.binary_search(&id).is_ok() {
                        let v = if raw_v > 0.0 { raw_v / rp } else { raw_v * rp };
                        (id, v)
                    } else {
                        (id, raw_v)
                    }
                })
                .collect();
            &penalized
        } else {
            pairs
        };
        if !in_thinking_sim {
            if let Some(g) = grammar {
                let mut allowed: Vec<(i32, f32)> = Vec::with_capacity(work_pairs.len());
                for &(id, logit) in work_pairs {
                    if id == eos || id == TOK_EOT {
                        if g.can_finish() {
                            allowed.push((id, logit));
                        }
                        continue;
                    }
                    if id < 0 {
                        continue;
                    }
                    if let Ok(piece) = tokenizer.decode(&[id as u32], true) {
                        if !piece.is_empty() && g.try_advance_str(&piece).is_some() {
                            allowed.push((id, logit));
                        }
                    }
                }
                if !allowed.is_empty() {
                    return self.sample_from_top64(&allowed, abs_pos);
                }
            }
        }
        self.sample_from_top64(work_pairs, abs_pos)
    }

    /// Sample from full vocabulary logits with optional RFC 8259 JSON Grammar Constraint (`response_format`).
    pub(crate) fn sample_from_logits_constrained(
        &mut self,
        logits: &[f32],
        abs_pos: usize,
        eos: i32,
        tokenizer: &tokenizers::Tokenizer,
    ) -> i32 {
        if !self.in_thinking && self.json_grammar.is_some() {
            let rp = self.params.repetition_penalty;
            let apply_rp = (rp - 1.0).abs() > 1e-3 && !self.generated_ids.is_empty();
            let mut seen_sorted: Vec<i32> = if apply_rp {
                let start = self.generated_ids.len().saturating_sub(256);
                let mut v = self.generated_ids[start..].to_vec();
                v.sort_unstable();
                v.dedup();
                v
            } else {
                Vec::new()
            };
            let mut top64: Vec<(i32, f32)> = Vec::with_capacity(64);
            for (i, &raw_v) in logits.iter().enumerate() {
                if !raw_v.is_finite() {
                    continue;
                }
                let v = if apply_rp && seen_sorted.binary_search(&(i as i32)).is_ok() {
                    if raw_v > 0.0 { raw_v / rp } else { raw_v * rp }
                } else {
                    raw_v
                };
                if top64.len() < 64 {
                    top64.push((i as i32, v));
                    if top64.len() == 64 {
                        top64.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    }
                } else if v > top64[63].1 {
                    top64[63] = (i as i32, v);
                    let mut j = 63;
                    while j > 0 && top64[j].1 > top64[j - 1].1 {
                        top64.swap(j, j - 1);
                        j -= 1;
                    }
                }
            }
            seen_sorted.clear();
            top64.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            // Check Top-64 first (fast path); if 0 of Top-64 satisfy the JSON schema, scan full vocab
            // rather than silently falling back to unconstrained sampling.
            if let Some(ref g) = self.json_grammar {
                let mut allowed: Vec<(i32, f32)> = Vec::with_capacity(64);
                for &(id, logit) in &top64 {
                    if id == eos || id == TOK_EOT {
                        if g.can_finish() {
                            allowed.push((id, logit));
                        }
                        continue;
                    }
                    if id >= 0 {
                        if let Ok(piece) = tokenizer.decode(&[id as u32], true) {
                            if !piece.is_empty() && g.try_advance_str(&piece).is_some() {
                                allowed.push((id, logit));
                            }
                        }
                    }
                }
                if !allowed.is_empty() {
                    return self.sample_from_top64(&allowed, abs_pos);
                }
                let mut best_id: Option<i32> = None;
                let mut best_v = f32::NEG_INFINITY;
                for (i, &raw_v) in logits.iter().enumerate() {
                    if !raw_v.is_finite() || raw_v <= best_v {
                        continue;
                    }
                    let id = i as i32;
                    let ok = if id == eos || id == TOK_EOT {
                        g.can_finish()
                    } else if let Ok(piece) = tokenizer.decode(&[id as u32], true) {
                        !piece.is_empty() && g.try_advance_str(&piece).is_some()
                    } else {
                        false
                    };
                    if ok {
                        best_v = raw_v;
                        best_id = Some(id);
                    }
                }
                if let Some(id) = best_id {
                    return id;
                }
            }
            return self.sample_from_top64(&top64, abs_pos);
        }
        self.sample_from_logits(logits, abs_pos)
    }

    /// Top-64 nucleus sampler with stateless Gumbel-Max tie-breaking (bit-identical to `sample_from_logits` when `repetition_penalty == 1.0`).
    pub(crate) fn sample_from_top64(&mut self, pairs: &[(i32, f32)], abs_pos: usize) -> i32 {
        let temp = self.params.temperature;
        if pairs.is_empty() {
            return 0;
        }
        if temp <= 0.01 {
            let mut best_id = pairs[0].0;
            let mut best_v = pairs[0].1;
            for &(id, v) in &pairs[1..] {
                if v > best_v || (v == best_v && id < best_id) {
                    best_v = v;
                    best_id = id;
                }
            }
            return best_id;
        }
        let inv_t = 1.0 / temp;
        let mut max_v = f32::NEG_INFINITY;
        for &(_, v) in pairs {
            if v > max_v {
                max_v = v;
            }
        }
        let cutoff = max_v - 12.0 * temp;
        let mut top: Vec<(i32, f32, f32)> = Vec::with_capacity(pairs.len().min(128));
        for &(id, v) in pairs {
            if v >= cutoff {
                top.push((id, v, ((v - max_v) * inv_t).exp()));
            }
        }
        if top.is_empty() {
            return pairs[0].0;
        }
        top.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let k_lim = self.params.top_k.clamp(1, 64);
        if top.len() > k_lim {
            top.truncate(k_lim);
        }
        let sum_all: f32 = top.iter().map(|x| x.2).sum();
        let top_p = self.params.top_p.clamp(0.01, 1.0);
        let mut cum = 0.0f32;
        let mut keep = top.len();
        for (idx, &(_, _, p)) in top.iter().enumerate() {
            cum += p / sum_all;
            if cum >= top_p {
                keep = idx + 1;
                break;
            }
        }
        top.truncate(keep.max(1));
        if self.params.seed != 0 {
            let seed = self.params.seed;
            let inv_td = 1.0 / (temp as f64);
            let max_vd = max_v as f64;
            let mut best_id = top[0].0;
            let mut best_score = f64::NEG_INFINITY;
            for &(id, v, _) in &top {
                let sc = ((v as f64) - max_vd) * inv_td + Self::naizi_gumbel_noise(seed, abs_pos, id);
                if sc > best_score || (sc == best_score && id < best_id) {
                    best_score = sc;
                    best_id = id;
                }
            }
            return best_id;
        }
        let sum_k: f32 = top.iter().map(|x| x.2).sum();
        let r = self.next_rand_f32() * sum_k;
        let mut acc = 0.0f32;
        for &(id, _, p) in &top {
            acc += p;
            if acc >= r {
                return id;
            }
        }
        top[0].0
    }

    /// Compute exact normalized target nucleus distribution `p(id)` from Top-64 logits.
    pub(crate) fn target_top64_probs(&self, pairs: &[(i32, f32)]) -> Vec<(i32, f64)> {
        if pairs.is_empty() {
            return vec![(0, 1.0)];
        }
        let temp = self.params.temperature;
        if temp <= 0.01 {
            let mut best_id = pairs[0].0;
            let mut best_v = pairs[0].1;
            for &(id, v) in &pairs[1..] {
                if v > best_v || (v == best_v && id < best_id) {
                    best_v = v;
                    best_id = id;
                }
            }
            return vec![(best_id, 1.0)];
        }
        let inv_t = 1.0 / (temp as f64);
        let mut max_v = f32::NEG_INFINITY;
        for &(_, v) in pairs {
            if v > max_v {
                max_v = v;
            }
        }
        let cutoff = max_v - 12.0 * temp;
        let mut top: Vec<(i32, f32, f64)> = Vec::with_capacity(pairs.len().min(64));
        for &(id, v) in pairs {
            if v >= cutoff {
                let w = (((v - max_v) as f64) * inv_t).exp();
                top.push((id, v, w));
            }
        }
        if top.is_empty() {
            return vec![(pairs[0].0, 1.0)];
        }
        top.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let k_lim = self.params.top_k.clamp(1, 64);
        if top.len() > k_lim {
            top.truncate(k_lim);
        }
        let sum_all: f64 = top.iter().map(|x| x.2).sum();
        let top_p = (self.params.top_p as f64).clamp(0.01, 1.0);
        let mut cum = 0.0f64;
        let mut keep = top.len();
        if sum_all > 0.0 {
            for (idx, &(_, _, w)) in top.iter().enumerate() {
                cum += w / sum_all;
                if cum >= top_p {
                    keep = idx + 1;
                    break;
                }
            }
        }
        top.truncate(keep.max(1));
        let sum_k: f64 = top.iter().map(|x| x.2).sum();
        if sum_k <= 0.0 {
            return vec![(top[0].0, 1.0)];
        }
        top.into_iter().map(|(id, _, w)| (id, w / sum_k)).collect()
    }

    /// 100% Mathematically Unbiased Exact Maximal Coupling (EMC) speculative verification step.
    ///
    /// Given target Top-64 logits `target_top64`, proposed draft token `draft_tok`, and draft's
    /// normalized Top-32 proposal probabilities `draft_top32_q` (or empty slice for deterministic
    /// point-mass proposals such as lossless N-gram / SpecMem lookup):
    /// - Accepts `draft_tok` with probability `min(1, p(draft_tok) / q(draft_tok))` (achieving
    ///   the theoretical global maximum acceptance `sum_y min(p(y), q(y)) = 1 - TV(p, q)`).
    /// - On rejection, samples from the exact residual `r(y) = max(0, p(y) - q(y)) / Z`.
    /// - Marginal output distribution is provably identical to `p` (`min(p,q) + max(0,p-q) = p`).
    pub(crate) fn verify_emc_step(
        &mut self,
        target_top64: &[(i32, f32)],
        draft_tok: i32,
        draft_top32_q: &[(i32, f32)],
        abs_pos: usize,
        branch_salt: u32,
    ) -> (bool, i32) {
        if self.params.temperature <= 0.01 {
            let best = self.sample_from_top64(target_top64, abs_pos);
            return (best == draft_tok, best);
        }
        let p = self.target_top64_probs(target_top64);
        let p_x = p.iter().find(|&&(id, _)| id == draft_tok).map(|&(_, v)| v).unwrap_or(0.0);
        let is_point_mass = draft_top32_q.is_empty();
        let q_x = if is_point_mass {
            1.0f64
        } else {
            draft_top32_q
                .iter()
                .find(|&&(id, _)| id == draft_tok)
                .map(|&(_, v)| (v as f64).max(0.0))
                .unwrap_or(0.0)
        };

        let r_acc = if self.params.seed != 0 {
            Self::naizi_uniform_f64(self.params.seed, abs_pos, 0x51A7_0001u32 ^ branch_salt)
        } else {
            self.next_rand_f32() as f64
        };
        if q_x > 0.0 && r_acc * q_x <= p_x {
            return (true, draft_tok);
        }

        // Rejected: sample exact residual r(y) proportional to max(0, p(y) - q(y))
        let mut rem_sum = 0.0f64;
        let mut rem: Vec<(i32, f64)> = Vec::with_capacity(p.len());
        for &(id, pv) in &p {
            let qv = if is_point_mass {
                if id == draft_tok { 1.0f64 } else { 0.0f64 }
            } else {
                draft_top32_q
                    .iter()
                    .find(|&&(qid, _)| qid == id)
                    .map(|&(_, v)| (v as f64).max(0.0))
                    .unwrap_or(0.0)
            };
            let diff = (pv - qv).max(0.0);
            if diff > 0.0 {
                rem_sum += diff;
                rem.push((id, diff));
            }
        }
        let r_res = if self.params.seed != 0 {
            Self::naizi_uniform_f64(self.params.seed, abs_pos, 0x51A7_0002u32 ^ branch_salt)
        } else {
            self.next_rand_f32() as f64
        };
        if rem_sum > 1e-12 {
            let target_r = r_res * rem_sum;
            let mut acc = 0.0f64;
            for &(id, w) in &rem {
                acc += w;
                if acc >= target_r {
                    return (false, id);
                }
            }
            if let Some(&(last_id, _)) = rem.last() {
                return (false, last_id);
            }
        }
        // Degenerate numeric tie (p == q to 1e-12): draw directly from p
        let mut acc = 0.0f64;
        for &(id, pv) in &p {
            acc += pv;
            if acc >= r_res {
                return (false, id);
            }
        }
        (false, p[0].0)
    }

    #[inline]
    pub(crate) fn effective_thinking_cap(&self) -> usize {
        if self.params.max_thinking_tokens > 0 {
            self.params.max_thinking_tokens
        } else {
            // Spontaneous `<think>` when enable_thinking=false: enforce strict cap and preserve final answer budget.
            let reserve = (self.params.max_tokens / 4)
                .max(48)
                .min(self.params.max_tokens.saturating_sub(1));
            let cap = self.params.max_tokens.saturating_sub(reserve).min(256);
            cap.max(16.min(cap))
        }
    }

    /// Remaining thinking tokens before `TOK_THINK_END` must be injected (`None` if not in `<think>`).
    /// Used by speculative planning so multi-token verify never overshoots `max_thinking_tokens`.
    #[inline]
    pub(crate) fn remaining_thinking_budget(&self) -> Option<usize> {
        if !self.in_thinking {
            return None;
        }
        if self.force_close_think {
            return Some(0);
        }
        Some(self.effective_thinking_cap().saturating_sub(self.thinking_tokens))
    }

    /// Returns true if the slot should force-inject `TOK_THINK_END` on the next uncommitted token
    /// (covers budgeted reasoning caps, spontaneous `<think>` overflow, and fuzzy repetition spirals).
    #[inline]
    pub(crate) fn should_force_close_thinking(&self) -> bool {
        if !self.in_thinking {
            return false;
        }
        if self.force_close_think {
            return true;
        }
        self.thinking_tokens >= self.effective_thinking_cap()
    }

    ///O(1) incremental BPE tail decode using a 1-token prefix anchor (eliminates O(N^2) full-sequence re-decode!).
    #[inline]
    fn decode_incremental_tail(&self, tokenizer: &tokenizers::Tokenizer) -> (String, usize) {
        let ids = &self.generated_ids;
        let anchor = self.decode_tok_anchor.min(ids.len());
        if anchor == 0 {
            return (decode_visible_text(ids, tokenizer), 0);
        }
        // Keep 1 visible prefix token before `anchor` so any BPE/Metaspace spacing rule is 100% preserved
        let mut p_idx = anchor;
        while p_idx > 0 {
            p_idx -= 1;
            let t = ids[p_idx];
            if t != TOK_THINK_START && t != TOK_THINK_END {
                let prefix_str = decode_visible_text(&ids[p_idx..anchor], tokenizer);
                let full_tail = decode_visible_text(&ids[p_idx..], tokenizer);
                return (full_tail, prefix_str.len());
            }
        }
        (decode_visible_text(&ids[anchor..], tokenizer), 0)
    }

    #[inline]
    fn append_stop_tail(&mut self, s: &str) {
        if self.params.stop.is_empty() || s.is_empty() {
            return;
        }
        self.stop_tail.push_str(s);
        let max_keep = self.params.stop.iter().map(|x| x.len()).max().unwrap_or(0).saturating_add(64);
        if self.stop_tail.len() > max_keep * 2 {
            let mut cut = self.stop_tail.len().saturating_sub(max_keep);
            while cut < self.stop_tail.len() && !self.stop_tail.is_char_boundary(cut) {
                cut += 1;
            }
            self.stop_tail.drain(..cut);
        }
    }

/// Exact full-vocabulary FP64 log-softmax for OpenAI `logprobs` + `top_logprobs` auditing (exact ΔNLL / KL!).
pub(crate) fn compute_token_logprob(logits: &[f32], chosen_id: i32, top_k: usize) -> TokenLogprob {
    if logits.is_empty() {
        return TokenLogprob { logprob: 0.0, top_logprobs: Vec::new() };
    }
    let mut max_z = f32::NEG_INFINITY;
    for &z in logits {
        if z.is_finite() && z > max_z {
            max_z = z;
        }
    }
    if !max_z.is_finite() {
        return TokenLogprob { logprob: 0.0, top_logprobs: Vec::new() };
    }
    let max_z64 = max_z as f64;
    let mut sum_exp = 0.0f64;
    for &z in logits {
        if z.is_finite() {
            sum_exp += ((z as f64) - max_z64).exp();
        }
    }
    let lse = max_z64 + sum_exp.max(1e-300).ln();
    let chosen_z = logits.get(chosen_id as usize).copied().unwrap_or(f32::NEG_INFINITY);
    let chosen_lp = if chosen_z.is_finite() { ((chosen_z as f64) - lse) as f32 } else { -100.0f32 };
    let k = top_k.min(20);
    let mut top: Vec<(i32, f32)> = Vec::with_capacity(k);
    if k > 0 {
        for (i, &z) in logits.iter().enumerate() {
            if !z.is_finite() {
                continue;
            }
            if top.len() < k {
                top.push((i as i32, z));
                if top.len() == k {
                    top.sort_by(|a, b| b.1.total_cmp(&a.1));
                }
            } else if z > top[k - 1].1 {
                top[k - 1] = (i as i32, z);
                let mut pos = k - 1;
                while pos > 0 && top[pos].1 > top[pos - 1].1 {
                    top.swap(pos, pos - 1);
                    pos -= 1;
                }
            }
        }
        top.sort_by(|a, b| b.1.total_cmp(&a.1));
        for pair in &mut top {
            pair.1 = ((pair.1 as f64) - lse) as f32;
        }
    }
    TokenLogprob { logprob: chosen_lp, top_logprobs: top }
}

    ///Emit a newly accepted token, returning true if the sequence finished (EOS/max_tokens/stop/loop/disconnected).
    pub(crate) fn emit_token(
        &mut self,
        tok: i32,
        eos: i32,
        max_ctx: usize,
        tokenizer: &tokenizers::Tokenizer,
        loop_breaks: &LoopBreakCounters,
    ) -> bool {
        self.emit_token_with_logprob(tok, eos, max_ctx, tokenizer, loop_breaks, None)
    }

    pub(crate) fn emit_token_with_logprob(
        &mut self,
        tok: i32,
        eos: i32,
        max_ctx: usize,
        tokenizer: &tokenizers::Tokenizer,
        loop_breaks: &LoopBreakCounters,
        mut logprob: Option<TokenLogprob>,
    ) -> bool {
        if self.tx.is_closed() {
            return true;
        }
        if !self.params.ignore_eos && (tok == eos || tok == TOK_EOT) {
            //Flush any pending clean UTF-8 suffix before Done (never emit U+FFFD!)
            let (tail_text, prefix_bytes) = self.decode_incremental_tail(tokenizer);
            let start = prefix_bytes + self.decoded_len;
            if tail_text.len() > start && tail_text.is_char_boundary(start) {
                let tail = tail_text[start..].replace('\u{fffd}', "");
                if !tail.is_empty() {
                    let _ = self.tx.send(TokenEvent::Token {
                        _token_id: tok,
                        text_delta: tail,
                        is_reasoning: self.in_thinking,
                        logprob: logprob.take(),
                    });
                }
                self.decoded_len = tail_text.len().saturating_sub(prefix_bytes);
            }
            let _ = self.tx.send(TokenEvent::Done {
                finish_reason: "stop".to_string(),
                prompt_tokens: self.prompt_len,
                completion_tokens: self.generated_ids.len(),
                cached_tokens: self.cached_tokens,
            });
            return true;
        }

        if tok == TOK_THINK_START {
            // Flush any clean pending visible text before transitioning into `<think>`
            let (prev_text, prefix_bytes) = self.decode_incremental_tail(tokenizer);
            let start = prefix_bytes + self.decoded_len;
            if prev_text.len() > start && prev_text.is_char_boundary(start) {
                let tail = prev_text[start..].replace('\u{fffd}', "");
                if !tail.is_empty() {
                    let _ = self.tx.send(TokenEvent::Token {
                        _token_id: tok,
                        text_delta: tail,
                        is_reasoning: self.in_thinking,
                        logprob: logprob.take(),
                    });
                }
            }
            // Prevent unbounded `<think>`/`</think>` oscillation after thinking budget exhaustion
            let recent_reopens = self
                .generated_ids
                .iter()
                .rev()
                .take(8)
                .filter(|&&t| t == TOK_THINK_START)
                .count();
            if self.thinking_tokens >= self.effective_thinking_cap() && recent_reopens >= 2 {
                loop_breaks.thinking.fetch_add(1, Ordering::Relaxed);
                let _ = self.tx.send(TokenEvent::Done {
                    finish_reason: "stop".to_string(),
                    prompt_tokens: self.prompt_len,
                    completion_tokens: self.generated_ids.len(),
                    cached_tokens: self.cached_tokens,
                });
                return true;
            }
            self.in_thinking = true;
            self.force_close_think = false;
            self.generated_ids.push(tok);
            self.all_tokens.push(tok);
            self.phase_tok_start = self.generated_ids.len();
            self.decode_tok_anchor = self.generated_ids.len();
            self.decoded_len = 0;
            if self.generated_ids.len() >= self.params.max_tokens || self.all_tokens.len() >= max_ctx {
                let _ = self.tx.send(TokenEvent::Done {
                    finish_reason: "length".to_string(),
                    prompt_tokens: self.prompt_len,
                    completion_tokens: self.generated_ids.len(),
                    cached_tokens: self.cached_tokens,
                });
                return true;
            }
            return false;
        }
        if tok == TOK_THINK_END {
            // Flush any clean pending reasoning text before closing think mode
            let (prev_text, prefix_bytes) = self.decode_incremental_tail(tokenizer);
            let start = prefix_bytes + self.decoded_len;
            if prev_text.len() > start && prev_text.is_char_boundary(start) {
                let tail = prev_text[start..].replace('\u{fffd}', "");
                if !tail.is_empty() {
                    let _ = self.tx.send(TokenEvent::Token {
                        _token_id: tok,
                        text_delta: tail,
                        is_reasoning: true,
                        logprob: logprob.take(),
                    });
                }
            }
            self.in_thinking = false;
            self.force_close_think = false;
            self.generated_ids.push(tok);
            self.all_tokens.push(tok);
            self.phase_tok_start = self.generated_ids.len();
            self.decode_tok_anchor = self.generated_ids.len();
            self.decoded_len = 0;
            self.stop_tail.clear();
            if self.generated_ids.len() >= self.params.max_tokens || self.all_tokens.len() >= max_ctx {
                let _ = self.tx.send(TokenEvent::Done {
                    finish_reason: "length".to_string(),
                    prompt_tokens: self.prompt_len,
                    completion_tokens: self.generated_ids.len(),
                    cached_tokens: self.cached_tokens,
                });
                return true;
            }
            return false;
        }

        if self.in_thinking {
            self.thinking_tokens += 1;
        }
        self.generated_ids.push(tok);
        self.all_tokens.push(tok);

        let (tail_text, prefix_bytes) = self.decode_incremental_tail(tokenizer);
        let mut start = prefix_bytes + self.decoded_len;
        if start > tail_text.len() || !tail_text.is_char_boundary(start) {
            let mut safe = start.min(tail_text.len());
            while safe > prefix_bytes && !tail_text.is_char_boundary(safe) {
                safe -= 1;
            }
            start = safe;
            self.decoded_len = start.saturating_sub(prefix_bytes);
        }

        // Check user stop strings BEFORE advancing past stop text (earliest match, including mid-token matches).
        if !self.params.stop.is_empty() {
            let pending = &tail_text[start..];
            let mut check_buf = String::with_capacity(self.stop_tail.len() + pending.len());
            check_buf.push_str(&self.stop_tail);
            check_buf.push_str(pending);
            let mut earliest_pos: Option<usize> = None;
            for st in &self.params.stop {
                if st.is_empty() {
                    continue;
                }
                if let Some(pos) = check_buf.find(st.as_str()) {
                    earliest_pos = Some(match earliest_pos {
                        Some(cur) => cur.min(pos),
                        None => pos,
                    });
                }
            }
            if let Some(prefix_end) = earliest_pos {
                let emitted_len = self.stop_tail.len();
                if prefix_end > emitted_len && check_buf.is_char_boundary(prefix_end) {
                    let pre = check_buf[emitted_len..prefix_end].replace('\u{fffd}', "");
                    if !pre.is_empty() {
                        let _ = self.tx.send(TokenEvent::Token {
                            _token_id: tok,
                            text_delta: pre,
                            is_reasoning: self.in_thinking,
                            logprob: logprob.take(),
                        });
                    }
                }
                self.decode_tok_anchor = self.generated_ids.len();
                self.decoded_len = 0;
                let _ = self.tx.send(TokenEvent::Done {
                    finish_reason: "stop".to_string(),
                    prompt_tokens: self.prompt_len,
                    completion_tokens: self.generated_ids.len(),
                    cached_tokens: self.cached_tokens,
                });
                return true;
            }
        }

        //Ironclad UTF-8 Multibyte Streaming + Multi-Token Stop-String Prefix Holdback:
        //Hold back trailing incomplete U+FFFD bytes AND any trailing strict prefix of a user stop string
        //so neither garbled UTF-8 nor partial stop markers (e.g. "[END_MARKER") ever leak to the client!
        let mut delta = String::new();
        let mut fully_flushed = false;
        if tail_text.len() > start {
            let raw_slice = &tail_text[start..];
            let mut clean = raw_slice.trim_end_matches('\u{fffd}');
            if !self.params.stop.is_empty() && !clean.is_empty() {
                let mut hold_bytes = 0usize;
                for st in &self.params.stop {
                    if st.len() <= 1 { continue; }
                    let max_k = (st.len() - 1).min(clean.len());
                    for k in (1..=max_k).rev() {
                        if st.is_char_boundary(k) && clean.is_char_boundary(clean.len() - k) && clean.ends_with(&st[..k]) {
                            hold_bytes = hold_bytes.max(k);
                            break;
                        }
                    }
                }
                if hold_bytes > 0 {
                    clean = &clean[..clean.len() - hold_bytes];
                }
            }
            if !clean.is_empty() {
                fully_flushed = clean.len() == raw_slice.len();
                delta = if clean.contains('\u{fffd}') {
                    clean.replace('\u{fffd}', "")
                } else {
                    clean.to_string()
                };
                self.decoded_len += clean.len();
            }
        }
        if fully_flushed {
            self.decode_tok_anchor = self.generated_ids.len();
            self.decoded_len = 0;
        }

        // Advance JSON grammar state directly on the emitted token piece before stop-string/UTF-8 holdback
        // so grammar tracking stays 1:1 synchronized with `sample_from_top64_constrained` even during holdback.
        if !self.in_thinking && tok >= 0 && tok != eos && tok != TOK_EOT {
            if let Some(ref mut g) = self.json_grammar {
                if let Ok(piece) = tokenizer.decode(&[tok as u32], true) {
                    if !piece.is_empty() {
                        if let Some(nxt) = g.try_advance_str(&piece) {
                            *g = nxt;
                        }
                    }
                }
            }
        }

        if !delta.is_empty() {
            if !self.in_thinking {
                self.tage_ras.observe_piece(tok, &delta);
            }
            self.append_stop_tail(&delta);
            let _ = self.tx.send(TokenEvent::Token {
                _token_id: tok,
                text_delta: delta,
                is_reasoning: self.in_thinking,
                logprob: logprob.take(),
            });
        }

        // Anti-infinite-repetition guard (scoped to current phase so thinking-phase history
        // never falsely kills visible tokens after `</think>`; fuzzy spiral forced-close inside
        // `<think>` is intentionally disabled so deep multi-step reasoning / SVG / redaction
        // code is never prematurely truncated!).
        if !(self.in_thinking && self.force_close_think) {
            let phase_start = self.phase_tok_start.min(self.generated_ids.len());
            let phase_ids = &self.generated_ids[phase_start..];
            if naizi_guard::should_break_repetition_loop(
                phase_ids,
                self.in_thinking,
                self.params.max_tokens,
            ) {
                loop_breaks.total.fetch_add(1, Ordering::Relaxed);
                if self.in_thinking {
                    loop_breaks.thinking.fetch_add(1, Ordering::Relaxed);
                    eprintln!(
                        "[NaiZi Guard] loop_break phase=thinking slot={} think_toks={} total_gen={} action=force_close_think",
                        self.slot_id,
                        self.thinking_tokens,
                        self.generated_ids.len()
                    );
                    // Force-exit thinking on next token so model recovers cleanly with a final answer!
                    self.force_close_think = true;
                } else {
                    loop_breaks.answer.fetch_add(1, Ordering::Relaxed);
                    eprintln!(
                        "[NaiZi Guard] loop_break phase=answer slot={} total_gen={} action=stop",
                        self.slot_id,
                        self.generated_ids.len()
                    );
                    let flush_start = prefix_bytes + self.decoded_len;
                    if !fully_flushed && tail_text.len() > flush_start && tail_text.is_char_boundary(flush_start) {
                        let tail = tail_text[flush_start..].replace('\u{fffd}', "");
                        if !tail.is_empty() {
                            let _ = self.tx.send(TokenEvent::Token {
                                _token_id: tok,
                                text_delta: tail,
                                is_reasoning: false,
                                logprob: logprob.take(),
                            });
                        }
                        self.decode_tok_anchor = self.generated_ids.len();
                        self.decoded_len = 0;
                    }
                    let _ = self.tx.send(TokenEvent::Done {
                        finish_reason: "stop".to_string(),
                        prompt_tokens: self.prompt_len,
                        completion_tokens: self.generated_ids.len(),
                        cached_tokens: self.cached_tokens,
                    });
                    return true;
                }
            } else if self.in_thinking
                && ((self.thinking_tokens >= 1024
                    && naizi_guard::has_fuzzy_thinking_spiral(phase_ids, 512, 64))
                    || (self.thinking_tokens >= 448
                        && (self.thinking_tokens & 15) == 0
                        && {
                            let tail_lo = phase_ids.len().saturating_sub(480);
                            let decoded_think = decode_visible_text(&phase_ids[tail_lo..], tokenizer);
                            naizi_guard::has_word_trigram_soft_loop(&decoded_think)
                        }))
            {
                loop_breaks.total.fetch_add(1, Ordering::Relaxed);
                loop_breaks.spiral.fetch_add(1, Ordering::Relaxed);
                eprintln!(
                    "[NaiZi Guard] loop_break phase=thinking_spiral slot={} think_toks={} total_gen={} action=force_close_think",
                    self.slot_id,
                    self.thinking_tokens,
                    self.generated_ids.len()
                );
                self.force_close_think = true;
            }
        }

        if self.generated_ids.len() >= self.params.max_tokens || self.all_tokens.len() >= max_ctx {
            let flush_start = prefix_bytes + self.decoded_len;
            if !fully_flushed && tail_text.len() > flush_start && tail_text.is_char_boundary(flush_start) {
                let tail = tail_text[flush_start..].replace('\u{fffd}', "");
                if !tail.is_empty() {
                    let _ = self.tx.send(TokenEvent::Token {
                        _token_id: tok,
                        text_delta: tail,
                        is_reasoning: self.in_thinking,
                        logprob: logprob.take(),
                    });
                }
                self.decode_tok_anchor = self.generated_ids.len();
                self.decoded_len = 0;
            }
            let _ = self.tx.send(TokenEvent::Done {
                finish_reason: "length".to_string(),
                prompt_tokens: self.prompt_len,
                completion_tokens: self.generated_ids.len(),
                cached_tokens: self.cached_tokens,
            });
            return true;
        }
        false
    }
}

pub(crate) fn decode_visible_text(ids: &[i32], tokenizer: &tokenizers::Tokenizer) -> String {
    let u32_ids: Vec<u32> = ids
        .iter()
        .copied()
        .filter(|&t| t != TOK_THINK_START && t != TOK_THINK_END)
        .map(|t| t as u32)
        .collect();
    tokenizer.decode(&u32_ids, true).unwrap_or_default()
}

#[inline]
pub(crate) fn common_prefix_len(a: &[i32], b: &[i32]) -> usize {
    let lim = a.len().min(b.len());
    let mut i = 0usize;
    while i < lim && a[i] == b[i] {
        i += 1;
    }
    i
}

#[inline]
pub(crate) fn est_kv_pages_for_tokens(toks: usize) -> usize {
    if toks == 0 {
        return 0;
    }
    ((toks + 511) / 512) + 3 * ((((toks + 1) / 2) + 511) / 512)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn common_prefix_len_and_kv_page_estimation() {
        assert_eq!(common_prefix_len(&[1, 2, 3, 4], &[1, 2, 9, 4]), 2);
        assert_eq!(common_prefix_len(&[], &[1, 2]), 0);
        assert_eq!(est_kv_pages_for_tokens(0), 0);
        assert!(est_kv_pages_for_tokens(1024) >= 5);
    }

    #[test]
    fn gumbel_noise_is_deterministic_per_seed_and_position() {
        let a = ActiveSlot::naizi_gumbel_noise(42, 10, 123);
        let b = ActiveSlot::naizi_gumbel_noise(42, 10, 123);
        let c = ActiveSlot::naizi_gumbel_noise(42, 11, 123);
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert!(a.is_finite());
    }

    fn make_test_slot(temperature: f32, rep_pen: f32) -> ActiveSlot {
        let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
        ActiveSlot {
            slot_id: 0,
            all_tokens: vec![10, 20, 30, 40, 50, 60, 70, 10, 20, 30, 40],
            prompt_len: 11,
            cached_tokens: 0,
            cache_salt: None,
            prompt_sig: 1,
            shared_prefix_len: None,
            image_spans: Vec::new(),
            image_sigs: Vec::new(),
            has_images: false,
            prefill_pos: 11,
            yoco_swa_floor: 0,
            apos: 11,
            root_tok: 40,
            dspark_seeded: false,
            generated_ids: vec![50],
            phase_tok_start: 0,
            decoded_len: 0,
            decode_tok_anchor: 0,
            stop_tail: String::new(),
            in_thinking: false,
            force_close_think: false,
            thinking_tokens: 0,
            params: GenParams {
                max_tokens: 64,
                max_thinking_tokens: 128,
                temperature,
                top_p: 0.95,
                top_k: 40,
                repetition_penalty: rep_pen,
                stop: Vec::new(),
                seed: 7,
                explicit_seed: true,
                start_in_thinking: false,
                json_mode: None,
                json_schema: None,
                logprobs: false,
                top_logprobs: 0,
                ignore_eos: false,
                prompt_echo_logprobs: false,
                lora_scale_q8: 0,
            },
            rng_state: 7,
            conf_calib: 0.0,
            suffix_idx: crate::suffix_automaton::NaiziSuffixIndex::new(),
            tage_ras: crate::tage_ras::NaiziTageRas::new(),
            prediction_oracle: None,
            ngram4: std::collections::HashMap::new(),
            ngram3: std::collections::HashMap::new(),
            ngram_indexed_len: 0,
            accept_ema: 2.0,
            draft_width_guard: NaiziDraftWidthGuard::new(5),
            reject_hint_pos: 0,
            reject_hint_toks: [-1; 4],
            reject_hint_len: 0,
            json_grammar: None,
            tx,
        }
    }

    #[test]
    fn sample_from_top64_greedy_and_seeded_gumbel_max_are_deterministic() {
        let mut s = make_test_slot(0.0, 1.0);
        // Greedy picks highest logit, breaking ties deterministically toward smaller token ID
        assert_eq!(s.sample_from_top64(&[(50, 9.0f32), (99, 8.5f32), (12, 9.0f32)], 12), 12);

        // Seeded Gumbel-Max at T=0.8 is strictly reproducible for identical (seed, abs_pos, pairs)
        let mut s_a = make_test_slot(0.8, 1.0);
        let mut s_b = make_test_slot(0.8, 1.0);
        let pairs = [(50, 5.0f32), (99, 4.9f32), (12, 4.8f32), (77, 4.7f32)];
        assert_eq!(s_a.sample_from_top64(&pairs, 12), s_b.sample_from_top64(&pairs, 12));
    }

    #[test]
    fn ngram4_lookup_proposes_exact_continuation_from_prompt() {
        let mut s = make_test_slot(0.0, 1.0);
        let (draft, is_4gram, mlen) = s.lookup_draft(3, 1);
        assert!(is_4gram);
        assert!(mlen >= 4);
        assert_eq!(draft, vec![50, 60, 70]);
    }

    #[test]
    fn longest_suffix_lookup_measures_6plus_token_repeat() {
        let mut s = make_test_slot(0.0, 1.0);
        s.all_tokens = vec![10, 20, 30, 40, 50, 60, 70, 80, 90, 99, 10, 20, 30, 40, 50, 60];
        s.ngram4.clear();
        s.ngram3.clear();
        s.ngram_indexed_len = 0;
        let (draft, is_4gram, mlen) = s.lookup_draft(5, 1);
        assert!(is_4gram);
        assert_eq!(mlen, 6);
        assert_eq!(draft, vec![70, 80, 90, 99, 10]);
    }

    fn tiny_json_tokenizer() -> tokenizers::Tokenizer {
        let json = r#"{
            "version": "1.0",
            "model": {
                "type": "WordLevel",
                "vocab": {"<unk>":0,"<eos>":1,"Sure":2,"{":3,"}":4,"\"a\"":5,":":6,"1":7},
                "unk_token": "<unk>"
            },
            "pre_tokenizer": {"type": "Whitespace"}
        }"#;
        tokenizers::Tokenizer::from_bytes(json.as_bytes()).unwrap()
    }

    #[test]
    fn json_constrained_top64_filters_illegal_tokens_and_gates_eos() {
        let tok = tiny_json_tokenizer();
        let mut s = make_test_slot(0.0, 1.0);
        s.json_grammar = Some(naizi_guard::JsonGrammarState::new(true));
        // Token 2 ("Sure") and token 1 (<eos>) have higher logits than token 3 ("{"),
        // but JSON grammar MUST force "{"!
        let picked = s.sample_from_top64_constrained(&[(2, 10.0), (1, 9.5), (3, 1.0)], 12, 1, &tok);
        assert_eq!(picked, 3);
    }

    #[test]
    fn json_constrained_allows_free_sampling_while_inside_thinking() {
        let tok = tiny_json_tokenizer();
        let mut s = make_test_slot(0.0, 1.0);
        s.in_thinking = true;
        s.json_grammar = Some(naizi_guard::JsonGrammarState::new(true));
        // While thinking, prose token 2 ("Sure") is NOT constrained by JSON grammar
        let picked = s.sample_from_top64_constrained(&[(2, 10.0), (3, 1.0)], 12, 1, &tok);
        assert_eq!(picked, 2);
    }

    #[test]
    fn json_constrained_allows_eos_only_after_complete_object() {
        let tok = tiny_json_tokenizer();
        let mut s = make_test_slot(0.0, 1.0);
        let done_g = naizi_guard::JsonGrammarState::new(true).try_advance_str("{}").unwrap();
        s.json_grammar = Some(done_g);
        // Once "{}" is complete, <eos> (1) IS legal while "Sure" (2) is rejected!
        let picked = s.sample_from_top64_constrained(&[(2, 10.0), (1, 5.0)], 12, 1, &tok);
        assert_eq!(picked, 1);
    }

    #[test]
    fn coupled_gumbel_max_is_unbiased_and_maximizes_acceptance() {
        // Target logits at T=0.6: p = softmax([3.0, 2.7, 2.3, 1.8] / 0.6)
        let target = [(10, 3.0f32), (20, 2.7f32), (30, 2.3f32), (40, 1.8f32)];
        // Slightly perturbed draft logits (realistic 3L DSpark divergence)
        let draft = [(10, 2.95f32), (20, 2.74f32), (30, 2.28f32), (40, 1.82f32)];
        let temp = 0.6f32;
        let inv_t = 1.0 / temp;
        let max_v = 3.0f32;
        let raw_w: Vec<f64> = target.iter().map(|&(_, v)| (((v - max_v) * inv_t) as f64).exp()).collect();
        let sum_w: f64 = raw_w.iter().sum();
        let exact_p: Vec<f64> = raw_w.iter().map(|w| w / sum_w).collect();

        let n_trials = 10_000usize;
        let mut counts = [0usize; 4];
        let mut coupled_matches = 0usize;
        let mut greedy_matches = 0usize;
        for t in 0..n_trials {
            let mut s_t = make_test_slot(temp, 1.0);
            let mut s_d = make_test_slot(temp, 1.0);
            s_t.params.seed = (t as u64) + 1;
            s_d.params.seed = (t as u64) + 1;
            let xt = s_t.sample_from_top64(&target, 100 + t);
            let xd = s_d.sample_from_top64(&draft, 100 + t);
            if xt == xd {
                coupled_matches += 1;
            }
            if xt == 10 {
                greedy_matches += 1;
            }
            let idx = match xt { 10 => 0, 20 => 1, 30 => 2, _ => 3 };
            counts[idx] += 1;
        }
        // Verify 100% unbiased empirical distribution within 2% of exact softmax p_T
        for i in 0..4 {
            let emp = (counts[i] as f64) / (n_trials as f64);
            assert!(
                (emp - exact_p[i]).abs() < 0.02,
                "bucket {} empirical {:.4} vs exact {:.4}",
                i, emp, exact_p[i]
            );
        }
        // Verify Coupled Gumbel-Max vastly beats greedy drafting (>90% vs ~48%)!
        assert!(coupled_matches > (n_trials * 9) / 10, "coupled_matches={}", coupled_matches);
        assert!(coupled_matches > greedy_matches + n_trials / 3);
    }

    #[test]
    fn exact_maximal_coupling_is_unbiased_and_hits_theoretical_supremum() {
        // High-entropy prose-like T=1.0, top_k=20 distribution with realistic 3L DSpark divergence
        let target: Vec<(i32, f32)> = (0..10)
            .map(|i| (100 + i as i32, 3.0f32 - 0.25f32 * (i as f32)))
            .collect();
        let draft_logits: Vec<(i32, f32)> = [
            (100, 2.70), (101, 2.85), (102, 2.40), (103, 2.35), (104, 2.05),
            (105, 1.75), (106, 1.40), (107, 1.35), (108, 1.10), (109, 0.70),
        ]
        .to_vec();

        let mut s_ref = make_test_slot(1.0, 1.0);
        s_ref.params.top_k = 20;
        s_ref.params.top_p = 1.0;
        let exact_p = s_ref.target_top64_probs(&target);
        let exact_q_f64 = s_ref.target_top64_probs(&draft_logits);
        let q_f32: Vec<(i32, f32)> = exact_q_f64.iter().map(|&(id, v)| (id, v as f32)).collect();
        let theory_acc: f64 = exact_p
            .iter()
            .map(|&(id, pv)| {
                let qv = exact_q_f64.iter().find(|&&(qid, _)| qid == id).map(|&(_, v)| v).unwrap_or(0.0);
                pv.min(qv)
            })
            .sum();

        let n_trials = 20_000usize;
        let mut counts = [0usize; 10];
        let mut emc_accepts = 0usize;
        for t in 0..n_trials {
            let mut s = make_test_slot(1.0, 1.0);
            s.params.top_k = 20;
            s.params.top_p = 1.0;
            s.params.seed = (t as u64) + 1;
            // Sample draft token x ~ q using GPU-equivalent uniform CDF
            let u = ActiveSlot::naizi_uniform_f64(s.params.seed, 200 + t, 0x3A5B_0000);
            let mut cdf = 0.0f64;
            let mut draft_tok = q_f32[0].0;
            for &(id, qv) in &q_f32 {
                cdf += qv as f64;
                if cdf >= u {
                    draft_tok = id;
                    break;
                }
            }
            let (acc, out_tok) = s.verify_emc_step(&target, draft_tok, &q_f32, 200 + t, 0);
            if acc {
                emc_accepts += 1;
            }
            counts[(out_tok - 100) as usize] += 1;
        }
        // 1. Verify 100% unbiased marginal distribution (< 1.2% max bucket error over 20k trials)
        for (i, &(_, ep)) in exact_p.iter().enumerate() {
            let emp = (counts[i] as f64) / (n_trials as f64);
            assert!(
                (emp - ep).abs() < 0.012,
                "EMC bucket {} empirical {:.4} vs exact {:.4}",
                i, emp, ep
            );
        }
        // 2. Verify acceptance hits the mathematical global supremum sum(min(p, q))!
        let emp_acc = (emc_accepts as f64) / (n_trials as f64);
        assert!(
            (emp_acc - theory_acc).abs() < 0.015,
            "EMC acceptance {:.4} vs theoretical supremum {:.4}",
            emp_acc, theory_acc
        );
    }

    #[test]
    fn compute_token_logprob_is_exact_normalized_log_softmax() {
        let logits = vec![1.0f32, 3.0, 2.0, -5.0];
        let lp = ActiveSlot::compute_token_logprob(&logits, 1, 3);
        let sum_e = (1.0f64).exp() + (3.0f64).exp() + (2.0f64).exp() + (-5.0f64).exp();
        let expected_1 = (3.0f64 - sum_e.ln()) as f32;
        assert!((lp.logprob - expected_1).abs() < 1e-6);
        assert_eq!(lp.top_logprobs.len(), 3);
        assert_eq!(lp.top_logprobs[0].0, 1);
        assert_eq!(lp.top_logprobs[1].0, 2);
        assert_eq!(lp.top_logprobs[2].0, 0);
        assert!((lp.top_logprobs[0].1 - expected_1).abs() < 1e-6);
    }

    #[test]
    fn rejection_posterior_boosts_matching_primary_and_branch_b() {
        let mut s = make_test_slot(0.0, 1.0);
        s.record_rejection_hints(20, &[101, 202, 303]);
        let mut confs = [0.60f32, 0.55, 0.50];
        let mut b0_conf = 0.15f32;
        s.apply_rejection_posterior(20, &[101, 999, 303], &mut confs, 202, &mut b0_conf);
        assert!(confs[0] > 0.65f32);
        assert!((confs[1] - 0.55f32).abs() < 1e-6);
        assert!(confs[2] > 0.54f32);
        let mut confs2 = [0.60f32];
        let mut b0_conf2 = 0.15f32;
        s.apply_rejection_posterior(20, &[888], &mut confs2, 101, &mut b0_conf2);
        assert!(b0_conf2 > 0.25f32);
    }

    #[test]
    fn draft_width_guard_shrinks_on_low_prose_accept_and_recovers_on_code_burst() {
        // Simulated GB10 verify curve: M=1..7 (19ms base + 2.2ms/token -> strong prose savings at K=2)
        let ver_ms = [19.0f32, 19.0, 21.2, 23.4, 25.6, 27.8, 30.0, 32.2];
        let mut g = NaiziDraftWidthGuard::new(5);
        // Low-accept prose (0 accepted out of 5): stays wide for first 9 rounds, shrinks at round 10
        for _ in 0..9 {
            g.observe_dspark(0, 5, 5, &ver_ms);
        }
        assert_eq!(g.current_k(5), 5);
        g.observe_dspark(0, 5, 5, &ver_ms);
        assert!(g.current_k(5) <= 3);

        // Full acceptance on short drafts records 0 rejections -> cleanly recovers back to K=5!
        for _ in 0..32 {
            let k = g.current_k(5);
            g.observe_dspark(k, k, 5, &ver_ms);
        }
        assert_eq!(g.current_k(5), 5);
    }

    #[test]
    fn remaining_thinking_budget_clamps_speculation_without_overshoot() {
        let mut s = make_test_slot(0.0, 1.0);
        s.params.max_tokens = 4096;
        s.params.max_thinking_tokens = 640;
        s.in_thinking = false;
        assert_eq!(s.remaining_thinking_budget(), None);

        s.in_thinking = true;
        s.thinking_tokens = 637;
        assert_eq!(s.remaining_thinking_budget(), Some(3));
        assert!(!s.should_force_close_thinking());

        s.thinking_tokens = 640;
        assert_eq!(s.remaining_thinking_budget(), Some(0));
        assert!(s.should_force_close_thinking());

        s.thinking_tokens = 100;
        s.force_close_think = true;
        assert_eq!(s.remaining_thinking_budget(), Some(0));
        assert!(s.should_force_close_thinking());
    }
}
