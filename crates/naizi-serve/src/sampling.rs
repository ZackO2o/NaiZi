//! Per-slot generation state, unified top-k/top-p/Gumbel-Max sampling, and N-gram lookup.

use crate::types::{GenParams, TokenEvent, TOK_EOT, TOK_THINK_END, TOK_THINK_START};
use std::sync::atomic::{AtomicU64, Ordering};
use tokio::sync::mpsc;

pub(crate) struct ActiveSlot {
    pub(crate) slot_id: i32,
    pub(crate) all_tokens: Vec<i32>,
    pub(crate) prompt_len: usize,
    pub(crate) shared_prefix_len: Option<usize>,
    pub(crate) image_spans: Vec<(usize, Vec<u16>)>,
    pub(crate) has_images: bool,
    pub(crate) prefill_pos: usize,
    pub(crate) yoco_swa_floor: usize,
    pub(crate) apos: i32,
    pub(crate) root_tok: i32,
    pub(crate) dspark_seeded: bool,
    pub(crate) generated_ids: Vec<i32>,
    pub(crate) decoded_len: usize,
    pub(crate) in_thinking: bool,
    pub(crate) force_close_think: bool,
    pub(crate) thinking_tokens: usize,
    pub(crate) params: GenParams,
    pub(crate) rng_state: u64,
    pub(crate) conf_calib: f32,
    //O(1) Incremental 4-gram & 3-gram Prompt/Output Lookup Index (0.0ms draft fastpath!)
    pub(crate) ngram4: std::collections::HashMap<u64, usize>,
    pub(crate) ngram3: std::collections::HashMap<u64, usize>,
    pub(crate) ngram_indexed_len: usize,
    pub(crate) accept_ema: f32,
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

    ///O(1) incremental prompt+output n-gram index update + exact lossless continuation lookup!
    pub(crate) fn lookup_draft(&mut self, max_len: usize, eos: i32) -> (Vec<i32>, bool) {
        let n = self.all_tokens.len();
        if n < 5 || max_len == 0 {
            return (Vec::new(), false);
        }
        //Index all positions up to n - 2 so a match p_hit strictly precedes the current tip (n - 1)!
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

        let mut hit_pos: Option<(usize, bool)> = None;
        let k4 = Self::hash_ngram4(t0, t1, t2, t3);
        if let Some(&p) = self.ngram4.get(&k4) {
            if p >= 3 && p + 1 < n - 1
                && self.all_tokens[p - 3] == t0
                && self.all_tokens[p - 2] == t1
                && self.all_tokens[p - 1] == t2
                && self.all_tokens[p] == t3
            {
                hit_pos = Some((p, true));
            }
        }
        if hit_pos.is_none() {
            let k3 = Self::hash_ngram3(t1, t2, t3);
            if let Some(&p) = self.ngram3.get(&k3) {
                if p >= 2 && p + 1 < n - 1
                    && self.all_tokens[p - 2] == t1
                    && self.all_tokens[p - 1] == t2
                    && self.all_tokens[p] == t3
                {
                    hit_pos = Some((p, false));
                }
            }
        }
        if let Some((p, is_4gram)) = hit_pos {
            let mut out = Vec::with_capacity(max_len);
            let lim = (p + 1 + max_len).min(n - 1);
            for j in (p + 1)..lim {
                let tok = self.all_tokens[j];
                if tok == eos || tok == TOK_EOT {
                    break;
                }
                out.push(tok);
            }
            return (out, is_4gram);
        }
        (Vec::new(), false)
    }

    #[inline]
    pub(crate) fn naizi_gumbel_noise(seed: u64, abs_pos: usize, tok_id: i32) -> f64 {
        //NaiZi Stateless Gumbel-Max Stateless Counter-Based Gumbel-Max PRNG
        //Keyed purely by (seed, abs_pos, tok_id) -> 100% bit-identical across variable k_use & prefix cache!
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

        //Optional light repetition penalty over last 256 generated tokens
        let penalized: Vec<f32>;
        let logits_ref: &[f32] = if apply_rep {
            let mut p = logits.to_vec();
            let start = self.generated_ids.len().saturating_sub(256);
            for &tid in &self.generated_ids[start..] {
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
                    if let Ok(piece) = tokenizer.decode(&[id as u32], false) {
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

    ///+ Gumbel-Max: Exact Top-64 Nucleus Sampler (100% bit-identical to sample_from_logits!)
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

    ///+ Gumbel-Max: Exact Coupled Gumbel-Max (when seed!=0) or exact Rejection Sampling on Top-64!
    pub(crate) fn verify_draft_stochastic_top64(&mut self, pairs: &[(i32, f32)], draft_tok: i32, abs_pos: usize) -> (bool, i32) {
        let temp = self.params.temperature;
        if pairs.is_empty() {
            return (draft_tok == 0, 0);
        }
        if temp <= 0.01 || self.params.seed != 0 {
            //NaiZi Stateless Gumbel-Max: Coupled Gumbel-Max verification guarantees 100% exact target distribution
            //AND 100% bit-identical reproducibility across variable k_use, speculative acceptance, and prefix cache!
            let best_id = self.sample_from_top64(pairs, abs_pos);
            return (best_id == draft_tok, best_id);
        }
        let inv_t = 1.0 / temp;
        let mut max_v = f32::NEG_INFINITY;
        for &(_, v) in pairs {
            if v > max_v {
                max_v = v;
            }
        }
        let cutoff = max_v - 12.0 * temp;
        let mut top: Vec<(i32, f32)> = Vec::with_capacity(pairs.len().min(128));
        for &(id, v) in pairs {
            if v >= cutoff {
                top.push((id, ((v - max_v) * inv_t).exp()));
            }
        }
        if top.is_empty() {
            return (draft_tok == pairs[0].0, pairs[0].0);
        }
        top.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let k_lim = self.params.top_k.clamp(1, 64);
        if top.len() > k_lim {
            top.truncate(k_lim);
        }
        let sum_all: f32 = top.iter().map(|x| x.1).sum();
        let top_p = self.params.top_p.clamp(0.01, 1.0);
        let mut cum = 0.0f32;
        let mut keep = top.len();
        for (idx, &(_, p)) in top.iter().enumerate() {
            cum += p / sum_all;
            if cum >= top_p {
                keep = idx + 1;
                break;
            }
        }
        top.truncate(keep.max(1));
        let sum_k: f32 = top.iter().map(|x| x.1).sum();
        let mut p_draft = 0.0f32;
        for &(id, w) in &top {
            if id == draft_tok {
                p_draft = w / sum_k;
                break;
            }
        }
        if self.next_rand_f32() < p_draft {
            return (true, draft_tok);
        }
        let mut rem_sum = 0.0f32;
        for &(id, w) in &top {
            if id != draft_tok {
                rem_sum += w;
            }
        }
        if rem_sum <= 1e-12 {
            return (false, top[0].0);
        }
        let r = self.next_rand_f32() * rem_sum;
        let mut acc = 0.0f32;
        for &(id, w) in &top {
            if id == draft_tok {
                continue;
            }
            acc += w;
            if acc >= r {
                return (false, id);
            }
        }
        (false, top[0].0)
    }

    ///Returns true if the slot should force-inject `TOK_THINK_END` on the next un-committed token
    ///(ironclad anti-"雷霆大思考" guard: covers budgeted, spontaneous `<think>`, and fuzzy loops!).
    #[inline]
    pub(crate) fn should_force_close_thinking(&self) -> bool {
        if !self.in_thinking {
            return false;
        }
        if self.force_close_think {
            return true;
        }
        let cap = if self.params.max_thinking_tokens > 0 {
            self.params.max_thinking_tokens
        } else {
            //Spontaneous `<think>` when enable_thinking=false: enforce strict cap and preserve final answer budget!
            let reserve = (self.params.max_tokens / 4).max(48).min(self.params.max_tokens.saturating_sub(1));
            self.params.max_tokens.saturating_sub(reserve).min(256).max(16)
        };
        self.thinking_tokens >= cap
    }

    ///Emit a newly accepted token, returning true if the sequence finished (EOS/max_tokens/stop/loop/disconnected).
    pub(crate) fn emit_token(
        &mut self,
        tok: i32,
        eos: i32,
        max_ctx: usize,
        tokenizer: &tokenizers::Tokenizer,
        loop_breaks: &AtomicU64,
    ) -> bool {
        if self.tx.is_closed() {
            return true;
        }
        if tok == eos || tok == TOK_EOT {
            //Flush any pending clean UTF-8 suffix before Done (never emit U+FFFD!)
            let full_text = decode_visible_text(&self.generated_ids, tokenizer);
            if full_text.len() > self.decoded_len && full_text.is_char_boundary(self.decoded_len) {
                let tail = full_text[self.decoded_len..].replace('\u{fffd}', "");
                if !tail.is_empty() {
                    let _ = self.tx.send(TokenEvent::Token {
                        _token_id: tok,
                        text_delta: tail,
                        is_reasoning: self.in_thinking,
                    });
                }
                self.decoded_len = full_text.len();
            }
            let _ = self.tx.send(TokenEvent::Done {
                finish_reason: "stop".to_string(),
                prompt_tokens: self.prompt_len,
                completion_tokens: self.generated_ids.len(),
            });
            return true;
        }

        if tok == TOK_THINK_START {
            self.in_thinking = true;
            self.force_close_think = false;
            self.generated_ids.push(tok);
            self.all_tokens.push(tok);
            self.decoded_len = decode_visible_text(&self.generated_ids, tokenizer).len();
            return self.generated_ids.len() >= self.params.max_tokens || self.all_tokens.len() >= max_ctx;
        }
        if tok == TOK_THINK_END {
            //Flush any clean pending reasoning text before closing think mode
            let prev_text = decode_visible_text(&self.generated_ids, tokenizer);
            if prev_text.len() > self.decoded_len && prev_text.is_char_boundary(self.decoded_len) {
                let tail = prev_text[self.decoded_len..].replace('\u{fffd}', "");
                if !tail.is_empty() {
                    let _ = self.tx.send(TokenEvent::Token {
                        _token_id: tok,
                        text_delta: tail,
                        is_reasoning: true,
                    });
                }
            }
            self.in_thinking = false;
            self.force_close_think = false;
            self.generated_ids.push(tok);
            self.all_tokens.push(tok);
            self.decoded_len = decode_visible_text(&self.generated_ids, tokenizer).len();
            return self.generated_ids.len() >= self.params.max_tokens || self.all_tokens.len() >= max_ctx;
        }

        if self.in_thinking {
            self.thinking_tokens += 1;
        }
        self.generated_ids.push(tok);
        self.all_tokens.push(tok);

        let full_text = decode_visible_text(&self.generated_ids, tokenizer);
        if self.decoded_len > full_text.len() || !full_text.is_char_boundary(self.decoded_len) {
            //Guard against BPE normalization edge-cases shrinking/shifting boundary
            let mut safe = self.decoded_len.min(full_text.len());
            while safe > 0 && !full_text.is_char_boundary(safe) {
                safe -= 1;
            }
            self.decoded_len = safe;
        }

        //Check user stop strings BEFORE advancing past stop text; flush any clean prefix before the stop string!
        if !self.params.stop.is_empty() {
            for st in &self.params.stop {
                if !st.is_empty() && full_text.ends_with(st.as_str()) {
                    let prefix_end = full_text.len() - st.len();
                    if prefix_end > self.decoded_len && full_text.is_char_boundary(prefix_end) {
                        let pre = full_text[self.decoded_len..prefix_end].replace('\u{fffd}', "");
                        if !pre.is_empty() {
                            let _ = self.tx.send(TokenEvent::Token {
                                _token_id: tok,
                                text_delta: pre,
                                is_reasoning: self.in_thinking,
                            });
                        }
                    }
                    self.decoded_len = full_text.len();
                    let _ = self.tx.send(TokenEvent::Done {
                        finish_reason: "stop".to_string(),
                        prompt_tokens: self.prompt_len,
                        completion_tokens: self.generated_ids.len(),
                    });
                    return true;
                }
            }
        }

        //Ironclad UTF-8 Multibyte Streaming + Multi-Token Stop-String Prefix Holdback:
        //Hold back trailing incomplete U+FFFD bytes AND any trailing strict prefix of a user stop string
        //so neither garbled UTF-8 nor partial stop markers (e.g. "[END_MARKER") ever leak to the client!
        let mut delta = String::new();
        if full_text.len() > self.decoded_len {
            let raw_slice = &full_text[self.decoded_len..];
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
                delta = if clean.contains('\u{fffd}') {
                    clean.replace('\u{fffd}', "")
                } else {
                    clean.to_string()
                };
                self.decoded_len += clean.len();
            }
        }

        if !delta.is_empty() {
            if !self.in_thinking {
                if let Some(ref mut g) = self.json_grammar {
                    if let Some(nxt) = g.try_advance_str(&delta) {
                        *g = nxt;
                    }
                }
            }
            let _ = self.tx.send(TokenEvent::Token {
                _token_id: tok,
                text_delta: delta,
                is_reasoning: self.in_thinking,
            });
        }

        //Anti-infinite-repetition & anti-fuzzy-thinking-spiral guard!
        if naizi_guard::has_repetition_loop(&self.generated_ids, self.in_thinking) {
            loop_breaks.fetch_add(1, Ordering::Relaxed);
            if self.in_thinking {
                //Force-exit thinking on next token so model recovers cleanly with a final answer!
                self.force_close_think = true;
            } else {
                let _ = self.tx.send(TokenEvent::Done {
                    finish_reason: "stop".to_string(),
                    prompt_tokens: self.prompt_len,
                    completion_tokens: self.generated_ids.len(),
                });
                return true;
            }
        } else if self.in_thinking && (self.thinking_tokens >= 192 && naizi_guard::has_fuzzy_thinking_spiral(&self.generated_ids, 192, 57)) {
            loop_breaks.fetch_add(1, Ordering::Relaxed);
            self.force_close_think = true;
        }

        if self.generated_ids.len() >= self.params.max_tokens || self.all_tokens.len() >= max_ctx {
            if full_text.len() > self.decoded_len && full_text.is_char_boundary(self.decoded_len) {
                let tail = full_text[self.decoded_len..].replace('\u{fffd}', "");
                if !tail.is_empty() {
                    let _ = self.tx.send(TokenEvent::Token {
                        _token_id: tok,
                        text_delta: tail,
                        is_reasoning: self.in_thinking,
                    });
                }
                self.decoded_len = full_text.len();
            }
            let _ = self.tx.send(TokenEvent::Done {
                finish_reason: "length".to_string(),
                prompt_tokens: self.prompt_len,
                completion_tokens: self.generated_ids.len(),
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
            shared_prefix_len: None,
            image_spans: Vec::new(),
            has_images: false,
            prefill_pos: 11,
            yoco_swa_floor: 0,
            apos: 11,
            root_tok: 40,
            dspark_seeded: false,
            generated_ids: vec![50],
            decoded_len: 0,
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
            },
            rng_state: 7,
            conf_calib: 0.0,
            ngram4: std::collections::HashMap::new(),
            ngram3: std::collections::HashMap::new(),
            ngram_indexed_len: 0,
            accept_ema: 2.0,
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
        let (draft, is_4gram) = s.lookup_draft(3, 1);
        assert!(is_4gram);
        assert_eq!(draft, vec![50, 60, 70]);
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
}
