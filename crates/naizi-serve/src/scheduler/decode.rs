//! Scheduler Standard Batched Decode Step (Non-Speculative Fallback).

use super::*;

impl SchedulerLoop {
    pub(super) fn run_standard_decode_step(&mut self, dec_indices: &[usize]) {
        let pad = self.pad;
        let eos = self.eos;
        let img_tok = self.img_tok;
        let max_ctx = self.max_ctx;
        let use_dspark = self.use_dspark;
        let tokenizer = Arc::clone(&self.tokenizer);
        let loop_breaks = self.loop_breaks.clone();
        let thinking_forced_closes = Arc::clone(&self.thinking_forced_closes);
                //   Fast Path B: True Continuous Batching (B = 1..max_slots in ONE 40-layer CUDA Graph!)
                let b = dec_indices.len();
                let all_greedy = dec_indices.iter().all(|&idx| {
                    let s = &self.active[idx];
                    s.params.temperature <= 0.01
                        && (s.params.repetition_penalty - 1.0).abs() <= 1e-3
                        && s.json_grammar.is_none()
                });
                let mut slot_ids = Vec::with_capacity(b);
                let mut tok_ids = Vec::with_capacity(b);
                let mut positions = Vec::with_capacity(b);
                let mut ctx4 = Vec::with_capacity(b);
                let mut lora_rows = Vec::with_capacity(b);

                for &idx in dec_indices {
                    let s = &self.active[idx];
                    let p = s.all_tokens.len() - 1;
                    slot_ids.push(s.slot_id);
                    tok_ids.push(s.root_tok);
                    positions.push(p as i32);
                    lora_rows.push(s.params.lora_scale_q8);
                    let tp = |idx: usize| -> i32 {
                        let t = s.all_tokens[idx];
                        if s.has_images && t == img_tok { pad } else { t }
                    };
                    ctx4.push([
                        tp(p),
                        if p >= 1 { tp(p - 1) } else { pad },
                        if p >= 2 { tp(p - 2) } else { pad },
                        if p >= 3 { tp(p - 3) } else { pad },
                    ]);
                }

                try_step!(self, (), self.engine.set_lora_rows(&lora_rows), "decode_lora");
                let all_no_rep = dec_indices.iter().all(|&idx| (self.active[idx].params.repetition_penalty - 1.0).abs() <= 1e-3);
                let any_logprobs = dec_indices.iter().any(|&idx| self.active[idx].params.logprobs);
                let (mut next_toks, mut next_lps, step_ver_ms): (Vec<i32>, Vec<Option<crate::types::TokenLogprob>>, f64) = if all_greedy && !any_logprobs {
                    let (ids, _, vms) = try_step!(self, (), self.engine.forward_all_rows_argmax(&slot_ids, &tok_ids, &positions, &ctx4), "decode_argmax");
                    (ids, vec![None; b], vms)
                } else if all_no_rep && !any_logprobs {
                    let (all_top64, _, vms) = try_step!(self, (), self.engine.forward_all_rows_top64(&slot_ids, &tok_ids, &positions, &ctx4), "decode_top64");
                    let mut out = Vec::with_capacity(b);
                    for (bi, &idx) in dec_indices.iter().enumerate() {
                        let target_pos = (positions[bi] + 1) as usize;
                        out.push(self.active[idx].sample_from_top64_constrained(&all_top64[bi], target_pos, eos, &tokenizer));
                    }
                    (out, vec![None; b], vms)
                } else {
                    let (all_logits, _, vms) = try_step!(self, (), self.engine.forward_all_rows_logits(&slot_ids, &tok_ids, &positions, &ctx4), "decode_logits");
                    let vs = self.engine.cfg.text_config.vocab_size;
                    let mut out = Vec::with_capacity(b);
                    let mut lps = Vec::with_capacity(b);
                    for (bi, &idx) in dec_indices.iter().enumerate() {
                        let target_pos = (positions[bi] + 1) as usize;
                        let row_logits = &all_logits[bi * vs..(bi + 1) * vs];
                        let tok = self.active[idx].sample_from_logits_constrained(row_logits, target_pos, eos, &tokenizer);
                        let lp = if self.active[idx].params.logprobs {
                            Some(ActiveSlot::compute_token_logprob(row_logits, tok, self.active[idx].params.top_logprobs))
                        } else {
                            None
                        };
                        out.push(tok);
                        lps.push(lp);
                    }
                    (out, lps, vms)
                };
                if step_ver_ms > 1.0 && step_ver_ms < 200.0 && b < self.nospec_ms_ema.len() {
                    let b_tier = if b <= 3 { 2 } else if b <= 7 { 4 } else if b <= 15 { 8 } else if b <= 23 { 16 } else { 32 };
                    for &slot_b in &[b, b_tier] {
                        let n = self.nospec_samples[slot_b];
                        if n == 0 {
                            self.nospec_ms_ema[slot_b] = step_ver_ms as f32;
                        } else {
                            let max_ok = (self.nospec_ms_ema[slot_b] * 1.65f32).min(180.0f32);
                            if (step_ver_ms as f32) < max_ok {
                                self.nospec_ms_ema[slot_b] = 0.78f32 * self.nospec_ms_ema[slot_b] + 0.22f32 * (step_ver_ms as f32);
                            }
                        }
                        self.nospec_samples[slot_b] = n.saturating_add(1);
                    }
                }

                // Keep DSpark SWA seeded in ONE batched RPC (~0.2ms) so Dinkelbach Auto-Bypass can seamlessly
                // switch between direct M=B continuous batching (Prose) and DSpark speculative (Code/B=1),
                // AND any unseeded slot self-heals once 128 contiguous tail tokens have been seeded!
                if use_dspark {
                    let mut seed_sids = Vec::with_capacity(b);
                    let mut seed_poss = Vec::with_capacity(b);
                    let mut seed_rows = Vec::with_capacity(b);
                    for (bi, &idx) in dec_indices.iter().enumerate() {
                        seed_sids.push(slot_ids[bi]);
                        seed_poss.push(positions[bi]);
                        seed_rows.push(bi as i32);
                        let s = &mut self.active[idx];
                        if !s.dspark_seeded {
                            let seeded_tail = s.prompt_len.saturating_sub(s.cached_tokens) + s.decoded_len + 1;
                            if seeded_tail >= self.swa {
                                s.dspark_seeded = true;
                            }
                        }
                    }
                    if !seed_sids.is_empty() {
                        self.engine.seed_dspark_explicit_rows(&seed_sids, &seed_poss, &seed_rows);
                    }
                }

                let mut finished_active_indices: Vec<(usize, usize)> = Vec::new();
                for (bi, &idx) in dec_indices.iter().enumerate() {
                    let s = &mut self.active[idx];
                    if s.should_force_close_thinking() && next_toks[bi] != TOK_THINK_END {
                        let reason = if s.force_close_think { "loop_guard" } else { "thinking_budget" };
                        eprintln!(
                            "[NaiZi Guard] thinking_forced_close path=decode slot={} think_toks={} cap={} reason={}",
                            s.slot_id, s.thinking_tokens, s.params.max_thinking_tokens, reason
                        );
                        next_toks[bi] = TOK_THINK_END;
                        thinking_forced_closes.fetch_add(1, Ordering::Relaxed);
                    }
                    let tok = next_toks[bi];
                    let pos_i = positions[bi];
                    let done = s.emit_token_with_logprob(tok, eos, max_ctx, &tokenizer, &loop_breaks, next_lps[bi].take());
                    if done {
                        finished_active_indices.push((idx, (pos_i + 1) as usize));
                    } else {
                        s.apos = pos_i;
                        s.root_tok = tok;
                    }
                }
                finished_active_indices.sort_unstable_by_key(|x| x.0);
                for &(fi, committed) in finished_active_indices.iter().rev() {
                    let finished = self.active.remove(fi);
                    self.generation_tokens_total.fetch_add(finished.generated_ids.len() as u64, Ordering::Relaxed);
                    let sid = finished.slot_id as usize;
                    if committed > 0 && committed <= finished.all_tokens.len() && !finished.tx.is_closed() {
                        self.slot_cache[sid] = finished.all_tokens[..committed].to_vec();
                        self.slot_cache_salt[sid] = finished.cache_salt;
                        self.slot_image_sigs[sid] = finished.image_sigs;
                        self.slot_cached_first_tok[sid] = None;
                        self.slot_dspark_valid[sid] = finished.dspark_seeded;
                    } else {
                        clear_slot_meta_at(
                            &mut self.slot_cache,
                            &mut self.slot_cache_salt,
                            &mut self.slot_image_sigs,
                            &mut self.slot_cached_first_tok,
                            &mut self.slot_dspark_valid,
                            &mut self.slot_lineage,
                            finished.slot_id,
                        );
                        self.engine.reset_slot(finished.slot_id);
                    }
                    self.free_slots.push_back(finished.slot_id);
                }
    }

}