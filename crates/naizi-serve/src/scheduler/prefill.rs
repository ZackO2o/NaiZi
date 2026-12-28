//! Scheduler Prefill Phase: Short-Request Preemption, Packed Short Prefill & Chunked YOCO Prefill.

use super::*;

impl SchedulerLoop {
    fn run_packed_short_prefill(&mut self, packed_slots: &[usize], has_decoders: bool) -> bool {
        let pad = self.pad;
        let eos = self.eos;
        let swa = self.swa;
        let max_ctx = self.max_ctx;
        let use_dspark = self.use_dspark;
        let tokenizer = Arc::clone(&self.tokenizer);
        let loop_breaks = self.loop_breaks.clone();
        let thinking_forced_closes = Arc::clone(&self.thinking_forced_closes);
                            //Step A: Packed PrefillOnly on all body tokens [prefill_pos .. prompt_len - 1)
                            let mut b_sids: Vec<i32> = Vec::new();
                            let mut b_toks: Vec<i32> = Vec::new();
                            let mut b_pos: Vec<i32> = Vec::new();
                            let mut b_ctx4: Vec<[i32; 4]> = Vec::new();
                            let mut b_lora_rows: Vec<u8> = Vec::new();
                            let mut b_ranges: Vec<(usize, usize, usize)> = Vec::new(); //(active_idx, start_row, body_len)
                            for &idx in packed_slots {
                                let sl = &self.active[idx];
                                let st = sl.prefill_pos;
                                let en = sl.prompt_len.saturating_sub(1);
                                let r0 = b_toks.len();
                                let lq = sl.params.lora_scale_q8;
                                for p in st..en {
                                    b_sids.push(sl.slot_id);
                                    b_toks.push(sl.all_tokens[p]);
                                    b_pos.push(p as i32);
                                    b_lora_rows.push(lq);
                                    b_ctx4.push([
                                        sl.all_tokens[p],
                                        if p >= 1 { sl.all_tokens[p - 1] } else { pad },
                                        if p >= 2 { sl.all_tokens[p - 2] } else { pad },
                                        if p >= 3 { sl.all_tokens[p - 3] } else { pad },
                                    ]);
                                }
                                b_ranges.push((idx, r0, en.saturating_sub(st)));
                            }
                            if !b_toks.is_empty() {
                                static PACKED_SP4_MIN: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
                                let packed_sp4_min = *PACKED_SP4_MIN.get_or_init(|| {
                                    std::env::var("NAIZI_PACKED_SP4_MIN_M")
                                        .ok()
                                        .and_then(|v| v.parse::<usize>().ok())
                                        .unwrap_or(2048)
                                        .clamp(1024, 16384)
                                });
                                let use_packed_sp4 = self.engine.parallel_mode == ParallelMode::Tp4
                                    && b_toks.len() >= packed_sp4_min
                                    && b_toks.len() <= 16384;
                                if use_packed_sp4 {
                                    let pad_n = (128 - (b_toks.len() % 128)) % 128;
                                    for _ in 0..pad_n {
                                        b_sids.push(-1);
                                        b_toks.push(pad);
                                        b_pos.push(0);
                                        b_lora_rows.push(0);
                                        b_ctx4.push([pad, pad, pad, pad]);
                                    }
                                }
                                try_step!(self, true, self.engine.set_lora_rows(&b_lora_rows), "packed_short_prefill_lora");
                                let _ = try_step!(self, true, self.engine.forward_prefill_chunk(
                                    &b_sids, &b_toks, &b_pos, &b_ctx4, false, None,
                                ), "packed_short_prefill");
                                if use_dspark && !use_packed_sp4 {
                                    let mut seed_sids: Vec<i32> = Vec::new();
                                    let mut seed_poss: Vec<i32> = Vec::new();
                                    let mut seed_rows: Vec<i32> = Vec::new();
                                    for &(idx, r0, blen) in &b_ranges {
                                        if blen == 0 || self.active[idx].params.max_tokens <= 8 { continue; }
                                        let sl = &self.active[idx];
                                        let st = sl.prefill_pos;
                                        let en = st + blen;
                                        let seed_min = sl.prompt_len.saturating_sub(swa);
                                        if en > seed_min {
                                            let sp = st.max(seed_min);
                                            for p in sp..en {
                                                seed_sids.push(sl.slot_id);
                                                seed_poss.push(p as i32);
                                                seed_rows.push((r0 + (p - st)) as i32);
                                            }
                                        }
                                    }
                                    if !seed_sids.is_empty() {
                                        self.engine.seed_dspark_explicit_rows(&seed_sids, &seed_poss, &seed_rows);
                                    }
                                }
                            }
                            //Step B: Packed final-token forward_all_rows_top64 for all K slots simultaneously!
                            let k_cnt = packed_slots.len();
                            let mut f_sids = Vec::with_capacity(k_cnt);
                            let mut f_toks = Vec::with_capacity(k_cnt);
                            let mut f_pos = Vec::with_capacity(k_cnt);
                            let mut f_ctx4 = Vec::with_capacity(k_cnt);
                            let mut f_lora_rows = Vec::with_capacity(k_cnt);
                            for &idx in packed_slots {
                                let sl = &self.active[idx];
                                let p = sl.prompt_len - 1;
                                f_sids.push(sl.slot_id);
                                f_toks.push(sl.all_tokens[p]);
                                f_pos.push(p as i32);
                                f_lora_rows.push(sl.params.lora_scale_q8);
                                f_ctx4.push([
                                    sl.all_tokens[p],
                                    if p >= 1 { sl.all_tokens[p - 1] } else { pad },
                                    if p >= 2 { sl.all_tokens[p - 2] } else { pad },
                                    if p >= 3 { sl.all_tokens[p - 3] } else { pad },
                                ]);
                            }
                            try_step!(self, true, self.engine.set_lora_rows(&f_lora_rows), "packed_final_lora");
                            let all_packed_greedy = packed_slots.iter().all(|&idx| {
                                let sl = &self.active[idx];
                                sl.params.temperature <= 0.01
                                    && (sl.params.repetition_penalty - 1.0).abs() <= 1e-3
                                    && sl.json_grammar.is_none()
                            });
                            let (greedy_toks_opt, top64_rows_opt): (Option<Vec<i32>>, Option<Vec<Vec<(i32, f32)>>>) = if all_packed_greedy {
                                let (toks, _, _) = try_step!(self, true, self.engine.forward_all_rows_argmax(&f_sids, &f_toks, &f_pos, &f_ctx4), "packed_short_prefill_argmax");
                                (Some(toks), None)
                            } else {
                                let (top64_rows, _, _) = try_step!(self, true, self.engine.forward_all_rows_top64(&f_sids, &f_toks, &f_pos, &f_ctx4), "packed_short_prefill_top64");
                                (None, Some(top64_rows))
                            };
                            let mut done_indices: Vec<usize> = Vec::new();
                            let mut final_seed_sids: Vec<i32> = Vec::new();
                            let mut final_seed_poss: Vec<i32> = Vec::new();
                            let mut final_seed_rows: Vec<i32> = Vec::new();
                            for (j, &idx) in packed_slots.iter().enumerate() {
                                let sl = &mut self.active[idx];
                                sl.prefill_pos = sl.prompt_len;
                                sl.apos = (sl.prompt_len - 1) as i32;
                                let first_pos = sl.prompt_len;
                                let mut first_tok = if let Some(ref gtoks) = greedy_toks_opt {
                                    gtoks[j]
                                } else if let Some(top64_rows) = top64_rows_opt.as_ref() {
                                    sl.sample_from_top64_constrained(&top64_rows[j], first_pos, eos, &tokenizer)
                                } else {
                                    eos
                                };
                                if sl.should_force_close_thinking() && first_tok != TOK_THINK_END {
                                    let reason = if sl.force_close_think { "loop_guard" } else { "thinking_budget" };
                                    eprintln!(
                                        "[NaiZi Guard] thinking_forced_close path=packed_prefill slot={} think_toks={} cap={} reason={}",
                                        sl.slot_id, sl.thinking_tokens, sl.params.max_thinking_tokens, reason
                                    );
                                    first_tok = TOK_THINK_END;
                                    thinking_forced_closes.fetch_add(1, Ordering::Relaxed);
                                }
                                let fin = sl.emit_token(first_tok, eos, max_ctx, &tokenizer, &loop_breaks);
                                if !fin {
                                    sl.root_tok = first_tok;
                                    if use_dspark && sl.params.max_tokens > 8 {
                                        final_seed_sids.push(sl.slot_id);
                                        final_seed_poss.push((sl.prompt_len - 1) as i32);
                                        final_seed_rows.push(j as i32);
                                    }
                                } else {
                                    done_indices.push(idx);
                                }
                                if sl.cache_salt.is_none() && sl.prompt_len >= 256 && !self.engine.kv_store_has_l2(&sl.all_tokens[..sl.prompt_len]) {
                                    self.engine.kv_store_save_slot(sl.slot_id, &sl.all_tokens[..sl.prompt_len], sl.dspark_seeded);
                                }
                            }
                            if !final_seed_sids.is_empty() {
                                self.engine.seed_dspark_explicit_rows(&final_seed_sids, &final_seed_poss, &final_seed_rows);
                            }
                            done_indices.sort_unstable_by(|a, b| b.cmp(a));
                            for idx in done_indices {
                                let finished = self.active.remove(idx);
                                self.generation_tokens_total.fetch_add(finished.generated_ids.len() as u64, Ordering::Relaxed);
                                let sid = finished.slot_id as usize;
                                self.slot_cache[sid] = finished.all_tokens[..finished.prompt_len].to_vec();
                                self.slot_cache_salt[sid] = finished.cache_salt;
                                self.slot_image_sigs[sid] = finished.image_sigs;
                                self.slot_cached_first_tok[sid] = None;
                                self.slot_dspark_valid[sid] = finished.dspark_seeded;
                                self.free_slots.push_back(finished.slot_id);
                            }
                            let more_short = self.active.iter().any(|x| x.is_prefilling() && x.prompt_len.saturating_sub(x.prefill_pos) <= 1024);
                            if !has_decoders || more_short {
                                return true;
                            }
        false
    }

    fn run_chunked_prefill(&mut self, p_idx: usize, rem_tokens: usize, has_decoders: bool) -> bool {
        let pad = self.pad;
        let eos = self.eos;
        let img_tok = self.img_tok;
        let swa = self.swa;
        let max_ctx = self.max_ctx;
        let use_dspark = self.use_dspark;
        let tokenizer = Arc::clone(&self.tokenizer);
        let loop_breaks = self.loop_breaks.clone();
        let thinking_forced_closes = Arc::clone(&self.thinking_forced_closes);
        let (sum_acc, n_dec) = self
            .active
            .iter()
            .filter(|x| !x.is_prefilling())
            .fold((0.0f32, 0usize), |(a, n), x| (a + 1.0 + x.accept_ema, n + 1));
        let avg_acc = if n_dec > 0 { sum_acc / (n_dec as f32) } else { 2.0 };
        let n_prefilling = self.active.iter().filter(|x| x.is_prefilling()).count();
        let big_guard = NaiziBigSlotGuard::from_env();
        let active_big_base = self.active.iter().filter(|x| big_guard.is_big_context(x.prompt_len)).count();
                        let s = &mut self.active[p_idx];
                        if s.tx.is_closed() {
                            let dead = self.active.remove(p_idx);
                            self.clear_slot_meta(dead.slot_id);
                            self.engine.reset_slot(dead.slot_id);
                            self.free_slots.push_back(dead.slot_id);
                            return true;
                        }
                        let chunk_cap = if has_decoders {
                            if self.engine.parallel_mode == ParallelMode::Tp4 {
                                static INTERLEAVE_CHUNK: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
                                let explicit_cap = *INTERLEAVE_CHUNK.get_or_init(|| {
                                    std::env::var("NAIZI_INTERLEAVE_CHUNK")
                                        .ok()
                                        .and_then(|v| v.parse::<usize>().ok())
                                        .map(|c| c.clamp(1024, 32768))
                                });
                                let max_cap = self.engine.max_m.min(explicit_cap.unwrap_or(24576));
                                if explicit_cap.is_some() {
                                    max_cap
                                } else {
                                    self.slice_ctrl.select_interleave_chunk(max_cap, avg_acc, n_prefilling, true)
                                }
                            } else {
                                static TP2_INTERLEAVE_CHUNK: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
                                let explicit_tp2 = *TP2_INTERLEAVE_CHUNK.get_or_init(|| {
                                    std::env::var("NAIZI_TP2_INTERLEAVE_CHUNK")
                                        .ok()
                                        .and_then(|v| v.parse::<usize>().ok())
                                        .map(|c| (c.clamp(512, 8192)) & !127)
                                });
                                let max_cap = self.engine.max_m.min(explicit_tp2.unwrap_or(4096));
                                if explicit_tp2.is_some() {
                                    max_cap
                                } else {
                                    self.slice_ctrl.select_interleave_chunk(max_cap, avg_acc, n_prefilling, false)
                                }
                            }
                        } else if s.has_images {
                            self.engine.max_m.min(8192)
                        } else if self.engine.parallel_mode == ParallelMode::Pp2 {
                            32768
                        } else {
                            self.engine.max_m
                        };
                        let yoco_cfg_keep = naizi_engine::yoco_keep_tokens();
                        let is_tp4 = self.engine.parallel_mode == ParallelMode::Tp4;
                        let allow_prefix_align = is_tp4
                            && !s.has_images
                            && yoco_cfg_keep > 0
                            && s.shared_prefix_len.is_none();
                        let calc_chunk_end = |st: usize, prompt_len: usize| -> usize {
                            // Prefix-Aligned YOCO Chunking for TP4: emit small `prompt_len % chunk_cap` (<= 512)
                            // or `prompt_len & 63` prefix FIRST with `yoco_keep=0` (L0..L19 only, ~15-30ms!),
                            // leaving ALL subsequent chunks exact 32768-aligned SP4 (ZERO 16K split penalty on 32K/64K/128K/256K!).
                            if allow_prefix_align && st == 0 && prompt_len >= 4096 {
                                let rem_cap = if chunk_cap >= 4096 && prompt_len > chunk_cap {
                                    prompt_len % chunk_cap
                                } else {
                                    0
                                };
                                if rem_cap > 0 && rem_cap <= 512 {
                                    return rem_cap;
                                }
                                if (prompt_len & 63) != 0 {
                                    return prompt_len & 63;
                                }
                            }
                            let mut en = balance_continuation_chunk_end(st, prompt_len, chunk_cap);
                            if en == prompt_len && (en - st) > 1024 {
                                let align_mask = if is_tp4 { !63usize } else { !127usize };
                                let rem = en - st;
                                if yoco_cfg_keep > 0 && rem > yoco_cfg_keep * 2 {
                                    let aligned = rem & align_mask;
                                    if aligned >= 1024 && aligned > yoco_cfg_keep * 2 {
                                        return st + aligned;
                                    }
                                }
                                let yoco_cut = if yoco_cfg_keep > 0 {
                                    prompt_len.saturating_sub(yoco_cfg_keep)
                                } else {
                                    prompt_len
                                };
                                if yoco_cut > st + 1024 {
                                    en = st + ((yoco_cut - st) & align_mask);
                                } else if ((en - st) & 3) != 0 {
                                    en = st + ((en - st) & !3);
                                }
                            }
                            en
                        };
                        let start = s.prefill_pos;
                        let mut end = calc_chunk_end(start, s.prompt_len);
                        //Cross-Agent Shared System/Tools Prefix Checkpoint:
                        //If this prompt has a >=256-tok shared system/tool prefix not yet in L2, split at `cp`
                        //and snapshot into L2 RDMA Pool (~0.4ms) so all sibling agents hit 100% instantly!
                        let mut hit_shared_cp = false;
                        if let Some(cp) = s.shared_prefix_len {
                            if cp >= 128 && start < cp && cp <= end && cp < s.prompt_len
                                && !self.engine.kv_store_has_l2(&s.all_tokens[..cp])
                            {
                                end = cp;
                                hit_shared_cp = true;
                            }
                        }
                        //Hard invariant: non-row-sharded chunks (unaligned or non-YOCO) MUST stay <= m_shard (8192)
                        //so d_engram_in / d_h4_a / KV_STAGING_BYTES can NEVER overflow!
                        let m_shard_cap = self.engine.max_m.min(8192);
                        if end - start > m_shard_cap {
                            let y_tgt_chk = if hit_shared_cp { end } else { s.prompt_len };
                            let (yk_chk, _) = naizi_engine::compute_yoco_chunk_plan(start, end, y_tgt_chk, s.yoco_swa_floor);
                            let len_chk = end - start;
                            let can_rs = self.engine.parallel_mode == ParallelMode::Tp2
                                && (len_chk & 3) == 0
                                && yk_chk >= 0
                                && (yk_chk as usize) <= (len_chk / 2);
                            let can_sp4 = self.engine.parallel_mode == ParallelMode::Tp4
                                && !s.has_images
                                && (len_chk & 15) == 0
                                && yk_chk >= 0
                                && (yk_chk as usize) <= (len_chk / 4)
                                && yk_chk <= 2048;
                            if !can_rs && !can_sp4 {
                                let align_mask = if self.engine.parallel_mode == ParallelMode::Tp4 { !63usize } else { !127usize };
                                let aligned = len_chk & align_mask;
                                if (self.engine.parallel_mode == ParallelMode::Tp2
                                    || (self.engine.parallel_mode == ParallelMode::Tp4 && !s.has_images && yk_chk <= 2048))
                                    && aligned > m_shard_cap
                                    && yk_chk >= 0
                                {
                                    end = start + aligned;
                                } else {
                                    end = start + m_shard_cap;
                                }
                                hit_shared_cp = false;
                            }
                        }
                        let chunk_len = end - start;
                        let slot_ids = vec![s.slot_id; chunk_len];
                        let positions: Vec<i32> = (start..end).map(|p| p as i32).collect();
                        let mut ctx4 = Vec::with_capacity(chunk_len);
                        let tok_or_pad = |idx: usize| -> i32 {
                            let t = s.all_tokens[idx];
                            if s.has_images && t == img_tok { pad } else { t }
                        };
                        for p in start..end {
                            ctx4.push([
                                tok_or_pad(p),
                                if p >= 1 { tok_or_pad(p - 1) } else { pad },
                                if p >= 2 { tok_or_pad(p - 2) } else { pad },
                                if p >= 3 { tok_or_pad(p - 3) } else { pad },
                            ]);
                        }
                        let is_final_chunk = end >= s.prompt_len;
                        let chunk_lora_rows = vec![s.params.lora_scale_q8; end - start];
                        try_step!(self, true, self.engine.set_lora_rows(&chunk_lora_rows), "prefill_chunk_lora");
                        let (logits_opt, _, chunk_ms) = try_step!(self, true, if s.has_images {
                            self.engine.forward_prefill_chunk_multimodal(
                                &slot_ids,
                                &s.all_tokens[start..end],
                                &positions,
                                &ctx4,
                                start,
                                &s.image_spans,
                                is_final_chunk,
                            )
                        } else {
                            //Always prefetch next chunk's Engram + overlapped 400GbE CX-7 RDMA_WRITE (with exact next_yoco_keep!)
                            //Also prefetch across sub-64 prefix-align chunks (chunk_len < 64 immediately proceeds to the SP4 body without decoding!).
                            let prefetch_next = !is_final_chunk && !hit_shared_cp && (!has_decoders || chunk_len < 64);
                            let n_end = calc_chunk_end(end, s.prompt_len);
                            let next_ctx4 = if prefetch_next {
                                let mut nc = Vec::with_capacity(n_end - end);
                                for p in end..n_end {
                                    nc.push([
                                        s.all_tokens[p],
                                        if p >= 1 { s.all_tokens[p - 1] } else { pad },
                                        if p >= 2 { s.all_tokens[p - 2] } else { pad },
                                        if p >= 3 { s.all_tokens[p - 3] } else { pad },
                                    ]);
                                }
                                Some(nc)
                            } else {
                                None
                            };
                            let next_tokens = if prefetch_next {
                                Some(&s.all_tokens[end..n_end])
                            } else {
                                None
                            };
                            let yoco_target_end = if hit_shared_cp {
                                end
                            } else if let Some(cp) = s.shared_prefix_len {
                                if cp >= 128 && start < cp && cp < s.prompt_len && !self.engine.kv_store_has_l2(&s.all_tokens[..cp]) {
                                    cp
                                } else {
                                    s.prompt_len
                                }
                            } else {
                                s.prompt_len
                            };
                            let (yoco_keep, yoco_swa_min) = naizi_engine::compute_yoco_chunk_plan(start, end, yoco_target_end, s.yoco_swa_floor);
                            let (next_yoco_keep, _) = if !is_final_chunk && !hit_shared_cp {
                                naizi_engine::compute_yoco_chunk_plan(end, n_end, yoco_target_end, s.yoco_swa_floor)
                            } else {
                                (-1, 0)
                            };
                            self.engine.forward_prefill_chunk_yoco_pipelined(
                                &slot_ids,
                                &s.all_tokens[start..end],
                                &positions,
                                &ctx4,
                                is_final_chunk,
                                next_tokens,
                                next_ctx4,
                                yoco_keep,
                                yoco_swa_min,
                                next_yoco_keep,
                            )
                        }, "prefill_chunk");
                        if chunk_len >= 512 {
                            self.slice_ctrl.observe_prefill(chunk_len, chunk_ms as f32);
                        }
                        let s = &mut self.active[p_idx];
                        s.prefill_pos = end;
                        let mut finished_on_first = false;
                        let mut exact_first_tok: Option<i32> = None;
                        if !s.is_prefilling() {
                            //First-Token-First SSE Flush! Emit the already-computed first token IMMEDIATELY
                            //before DSpark SWA-128 seeding & synchronous L2/RDMA KV-pool snapshot (-80 to -180 ms TTFT!)
                            let Some(logits) = logits_opt else {
                                eprintln!("[NaiZi Scheduler] final prefill chunk missing logits");
                                self.recover_all_active_slots();
                                return true;
                            };
                            s.apos = (s.prompt_len - 1) as i32;
                            let first_pos = s.prompt_len;
                            let mut first_tok = s.sample_from_logits_constrained(&logits, first_pos, eos, &tokenizer);
                            let forced_think = s.should_force_close_thinking() && first_tok != TOK_THINK_END;
                            if forced_think {
                                let reason = if s.force_close_think { "loop_guard" } else { "thinking_budget" };
                                eprintln!(
                                    "[NaiZi Guard] thinking_forced_close path=chunk_prefill slot={} think_toks={} cap={} reason={}",
                                    s.slot_id, s.thinking_tokens, s.params.max_thinking_tokens, reason
                                );
                                first_tok = TOK_THINK_END;
                                thinking_forced_closes.fetch_add(1, Ordering::Relaxed);
                            }
                            if !s.has_images
                                && s.params.temperature <= 0.01
                                && s.params.json_mode.is_none()
                                && (s.params.repetition_penalty - 1.0).abs() <= 1e-3
                                && !forced_think
                            {
                                exact_first_tok = Some(first_tok);
                            }
                            let first_lp = if s.params.logprobs {
                                Some(ActiveSlot::compute_token_logprob(&logits, first_tok, s.params.top_logprobs))
                            } else {
                                None
                            };
                            finished_on_first = s.emit_token_with_logprob(first_tok, eos, max_ctx, &tokenizer, &loop_breaks, first_lp);
                            if !finished_on_first {
                                s.root_tok = first_tok;
                            }
                        }

                        // Seed DSpark SWA-128 window from tail of prompt (and shared checkpoint tail!) so both
                        // the current request AND forked multi-turn / long-doc CoW checkpoints retain valid DSpark KV!
                        if use_dspark && !finished_on_first {
                            let seed_min = if hit_shared_cp {
                                end.saturating_sub(swa).min(s.prompt_len.saturating_sub(swa))
                            } else {
                                s.prompt_len.saturating_sub(swa)
                            };
                            if end > seed_min {
                                let sp = start.max(seed_min);
                                let seed_pos: Vec<i32> = (sp..end).map(|p| p as i32).collect();
                                self.engine.seed_dspark_from_last_batch(s.slot_id, sp - start, &seed_pos);
                            }
                        }

                        let mut forked_slots: Vec<ActiveSlot> = Vec::new();
                        let mut cp_l0_save: Option<(i32, Vec<i32>, Option<String>, bool)> = None;
                        if hit_shared_cp {
                            let leader_sid = s.slot_id;
                            let cp_dspark_valid = use_dspark
                                && !finished_on_first
                                && ((end - start) >= swa || (s.dspark_seeded && start == s.cached_tokens));
                            let cp_before_images = !s.has_images
                                || s.image_sigs.iter().all(|&(img_start, _, _)| end <= img_start);
                            if cp_before_images && s.cache_salt.is_none() {
                                self.engine.kv_store_save_slot(leader_sid, &s.all_tokens[..end], cp_dspark_valid);
                            }
                            if !s.has_images {
                                cp_l0_save = Some((leader_sid, s.all_tokens[..end].to_vec(), s.cache_salt.clone(), cp_dspark_valid));
                            }
                            s.yoco_swa_floor = end;
                            // Drain any newly arrived siblings and fork compatible waiting requests sharing [..end].
                            while let Ok(nreq) = self.req_rx.try_recv() {
                                if !nreq.tx.is_closed() {
                                    self.waiting.push_back(nreq);
                                }
                            }
                            let mut next_shared_cp: Option<usize> = None;
                            if matches!(self.engine.parallel_mode, ParallelMode::Tp2 | ParallelMode::Tp4) && !self.waiting.is_empty() {
                                let mut keep_waiting: VecDeque<PendingRequest> = VecDeque::with_capacity(self.waiting.len());
                                while let Some(wreq) = self.waiting.pop_front() {
                                    if wreq.tx.is_closed() {
                                        continue;
                                    }
                                    if wreq.cache_salt == s.cache_salt
                                        && wreq.images.is_empty()
                                        && !wreq.params.prompt_echo_logprobs
                                        && wreq.prompt_tokens.len() > end
                                        && wreq.prompt_tokens[..end] == s.all_tokens[..end]
                                    {
                                        let lcp_full = common_prefix_len(&wreq.prompt_tokens, &s.all_tokens);
                                        let longer_cp = lcp_full & !127;
                                        if longer_cp >= end + 256 && longer_cp < wreq.prompt_tokens.len() && longer_cp < s.prompt_len {
                                            next_shared_cp = Some(match next_shared_cp {
                                                Some(prev) => prev.min(longer_cp),
                                                None => longer_cp,
                                            });
                                            keep_waiting.push_back(wreq);
                                            continue;
                                        }
                                        let cur_active_big = active_big_base + forked_slots.iter().filter(|x| big_guard.is_big_context(x.prompt_len)).count();
                                        let w_priv_toks = wreq.prompt_tokens.len().saturating_sub(end) + 2048;
                                        // Exempt CoW-forked shared-prefix siblings from the big-slot serialization gate when
                                        // the shared prefix already saves the bulk of KV pages (`end >= 256`) and only the
                                        // private tail needs fresh KV pages.
                                        let cow_big_ok = end >= 256
                                            || big_guard.can_admit(wreq.prompt_tokens.len(), cur_active_big, self.free_slots.len(), false);
                                        if !self.free_slots.is_empty()
                                            && cow_big_ok
                                            && self.engine.kv_pool_free_tokens() >= w_priv_toks
                                        {
                                            let evict_idx = self.free_slots
                                                .iter()
                                                .position(|&sid| self.slot_cache[sid as usize].is_empty())
                                                .unwrap_or(0);
                                            let Some(dst_sid) = self.free_slots.remove(evict_idx) else { break; };
                                            if !self.slot_cache[dst_sid as usize].is_empty() {
                                                if self.slot_cache_salt[dst_sid as usize].is_none() && self.slot_image_sigs[dst_sid as usize].is_empty() {
                                                    self.engine.kv_store_save_slot(
                                                        dst_sid,
                                                        &self.slot_cache[dst_sid as usize],
                                                        self.slot_dspark_valid[dst_sid as usize],
                                                    );
                                                }
                                                clear_slot_meta_at(&mut self.slot_cache, &mut self.slot_cache_salt, &mut self.slot_image_sigs, &mut self.slot_cached_first_tok, &mut self.slot_dspark_valid, &mut self.slot_lineage, dst_sid);
                                            }
                                            if let Some(shared_pgs) = self.engine.fork_slot_kv(leader_sid, dst_sid, end) {
                                                link_cow_lineage_at(&mut self.slot_lineage, &mut self.next_lineage_id, leader_sid, dst_sid);
                                                self.cow_fork_hits.fetch_add(1, Ordering::Relaxed);
                                                self.cow_pages_shared.fetch_add(shared_pgs as u64, Ordering::Relaxed);
                                                self.prefix_cache_hits.fetch_add(1, Ordering::Relaxed);
                                                self.prefix_tokens_saved.fetch_add(end as u64, Ordering::Relaxed);
                                                let prompt_len = wreq.prompt_tokens.len();
                                                let prompt_sig = SpecMem::prompt_signature(&wreq.prompt_tokens);
                                                let ds_ok = use_dspark && (cp_dspark_valid || (prompt_len - end) >= swa);
                                                let (w_params, seed) = resolve_slot_params(wreq.params.clone(), dst_sid);
                                                forked_slots.push(ActiveSlot {
                                                    slot_id: dst_sid,
                                                    all_tokens: wreq.prompt_tokens,
                                                    prompt_len,
                                                    cached_tokens: end,
                                                    cache_salt: wreq.cache_salt,
                                                    prompt_sig,
                                                    shared_prefix_len: None,
                                                    image_spans: Vec::new(),
                                                    image_sigs: Vec::new(),
                                                    has_images: false,
                                                    prefill_pos: end,
                                                    yoco_swa_floor: end,
                                                    apos: (end - 1) as i32,
                                                    root_tok: -1,
                                                    dspark_seeded: ds_ok,
                                                    generated_ids: Vec::with_capacity(w_params.max_tokens.min(1024)),
                                                    phase_tok_start: 0,
                                                    decoded_len: 0,
                                                    decode_tok_anchor: 0,
                                                    stop_tail: String::new(),
                                                    in_thinking: w_params.start_in_thinking,
                                                    force_close_think: false,
                                                    thinking_tokens: 0,
                                                    conf_calib: if w_params.temperature <= 0.01 { 1.18f32 } else { 1.12f32 },
                                                    params: w_params,
                                                    rng_state: seed,
                                                    suffix_idx: crate::suffix_automaton::NaiziSuffixIndex::new(),
                                                    tage_ras: crate::tage_ras::NaiziTageRas::new(),
                                                    prediction_oracle: crate::suffix_automaton::NaiziPredictionOracle::from_tokens(wreq.prediction_tokens),
                                                    ngram4: std::collections::HashMap::new(),
                                                    ngram3: std::collections::HashMap::new(),
                                                    ngram_indexed_len: 0,
                                                    accept_ema: 2.8f32,
                                                    draft_width_guard: crate::sampling::NaiziDraftWidthGuard::new(5),
                                                    reject_hint_pos: 0,
                                                    reject_hint_toks: [-1; 4],
                                                    reject_hint_len: 0,
                                                    json_grammar: wreq.params.build_json_grammar(),
                                                    tx: wreq.tx,
                                                });
                                                continue;
                                            } else {
                                                self.engine.reset_slot(dst_sid);
                                                self.free_slots.push_back(dst_sid);
                                            }
                                        }
                                    }
                                    keep_waiting.push_back(wreq);
                                }
                                self.waiting = keep_waiting;
                            }
                            s.shared_prefix_len = next_shared_cp;
                        }
                        if !s.is_prefilling() {
                            s.image_spans.clear();
                            //Save full prompt prefix into L2 if >= 256 toks (text-only; never cache image placeholders!)
                            if !s.has_images && s.cache_salt.is_none() && s.prompt_len >= 256 && !self.engine.kv_store_has_l2(&s.all_tokens[..s.prompt_len]) {
                                self.engine.kv_store_save_slot(s.slot_id, &s.all_tokens[..s.prompt_len], s.dspark_seeded);
                            }
                            if let Some(f_tok) = exact_first_tok {
                                if !finished_on_first && s.prompt_len >= 128 && f_tok >= 0 {
                                    let src_sid = s.slot_id;
                                    let p_toks = s.all_tokens[..s.prompt_len].to_vec();
                                    let c_salt = s.cache_salt.clone();
                                    let ds_v = s.dspark_seeded;
                                    self.cache_exact_prompt_checkpoint(src_sid, &p_toks, &c_salt, Some(f_tok), ds_v);
                                }
                            }
                            if finished_on_first {
                                let finished = self.active.remove(p_idx);
                                self.generation_tokens_total.fetch_add(finished.generated_ids.len().max(1) as u64, Ordering::Relaxed);
                                let sid = finished.slot_id as usize;
                                self.slot_cache[sid] = finished.all_tokens[..finished.prompt_len].to_vec();
                                self.slot_cache_salt[sid] = finished.cache_salt;
                                self.slot_image_sigs[sid] = finished.image_sigs;
                                self.slot_cached_first_tok[sid] = exact_first_tok;
                                self.slot_dspark_valid[sid] = finished.dspark_seeded;
                                self.free_slots.push_back(finished.slot_id);
                            }
                        }
                        if let Some((cp_sid, cp_toks, cp_salt, cp_ds_valid)) = cp_l0_save {
                            self.cache_exact_prompt_checkpoint(cp_sid, &cp_toks, &cp_salt, None, cp_ds_valid);
                        }
                        if !forked_slots.is_empty() {
                            self.active.extend(forked_slots);
                            self.active_count.store(self.active.len() as u64, Ordering::Relaxed);
                            self.waiting_count.store(self.waiting.len() as u64, Ordering::Relaxed);
                            self.kv_pool_used_pages.store(self.engine.kv_pool_used_pages() as u64, Ordering::Relaxed);
                        }
                        //If NO other slots are decoding yet, OR another short prompt (<=1024 toks) is waiting
                        //to enter decode together, finish draining short prefills immediately!
                        let more_short_prefills = rem_tokens <= 1024
                            && self.active.iter().any(|x| x.is_prefilling() && x.prompt_len.saturating_sub(x.prefill_pos) <= 1024);
                        if !has_decoders || more_short_prefills || (chunk_len < 64 && !is_final_chunk) {
                            return true;
                        }
        false
    }

    pub(super) fn run_prefill_phase(&mut self) -> bool {
        let has_decoders = self.active.iter().any(|s| !s.is_prefilling());
        // Short-Request Preemption Priority (eliminates 22s HoL blocking behind 256K-1M prefills):
        //   tier 0: short prompts (<= 1024 remaining tokens) ALWAYS preempt giant prefills at chunk boundaries
        //   tier 1: already-started long prefill (preserve locality and finish in-flight giant prompt)
        //   tier 2: unstarted long prefill (strict FIFO)
        let prefill_pick = self
            .active
            .iter()
            .enumerate()
            .filter(|(_, s)| s.is_prefilling())
            .min_by_key(|&(idx, s)| {
                let rem = s.prompt_len.saturating_sub(s.prefill_pos);
                let tier: u8 = if rem <= 1024 {
                    0
                } else if s.prefill_pos > s.cached_tokens {
                    1
                } else {
                    2
                };
                (tier, idx)
            })
            .map(|(idx, _)| idx);
        if let Some(p_idx) = prefill_pick {
            let rem_tokens = self.active[p_idx].prompt_len.saturating_sub(self.active[p_idx].prefill_pos);
            let is_prefix_align_start = self.engine.parallel_mode == ParallelMode::Tp4
                && !self.active[p_idx].has_images
                && naizi_engine::yoco_keep_tokens() > 0
                && self.active[p_idx].shared_prefix_len.is_none()
                && self.active[p_idx].prefill_pos == 0
                && self.active[p_idx].prompt_len >= 4096
                && (self.active[p_idx].prompt_len & 63) != 0;
            let after_prefix_align = self.engine.parallel_mode == ParallelMode::Tp4
                && self.active[p_idx].prefill_pos > 0
                && self.active[p_idx].prefill_pos < 64
                && self.active[p_idx].prompt_len >= 4096;
            // Only genuinely short prompts (total uncached <= 512) preempt active decoders without
            // waiting for an interleaved decode step; a long prompt's <512 final tail must yield one
            // decode step after its penultimate chunk to prevent back-to-back >1s ITL freezes!
            let is_genuinely_short = self.active[p_idx]
                .prompt_len
                .saturating_sub(self.active[p_idx].cached_tokens)
                <= 512;
            let run_prefill_now = if !has_decoders || is_genuinely_short || after_prefix_align {
                if has_decoders && after_prefix_align {
                    // Consume the decode interleave budget on the SP4 body (not the tiny <128 prefix chunk)
                    // so M<128 + SP4 body run back-to-back without discarding the in-flight SplitL1L14 prefetch!
                    let (sum_acc, n_dec) = self.active.iter().filter(|x| !x.is_prefilling()).fold((0.0f32, 0usize), |(a, n), x| (a + 1.0 + x.accept_ema, n + 1));
                    let avg_acc = if n_dec > 0 { sum_acc / (n_dec as f32) } else { 2.0 };
                    let n_prefilling = self.active.iter().filter(|x| x.is_prefilling()).count();
                    self.interleave_decode_budget = self.slice_ctrl.decode_steps_per_slice(
                        avg_acc,
                        n_prefilling,
                        self.engine.parallel_mode == ParallelMode::Tp4,
                    );
                }
                true
            } else if self.interleave_decode_budget > 0 {
                self.interleave_decode_budget -= 1;
                false
            } else {
                if !is_prefix_align_start {
                    let (sum_acc, n_dec) = self.active.iter().filter(|x| !x.is_prefilling()).fold((0.0f32, 0usize), |(a, n), x| (a + 1.0 + x.accept_ema, n + 1));
                    let avg_acc = if n_dec > 0 { sum_acc / (n_dec as f32) } else { 2.0 };
                    let n_prefilling = self.active.iter().filter(|x| x.is_prefilling()).count();
                    self.interleave_decode_budget = self.slice_ctrl.decode_steps_per_slice(
                        avg_acc,
                        n_prefilling,
                        self.engine.parallel_mode == ParallelMode::Tp4,
                    );
                }
                true
            };
            if run_prefill_now {
                let mut packed_slots: Vec<usize> = Vec::new();
                if matches!(self.engine.parallel_mode, ParallelMode::Tp2 | ParallelMode::Tp4) && rem_tokens <= 1024 {
                    let mut body_sum = 0usize;
                    let pack_cap = if self.engine.parallel_mode == ParallelMode::Tp4 { 32 } else { 16 };
                    let pack_tok_cap = if self.engine.parallel_mode == ParallelMode::Tp4 { 16256 } else { 512 };
                    for (idx, sl) in self.active.iter().enumerate() {
                        if !sl.is_prefilling() || sl.tx.is_closed() {
                            continue;
                        }
                        let rem = sl.prompt_len.saturating_sub(sl.prefill_pos);
                        if rem == 0 || rem > 1024 || sl.shared_prefix_len.is_some() || sl.has_images || sl.params.logprobs || (sl.params.repetition_penalty - 1.0).abs() > 1e-3 {
                            continue;
                        }
                        let b_len = rem.saturating_sub(1);
                        if !packed_slots.is_empty() && (body_sum + b_len > pack_tok_cap || packed_slots.len() >= pack_cap) {
                            break;
                        }
                        body_sum += b_len;
                        packed_slots.push(idx);
                    }
                }
                if packed_slots.len() >= 2 {
                    return self.run_packed_short_prefill(&packed_slots, has_decoders);
                } else {
                    return self.run_chunked_prefill(p_idx, rem_tokens, has_decoders);
                }
            }
        } else {
            self.interleave_decode_budget = 0;
        }
        false
    }

}