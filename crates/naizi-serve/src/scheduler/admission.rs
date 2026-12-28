//! Scheduler Admission, L0/L2/L3 Prefix Cache & Zero-Copy CoW Fan-Out.

use super::*;

impl SchedulerLoop {

    /// Chunked exact teacher-forced prompt logprobs (`echo=true, logprobs=1` on `/v1/completions`).
    fn run_prompt_echo_logprobs(&mut self, req: PendingRequest) {
        let Some(sid) = self.free_slots.pop_front() else {
            let _ = req.tx.send(TokenEvent::Done {
                finish_reason: "error".to_string(),
                prompt_tokens: req.prompt_tokens.len(),
                completion_tokens: 0,
                cached_tokens: 0,
            });
            return;
        };
        self.clear_slot_meta(sid);
        self.engine.reset_slot(sid);

        let n = req.prompt_tokens.len();
        let v_full = self.engine.cfg.text_config.vocab_size;
        let pad = self.pad;
        // Exact BF16 path (M<=64) for short prompts eliminates MXFP8/FP8 activation noise on NLL;
        // longer documents keep 192-row batches for high throughput.
        let chunk_cap = if n <= 2048 { 64usize } else { 192usize };
        let mut token_logprobs: Vec<Option<f32>> = vec![None; n];
        let mut ok = true;
        let mut start = 0usize;
        while start < n {
            if req.tx.is_closed() {
                ok = false;
                break;
            }
            let end = (start + chunk_cap).min(n);
            let m = end - start;
            let slot_ids = vec![sid; m];
            let positions: Vec<i32> = (start..end).map(|p| p as i32).collect();
            let mut ctx4 = Vec::with_capacity(m);
            for p in start..end {
                ctx4.push([
                    req.prompt_tokens[p],
                    if p >= 1 { req.prompt_tokens[p - 1] } else { pad },
                    if p >= 2 { req.prompt_tokens[p - 2] } else { pad },
                    if p >= 3 { req.prompt_tokens[p - 3] } else { pad },
                ]);
            }
            let lora_rows = vec![req.params.lora_scale_q8; m];
            if check_engine_res(
                self.engine.set_lora_rows(&lora_rows),
                &self.watchdog,
                "prompt_echo_logprobs_lora",
            ).is_none() {
                ok = false;
                break;
            }
            match check_engine_res(
                self.engine.forward_all_rows_logits(&slot_ids, &req.prompt_tokens[start..end], &positions, &ctx4),
                &self.watchdog,
                "prompt_echo_logprobs_forward",
            ) {
                Some((logits, _, _)) => {
                    let score_rows = m.min(n.saturating_sub(start + 1));
                    if score_rows > 0 {
                        let prompt_slice = &req.prompt_tokens[start + 1..start + 1 + score_rows];
                        let out_slice = &mut token_logprobs[start + 1..start + 1 + score_rows];
                        let n_threads = score_rows.min(8);
                        if n_threads <= 1 {
                            for r in 0..score_rows {
                                let next_tok = prompt_slice[r] as usize;
                                let row = &logits[r * v_full..(r + 1) * v_full];
                                if next_tok < row.len() {
                                    let mut max_v = f32::NEG_INFINITY;
                                    for &v in row {
                                        if v > max_v {
                                            max_v = v;
                                        }
                                    }
                                    let mut sum_exp = 0.0f64;
                                    for &v in row {
                                        sum_exp += ((v - max_v) as f64).exp();
                                    }
                                    let lp = (row[next_tok] - max_v) as f64 - sum_exp.ln();
                                    out_slice[r] = Some(lp as f32);
                                }
                            }
                        } else {
                            let per = (score_rows + n_threads - 1) / n_threads;
                            let logits_ref = &logits;
                            std::thread::scope(|scope| {
                                for (ti, out_chunk) in out_slice.chunks_mut(per).enumerate() {
                                    let r_base = ti * per;
                                    let tok_chunk = &prompt_slice[r_base..r_base + out_chunk.len()];
                                    scope.spawn(move || {
                                        for (local_r, slot_out) in out_chunk.iter_mut().enumerate() {
                                            let r = r_base + local_r;
                                            let next_tok = tok_chunk[local_r] as usize;
                                            let row = &logits_ref[r * v_full..(r + 1) * v_full];
                                            if next_tok < row.len() {
                                                let mut max_v = f32::NEG_INFINITY;
                                                for &v in row {
                                                    if v > max_v {
                                                        max_v = v;
                                                    }
                                                }
                                                let mut sum_exp = 0.0f64;
                                                for &v in row {
                                                    sum_exp += ((v - max_v) as f64).exp();
                                                }
                                                let lp = (row[next_tok] - max_v) as f64 - sum_exp.ln();
                                                *slot_out = Some(lp as f32);
                                            }
                                        }
                                    });
                                }
                            });
                        }
                    }
                }
                None => {
                    ok = false;
                    break;
                }
            }
            start = end;
        }
        self.engine.reset_slot(sid);
        self.free_slots.push_back(sid);
        if ok {
            let _ = req.tx.send(TokenEvent::PromptLogprobs { token_logprobs });
        }
        let _ = req.tx.send(TokenEvent::Done {
            finish_reason: if ok { "length".to_string() } else { "error".to_string() },
            prompt_tokens: n,
            completion_tokens: 0,
            cached_tokens: 0,
        });
    }


    pub(super) fn admit_waiting_requests(&mut self) {
        // Pause admission while a pending LoRA swap is waiting for active slots to drain
        if !self.pending_lora_cmds.is_empty() {
            return;
        }
        if self.active.is_empty() {
            if let Some(pos) = self.waiting.iter().position(|r| r.params.prompt_echo_logprobs) {
                if let Some(req) = self.waiting.remove(pos) {
                    self.run_prompt_echo_logprobs(req);
                    return;
                }
            }
        }
        let engine = &mut self.engine;
        let active = &mut self.active;
        let waiting = &mut self.waiting;
        let slot_cache = &mut self.slot_cache;
        let slot_cache_salt = &mut self.slot_cache_salt;
        let slot_image_sigs = &mut self.slot_image_sigs;
        let slot_cached_first_tok = &mut self.slot_cached_first_tok;
        let slot_dspark_valid = &mut self.slot_dspark_valid;
        let slot_lineage = &mut self.slot_lineage;
        let next_lineage_id = &mut self.next_lineage_id;
        let free_slots = &mut self.free_slots;
        let active_count = &self.active_count;
        let waiting_count = &self.waiting_count;
        let prefix_cache_hits = &self.prefix_cache_hits;
        let prefix_tokens_saved = &self.prefix_tokens_saved;
        let cow_fork_hits = &self.cow_fork_hits;
        let cow_pages_shared = &self.cow_pages_shared;
        let kv_pool_used_pages = &self.kv_pool_used_pages;
        let swa = self.swa;
        let use_dspark = self.use_dspark;
        let eos = self.eos;
        let max_ctx = self.max_ctx;
        let tokenizer = Arc::clone(&self.tokenizer);
        let loop_breaks = self.loop_breaks.clone();
        let _watchdog = Arc::clone(&self.watchdog);
                //2. Zero-Copy CoW Shared-Prefix Admission:
                //   - Dynamic Leader-Follower Coalescing: if an active prefilling leader shares >= 512 tokens
                //     with this waiting request and hasn't reached that 512-aligned checkpoint yet, coalesce onto the
                //     leader so only 1 slot prefills the shared prefix and forks all siblings in 0.03 ms!
                //   - Non-Destructive L0 CoW Fan-Out: when hitting a warm free_slot (>= 512 toks) and other
                //     free slots exist, fork CoW pages into another free slot so the warm slot stays intact for fan-out!
                let mut deferred: Vec<PendingRequest> = Vec::new();
                let big_guard = NaiziBigSlotGuard::from_env();
                let min_coalesce_prefix = {
                    static MPFX: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
                    *MPFX.get_or_init(|| {
                        std::env::var("NAIZI_BURST_MIN_PREFIX")
                            .ok()
                            .and_then(|s| s.trim().parse::<usize>().ok())
                            .map(|v| (v.max(128)) & !127)
                            .unwrap_or(256)
                    })
                };
                while !free_slots.is_empty() {
                    let Some(mut req) = waiting.pop_front() else { break; };
                    if req.tx.is_closed() {
                        continue;
                    }
                    // Refresh LoRA cache salt against live lora_epoch so requests queued prior to a
                    // hot-swap never match warm KV slots generated under the previous LoRA adapter,
                    // while preserving any user tenant `cache_salt` prefix (e.g. `tenantA|lora:2:100`).
                    if req.params.lora_scale_q8 > 0 {
                        let live_epoch = self.lora_epoch.load(Ordering::Relaxed);
                        let expected_tag = format!("lora:{}:{}", live_epoch, req.params.lora_scale_q8);
                        if !req.cache_salt.as_deref().map(|s| s.ends_with(&expected_tag)).unwrap_or(false) {
                            let user_prefix = req.cache_salt.as_deref().and_then(|s| {
                                if let Some(idx) = s.rfind("|lora:") {
                                    let p = &s[..idx];
                                    if !p.is_empty() { Some(p.to_string()) } else { None }
                                } else if s.starts_with("lora:") {
                                    None
                                } else if !s.is_empty() {
                                    Some(s.to_string())
                                } else {
                                    None
                                }
                            });
                            req.cache_salt = crate::types::merge_lora_cache_salt(
                                user_prefix,
                                live_epoch,
                                req.params.lora_scale_q8,
                            );
                        }
                    }
                    if req.params.prompt_echo_logprobs {
                        deferred.push(req);
                        continue;
                    }
                    // Big-Slot Isolation Guard: caps concurrent giant-context requests (>= 64K..1M)
                    // to `NAIZI_BIG_SLOTS` (default 1) and reserves 1 slot when a big request is queued
                    // so small bursts cannot starve long-context jobs and multiple 1M prompts cannot OOM.
                    let active_big = active
                        .iter()
                        .filter(|s| big_guard.is_big_context(s.prompt_len))
                        .count();
                    let waiting_big = waiting
                        .iter()
                        .chain(deferred.iter())
                        .any(|w| !w.tx.is_closed() && big_guard.is_big_context(w.prompt_tokens.len()));
                    if !big_guard.can_admit(req.prompt_tokens.len(), active_big, free_slots.len(), waiting_big) {
                        deferred.push(req);
                        continue;
                    }
                    // Search free L1 GPU slots (0.00 ms) AND Hash-Sharded 3-Tier L2/L3 KV Store (< 1 ms CX-7 RDMA).
                    // Multimodal prompts use 128-bit per-image content digests so identical multi-turn images reuse L1/CoW KV
                    // with zero cross-image collision, while different images are strictly isolated.
                    let req_has_images = !req.images.is_empty();
                    let req_image_sigs: Vec<(usize, usize, u128)> = req
                        .images
                        .iter()
                        .map(|(span_start, prep_img)| {
                            (
                                *span_start,
                                span_start + prep_img.total_llm_tokens(),
                                naizi_vision::prepared_image_digest128(prep_img),
                            )
                        })
                        .collect();
                    let can_exact_replay = !req_has_images
                        && req.params.temperature <= 0.01
                        && !req.params.logprobs
                        && req.params.json_mode.is_none();
                    let mut best_pos: Option<usize> = None;
                    let mut best_hit_len: usize = 0;
                    let mut exact_replay_tok: Option<i32> = None;
                    for (fi, &sid) in free_slots.iter().enumerate() {
                        if slot_cache_salt[sid as usize] != req.cache_salt {
                            continue;
                        }
                        let c = &slot_cache[sid as usize];
                        if c.is_empty() {
                            continue;
                        }
                        if req.prompt_tokens.len() > c.len()
                            && req.prompt_tokens.starts_with(c)
                            && mm_prefix_compatible(&slot_image_sigs[sid as usize], &req_image_sigs, c.len())
                        {
                            if c.len() > best_hit_len {
                                best_hit_len = c.len();
                                best_pos = Some(fi);
                                exact_replay_tok = None;
                            }
                        } else if can_exact_replay
                            && slot_image_sigs[sid as usize].is_empty()
                            && req.prompt_tokens.len() == c.len()
                            && req.prompt_tokens == *c
                            && slot_cached_first_tok[sid as usize].is_some()
                            && c.len() > best_hit_len
                        {
                            best_hit_len = c.len();
                            best_pos = Some(fi);
                            exact_replay_tok = slot_cached_first_tok[sid as usize];
                        }
                    }

                    // Allow multimodal requests to reuse pure-text pre-image prefixes from L2/L3 KV Store
                    // (prevents cached=0 drop when swapping images after a shared text prefix).
                    let l23_match = if req.cache_salt.is_some() {
                        None
                    } else if req_has_images {
                        let first_img_start = req.images.iter().map(|(s, _)| *s).min().unwrap_or(0);
                        if first_img_start >= 64 {
                            engine.kv_store_find_longest(&req.prompt_tokens[..first_img_start])
                        } else {
                            None
                        }
                    } else {
                        engine.kv_store_find_longest(&req.prompt_tokens)
                    };
                    let best_cached_len = best_hit_len.max(l23_match.map(|m| m.1).unwrap_or(0));

                    //Coalesce onto an in-flight prefilling leader if it shares a longer >=256 prefix!
                    //Align to 128 tokens (M_eff == M zero-pad Blackwell FP8/NVFP4 tile + even ratio=2 + <=127 residual!)
                    if !req_has_images && matches!(engine.parallel_mode, ParallelMode::Tp2 | ParallelMode::Tp4) {
                        let mut best_leader: Option<(usize, usize)> = None;
                        for (ai, act) in active.iter().enumerate() {
                            if !act.is_prefilling() || act.tx.is_closed() || act.has_images || act.cache_salt != req.cache_salt {
                                continue;
                            }
                            let lcp = common_prefix_len(&req.prompt_tokens, &act.all_tokens);
                            let cp = lcp & !127;
                            if cp >= min_coalesce_prefix
                                && cp > best_cached_len
                                && act.prefill_pos < cp
                                && cp < req.prompt_tokens.len()
                                && cp < act.prompt_len
                            {
                                if best_leader.map(|(_, bcp)| cp > bcp).unwrap_or(true) {
                                    best_leader = Some((ai, cp));
                                }
                            }
                        }
                        if let Some((ai, cp)) = best_leader {
                            let cur_cp = active[ai].shared_prefix_len;
                            let next_cp = match cur_cp {
                                Some(old) if old >= 256 && old > active[ai].prefill_pos && old < cp => old,
                                _ => cp,
                            };
                            active[ai].shared_prefix_len = Some(next_cp);
                            deferred.push(req);
                            continue;
                        }
                    }

                    let use_l23 = match l23_match {
                        Some((_, l23_len, _, _)) => l23_len > best_hit_len,
                        None => false,
                    };

                    //KV Pool Oversubscription + GB10 UMA Admission Guard (active even when active.is_empty() for B036!):
                    let min_uma = uma_guard_min_mib();
                    let uma_low = min_uma > 0
                        && read_uma_mem_available_mib().map(|m| m < min_uma).unwrap_or(false);
                    let pool_cap = engine.kv_pool_total_pages().saturating_sub(64);
                    let active_rem_pages: usize = active
                        .iter()
                        .map(|sl| {
                            let rem = sl.prompt_len.saturating_sub(sl.prefill_pos) + sl.params.max_tokens.min(4096);
                            est_kv_pages_for_tokens(rem)
                        })
                        .sum();
                    let new_priv_toks = if !use_l23 && best_pos.is_some() && best_hit_len >= 512 {
                        req.prompt_tokens.len().saturating_sub(best_hit_len) + req.params.max_tokens.min(4096) + 512
                    } else {
                        req.prompt_tokens.len() + req.params.max_tokens.min(4096)
                    };
                    let new_need_pages = est_kv_pages_for_tokens(new_priv_toks);
                    let pool_over = !active.is_empty()
                        && engine.kv_pool_used_pages() + active_rem_pages + new_need_pages > pool_cap;
                    if uma_low || pool_over {
                        // First evict non-matching idle warm slots to L2/L3 to free physical pages & UMA headroom
                        let protect_sid = if !use_l23 { best_pos.map(|fi| free_slots[fi]) } else { None };
                        for &idle_sid in free_slots.iter() {
                            if !uma_low && engine.kv_pool_used_pages() + active_rem_pages + new_need_pages <= pool_cap {
                                break;
                            }
                            if Some(idle_sid) == protect_sid {
                                continue;
                            }
                            if !slot_cache[idle_sid as usize].is_empty() {
                                if slot_cache_salt[idle_sid as usize].is_none() && slot_image_sigs[idle_sid as usize].is_empty() {
                                    engine.kv_store_save_slot(idle_sid, &slot_cache[idle_sid as usize], slot_dspark_valid[idle_sid as usize]);
                                }
                                clear_slot_meta_at(slot_cache, slot_cache_salt, slot_image_sigs, slot_cached_first_tok, slot_dspark_valid, slot_lineage, idle_sid);
                                engine.reset_slot(idle_sid);
                            }
                        }
                        #[cfg(target_os = "linux")]
                        if uma_low {
                            // SAFETY: glibc malloc_trim(0) safely returns freed arena pages to the OS.
                            unsafe { libc::malloc_trim(0); }
                        }
                        let still_uma_low = min_uma > 0
                            && !active.is_empty()
                            && read_uma_mem_available_mib().map(|m| m < min_uma).unwrap_or(false);
                        let still_pool_over = !active.is_empty()
                            && engine.kv_pool_used_pages() + active_rem_pages + new_need_pages > pool_cap;
                        if still_uma_low || still_pool_over {
                            deferred.push(req);
                            continue;
                        }
                    }

                    let mut restored_l2_len: usize = 0;
                    let mut restored_l2_ds: bool = false;
                    let (slot_id, prefill_start, dspark_ok) = if !use_l23 && best_pos.is_some() {
                        let Some(fi) = best_pos else { continue; };
                        let warm_sid = free_slots[fi];
                        //Non-Destructive L0 CoW Fan-Out! Preserve warm_sid if another free slot is available.
                        let forked_opt = if matches!(engine.parallel_mode, ParallelMode::Tp2 | ParallelMode::Tp4)
                            && best_hit_len >= 512
                            && free_slots.len() >= 2
                        {
                            let dst_idx = free_slots
                                .iter()
                                .enumerate()
                                .find(|&(idx, &sid)| idx != fi && slot_cache[sid as usize].is_empty())
                                .map(|(idx, _)| idx)
                                .or_else(|| (0..free_slots.len()).find(|&idx| idx != fi));
                            if let Some(d_idx) = dst_idx {
                                let Some(dst_sid) = free_slots.remove(d_idx) else { continue; };
                                if !slot_cache[dst_sid as usize].is_empty() {
                                    if slot_cache_salt[dst_sid as usize].is_none() && slot_image_sigs[dst_sid as usize].is_empty() {
                                        engine.kv_store_save_slot(
                                            dst_sid,
                                            &slot_cache[dst_sid as usize],
                                            slot_dspark_valid[dst_sid as usize],
                                        );
                                    }
                                    clear_slot_meta_at(slot_cache, slot_cache_salt, slot_image_sigs, slot_cached_first_tok, slot_dspark_valid, slot_lineage, dst_sid);
                                }
                                if let Some(shared_pgs) = engine.fork_slot_kv(warm_sid, dst_sid, best_hit_len) {
                                    // Preserve hot shared-prefix LRU order: move warm_sid to MRU tail.
                                    if let Some(w_pos) = free_slots.iter().position(|&s| s == warm_sid) {
                                        free_slots.remove(w_pos);
                                        free_slots.push_back(warm_sid);
                                    }
                                    link_cow_lineage_at(slot_lineage, next_lineage_id, warm_sid, dst_sid);
                                    cow_fork_hits.fetch_add(1, Ordering::Relaxed);
                                    cow_pages_shared.fetch_add(shared_pgs as u64, Ordering::Relaxed);
                                    prefix_cache_hits.fetch_add(1, Ordering::Relaxed);
                                    prefix_tokens_saved.fetch_add(best_hit_len as u64, Ordering::Relaxed);
                                    let ds_ok = use_dspark
                                        && (slot_dspark_valid[warm_sid as usize]
                                            || (req.prompt_tokens.len() - best_hit_len) >= swa);
                                    Some((dst_sid, best_hit_len, ds_ok))
                                } else {
                                    engine.reset_slot(dst_sid);
                                    free_slots.push_back(dst_sid);
                                    None
                                }
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        if let Some(res) = forked_opt {
                            res
                        } else {
                            let Some(w_pos) = free_slots.iter().position(|&s| s == warm_sid) else { continue; };
                            let Some(sid) = free_slots.remove(w_pos) else { continue; };
                            prefix_cache_hits.fetch_add(1, Ordering::Relaxed);
                            prefix_tokens_saved.fetch_add(best_hit_len as u64, Ordering::Relaxed);
                            let ds_ok = use_dspark
                                && (slot_dspark_valid[sid as usize]
                                    || (req.prompt_tokens.len() - best_hit_len) >= swa);
                            (sid, best_hit_len, ds_ok)
                        }
                    } else {
                        //Pick an empty slot first, or oldest warm slot (promoting evicted warm KV -> L2 RDMA Pool!)
                        let evict_idx = free_slots
                            .iter()
                            .position(|&sid| slot_cache[sid as usize].is_empty())
                            .unwrap_or(0);
                        let Some(sid) = free_slots.remove(evict_idx) else { continue; };
                        if !slot_cache[sid as usize].is_empty() {
                            if slot_cache_salt[sid as usize].is_none() && slot_image_sigs[sid as usize].is_empty() {
                                engine.kv_store_save_slot(sid, &slot_cache[sid as usize], slot_dspark_valid[sid as usize]);
                            }
                            clear_slot_meta_at(slot_cache, slot_cache_salt, slot_image_sigs, slot_cached_first_tok, slot_dspark_valid, slot_lineage, sid);
                        }
                        if use_l23 {
                            let Some((key, _, _, _)) = l23_match else { continue; };
                            if let Some((hit_len, ds_valid, _tier, _us)) = engine.kv_store_restore_to_slot(sid, key) {
                                prefix_cache_hits.fetch_add(1, Ordering::Relaxed);
                                prefix_tokens_saved.fetch_add(hit_len as u64, Ordering::Relaxed);
                                restored_l2_len = hit_len;
                                restored_l2_ds = ds_valid;
                                let ds_ok = use_dspark && (ds_valid || (req.prompt_tokens.len() - hit_len) >= swa);
                                (sid, hit_len, ds_ok)
                            } else {
                                engine.reset_slot(sid);
                                (sid, 0, use_dspark)
                            }
                        } else {
                            engine.reset_slot(sid);
                            (sid, 0, use_dspark)
                        }
                    };

                    //Ensure Shared Paged FP4 Pool has ample pages for this request by reclaiming idle cached free_slots if needed!
                    let need_toks = req.prompt_tokens.len().saturating_sub(prefill_start) + req.params.max_tokens.min(16384) + 4096;
                    if engine.kv_pool_free_tokens() < need_toks {
                        for &idle_sid in free_slots.iter() {
                            if engine.kv_pool_free_tokens() >= need_toks {
                                break;
                            }
                            if !slot_cache[idle_sid as usize].is_empty() {
                                if slot_cache_salt[idle_sid as usize].is_none() && slot_image_sigs[idle_sid as usize].is_empty() {
                                    engine.kv_store_save_slot(idle_sid, &slot_cache[idle_sid as usize], slot_dspark_valid[idle_sid as usize]);
                                }
                                clear_slot_meta_at(slot_cache, slot_cache_salt, slot_image_sigs, slot_cached_first_tok, slot_dspark_valid, slot_lineage, idle_sid);
                                engine.reset_slot(idle_sid);
                            }
                        }
                    }

                    let mut encoded_spans: Vec<(usize, Arc<[u16]>)> = Vec::with_capacity(req.images.len());
                    if req_has_images {
                        let mut enc_err = false;
                        for (span_start, prep_img) in &req.images {
                            // Skip ViT encoding for image spans already materialized inside the warm KV prefix!
                            let span_end = span_start + prep_img.total_llm_tokens();
                            if span_end <= prefill_start {
                                continue;
                            }
                            match engine.encode_image_span(prep_img) {
                                Ok(span_emb) => encoded_spans.push((*span_start, span_emb)),
                                Err(e) => {
                                    eprintln!("[NaiZi Vision] Image encode failed: {}", e);
                                    enc_err = true;
                                    break;
                                }
                            }
                        }
                        if enc_err {
                            clear_slot_meta_at(slot_cache, slot_cache_salt, slot_image_sigs, slot_cached_first_tok, slot_dspark_valid, slot_lineage, slot_id);
                            engine.reset_slot(slot_id);
                            free_slots.push_back(slot_id);
                            let _ = req.tx.send(TokenEvent::Done {
                                finish_reason: "error".to_string(),
                                prompt_tokens: req.prompt_tokens.len(),
                                completion_tokens: 0,
                                cached_tokens: prefill_start,
                            });
                            continue;
                        }
                    }
                    let prompt_len = req.prompt_tokens.len();
                    let prompt_sig = SpecMem::prompt_signature(&req.prompt_tokens);
                    let (slot_params, seed) = resolve_slot_params(req.params.clone(), slot_id);
                    let l2_fanout_prefix = if !req_has_images
                        && matches!(engine.parallel_mode, ParallelMode::Tp2 | ParallelMode::Tp4)
                        && restored_l2_len >= 512
                        && !waiting.is_empty()
                        && !free_slots.is_empty()
                    {
                        Some(req.prompt_tokens[..restored_l2_len].to_vec())
                    } else {
                        None
                    };
                    let first_img_start = req.images.iter().map(|(s, _)| *s).min().unwrap_or(usize::MAX);
                    let safe_shared_prefix_len = req.shared_prefix_len.filter(|&cp| !req_has_images || cp <= first_img_start);
                    let mut new_slot = ActiveSlot {
                        slot_id,
                        all_tokens: req.prompt_tokens,
                        prompt_len,
                        cached_tokens: prefill_start,
                        cache_salt: req.cache_salt,
                        prompt_sig,
                        shared_prefix_len: safe_shared_prefix_len,
                        image_spans: encoded_spans,
                        image_sigs: req_image_sigs,
                        has_images: req_has_images,
                        prefill_pos: prefill_start,
                        yoco_swa_floor: prefill_start,
                        apos: if prefill_start > 0 { (prefill_start - 1) as i32 } else { -1 },
                        root_tok: -1,
                        dspark_seeded: dspark_ok,
                        generated_ids: Vec::with_capacity(slot_params.max_tokens.min(1024)),
                        phase_tok_start: 0,
                        decoded_len: 0,
                        decode_tok_anchor: 0,
                        stop_tail: String::new(),
                        in_thinking: slot_params.start_in_thinking,
                        force_close_think: false,
                        thinking_tokens: 0,
                        conf_calib: if slot_params.temperature <= 0.01 { 1.18f32 } else { 1.12f32 },
                        params: slot_params,
                        rng_state: seed,
                        suffix_idx: crate::suffix_automaton::NaiziSuffixIndex::new(),
                        tage_ras: crate::tage_ras::NaiziTageRas::new(),
                        prediction_oracle: crate::suffix_automaton::NaiziPredictionOracle::from_tokens(req.prediction_tokens),
                        ngram4: std::collections::HashMap::new(),
                        ngram3: std::collections::HashMap::new(),
                        ngram_indexed_len: 0,
                        accept_ema: 2.8f32,
                        draft_width_guard: crate::sampling::NaiziDraftWidthGuard::new(5),
                        reject_hint_pos: 0,
                        reject_hint_toks: [-1; 4],
                        reject_hint_len: 0,
                        json_grammar: req.params.build_json_grammar(),
                        tx: req.tx,
                    };
                    if let Some(ftok) = exact_replay_tok {
                        let done_first = new_slot.emit_token_with_logprob(ftok, eos, max_ctx, &tokenizer, &loop_breaks, None);
                        if done_first {
                            self.generation_tokens_total.fetch_add(1, Ordering::Relaxed);
                            clear_slot_meta_at(slot_cache, slot_cache_salt, slot_image_sigs, slot_cached_first_tok, slot_dspark_valid, slot_lineage, slot_id);
                            engine.reset_slot(slot_id);
                            free_slots.push_back(slot_id);
                            continue;
                        }
                        new_slot.root_tok = ftok;
                    }
                    active.push(new_slot);

                    // L2-Restore-Once + Instant L0 CoW Fan-Out:
                    // Unpack once into `slot_id` and CoW-fork unsalted waiting siblings in O(pages).
                    if let Some(ref pfx) = l2_fanout_prefix {
                        let plen = pfx.len();
                        let mut keep_w: VecDeque<PendingRequest> = VecDeque::with_capacity(waiting.len());
                        while let Some(wreq) = waiting.pop_front() {
                            if wreq.tx.is_closed() {
                                continue;
                            }
                            let cur_active_big = active.iter().filter(|x| big_guard.is_big_context(x.prompt_len)).count();
                            let w_priv_toks = wreq.prompt_tokens.len().saturating_sub(plen) + 2048;
                            if !free_slots.is_empty()
                                && big_guard.can_admit(wreq.prompt_tokens.len(), cur_active_big, free_slots.len(), false)
                                && engine.kv_pool_free_tokens() >= w_priv_toks
                                && wreq.cache_salt.is_none()
                                && wreq.images.is_empty()
                                && !wreq.params.prompt_echo_logprobs
                                && wreq.prompt_tokens.len() > plen
                                && wreq.prompt_tokens[..plen] == pfx[..]
                            {
                                let evict_idx = free_slots
                                    .iter()
                                    .position(|&sid| slot_cache[sid as usize].is_empty())
                                    .unwrap_or(0);
                                let Some(dst_sid) = free_slots.remove(evict_idx) else { break; };
                                if !slot_cache[dst_sid as usize].is_empty() {
                                    if slot_cache_salt[dst_sid as usize].is_none() && slot_image_sigs[dst_sid as usize].is_empty() {
                                        engine.kv_store_save_slot(
                                            dst_sid,
                                            &slot_cache[dst_sid as usize],
                                            slot_dspark_valid[dst_sid as usize],
                                        );
                                    }
                                    clear_slot_meta_at(slot_cache, slot_cache_salt, slot_image_sigs, slot_cached_first_tok, slot_dspark_valid, slot_lineage, dst_sid);
                                }
                                if let Some(shared_pgs) = engine.fork_slot_kv(slot_id, dst_sid, plen) {
                                    link_cow_lineage_at(slot_lineage, next_lineage_id, slot_id, dst_sid);
                                    cow_fork_hits.fetch_add(1, Ordering::Relaxed);
                                    cow_pages_shared.fetch_add(shared_pgs as u64, Ordering::Relaxed);
                                    prefix_cache_hits.fetch_add(1, Ordering::Relaxed);
                                    prefix_tokens_saved.fetch_add(plen as u64, Ordering::Relaxed);
                                    let w_plen = wreq.prompt_tokens.len();
                                    let w_psig = SpecMem::prompt_signature(&wreq.prompt_tokens);
                                    let ds_ok = use_dspark && (restored_l2_ds || (w_plen - plen) >= swa);
                                    let (w_params, w_seed) = resolve_slot_params(wreq.params.clone(), dst_sid);
                                    active.push(ActiveSlot {
                                        slot_id: dst_sid,
                                        all_tokens: wreq.prompt_tokens,
                                        prompt_len: w_plen,
                                        cached_tokens: plen,
                                        cache_salt: wreq.cache_salt,
                                        prompt_sig: w_psig,
                                        shared_prefix_len: wreq.shared_prefix_len,
                                        image_spans: Vec::new(),
                                        image_sigs: Vec::new(),
                                        has_images: false,
                                        prefill_pos: plen,
                                        yoco_swa_floor: plen,
                                        apos: (plen - 1) as i32,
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
                                        rng_state: w_seed,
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
                                    clear_slot_meta_at(slot_cache, slot_cache_salt, slot_image_sigs, slot_cached_first_tok, slot_dspark_valid, slot_lineage, dst_sid);
                                    engine.reset_slot(dst_sid);
                                    free_slots.push_back(dst_sid);
                                }
                            }
                            keep_w.push_back(wreq);
                        }
                        *waiting = keep_w;
                    }
                }
                while let Some(dreq) = deferred.pop() {
                    waiting.push_front(dreq);
                }
                active_count.store(active.len() as u64, Ordering::Relaxed);
                waiting_count.store(waiting.len() as u64, Ordering::Relaxed);
                kv_pool_used_pages.store(engine.kv_pool_used_pages() as u64, Ordering::Relaxed);

    }

}