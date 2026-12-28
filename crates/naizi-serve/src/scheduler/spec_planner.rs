//! Scheduler Speculative Planning & Verification: O(1) Lookup, Binary-Root Tree-DSpark & Exact Rejection.

use super::*;

impl SchedulerLoop {
    pub(super) fn prepare_dspark_speculative_batch(&mut self, dec_indices: &[usize]) -> Option<SpeculativeBatch> {
        let pad = self.pad;
        let eos = self.eos;
        let img_tok = self.img_tok;
        let k_spec = self.k_spec;
        let lookup_on = self.lookup_on;
        let adaptive_on = self.adaptive_on;
        let chain2_on = self.chain2_on;
        let narrow_dspark_on = self.narrow_dspark_on;
        let tree_dspark_on = self.tree_dspark_on;
                    let b = dec_indices.len();
                    let all_greedy = dec_indices.iter().all(|&idx| self.active[idx].params.temperature <= 0.01);

                    // 4a. Elastic Suffix Automaton + 2-Tier SpecMem Lookup (K<=24..31 on B=1, K<=12 on B<=4, K<=10 on B<=8 -> M<=192 CUDA Graph!)
                    let wide_k = suffix_wide_max_k();
                    let max_lk = if b == 1 {
                        wide_k
                    } else if b <= 4 {
                        12usize.min(wide_k)
                    } else if b <= 8 {
                        10usize.min(wide_k)
                    } else if b <= 16 {
                        6
                    } else if b <= 32 {
                        5
                    } else {
                        3
                    };
                    let (lk_drafts, sm_hint_b0, all_lookup_hit) = self.collect_lookup_drafts(dec_indices, max_lk, eos, lookup_on);

                    let mut slot_drafts: Vec<Vec<i32>> = vec![Vec::new(); b];
                    let mut slot_confs: Vec<Vec<f32>> = vec![Vec::new(); b];
                    let mut slot_draft_q: Vec<Vec<Vec<(i32, f32)>>> = vec![Vec::new(); b];
                    let mut is_lookup_slot: Vec<bool> = vec![false; b];
                    let mut tree_b_toks: [i32; 3] = [-1; 3];
                    let mut tree_b_confs: [f32; 3] = [0.0; 3]; // [p_b0_est, cb1, cb2]
                    let mut tree_b_q: [Vec<(i32, f32)>; 2] = [Vec::new(), Vec::new()];
                    let mut tree_c_toks: [i32; 2] = [-1; 2];
                    let mut tree_c_confs: [f32; 2] = [0.0; 2]; // [p_a0*p_c1_est, cc2]
                    let mut tree_c_q: Vec<(i32, f32)> = Vec::new();
                    let mut tree_d_tok: i32 = -1;
                    let mut tree_d_conf: f32 = 0.0;
                    let mut tree_has_b = false;
                    let mut tree_has_c = false;
                    let mut tree_has_d = false;
                    let mut t_draft_est_ms: f32 = 0.0;

                    if all_lookup_hit {
                        self.plan_all_lookup_hit_drafts(
                            dec_indices,
                            &lk_drafts,
                            wide_k,
                            max_lk,
                            &mut slot_drafts,
                            &mut slot_confs,
                            &mut is_lookup_slot,
                        );
                    } else if tree_dspark_on
                        && b == 1
                        && k_spec == 5
                        && matches!(self.engine.parallel_mode, naizi_engine::ParallelMode::Tp2 | naizi_engine::ParallelMode::Tp4)
                        && (!all_greedy || self.active[dec_indices[0]].accept_ema < {
                            static TREE_MAX_EMA: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
                            *TREE_MAX_EMA.get_or_init(|| {
                                std::env::var("NAIZI_TREE_MAX_EMA")
                                    .ok()
                                    .and_then(|v| v.parse::<f32>().ok())
                                    .unwrap_or(99.0f32)
                            })
                        })
                    {
                        static MAX_K_TREE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
                        let max_k_tree = *MAX_K_TREE.get_or_init(|| {
                            std::env::var("NAIZI_DSPARK_MAX_K")
                                .ok()
                                .and_then(|v| v.parse::<usize>().ok())
                                .unwrap_or(8)
                                .clamp(5, 8)
                        });
                        let idx0 = dec_indices[0];
                        let is_emc0 = self.active[idx0].params.temperature > 0.01 && DsparkSampleParams::emc_enabled_for(b);
                        let k_tree_thresh = if is_emc0 { 0.45f32 } else { 0.40f32 };
                        let ema0 = self.active[idx0].accept_ema;
                        let k_tree: usize = if ema0 < k_tree_thresh {
                            3
                        } else if chain2_on {
                            // Keep exact trained dspark_block_size=5 so in-distribution Chain-2 (5+5=10)
                            // fires cleanly on Code/Structured/Prose instead of out-of-distribution single-pass K=7..8!
                            5
                        } else if ema0 < 2.1f32 {
                            5
                        } else if ema0 < 3.6f32 {
                            7usize.min(max_k_tree)
                        } else {
                            max_k_tree
                        };
                        let sp0 = {
                            let s0 = &self.active[idx0];
                            DsparkSampleParams::coupled_for(
                                b,
                                s0.params.seed,
                                s0.apos + 2,
                                s0.params.temperature,
                                s0.params.top_p,
                                s0.params.top_k,
                            )
                        };
                        // Overlap root token L1 Engram NVMe fetch behind 2.65 ms D-Spark Tree GPU draft!
                        {
                            let c0 = Self::slot_root_ctx4(&self.active[idx0], pad, img_tok);
                            self.engine.warm_engram_l1(&[c0]);
                        }
                        let (td, tc, td_top32, d_ms_raw) = try_step!(self, None, self.engine.draft_dspark_tree(
                            self.active[idx0].slot_id,
                            self.active[idx0].root_tok,
                            self.active[idx0].apos,
                            k_tree,
                            sp0,
                        ), "dspark_tree");
                        let d_ms = d_ms_raw as f32;
                        if d_ms < 25.0f32 {
                            self.draft_ms_ema[1] = 0.78f32 * self.draft_ms_ema[1] + 0.22f32 * d_ms;
                        }
                        t_draft_est_ms = self.draft_ms_ema[1];
                        let (ref lk, is4, is_same_sm, mlen) = lk_drafts[0];
                        // Only promote single-slot lookup over D-Spark when D-Spark agrees on token 0 (eliminates 58ms match=0 disasters!)
                        let lk_agrees = is4 && lk.len() >= 4 && (is_same_sm || lk[0] == td[0]);
                        if lookup_on && lk_agrees {
                            let mut cap = lk.len().min(if is_same_sm || mlen >= 16 {
                                wide_k
                            } else if mlen >= 10 {
                                13usize.min(wide_k)
                            } else if mlen >= 6 {
                                9usize.min(wide_k)
                            } else {
                                6
                            });
                            if cap > 15 {
                                let aligned_m = ((cap + 1) & !3).max(16);
                                cap = aligned_m - 1;
                            }
                            slot_drafts[0] = lk[..cap].to_vec();
                            slot_confs[0] = vec![if mlen >= 10 || is_same_sm { 0.96f32 } else { 0.94f32 }; cap];
                            is_lookup_slot[0] = true;
                        } else {
                            let base_a = k_tree.min(5);
                            slot_drafts[0].extend_from_slice(&td[0..base_a]);
                            slot_confs[0].extend_from_slice(&tc[0..base_a]);
                            if k_tree > 5 {
                                let ext = k_tree - 5;
                                slot_drafts[0].extend_from_slice(&td[11..11 + ext]);
                                slot_confs[0].extend_from_slice(&tc[11..11 + ext]);
                            }
                            if !td_top32.is_empty() {
                                for j in 0..base_a {
                                    slot_draft_q[0].push(extract_q_slice(&td_top32, j));
                                }
                                if k_tree > 5 {
                                    for j in 0..(k_tree - 5) {
                                        slot_draft_q[0].push(extract_q_slice(&td_top32, 8 + j));
                                    }
                                }
                                tree_b_q[0] = extract_q_slice(&td_top32, 5);
                                tree_b_q[1] = extract_q_slice(&td_top32, 6);
                                tree_c_q = extract_q_slice(&td_top32, 7);
                            }
                            let calib = self.active[idx0].conf_calib;
                            let cpow = dspark_conf_pow();
                            let map_c = |cf: f32| -> f32 {
                                let base = cf.clamp(0.0, 1.0);
                                let shaped = base.powf(cpow);
                                (shaped * calib).min(0.995f32)
                            };
                            let mut surv = 1.0f32;
                            let mut cal5 = [0.0f32; 5];
                            for (j, &cf) in slot_confs[0].iter().enumerate() {
                                let mc = map_c(cf);
                                if j < 5 {
                                    cal5[j] = mc;
                                }
                                surv *= mc;
                            }
                            let (dual_on_c2, c_th_c2, p_th_c2, _) = c1_dual_cutoff_cfg();
                            let prefix_unpruned = !dual_on_c2
                                || naizi_dual_conf_prefix_limit(&cal5, 5, c_th_c2, p_th_c2) >= 5;
                            let last_tok = *slot_drafts[0].last().unwrap_or(&-1);
                            static CHAIN2_MIN_EMA: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
                            let chain2_min_ema = *CHAIN2_MIN_EMA.get_or_init(|| {
                                std::env::var("NAIZI_CHAIN2_MIN_EMA")
                                    .ok()
                                    .and_then(|v| v.parse::<f32>().ok())
                                    .unwrap_or(1.65f32)
                            });
                            static CHAIN2_THRESH_T0: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
                            let c2_t0 = *CHAIN2_THRESH_T0.get_or_init(|| {
                                // Gate Chain-2 to high-survival stretches without starving code/structured runs.
                                std::env::var("NAIZI_CHAIN2_THRESH")
                                    .ok()
                                    .and_then(|v| v.parse::<f32>().ok())
                                    .unwrap_or(0.30f32)
                            });
                            let c2_thresh = if self.active[idx0].params.temperature <= 0.01 {
                                c2_t0
                            } else if self.active[idx0].params.temperature <= 0.35 {
                                (c2_t0 + 0.14f32).min(0.66f32)
                            } else {
                                (c2_t0 + 0.24f32).min(0.76f32)
                            };
                            if chain2_on
                                && k_tree == 5
                                && self.active[idx0].accept_ema >= chain2_min_ema
                                && prefix_unpruned
                                && cal5[4] >= 0.62f32
                                && last_tok != eos
                                && last_tok != TOK_EOT
                                && surv >= c2_thresh
                            {
                                // Overlap Round-1 a0..a4 L1 Engram NVMe fetch behind ~2.4 ms Chain-2 GPU draft!
                                // Only warm when Chain-2 actually runs so we never serialize ahead of start_split_l1_l14.
                                let warm_r1 = Self::slot_draft_span_ctx4(&self.active[idx0], &slot_drafts[0], 0, base_a, pad, img_tok);
                                self.engine.warm_engram_l1(&warm_r1);
                                let slot_id0 = self.active[idx0].slot_id;
                                let orig_apos0 = self.active[idx0].apos;
                                let c2_items = [(slot_id0, last_tok, orig_apos0, orig_apos0 + 5)];
                                let sp2 = {
                                    let s0 = &self.active[idx0];
                                    DsparkSampleParams::coupled_for(
                                        b,
                                        s0.params.seed,
                                        s0.apos + 7,
                                        s0.params.temperature,
                                        s0.params.top_p,
                                        s0.params.top_k,
                                    )
                                };
                                let (r2_drafts, r2_confs, r2_top32, c2_ms) = try_step!(
                                    self, None,
                                    self.engine.draft_dspark_batch_chain2(&c2_items, &[sp2]),
                                    "dspark_tree_chain2"
                                );
                                t_draft_est_ms += (c2_ms as f32).clamp(1.2f32, 4.5f32);
                                slot_drafts[0].extend_from_slice(&r2_drafts[0..5]);
                                let mut surv_c2 = 1.0f32;
                                let mut cal_c2_last = 0.0f32;
                                for &cf in &r2_confs[0..5] {
                                    let adj = (cf * 0.98f32).clamp(0.0, 1.0);
                                    slot_confs[0].push(adj);
                                    let mc = map_c(adj);
                                    cal_c2_last = mc;
                                    surv_c2 *= mc;
                                }
                                if !r2_top32.is_empty() {
                                    for j in 0..5 {
                                        slot_draft_q[0].push(extract_q_slice(&r2_top32, j));
                                    }
                                }
                                // Adaptive Chain-3 (K=15 -> M=16) & Chain-4 (K=19 -> M=20) on high-survival Code/Structured!
                                static CHAIN3_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                                let chain3_on = *CHAIN3_ON.get_or_init(|| {
                                    std::env::var("NAIZI_CHAIN3").map(|v| v != "0").unwrap_or(true)
                                });
                                static CHAIN3_THRESH_T0: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
                                let c3_t0 = *CHAIN3_THRESH_T0.get_or_init(|| {
                                    std::env::var("NAIZI_CHAIN3_THRESH")
                                        .ok()
                                        .and_then(|v| v.parse::<f32>().ok())
                                        .unwrap_or(0.36f32)
                                });
                                let c3_thresh = if self.active[idx0].params.temperature <= 0.01 {
                                    c3_t0
                                } else {
                                    (c3_t0 + 0.16f32).min(0.72f32)
                                };
                                let last_tok2 = *slot_drafts[0].last().unwrap_or(&-1);
                                let rem_for_c3 = self.active[idx0]
                                    .params
                                    .max_tokens
                                    .saturating_sub(self.active[idx0].generated_ids.len() + 1);
                                if chain3_on
                                    && rem_for_c3 >= 12
                                    && cal_c2_last >= 0.68f32
                                    && last_tok2 != eos
                                    && last_tok2 != TOK_EOT
                                    && surv_c2 >= c3_thresh
                                {
                                    // Overlap Round-2 a5..a9 L1 Engram NVMe fetch behind ~2.8 ms Chain-3 GPU draft!
                                    let warm_r2 = Self::slot_draft_span_ctx4(&self.active[idx0], &slot_drafts[0], 5, 10, pad, img_tok);
                                    self.engine.warm_engram_l1(&warm_r2);
                                    let c3_items = [(slot_id0, last_tok2, orig_apos0, orig_apos0 + 10)];
                                    let sp3 = {
                                        let s0 = &self.active[idx0];
                                        DsparkSampleParams::coupled_for(
                                            b,
                                            s0.params.seed,
                                            s0.apos + 12,
                                            s0.params.temperature,
                                            s0.params.top_p,
                                            s0.params.top_k,
                                        )
                                    };
                                    let (r3_drafts, r3_confs, r3_top32, c3_ms) = try_step!(
                                        self, None,
                                        self.engine.draft_dspark_batch_chain_round(&c3_items, &[sp3], 3),
                                        "dspark_tree_chain3"
                                    );
                                    t_draft_est_ms += (c3_ms as f32).clamp(1.2f32, 4.5f32);
                                    slot_drafts[0].extend_from_slice(&r3_drafts[0..5]);
                                    let mut surv_c3 = 1.0f32;
                                    for &cf in &r3_confs[0..5] {
                                        let adj = (cf * 0.96f32).clamp(0.0, 1.0);
                                        slot_confs[0].push(adj);
                                        surv_c3 *= map_c(adj);
                                    }
                                    if !r3_top32.is_empty() {
                                        for j in 0..5 {
                                            slot_draft_q[0].push(extract_q_slice(&r3_top32, j));
                                        }
                                    }
                                    // Chain-4 (K=19 -> M=20) on ultra-high-survival Structured JSON / boilerplate Code!
                                    static CHAIN4_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                                    let chain4_on = *CHAIN4_ON.get_or_init(|| {
                                        std::env::var("NAIZI_CHAIN4").map(|v| v != "0").unwrap_or(true)
                                    });
                                    let last_tok3 = *slot_drafts[0].last().unwrap_or(&-1);
                                    if chain4_on
                                        && self.active[idx0].params.temperature <= 0.01
                                        && rem_for_c3 >= 18
                                        && last_tok3 != eos
                                        && last_tok3 != TOK_EOT
                                        && surv_c3 >= 0.58f32
                                    {
                                        // Overlap Round-3 a10..a14 L1 Engram NVMe fetch behind ~2.8 ms Chain-4 GPU draft!
                                        let warm_r3 = Self::slot_draft_span_ctx4(&self.active[idx0], &slot_drafts[0], 10, 15, pad, img_tok);
                                        self.engine.warm_engram_l1(&warm_r3);
                                        let c4_items = [(slot_id0, last_tok3, orig_apos0, orig_apos0 + 15)];
                                        let sp4 = {
                                            let s0 = &self.active[idx0];
                                            DsparkSampleParams::coupled_for(
                                                b,
                                                s0.params.seed,
                                                s0.apos + 17,
                                                s0.params.temperature,
                                                s0.params.top_p,
                                                s0.params.top_k,
                                            )
                                        };
                                        let (r4_drafts, r4_confs, r4_top32, c4_ms) = try_step!(
                                            self, None,
                                            self.engine.draft_dspark_batch_chain_round(&c4_items, &[sp4], 4),
                                            "dspark_tree_chain4"
                                        );
                                        t_draft_est_ms += (c4_ms as f32).clamp(1.2f32, 4.5f32);
                                        slot_drafts[0].extend_from_slice(&r4_drafts[0..4]);
                                        for &cf in &r4_confs[0..4] {
                                            slot_confs[0].push((cf * 0.94f32).clamp(0.0, 1.0));
                                        }
                                        if !r4_top32.is_empty() {
                                            for j in 0..4 {
                                                slot_draft_q[0].push(extract_q_slice(&r4_top32, j));
                                            }
                                        }
                                    }
                                }
                            } else {
                                let p_a0 = map_c(tc[0]).clamp(0.01, 0.995);
                                if td[5] >= 0 && td[5] != td[0] && td[5] != eos && td[5] != TOK_EOT {
                                    let gap0 = tc[5].max(0.0f32);
                                    let p_b0 = (p_a0 * (-gap0 * 0.45f32).exp())
                                        .min((1.0f32 - p_a0) * 0.90f32)
                                        .clamp(0.0f32, 0.48f32);
                                    tree_b_toks = [td[5], td[6], td[7]];
                                    tree_b_confs = [p_b0, map_c(tc[6]), map_c(tc[7])];
                                    tree_has_b = true;
                                }
                                // Hybrid SpecMem-assisted Branch B injection when SpecMem has an alternate continuation!
                                if let Some(ref smh) = sm_hint_b0 {
                                    if smh[0] != td[0] && smh[0] != eos && smh[0] != TOK_EOT && (!tree_has_b || tree_b_confs[0] < 0.16f32) {
                                        let t1 = smh.get(1).copied().unwrap_or(-1);
                                        let t2 = smh.get(2).copied().unwrap_or(-1);
                                        tree_b_toks = [smh[0], t1, t2];
                                        tree_b_confs = [
                                            ((1.0f32 - p_a0) * 0.45f32).clamp(0.14f32, 0.42f32),
                                            if t1 >= 0 { 0.65f32 } else { 0.0f32 },
                                            if t2 >= 0 { 0.60f32 } else { 0.0f32 },
                                        ];
                                        tree_has_b = true;
                                    }
                                }
                                if td[8] >= 0 && td[8] != td[1] && td[8] != eos && td[8] != TOK_EOT {
                                    let p_a1 = map_c(tc[1]).clamp(0.01, 0.995);
                                    let gap1 = tc[8].max(0.0f32);
                                    let p_c1_cond = (p_a1 * (-gap1 * 0.45f32).exp())
                                        .min((1.0f32 - p_a1) * 0.90f32)
                                        .clamp(0.0f32, 0.45f32);
                                    tree_c_toks = [td[8], td[9]];
                                    tree_c_confs = [p_a0 * p_c1_cond, map_c(tc[9])];
                                    tree_has_c = true;
                                }
                                if td[10] >= 0 && td[10] != td[0] && td[10] != tree_b_toks[0] && td[10] != eos && td[10] != TOK_EOT {
                                    let gap_d0 = tc[10].max(0.0f32);
                                    let rem_p = (1.0f32 - p_a0 - if tree_has_b { tree_b_confs[0] } else { 0.0f32 }).max(0.0f32);
                                    tree_d_tok = td[10];
                                    tree_d_conf = (p_a0 * (-gap_d0 * 0.45f32).exp())
                                        .min(rem_p * 0.85f32)
                                        .clamp(0.0f32, 0.28f32);
                                    tree_has_d = tree_d_conf >= 0.22f32;
                                }
                            }
                        }
                    } else {
                        t_draft_est_ms = self.plan_batch_dspark_drafts(
                            dec_indices,
                            &lk_drafts,
                            k_spec,
                            wide_k,
                            narrow_dspark_on,
                            lookup_on,
                            chain2_on,
                            all_greedy,
                            pad,
                            eos,
                            img_tok,
                            &mut slot_drafts,
                            &mut slot_confs,
                            &mut slot_draft_q,
                            &mut is_lookup_slot,
                        )?;
                    }

                    // 4a1b. NaiZi Hybrid Speculation: rejection-posterior feedback & post-draft suffix tail extension.
                    self.apply_hybrid_speculation_adjustments(
                        dec_indices,
                        &is_lookup_slot,
                        &mut slot_drafts,
                        &mut slot_confs,
                        tree_has_b,
                        &tree_b_toks,
                        &mut tree_b_confs,
                        lookup_on,
                        all_greedy,
                        eos,
                    );

                    // 4a2. Online Confidence Calibration + Marginal-Gain Waterfill AdaptiveDraftHorizon (+ 2-Level Tree A/B/C/D for B==1!)
                    let (mut k_use_vec, k_b_use, k_c_use, k_d_use, pred_gain_vec) = self.select_speculative_horizon(
                        dec_indices,
                        &slot_drafts,
                        &slot_confs,
                        &is_lookup_slot,
                        wide_k,
                        adaptive_on,
                        all_lookup_hit,
                        all_greedy,
                        t_draft_est_ms,
                        tree_has_b,
                        tree_has_c,
                        tree_has_d,
                        tree_b_toks,
                        tree_b_confs,
                        tree_c_confs,
                        tree_d_conf,
                        eos,
                    );
                    // Defense-in-depth: enforce hard per-slot M<=32 (K<=31) invariant uniformly across
                    // snapshot spans, verify batch sizing, and verification rollback.
                    for ku in &mut k_use_vec {
                        *ku = (*ku).min(31);
                    }

                    //4b & 4c. Build variable-length verify inputs + fused snapshot/tree metadata (1-RPC verify!)
                    let (total_m_ver, v_slots, v_toks, v_pos, v_ctx4, v_lora_rows, v_offs, tree_mask_16, tree_bidx_16, snap_items, tree_spec) =
                        self.build_spec_verify_inputs(
                            dec_indices,
                            &k_use_vec,
                            &slot_drafts,
                            &tree_b_toks,
                            k_b_use,
                            &tree_c_toks,
                            k_c_use,
                            tree_d_tok,
                            k_d_use,
                            pad,
                            img_tok,
                        );
        Some(SpeculativeBatch {
            all_greedy,
            all_lookup_hit,
            t_draft_est_ms,
            k_use_vec,
            pred_gain_vec,
            slot_drafts,
            slot_confs,
            slot_draft_q,
            is_lookup_slot,
            total_m_ver,
            v_slots,
            v_toks,
            v_pos,
            v_ctx4,
            v_lora_rows,
            v_offs,
            tree_b_toks,
            tree_b_confs,
            tree_b_q,
            k_b_use,
            tree_c_toks,
            tree_c_confs,
            tree_c_q,
            k_c_use,
            tree_d_tok,
            k_d_use,
            tree_mask_16,
            tree_bidx_16,
            snap_items,
            tree_spec,
        })
    }

    fn plan_batch_dspark_drafts(
        &mut self,
        dec_indices: &[usize],
        lk_drafts: &[(Vec<i32>, bool, bool, usize)],
        k_spec: usize,
        wide_k: usize,
        narrow_dspark_on: bool,
        lookup_on: bool,
        chain2_on: bool,
        all_greedy: bool,
        pad: i32,
        eos: i32,
        img_tok: i32,
        slot_drafts: &mut [Vec<i32>],
        slot_confs: &mut [Vec<f32>],
        slot_draft_q: &mut [Vec<Vec<(i32, f32)>>],
        is_lookup_slot: &mut [bool],
    ) -> Option<f32> {
        let b = dec_indices.len();
        let draft_items: Vec<(i32, i32, i32)> = dec_indices
            .iter()
            .map(|&idx| {
                let s = &self.active[idx];
                (s.slot_id, s.root_tok, s.apos)
            })
            .collect();
        let mut k_draft = if narrow_dspark_on
            && matches!(self.engine.parallel_mode, naizi_engine::ParallelMode::Tp2 | naizi_engine::ParallelMode::Tp4)
        {
            if b == 1 {
                static WIDTH_GUARD_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                let use_guard = *WIDTH_GUARD_ON.get_or_init(|| {
                    std::env::var("NAIZI_DRAFT_WIDTH_GUARD").map(|v| v != "0").unwrap_or(true)
                });
                if use_guard {
                    self.active[dec_indices[0]].draft_width_guard.current_k(k_spec)
                } else {
                    let ema = self.active[dec_indices[0]].accept_ema;
                    if ema < 1.35f32 {
                        2usize.min(k_spec)
                    } else if ema < 2.05f32 {
                        3usize.min(k_spec)
                    } else {
                        k_spec
                    }
                }
            } else {
                let mean_ema: f32 = dec_indices.iter().map(|&idx| self.active[idx].accept_ema).sum::<f32>() / (b as f32);
                if mean_ema < 2.15f32 {
                    3usize.min(k_spec)
                } else {
                    k_spec
                }
            }
        } else {
            k_spec
        };
        if b >= 2 {
            static BATCH_MAX_K: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            let batch_max_k = *BATCH_MAX_K.get_or_init(|| {
                std::env::var("NAIZI_DSPARK_BATCH_MAX_K")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    .unwrap_or(8)
                    .clamp(5, 8)
            });
            let mean_ema: f32 = dec_indices.iter().map(|&idx| self.active[idx].accept_ema).sum::<f32>() / (b as f32);
            let max_ema: f32 = dec_indices.iter().map(|&idx| self.active[idx].accept_ema).fold(0.0f32, f32::max);
            let draft_ema = 0.55f32 * mean_ema + 0.45f32 * max_ema;
            let max_b_pos = dec_indices.iter().map(|&idx| self.active[idx].apos).max().unwrap_or(0);
            static C4_LONG_CTX_CAP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let c4_long_ctx_cap = *C4_LONG_CTX_CAP.get_or_init(|| {
                std::env::var("NAIZI_C4_LONG_CTX_CAP").map(|v| v != "0").unwrap_or(true)
            });
            static C4_MAX_K: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            let c4_max_k = *C4_MAX_K.get_or_init(|| {
                std::env::var("NAIZI_C4_MAX_K")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    .unwrap_or(4)
                    .clamp(2, 7)
            });
            if b <= 4 {
                if c4_long_ctx_cap && b >= 3 && max_b_pos >= 4096 {
                    k_draft = k_draft.min(c4_max_k);
                } else {
                    k_draft = if b == 2 && draft_ema >= 2.6f32 {
                        8usize.min(batch_max_k)
                    } else if draft_ema >= 2.8f32 {
                        7usize.min(batch_max_k)
                    } else if draft_ema >= 1.8f32 {
                        6usize.min(batch_max_k)
                    } else {
                        4usize
                    };
                }
            } else if b <= 8 {
                k_draft = if draft_ema >= 2.6f32 {
                    7usize.min(batch_max_k)
                } else if draft_ema >= 2.0f32 {
                    6usize.min(batch_max_k)
                } else if draft_ema >= 1.5f32 {
                    5usize
                } else {
                    4usize
                };
            } else if b <= 16 {
                let cap_k = if draft_ema < 1.45f32 { 3usize } else if draft_ema < 2.2f32 { 4usize } else { 5usize };
                k_draft = k_draft.min(cap_k);
            } else {
                let cap_k = if all_greedy {
                    5usize
                } else if mean_ema < 1.75f32 {
                    2usize
                } else if mean_ema < 2.25f32 {
                    3usize
                } else if mean_ema < 2.75f32 {
                    4usize
                } else {
                    5usize
                };
                k_draft = k_draft.min(cap_k);
            }
        }
        let sp_vec: Vec<DsparkSampleParams> = dec_indices
            .iter()
            .map(|&idx| {
                let s = &self.active[idx];
                DsparkSampleParams::coupled_for(
                    b,
                    s.params.seed,
                    s.apos + 2,
                    s.params.temperature,
                    s.params.top_p,
                    s.params.top_k,
                )
            })
            .collect();
        {
            let root_ctx4: Vec<[i32; 4]> = dec_indices
                .iter()
                .map(|&idx| Self::slot_root_ctx4(&self.active[idx], pad, img_tok))
                .collect();
            self.engine.warm_engram_l1(&root_ctx4);
        }
        let (r1_drafts, r1_confs, r1_top32, d_ms_raw) = try_step!(self, None, self.engine.draft_dspark_batch_k_sampled(&draft_items, k_draft, &sp_vec), "dspark_batch_k");
        let b_slot = b.min(32);
        let d_ms = d_ms_raw as f32;
        if d_ms < 50.0f32 {
            self.draft_ms_ema[b_slot] = 0.78f32 * self.draft_ms_ema[b_slot] + 0.22f32 * d_ms;
        }
        let mut t_draft_est_ms = self.draft_ms_ema[b_slot];

        let mut want_chain2 = false;
        for (bi, &idx) in dec_indices.iter().enumerate() {
            let (ref lk, is4, is_same_sm, mlen) = lk_drafts[bi];
            let d1 = &r1_drafts[bi * k_draft..(bi + 1) * k_draft];
            let c1 = &r1_confs[bi * k_draft..(bi + 1) * k_draft];
            let lk_agrees = is4 && lk.len() >= 3 && (is_same_sm || (!d1.is_empty() && lk[0] == d1[0]));
            if lookup_on && lk_agrees {
                let mut cap = if b == 1 {
                    lk.len().min(if is_same_sm || mlen >= 16 {
                        wide_k
                    } else if mlen >= 10 {
                        13usize.min(wide_k)
                    } else if mlen >= 6 {
                        9usize.min(wide_k)
                    } else {
                        6
                    })
                } else {
                    lk.len()
                };
                if b == 1 && cap > 15 {
                    let aligned_m = ((cap + 1) & !3).max(16);
                    cap = aligned_m - 1;
                }
                slot_drafts[bi] = lk[..cap].to_vec();
                slot_confs[bi] = vec![if mlen >= 10 || is_same_sm { 0.96f32 } else { 0.94f32 }; cap];
                is_lookup_slot[bi] = true;
            } else {
                slot_drafts[bi].extend_from_slice(d1);
                slot_confs[bi].extend_from_slice(c1);
                if !r1_top32.is_empty() {
                    for j in 0..k_draft {
                        slot_draft_q[bi].push(extract_q_slice(&r1_top32, bi * k_draft + j));
                    }
                }
                if chain2_on && k_draft == k_spec && b == 1 && matches!(self.engine.parallel_mode, naizi_engine::ParallelMode::Tp2 | naizi_engine::ParallelMode::Tp4) {
                    let calib = self.active[idx].conf_calib;
                    let cpow = dspark_conf_pow();
                    let mut surv = 1.0f32;
                    for &cf in c1 {
                        let shaped = cf.clamp(0.0, 1.0).powf(cpow);
                        surv *= (shaped * calib).min(0.995f32);
                    }
                    let last_tok = d1[k_draft - 1];
                    let c2_th = if self.active[idx].params.temperature <= 0.01 { 0.36f32 } else { 0.54f32 };
                    if last_tok != eos && last_tok != TOK_EOT && surv >= c2_th {
                        want_chain2 = true;
                    }
                }
            }
        }

        if want_chain2 {
            let c2_items: Vec<(i32, i32, i32, i32)> = dec_indices
                .iter()
                .enumerate()
                .map(|(bi, &idx)| {
                    let s = &self.active[idx];
                    let r1_last = r1_drafts[bi * k_draft + k_draft - 1];
                    (s.slot_id, r1_last, s.apos, s.apos + k_draft as i32)
                })
                .collect();
            let sp2_vec: Vec<DsparkSampleParams> = dec_indices
                .iter()
                .map(|&idx| {
                    let s = &self.active[idx];
                    DsparkSampleParams::coupled_for(
                        b,
                        s.params.seed,
                        s.apos + 2 + k_draft as i32,
                        s.params.temperature,
                        s.params.top_p,
                        s.params.top_k,
                    )
                })
                .collect();
            let (r2_drafts, r2_confs, r2_top32, _) = try_step!(self, None, self.engine.draft_dspark_batch_chain2(&c2_items, &sp2_vec), "dspark_chain2");
            t_draft_est_ms += 2.6f32 + 0.25f32 * (b as f32);
            for bi in 0..b {
                if !is_lookup_slot[bi] {
                    let d2 = &r2_drafts[bi * k_spec..(bi + 1) * k_spec];
                    let c2 = &r2_confs[bi * k_spec..(bi + 1) * k_spec];
                    slot_drafts[bi].extend_from_slice(d2);
                    for &cf in c2 {
                        slot_confs[bi].push((cf * 0.96f32).clamp(0.0, 1.0));
                    }
                    if !r2_top32.is_empty() {
                        for j in 0..k_spec {
                            slot_draft_q[bi].push(extract_q_slice(&r2_top32, bi * k_spec + j));
                        }
                    }
                }
            }
        }
        Some(t_draft_est_ms)
    }

    fn plan_all_lookup_hit_drafts(
        &self,
        dec_indices: &[usize],
        lk_drafts: &[(Vec<i32>, bool, bool, usize)],
        wide_k: usize,
        max_lk: usize,
        slot_drafts: &mut [Vec<i32>],
        slot_confs: &mut [Vec<f32>],
        is_lookup_slot: &mut [bool],
    ) {
        let b = dec_indices.len();
        for bi in 0..b {
            let (ref lk, is4, is_same_sm, mlen) = lk_drafts[bi];
            let mut lk_cap = if b == 1 {
                if mlen >= 24 {
                    lk.len().min(31usize.max(wide_k))
                } else if is_same_sm || mlen >= 16 {
                    lk.len().min(wide_k)
                } else if mlen >= 10 {
                    lk.len().min(15usize.min(wide_k))
                } else if mlen >= 6 {
                    lk.len().min(9usize.min(wide_k))
                } else if is4 {
                    lk.len().min(6)
                } else {
                    lk.len().min(4)
                }
            } else if is4 {
                lk.len().min(max_lk)
            } else {
                lk.len().min(4)
            };
            let s_lk = &self.active[dec_indices[bi]];
            let rem_tok_budget = s_lk
                .params
                .max_tokens
                .saturating_sub(s_lk.generated_ids.len() + 1);
            let rem_think_budget = s_lk.remaining_thinking_budget().unwrap_or(usize::MAX);
            lk_cap = lk_cap.min(rem_tok_budget).min(rem_think_budget);
            if b == 1 && lk_cap > 15 {
                let m_tot = lk_cap + 1;
                let aligned_m = (m_tot & !3).max(16);
                lk_cap = aligned_m - 1;
            }
            slot_drafts[bi] = lk[..lk_cap].to_vec();
            let p_step = if is_same_sm || mlen >= 10 {
                0.96f32
            } else if mlen >= 6 {
                0.94f32
            } else if is4 {
                0.90f32
            } else {
                0.86f32
            };
            slot_confs[bi] = vec![p_step; lk_cap];
            is_lookup_slot[bi] = true;
        }
        if b >= 8 {
            let tot: usize = slot_drafts.iter().map(|v| v.len() + 1).sum();
            let rem = tot & 7;
            if rem != 0 {
                let mut drop = rem;
                for bi in (0..b).rev() {
                    if drop == 0 {
                        break;
                    }
                    if slot_drafts[bi].len() > 3 {
                        slot_drafts[bi].pop();
                        slot_confs[bi].pop();
                        drop -= 1;
                    }
                }
            }
        }
    }

    fn select_speculative_horizon(
        &self,
        dec_indices: &[usize],
        slot_drafts: &[Vec<i32>],
        slot_confs: &[Vec<f32>],
        is_lookup_slot: &[bool],
        wide_k: usize,
        adaptive_on: bool,
        all_lookup_hit: bool,
        all_greedy: bool,
        t_draft_est_ms: f32,
        tree_has_b: bool,
        tree_has_c: bool,
        tree_has_d: bool,
        tree_b_toks: [i32; 3],
        tree_b_confs: [f32; 3],
        tree_c_confs: [f32; 2],
        tree_d_conf: f32,
        eos: i32,
    ) -> (Vec<usize>, usize, usize, usize, Vec<f32>) {
        let slot0_constrained = dec_indices
            .first()
            .map(|&idx| {
                let s = &self.active[idx];
                s.json_grammar.is_some() || (s.params.repetition_penalty - 1.0).abs() > 1e-3
            })
            .unwrap_or(false);
        let tree_has_b = tree_has_b && !slot0_constrained;
        let tree_has_c = tree_has_c && !slot0_constrained;
        let tree_has_d = tree_has_d && !slot0_constrained;
        let b = dec_indices.len();
        let max_b_pos_cap = dec_indices.iter().map(|&idx| self.active[idx].apos).max().unwrap_or(0);
        static C4_LONG_CTX_CAP_WF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let long_c4_m16 = b >= 3
            && b <= 4
            && max_b_pos_cap >= 4096
            && *C4_LONG_CTX_CAP_WF.get_or_init(|| {
                std::env::var("NAIZI_C4_LONG_CTX_CAP").map(|v| v != "0").unwrap_or(true)
            });
        let c4_max_k_cap: usize = {
            static C4K: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            *C4K.get_or_init(|| {
                std::env::var("NAIZI_C4_MAX_K")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    .unwrap_or(4)
                    .clamp(2, 7)
            })
        };
        let max_k_per_slot: Vec<usize> = (0..b)
            .map(|bi| {
                let s = &self.active[dec_indices[bi]];
                let rem_budget = s.params.max_tokens.saturating_sub(s.generated_ids.len() + 1);
                let rem_think = s.remaining_thinking_budget().unwrap_or(usize::MAX);
                let base_cap = if b == 1 {
                    if is_lookup_slot[0] { 31usize.max(wide_k) } else { 19usize }
                } else if is_lookup_slot[bi] {
                    if long_c4_m16 { 8usize.min(wide_k) } else if b <= 4 { 12usize.min(wide_k) } else if b <= 8 { 10usize.min(wide_k) } else { 6usize }
                } else if long_c4_m16 {
                    c4_max_k_cap
                } else if b == 2 {
                    8usize
                } else if b <= 8 {
                    7usize
                } else {
                    5usize
                };
                base_cap.min(rem_budget).min(rem_think)
            })
            .collect();
        let mut k_use_vec: Vec<usize> = slot_drafts
            .iter()
            .enumerate()
            .map(|(bi, v)| v.len().min(max_k_per_slot[bi]))
            .collect();
        let mut k_b_use: usize = 0;
        let mut k_c_use: usize = 0;
        let mut k_d_use: usize = 0;
        let mut pred_gain_vec = vec![0.0f32; b];
        if adaptive_on && !all_lookup_hit {
            let use_greedy_ema = all_greedy && b >= 8;
            let step_cost_ms = |q: usize| -> f32 {
                let t_ver = if b == 1 && q < self.ver_ms_ema_b1.len() {
                    self.ver_ms_ema_b1[q]
                } else if use_greedy_ema && q < self.ver_ms_ema_greedy.len() {
                    self.ver_ms_ema_greedy[q]
                } else if q == b && b < self.nospec_ms_ema.len() {
                    self.ver_ms_ema[q].max(self.nospec_ms_ema[b])
                } else if q < self.ver_ms_ema.len() {
                    self.ver_ms_ema[q]
                } else {
                    self.ver_ms_ema[192] + 0.45f32 * ((q - 192) as f32)
                };
                let fixed_post_ms = if b == 1 { 0.55f32 } else { 0.65f32 };
                t_draft_est_ms + fixed_post_ms + t_ver
            };
            if (tree_has_b || tree_has_c || tree_has_d) && b == 1 && !is_lookup_slot[0] && max_k_per_slot[0] > 0 {
                let idx0 = dec_indices[0];
                let is_greedy0 = self.active[idx0].params.temperature <= 0.01;
                let inp = TreeHorizonInput {
                    slot_confs: &slot_confs[0],
                    lim_a: slot_drafts[0].len().min(max_k_per_slot[0]),
                    calib: self.active[idx0].conf_calib,
                    is_greedy: is_greedy0,
                    tree_has_b: tree_has_b && max_k_per_slot[0] >= 3,
                    tree_b_toks,
                    tree_b_confs,
                    tree_has_c: tree_has_c && max_k_per_slot[0] >= 3,
                    tree_c_confs,
                    tree_has_d: tree_has_d && max_k_per_slot[0] >= 1,
                    tree_d_conf,
                    eos,
                };
                let (best_ka, best_kb, best_kc, best_kd, best_gain) = select_b1_tree_horizon(&inp, step_cost_ms);
                let cap0 = max_k_per_slot[0];
                k_use_vec[0] = best_ka.min(cap0);
                k_b_use = best_kb.min(cap0);
                k_c_use = best_kc.min(cap0.saturating_sub(1));
                k_d_use = best_kd.min(cap0);
                pred_gain_vec[0] = best_gain;
            } else {
                let calibs: Vec<f32> = dec_indices.iter().map(|&idx| self.active[idx].conf_calib).collect();
                static TAIL_ALPHA: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
                let tail_alpha = *TAIL_ALPHA.get_or_init(|| {
                    std::env::var("NAIZI_WATERFILL_TAIL_ALPHA")
                        .ok()
                        .and_then(|s| s.parse::<f32>().ok())
                        .filter(|v| v.is_finite() && (0.0..=0.5).contains(v))
                        .unwrap_or(0.15f32)
                });
                let tail_weights: Option<Vec<f32>> = if b >= 2 && tail_alpha > 0.0 {
                    let rems: Vec<usize> = dec_indices
                        .iter()
                        .map(|&idx| {
                            let s = &self.active[idx];
                            s.params.max_tokens.saturating_sub(s.generated_ids.len()).min(2048)
                        })
                        .collect();
                    let max_rem = rems.iter().copied().max().unwrap_or(1).max(1) as f32;
                    Some(rems.into_iter().map(|r| 1.0f32 + tail_alpha * ((r as f32) / max_rem)).collect())
                } else {
                    None
                };
                let (wf_k, wf_gain) = compute_waterfill_k_budget(
                    slot_confs,
                    &max_k_per_slot,
                    &calibs,
                    is_lookup_slot,
                    tail_weights.as_deref(),
                    all_greedy,
                    dspark_conf_pow(),
                    192,
                    step_cost_ms,
                );
                k_use_vec = wf_k;
                pred_gain_vec = wf_gain;
            }
        }
        (k_use_vec, k_b_use, k_c_use, k_d_use, pred_gain_vec)
    }

    #[inline]
    fn slot_root_ctx4(s: &ActiveSlot, pad: i32, img_tok: i32) -> [i32; 4] {
        let base_len = s.all_tokens.len().saturating_sub(1);
        let get_h = |back: usize| -> i32 {
            if back == 0 {
                s.root_tok
            } else if base_len >= back {
                let t = s.all_tokens[base_len - back];
                if s.has_images && t == img_tok { pad } else { t }
            } else {
                pad
            }
        };
        [get_h(0), get_h(1), get_h(2), get_h(3)]
    }

    fn slot_draft_span_ctx4(s: &ActiveSlot, drafts: &[i32], from: usize, to: usize, pad: i32, img_tok: i32) -> Vec<[i32; 4]> {
        let end = to.min(drafts.len());
        if from >= end {
            return Vec::new();
        }
        let base_len = s.all_tokens.len().saturating_sub(1);
        let get_tok = |rel_j: isize| -> i32 {
            if rel_j < 0 {
                let abs_i = (base_len as isize) + rel_j;
                if abs_i < 0 {
                    pad
                } else {
                    let t = s.all_tokens[abs_i as usize];
                    if s.has_images && t == img_tok { pad } else { t }
                }
            } else if rel_j == 0 {
                s.root_tok
            } else {
                drafts[(rel_j as usize) - 1]
            }
        };
        let mut out = Vec::with_capacity(end - from);
        for d_idx in from..end {
            let j = (d_idx + 1) as isize;
            out.push([get_tok(j), get_tok(j - 1), get_tok(j - 2), get_tok(j - 3)]);
        }
        out
    }

    fn apply_hybrid_speculation_adjustments(
        &mut self,
        dec_indices: &[usize],
        is_lookup_slot: &[bool],
        slot_drafts: &mut [Vec<i32>],
        slot_confs: &mut [Vec<f32>],
        tree_has_b: bool,
        tree_b_toks: &[i32; 3],
        tree_b_confs: &mut [f32; 3],
        lookup_on: bool,
        all_greedy: bool,
        eos: i32,
    ) {
        static REJECT_FB_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let reject_fb_on = *REJECT_FB_ON.get_or_init(|| {
            std::env::var("NAIZI_REJECT_FEEDBACK").map(|v| v != "0").unwrap_or(true)
        });
        static TAIL_EXT_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let tail_ext_on = *TAIL_EXT_ON.get_or_init(|| {
            std::env::var("NAIZI_SUFFIX_TAIL_EXT").map(|v| v != "0").unwrap_or(true)
        });
        let b = dec_indices.len();
        if reject_fb_on {
            for bi in 0..b {
                if !is_lookup_slot[bi] && !slot_drafts[bi].is_empty() {
                    let s = &self.active[dec_indices[bi]];
                    let next_pos = s.apos + 2;
                    if bi == 0 && tree_has_b {
                        s.apply_rejection_posterior(
                            next_pos,
                            &slot_drafts[0],
                            &mut slot_confs[0],
                            tree_b_toks[0],
                            &mut tree_b_confs[0],
                        );
                    } else {
                        let mut dummy_b = 0.0f32;
                        s.apply_rejection_posterior(
                            next_pos,
                            &slot_drafts[bi],
                            &mut slot_confs[bi],
                            -1,
                            &mut dummy_b,
                        );
                    }
                }
            }
        }
        if tail_ext_on && lookup_on && b <= 8 {
            for bi in 0..b {
                let slot_greedy = self.active[dec_indices[bi]].params.temperature <= 0.01;
                let allow_ext = (all_greedy || slot_greedy)
                    && !is_lookup_slot[bi]
                    && slot_drafts[bi].len() >= 3
                    && slot_drafts[bi].len() <= 14;
                if allow_ext {
                    let max_add = 15usize.saturating_sub(slot_drafts[bi].len());
                    let (ext, mlen) = self.active[dec_indices[bi]].lookup_post_draft_tail(&slot_drafts[bi], max_add.min(6), eos);
                    if mlen >= 4 && !ext.is_empty() && max_add > 0 {
                        let p_ext = if mlen >= 8 { 0.94f32 } else { 0.88f32 };
                        for &t in ext.iter().take(max_add) {
                            slot_drafts[bi].push(t);
                            slot_confs[bi].push(p_ext);
                        }
                    }
                }
            }
        }
    }

    fn collect_lookup_drafts(
        &mut self,
        dec_indices: &[usize],
        max_lk: usize,
        eos: i32,
        lookup_on: bool,
    ) -> (Vec<(Vec<i32>, bool, bool, usize)>, Option<Vec<i32>>, bool) {
        static PLD_MIN_MATCH: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let pld_min_match = *PLD_MIN_MATCH.get_or_init(|| {
            std::env::var("NAIZI_PLD_BYPASS_MIN_MATCH")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(6)
        });
        let b = dec_indices.len();
        let mut lk_drafts: Vec<(Vec<i32>, bool, bool, usize)> = Vec::with_capacity(b);
        let mut sm_hint_b0: Option<Vec<i32>> = None;
        let mut all_lookup_hit = lookup_on;
        for (bi, &idx) in dec_indices.iter().enumerate() {
            if lookup_on {
                let (mut lk, mut is4, mut mlen) = self.active[idx].lookup_draft(max_lk, eos);
                let mut is_same_prompt_sm = false;
                // Generalized hardware stride/polynomial value predictor over repeating structured records
                // (100% lossless: every drafted token is verified by the unmodified 40-layer target model).
                let slot_greedy_pat = self.active[idx].params.temperature <= 0.01;
                if b == 1 && slot_greedy_pat && (!is4 || lk.len() < 12) {
                    if let Some(pat_draft) = crate::tage_ras::predict_structured_numeric_draft(
                        &self.active[idx].all_tokens,
                        &self.tokenizer,
                        31usize.max(max_lk),
                        eos,
                        TOK_EOT,
                    ) {
                        if pat_draft.len() >= 6 && pat_draft.len() > lk.len() {
                            lk = pat_draft;
                            is4 = true;
                            mlen = 31;
                            is_same_prompt_sm = true;
                        }
                    }
                }
                if (!is4 || lk.len() < 4) && self.spec_mem.is_enabled() {
                    let n_tok = self.active[idx].all_tokens.len();
                    if n_tok >= 4 {
                        let tail4 = [
                            self.active[idx].all_tokens[n_tok - 4],
                            self.active[idx].all_tokens[n_tok - 3],
                            self.active[idx].all_tokens[n_tok - 2],
                            self.active[idx].all_tokens[n_tok - 1],
                        ];
                        let slot_greedy = self.active[idx].params.temperature <= 0.01;
                        let psig = self.active[idx].prompt_sig;
                        let sm_req_max = if b == 1 && !slot_greedy { 5 } else { max_lk };
                        let (mut sm_lk, sm_hits, sm_ord, same_prompt) =
                            self.spec_mem.lookup_tiered_scoped(tail4, psig, sm_req_max, eos);
                        let hit_ok = if same_prompt && slot_greedy {
                            sm_ord == 4 && sm_lk.len() >= 3
                        } else if slot_greedy && sm_ord == 4 && sm_hits >= 3 && sm_lk.len() >= 3 {
                            sm_lk.truncate(5);
                            true
                        } else {
                            false
                        };
                        if hit_ok {
                            is4 = true;
                            lk = sm_lk;
                            mlen = 4;
                            is_same_prompt_sm = same_prompt;
                        } else if bi == 0 && same_prompt && sm_lk.len() >= 2 {
                            sm_hint_b0 = Some(sm_lk);
                        }
                    }
                }
                let bypass_ok = if b == 1 {
                    (is_same_prompt_sm && is4 && lk.len() >= 3)
                        || (pld_min_match > 0 && mlen >= pld_min_match && lk.len() >= 4)
                } else {
                    is4 && lk.len() >= 3
                };
                if !bypass_ok {
                    all_lookup_hit = false;
                }
                lk_drafts.push((lk, is4, is_same_prompt_sm, mlen));
            } else {
                all_lookup_hit = false;
                lk_drafts.push((Vec::new(), false, false, 0));
            }
        }
        (lk_drafts, sm_hint_b0, all_lookup_hit)
    }

    fn build_spec_verify_inputs(
        &mut self,
        dec_indices: &[usize],
        k_use_vec: &[usize],
        slot_drafts: &[Vec<i32>],
        tree_b_toks: &[i32; 3],
        k_b_use: usize,
        tree_c_toks: &[i32; 2],
        k_c_use: usize,
        tree_d_tok: i32,
        k_d_use: usize,
        pad: i32,
        img_tok: i32,
    ) -> (usize, Vec<i32>, Vec<i32>, Vec<i32>, Vec<[i32; 4]>, Vec<u8>, Vec<usize>, [u32; 16], [i32; 16], Vec<(i32, i32, i32)>, Option<(i32, i32, i32, i32)>) {
        let b = dec_indices.len();
        let tree_active = k_b_use > 0 || k_c_use > 0 || k_d_use > 0;
        let snap_items: Vec<(i32, i32, i32)> = dec_indices
            .iter()
            .enumerate()
            .map(|(bi, &idx)| {
                let s = &self.active[idx];
                let span = if bi == 0 && tree_active {
                    let max_depth = k_use_vec[0].max(k_b_use).max(if k_c_use > 0 { 1 + k_c_use } else { 0 }).max(k_d_use);
                    1 + max_depth
                } else {
                    k_use_vec[bi] + 1
                };
                (s.slot_id, s.apos + 1, span as i32)
            })
            .collect();

        let total_m_ver: usize = k_use_vec.iter().map(|&ku| ku + 1).sum::<usize>() + k_b_use + k_c_use + k_d_use;
        let mut v_slots = Vec::with_capacity(total_m_ver);
        let mut v_toks = Vec::with_capacity(total_m_ver);
        let mut v_pos = Vec::with_capacity(total_m_ver);
        let mut v_ctx4 = Vec::with_capacity(total_m_ver);
        let mut v_lora_rows = Vec::with_capacity(total_m_ver);
        let mut v_offs = Vec::with_capacity(b);
        let mut tree_mask_16 = [0xFFFFFFFFu32; 16];
        let mut tree_bidx_16 = [-1i32; 16];
        let mut tree_spec: Option<(i32, i32, i32, i32)> = None;

        for (bi, &idx) in dec_indices.iter().enumerate() {
            v_offs.push(v_slots.len());
            let k_clamped = k_use_vec[bi].min(31);
            let m_ver_i = k_clamped + 1;
            let s = &self.active[idx];
            let base_pos = s.apos + 1;
            let d_slice = &slot_drafts[bi];
            let mut s_vtoks = [0i32; 32];
            s_vtoks[0] = s.root_tok;
            for j in 0..k_clamped {
                s_vtoks[1 + j] = d_slice[j];
            }
            let base_len = s.all_tokens.len() - 1;
            for j in 0..m_ver_i {
                v_slots.push(s.slot_id);
                v_toks.push(s_vtoks[j]);
                v_pos.push(base_pos + j as i32);
                let p_abs = (base_len + j) as isize;
                let get_t = |i: isize| -> i32 {
                    if i < 0 {
                        pad
                    } else if (i as usize) < base_len {
                        let t = s.all_tokens[i as usize];
                        if s.has_images && t == img_tok { pad } else { t }
                    } else {
                        s_vtoks[(i as usize) - base_len]
                    }
                };
                v_ctx4.push([get_t(p_abs), get_t(p_abs - 1), get_t(p_abs - 2), get_t(p_abs - 3)]);
                if bi == 0 && tree_active {
                    tree_mask_16[j] = (1u32 << (j + 1)) - 1u32;
                    tree_bidx_16[j] = -1;
                }
            }
            if bi == 0 && tree_active {
                let ts = self.append_tree_spec_branches(
                    idx,
                    base_len,
                    base_pos,
                    pad,
                    img_tok,
                    m_ver_i,
                    d_slice,
                    tree_b_toks,
                    k_b_use,
                    tree_c_toks,
                    k_c_use,
                    tree_d_tok,
                    k_d_use,
                    k_use_vec[0] as i32,
                    &mut v_slots,
                    &mut v_toks,
                    &mut v_pos,
                    &mut v_ctx4,
                    &mut tree_mask_16,
                    &mut tree_bidx_16,
                );
                tree_spec = Some(ts);
            }
            let lq = self.active[idx].params.lora_scale_q8;
            let target_rows = v_slots.len();
            while v_lora_rows.len() < target_rows {
                v_lora_rows.push(lq);
            }
        }
        (total_m_ver, v_slots, v_toks, v_pos, v_ctx4, v_lora_rows, v_offs, tree_mask_16, tree_bidx_16, snap_items, tree_spec)
    }

    fn append_tree_spec_branches(
        &mut self,
        idx: usize,
        base_len: usize,
        base_pos: i32,
        pad: i32,
        img_tok: i32,
        b_row_start: usize,
        d_slice: &[i32],
        tree_b_toks: &[i32; 3],
        k_b_use: usize,
        tree_c_toks: &[i32; 2],
        k_c_use: usize,
        tree_d_tok: i32,
        k_d_use: usize,
        k_a_use: i32,
        v_slots: &mut Vec<i32>,
        v_toks: &mut Vec<i32>,
        v_pos: &mut Vec<i32>,
        v_ctx4: &mut Vec<[i32; 4]>,
        tree_mask_16: &mut [u32; 16],
        tree_bidx_16: &mut [i32; 16],
    ) -> (i32, i32, i32, i32) {
        let slot_id = {
            let s = &self.active[idx];
            let get_hist = |off_back: usize| -> i32 {
                if off_back == 0 {
                    s.root_tok
                } else if base_len >= off_back {
                    let t = s.all_tokens[base_len - off_back];
                    if s.has_images && t == img_tok { pad } else { t }
                } else {
                    pad
                }
            };
            for bj in 0..k_b_use {
                let row_m = b_row_start + bj;
                v_slots.push(s.slot_id);
                v_toks.push(tree_b_toks[bj]);
                v_pos.push(base_pos + 1 + bj as i32);
                let ctx = match bj {
                    0 => [tree_b_toks[0], get_hist(0), get_hist(1), get_hist(2)],
                    1 => [tree_b_toks[1], tree_b_toks[0], get_hist(0), get_hist(1)],
                    _ => [tree_b_toks[2], tree_b_toks[1], tree_b_toks[0], get_hist(0)],
                };
                v_ctx4.push(ctx);
                tree_mask_16[row_m] = 1u32 | (((1u32 << (bj + 1)) - 1u32) << b_row_start);
                tree_bidx_16[row_m] = bj as i32;
            }
            let c_row_start = b_row_start + k_b_use;
            for cj in 0..k_c_use {
                let row_m = c_row_start + cj;
                v_slots.push(s.slot_id);
                v_toks.push(tree_c_toks[cj]);
                v_pos.push(base_pos + 2 + cj as i32);
                let ctx = if cj == 0 {
                    [tree_c_toks[0], d_slice[0], get_hist(0), get_hist(1)]
                } else {
                    [tree_c_toks[1], tree_c_toks[0], d_slice[0], get_hist(0)]
                };
                v_ctx4.push(ctx);
                // Branch C attends to row 0 (root), row 1 (a0), and Branch C prefix
                tree_mask_16[row_m] = 0b11u32 | (((1u32 << (cj + 1)) - 1u32) << c_row_start);
                tree_bidx_16[row_m] = (3 + cj) as i32;
            }
            if k_d_use == 1 {
                let row_m = c_row_start + k_c_use;
                v_slots.push(s.slot_id);
                v_toks.push(tree_d_tok);
                v_pos.push(base_pos + 1);
                v_ctx4.push([tree_d_tok, get_hist(0), get_hist(1), get_hist(2)]);
                // Branch D (rank-3 root fork) attends ONLY to row 0 (root) and itself
                tree_mask_16[row_m] = 1u32 | (1u32 << row_m);
                tree_bidx_16[row_m] = 5;
            }
            s.slot_id
        };
        (slot_id, base_pos + 1, k_a_use, (k_b_use + k_c_use + k_d_use) as i32)
    }

    pub(super) fn verify_and_commit_speculative(&mut self, dec_indices: &[usize], batch: SpeculativeBatch) {
        let SpeculativeBatch {
            all_greedy,
            all_lookup_hit,
            t_draft_est_ms,
            k_use_vec,
            pred_gain_vec,
            slot_drafts,
            slot_confs,
            slot_draft_q,
            is_lookup_slot,
            total_m_ver,
            v_slots,
            v_toks,
            v_pos,
            v_ctx4,
            v_lora_rows,
            v_offs,
            tree_b_toks,
            tree_b_confs,
            tree_b_q,
            k_b_use,
            tree_c_toks,
            tree_c_confs,
            tree_c_q,
            k_c_use,
            tree_d_tok,
            k_d_use,
            tree_mask_16,
            tree_bidx_16,
            snap_items,
            tree_spec,
        } = batch;
        let b = dec_indices.len();
        let eos = self.eos;
        let max_ctx = self.max_ctx;
        let trace_dec = self.trace_dec;
        let adaptive_on = self.adaptive_on;
        let tokenizer = Arc::clone(&self.tokenizer);
        let loop_breaks = self.loop_breaks.clone();
        let thinking_forced_closes = Arc::clone(&self.thinking_forced_closes);
        let tree_active = k_b_use > 0 || k_c_use > 0 || k_d_use > 0;
        let any_constrained = dec_indices.iter().any(|&idx| {
            let s = &self.active[idx];
            s.json_grammar.is_some() || (s.params.repetition_penalty - 1.0).abs() > 1e-3
        });
        let use_argmax = all_greedy && !any_constrained;
        let use_emc = !all_greedy && !any_constrained && DsparkSampleParams::emc_enabled_for(b);
        let ts_arg = tree_spec.map(|(sl, bp, ka, kb)| (sl, bp, ka, kb, &tree_mask_16, &tree_bidx_16));

                    //4d. ONE fused 1-RPC 40-layer Main Model Verify CUDA Graph (tree_set + snapshot_kv + early L1 Engram + Verify!)
                    let t_ver_start = if trace_dec { Some(std::time::Instant::now()) } else { None };
                    try_step!(self, (), self.engine.set_lora_rows(&v_lora_rows), "spec_verify_lora");
                    let (target_toks, all_top64_opt, eng_ms, ver_ms): (Vec<i32>, Option<Vec<Vec<(i32, f32)>>>, f64, f64) = if use_argmax {
                        let (toks, ems, vms) = try_step!(self, (), self.engine.verify_spec_step_argmax(
                            ts_arg,
                            &snap_items,
                            &v_slots,
                            &v_toks,
                            &v_pos,
                            &v_ctx4,
                        ), "dspark_verify_argmax");
                        (toks, None, ems, vms)
                    } else if use_emc {
                        let (all_top64, ems, vms) = try_step!(self, (), self.engine.verify_spec_step_top64(
                            ts_arg,
                            &snap_items,
                            &v_slots,
                            &v_toks,
                            &v_pos,
                            &v_ctx4,
                        ), "dspark_verify_top64");
                        (Vec::new(), Some(all_top64), ems, vms)
                    } else {
                        let (all_top64, ems, vms) = try_step!(self, (), self.engine.verify_spec_step_top64(
                            ts_arg,
                            &snap_items,
                            &v_slots,
                            &v_toks,
                            &v_pos,
                            &v_ctx4,
                        ), "dspark_verify_top64");
                        // Exact Coupled Gumbel-Max / Constrained target sampling per row (100% lossless!)
                        let mut sampled = vec![0i32; total_m_ver];
                        for (bi, &idx) in dec_indices.iter().enumerate() {
                            let s = &mut self.active[idx];
                            let v_off = v_offs[bi];
                            let m_ver_i = k_use_vec[bi] + 1;
                            let base_pos = s.apos + 1;
                            let is_slot_constrained = s.json_grammar.is_some()
                                || (s.params.repetition_penalty - 1.0).abs() > 1e-3;
                            if is_slot_constrained {
                                let mut g_sim = s.json_grammar.clone();
                                let mut sim_thinking = s.in_thinking;
                                let mut extra_gen: Vec<i32> = Vec::with_capacity(m_ver_i);
                                for j in 0..m_ver_i {
                                    let tok = s.sample_from_top64_spec_constrained(
                                        &all_top64[v_off + j],
                                        (base_pos + 1 + j as i32) as usize,
                                        eos,
                                        &tokenizer,
                                        g_sim.as_ref(),
                                        sim_thinking,
                                        &extra_gen,
                                    );
                                    sampled[v_off + j] = tok;
                                    if j < k_use_vec[bi] && tok == slot_drafts[bi][j] {
                                        if tok == crate::types::TOK_THINK_START {
                                            sim_thinking = true;
                                        } else if tok == TOK_THINK_END {
                                            sim_thinking = false;
                                        } else if !sim_thinking && tok >= 0 && tok != eos && tok != TOK_EOT {
                                            if let Some(ref mut g) = g_sim {
                                                if let Ok(piece) = tokenizer.decode(&[tok as u32], true) {
                                                    if !piece.is_empty() {
                                                        if let Some(nxt) = g.try_advance_str(&piece) {
                                                            *g = nxt;
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                        extra_gen.push(tok);
                                    } else {
                                        break;
                                    }
                                }
                            } else {
                                for j in 0..m_ver_i {
                                    sampled[v_off + j] = s.sample_from_top64(&all_top64[v_off + j], (base_pos + 1 + j as i32) as usize);
                                }
                            }
                            if bi == 0 && tree_active {
                                let b_start = v_off + m_ver_i;
                                for bj in 0..k_b_use {
                                    sampled[b_start + bj] = s.sample_from_top64(&all_top64[b_start + bj], (base_pos + 2 + bj as i32) as usize);
                                }
                                let c_start = b_start + k_b_use;
                                for cj in 0..k_c_use {
                                    sampled[c_start + cj] = s.sample_from_top64(&all_top64[c_start + cj], (base_pos + 3 + cj as i32) as usize);
                                }
                                if k_d_use == 1 {
                                    let d_row = c_start + k_c_use;
                                    sampled[d_row] = s.sample_from_top64(&all_top64[d_row], (base_pos + 2) as usize);
                                }
                            }
                        }
                        (sampled, None, ems, vms)
                    };
                    let ver_call_ms = t_ver_start.map(|t| t.elapsed().as_secs_f64() * 1000.0).unwrap_or(0.0);

                    if tree_active {
                        self.tree_steps_cnt += 1;
                    }
                    let vms = ver_ms as f32;
                    self.slice_ctrl.observe_decode(vms);
                    if b == 1 {
                        if total_m_ver < self.ver_ms_ema_b1.len() {
                            let max_ok = (self.ver_ms_ema_b1[total_m_ver] * 1.85f32).min(95.0f32);
                            if vms > 1.0f32 && vms < max_ok {
                                self.ver_ms_ema_b1[total_m_ver] = 0.78f32 * self.ver_ms_ema_b1[total_m_ver] + 0.22f32 * vms;
                                // Light isotonic smoothing prevents single-step NVMe jitter bumps from trapping Waterfill.
                                if total_m_ver >= 3 && total_m_ver + 1 < self.ver_ms_ema_b1.len() {
                                    let mid = 0.5f32 * (self.ver_ms_ema_b1[total_m_ver - 1] + self.ver_ms_ema_b1[total_m_ver + 1]);
                                    self.ver_ms_ema_b1[total_m_ver] = 0.75f32 * self.ver_ms_ema_b1[total_m_ver] + 0.25f32 * mid;
                                }
                                for q in 2..self.ver_ms_ema_b1.len() {
                                    if self.ver_ms_ema_b1[q] < self.ver_ms_ema_b1[q - 1] + 0.4f32 {
                                        self.ver_ms_ema_b1[q] = self.ver_ms_ema_b1[q - 1] + 0.4f32;
                                    }
                                }
                            }
                        }
                    } else if all_greedy && b >= 8 && total_m_ver < self.ver_ms_ema_greedy.len() {
                        if vms > 1.0f32 && vms < 220.0f32 {
                            self.ver_ms_ema_greedy[total_m_ver] = 0.78f32 * self.ver_ms_ema_greedy[total_m_ver] + 0.22f32 * vms;
                        }
                    } else if total_m_ver < self.ver_ms_ema.len() {
                        let max_ok = if total_m_ver <= 8 { (self.ver_ms_ema[total_m_ver] * 2.00f32).min(110.0f32) } else { 280.0f32 };
                        if vms > 1.0f32 && vms < max_ok {
                            self.ver_ms_ema[total_m_ver] = 0.78f32 * self.ver_ms_ema[total_m_ver] + 0.22f32 * vms;
                        }
                    }
                    if trace_dec {
                        self.trace_step_cnt += 1;
                        if self.trace_step_cnt <= 25 || (self.trace_step_cnt % 15) == 0 {
                            eprintln!(
                                "[DEC-TRACE step={} B={} M={} k_use={:?} kb={} kc={} kd={}] ver_ms={:.2} call_ms={:.2} eng_ms={:.2} ema={:.2} draft_est={:.2} lk={} wins=(b={},c={},d={})/{}",
                                self.trace_step_cnt, b, total_m_ver, &k_use_vec, k_b_use, k_c_use, k_d_use, ver_ms, ver_call_ms, eng_ms,
                                if b == 1 && total_m_ver < self.ver_ms_ema_b1.len() { self.ver_ms_ema_b1[total_m_ver] } else if all_greedy && b >= 8 { self.ver_ms_ema_greedy[total_m_ver.min(192)] } else { self.ver_ms_ema[total_m_ver.min(192)] },
                                t_draft_est_ms, all_lookup_hit,
                                self.tree_b_wins_cnt, self.tree_c_wins_cnt, self.tree_d_wins_cnt, self.tree_steps_cnt
                            );
                        }
                    }

                    //4e. Exact lossless verification across Branch A, Branch B (root fork), and Branch C (step-1 fork)!
                    let mut rb_items = Vec::with_capacity(b);
                    let mut alt_commit: Option<(i32, i32, i32, i32, i32)> = None;
                    let mut seed_sids: Vec<i32> = Vec::with_capacity(b * 8);
                    let mut seed_poss: Vec<i32> = Vec::with_capacity(b * 8);
                    let mut seed_rows: Vec<i32> = Vec::with_capacity(b * 8);
                    // (k_match, won_branch: 0=A/1=B/2=C, bonus_tok, new_len)
                    let mut per_slot_res: Vec<(usize, u8, i32, i32)> = Vec::with_capacity(b);

                    for (bi, &idx) in dec_indices.iter().enumerate() {
                        let k_use_i = k_use_vec[bi];
                        let m_ver_i = k_use_i + 1;
                        let v_off = v_offs[bi];
                        let s = &mut self.active[idx];
                        let base_pos = s.apos + 1;
                        let d_slice = &slot_drafts[bi];
                        let (k_match, won_branch, bonus_tok) = if let Some(ref all_top64) = all_top64_opt {
                            let tree_ref = EmcTreeRef {
                                is_tree_slot0: bi == 0,
                                k_b_use,
                                tree_b_toks: &tree_b_toks,
                                tree_b_q: &tree_b_q,
                                k_c_use,
                                tree_c_toks: &tree_c_toks,
                                tree_c_q: &tree_c_q,
                                k_d_use,
                                tree_d_tok,
                            };
                            let (km, wb, bt) = verify_slot_emc(
                                s,
                                all_top64,
                                v_off,
                                k_use_i,
                                d_slice,
                                &slot_draft_q[bi],
                                is_lookup_slot[bi],
                                &tree_ref,
                                eos,
                            );
                            match wb {
                                1 => self.tree_b_wins_cnt += 1,
                                2 => self.tree_c_wins_cnt += 1,
                                3 => self.tree_d_wins_cnt += 1,
                                _ => {}
                            }
                            (km, wb, bt)
                        } else {
                            let t_slice = &target_toks[v_off..v_off + m_ver_i];
                            let mut k_match = 0usize;
                            let mut won_branch: u8 = 0; // 0=A, 1=B, 2=C, 3=D
                            let mut bonus_tok = t_slice[0];

                            if bi == 0 && k_b_use > 0 && bonus_tok != d_slice[0] && bonus_tok == tree_b_toks[0] {
                                // BRANCH B WON (100% lossless exact match)!
                                if tree_b_toks[0] != eos && tree_b_toks[0] != TOK_EOT {
                                    won_branch = 1;
                                    self.tree_b_wins_cnt += 1;
                                    k_match = 1;
                                    let b_start = v_off + m_ver_i;
                                    bonus_tok = target_toks[b_start];
                                    while k_match < k_b_use {
                                        if bonus_tok == tree_b_toks[k_match] {
                                            if tree_b_toks[k_match] == eos || tree_b_toks[k_match] == TOK_EOT {
                                                break;
                                            }
                                            k_match += 1;
                                            bonus_tok = target_toks[b_start + k_match - 1];
                                        } else {
                                            break;
                                        }
                                    }
                                }
                            } else if bi == 0 && k_d_use == 1 && bonus_tok != d_slice[0] && bonus_tok == tree_d_tok {
                                // BRANCH D (Rank-3 root fork) WON (100% lossless exact match)!
                                if tree_d_tok != eos && tree_d_tok != TOK_EOT {
                                    won_branch = 3;
                                    self.tree_d_wins_cnt += 1;
                                    k_match = 1;
                                    let d_row = v_off + m_ver_i + k_b_use + k_c_use;
                                    bonus_tok = target_toks[d_row];
                                }
                            } else {
                                while k_match < k_use_i {
                                    if t_slice[k_match] == d_slice[k_match] {
                                        if d_slice[k_match] == eos || d_slice[k_match] == TOK_EOT {
                                            bonus_tok = d_slice[k_match];
                                            break;
                                        }
                                        k_match += 1;
                                        bonus_tok = t_slice[k_match];
                                    } else {
                                        // Check Branch C (2nd-level fork after a0!) if we failed right at step 1!
                                        if bi == 0 && k_match == 1 && k_c_use > 0 && t_slice[1] == tree_c_toks[0] {
                                            if tree_c_toks[0] != eos && tree_c_toks[0] != TOK_EOT {
                                                won_branch = 2;
                                                self.tree_c_wins_cnt += 1;
                                                let c_start = v_off + m_ver_i + k_b_use;
                                                let mut kc_acc = 1usize;
                                                bonus_tok = target_toks[c_start];
                                                if k_c_use >= 2 && bonus_tok == tree_c_toks[1] && tree_c_toks[1] != eos && tree_c_toks[1] != TOK_EOT {
                                                    kc_acc = 2;
                                                    bonus_tok = target_toks[c_start + 1];
                                                }
                                                k_match = 1 + kc_acc;
                                                break;
                                            }
                                        }
                                        bonus_tok = t_slice[k_match];
                                        break;
                                    }
                                }
                            }
                            (k_match, won_branch, bonus_tok)
                        };

                        if adaptive_on && !is_lookup_slot[bi] && k_use_i > 0 {
                            let ratio = ((k_match as f32) + 0.35f32) / (pred_gain_vec[bi] + 0.35f32);
                            s.conf_calib = (0.82f32 * s.conf_calib + 0.18f32 * (s.conf_calib * ratio.clamp(0.7, 1.45))).clamp(0.65f32, 1.42f32);
                            s.accept_ema = 0.78f32 * s.accept_ema + 0.22f32 * (k_match as f32);
                            if b == 1 {
                                s.draft_width_guard.observe_dspark(k_match, k_use_i, self.k_spec, &self.ver_ms_ema_b1);
                            }
                        }
                        let is_slot_constrained = s.json_grammar.is_some()
                            || (s.params.repetition_penalty - 1.0).abs() > 1e-3;
                        if all_top64_opt.is_none() && !is_slot_constrained && won_branch == 0 && k_match < k_use_i {
                            let hint_start_idx = v_off + k_match + 1;
                            let hint_end_idx = v_off + m_ver_i;
                            if hint_start_idx < hint_end_idx {
                                s.record_rejection_hints(base_pos + (k_match as i32) + 2, &target_toks[hint_start_idx..hint_end_idx]);
                            } else {
                                s.clear_rejection_hints();
                            }
                        } else {
                            s.clear_rejection_hints();
                        }
                        let n_commit = 1 + k_match;
                        let new_len = base_pos + n_commit as i32;
                        let restore_cnt = m_ver_i.saturating_sub(n_commit) as i32;
                        if restore_cnt > 0 {
                            rb_items.push((s.slot_id, base_pos, new_len, restore_cnt));
                        }
                        if won_branch == 1 {
                            let b_start = v_off + m_ver_i;
                            alt_commit = Some((s.slot_id, base_pos + 1, 0, k_match as i32, new_len));
                            seed_sids.push(s.slot_id);
                            seed_poss.push(base_pos);
                            seed_rows.push(v_off as i32);
                            for bj in 0..k_match {
                                seed_sids.push(s.slot_id);
                                seed_poss.push(base_pos + 1 + bj as i32);
                                seed_rows.push((b_start + bj) as i32);
                            }
                        } else if won_branch == 2 {
                            let kc_acc = k_match - 1;
                            let c_start = v_off + m_ver_i + k_b_use;
                            alt_commit = Some((s.slot_id, base_pos + 2, 3, kc_acc as i32, new_len));
                            seed_sids.push(s.slot_id);
                            seed_poss.push(base_pos);
                            seed_rows.push(v_off as i32);
                            seed_sids.push(s.slot_id);
                            seed_poss.push(base_pos + 1);
                            seed_rows.push((v_off + 1) as i32);
                            for cj in 0..kc_acc {
                                seed_sids.push(s.slot_id);
                                seed_poss.push(base_pos + 2 + cj as i32);
                                seed_rows.push((c_start + cj) as i32);
                            }
                        } else if won_branch == 3 {
                            let d_row = v_off + m_ver_i + k_b_use + k_c_use;
                            alt_commit = Some((s.slot_id, base_pos + 1, 5, 1, new_len));
                            seed_sids.push(s.slot_id);
                            seed_poss.push(base_pos);
                            seed_rows.push(v_off as i32);
                            seed_sids.push(s.slot_id);
                            seed_poss.push(base_pos + 1);
                            seed_rows.push(d_row as i32);
                        } else {
                            for j in 0..n_commit {
                                seed_sids.push(s.slot_id);
                                seed_poss.push(base_pos + j as i32);
                                seed_rows.push((v_off + j) as i32);
                            }
                        }
                        if trace_dec && bi == 0 && (self.trace_step_cnt <= 25 || (self.trace_step_cnt % 10) == 0) {
                            eprintln!(
                                "[DEC-MATCH step={} M={} ka={} kb={} kc={} kd={} match={} br={}] ver_ms={:.2} ema={:.2} calib={:.2} a_ema={:.2} c0={:.2} pb0={:.2} pc1={:.2}",
                                self.trace_step_cnt, total_m_ver, k_use_i, k_b_use, k_c_use, k_d_use, k_match, won_branch, ver_ms,
                                if b == 1 && total_m_ver < self.ver_ms_ema_b1.len() { self.ver_ms_ema_b1[total_m_ver] } else if all_greedy && b >= 8 { self.ver_ms_ema_greedy[total_m_ver.min(192)] } else { self.ver_ms_ema[total_m_ver.min(192)] }, s.conf_calib, s.accept_ema,
                                slot_confs[0].first().copied().unwrap_or(0.0), tree_b_confs[0], tree_c_confs[0]
                            );
                        }
                        per_slot_res.push((k_match, won_branch, bonus_tok, new_len));
                    }

                    // Fused 1-RPC post-speculative commit (rollback + optional Branch B/C/D commit + DSpark seed + tree-spec clear!)
                    // Tree-spec clear executes AFTER alt_commit inside the same RPC!
                    let _ = (&tree_mask_16, &tree_bidx_16);
                    self.engine.post_spec_commit(&rb_items, alt_commit, &seed_sids, &seed_poss, &seed_rows, tree_active);

                    // Record EXACT observed speculative throughput (tok/ms) per (temp-bucket, concurrency-tier) for Dinkelbach Auto-Bypass!
                    if b >= 2 && b <= 32 && !all_lookup_hit && ver_ms > 1.0 && ver_ms < 250.0 {
                        let mean_temp: f32 = dec_indices.iter().map(|&idx| self.active[idx].params.temperature).sum::<f32>() / (b as f32);
                        let mode_i = if all_greedy { 2usize } else if mean_temp < 0.45f32 { 1usize } else { 0usize };
                        let b_tier = if b <= 3 { 2 } else if b <= 7 { 4 } else if b <= 15 { 8 } else if b <= 23 { 16 } else { 32 };
                        let tot_emit: usize = per_slot_res.iter().map(|&(km, _, _, _)| 1 + km).sum();
                        let step_ms = t_draft_est_ms + (ver_ms as f32) + 0.55f32;
                        let obs_tps_per_slot = (tot_emit as f32) / (step_ms.max(1.0f32) * (b as f32));
                        for &slot_b in &[b, b_tier] {
                            let scaled_tps = obs_tps_per_slot * (slot_b as f32);
                            let n = self.spec_samples[mode_i][slot_b];
                            if n == 0 {
                                self.spec_tps_ema[mode_i][slot_b] = scaled_tps;
                            } else {
                                let alpha = if n <= 4 { 0.45f32 } else { 0.35f32 };
                                self.spec_tps_ema[mode_i][slot_b] = (1.0f32 - alpha) * self.spec_tps_ema[mode_i][slot_b] + alpha * scaled_tps;
                            }
                            self.spec_samples[mode_i][slot_b] = n.saturating_add(1);
                        }
                    }

                    let mut finished_active_indices: Vec<(usize, usize)> = Vec::new(); //(active_idx, exact_committed_len)
                    for (bi, &idx) in dec_indices.iter().enumerate() {
                        let (k_match, won_branch, mut bonus_tok, new_len) = per_slot_res[bi];
                        let s = &mut self.active[idx];
                        let prev_len = s.all_tokens.len();
                        let mut early_done = false;
                        let mut done = false;
                        for j in 0..k_match {
                            let tok_j = match won_branch {
                                1 => tree_b_toks[j],
                                2 => if j == 0 { slot_drafts[bi][0] } else { tree_c_toks[j - 1] },
                                3 => tree_d_tok,
                                _ => slot_drafts[bi][j],
                            };
                            if s.emit_token(tok_j, eos, max_ctx, &tokenizer, &loop_breaks) {
                                done = true;
                                early_done = true;
                                break;
                            }
                        }
                        if !done {
                            //KV-Cache-Exact Thinking Budget Enforcer: bonus_tok is NOT in KV yet!
                            if s.should_force_close_thinking() && bonus_tok != TOK_THINK_END {
                                let reason = if s.force_close_think { "loop_guard" } else { "thinking_budget" };
                                eprintln!(
                                    "[NaiZi Guard] thinking_forced_close path=spec slot={} think_toks={} cap={} reason={}",
                                    s.slot_id, s.thinking_tokens, s.params.max_thinking_tokens, reason
                                );
                                bonus_tok = TOK_THINK_END;
                                thinking_forced_closes.fetch_add(1, Ordering::Relaxed);
                            }
                            if s.emit_token(bonus_tok, eos, max_ctx, &tokenizer, &loop_breaks) {
                                done = true;
                            }
                        }
                        // Incrementally feed newly verified tokens into prompt-scoped 4-way LFU SpecMem (15-tok continuations!)
                        if self.spec_mem.is_enabled() && !s.has_images && s.all_tokens.len() >= 6 && s.all_tokens.len() > prev_len {
                            let rec_from = prev_len.saturating_sub(19);
                            let n_all = s.all_tokens.len();
                            let psig = s.prompt_sig;
                            for p in rec_from..n_all.saturating_sub(5) {
                                let key = [s.all_tokens[p], s.all_tokens[p + 1], s.all_tokens[p + 2], s.all_tokens[p + 3]];
                                self.spec_mem.insert_scoped(key, psig, &s.all_tokens[p + 4..], eos);
                            }
                        }
                        if done {
                            let committed = if early_done { 0 } else { new_len as usize };
                            finished_active_indices.push((idx, committed));
                        } else {
                            s.apos = new_len - 1;
                            s.root_tok = bonus_tok;
                        }
                    }
                    finished_active_indices.sort_unstable_by_key(|x| x.0);
                    for &(fi, committed) in finished_active_indices.iter().rev() {
                        let finished = self.active.remove(fi);
                        self.generation_tokens_total.fetch_add(finished.generated_ids.len() as u64, Ordering::Relaxed);
                        let sid = finished.slot_id as usize;
                        if committed > 0 && committed <= finished.all_tokens.len() && !finished.tx.is_closed() {
                            if !finished.has_images {
                                self.spec_mem.record_window_scoped(&finished.all_tokens[..committed], finished.prompt_sig, eos);
                            }
                            self.slot_cache[sid] = finished.all_tokens[..committed].to_vec();
                            self.slot_cache_salt[sid] = finished.cache_salt;
                            self.slot_image_sigs[sid] = finished.image_sigs;
                            self.slot_cached_first_tok[sid] = None;
                            self.slot_dspark_valid[sid] = finished.dspark_seeded;
                            if !finished.has_images && committed >= 256 && self.slot_cache_salt[sid].is_none() {
                                self.engine.kv_store_save_slot(finished.slot_id, &self.slot_cache[sid], finished.dspark_seeded);
                            }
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