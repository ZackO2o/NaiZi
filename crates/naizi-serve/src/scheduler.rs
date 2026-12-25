//! Continuous Batching Scheduler: Interleaved Prefill/Decode, CoW Leader-Follower Coalescing,
//! Binary-Root Tree-DSpark, N-gram Lookup, and 12-Path Fatal Watchdog Fault Containment.
//!
//! Structured as `SchedulerLoop` decomposed into 7 cohesive phase methods:
//! 1. `sweep_and_drain` — immediate client-disconnect KV reclaim + queue drain
//! 2. `admit_waiting_requests` — L0/L2/L3 prefix cache + zero-copy CoW fan-out
//! 3. `run_packed_short_prefill` — multi-slot packed short/suffix prefill
//! 4. `run_chunked_prefill` — SJF + decode-priority YOCO interleaved chunked prefill
//! 5. `prepare_dspark_speculative_batch` — O(1) N-gram + Binary-Root Tree/Chain2 DSpark drafting
//! 6. `verify_and_commit_speculative` — 40L CUDA Graph verify + exact stochastic rejection
//! 7. `run_standard_decode_step` — batched standard decode fallback

use crate::sampling::{common_prefix_len, est_kv_pages_for_tokens, ActiveSlot};
use crate::spec_mem::SpecMem;
use crate::types::{GenParams, LoraCmd, PendingRequest, TokenEvent, TOK_EOT, TOK_THINK_END};
use serde_json::json;
use naizi_core::{FatalWatchdog, ParallelMode};
use naizi_engine::{DsparkSampleParams, NaiZiEngine, ValIdPair};
use naizi_guard::{read_uma_mem_available_mib, uma_guard_min_mib};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use tokio::sync::mpsc;

static COUPLED_SEED_SEQ: AtomicU64 = AtomicU64::new(1);

/// Generate a unique high-entropy non-zero 64-bit Coupled Gumbel-Max seed for requests without explicit `seed`.
fn resolve_slot_params(mut params: GenParams, slot_id: i32) -> (GenParams, u64) {
    let seed = if params.explicit_seed {
        if params.seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { params.seed }
    } else {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0x517C_C1B7_2722_0A95);
        let seq = COUPLED_SEED_SEQ.fetch_add(1, Ordering::Relaxed);
        let mut z = nanos
            ^ seq.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ ((slot_id as u64 + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9));
        z ^= z >> 30;
        z = z.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z ^= z >> 27;
        z = z.wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        z.max(1)
    };
    if params.temperature > 0.01 {
        params.seed = seed;
    }
    (params, seed)
}

fn check_engine_res<T>(res: anyhow::Result<T>, watchdog: &FatalWatchdog, ctx: &str) -> Option<T> {
    match res {
        Ok(v) => Some(v),
        Err(e) => {
            let msg = format!("{}: {}", ctx, e);
            eprintln!("[NaiZi Scheduler] Engine error: {}", msg);
            watchdog.inspect_and_trip_if_fatal(&msg);
            None
        }
    }
}

macro_rules! try_step {
    ($sched:expr, $ret:expr, $expr:expr, $ctx:expr) => {
        match check_engine_res($expr, &$sched.watchdog, $ctx) {
            Some(v) => v,
            None => {
                $sched.recover_all_active_slots();
                return $ret;
            }
        }
    };
}

struct SpeculativeBatch {
    all_greedy: bool,
    all_lookup_hit: bool,
    t_draft_est_ms: f32,
    k_use_vec: Vec<usize>,
    pred_gain_vec: Vec<f32>,
    slot_drafts: Vec<Vec<i32>>,
    slot_confs: Vec<Vec<f32>>,
    slot_draft_q: Vec<Vec<Vec<(i32, f32)>>>,
    is_lookup_slot: Vec<bool>,
    total_m_ver: usize,
    v_slots: Vec<i32>,
    v_toks: Vec<i32>,
    v_pos: Vec<i32>,
    v_ctx4: Vec<[i32; 4]>,
    v_lora_rows: Vec<u8>,
    v_offs: Vec<usize>,
    tree_b_toks: [i32; 3],
    tree_b_confs: [f32; 3],
    tree_b_q: [Vec<(i32, f32)>; 2],
    k_b_use: usize,
    tree_c_toks: [i32; 2],
    tree_c_confs: [f32; 2],
    tree_c_q: Vec<(i32, f32)>,
    k_c_use: usize,
    tree_d_tok: i32,
    k_d_use: usize,
    tree_mask_16: [u32; 16],
    tree_bidx_16: [i32; 16],
}

fn extract_q_slice(top32: &[ValIdPair], slot_idx: usize) -> Vec<(i32, f32)> {
    let base = slot_idx * 32;
    if base + 32 > top32.len() {
        return Vec::new();
    }
    top32[base..base + 32]
        .iter()
        .filter(|p| p.id >= 0 && p.val > 0.0)
        .map(|p| (p.id, p.val))
        .collect()
}

struct TreeHorizonInput<'a> {
    slot_confs: &'a [f32],
    lim_a: usize,
    calib: f32,
    is_greedy: bool,
    tree_has_b: bool,
    tree_b_toks: [i32; 3],
    tree_b_confs: [f32; 3],
    tree_has_c: bool,
    tree_c_confs: [f32; 2],
    tree_has_d: bool,
    tree_d_conf: f32,
    eos: i32,
}

#[inline]
fn suffix_wide_max_k() -> usize {
    static MAX_K: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MAX_K.get_or_init(|| {
        std::env::var("NAIZI_SUFFIX_MAX_K")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(24)
            .clamp(8, 31)
    })
}

/// Returns true iff cached slot image spans match incoming request image spans identically
/// on `[0..prefix_len)` and no image span straddles `prefix_len`.
/// Balanced continuation chunk planner: when remaining tokens `prompt_len - st` exceed one
/// `chunk_cap` by only a tiny non-SP4 tail (`< 1024`), re-split the last two chunks evenly into
/// `128`-aligned fast chunks `ceil((chunk_cap + tail) / 2)` so the final chunk never falls off
/// the fast SP4 / large-tile prefill path.
fn balance_continuation_chunk_end(st: usize, prompt_len: usize, chunk_cap: usize) -> usize {
    let rem = prompt_len.saturating_sub(st);
    if rem <= chunk_cap || chunk_cap < 2048 {
        return (st + chunk_cap).min(prompt_len);
    }
    let after_one = rem - chunk_cap;
    if after_one > 0 && after_one < 1024 {
        let half = ((rem + 1) / 2 + 127) & !127;
        let tail = rem.saturating_sub(half);
        if half >= 1024 && half <= chunk_cap && tail >= 1024 {
            return st + half;
        }
    }
    (st + chunk_cap).min(prompt_len)
}

fn mm_prefix_compatible(
    cached_sigs: &[(usize, usize, u128)],
    req_sigs: &[(usize, usize, u128)],
    prefix_len: usize,
) -> bool {
    let mut ci = 0usize;
    while ci < cached_sigs.len() && cached_sigs[ci].0 < prefix_len {
        if cached_sigs[ci].1 > prefix_len {
            return false;
        }
        ci += 1;
    }
    let mut ri = 0usize;
    while ri < req_sigs.len() && req_sigs[ri].0 < prefix_len {
        if req_sigs[ri].1 > prefix_len {
            return false;
        }
        ri += 1;
    }
    cached_sigs[..ci] == req_sigs[..ri]
}

/// Original NaiZi Multi-Concurrency Marginal-Gain Waterfill Speculative Budget Allocator.
///
/// Greedily assigns heterogeneous per-slot draft depths `k_i` across concurrent slots to maximize
/// expected verified throughput `E[accepted_total] / T_ver(M)` within CUDA-Graph-aligned row buckets.
fn compute_waterfill_k_budget<F: Fn(usize) -> f32>(
    slot_confs: &[Vec<f32>],
    max_k_per_slot: &[usize],
    calibs: &[f32],
    is_lookup: &[bool],
    all_greedy: bool,
    conf_pow: f32,
    m_cap: usize,
    step_cost_ms: F,
) -> (Vec<usize>, Vec<f32>) {
    let b = slot_confs.len();
    let mut k_use = vec![0usize; b];
    let mut pred_gain = vec![0.0f32; b];
    let mut floor_vec = vec![0usize; b];
    let mut base_q = b;
    let mut base_gain = b as f32;

    if all_greedy && b >= 2 && b <= 8 {
        for bi in 0..b {
            let lim = slot_confs[bi].len().min(max_k_per_slot[bi]);
            let c0 = slot_confs[bi].first().copied().unwrap_or(0.0);
            let c1 = slot_confs[bi].get(1).copied().unwrap_or(0.0);
            if lim >= 2 && c0 >= 0.78f32 && c1 >= 0.70f32 {
                floor_vec[bi] = 2;
                base_q += 2;
            } else if lim >= 1 && c0 >= 0.55f32 {
                floor_vec[bi] = 1;
                base_q += 1;
            }
        }
    }

    let total_cands: usize = slot_confs
        .iter()
        .enumerate()
        .map(|(bi, v)| v.len().min(max_k_per_slot[bi]).saturating_sub(floor_vec[bi]))
        .sum();
    let mut cands: Vec<(f32, usize)> = Vec::with_capacity(total_cands);
    for bi in 0..b {
        let calib = if is_lookup[bi] { 1.0f32 } else { calibs[bi] };
        let mut surv = 1.0f32;
        let lim = slot_confs[bi].len().min(max_k_per_slot[bi]);
        for j in 0..lim {
            let base = slot_confs[bi][j].clamp(0.0, 1.0);
            let shaped = if is_lookup[bi] { base } else { base.powf(conf_pow) };
            surv *= (shaped * calib).min(0.995f32);
            if j < floor_vec[bi] {
                base_gain += surv;
                pred_gain[bi] += surv;
            } else {
                cands.push((surv, bi));
            }
        }
    }
    cands.sort_by(|a, b| b.0.total_cmp(&a.0));

    let is_graph_aligned = |q: usize| -> bool {
        q <= 16
            || (q <= 32 && (q & 3) == 0)
            || (q <= 64 && (q & 7) == 0)
            || (q & 15) == 0
    };
    let mut best_r = 0usize;
    let mut best_u = if base_q <= m_cap && is_graph_aligned(base_q) {
        base_gain / step_cost_ms(base_q)
    } else {
        -1.0f32
    };
    let mut acc_gain = base_gain;
    for (r_idx, &(p_surv, _)) in cands.iter().enumerate() {
        acc_gain += p_surv;
        let q = base_q + r_idx + 1;
        if q > m_cap {
            break;
        }
        if !is_graph_aligned(q) {
            continue;
        }
        let u = acc_gain / step_cost_ms(q);
        if u > best_u {
            best_u = u;
            best_r = r_idx + 1;
        }
    }
    k_use.copy_from_slice(&floor_vec);
    for &(p_surv, bi) in cands.iter().take(best_r) {
        k_use[bi] += 1;
        pred_gain[bi] += p_surv;
    }
    (k_use, pred_gain)
}

#[inline]
fn dspark_conf_pow() -> f32 {
    static POW: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *POW.get_or_init(|| {
        std::env::var("NAIZI_CONF_POW")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v >= 0.25 && *v <= 2.0)
            .unwrap_or(0.55f32)
    })
}

#[inline]
fn c1_dual_cutoff_cfg() -> (bool, f32, f32, f32) {
    static CFG: std::sync::OnceLock<(bool, f32, f32, f32)> = std::sync::OnceLock::new();
    *CFG.get_or_init(|| {
        let on = std::env::var("NAIZI_C1_DUAL_CUTOFF")
            .ok()
            .map(|s| !matches!(s.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no"))
            .unwrap_or(true);
        let c_th = std::env::var("NAIZI_C1_DUAL_C")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .filter(|v| v.is_finite() && (0.0..=1.0).contains(v))
            .unwrap_or(0.16f32);
        let p_th = std::env::var("NAIZI_C1_DUAL_P")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .filter(|v| v.is_finite() && (0.0..=1.0).contains(v))
            .unwrap_or(0.68f32);
        // Sibling fork rows share parent prefix context and reuse already-routed MoE experts,
        // costing ~0.42x the marginal DRAM time of an independent primary-chain depth row on GB10.
        let fork_ratio = std::env::var("NAIZI_C1_FORK_COST_RATIO")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .filter(|v| v.is_finite() && (0.15..=1.0).contains(v))
            .unwrap_or(0.42f32);
        (on, c_th, p_th, fork_ratio)
    })
}

/// Strictly-causal (pre-target-only, 100% TVD=0 lossless) dual-confidence prefix cutoff.
/// Computes cumulative survival `C_j = prod_{i=0..=j} c_i` along the primary chain and stops
/// extending at the first `j >= 1` where BOTH `C_j < c_th` AND `c_j < p_th`.
/// Depth 0 is always preserved; high-confidence code/JSON prefixes (`c_j >= p_th`) are never cut.
pub(crate) fn naizi_dual_conf_prefix_limit(confs: &[f32], lim: usize, c_th: f32, p_th: f32) -> usize {
    let n = lim.min(confs.len());
    if n <= 1 {
        return n;
    }
    for &c in &confs[..n] {
        if !c.is_finite() || c < 0.0 {
            return n;
        }
    }
    let mut c_prod = confs[0].clamp(0.0, 1.0);
    for j in 1..n {
        let cj = confs[j].clamp(0.0, 1.0);
        c_prod *= cj;
        if c_prod < c_th && cj < p_th {
            return j;
        }
    }
    n
}

/// Original NaiZi MoE-Routing-Overlap Renewal-Rate Tree Planner (100% TVD=0 Lossless).
/// Combines strictly-causal dual-confidence prefix cutoff with routing-overlap sibling fork pricing:
/// sibling branches (B/C/D) reuse already-routed MoE experts at `fork_cost_ratio` (~0.42x primary cost),
/// maximizing expected verified tokens per millisecond `E[emit] / T_eff(ka, kb, kc, kd)`.
fn select_b1_tree_horizon<F: Fn(usize) -> f32>(inp: &TreeHorizonInput<'_>, step_cost_ms: F) -> (usize, usize, usize, usize, f32) {
    let (dual_on, c_th, p_th, fork_ratio) = c1_dual_cutoff_cfg();
    let raw_lim = inp.lim_a.min(10);
    let cpow = dspark_conf_pow();
    // Calibrate pre-target draft confidences BEFORE dual-confidence prefix cutoff so high-acceptance
    // code/JSON chains are never prematurely pruned by uncalibrated raw head probabilities.
    let mut cal_confs = [0.0f32; 10];
    for j in 0..raw_lim {
        let base = inp.slot_confs[j];
        cal_confs[j] = if base.is_finite() && base >= 0.0 {
            (base.clamp(0.0, 1.0).powf(cpow) * inp.calib).min(0.995f32)
        } else {
            base
        };
    }
    let lim_a = if dual_on {
        naizi_dual_conf_prefix_limit(&cal_confs[..raw_lim], raw_lim, c_th, p_th)
    } else {
        raw_lim
    };
    let mut gain_a = [0.0f32; 11];
    let mut surv_a = 1.0f32;
    for j in 0..lim_a {
        surv_a *= cal_confs[j].clamp(0.0, 0.995f32);
        gain_a[j + 1] = gain_a[j] + surv_a;
    }
    let mut gain_b = [0.0f32; 4];
    let mut max_b_len = 0usize;
    if inp.tree_has_b {
        let mut surv_b = inp.tree_b_confs[0];
        gain_b[1] = surv_b;
        max_b_len = 1;
        if inp.tree_b_toks[1] >= 0 && inp.tree_b_toks[1] != inp.eos && inp.tree_b_toks[1] != TOK_EOT {
            surv_b *= inp.tree_b_confs[1];
            gain_b[2] = gain_b[1] + surv_b;
            max_b_len = 2;
            if inp.tree_b_toks[2] >= 0 && inp.tree_b_toks[2] != inp.eos && inp.tree_b_toks[2] != TOK_EOT {
                surv_b *= inp.tree_b_confs[2];
                gain_b[3] = gain_b[2] + surv_b;
                max_b_len = 3;
            }
        }
    }
    let mut gain_c = [0.0f32; 3];
    if inp.tree_has_c {
        let surv_c1 = inp.tree_c_confs[0];
        gain_c[1] = surv_c1;
        gain_c[2] = surv_c1 + surv_c1 * inp.tree_c_confs[1];
    }
    let _ = inp.is_greedy;
    let ka_floor = 1usize;
    let mut best = (0usize, 0usize, 0usize, 0usize, 0.0f32);
    let mut best_u = 1.0f32 / step_cost_ms(1);
    for ka in ka_floor..=lim_a {
        let primary_cost = step_cost_ms(1 + ka);
        let max_kb = if ka <= 8 && inp.tree_has_b && inp.tree_b_confs[0] >= 0.06f32 {
            max_b_len.min(9usize.saturating_sub(ka))
        } else {
            0
        };
        for kb in 0..=max_kb {
            let max_kc = if ka <= 8 && inp.tree_has_c && ka >= 1 && inp.tree_c_confs[0] >= 0.06f32 {
                2usize.min(9usize.saturating_sub(ka + kb))
            } else {
                0
            };
            for kc in 0..=max_kc {
                let max_kd = if ka <= 8 && inp.tree_has_d && kb >= 1 && (ka + kb + kc) < 9 { 1 } else { 0 };
                for kd in 0..=max_kd {
                    let q = 1 + ka + kb + kc + kd;
                    let raw_q_cost = step_cost_ms(q);
                    // Price sibling fork rows using MoE expert-routing-overlap marginal cost.
                    let fork_extra = (raw_q_cost - primary_cost).max(0.0f32) * fork_ratio;
                    let eff_cost = primary_cost + fork_extra;
                    let g = gain_a[ka] + gain_b[kb] + gain_c[kc] + if kd == 1 { inp.tree_d_conf } else { 0.0f32 };
                    let u = (1.0f32 + g) / eff_cost;
                    if u > best_u {
                        best_u = u;
                        best = (ka, kb, kc, kd, g);
                    }
                }
            }
        }
    }
    best
}

struct EmcTreeRef<'a> {
    is_tree_slot0: bool,
    k_b_use: usize,
    tree_b_toks: &'a [i32; 3],
    tree_b_q: &'a [Vec<(i32, f32)>; 2],
    k_c_use: usize,
    tree_c_toks: &'a [i32; 2],
    tree_c_q: &'a [(i32, f32)],
    k_d_use: usize,
    tree_d_tok: i32,
}

/// 100% Unbiased Exact Maximal Coupling verification across Branch A + optional 4-Branch Tree (B/C/D).
/// Returns `(k_match, won_branch, bonus_tok)`.
fn verify_slot_emc(
    s: &mut ActiveSlot,
    all_top64: &[Vec<(i32, f32)>],
    v_off: usize,
    k_use_i: usize,
    d_slice: &[i32],
    q_slice: &[Vec<(i32, f32)>],
    is_lookup: bool,
    tree: &EmcTreeRef<'_>,
    eos: i32,
) -> (usize, u8, i32) {
    let base_pos = s.apos + 1;
    let m_ver_i = k_use_i + 1;
    let empty_q: &[(i32, f32)] = &[];
    let get_q = |j: usize| -> &[(i32, f32)] {
        if is_lookup {
            empty_q
        } else {
            q_slice.get(j).map(|v| v.as_slice()).unwrap_or(empty_q)
        }
    };
    if k_use_i == 0 {
        let bonus = s.sample_from_top64(&all_top64[v_off], (base_pos + 1) as usize);
        return (0, 0, bonus);
    }

    // Step 0: test Branch A root draft a0 with Exact Maximal Coupling!
    let (acc0, tok0) = s.verify_emc_step(&all_top64[v_off], d_slice[0], get_q(0), (base_pos + 1) as usize, 0);
    if !acc0 {
        // Branch A rejected at step 0; exact residual sample `tok0` has exact marginal p_target!
        if tree.is_tree_slot0 && tree.k_b_use > 0 && tok0 == tree.tree_b_toks[0] && tok0 != eos && tok0 != TOK_EOT {
            // BRANCH B WON (100% unbiased exact match on residual sample!)
            let b_start = v_off + m_ver_i;
            let mut k_match = 1usize;
            while k_match < tree.k_b_use {
                let d_tok = tree.tree_b_toks[k_match];
                let q_b = tree.tree_b_q.get(k_match - 1).map(|v| v.as_slice()).unwrap_or(empty_q);
                let (acc_b, tok_b) = s.verify_emc_step(
                    &all_top64[b_start + k_match - 1],
                    d_tok,
                    q_b,
                    (base_pos + 1 + k_match as i32) as usize,
                    1,
                );
                if acc_b {
                    if d_tok == eos || d_tok == TOK_EOT {
                        return (k_match, 1, d_tok);
                    }
                    k_match += 1;
                } else {
                    return (k_match, 1, tok_b);
                }
            }
            let bonus = s.sample_from_top64(
                &all_top64[b_start + tree.k_b_use - 1],
                (base_pos + 1 + tree.k_b_use as i32) as usize,
            );
            return (k_match, 1, bonus);
        }
        if tree.is_tree_slot0 && tree.k_d_use == 1 && tok0 == tree.tree_d_tok && tok0 != eos && tok0 != TOK_EOT {
            // BRANCH D (rank-3 root fork) WON (100% unbiased!)
            let d_row = v_off + m_ver_i + tree.k_b_use + tree.k_c_use;
            let bonus = s.sample_from_top64(&all_top64[d_row], (base_pos + 2) as usize);
            return (1, 3, bonus);
        }
        return (0, 0, tok0);
    }

    // Step 0 accepted!
    if d_slice[0] == eos || d_slice[0] == TOK_EOT {
        return (0, 0, d_slice[0]);
    }
    let mut k_match = 1usize;
    while k_match < k_use_i {
        let d_tok = d_slice[k_match];
        let (acc_j, tok_j) = s.verify_emc_step(
            &all_top64[v_off + k_match],
            d_tok,
            get_q(k_match),
            (base_pos + 1 + k_match as i32) as usize,
            0,
        );
        if acc_j {
            if d_tok == eos || d_tok == TOK_EOT {
                return (k_match, 0, d_tok);
            }
            k_match += 1;
        } else {
            // Check Branch C (2nd-level fork after a0!) if rejected right at step 1!
            if tree.is_tree_slot0 && k_match == 1 && tree.k_c_use > 0 && tok_j == tree.tree_c_toks[0] && tok_j != eos && tok_j != TOK_EOT {
                let c_start = v_off + m_ver_i + tree.k_b_use;
                if tree.k_c_use >= 2 {
                    let (acc_c2, tok_c2) = s.verify_emc_step(
                        &all_top64[c_start],
                        tree.tree_c_toks[1],
                        tree.tree_c_q,
                        (base_pos + 3) as usize,
                        2,
                    );
                    if acc_c2 && tree.tree_c_toks[1] != eos && tree.tree_c_toks[1] != TOK_EOT {
                        let bonus = s.sample_from_top64(&all_top64[c_start + 1], (base_pos + 4) as usize);
                        return (3, 2, bonus);
                    }
                    return (2, 2, tok_c2);
                }
                let bonus = s.sample_from_top64(&all_top64[c_start], (base_pos + 3) as usize);
                return (2, 2, bonus);
            }
            return (k_match, 0, tok_j);
        }
    }
    let bonus = s.sample_from_top64(&all_top64[v_off + k_use_i], (base_pos + 1 + k_use_i as i32) as usize);
    (k_match, 0, bonus)
}

struct SchedulerLoop {
    engine: NaiZiEngine,
    req_rx: mpsc::UnboundedReceiver<PendingRequest>,
    lora_cmd_rx: mpsc::UnboundedReceiver<LoraCmd>,
    lora_epoch: Arc<AtomicU64>,
    engram_warm_flag: Arc<AtomicBool>,
    active_count: Arc<AtomicU64>,
    waiting_count: Arc<AtomicU64>,
    thinking_forced_closes: Arc<AtomicU64>,
    loop_breaks: Arc<AtomicU64>,
    prefix_cache_hits: Arc<AtomicU64>,
    prefix_tokens_saved: Arc<AtomicU64>,
    cow_fork_hits: Arc<AtomicU64>,
    cow_pages_shared: Arc<AtomicU64>,
    kv_pool_used_pages: Arc<AtomicU64>,
    generation_tokens_total: Arc<AtomicU64>,
    tokenizing_inflight: Arc<AtomicUsize>,
    max_ctx: usize,
    pad: i32,
    eos: i32,
    img_tok: i32,
    swa: usize,
    k_spec: usize,
    watchdog: Arc<FatalWatchdog>,
    use_dspark: bool,
    tokenizer: Arc<tokenizers::Tokenizer>,
    free_slots: VecDeque<i32>,
    slot_cache: Vec<Vec<i32>>,
    slot_cache_salt: Vec<Option<String>>,
    slot_image_sigs: Vec<Vec<(usize, usize, u128)>>,
    slot_cached_first_tok: Vec<Option<i32>>,
    slot_dspark_valid: Vec<bool>,
    slot_lineage: Vec<u64>,
    next_lineage_id: u64,
    waiting: VecDeque<PendingRequest>,
    active: Vec<ActiveSlot>,
    ver_ms_ema: [f32; 193],
    ver_ms_ema_greedy: [f32; 193],
    ver_ms_ema_b1: [f32; 33],
    nospec_ms_ema: [f32; 33],
    nospec_samples: [u32; 33],
    draft_ms_ema: [f32; 33],
    spec_tps_ema: [[f32; 33]; 3],
    spec_samples: [[u32; 33]; 3],
    trace_dec: bool,
    trace_step_cnt: u64,
    adaptive_on: bool,
    lookup_on: bool,
    chain2_on: bool,
    narrow_dspark_on: bool,
    tree_dspark_on: bool,
    tree_b_wins_cnt: u64,
    tree_c_wins_cnt: u64,
    tree_d_wins_cnt: u64,
    tree_steps_cnt: u64,
    spec_mem: SpecMem,
    dinkelbach_bypass_on: bool,
    bypass_step_cnt: u64,
    interleave_decode_budget: usize,
    slice_ctrl: crate::pacer::NaiziSliceController,
}

impl SchedulerLoop {
    fn recover_all_active_slots(&mut self) {
        let mut tainted_lineages: Vec<u64> = Vec::new();
        for dead in self.active.drain(..) {
            let sid = dead.slot_id as usize;
            let lin = self.slot_lineage[sid];
            if lin != 0 && !tainted_lineages.contains(&lin) {
                tainted_lineages.push(lin);
            }
            self.slot_cache[sid].clear();
            self.slot_cache_salt[sid] = None;
            self.slot_image_sigs[sid].clear();
            self.slot_cached_first_tok[sid] = None;
            self.slot_dspark_valid[sid] = false;
            self.slot_lineage[sid] = 0;
            self.engine.reset_slot(dead.slot_id);
            self.free_slots.push_back(dead.slot_id);
        }
        // Transitive CoW lineage isolation: invalidate any idle warm slot sharing a faulted lineage
        if !tainted_lineages.is_empty() {
            for sid in 0..self.slot_lineage.len() {
                if self.slot_lineage[sid] != 0 && tainted_lineages.contains(&self.slot_lineage[sid]) {
                    self.slot_cache[sid].clear();
                    self.slot_cache_salt[sid] = None;
                    self.slot_image_sigs[sid].clear();
                    self.slot_cached_first_tok[sid] = None;
                    self.slot_dspark_valid[sid] = false;
                    self.slot_lineage[sid] = 0;
                    self.engine.reset_slot(sid as i32);
                }
            }
        }
        self.active_count.store(0, Ordering::Relaxed);
        self.kv_pool_used_pages.store(self.engine.kv_pool_used_pages() as u64, Ordering::Relaxed);
    }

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
        let sidx = sid as usize;
        self.slot_cache[sidx].clear();
        self.slot_cache_salt[sidx] = None;
        self.slot_image_sigs[sidx].clear();
        self.slot_cached_first_tok[sidx] = None;
        self.slot_dspark_valid[sidx] = false;
        self.engine.reset_slot(sid);

        let n = req.prompt_tokens.len();
        let v_full = self.engine.cfg.text_config.vocab_size;
        let pad = self.pad;
        let mut token_logprobs: Vec<Option<f32>> = vec![None; n];
        let mut ok = true;
        let mut start = 0usize;
        while start < n {
            if req.tx.is_closed() {
                ok = false;
                break;
            }
            let end = (start + 192).min(n);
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
            let _ = self.engine.set_lora_rows(&lora_rows);
            match self.engine.forward_all_rows_logits(&slot_ids, &req.prompt_tokens[start..end], &positions, &ctx4) {
                Ok((logits, _, _)) => {
                    for r in 0..m {
                        let abs_pos = start + r;
                        if abs_pos + 1 >= n {
                            break;
                        }
                        let next_tok = req.prompt_tokens[abs_pos + 1] as usize;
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
                            token_logprobs[abs_pos + 1] = Some(lp as f32);
                        }
                    }
                }
                Err(e) => {
                    eprintln!("[NaiZi Fidelity] forward_all_rows_logits failed: {}", e);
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

    /// Fork a zero-copy CoW exact-prompt checkpoint into an idle slot for instant warm replay.
    fn cache_exact_prompt_checkpoint(
        &mut self,
        src_sid: i32,
        prompt_tokens: &[i32],
        cache_salt: &Option<String>,
        first_tok: i32,
        dspark_valid: bool,
    ) {
        if prompt_tokens.len() < 1024 || self.free_slots.len() < 4 {
            return;
        }
        if !matches!(self.engine.parallel_mode, ParallelMode::Tp2 | ParallelMode::Tp4) {
            return;
        }
        let pick_idx = self.free_slots
            .iter()
            .position(|&sid| self.slot_cache[sid as usize].is_empty())
            .unwrap_or(0);
        let Some(cache_sid) = self.free_slots.remove(pick_idx) else { return; };
        let cidx = cache_sid as usize;
        if !self.slot_cache[cidx].is_empty() {
            self.slot_cache[cidx].clear();
            self.slot_cache_salt[cidx] = None;
            self.slot_image_sigs[cidx].clear();
            self.slot_cached_first_tok[cidx] = None;
            self.slot_dspark_valid[cidx] = false;
        }
        if self.engine.fork_slot_kv(src_sid, cache_sid, prompt_tokens.len()).is_some() {
            self.slot_cache[cidx] = prompt_tokens.to_vec();
            self.slot_cache_salt[cidx] = cache_salt.clone();
            self.slot_image_sigs[cidx].clear();
            self.slot_cached_first_tok[cidx] = Some(first_tok);
            self.slot_dspark_valid[cidx] = dspark_valid;
        } else {
            self.engine.reset_slot(cache_sid);
        }
        self.free_slots.push_back(cache_sid);
    }

    fn drain_lora_cmds(&mut self) {
        while let Ok(cmd) = self.lora_cmd_rx.try_recv() {
            match cmd {
                LoraCmd::List(tx) => {
                    let epoch = self.lora_epoch.load(Ordering::Relaxed);
                    let active = self.engine.active_lora_info().map(|(name, path, r, alpha, tensors, bytes)| {
                        json!({
                            "name": name,
                            "path": path,
                            "r": r,
                            "alpha": alpha,
                            "num_tensors": tensors,
                            "vram_kib_per_rank": (bytes as f64) / 1024.0,
                        })
                    });
                    let _ = tx.send(json!({
                        "active": active,
                        "epoch": epoch,
                        "models": [naizi_guard::MODEL_OFFICIAL_ID, naizi_guard::MODEL_UNCENSORED_ID],
                    }));
                }
                LoraCmd::Load(path, tx) => {
                    match self.engine.swap_lora(Some(std::path::Path::new(&path))) {
                        Ok(Some((name, r, alpha, tensors, bytes))) => {
                            let epoch = self.lora_epoch.fetch_add(1, Ordering::Relaxed) + 1;
                            let _ = tx.send(Ok(json!({
                                "status": "loaded",
                                "name": name,
                                "path": path,
                                "r": r,
                                "alpha": alpha,
                                "num_tensors": tensors,
                                "vram_kib_per_rank": (bytes as f64) / 1024.0,
                                "epoch": epoch,
                            })));
                        }
                        Ok(None) => {
                            let _ = tx.send(Err("No LoRA adapter loaded".to_string()));
                        }
                        Err(e) => {
                            let _ = tx.send(Err(format!("{:#}", e)));
                        }
                    }
                }
                LoraCmd::Unload(tx) => {
                    match self.engine.swap_lora(None) {
                        Ok(_) => {
                            let epoch = self.lora_epoch.fetch_add(1, Ordering::Relaxed) + 1;
                            let _ = tx.send(Ok(json!({"status": "unloaded", "epoch": epoch})));
                        }
                        Err(e) => {
                            let _ = tx.send(Err(format!("{:#}", e)));
                        }
                    }
                }
            }
        }
    }

    fn sweep_and_drain(&mut self) -> bool {
        self.drain_lora_cmds();
        let engram_warm_flag = &self.engram_warm_flag;
        let engine = &mut self.engine;
        let active = &mut self.active;
        let waiting = &mut self.waiting;
        let slot_cache = &mut self.slot_cache;
        let slot_cache_salt = &mut self.slot_cache_salt;
        let slot_image_sigs = &mut self.slot_image_sigs;
        let slot_cached_first_tok = &mut self.slot_cached_first_tok;
        let slot_dspark_valid = &mut self.slot_dspark_valid;
        let free_slots = &mut self.free_slots;
        let active_count = &self.active_count;
        let waiting_count = &self.waiting_count;
        let kv_pool_used_pages = &self.kv_pool_used_pages;
        let req_rx = &mut self.req_rx;
                engram_warm_flag.store(engine.is_engram_warm(), Ordering::Relaxed);

                //0. Sweep any disconnected clients immediately (0-ms KV slot reclaim, even mid-prefill!)
                let mut i = active.len();
                while i > 0 {
                    i -= 1;
                    if active[i].tx.is_closed() {
                        let dead = active.remove(i);
                        let sid = dead.slot_id as usize;
                        slot_cache[sid].clear();
                        slot_cache_salt[sid] = None;
                        slot_image_sigs[sid].clear();
                        slot_cached_first_tok[sid] = None;
                        slot_dspark_valid[sid] = false;
                        engine.reset_slot(dead.slot_id);
                        free_slots.push_back(dead.slot_id);
                    }
                }
                waiting.retain(|r| !r.tx.is_closed());
                active_count.store(active.len() as u64, Ordering::Relaxed);
                waiting_count.store(waiting.len() as u64, Ordering::Relaxed);
                kv_pool_used_pages.store(engine.kv_pool_used_pages() as u64, Ordering::Relaxed);

                // 1. Drain newly arrived requests (+ instant LoRA hot-swap polling when idle!)
                // Uses progressive NaiziThermalBackoff (200us -> 2ms -> NAIZI_IDLE_BACKOFF_MS) to keep
                // idle Grace CPU near 0% and minimize cluster idle power without adding wakeup latency.
                let woke_idle = active.is_empty() && waiting.is_empty();
                if woke_idle {
                    let mut backoff = naizi_core::NaiziThermalBackoff::from_env();
                    loop {
                        match req_rx.try_recv() {
                            Ok(req) => {
                                waiting.push_back(req);
                                break;
                            }
                            Err(tokio::sync::mpsc::error::TryRecvError::Disconnected) => return false,
                            Err(tokio::sync::mpsc::error::TryRecvError::Empty) => {
                                if let Ok(cmd) = self.lora_cmd_rx.try_recv() {
                                    backoff.reset();
                                    match cmd {
                                        LoraCmd::List(tx) => {
                                            let epoch = self.lora_epoch.load(Ordering::Relaxed);
                                            let active_info = engine.active_lora_info().map(|(name, path, r, alpha, tensors, bytes)| {
                                                json!({"name": name, "path": path, "r": r, "alpha": alpha, "num_tensors": tensors, "vram_kib_per_rank": (bytes as f64) / 1024.0})
                                            });
                                            let _ = tx.send(json!({"active": active_info, "epoch": epoch, "models": [naizi_guard::MODEL_OFFICIAL_ID, naizi_guard::MODEL_UNCENSORED_ID]}));
                                        }
                                        LoraCmd::Load(path, tx) => {
                                            match engine.swap_lora(Some(std::path::Path::new(&path))) {
                                                Ok(Some((name, r, alpha, tensors, bytes))) => {
                                                    let epoch = self.lora_epoch.fetch_add(1, Ordering::Relaxed) + 1;
                                                    let _ = tx.send(Ok(json!({"status": "loaded", "name": name, "path": path, "r": r, "alpha": alpha, "num_tensors": tensors, "vram_kib_per_rank": (bytes as f64) / 1024.0, "epoch": epoch})));
                                                }
                                                Ok(None) => { let _ = tx.send(Err("No LoRA adapter loaded".to_string())); }
                                                Err(e) => { let _ = tx.send(Err(format!("{:#}", e))); }
                                            }
                                        }
                                        LoraCmd::Unload(tx) => {
                                            match engine.swap_lora(None) {
                                                Ok(_) => {
                                                    let epoch = self.lora_epoch.fetch_add(1, Ordering::Relaxed) + 1;
                                                    let _ = tx.send(Ok(json!({"status": "unloaded", "epoch": epoch})));
                                                }
                                                Err(e) => { let _ = tx.send(Err(format!("{:#}", e))); }
                                            }
                                        }
                                    }
                                    continue;
                                }
                                backoff.sleep_once();
                            }
                        }
                    }
                }
                while let Ok(req) = req_rx.try_recv() {
                    if !req.tx.is_closed() {
                        waiting.push_back(req);
                    }
                }
                if woke_idle && waiting.len() == 1 && free_slots.len() >= 2 {
                    std::thread::sleep(std::time::Duration::from_micros(400));
                    while let Ok(req) = req_rx.try_recv() {
                        if !req.tx.is_closed() {
                            waiting.push_back(req);
                        }
                    }
                }
                let burst_quiet_ms: u64 = {
                    static QMS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
                    *QMS.get_or_init(|| {
                        std::env::var("NAIZI_BURST_DEDUP_MS")
                            .ok()
                            .and_then(|s| s.trim().parse::<u64>().ok())
                            .map(|v| v.min(12))
                            .unwrap_or(4)
                    })
                };
                if woke_idle
                    && burst_quiet_ms > 0
                    && (waiting.len() >= 2 || self.tokenizing_inflight.load(Ordering::Acquire) > 0)
                    && waiting.len() < free_slots.len()
                {
                    let burst_start = std::time::Instant::now();
                    let mut last_new = burst_start;
                    let burst_cap = std::time::Duration::from_millis((burst_quiet_ms * 3).max(12));
                    let quiet_lim = std::time::Duration::from_millis(burst_quiet_ms);
                    while waiting.len() < free_slots.len()
                        && burst_start.elapsed() < burst_cap
                        && (last_new.elapsed() < quiet_lim
                            || self.tokenizing_inflight.load(Ordering::Acquire) > 0)
                    {
                        std::thread::sleep(std::time::Duration::from_micros(250));
                        let mut got_any = false;
                        while let Ok(req) = req_rx.try_recv() {
                            if !req.tx.is_closed() {
                                waiting.push_back(req);
                                got_any = true;
                            }
                        }
                        if got_any {
                            last_new = std::time::Instant::now();
                        }
                    }
                }
        true
    }

    fn admit_waiting_requests(&mut self) {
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
        let loop_breaks = Arc::clone(&self.loop_breaks);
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
                    let Some(req) = waiting.pop_front() else { break; };
                    if req.tx.is_closed() {
                        continue;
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

                    let l23_match = if req_has_images || req.cache_salt.is_some() {
                        None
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

                    //KV Pool Oversubscription Admission Guard:
                    //Guarantees 16 x 100K distinct cold requests (1.6M > 1.1M pool) NEVER exhaust physical FP4 pages!
                    //Reclaim idle cached warm slots first; if active slots still reserve too much of the pool, defer safely to `waiting`.
                    if !active.is_empty() {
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
                        let min_uma = uma_guard_min_mib();
                        let uma_low = min_uma > 0
                            && read_uma_mem_available_mib().map(|m| m < min_uma).unwrap_or(false);
                        if uma_low || engine.kv_pool_used_pages() + active_rem_pages + new_need_pages > pool_cap {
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
                                    slot_cache[idle_sid as usize].clear();
                                    slot_cache_salt[idle_sid as usize] = None;
                                    slot_image_sigs[idle_sid as usize].clear();
                                    slot_cached_first_tok[idle_sid as usize] = None;
                                    slot_dspark_valid[idle_sid as usize] = false;
                                    engine.reset_slot(idle_sid);
                                }
                            }
                            let still_uma_low = min_uma > 0
                                && !active.is_empty()
                                && read_uma_mem_available_mib().map(|m| m < min_uma).unwrap_or(false);
                            if still_uma_low || engine.kv_pool_used_pages() + active_rem_pages + new_need_pages > pool_cap {
                                deferred.push(req);
                                continue;
                            }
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
                                    slot_cache[dst_sid as usize].clear();
                                    slot_cache_salt[dst_sid as usize] = None;
                                    slot_image_sigs[dst_sid as usize].clear();
                                    slot_cached_first_tok[dst_sid as usize] = None;
                                    slot_dspark_valid[dst_sid as usize] = false;
                                }
                                if let Some(shared_pgs) = engine.fork_slot_kv(warm_sid, dst_sid, best_hit_len) {
                                    if slot_lineage[warm_sid as usize] == 0 {
                                        *next_lineage_id = next_lineage_id.wrapping_add(1).max(1);
                                        slot_lineage[warm_sid as usize] = *next_lineage_id;
                                    }
                                    slot_lineage[dst_sid as usize] = slot_lineage[warm_sid as usize];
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
                            let Some(sid) = free_slots.remove(fi) else { continue; };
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
                            slot_cache[sid as usize].clear();
                            slot_cache_salt[sid as usize] = None;
                            slot_image_sigs[sid as usize].clear();
                            slot_cached_first_tok[sid as usize] = None;
                            slot_dspark_valid[sid as usize] = false;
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
                    let need_toks = req.prompt_tokens.len().saturating_sub(prefill_start) + req.params.max_tokens.min(4096) + 2048;
                    if engine.kv_pool_free_tokens() < need_toks {
                        for &idle_sid in free_slots.iter() {
                            if engine.kv_pool_free_tokens() >= need_toks {
                                break;
                            }
                            if !slot_cache[idle_sid as usize].is_empty() {
                                if slot_cache_salt[idle_sid as usize].is_none() && slot_image_sigs[idle_sid as usize].is_empty() {
                                    engine.kv_store_save_slot(idle_sid, &slot_cache[idle_sid as usize], slot_dspark_valid[idle_sid as usize]);
                                }
                                slot_cache[idle_sid as usize].clear();
                                slot_cache_salt[idle_sid as usize] = None;
                                slot_image_sigs[idle_sid as usize].clear();
                                slot_cached_first_tok[idle_sid as usize] = None;
                                slot_dspark_valid[idle_sid as usize] = false;
                                engine.reset_slot(idle_sid);
                            }
                        }
                    }

                    let mut encoded_spans: Vec<(usize, Vec<u16>)> = Vec::with_capacity(req.images.len());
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
                    let mut new_slot = ActiveSlot {
                        slot_id,
                        all_tokens: req.prompt_tokens,
                        prompt_len,
                        cached_tokens: prefill_start,
                        cache_salt: req.cache_salt,
                        prompt_sig,
                        shared_prefix_len: if req_has_images { None } else { req.shared_prefix_len },
                        image_spans: encoded_spans,
                        image_sigs: req_image_sigs,
                        has_images: req_has_images,
                        prefill_pos: prefill_start,
                        yoco_swa_floor: prefill_start,
                        apos: if prefill_start > 0 { (prefill_start - 1) as i32 } else { -1 },
                        root_tok: -1,
                        dspark_seeded: dspark_ok,
                        generated_ids: Vec::with_capacity(slot_params.max_tokens.min(1024)),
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
                        ngram4: std::collections::HashMap::new(),
                        ngram3: std::collections::HashMap::new(),
                        ngram_indexed_len: 0,
                        accept_ema: 2.8f32,
                        draft_width_guard: crate::sampling::NaiziDraftWidthGuard::new(5),
                        reject_hint_pos: 0,
                        reject_hint_toks: [-1; 4],
                        reject_hint_len: 0,
                        json_grammar: req.params.json_mode.map(naizi_guard::JsonGrammarState::new),
                        tx: req.tx,
                    };
                    if let Some(ftok) = exact_replay_tok {
                        let done_first = new_slot.emit_token_with_logprob(ftok, eos, max_ctx, &tokenizer, &loop_breaks, None);
                        if done_first {
                            slot_cache[slot_id as usize].clear();
                            slot_cache_salt[slot_id as usize] = None;
                            slot_image_sigs[slot_id as usize].clear();
                            slot_cached_first_tok[slot_id as usize] = None;
                            slot_dspark_valid[slot_id as usize] = false;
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
                            if !free_slots.is_empty()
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
                                    slot_cache[dst_sid as usize].clear();
                                    slot_cache_salt[dst_sid as usize] = None;
                                    slot_image_sigs[dst_sid as usize].clear();
                                    slot_cached_first_tok[dst_sid as usize] = None;
                                    slot_dspark_valid[dst_sid as usize] = false;
                                }
                                if let Some(shared_pgs) = engine.fork_slot_kv(slot_id, dst_sid, plen) {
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
                                        ngram4: std::collections::HashMap::new(),
                                        ngram3: std::collections::HashMap::new(),
                                        ngram_indexed_len: 0,
                                        accept_ema: 2.8f32,
                                        draft_width_guard: crate::sampling::NaiziDraftWidthGuard::new(5),
                                        reject_hint_pos: 0,
                                        reject_hint_toks: [-1; 4],
                                        reject_hint_len: 0,
                                        json_grammar: wreq.params.json_mode.map(naizi_guard::JsonGrammarState::new),
                                        tx: wreq.tx,
                                    });
                                    continue;
                                } else {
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

    fn run_packed_short_prefill(&mut self, packed_slots: &[usize], has_decoders: bool) -> bool {
        let pad = self.pad;
        let eos = self.eos;
        let swa = self.swa;
        let max_ctx = self.max_ctx;
        let use_dspark = self.use_dspark;
        let tokenizer = Arc::clone(&self.tokenizer);
        let loop_breaks = Arc::clone(&self.loop_breaks);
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
                                if self.engine.parallel_mode == ParallelMode::Tp4 && b_toks.len() >= 2048 && b_toks.len() <= 16384 {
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
                                if use_dspark && b_toks.len() < 2048 {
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
        let loop_breaks = Arc::clone(&self.loop_breaks);
        let thinking_forced_closes = Arc::clone(&self.thinking_forced_closes);
        let (sum_acc, n_dec) = self
            .active
            .iter()
            .filter(|x| !x.is_prefilling())
            .fold((0.0f32, 0usize), |(a, n), x| (a + 1.0 + x.accept_ema, n + 1));
        let avg_acc = if n_dec > 0 { sum_acc / (n_dec as f32) } else { 2.0 };
        let n_prefilling = self.active.iter().filter(|x| x.is_prefilling()).count();
                        let s = &mut self.active[p_idx];
                        if s.tx.is_closed() {
                            let dead = self.active.remove(p_idx);
                            let sid = dead.slot_id as usize;
                            self.slot_cache[sid].clear();
                            self.slot_cache_salt[sid] = None;
                            self.slot_image_sigs[sid].clear();
                            self.slot_cached_first_tok[sid] = None;
                            self.slot_dspark_valid[sid] = false;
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
                                self.engine.max_m.min(2048)
                            }
                        } else if s.has_images {
                            self.engine.max_m.min(8192)
                        } else if self.engine.parallel_mode == ParallelMode::Pp2 {
                            32768
                        } else {
                            self.engine.max_m
                        };
                        let yoco_cfg_keep = naizi_engine::yoco_keep_tokens();
                        let allow_prefix_align = self.engine.parallel_mode == ParallelMode::Tp4
                            && !s.has_images
                            && yoco_cfg_keep > 0
                            && s.shared_prefix_len.is_none();
                        let calc_chunk_end = |st: usize, prompt_len: usize| -> usize {
                            // Prefix-Aligned YOCO Chunking for TP4: emit the unaligned `prompt_len % 128` prefix
                            // FIRST with `yoco_keep=0` (L0..L19 only, ~15-28ms!), leaving ALL subsequent chunks
                            // 100% 128-aligned SP4 with ZERO 40-layer residual tail chunk (-100..130ms per prompt)!
                            if allow_prefix_align && st == 0 && prompt_len >= 4096 && (prompt_len & 127) != 0 {
                                return prompt_len & 127;
                            }
                            let mut en = balance_continuation_chunk_end(st, prompt_len, chunk_cap);
                            if en == prompt_len && (en - st) > 1024 {
                                //Align In-Chunk YOCO to 128 tokens (m % 128 == 0 && m_half % 64 == 0)!
                                //Guarantees M_eff == M across all Blackwell cuBLASLt NVFP4/MXFP8 linears
                                //(eliminates 34.6 GB / +110 ms wasted D2D memcpy cliff on non-128-aligned prompts!)
                                let rem = en - st;
                                if yoco_cfg_keep > 0 && rem > yoco_cfg_keep * 2 {
                                    let aligned = rem & !127;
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
                                    en = st + ((yoco_cut - st) & !127);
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
                            if cp >= 256 && start < cp && cp <= end && cp < s.prompt_len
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
                                let aligned = len_chk & !127;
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
                            let n_end = calc_chunk_end(end, s.prompt_len);
                            let next_ctx4 = if !is_final_chunk && !hit_shared_cp && !has_decoders {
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
                            let next_tokens = if !is_final_chunk && !hit_shared_cp && !has_decoders {
                                Some(&s.all_tokens[end..n_end])
                            } else {
                                None
                            };
                            let yoco_target_end = if hit_shared_cp {
                                end
                            } else if let Some(cp) = s.shared_prefix_len {
                                if cp >= 256 && start < cp && cp < s.prompt_len && !self.engine.kv_store_has_l2(&s.all_tokens[..cp]) {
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
                                first_tok = TOK_THINK_END;
                                thinking_forced_closes.fetch_add(1, Ordering::Relaxed);
                            }
                            if !s.has_images
                                && s.params.temperature <= 0.01
                                && s.params.json_mode.is_none()
                                && (s.params.repetition_penalty - 1.0).abs() <= 1e-3
                                && !forced_think
                                && s.params.lora_scale_q8 == 0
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

                        //Seed DSpark SWA-128 window from tail of prompt if DSpark enabled and request continues decoding
                        if use_dspark && !finished_on_first {
                            let seed_min = s.prompt_len.saturating_sub(swa);
                            if end > seed_min {
                                let sp = start.max(seed_min);
                                let seed_pos: Vec<i32> = (sp..end).map(|p| p as i32).collect();
                                self.engine.seed_dspark_from_last_batch(s.slot_id, sp - start, &seed_pos);
                            }
                        }

                        let mut forked_slots: Vec<ActiveSlot> = Vec::new();
                        if hit_shared_cp {
                            let leader_sid = s.slot_id;
                            if s.cache_salt.is_none() {
                                self.engine.kv_store_save_slot(leader_sid, &s.all_tokens[..end], false);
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
                                        if !self.free_slots.is_empty() {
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
                                                self.slot_cache[dst_sid as usize].clear();
                                                self.slot_cache_salt[dst_sid as usize] = None;
                                                self.slot_image_sigs[dst_sid as usize].clear();
                                                self.slot_cached_first_tok[dst_sid as usize] = None;
                                                self.slot_dspark_valid[dst_sid as usize] = false;
                                            }
                                            if let Some(shared_pgs) = self.engine.fork_slot_kv(leader_sid, dst_sid, end) {
                                                self.cow_fork_hits.fetch_add(1, Ordering::Relaxed);
                                                self.cow_pages_shared.fetch_add(shared_pgs as u64, Ordering::Relaxed);
                                                self.prefix_cache_hits.fetch_add(1, Ordering::Relaxed);
                                                self.prefix_tokens_saved.fetch_add(end as u64, Ordering::Relaxed);
                                                let prompt_len = wreq.prompt_tokens.len();
                                                let prompt_sig = SpecMem::prompt_signature(&wreq.prompt_tokens);
                                                let ds_ok = use_dspark && (prompt_len - end) >= swa;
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
                                                    ngram4: std::collections::HashMap::new(),
                                                    ngram3: std::collections::HashMap::new(),
                                                    ngram_indexed_len: 0,
                                                    accept_ema: 2.8f32,
                                                    draft_width_guard: crate::sampling::NaiziDraftWidthGuard::new(5),
                                                    reject_hint_pos: 0,
                                                    reject_hint_toks: [-1; 4],
                                                    reject_hint_len: 0,
                                                    json_grammar: wreq.params.json_mode.map(naizi_guard::JsonGrammarState::new),
                                                    tx: wreq.tx,
                                                });
                                                continue;
                                            } else {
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
                            if !finished_on_first && !s.has_images && s.params.temperature <= 0.01 && s.prompt_len >= 1024 && s.root_tok >= 0 {
                                let src_sid = s.slot_id;
                                let p_toks = s.all_tokens[..s.prompt_len].to_vec();
                                let c_salt = s.cache_salt.clone();
                                let f_tok = s.root_tok;
                                let ds_v = s.dspark_seeded;
                                self.cache_exact_prompt_checkpoint(src_sid, &p_toks, &c_salt, f_tok, ds_v);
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
                        if !has_decoders || more_short_prefills {
                            return true;
                        }
        false
    }

    fn run_prefill_phase(&mut self) -> bool {
        let has_decoders = self.active.iter().any(|s| !s.is_prefilling());
        let prefill_pick = if has_decoders {
            // Never preempt an already-started prefill; otherwise prefer short prompts (<=1024) then strict FIFO!
            self.active
                .iter()
                .enumerate()
                .filter(|(_, s)| s.is_prefilling())
                .min_by_key(|&(idx, s)| {
                    let rem = s.prompt_len.saturating_sub(s.prefill_pos);
                    let tier: u8 = if s.prefill_pos > s.cached_tokens {
                        0
                    } else if rem <= 1024 {
                        1
                    } else {
                        2
                    };
                    (tier, idx)
                })
                .map(|(idx, _)| idx)
        } else {
            self.active.iter().position(|s| s.is_prefilling())
        };
        if let Some(p_idx) = prefill_pick {
            let rem_tokens = self.active[p_idx].prompt_len.saturating_sub(self.active[p_idx].prefill_pos);
            let run_prefill_now = if !has_decoders || rem_tokens <= 512 {
                true
            } else if self.interleave_decode_budget > 0 {
                self.interleave_decode_budget -= 1;
                false
            } else {
                let (sum_acc, n_dec) = self.active.iter().filter(|x| !x.is_prefilling()).fold((0.0f32, 0usize), |(a, n), x| (a + 1.0 + x.accept_ema, n + 1));
                let avg_acc = if n_dec > 0 { sum_acc / (n_dec as f32) } else { 2.0 };
                let n_prefilling = self.active.iter().filter(|x| x.is_prefilling()).count();
                self.interleave_decode_budget = self.slice_ctrl.decode_steps_per_slice(
                    avg_acc,
                    n_prefilling,
                    self.engine.parallel_mode == ParallelMode::Tp4,
                );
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

    fn prepare_dspark_speculative_batch(&mut self, dec_indices: &[usize]) -> Option<SpeculativeBatch> {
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
                        // 0.0 ms Draft Cost! Very long Suffix Automaton hits (mlen>=16) or prompt-scoped SpecMem unlock wide-jump K<=23;
                        // medium matches (mlen=6..15) stay at the exact M=16 Pareto sweet spot (K<=15)!
                        for bi in 0..b {
                            let (ref lk, is4, is_same_sm, mlen) = lk_drafts[bi];
                            let mut lk_cap = if b == 1 {
                                if is_same_sm || mlen >= 16 {
                                    lk.len().min(wide_k)
                                } else if mlen >= 6 {
                                    lk.len().min(15usize.min(wide_k))
                                } else if is4 {
                                    lk.len().min(10)
                                } else {
                                    lk.len().min(4)
                                }
                            } else if is4 {
                                lk.len().min(max_lk)
                            } else {
                                lk.len().min(4)
                            };
                            // Never speculate past max_tokens (prevents wasted verify rows and preserves warm L1 KV cache!)
                            let rem_tok_budget = self.active[dec_indices[bi]]
                                .params
                                .max_tokens
                                .saturating_sub(self.active[dec_indices[bi]].generated_ids.len() + 1);
                            lk_cap = lk_cap.min(rem_tok_budget);
                            // Bucket wide B=1 jumps (>15) onto 4-row CUDA Graph boundaries (M=20/24/28/32 -> K=19/23/27/31)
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
                        // For B >= 8 Swarm lockstep, bucket total_m_ver cleanly to a multiple of 8 to avoid odd CUDA Graph thrash!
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
                    } else if tree_dspark_on
                        && b == 1
                        && k_spec == 5
                        && matches!(self.engine.parallel_mode, naizi_engine::ParallelMode::Tp2 | naizi_engine::ParallelMode::Tp4)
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
                        } else if ema0 < 2.1f32 {
                            5
                        } else if chain2_on && ema0 >= 4.2f32 {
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
                            } else if mlen >= 6 {
                                15usize.min(wide_k)
                            } else {
                                10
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
                            for &cf in &slot_confs[0] {
                                surv *= map_c(cf);
                            }
                            let last_tok = *slot_drafts[0].last().unwrap_or(&-1);
                            let c2_thresh = if self.active[idx0].params.temperature <= 0.01 {
                                if self.active[idx0].accept_ema >= 2.8f32 { 0.22f32 } else { 0.30f32 }
                            } else if self.active[idx0].params.temperature <= 0.35 {
                                0.58f32
                            } else {
                                0.72f32
                            };
                            if chain2_on && k_tree == 5 && last_tok != eos && last_tok != TOK_EOT && surv >= c2_thresh {
                                let c2_items = vec![(
                                    self.active[idx0].slot_id,
                                    last_tok,
                                    self.active[idx0].apos,
                                    self.active[idx0].apos + 5,
                                )];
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
                                let (r2_drafts, r2_confs, r2_top32, _) = try_step!(self, None, self.engine.draft_dspark_batch_chain2(&c2_items, &[sp2]), "dspark_chain2");
                                t_draft_est_ms += 2.85f32;
                                slot_drafts[0].extend_from_slice(&r2_drafts[0..5]);
                                for &cf in &r2_confs[0..5] {
                                    slot_confs[0].push((cf * 0.96f32).clamp(0.0, 1.0));
                                }
                                if !r2_top32.is_empty() {
                                    for j in 0..5 {
                                        slot_draft_q[0].push(extract_q_slice(&r2_top32, j));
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
                        // Single-pass K=6..7 horizon on B=2..8 (stays inside Tier-1 MoE M<=144!) and K=3..5 on B=9..32!
                        if b >= 2 {
                            static BATCH_MAX_K: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
                            let batch_max_k = *BATCH_MAX_K.get_or_init(|| {
                                std::env::var("NAIZI_DSPARK_BATCH_MAX_K")
                                    .ok()
                                    .and_then(|v| v.parse::<usize>().ok())
                                    .unwrap_or(7)
                                    .clamp(5, 8)
                            });
                            let mean_ema: f32 = dec_indices.iter().map(|&idx| self.active[idx].accept_ema).sum::<f32>() / (b as f32);
                            let max_ema: f32 = dec_indices.iter().map(|&idx| self.active[idx].accept_ema).fold(0.0f32, f32::max);
                            // Size 3L D-Spark draft horizon using blend of mean + max EMA so heterogeneous Code+Prose batches
                            // feed full candidates into the Waterfill allocator, which trims weak slots before 40L verify!
                            let draft_ema = 0.55f32 * mean_ema + 0.45f32 * max_ema;
                            if b <= 4 {
                                k_draft = if draft_ema >= 3.0f32 {
                                    6usize.min(batch_max_k)
                                } else if draft_ema >= 1.9f32 {
                                    5usize
                                } else {
                                    4usize
                                };
                            } else if b <= 8 {
                                // Blackwell TC dec16_kw2_e4m3 MoE (M=24: 40ms, M=40: 51ms) -> unlock K=3..5 on C8!
                                k_draft = if draft_ema >= 2.4f32 {
                                    5usize
                                } else if draft_ema >= 1.6f32 {
                                    4usize
                                } else {
                                    3usize
                                };
                            } else if b <= 16 {
                                let cap_k = if draft_ema < 1.45f32 { 3usize } else if draft_ema < 2.2f32 { 4usize } else { 5usize };
                                k_draft = k_draft.min(cap_k);
                            } else {
                                // B=17..32 (TP4 C=32): full K=5 on greedy Swarm from step 0; K=2 on Prose, K=3..5 on Code!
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
                        let (r1_drafts, r1_confs, r1_top32, d_ms_raw) = try_step!(self, None, self.engine.draft_dspark_batch_k_sampled(&draft_items, k_draft, &sp_vec), "dspark_batch_k");
                        let b_slot = b.min(32);
                        let d_ms = d_ms_raw as f32;
                        if d_ms < 50.0f32 {
                            self.draft_ms_ema[b_slot] = 0.78f32 * self.draft_ms_ema[b_slot] + 0.22f32 * d_ms;
                        }
                        t_draft_est_ms = self.draft_ms_ema[b_slot];

                        let mut want_chain2 = false;
                        for (bi, &idx) in dec_indices.iter().enumerate() {
                            let (ref lk, is4, is_same_sm, _) = lk_drafts[bi];
                            let d1 = &r1_drafts[bi * k_draft..(bi + 1) * k_draft];
                            let c1 = &r1_confs[bi * k_draft..(bi + 1) * k_draft];
                            let lk_agrees = is4 && lk.len() >= 3 && (is_same_sm || (!d1.is_empty() && lk[0] == d1[0]));
                            if lookup_on && lk_agrees {
                                slot_drafts[bi] = lk.clone();
                                slot_confs[bi] = vec![0.94f32; lk.len()];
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
                                    let mut surv = 1.0f32;
                                    for &cf in c1 {
                                        surv *= (cf.clamp(0.0, 1.0) * calib).min(0.995f32);
                                    }
                                    let last_tok = d1[k_draft - 1];
                                    if last_tok != eos && last_tok != TOK_EOT && surv >= 0.48f32 {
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
                    }

                    // 4a1b. NaiZi v1.3.0 Hybrid Speculation:
                    //   (1) Rejection-Posterior Feedback (`NAIZI_REJECT_FEEDBACK`): zero-cost Bayesian boost from last miss.
                    //   (2) Post-Draft Suffix Tail Extension (`NAIZI_SUFFIX_TAIL_EXT`): zero-cost +4 SAM continuation after D-Spark!
                    static REJECT_FB_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                    let reject_fb_on = *REJECT_FB_ON.get_or_init(|| {
                        std::env::var("NAIZI_REJECT_FEEDBACK").map(|v| v != "0").unwrap_or(true)
                    });
                    static TAIL_EXT_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                    let tail_ext_on = *TAIL_EXT_ON.get_or_init(|| {
                        std::env::var("NAIZI_SUFFIX_TAIL_EXT").map(|v| v != "0").unwrap_or(true)
                    });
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
                    if tail_ext_on && lookup_on && b <= 2 && all_greedy {
                        for bi in 0..b {
                            let allow_ext = !is_lookup_slot[bi]
                                && slot_drafts[bi].len() >= 3
                                && slot_drafts[bi].len() <= 8
                                && (bi > 0 || (!tree_has_b && !tree_has_c && !tree_has_d));
                            if allow_ext {
                                let (ext, mlen) = self.active[dec_indices[bi]].lookup_post_draft_tail(&slot_drafts[bi], 4, eos);
                                if mlen >= 4 && !ext.is_empty() {
                                    let p_ext = if mlen >= 8 { 0.92f32 } else { 0.86f32 };
                                    for &t in &ext {
                                        slot_drafts[bi].push(t);
                                        slot_confs[bi].push(p_ext);
                                    }
                                }
                            }
                        }
                    }

                    // 4a2. Online Confidence Calibration + Marginal-Gain Waterfill AdaptiveDraftHorizon (+ 2-Level Tree A/B/C/D for B==1!)
                    let max_k_per_slot: Vec<usize> = (0..b)
                        .map(|bi| {
                            let s = &self.active[dec_indices[bi]];
                            let rem_budget = s.params.max_tokens.saturating_sub(s.generated_ids.len() + 1);
                            let base_cap = if b == 1 {
                                if is_lookup_slot[0] { wide_k } else { 10usize }
                            } else if is_lookup_slot[bi] {
                                if b <= 4 { 12usize.min(wide_k) } else if b <= 8 { 10usize.min(wide_k) } else { 6usize }
                            } else if b <= 4 {
                                6usize
                            } else {
                                5usize
                            };
                            base_cap.min(rem_budget)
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
                            let fixed_post_ms = if b == 1 { 1.15f32 } else { 0.85f32 };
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
                                tree_has_b: tree_has_b && max_k_per_slot[0] >= 2,
                                tree_b_toks,
                                tree_b_confs,
                                tree_has_c: tree_has_c && max_k_per_slot[0] >= 3,
                                tree_c_confs,
                                tree_has_d: tree_has_d && max_k_per_slot[0] >= 1,
                                tree_d_conf,
                                eos,
                            };
                            let (best_ka, best_kb, best_kc, best_kd, best_gain) = select_b1_tree_horizon(&inp, step_cost_ms);
                            k_use_vec[0] = best_ka;
                            k_b_use = best_kb;
                            k_c_use = best_kc;
                            k_d_use = best_kd;
                            pred_gain_vec[0] = best_gain;
                        } else {
                            let calibs: Vec<f32> = dec_indices.iter().map(|&idx| self.active[idx].conf_calib).collect();
                            let (wf_k, wf_gain) = compute_waterfill_k_budget(
                                &slot_confs,
                                &max_k_per_slot,
                                &calibs,
                                &is_lookup_slot,
                                all_greedy,
                                dspark_conf_pow(),
                                192,
                                step_cost_ms,
                            );
                            k_use_vec = wf_k;
                            pred_gain_vec = wf_gain;
                        }
                    }

                    //4b & 4c. Snapshot main-model SWA-128 ring + build variable-length verify batch (100% CUDA Graph!)
                    let (total_m_ver, v_slots, v_toks, v_pos, v_ctx4, v_lora_rows, v_offs, tree_mask_16, tree_bidx_16) =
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
        })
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
                .unwrap_or(5)
        });
        let b = dec_indices.len();
        let mut lk_drafts: Vec<(Vec<i32>, bool, bool, usize)> = Vec::with_capacity(b);
        let mut sm_hint_b0: Option<Vec<i32>> = None;
        let mut all_lookup_hit = lookup_on;
        for (bi, &idx) in dec_indices.iter().enumerate() {
            if lookup_on {
                let (mut lk, mut is4, mut mlen) = self.active[idx].lookup_draft(max_lk, eos);
                let mut is_same_prompt_sm = false;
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
    ) -> (usize, Vec<i32>, Vec<i32>, Vec<i32>, Vec<[i32; 4]>, Vec<u8>, Vec<usize>, [u32; 16], [i32; 16]) {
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
        self.engine.snapshot_kv_batch(snap_items);

        let total_m_ver: usize = k_use_vec.iter().map(|&ku| ku + 1).sum::<usize>() + k_b_use + k_c_use + k_d_use;
        let mut v_slots = Vec::with_capacity(total_m_ver);
        let mut v_toks = Vec::with_capacity(total_m_ver);
        let mut v_pos = Vec::with_capacity(total_m_ver);
        let mut v_ctx4 = Vec::with_capacity(total_m_ver);
        let mut v_lora_rows = Vec::with_capacity(total_m_ver);
        let mut v_offs = Vec::with_capacity(b);
        let mut tree_mask_16 = [0xFFFFFFFFu32; 16];
        let mut tree_bidx_16 = [-1i32; 16];

        for (bi, &idx) in dec_indices.iter().enumerate() {
            v_offs.push(v_slots.len());
            let m_ver_i = k_use_vec[bi] + 1;
            let s = &self.active[idx];
            let base_pos = s.apos + 1;
            let d_slice = &slot_drafts[bi];
            let mut s_vtoks = [0i32; 32];
            s_vtoks[0] = s.root_tok;
            for j in 0..k_use_vec[bi] {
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
                self.append_tree_spec_branches(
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
            }
            let lq = self.active[idx].params.lora_scale_q8;
            let target_rows = v_slots.len();
            while v_lora_rows.len() < target_rows {
                v_lora_rows.push(lq);
            }
        }
        (total_m_ver, v_slots, v_toks, v_pos, v_ctx4, v_lora_rows, v_offs, tree_mask_16, tree_bidx_16)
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
    ) {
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
        self.engine.set_tree_spec(
            true,
            slot_id,
            base_pos + 1,
            k_a_use,
            (k_b_use + k_c_use + k_d_use) as i32,
            tree_mask_16,
            tree_bidx_16,
        );
    }

    fn verify_and_commit_speculative(&mut self, dec_indices: &[usize], batch: SpeculativeBatch) {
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
        } = batch;
        let b = dec_indices.len();
        let eos = self.eos;
        let max_ctx = self.max_ctx;
        let trace_dec = self.trace_dec;
        let adaptive_on = self.adaptive_on;
        let tokenizer = Arc::clone(&self.tokenizer);
        let loop_breaks = Arc::clone(&self.loop_breaks);
        let thinking_forced_closes = Arc::clone(&self.thinking_forced_closes);
        let tree_active = k_b_use > 0 || k_c_use > 0 || k_d_use > 0;
        let use_emc = !all_greedy && DsparkSampleParams::emc_enabled_for(b);

                    //4d. ONE 40-layer Main Model Verify CUDA Graph (Greedy Argmax or Exact Top-64 for EMC / Gumbel-Max!)
                    try_step!(self, (), self.engine.set_lora_rows(&v_lora_rows), "spec_verify_lora");
                    let (target_toks, all_top64_opt, ver_ms): (Vec<i32>, Option<Vec<Vec<(i32, f32)>>>, f64) = if all_greedy {
                        let (toks, _, vms) = try_step!(self, (), self.engine.forward_all_rows_argmax(
                            &v_slots,
                            &v_toks,
                            &v_pos,
                            &v_ctx4,
                        ), "dspark_verify_argmax");
                        (toks, None, vms)
                    } else if use_emc {
                        let (all_top64, _, vms) = try_step!(self, (), self.engine.forward_all_rows_top64(
                            &v_slots,
                            &v_toks,
                            &v_pos,
                            &v_ctx4,
                        ), "dspark_verify_top64");
                        (Vec::new(), Some(all_top64), vms)
                    } else {
                        let (all_top64, _, vms) = try_step!(self, (), self.engine.forward_all_rows_top64(
                            &v_slots,
                            &v_toks,
                            &v_pos,
                            &v_ctx4,
                        ), "dspark_verify_top64");
                        // Exact Coupled Gumbel-Max target sampling per row (100% unbiased target distribution p_T!)
                        let mut sampled = vec![0i32; total_m_ver];
                        for (bi, &idx) in dec_indices.iter().enumerate() {
                            let s = &mut self.active[idx];
                            let v_off = v_offs[bi];
                            let m_ver_i = k_use_vec[bi] + 1;
                            let base_pos = s.apos + 1;
                            for j in 0..m_ver_i {
                                sampled[v_off + j] = s.sample_from_top64(&all_top64[v_off + j], (base_pos + 1 + j as i32) as usize);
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
                        (sampled, None, vms)
                    };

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
                                "[DEC-TRACE step={} B={} M={} k_use={:?} kb={} kc={} kd={}] ver_ms={:.2} ema={:.2} draft_est={:.2} lk={} wins=(b={},c={},d={})/{}",
                                self.trace_step_cnt, b, total_m_ver, &k_use_vec, k_b_use, k_c_use, k_d_use, ver_ms,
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
                        if all_top64_opt.is_none() && won_branch == 0 && k_match < k_use_i {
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

                    // Fused 1-RPC post-speculative commit (rollback + optional Branch B/C/D commit + DSpark seed!)
                    // MUST run BEFORE set_tree_spec(false), which clears g_d_tree->b_cpos / even_pos to -1!
                    self.engine.post_spec_commit(&rb_items, alt_commit, &seed_sids, &seed_poss, &seed_rows);
                    if tree_active {
                        self.engine.set_tree_spec(false, 0, 0, 0, 0, &tree_mask_16, &tree_bidx_16);
                    }

                    // Record EXACT observed speculative throughput (tok/ms) per (temp-bucket, concurrency-tier) for Dinkelbach Auto-Bypass!
                    if b >= 2 && b <= 32 && !all_lookup_hit && ver_ms > 1.0 && ver_ms < 250.0 {
                        let mean_temp: f32 = dec_indices.iter().map(|&idx| self.active[idx].params.temperature).sum::<f32>() / (b as f32);
                        let mode_i = if all_greedy { 2usize } else if mean_temp < 0.45f32 { 1usize } else { 0usize };
                        let b_tier = if b <= 3 { 2 } else if b <= 7 { 4 } else if b <= 15 { 8 } else if b <= 23 { 16 } else { 32 };
                        let tot_emit: usize = per_slot_res.iter().map(|&(km, _, _, _)| 1 + km).sum();
                        let step_ms = t_draft_est_ms + (ver_ms as f32) + 0.55f32;
                        let obs_tps = (tot_emit as f32) / step_ms.max(1.0f32);
                        for &slot_b in &[b, b_tier] {
                            let n = self.spec_samples[mode_i][slot_b];
                            if n == 0 {
                                self.spec_tps_ema[mode_i][slot_b] = obs_tps;
                            } else {
                                let alpha = if n <= 4 { 0.45f32 } else { 0.35f32 };
                                self.spec_tps_ema[mode_i][slot_b] = (1.0f32 - alpha) * self.spec_tps_ema[mode_i][slot_b] + alpha * obs_tps;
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
                            self.slot_cache[sid].clear();
                            self.slot_cache_salt[sid] = None;
                            self.slot_image_sigs[sid].clear();
                            self.slot_cached_first_tok[sid] = None;
                            self.slot_dspark_valid[sid] = false;
                            self.engine.reset_slot(finished.slot_id);
                        }
                        self.free_slots.push_back(finished.slot_id);
                    }
    }

    fn run_standard_decode_step(&mut self, dec_indices: &[usize]) {
        let pad = self.pad;
        let eos = self.eos;
        let img_tok = self.img_tok;
        let max_ctx = self.max_ctx;
        let use_dspark = self.use_dspark;
        let tokenizer = Arc::clone(&self.tokenizer);
        let loop_breaks = Arc::clone(&self.loop_breaks);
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
                // switch between direct M=B continuous batching (Prose) and DSpark speculative (Code/B=1).
                if use_dspark {
                    let mut seed_sids = Vec::with_capacity(b);
                    let mut seed_poss = Vec::with_capacity(b);
                    let mut seed_rows = Vec::with_capacity(b);
                    for (bi, &idx) in dec_indices.iter().enumerate() {
                        if self.active[idx].dspark_seeded {
                            seed_sids.push(slot_ids[bi]);
                            seed_poss.push(positions[bi]);
                            seed_rows.push(bi as i32);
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
                        self.slot_cache[sid].clear();
                        self.slot_cache_salt[sid] = None;
                        self.slot_image_sigs[sid].clear();
                        self.slot_cached_first_tok[sid] = None;
                        self.slot_dspark_valid[sid] = false;
                        self.engine.reset_slot(finished.slot_id);
                    }
                    self.free_slots.push_back(finished.slot_id);
                }
    }

    fn run_forever(mut self) {
        loop {
            if !self.sweep_and_drain() {
                break;
            }
            self.admit_waiting_requests();
            if self.active.is_empty() {
                continue;
            }
            if self.run_prefill_phase() {
                continue;
            }
            let dec_indices: Vec<usize> = self
                .active
                .iter()
                .enumerate()
                .filter_map(|(idx, s)| if !s.is_prefilling() && !s.tx.is_closed() { Some(idx) } else { None })
                .collect();
            if dec_indices.is_empty() {
                continue;
            }
            let max_dspark_b = if self.engine.parallel_mode == ParallelMode::Tp4 { 32 } else { 16 };
            if self.use_dspark
                && dec_indices.len() <= max_dspark_b
                && dec_indices.iter().all(|&idx| {
                    let s = &self.active[idx];
                    s.dspark_seeded
                        && !s.params.logprobs
                        && s.params.max_tokens > 8
                        && (s.params.repetition_penalty - 1.0).abs() <= 1e-3
                        && s.json_grammar.is_none()
                })
            {
                // Exact Observed-Throughput Dinkelbach Auto-Bypass for B>=2 Sparse-MoE Continuous Batching:
                // Compares REAL measured direct M=B throughput `b / ver_ms_ema[b]` against REAL measured
                // speculative throughput `spec_tps_ema[b]` = `(b + sum(k_match)) / (d_ms + ver_ms + 0.55)`.
                // Automatically bypasses DSpark + snapshot/rollback on low-acceptance Prose (+50..70% C=8/16!)
                // while periodically probing (every 48 steps) to re-enable DSpark immediately on Code/Copy.
                let b = dec_indices.len();
                let mut bypass_spec = false;
                if self.dinkelbach_bypass_on && b >= 2 && b <= max_dspark_b {
                    let all_greedy_b = dec_indices.iter().all(|&idx| self.active[idx].params.temperature <= 0.01);
                    let mean_temp: f32 = dec_indices.iter().map(|&idx| self.active[idx].params.temperature).sum::<f32>() / (b as f32);
                    let mode_i = if all_greedy_b { 2usize } else if mean_temp < 0.45f32 { 1usize } else { 0usize };
                    self.bypass_step_cnt = self.bypass_step_cnt.wrapping_add(1);
                    let is_probe = (self.bypass_step_cnt % 48) == 0;
                    let b_tier = if b <= 3 { 2 } else if b <= 7 { 4 } else if b <= 15 { 8 } else if b <= 23 { 16 } else { 32 };
                    // Never bypass when ANY slot has a 4-gram Suffix/SpecMem hit (0-ms free draft!)
                    let has_free_lk = self.lookup_on && {
                        let mut found = false;
                        for &idx in &dec_indices {
                            let (lk_hit, tail4_opt) = {
                                let sl = &mut self.active[idx];
                                let (lk0, is4_0, _) = sl.lookup_draft(4, self.eos);
                                if is4_0 && lk0.len() >= 3 {
                                    (true, None)
                                } else if sl.all_tokens.len() >= 4 {
                                    let nt = sl.all_tokens.len();
                                    (false, Some([sl.all_tokens[nt - 4], sl.all_tokens[nt - 3], sl.all_tokens[nt - 2], sl.all_tokens[nt - 1]]))
                                } else {
                                    (false, None)
                                }
                            };
                            if lk_hit {
                                found = true;
                                break;
                            } else if let (true, Some(tail4)) = (self.spec_mem.is_enabled(), tail4_opt) {
                                let (sm_lk, _, sm_ord) = self.spec_mem.lookup_tiered(tail4, 4, self.eos);
                                if sm_ord == 4 && sm_lk.len() >= 3 {
                                    found = true;
                                    break;
                                }
                            }
                        }
                        found
                    };
                    let stat_b = if self.spec_samples[mode_i][b] >= 3 { b } else { b_tier };
                    let ns_b = if self.nospec_samples[b] >= 1 { b } else { b_tier };
                    if !has_free_lk && self.spec_samples[mode_i][stat_b] >= 3 && !is_probe {
                        let t_nospec = self.nospec_ms_ema[ns_b].max(16.0f32);
                        let u_nospec = (b as f32) / t_nospec;
                        if u_nospec >= self.spec_tps_ema[mode_i][stat_b] * 1.02f32 {
                            bypass_spec = true;
                        }
                    }
                }
                if !bypass_spec {
                    if let Some(batch) = self.prepare_dspark_speculative_batch(&dec_indices) {
                        self.verify_and_commit_speculative(&dec_indices, batch);
                    }
                    continue;
                }
            }
            self.run_standard_decode_step(&dec_indices);
        }
    }
}

pub(crate) fn spawn_scheduler_thread(
    engine: NaiZiEngine,
    req_rx: mpsc::UnboundedReceiver<PendingRequest>,
    lora_cmd_rx: mpsc::UnboundedReceiver<LoraCmd>,
    lora_epoch: Arc<AtomicU64>,
    engram_warm_flag: Arc<AtomicBool>,
    active_count: Arc<AtomicU64>,
    waiting_count: Arc<AtomicU64>,
    thinking_forced_closes: Arc<AtomicU64>,
    loop_breaks: Arc<AtomicU64>,
    prefix_cache_hits: Arc<AtomicU64>,
    prefix_tokens_saved: Arc<AtomicU64>,
    cow_fork_hits: Arc<AtomicU64>,
    cow_pages_shared: Arc<AtomicU64>,
    kv_pool_used_pages: Arc<AtomicU64>,
    generation_tokens_total: Arc<AtomicU64>,
    tokenizing_inflight: Arc<AtomicUsize>,
    max_ctx: usize,
    enable_dspark: bool,
) {
    let max_slots = engine.max_slots;
    let pad = engine.cfg.pad_token_id;
    let eos = engine.cfg.eos_token_id;
    let img_tok = engine.cfg.image_token_id;
    let swa = engine.cfg.text_config.sliding_window;
    let k_spec = engine.cfg.text_config.dspark_block_size;
    let watchdog = Arc::clone(&engine.watchdog);
    let use_dspark = enable_dspark && engine.has_dspark;
    let tokenizer = Arc::new(engine.tokenizer.clone());
    let sched = SchedulerLoop {
        engine,
        req_rx,
        lora_cmd_rx,
        lora_epoch,
        engram_warm_flag,
        active_count,
        waiting_count,
        thinking_forced_closes,
        loop_breaks,
        prefix_cache_hits,
        prefix_tokens_saved,
        cow_fork_hits,
        cow_pages_shared,
        kv_pool_used_pages,
        generation_tokens_total,
        tokenizing_inflight,
        max_ctx,
        pad,
        eos,
        img_tok,
        swa,
        k_spec,
        watchdog,
        use_dspark,
        tokenizer,
        free_slots: (0..max_slots as i32).collect(),
        slot_cache: vec![Vec::new(); max_slots],
        slot_cache_salt: vec![None; max_slots],
        slot_image_sigs: vec![Vec::new(); max_slots],
        slot_cached_first_tok: vec![None; max_slots],
        slot_dspark_valid: vec![false; max_slots],
        slot_lineage: vec![0u64; max_slots],
        next_lineage_id: 1,
        waiting: VecDeque::new(),
        active: Vec::with_capacity(max_slots),
        ver_ms_ema: std::array::from_fn(|q| {
            // Calibrated to 4x DGX Spark GB10 (sm_121a) fused MXFP8 + coalesced NVFP4 MoE silicon timings
            if q <= 1 {
                19.5f32
            } else if q <= 8 {
                19.5f32 + 2.05f32 * ((q - 1) as f32)
            } else if q <= 16 {
                33.85f32 + 1.65f32 * ((q - 8) as f32)
            } else if q <= 48 {
                47.05f32 + 1.18f32 * ((q - 16) as f32)
            } else if q <= 192 {
                84.81f32 + 0.72f32 * ((q - 48) as f32)
            } else {
                188.49f32 + 0.55f32 * ((q - 192) as f32)
            }
        }),
        ver_ms_ema_greedy: std::array::from_fn(|q| {
            if q <= 1 {
                19.5f32
            } else if q <= 8 {
                19.5f32 + 2.05f32 * ((q - 1) as f32)
            } else if q <= 16 {
                33.85f32 + 1.65f32 * ((q - 8) as f32)
            } else if q <= 48 {
                47.05f32 + 1.18f32 * ((q - 16) as f32)
            } else {
                84.81f32 + 0.72f32 * ((q - 48) as f32)
            }
        }),
        ver_ms_ema_b1: std::array::from_fn(|q| {
            // Calibrated to 4x DGX Spark GB10 (sm_121a) single-stream silicon timings (M=1..32 wide-jump)
            if q <= 2 {
                21.5f32
            } else if q <= 16 {
                21.5f32 + 2.05f32 * ((q - 2) as f32)
            } else {
                50.2f32 + 1.25f32 * ((q - 16) as f32)
            }
        }),
        nospec_ms_ema: std::array::from_fn(|b| {
            if b <= 1 {
                18.0f32
            } else if b <= 8 {
                18.0f32 + 1.50f32 * ((b - 1) as f32)
            } else {
                28.5f32 + 0.35f32 * ((b - 8) as f32)
            }
        }),
        nospec_samples: [0u32; 33],
        draft_ms_ema: std::array::from_fn(|b| 2.8f32 + 0.25f32 * (b as f32)),
        spec_tps_ema: [[0.0f32; 33]; 3],
        spec_samples: [[0u32; 33]; 3],
        trace_dec: std::env::var("NAIZI_TRACE_DEC").map(|v| v == "1").unwrap_or(false),
        trace_step_cnt: 0,
        adaptive_on: std::env::var("NAIZI_DSPARK_ADAPTIVE").map(|v| v != "0").unwrap_or(true),
        lookup_on: std::env::var("NAIZI_LOOKUP").map(|v| v != "0").unwrap_or(true),
        chain2_on: std::env::var("NAIZI_CHAIN2").map(|v| v != "0").unwrap_or(true),
        narrow_dspark_on: std::env::var("NAIZI_NARROW_DSPARK").map(|v| v == "1").unwrap_or(false),
        tree_dspark_on: std::env::var("NAIZI_TREE_DSPARK").map(|v| v != "0").unwrap_or(true),
        tree_b_wins_cnt: 0,
        tree_c_wins_cnt: 0,
        tree_d_wins_cnt: 0,
        tree_steps_cnt: 0,
        spec_mem: SpecMem::new(std::env::var("NAIZI_SPEC_MEM").map(|v| v != "0").unwrap_or(true)),
        dinkelbach_bypass_on: std::env::var("NAIZI_DINKELBACH_BYPASS").map(|v| v == "1").unwrap_or(false),
        bypass_step_cnt: 0,
        interleave_decode_budget: 0,
        slice_ctrl: crate::pacer::NaiziSliceController::from_env(),
    };
    if let Err(e) = std::thread::Builder::new()
        .name("naizi-scheduler".to_string())
        .spawn(move || sched.run_forever())
    {
        eprintln!("[NaiZi Scheduler] FATAL: failed spawning scheduler thread: {}", e);
    }
}

/// Dual-pool Big-Slot Admission Guard (`NAIZI_BIG_SLOTS`, `NAIZI_BIG_CTX_TOKENS`).
/// Caps concurrent giant-context requests (`>= 64K..1M` tokens) to prevent simultaneous 1M
/// prompts from exhausting KV/UMA pools, while reserving 1 slot whenever a big request is queued
/// so high-concurrency short bursts never starve long-context workloads.
#[derive(Debug, Clone, Copy)]
pub(crate) struct NaiziBigSlotGuard {
    pub(crate) max_big_slots: usize,
    pub(crate) big_ctx_threshold: usize,
}

impl NaiziBigSlotGuard {
    pub(crate) fn from_env() -> Self {
        static CFG: std::sync::OnceLock<NaiziBigSlotGuard> = std::sync::OnceLock::new();
        *CFG.get_or_init(|| {
            let max_big_slots = std::env::var("NAIZI_BIG_SLOTS")
                .ok()
                .and_then(|s| s.trim().parse::<usize>().ok())
                .unwrap_or(1);
            let big_ctx_threshold = std::env::var("NAIZI_BIG_CTX_TOKENS")
                .ok()
                .and_then(|s| s.trim().parse::<usize>().ok())
                .map(|v| v.max(4096))
                .unwrap_or(65_536);
            Self { max_big_slots, big_ctx_threshold }
        })
    }

    #[inline]
    pub(crate) fn is_big_context(&self, prompt_tokens: usize) -> bool {
        self.max_big_slots > 0 && prompt_tokens >= self.big_ctx_threshold
    }

    #[inline]
    pub(crate) fn can_admit(
        &self,
        prompt_tokens: usize,
        active_big: usize,
        free_slots: usize,
        has_waiting_big: bool,
    ) -> bool {
        if self.max_big_slots == 0 {
            return true;
        }
        if self.is_big_context(prompt_tokens) {
            active_big < self.max_big_slots
        } else {
            // If a big request is waiting and has room under `max_big_slots`, reserve the last slot for it.
            !(has_waiting_big && active_big < self.max_big_slots && free_slots <= 1)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn waterfill_allocates_wider_budget_to_high_conf_and_lookup_slots() {
        // Mixed C4 batch: slot 0 = high-conf lookup (12 toks), slot 1 = strong code (6 toks),
        // slot 2 & 3 = uncertain prose (6 toks with low conf).
        let slot_confs = vec![
            vec![0.96; 12],
            vec![0.92, 0.90, 0.88, 0.85, 0.80, 0.72],
            vec![0.35, 0.30, 0.25, 0.20, 0.15, 0.10],
            vec![0.30, 0.25, 0.20, 0.15, 0.10, 0.10],
        ];
        let max_k = vec![12, 6, 6, 6];
        let calibs = vec![1.0, 1.0, 1.0, 1.0];
        let is_lookup = vec![true, false, false, false];
        let step_cost = |q: usize| -> f32 { 22.0 + 1.45 * (q as f32) };

        let (k_use, pred_gain) = compute_waterfill_k_budget(
            &slot_confs,
            &max_k,
            &calibs,
            &is_lookup,
            true,
            0.55,
            192,
            step_cost,
        );
        assert!(k_use[0] > k_use[2], "Lookup slot should receive more drafts than low-conf prose: {:?}", k_use);
        assert!(k_use[1] > k_use[3], "Code slot should receive more drafts than low-conf prose: {:?}", k_use);
        assert!(k_use[0] >= 8, "Lookup slot in C4 should unlock >6 drafts via Waterfill: {:?}", k_use);
        let total_m: usize = k_use.iter().map(|&k| k + 1).sum();
        assert!(
            total_m <= 16 || (total_m <= 32 && (total_m & 3) == 0) || (total_m <= 64 && (total_m & 7) == 0),
            "Total M={} must stay CUDA-Graph aligned",
            total_m
        );
        assert!(pred_gain[0] > pred_gain[2]);
    }

    #[test]
    fn mm_prefix_compatible_isolates_different_images_and_allows_multiturn() {
        let img_a = (10usize, 266usize, 0xAAAA_u128);
        let img_b = (400usize, 656usize, 0xBBBB_u128);
        let img_c = (10usize, 266usize, 0xCCCC_u128);

        // Turn 2 with same Image A
        assert!(mm_prefix_compatible(&[img_a], &[img_a], 350));
        // Turn 3 with Image A + new Image B after cached prefix 350
        assert!(mm_prefix_compatible(&[img_a], &[img_a, img_b], 350));
        // Different Image C at same token range -> strictly rejected
        assert!(!mm_prefix_compatible(&[img_a], &[img_c], 350));
        // Partial split inside Image A -> strictly rejected
        assert!(!mm_prefix_compatible(&[img_a], &[img_a], 100));
        // Text-only vs multimodal -> strictly rejected
        assert!(!mm_prefix_compatible(&[img_a], &[], 350));
        assert!(!mm_prefix_compatible(&[], &[img_a], 350));
    }

    #[test]
    fn balanced_continuation_chunk_avoids_tiny_tail() {
        // 16384 + 256 remaining -> splits into two aligned >=1024 fast chunks
        let en = balance_continuation_chunk_end(0, 16640, 16384);
        assert!(en >= 1024 && en <= 16384);
        assert_eq!(en & 127, 0);
        assert!(16640 - en >= 1024);

        // Exact fit or big tail stays at chunk_cap
        assert_eq!(balance_continuation_chunk_end(0, 16384, 16384), 16384);
        assert_eq!(balance_continuation_chunk_end(0, 20000, 16384), 16384);
    }

    #[test]
    fn dual_conf_prefix_cutoff_prunes_prose_tail_and_preserves_high_conf_code() {
        // High-confidence code prefix (all >= 0.75) is NEVER cut
        assert_eq!(naizi_dual_conf_prefix_limit(&[0.95, 0.90, 0.85, 0.82, 0.80], 5, 0.20, 0.75), 5);
        // Low-confidence prose collapses: c0=0.45, c1=0.40 -> cum=0.18 < 0.20 && c1=0.40 < 0.75 -> stops at depth 1
        assert_eq!(naizi_dual_conf_prefix_limit(&[0.45, 0.40, 0.35, 0.30], 4, 0.20, 0.75), 1);
        // Depth 0 is always preserved
        assert_eq!(naizi_dual_conf_prefix_limit(&[0.10, 0.10], 2, 0.20, 0.75), 1);
        // Non-finite fails safe to uncut
        assert_eq!(naizi_dual_conf_prefix_limit(&[0.45, f32::NAN, 0.30], 3, 0.20, 0.75), 3);
    }

    #[test]
    fn big_slot_guard_caps_concurrent_giants_and_prevents_starvation() {
        let g = NaiziBigSlotGuard { max_big_slots: 1, big_ctx_threshold: 65_536 };
        // First 128K request admitted cleanly when active_big == 0
        assert!(g.can_admit(131_072, 0, 8, false));
        // Second simultaneous 128K request deferred while 1 big request is active
        assert!(!g.can_admit(131_072, 1, 7, false));
        // Short requests still admitted freely while 1 big request is active
        assert!(g.can_admit(1024, 1, 7, true));
        assert!(g.can_admit(1024, 1, 1, true));
        // When no big request is active yet and one is waiting, reserve the final free slot for it
        assert!(!g.can_admit(1024, 0, 1, true));
        assert!(g.can_admit(1024, 0, 2, true));
    }
}
