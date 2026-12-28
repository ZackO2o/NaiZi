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

use crate::sampling::{common_prefix_len, est_kv_pages_for_tokens, ActiveSlot, LoopBreakCounters};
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

mod admission;
mod decode;
mod prefill;
mod spec_planner;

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
    snap_items: Vec<(i32, i32, i32)>,
    tree_spec: Option<(i32, i32, i32, i32)>,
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
/// the fast SP4 / large-tile prefill path while preserving full YOCO non-final chunks.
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
/// expected verified throughput `E[accepted_total] / T_ver(M)` within CUDA-Graph-aligned row buckets,
/// with optional straggler-tail weighting (`slot_weights`) so longer-remaining requests in a batch
/// avoid finishing alone as a slow solo tail.
fn compute_waterfill_k_budget<F: Fn(usize) -> f32>(
    slot_confs: &[Vec<f32>],
    max_k_per_slot: &[usize],
    calibs: &[f32],
    is_lookup: &[bool],
    slot_weights: Option<&[f32]>,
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
    let mut cands: Vec<(f32, f32, usize)> = Vec::with_capacity(total_cands);
    for bi in 0..b {
        let calib = if is_lookup[bi] { 1.0f32 } else { calibs[bi] };
        let w_slot = slot_weights.and_then(|sw| sw.get(bi).copied()).unwrap_or(1.0f32);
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
                cands.push((surv * w_slot, surv, bi));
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
    for (r_idx, &(_, p_surv, _)) in cands.iter().enumerate() {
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
    for &(_, p_surv, bi) in cands.iter().take(best_r) {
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
            .map(|s| matches!(s.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes"))
            .unwrap_or(false);
        let c_th = std::env::var("NAIZI_C1_DUAL_C")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .filter(|v| v.is_finite() && (0.0..=1.0).contains(v))
            .unwrap_or(0.05f32);
        let p_th = std::env::var("NAIZI_C1_DUAL_P")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .filter(|v| v.is_finite() && (0.0..=1.0).contains(v))
            .unwrap_or(0.42f32);
        // Accurate empirical GB10 marginal cost pricing for sibling fork rows (prevents over-forking prose).
        let fork_ratio = std::env::var("NAIZI_C1_FORK_COST_RATIO")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .filter(|v| v.is_finite() && (0.15..=1.0).contains(v))
            .unwrap_or(0.85f32);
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
    let raw_lim = inp.lim_a.min(19);
    let cpow = dspark_conf_pow();
    // Calibrate pre-target draft confidences BEFORE dual-confidence prefix cutoff so high-acceptance
    // code/JSON chains are never prematurely pruned by uncalibrated raw head probabilities.
    let mut cal_confs = [0.0f32; 19];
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
    let mut gain_a = [0.0f32; 20];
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
    pending_lora_cmds: VecDeque<LoraCmd>,
    lora_epoch: Arc<AtomicU64>,
    engram_warm_flag: Arc<AtomicBool>,
    active_count: Arc<AtomicU64>,
    waiting_count: Arc<AtomicU64>,
    thinking_forced_closes: Arc<AtomicU64>,
    loop_breaks: LoopBreakCounters,
    workers_alive: Arc<AtomicUsize>,
    last_worker_probe: std::time::Instant,
    last_worker_hb: std::time::Instant,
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

fn clear_slot_meta_at(
    slot_cache: &mut [Vec<i32>],
    slot_cache_salt: &mut [Option<String>],
    slot_image_sigs: &mut [Vec<(usize, usize, u128)>],
    slot_cached_first_tok: &mut [Option<i32>],
    slot_dspark_valid: &mut [bool],
    slot_lineage: &mut [u64],
    sid: i32,
) {
    let idx = sid as usize;
    if idx < slot_cache.len() {
        slot_cache[idx].clear();
        slot_cache_salt[idx] = None;
        slot_image_sigs[idx].clear();
        slot_cached_first_tok[idx] = None;
        slot_dspark_valid[idx] = false;
        slot_lineage[idx] = 0;
    }
}

fn link_cow_lineage_at(slot_lineage: &mut [u64], next_lineage_id: &mut u64, src_sid: i32, dst_sid: i32) {
    let s = src_sid as usize;
    let d = dst_sid as usize;
    if s < slot_lineage.len() && d < slot_lineage.len() {
        if slot_lineage[s] == 0 {
            *next_lineage_id = next_lineage_id.wrapping_add(1).max(1);
            slot_lineage[s] = *next_lineage_id;
        }
        slot_lineage[d] = slot_lineage[s];
    }
}

impl SchedulerLoop {
    fn clear_slot_meta(&mut self, sid: i32) {
        clear_slot_meta_at(
            &mut self.slot_cache,
            &mut self.slot_cache_salt,
            &mut self.slot_image_sigs,
            &mut self.slot_cached_first_tok,
            &mut self.slot_dspark_valid,
            &mut self.slot_lineage,
            sid,
        );
    }

    fn link_cow_lineage(&mut self, src_sid: i32, dst_sid: i32) {
        link_cow_lineage_at(&mut self.slot_lineage, &mut self.next_lineage_id, src_sid, dst_sid);
    }

    fn recover_all_active_slots(&mut self) {
        let mut tainted_lineages: Vec<u64> = Vec::new();
        while let Some(dead) = self.active.pop() {
            let sid = dead.slot_id as usize;
            let lin = self.slot_lineage[sid];
            if lin != 0 && !tainted_lineages.contains(&lin) {
                tainted_lineages.push(lin);
            }
            self.clear_slot_meta(dead.slot_id);
            self.engine.reset_slot(dead.slot_id);
            self.free_slots.push_back(dead.slot_id);
        }
        // Transitive CoW lineage isolation: invalidate any idle warm slot sharing a faulted lineage
        if !tainted_lineages.is_empty() {
            for sid in 0..self.slot_lineage.len() {
                if self.slot_lineage[sid] != 0 && tainted_lineages.contains(&self.slot_lineage[sid]) {
                    self.clear_slot_meta(sid as i32);
                    self.engine.reset_slot(sid as i32);
                }
            }
        }
        self.active_count.store(0, Ordering::Relaxed);
        self.kv_pool_used_pages.store(self.engine.kv_pool_used_pages() as u64, Ordering::Relaxed);
    }

    /// Fork a zero-copy CoW exact-prompt checkpoint into an idle slot for instant warm replay.
    fn cache_exact_prompt_checkpoint(
        &mut self,
        src_sid: i32,
        prompt_tokens: &[i32],
        cache_salt: &Option<String>,
        first_tok: Option<i32>,
        dspark_valid: bool,
    ) {
        if prompt_tokens.len() < 128 || self.free_slots.len() < 4 {
            return;
        }
        if !matches!(self.engine.parallel_mode, ParallelMode::Tp1 | ParallelMode::Tp2 | ParallelMode::Tp4) {
            return;
        }
        if self.free_slots.iter().any(|&sid| {
            self.slot_cache_salt[sid as usize] == *cache_salt && self.slot_cache[sid as usize] == prompt_tokens
        }) {
            return;
        }
        // Zero-copy CoW fork shares all full pages via refcnt+=1 (<=4 new tail pages).
        // Preserve >=256 free pages (~52K logical tokens) of headroom for active decoding slots;
        // if stale idle slots fill the pool, reclaim the oldest LRU idle warm slots first.
        let pool_total = self.engine.kv_pool_total_pages();
        let min_headroom = 256usize.min(pool_total / 4);
        let target_used = pool_total.saturating_sub(min_headroom).min((pool_total * 85) / 100);
        if pool_total > min_headroom && self.engine.kv_pool_used_pages() + min_headroom > pool_total {
            self.reclaim_idle_kv_pages_to(target_used);
            if self.engine.kv_pool_used_pages() + 64 > pool_total {
                return;
            }
        }
        let pick_idx = self.free_slots
            .iter()
            .position(|&sid| self.slot_cache[sid as usize].is_empty())
            .unwrap_or(0);
        let Some(cache_sid) = self.free_slots.remove(pick_idx) else { return; };
        let cidx = cache_sid as usize;
        if !self.slot_cache[cidx].is_empty()
            && self.slot_cache_salt[cidx].is_none()
            && self.slot_image_sigs[cidx].is_empty()
        {
            self.engine.kv_store_save_slot(
                cache_sid,
                &self.slot_cache[cidx],
                self.slot_dspark_valid[cidx],
            );
        }
        self.clear_slot_meta(cache_sid);
        if self.engine.fork_slot_kv(src_sid, cache_sid, prompt_tokens.len()).is_some() {
            self.link_cow_lineage(src_sid, cache_sid);
            self.slot_cache[cidx] = prompt_tokens.to_vec();
            self.slot_cache_salt[cidx] = cache_salt.clone();
            self.slot_image_sigs[cidx].clear();
            self.slot_cached_first_tok[cidx] = first_tok;
            self.slot_dspark_valid[cidx] = dspark_valid;
        } else {
            self.engine.reset_slot(cache_sid);
        }
        self.free_slots.push_back(cache_sid);
    }

    /// Reclaim oldest LRU idle cached slots (demoting to L2 first when eligible) until
    /// `kv_pool_used_pages() <= target_used`. Prevents active long decodes from EVER hitting
    /// `Paged FP4 KV pool exhausted` while stale idle slots sit full of cached pages!
    fn reclaim_idle_kv_pages_to(&mut self, target_used: usize) {
        if self.engine.kv_pool_used_pages() <= target_used {
            return;
        }
        let n = self.free_slots.len();
        for fi in 0..n {
            if self.engine.kv_pool_used_pages() <= target_used {
                break;
            }
            let idle_sid = self.free_slots[fi];
            let idx = idle_sid as usize;
            if !self.slot_cache[idx].is_empty() {
                if self.slot_cache_salt[idx].is_none() && self.slot_image_sigs[idx].is_empty() {
                    self.engine.kv_store_save_slot(
                        idle_sid,
                        &self.slot_cache[idx],
                        self.slot_dspark_valid[idx],
                    );
                }
                self.clear_slot_meta(idle_sid);
                self.engine.reset_slot(idle_sid);
            }
        }
        self.kv_pool_used_pages.store(self.engine.kv_pool_used_pages() as u64, Ordering::Relaxed);
    }

    /// O(1) fast-path guard called before every prefill/decode step: if free KV pages drop below
    /// `low_watermark`, proactively reclaim oldest idle cached slots up to `high_watermark` free.
    #[inline]
    fn ensure_active_kv_headroom(&mut self) {
        let total = self.engine.kv_pool_total_pages();
        if total < 128 {
            return;
        }
        let low_free = 96usize.min(total / 8);
        let used = self.engine.kv_pool_used_pages();
        if used + low_free > total {
            let target_free = 256usize.min(total / 4);
            self.reclaim_idle_kv_pages_to(total.saturating_sub(target_free));
        }
    }

    fn execute_lora_cmd(&mut self, cmd: LoraCmd) {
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

    /// Drain LoRA control commands safely: `List` responds immediately, while `Load`/`Unload`
    /// wait until `self.active` drains to empty so VRAM adapter weights are never mutated mid-generation.
    fn drain_lora_cmds(&mut self) {
        while let Ok(cmd) = self.lora_cmd_rx.try_recv() {
            match cmd {
                LoraCmd::List(_) => self.execute_lora_cmd(cmd),
                mutating => self.pending_lora_cmds.push_back(mutating),
            }
        }
        if self.active.is_empty() {
            while let Some(cmd) = self.pending_lora_cmds.pop_front() {
                self.execute_lora_cmd(cmd);
            }
        }
    }

    fn check_worker_liveness(&mut self, idle: bool) {
        let expected = self.engine.workers_expected();
        if expected == 0 {
            return;
        }
        let now = std::time::Instant::now();
        if now.duration_since(self.last_worker_probe) >= std::time::Duration::from_secs(2) {
            self.last_worker_probe = now;
            let alive = self.engine.probe_workers_alive();
            self.workers_alive.store(alive, Ordering::Relaxed);
            if alive < expected {
                self.watchdog.trip(
                    naizi_core::FatalFaultKind::WorkerRpcDisconnect,
                    format!("Worker RPC liveness probe detected {}/{} live peers", alive, expected),
                );
            }
        }
        if idle && self.active.is_empty() && now.duration_since(self.last_worker_hb) >= std::time::Duration::from_secs(15) {
            self.last_worker_hb = now;
            if self.engine.heartbeat_workers().is_ok() {
                self.workers_alive.store(expected, Ordering::Relaxed);
            } else {
                let alive = self.engine.probe_workers_alive();
                self.workers_alive.store(alive, Ordering::Relaxed);
            }
        }
    }

    fn sweep_and_drain(&mut self) -> bool {
        self.drain_lora_cmds();
        self.engram_warm_flag.store(self.engine.is_engram_warm(), Ordering::Relaxed);
        self.check_worker_liveness(false);

        //0. Sweep any disconnected clients immediately (0-ms KV slot reclaim, even mid-prefill!)
        let mut i = self.active.len();
        while i > 0 {
            i -= 1;
            if self.active[i].tx.is_closed() {
                let dead = self.active.remove(i);
                self.clear_slot_meta(dead.slot_id);
                self.engine.reset_slot(dead.slot_id);
                self.free_slots.push_back(dead.slot_id);
            }
        }
        self.waiting.retain(|r| !r.tx.is_closed());
        self.active_count.store(self.active.len() as u64, Ordering::Relaxed);
        self.waiting_count.store(self.waiting.len() as u64, Ordering::Relaxed);
        self.kv_pool_used_pages.store(self.engine.kv_pool_used_pages() as u64, Ordering::Relaxed);

        // 1. Drain newly arrived requests (+ instant LoRA hot-swap polling when idle!)
        // Uses progressive NaiziThermalBackoff (200us -> 2ms -> NAIZI_IDLE_BACKOFF_MS) to keep
        // idle Grace CPU near 0% and minimize cluster idle power without adding wakeup latency.
        let woke_idle = self.active.is_empty() && self.waiting.is_empty();
        if woke_idle {
            let mut backoff = naizi_core::NaiziThermalBackoff::from_env();
            loop {
                match self.req_rx.try_recv() {
                    Ok(req) => {
                        self.waiting.push_back(req);
                        break;
                    }
                    Err(tokio::sync::mpsc::error::TryRecvError::Disconnected) => return false,
                    Err(tokio::sync::mpsc::error::TryRecvError::Empty) => {
                        if let Ok(cmd) = self.lora_cmd_rx.try_recv() {
                            backoff.reset();
                            self.execute_lora_cmd(cmd);
                            continue;
                        }
                        self.check_worker_liveness(true);
                        backoff.sleep_once();
                    }
                }
            }
        }
        while let Ok(req) = self.req_rx.try_recv() {
            if !req.tx.is_closed() {
                self.waiting.push_back(req);
            }
        }
        if woke_idle && self.waiting.len() == 1 && self.free_slots.len() >= 2 {
            std::thread::sleep(std::time::Duration::from_micros(400));
            while let Ok(req) = self.req_rx.try_recv() {
                if !req.tx.is_closed() {
                    self.waiting.push_back(req);
                }
            }
        }
        let burst_quiet_ms: u64 = {
            static QMS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
            *QMS.get_or_init(|| {
                std::env::var("NAIZI_BURST_DEDUP_MS")
                    .ok()
                    .and_then(|s| s.trim().parse::<u64>().ok())
                    .map(|v| v.min(16))
                    .unwrap_or(6)
            })
        };
        if woke_idle
            && burst_quiet_ms > 0
            && (self.waiting.len() >= 2 || self.tokenizing_inflight.load(Ordering::Acquire) > 0)
            && self.waiting.len() < self.free_slots.len()
        {
            let burst_start = std::time::Instant::now();
            let mut last_new = burst_start;
            let burst_cap = std::time::Duration::from_millis((burst_quiet_ms * 3).max(12));
            let quiet_lim = std::time::Duration::from_millis(burst_quiet_ms);
            while self.waiting.len() < self.free_slots.len()
                && burst_start.elapsed() < burst_cap
                && (last_new.elapsed() < quiet_lim
                    || self.tokenizing_inflight.load(Ordering::Acquire) > 0)
            {
                std::thread::sleep(std::time::Duration::from_micros(250));
                let mut got_any = false;
                while let Ok(req) = self.req_rx.try_recv() {
                    if !req.tx.is_closed() {
                        self.waiting.push_back(req);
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


    fn run_forever(mut self) {
        loop {
            if !self.sweep_and_drain() {
                break;
            }
            // Pause admission while a pending LoRA swap is waiting for active slots to drain
            if self.pending_lora_cmds.is_empty() {
                self.admit_waiting_requests();
            }
            if self.active.is_empty() {
                continue;
            }
            self.ensure_active_kv_headroom();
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
            // Partition normal D-Spark-eligible slots from constrained slots (JSON grammar / logprobs / rep_penalty)
            // so a single constrained tenant NEVER knocks concurrent normal slots out of speculative decoding!
            let mut spec_indices: Vec<usize> = Vec::with_capacity(dec_indices.len());
            let mut std_indices: Vec<usize> = Vec::new();
            for &idx in &dec_indices {
                let s = &self.active[idx];
                let ok_spec = self.use_dspark
                    && s.dspark_seeded
                    && !s.params.logprobs
                    && s.params.max_tokens > 8
                    && (s.params.repetition_penalty - 1.0).abs() <= 1e-3
                    && s.json_grammar.is_none();
                if ok_spec {
                    spec_indices.push(idx);
                } else {
                    std_indices.push(idx);
                }
            }
            if !spec_indices.is_empty() && spec_indices.len() <= max_dspark_b {
                // Exact Observed-Throughput Dinkelbach Auto-Bypass for B>=2 Sparse-MoE Continuous Batching:
                // Compares REAL measured direct M=B throughput `b / ver_ms_ema[b]` against REAL measured
                // speculative throughput `spec_tps_ema[b]` = `(b + sum(k_match)) / (d_ms + ver_ms + 0.55)`.
                // Automatically bypasses DSpark + snapshot/rollback on low-acceptance Prose (+50..70% C=8/16!)
                // while periodically probing (every 48 steps) to re-enable DSpark immediately on Code/Copy.
                let b = spec_indices.len();
                let mut bypass_spec = false;
                if self.dinkelbach_bypass_on && b >= 2 && b <= max_dspark_b {
                    let all_greedy_b = spec_indices.iter().all(|&idx| self.active[idx].params.temperature <= 0.01);
                    let mean_temp: f32 = spec_indices.iter().map(|&idx| self.active[idx].params.temperature).sum::<f32>() / (b as f32);
                    let mode_i = if all_greedy_b { 2usize } else if mean_temp < 0.45f32 { 1usize } else { 0usize };
                    self.bypass_step_cnt = self.bypass_step_cnt.wrapping_add(1);
                    let is_probe = (self.bypass_step_cnt % 48) == 0;
                    let b_tier = if b <= 3 { 2 } else if b <= 7 { 4 } else if b <= 15 { 8 } else if b <= 23 { 16 } else { 32 };
                    // Never bypass when ANY slot has a 4-gram Suffix/SpecMem hit (0-ms free draft!)
                    let has_free_lk = self.lookup_on && {
                        let mut found = false;
                        for &idx in &spec_indices {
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
                        // Compare normalized per-slot throughput (tok/ms/slot) so b vs b_tier fallback never inflates u_nospec.
                        let u_nospec_per_slot = 1.0f32 / t_nospec;
                        let spec_per_slot = self.spec_tps_ema[mode_i][stat_b] / (stat_b as f32);
                        if u_nospec_per_slot >= spec_per_slot * 1.02f32 {
                            bypass_spec = true;
                        }
                    }
                }
                if !bypass_spec {
                    if let Some(batch) = self.prepare_dspark_speculative_batch(&spec_indices) {
                        self.verify_and_commit_speculative(&spec_indices, batch);
                    }
                    if !std_indices.is_empty() {
                        // Refresh indices of remaining constrained slots in case spec commit removed finished slots
                        let rem_std: Vec<usize> = self
                            .active
                            .iter()
                            .enumerate()
                            .filter_map(|(idx, s)| {
                                if !s.is_prefilling()
                                    && !s.tx.is_closed()
                                    && !(self.use_dspark
                                        && s.dspark_seeded
                                        && !s.params.logprobs
                                        && s.params.max_tokens > 8
                                        && (s.params.repetition_penalty - 1.0).abs() <= 1e-3
                                        && s.json_grammar.is_none())
                                {
                                    Some(idx)
                                } else {
                                    None
                                }
                            })
                            .collect();
                        if !rem_std.is_empty() {
                            self.run_standard_decode_step(&rem_std);
                        }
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
    loop_breaks: LoopBreakCounters,
    workers_alive: Arc<AtomicUsize>,
    prefix_cache_hits: Arc<AtomicU64>,
    prefix_tokens_saved: Arc<AtomicU64>,
    cow_fork_hits: Arc<AtomicU64>,
    cow_pages_shared: Arc<AtomicU64>,
    kv_pool_used_pages: Arc<AtomicU64>,
    generation_tokens_total: Arc<AtomicU64>,
    tokenizing_inflight: Arc<AtomicUsize>,
    max_ctx: usize,
    enable_dspark: bool,
) -> anyhow::Result<()> {
    let max_slots = engine.max_slots;
    let pad = engine.cfg.pad_token_id;
    let eos = engine.cfg.eos_token_id;
    let img_tok = engine.cfg.image_token_id;
    let swa = engine.cfg.text_config.sliding_window;
    let k_spec = engine.cfg.text_config.dspark_block_size;
    let watchdog = Arc::clone(&engine.watchdog);
    let panic_watchdog = Arc::clone(&watchdog);
    let use_dspark = enable_dspark && engine.has_dspark;
    let tokenizer = Arc::new(engine.tokenizer.clone());
    let now_inst = std::time::Instant::now();
    let sched = SchedulerLoop {
        engine,
        req_rx,
        lora_cmd_rx,
        pending_lora_cmds: VecDeque::new(),
        lora_epoch,
        engram_warm_flag,
        active_count,
        waiting_count,
        thinking_forced_closes,
        loop_breaks,
        workers_alive,
        last_worker_probe: now_inst,
        last_worker_hb: now_inst,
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
            // Calibrated to 4x DGX Spark GB10 (sm_121a) fused MXFP8 + Hybrid TC/Coal18 NVFP4 MoE silicon timings
            if q <= 1 {
                18.5f32
            } else if q <= 8 {
                18.5f32 + 2.15f32 * ((q - 1) as f32)
            } else if q <= 16 {
                33.55f32 + 1.80f32 * ((q - 8) as f32)
            } else if q <= 24 {
                47.95f32 + 1.55f32 * ((q - 16) as f32)
            } else if q <= 48 {
                60.35f32 + 0.65f32 * ((q - 24) as f32)
            } else if q <= 192 {
                75.95f32 + 0.45f32 * ((q - 48) as f32)
            } else {
                140.75f32 + 0.55f32 * ((q - 192) as f32)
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
            // Calibrated to exact measured 4x DGX Spark GB10 (2,200 MHz) Wave 8B/8D Hybrid-TC (M>=12, hot_min=3) timings
            const PRIOR: [f32; 17] = [
                19.8, 19.8, 22.0, 24.8, 27.6, 30.2, 33.2, 35.8,
                38.4, 40.8, 42.4, 42.8, 43.2, 44.3, 45.4, 46.5, 47.6,
            ];
            if q < PRIOR.len() {
                PRIOR[q]
            } else {
                PRIOR[16] + 1.15f32 * ((q - 16) as f32)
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
    std::thread::Builder::new()
        .name("naizi-scheduler".to_string())
        .spawn(move || {
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
                sched.run_forever();
            }));
            if let Err(payload) = res {
                let msg = if let Some(s) = payload.downcast_ref::<&str>() {
                    (*s).to_string()
                } else if let Some(s) = payload.downcast_ref::<String>() {
                    s.clone()
                } else {
                    "non-string panic payload".to_string()
                };
                eprintln!("[NaiZi Scheduler] FATAL panic caught: {}", msg);
                panic_watchdog.trip(
                    naizi_core::FatalFaultKind::SchedulerInvariantViolation,
                    format!("naizi-scheduler thread panicked: {}", msg),
                );
            }
        })
        .map_err(|e| anyhow::anyhow!("failed spawning naizi-scheduler thread: {}", e))?;
    Ok(())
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
            None,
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

        // Exact fit or big tail stays at chunk_cap (preserves full 20-layer YOCO non-final chunks)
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
