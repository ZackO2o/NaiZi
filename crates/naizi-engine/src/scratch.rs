//! GPU scratch allocation, YOCO Layer-20 compaction planner, and `HeadMode` definitions.

use anyhow::{bail, Result};
use libc::c_void;
use naizi_core::ModelConfig;
use naizi_fabric::DualRailRdmaAllReduce;
use naizi_ffi::*;

pub(crate) const MAX_HEAD_ROWS: usize = 192;
pub(crate) const MAX_SNAP_SLOTS: usize = 32;
pub(crate) const PP2_ACT_BUF_STRIDE: usize = 161 * 1024 * 1024; //161 MiB per double-buffer slot (covers M_micro <= 4096 h4 + d_pre_mix!)


#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HeadMode {
    LastLogits = 0,
    AllRowsArgmax = 1,
    AllRowsLogits = 2,
    PrefillOnly = 3,
    AllRowsTop64 = 4,
}

impl HeadMode {
    pub(crate) fn from_u8(v: u8) -> Result<Self> {
        match v {
            0 => Ok(Self::LastLogits),
            1 => Ok(Self::AllRowsArgmax),
            2 => Ok(Self::AllRowsLogits),
            3 => Ok(Self::PrefillOnly),
            4 => Ok(Self::AllRowsTop64),
            _ => bail!("Invalid HeadMode tag {}", v),
        }
    }
}

/// DeepSeek YOCO Layer-20 Prefill Compaction keep window (`NAIZI_YOCO_KEEP`).
/// Default = 128 tokens (exact SWA-128 & DSpark-128 boundary).
/// Set `0` to disable YOCO, or `2560` for strict unclipped 20-layer SWA cone.
pub fn yoco_keep_tokens() -> usize {
    static KEEP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *KEEP.get_or_init(|| {
        let v = std::env::var("NAIZI_YOCO_KEEP")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(128);
        if v > 0 && v < 128 { 128 } else { v }
    })
}

///Compute `(yoco_keep, yoco_swa_min_pos)` for a contiguous prefill chunk `[start..end)` given the
///next KV-checkpoint or prompt-end boundary `target_end` and the previous chunk's SWA floor.
///Returns `(-1, 0)` when no YOCO compaction applies (all tokens run through L20..L39).
pub fn compute_yoco_chunk_plan(start: usize, end: usize, target_end: usize, yoco_active_floor: usize) -> (i32, i32) {
    let keep = yoco_keep_tokens();
    let chunk_len = end.saturating_sub(start);
    if keep == 0 || chunk_len == 0 {
        return (-1, 0);
    }
    let keep_start = target_end.saturating_sub(keep);
    if keep_start <= yoco_active_floor {
        //Entire region `[yoco_active_floor..target_end)` is <= keep tokens and SWA ring is already valid!
        return (-1, 0);
    }
    if end <= keep_start {
        //Entire chunk lies strictly before the tail window -> SKIP L20(rest)..L39 completely!
        return (0, keep_start as i32);
    }
    if start < keep_start {
        //Chunk crosses `keep_start` -> keep contiguous suffix `[keep_start..end)` with SWA floor `keep_start`.
        let k = (end - keep_start) as i32;
        return (k, keep_start as i32);
    }
    //Chunk starts at or after `keep_start`: all tokens survive, keep SWA clamped to `keep_start` so no stale ring reads!
    (-1, keep_start as i32)
}


pub(crate) fn will_row_shard_prefill(
    has_rdma: bool,
    layer_start: usize,
    m: i32,
    h: i32,
    sh_inter_local: i32,
    yoco_keep: i32,
) -> bool {
    static RS_ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let rs_env = *RS_ENV.get_or_init(|| {
        std::env::var("NAIZI_ROW_SHARD_PREFILL").map(|v| v != "0").unwrap_or(true)
    });
    rs_env
        && has_rdma
        && layer_start == 0
        && m > 1024
        && (m & 3) == 0
        && (h & 127) == 0
        && (sh_inter_local & 127) == 0
        && yoco_keep >= 0
        && yoco_keep <= (m / 2)
}

/// 4-Node Sequence-Parallel (SP4) Native Lossless Prefill activation guard:
/// Each rank owns `m_q = m / 4` rows (`[rank*m_q .. (rank+1)*m_q)`) for Engram, mHC, full 64-head FP8 FlashAttn,
/// full Shared MLP, and 4-buffer packed MXFP4 AllGather + 800GbE Direct-Target Reduce-Scatter!
pub(crate) fn will_sp4_prefill(
    world_size: usize,
    has_sp4_weights: bool,
    has_rdma: bool,
    layer_start: usize,
    m: i32,
    yoco_keep: i32,
    single_slot: bool,
    prefill_only: bool,
) -> bool {
    static SP4_ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let sp4_env = *SP4_ENV.get_or_init(|| {
        std::env::var("NAIZI_SP4_PREFILL").map(|v| v != "0").unwrap_or(true)
    });
    let base = sp4_env
        && world_size == 4
        && has_sp4_weights
        && has_rdma
        && layer_start == 0
        && m >= 1024
        && (m / 4) >= 256;
    if !base {
        return false;
    }
    if single_slot {
        (m & 15) == 0 && yoco_keep >= 0 && yoco_keep <= (m / 4) && yoco_keep <= 2048
    } else {
        // Multi-slot packed PrefillOnly (e.g., News/Short C8..C64): 4x faster Attn/CSA/SharedMLP & 0ms Attn AllReduce!
        prefill_only && yoco_keep < 0 && (m & 63) == 0 && m <= 16384
    }
}

/// CPU core affinity for the dedicated RDMA polling thread (`NAIZI_RDMA_CORE`, default big core 5 on GB10).
pub(crate) fn rdma_poller_core() -> usize {
    static CORE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CORE.get_or_init(|| {
        std::env::var("NAIZI_RDMA_CORE")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(5)
    })
}

/// RAII tracker for every non-aliased `cudaMalloc` pointer owned by `GpuScratch`.
/// Guarantees zero VRAM/UMA leak both on normal `Drop` and on partial-allocation OOM errors.
struct OwnedCudaAllocs(Vec<*mut c_void>);

impl OwnedCudaAllocs {
    fn new() -> Self {
        Self(Vec::with_capacity(64))
    }

    fn alloc_typed<T>(&mut self, count: usize) -> Result<*mut T> {
        let p = cuda_alloc_typed::<T>(count)?;
        if !p.is_null() {
            self.0.push(p as *mut c_void);
        }
        Ok(p)
    }

    fn alloc_zeroed<T>(&mut self, count: usize) -> Result<*mut T> {
        let p = cuda_alloc_zeroed::<T>(count)?;
        if !p.is_null() {
            self.0.push(p as *mut c_void);
        }
        Ok(p)
    }

    fn into_vec(mut self) -> Vec<*mut c_void> {
        std::mem::take(&mut self.0)
    }
}

impl Drop for OwnedCudaAllocs {
    fn drop(&mut self) {
        for ptr in self.0.drain(..) {
            if !ptr.is_null() {
                // SAFETY: Each tracked pointer was allocated via `cudaMalloc` and is non-aliased.
                unsafe {
                    let _ = cudaFree(ptr);
                }
            }
        }
    }
}


pub(crate) const KV_PAGE_SIZE: usize = 512;
pub(crate) const IDX_SCORES_MAX_FLOATS: usize = 16 * 1024 * 1024; //64 MiB fixed even at 1M context!
pub(crate) const CAND_MASK_MAX_ROWS: usize = 256; //32 MiB fixed even at 1M context (covers decode M<=96 & YOCO M<=128)!

pub(crate) struct GpuScratch {
    pub(crate) _max_m: usize,
    pub(crate) max_slots: usize,
    pub(crate) max_comp_len: usize,
    pub(crate) max_pages: usize,
    pub(crate) num_kv_pages: usize,

    pub(crate) d_slot_ids: *mut i32,
    pub(crate) d_positions: *mut i32,
    pub(crate) d_h4_a: *mut u16,
    pub(crate) d_h4_b: *mut u16,
    pub(crate) d_pre_mix: *mut f32,
    pub(crate) d_attn_pre: *mut f32,
    pub(crate) d_post_mix: *mut f32,
    pub(crate) d_comb_mix: *mut f32,
    pub(crate) d_mhc_mix_25: *mut f32,
    pub(crate) d_router_logits: *mut f32,
    pub(crate) d_idx_scores: *mut f32,
    pub(crate) d_x_norm: *mut u16,
    pub(crate) d_sub_out: *mut u16,
    pub(crate) d_sub_out_zc_off: Option<u64>,

    // Scratch, EXL3 pre-Had & MoE grouping
    pub(crate) d_a_had: *mut c_void,
    pub(crate) d_splitk: *mut f32,
    pub(crate) d_moe_group_scratch: *mut c_void,

    //Attention
    pub(crate) d_qr: *mut u16,
    pub(crate) d_q: *mut u16,
    pub(crate) d_kv_win: *mut u16,
    pub(crate) d_attn_out: *mut u16,
    pub(crate) d_wo_mid: *mut u16,
    pub(crate) d_attn_partial: *mut u16,

    //CSA2
    pub(crate) d_ckv: *mut u16,
    pub(crate) d_cgate: *mut u16,
    pub(crate) d_latent: *mut u16,
    pub(crate) d_emit_cpos: *mut i32,
    pub(crate) d_ik: *mut u16,
    pub(crate) d_iq: *mut u16,
    pub(crate) d_iw: *mut u16,
    pub(crate) d_topk_kv: *mut i32,
    pub(crate) d_cand_mask: *mut u8,

    //Engram
    pub(crate) d_engram_in: [*mut u16; 2],
    pub(crate) d_engram_kv: *mut u16,

    //MoE + Shared
    pub(crate) d_topk_ids: *mut i32,
    pub(crate) d_topk_wts: *mut f32,
    pub(crate) d_sh_gate: *mut u16,
    pub(crate) d_sh_up: *mut u16,
    pub(crate) d_moe_gate: *mut u16,
    pub(crate) d_moe_up: *mut u16,
    pub(crate) d_moe_accum_f32: *mut f32,

    //SP4 4-Node Sequence-Parallel Prefill Scratch (allocated only when world_size == 4)
    pub(crate) d_sp4_x_q4: *mut u8,
    pub(crate) d_sp4_x_sf: *mut u8,
    pub(crate) d_sp4_x_fp8: *mut u8,
    pub(crate) d_sp4_x_fp8_sf: *mut u8,
    pub(crate) d_sp4_shared_out: *mut u16,
    pub(crate) d_sp4_swa_tails: *mut u16,

    //Head + Argmax
    pub(crate) d_logits_local: *mut f32,
    pub(crate) d_argmax_part: *mut ValIdPair,
    pub(crate) d_argmax_local: *mut ValIdPair,
    pub(crate) d_global_argmax_ids: *mut i32,

    //KV Cache (SWA-128 + Shared Paged Packed FP4 Global KV Pool for 1M Context!)
    pub(crate) win_ring: *mut u16,
    pub(crate) d_kv_page_table: *mut i32, //[max_slots, 4, max_pages]
    pub(crate) pool_ckv_q: *mut u8,       //[num_kv_pages, 512, 256] E2M1 FP4
    pub(crate) pool_ckv_sf: *mut u8,      //[num_kv_pages, 512, 32]  Block-16 E4M3 scales
    pub(crate) pool_ik_q: *mut u8,        //[num_kv_pages, 512, 64]  E2M1 FP4
    pub(crate) pool_ik_sf: *mut u8,       //[num_kv_pages, 512, 4]   Block-32 UE8M0 scales
    pub(crate) carry_ckv: *mut u16,
    pub(crate) carry_cgate: *mut u16,
    pub(crate) even_ring_ckv: *mut u16,
    pub(crate) even_ring_cgate: *mut u16,
    pub(crate) snap_win_ring: *mut u16,

    //DSpark taps + SWA-128 KV + CHAIN2 scratch
    pub(crate) d_batch_taps: *mut u16,
    pub(crate) dspark_win_kv: [*mut u16; 3],
    pub(crate) dspark_chain1_kv: [*mut u16; 3],
    pub(crate) d_dspark_slot_ids: *mut i32,
    pub(crate) d_dspark_win_start: *mut i32,
    pub(crate) d_dspark_win_count: *mut i32,
    pub(crate) d_dspark_prev_toks: *mut i32,
    pub(crate) d_dspark_draft_out: *mut i32,
    pub(crate) d_dspark_conf_out: *mut f32,
    pub(crate) d_dspark_sample_params: *mut DsparkSampleParams,
    pub(crate) d_dspark_draft_top32: *mut ValIdPair,
    //Vision multimodal token mask (1=image span token -> selects gate_bias_vl, 0=text)
    pub(crate) d_image_mask: *mut u8,
    pub(crate) active_image_mask: std::sync::atomic::AtomicBool,
    //Row-masked Blackwell sm_121a Multi-LoRA state (0=0-ULP skip, 1..=255 = scale * 0.01f; 100 = 1.00x)
    pub(crate) d_lora_rows: *mut u8,
    pub(crate) d_lora_part: *mut f32,
    pub(crate) active_lora: std::sync::atomic::AtomicBool,
    // Optional offline residual-stream probe buffer (`[local_layers, 4, H]` BF16, null in production)
    pub(crate) d_probe_h4: *mut u16,
    owned_ptrs: Vec<*mut c_void>,
}

impl Drop for GpuScratch {
    fn drop(&mut self) {
        for ptr in self.owned_ptrs.drain(..) {
            if !ptr.is_null() {
                // SAFETY: Every pointer in `owned_ptrs` is a unique, non-aliased `cudaMalloc` allocation.
                unsafe {
                    let _ = cudaFree(ptr);
                }
            }
        }
    }
}

impl GpuScratch {
    pub(crate) fn alloc(
        cfg: &ModelConfig,
        world_size: usize,
        local_num_layers: usize,
        has_engram_layers: bool,
        is_native_mxfp: bool,
        max_m: usize,
        max_slots: usize,
        max_comp_len: usize,
        vocab_local: usize,
        rdma: Option<&DualRailRdmaAllReduce>,
    ) -> Result<Self> {
        let tc = &cfg.text_config;
        let h = tc.hidden_size;
        let h_local = tc.num_attention_heads / world_size;
        let g_local = tc.o_groups / world_size;
        let sh_inter_local = tc.moe_intermediate_size / world_size;
        let max_cand_blocks = (max_comp_len + tc.candidate_block_size - 1) / tc.candidate_block_size;
        let max_pages = (max_comp_len + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE;
        //Shared Paged Packed FP4 Pool (default 1,100,000 logical tokens = 5,376 pages = 934.5 MiB/node,
        //SAVES +1.59 GiB vs old 32K BF16 cache while supporting TRUE 1,048,576 1M context + 16 concurrent slots!)
        let default_pool_tokens: usize = std::env::var("NAIZI_KV_POOL_TOKENS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(1_100_000);
        //2.5 compressed vectors per logical token (ratios [2, 2, 2, 1]) + 16 slack pages
        let req_entries = (default_pool_tokens * 5 + 1) / 2;
        let max_possible_entries = max_slots * max_comp_len * 4;
        let pool_entries = req_entries.min(max_possible_entries.max(512 * 16));
        let num_kv_pages = ((pool_entries + KV_PAGE_SIZE - 1) / KV_PAGE_SIZE).max(64);
        let mut owned = OwnedCudaAllocs::new();
        let d_kv_page_table = owned.alloc_typed::<i32>(max_slots * 4 * max_pages)?;
        // SAFETY: All device pointers, stream handles, and dimensions are validated for the active CUDA context.
        cuda_check(unsafe { cudaMemset(d_kv_page_table as *mut c_void, 0xFF, max_slots * 4 * max_pages * 4) }, "memset kv_page_table")?;

        let q_elems = max_m * h_local * tc.head_dim;
        let d_q_ptr = owned.alloc_typed::<u16>(q_elems)?;
        let d_attn_out_ptr = owned.alloc_typed::<u16>(q_elems)?;
        let sub_out_bytes = max_m * h * 2;
        let (d_sub_out_ptr, d_sub_out_zc_off) = match rdma {
            Some(r) if r.zc_sub_out_bytes() >= sub_out_bytes => {
                (r.zc_sub_out_dev(), Some(r.zc_sub_out_off()))
            }
            _ => (owned.alloc_typed::<u16>(max_m * h)?, None),
        };
        //Row-Sharded / SP4 Prefill guarantees m > 8192 is sharded to <= 8192 rows per rank on TP2 & TP4!
        let m_shard = if world_size == 2 || world_size == 4 { max_m.min(8192) } else { max_m };
        let moe_gate_elems = (max_m * tc.num_experts_per_tok * sh_inter_local)
            .max(256 * tc.num_experts_per_tok * tc.moe_intermediate_size);
        //Disjoint-phase VRAM Aliasing (enables --max-chunk 16384 with ~0 MiB extra UMA!):
        //  - d_q (512 MiB) <-> d_moe_gate (216 MiB) <-> d_wo_mid (64 MiB)
        //  - d_attn_out (512 MiB) <-> d_engram_kv (400 MiB) <-> d_iq (256 MiB) <-> d_sh_gate + d_sh_up (72 MiB)
        //  - d_sub_out (160 MiB) <-> d_attn_partial (160 MiB)
        let (d_moe_gate_ptr, d_moe_up_ptr) = if 2 * moe_gate_elems <= q_elems {
            // SAFETY: Disjoint second half of `d_q_ptr` (length `q_elems >= 2 * moe_gate_elems`).
            (d_q_ptr, unsafe { d_q_ptr.add(moe_gate_elems) })
        } else {
            (owned.alloc_typed::<u16>(moe_gate_elems)?, owned.alloc_typed::<u16>(moe_gate_elems)?)
        };
        let wo_mid_elems = max_m * g_local * tc.o_lora_rank;
        let d_wo_mid_ptr = if wo_mid_elems <= q_elems {
            d_q_ptr
        } else {
            owned.alloc_typed::<u16>(wo_mid_elems)?
        };
        let iq_elems = max_m * tc.index_n_heads * tc.index_head_dim;
        let d_iq_ptr = if iq_elems <= q_elems {
            d_attn_out_ptr
        } else {
            owned.alloc_typed::<u16>(iq_elems)?
        };
        let sh_elems = max_m * sh_inter_local;
        let (d_sh_gate_ptr, d_sh_up_ptr) = if 2 * sh_elems <= q_elems {
            // SAFETY: All device pointers, stream handles, and dimensions are validated for the active CUDA context.
            (d_attn_out_ptr, unsafe { d_attn_out_ptr.add(sh_elems) })
        } else {
            (owned.alloc_typed::<u16>(sh_elems)?, owned.alloc_typed::<u16>(sh_elems)?)
        };
        let d_engram_kv_ptr = if has_engram_layers {
            let need = m_shard * 25600;
            if need <= q_elems {
                d_attn_out_ptr
            } else {
                owned.alloc_typed::<u16>(need)?
            }
        } else {
            owned.alloc_typed::<u16>(256)?
        };

        let sp4_enabled = world_size == 4
            && std::env::var("NAIZI_SP4_PREFILL").map(|v| v != "0").unwrap_or(true);

        Ok(Self {
            _max_m: max_m,
            max_slots,
            max_comp_len,
            max_pages,
            num_kv_pages,
            d_slot_ids: owned.alloc_typed::<i32>(max_m)?,
            d_positions: owned.alloc_typed::<i32>(max_m)?,
            d_h4_a: owned.alloc_typed::<u16>(m_shard * tc.hc_mult * h)?,
            d_h4_b: owned.alloc_typed::<u16>(m_shard * tc.hc_mult * h)?,
            d_pre_mix: owned.alloc_typed::<f32>(m_shard * tc.hc_mult)?,
            d_attn_pre: owned.alloc_typed::<f32>(m_shard * tc.hc_mult)?,
            d_post_mix: owned.alloc_typed::<f32>(m_shard * tc.hc_mult)?,
            d_comb_mix: owned.alloc_typed::<f32>(m_shard * tc.hc_mult * tc.hc_mult)?,
            d_mhc_mix_25: owned.alloc_typed::<f32>(m_shard * 8 * 25)?,
            d_router_logits: owned.alloc_typed::<f32>(m_shard * tc.n_routed_experts)?,
            //Fixed 64 MiB d_idx_scores (16M floats) with dynamic score_stride -> supports 1M context in 64 MiB!
            //Floor at 3_145_728 floats (12 MiB) so 8Q (9 MiB) & 16Q (12 MiB) 1-pass indexer scratch never OOB at max_comp_len=4096.
            d_idx_scores: owned.alloc_typed::<f32>((max_m.min(512) * max_comp_len).min(IDX_SCORES_MAX_FLOATS).max(max_comp_len).max(3_145_728))?,
            d_x_norm: owned.alloc_typed::<u16>(max_m * h)?,
            d_sub_out: d_sub_out_ptr,
            d_sub_out_zc_off,

            d_a_had: if is_native_mxfp {
                std::ptr::null_mut()
            } else {
                owned.alloc_typed::<u16>(max_m.min(256) * 16384)? as *mut c_void
            },
            d_splitk: owned.alloc_typed::<f32>((max_m.min(256) * 16384).max(4 * 1024 * 1024).max(vocab_local * 4))?,
            d_moe_group_scratch: owned.alloc_zeroed::<u8>((512 * 1024).max(262_144 + max_m * tc.num_experts_per_tok * 12))? as *mut c_void,

            d_qr: owned.alloc_typed::<u16>(max_m * tc.q_lora_rank)?,
            d_q: d_q_ptr,
            d_kv_win: owned.alloc_typed::<u16>(max_m * tc.head_dim)?,
            d_attn_out: d_attn_out_ptr,
            d_wo_mid: d_wo_mid_ptr,
            d_attn_partial: d_sub_out_ptr,

            d_ckv: owned.alloc_typed::<u16>(max_m * tc.head_dim)?,
            d_cgate: owned.alloc_typed::<u16>(max_m * tc.head_dim)?,
            d_latent: owned.alloc_typed::<u16>(max_m * tc.head_dim)?,
            d_emit_cpos: owned.alloc_typed::<i32>(max_m)?,
            d_ik: owned.alloc_typed::<u16>(max_m * tc.index_head_dim)?,
            d_iq: d_iq_ptr,
            d_iw: owned.alloc_typed::<u16>(max_m * tc.index_n_heads)?,
            d_topk_kv: owned.alloc_typed::<i32>(max_m * tc.index_topk)?,
            //Cap d_cand_mask at 256 rows (32 MiB even at 1M ctx; L20..39 only runs M<=128 YOCO or M<=96 decode!)
            d_cand_mask: owned.alloc_zeroed::<u8>(max_m.min(CAND_MASK_MAX_ROWS) * max_cand_blocks.max(1))?,

            d_engram_in: if has_engram_layers {
                // Full-K 6144 Engram input (m_shard = 8192 rows per rank at 16K!)
                [
                    owned.alloc_typed::<u16>(m_shard * 6144)?,
                    owned.alloc_typed::<u16>(m_shard * 6144)?,
                ]
            } else {
                [owned.alloc_typed::<u16>(256)?, owned.alloc_typed::<u16>(256)?]
            },
            d_engram_kv: d_engram_kv_ptr,

            d_topk_ids: owned.alloc_typed::<i32>(max_m * tc.num_experts_per_tok)?,
            d_topk_wts: owned.alloc_typed::<f32>(max_m * tc.num_experts_per_tok)?,
            d_sh_gate: d_sh_gate_ptr,
            d_sh_up: d_sh_up_ptr,
            d_moe_gate: d_moe_gate_ptr,
            d_moe_up: d_moe_up_ptr,
            d_moe_accum_f32: owned.alloc_typed::<f32>(if world_size == 2 {
                if is_native_mxfp { max_m * h } else { max_m.min(1024) * h }
            } else {
                max_m.min(8192) * h
            })?,
            d_sp4_x_q4: if sp4_enabled { owned.alloc_typed::<u8>(max_m * h)? } else { std::ptr::null_mut() },
            d_sp4_x_sf: if sp4_enabled { owned.alloc_typed::<u8>(max_m * (h / 32))? } else { std::ptr::null_mut() },
            d_sp4_x_fp8: if sp4_enabled { owned.alloc_typed::<u8>(m_shard * h)? } else { std::ptr::null_mut() },
            d_sp4_x_fp8_sf: if sp4_enabled { owned.alloc_typed::<u8>(((m_shard + 127) & !127) * (((h >> 5) + 3) & !3))? } else { std::ptr::null_mut() },
            d_sp4_shared_out: if sp4_enabled { owned.alloc_typed::<u16>(m_shard * h)? } else { std::ptr::null_mut() },
            d_sp4_swa_tails: if sp4_enabled || world_size == 2 {
                owned.alloc_typed::<u16>(4 * tc.sliding_window * tc.head_dim)?
            } else {
                std::ptr::null_mut()
            },

            d_logits_local: owned.alloc_typed::<f32>(MAX_HEAD_ROWS * vocab_local)?,
            d_argmax_part: owned.alloc_typed::<ValIdPair>((MAX_HEAD_ROWS * 64).max(32 * 64 * 8))?,
            d_argmax_local: owned.alloc_typed::<ValIdPair>(MAX_HEAD_ROWS)?,
            d_global_argmax_ids: owned.alloc_typed::<i32>(MAX_HEAD_ROWS)?,

            win_ring: owned.alloc_zeroed::<u16>(max_slots * local_num_layers * tc.sliding_window * tc.head_dim)?,
            d_kv_page_table,
            pool_ckv_q: owned.alloc_zeroed::<u8>(num_kv_pages * KV_PAGE_SIZE * 256)?,
            pool_ckv_sf: owned.alloc_zeroed::<u8>(num_kv_pages * KV_PAGE_SIZE * 32)?,
            pool_ik_q: owned.alloc_zeroed::<u8>(num_kv_pages * KV_PAGE_SIZE * 64)?,
            pool_ik_sf: owned.alloc_zeroed::<u8>(num_kv_pages * KV_PAGE_SIZE * 4)?,
            carry_ckv: owned.alloc_zeroed::<u16>(4 * max_slots * tc.head_dim)?,
            carry_cgate: owned.alloc_zeroed::<u16>(4 * max_slots * tc.head_dim)?,
            even_ring_ckv: owned.alloc_zeroed::<u16>(4 * max_slots * 16 * tc.head_dim)?,
            even_ring_cgate: owned.alloc_zeroed::<u16>(4 * max_slots * 16 * tc.head_dim)?,
            snap_win_ring: owned.alloc_zeroed::<u16>(max_slots * local_num_layers * MAX_SNAP_SLOTS * tc.head_dim)?,

            d_batch_taps: owned.alloc_typed::<u16>(max_m.min(4096) * 3 * h)?,
            dspark_win_kv: [
                owned.alloc_zeroed::<u16>(max_slots * tc.sliding_window * tc.head_dim)?,
                owned.alloc_zeroed::<u16>(max_slots * tc.sliding_window * tc.head_dim)?,
                owned.alloc_zeroed::<u16>(max_slots * tc.sliding_window * tc.head_dim)?,
            ],
            dspark_chain1_kv: [
                owned.alloc_zeroed::<u16>(4 * tc.dspark_block_size.max(8) * tc.head_dim)?,
                owned.alloc_zeroed::<u16>(4 * tc.dspark_block_size.max(8) * tc.head_dim)?,
                owned.alloc_zeroed::<u16>(4 * tc.dspark_block_size.max(8) * tc.head_dim)?,
            ],
            d_dspark_slot_ids: owned.alloc_typed::<i32>(MAX_HEAD_ROWS)?,
            d_dspark_win_start: owned.alloc_typed::<i32>(MAX_HEAD_ROWS)?,
            d_dspark_win_count: owned.alloc_typed::<i32>(MAX_HEAD_ROWS)?,
            d_dspark_prev_toks: owned.alloc_typed::<i32>(MAX_HEAD_ROWS)?,
            d_dspark_draft_out: owned.alloc_typed::<i32>(MAX_HEAD_ROWS * 10)?,
            d_dspark_conf_out: owned.alloc_typed::<f32>(MAX_HEAD_ROWS * 10)?,
            d_dspark_sample_params: owned.alloc_zeroed::<DsparkSampleParams>(MAX_HEAD_ROWS)?,
            d_dspark_draft_top32: owned.alloc_zeroed::<ValIdPair>(32 * 8 * 32)?,
            d_image_mask: owned.alloc_zeroed::<u8>(max_m)?,
            active_image_mask: std::sync::atomic::AtomicBool::new(false),
            d_lora_rows: owned.alloc_zeroed::<u8>(max_m)?,
            d_lora_part: owned.alloc_typed::<f32>(max_m * 8 * 64)?,
            active_lora: std::sync::atomic::AtomicBool::new(false),
            d_probe_h4: std::ptr::null_mut(),
            owned_ptrs: owned.into_vec(),
        })
    }
}

// SAFETY: Handle owns exclusive CUDA/RDMA/UMA resources moved between threads under engine synchronization.
unsafe impl Send for GpuScratch {}

/// Lightweight host-side CUDA Stream partial-order & Ring-Slot anti-overwrite guard.
/// Tracks monotonic stream clocks, cross-stream event waits, and 3-slot RDMA ring safety
/// during CUDA Graph capture or diagnostic verification (`0` GPU runtime cost once captured).
#[derive(Clone, Debug, Default)]
pub struct StreamOrderGuard {
    stream_seq: Vec<u64>,
    stream_knows: Vec<Vec<u64>>,
    ring_sent: std::collections::VecDeque<(u64, usize, u64)>,
    ring_last: u64,
}

impl StreamOrderGuard {
    pub fn new(num_streams: usize) -> Self {
        Self {
            stream_seq: vec![0; num_streams],
            stream_knows: vec![vec![0; num_streams]; num_streams],
            ring_sent: std::collections::VecDeque::with_capacity(4),
            ring_last: 0,
        }
    }

    pub fn advance(&mut self, stream: usize) -> u64 {
        self.stream_seq[stream] += 1;
        let v = self.stream_seq[stream];
        self.stream_knows[stream][stream] = v;
        v
    }

    pub fn record_event(&self, stream: usize) -> Vec<u64> {
        self.stream_knows[stream].clone()
    }

    pub fn wait_event(&mut self, stream: usize, moment: &[u64]) {
        for (dst, &src) in self.stream_knows[stream].iter_mut().zip(moment.iter()) {
            if src > *dst {
                *dst = src;
            }
        }
    }

    pub fn has_observed(&self, stream: usize, other: usize, seq: u64) -> bool {
        self.stream_knows[stream][other] >= seq
    }

    pub fn verify_graph_rejoined(&self, main_stream: usize, joined_streams: &[usize]) -> Result<()> {
        for &s in joined_streams {
            if s != main_stream && !self.has_observed(main_stream, s, self.stream_seq[s]) {
                bail!(
                    "StreamOrderGuard: main stream {} ended CUDA Graph capture without waiting on side stream {} (seq={})",
                    main_stream,
                    s,
                    self.stream_seq[s]
                );
            }
        }
        Ok(())
    }

    pub fn ring_send(&mut self, stream: usize, ring_slots: usize) -> Result<u64> {
        let seq = self.advance(stream);
        self.ring_last += 1;
        let op_id = self.ring_last;
        if self.ring_sent.len() == ring_slots {
            if let Some((old_op, old_s, old_seq)) = self.ring_sent.pop_front() {
                if !self.has_observed(stream, old_s, old_seq) {
                    bail!(
                        "StreamOrderGuard: ring op {} on stream {} overwrites slot of op {} without waiting on stream {}",
                        op_id,
                        stream,
                        old_op,
                        old_s
                    );
                }
            }
        }
        self.ring_sent.push_back((op_id, stream, seq));
        Ok(op_id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn head_mode_wire_roundtrip() {
        for m in [HeadMode::PrefillOnly, HeadMode::LastLogits, HeadMode::AllRowsArgmax, HeadMode::AllRowsTop64, HeadMode::AllRowsLogits] {
            assert_eq!(HeadMode::from_u8(m as u8).unwrap(), m);
        }
        assert!(HeadMode::from_u8(99).is_err());
    }

    #[test]
    fn yoco_chunk_plan_skips_early_chunks_and_keeps_exact_tail() {
        // Long 64K prefill: chunk 0..16384 is far from tail -> yoco_keep == 0
        let (yk, yswa) = compute_yoco_chunk_plan(0, 16384, 65536, 0);
        assert_eq!(yk, 0);
        assert_eq!(yswa, 65536 - yoco_keep_tokens() as i32);

        // Final chunk touching target_end -> keeps tail tokens
        let keep = yoco_keep_tokens();
        let (yk2, _) = compute_yoco_chunk_plan(49152, 65536, 65536, 0);
        assert_eq!(yk2 as usize, keep);

        // Short prompt <= keep -> disabled (-1, 0)
        let (yk3, yswa3) = compute_yoco_chunk_plan(0, 32, 32, 0);
        assert_eq!((yk3, yswa3), (-1, 0));
    }

    #[test]
    fn will_row_shard_prefill_guards_alignment_and_yoco() {
        assert!(will_row_shard_prefill(true, 0, 16384, 5120, 1152, 0));
        assert!(will_row_shard_prefill(true, 0, 16384, 5120, 1152, 64));
        // Non-128-multiple sh_inter_local (e.g., TP4 576) cleanly declines TP2 row-shard
        assert!(!will_row_shard_prefill(true, 0, 16384, 5120, 576, 0));
        assert!(!will_row_shard_prefill(false, 0, 16384, 5120, 1152, 0));
        assert!(!will_row_shard_prefill(true, 0, 128, 5120, 1152, 0));
    }

    #[test]
    fn stream_order_guard_detects_missing_join_and_ring_overwrite() {
        let mut g = StreamOrderGuard::new(2);
        let _ = g.advance(0);
        let ev0 = g.record_event(0);
        g.wait_event(1, &ev0);
        let _ = g.advance(1);
        // Main stream 0 has NOT waited on side stream 1 -> must error
        assert!(g.verify_graph_rejoined(0, &[0, 1]).is_err());
        let ev1 = g.record_event(1);
        g.wait_event(0, &ev1);
        assert!(g.verify_graph_rejoined(0, &[0, 1]).is_ok());

        // Ring-3 overwrite check across streams
        let mut rg = StreamOrderGuard::new(2);
        rg.ring_send(1, 3).unwrap();
        rg.ring_send(0, 3).unwrap();
        rg.ring_send(0, 3).unwrap();
        // Op 4 on stream 0 overwrites op 1 (stream 1) without waiting -> error
        assert!(rg.ring_send(0, 3).is_err());
        let ev_r1 = rg.record_event(1);
        rg.wait_event(0, &ev_r1);
        assert!(rg.ring_send(0, 3).is_ok());
    }
}
