use anyhow::{bail, Result};
use serde::Deserialize;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Deserialize)]
pub struct RopeScaling {
    pub factor: f32,
    pub beta_fast: f32,
    pub beta_slow: f32,
    pub original_max_position_embeddings: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TextConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub moe_intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub q_lora_rank: usize,
    pub o_lora_rank: usize,
    pub o_groups: usize,
    pub swiglu_limit: f32,
    pub rms_norm_eps: f32,
    pub max_position_embeddings: usize,
    pub rope_theta: f32,
    pub rope_scaling: RopeScaling,
    pub n_routed_experts: usize,
    pub n_shared_experts: usize,
    pub num_experts_per_tok: usize,
    pub norm_topk_prob: bool,
    pub routed_scaling_factor: f32,
    pub sliding_window: usize,
    pub compress_ratios: Vec<usize>,
    pub compress_rope_theta: f32,
    pub kv_source_layer_ids: Vec<usize>,
    pub index_source_layer_ids: Vec<usize>,
    pub index_n_heads: usize,
    pub index_head_dim: usize,
    pub index_topk: usize,
    pub candidate_source_layer_id: usize,
    pub candidate_topk_blocks: usize,
    pub candidate_block_size: usize,
    pub hc_mult: usize,
    pub hc_sinkhorn_iters: usize,
    pub hc_eps: f32,
    pub engram_layer_ids: Vec<usize>,
    pub engram_num_embeddings: Vec<usize>,
    pub engram_max_ngram_size: usize,
    pub engram_vocab_size: usize,
    pub engram_n_heads: usize,
    pub engram_head_dim: usize,
    pub engram_pad_token_id: usize,
    pub engram_compressed_vocab_size: usize,
    #[serde(default = "default_num_mtp")]
    pub num_nextn_predict_layers: usize,
    #[serde(default = "default_dspark_blk")]
    pub dspark_block_size: usize,
    #[serde(default = "default_dspark_noise")]
    pub dspark_noise_token_id: i32,
    #[serde(default = "default_dspark_taps")]
    pub dspark_target_layer_ids: Vec<usize>,
    #[serde(default = "default_dspark_mk_rank")]
    pub dspark_markov_rank: usize,
    #[serde(default = "default_dspark_exp")]
    pub dspark_n_routed_experts: usize,
    #[serde(default = "default_dspark_topk")]
    pub dspark_num_experts_per_tok: usize,
}

fn default_num_mtp() -> usize { 3 }
fn default_dspark_blk() -> usize { 5 }
fn default_dspark_noise() -> i32 { 128799 }
fn default_dspark_taps() -> Vec<usize> { vec![37, 38, 39] }
fn default_dspark_mk_rank() -> usize { 256 }
fn default_dspark_exp() -> usize { 128 }
fn default_dspark_topk() -> usize { 3 }

#[derive(Debug, Clone, Deserialize)]
pub struct VisionConfig {
    pub num_hidden_layers: usize,
    pub hidden_size: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
    pub patch_size: usize,
    #[serde(default = "default_vision_rope")]
    pub rope_theta: f32,
    #[serde(default = "default_vision_ds")]
    pub downsample_ratio: usize,
    #[serde(default = "default_vision_max_tok")]
    pub max_image_tokens: usize,
    #[serde(default = "default_vision_min_px")]
    pub min_pixels: usize,
    #[serde(default)]
    pub max_wh_ratio: Option<f64>,
}

fn default_vision_rope() -> f32 { 10000.0 }
fn default_vision_ds() -> usize { 3 }
fn default_vision_max_tok() -> usize { 1024 }
fn default_vision_min_px() -> usize { 295936 }
fn default_image_tok_id() -> i32 { 129264 }

#[derive(Debug, Clone, Deserialize)]
pub struct ModelConfig {
    pub bos_token_id: i32,
    pub eos_token_id: i32,
    pub pad_token_id: i32,
    #[serde(default = "default_image_tok_id")]
    pub image_token_id: i32,
    pub text_config: TextConfig,
    #[serde(default)]
    pub vision_config: Option<VisionConfig>,
}

/// Generic balanced partition `(start, count)` of `total` items across `world_size` ranks.
/// Works for arbitrary `world_size >= 1` (`TP=1/2/4/8`, `EP=1/2/4/8`) with zero panics.
pub fn shard_range(total: usize, rank: usize, world_size: usize) -> Result<(usize, usize)> {
    if world_size == 0 {
        bail!("world_size must be >= 1, got 0");
    }
    if rank >= world_size {
        bail!("rank {} out of bounds for world_size {}", rank, world_size);
    }
    let base = total / world_size;
    let rem = total % world_size;
    let start = rank * base + rank.min(rem);
    let count = base + usize::from(rank < rem);
    Ok((start, count))
}

impl ModelConfig {
    pub fn load(model_dir: &Path) -> Result<Self> {
        let raw = fs::read_to_string(model_dir.join("config.json"))?;
        let cfg: ModelConfig = serde_json::from_str(&raw)?;
        Ok(cfg)
    }

    /// Generic EP partition of routed experts across `world_size` ranks (`1, 2, 4, 8, ...`).
    pub fn expert_range(&self, rank: usize, world_size: usize) -> Result<(usize, usize)> {
        shard_range(self.text_config.n_routed_experts, rank, world_size)
    }

    /// Generic EP partition of D-Spark MTP routed experts across `world_size` ranks.
    pub fn dspark_expert_range(&self, rank: usize, world_size: usize) -> Result<(usize, usize)> {
        shard_range(self.text_config.dspark_n_routed_experts, rank, world_size)
    }

    /// Convenience 2-rank expert partition returning `Result` (never panics).
    pub fn ep2_expert_range(&self, rank: usize) -> Result<(usize, usize)> {
        self.expert_range(rank, 2)
    }

    /// Convenience 2-rank D-Spark expert partition returning `Result` (never panics).
    pub fn dspark_ep2_expert_range(&self, rank: usize) -> Result<(usize, usize)> {
        self.dspark_expert_range(rank, 2)
    }

    pub fn kv_src_idx(&self, layer_id: usize) -> i32 {
        let mut idx = -1i32;
        for (i, &src) in self.text_config.kv_source_layer_ids.iter().enumerate() {
            if layer_id >= src {
                idx = i as i32;
            }
        }
        idx
    }

    pub fn is_kv_src(&self, layer_id: usize) -> bool {
        self.text_config.kv_source_layer_ids.contains(&layer_id)
    }

    pub fn is_index_src(&self, layer_id: usize) -> bool {
        self.text_config.index_source_layer_ids.contains(&layer_id)
    }

    pub fn engram_idx(&self, layer_id: usize) -> Option<usize> {
        self.text_config.engram_layer_ids.iter().position(|&l| l == layer_id)
    }

    /// Compute YaRN inverse frequencies `[rope_dim / 2]` matching DeepSeek-V4.1-Flash-1214 golden spec.
    pub fn compute_rope_inv_freqs(&self, compressed: bool) -> Vec<f32> {
        let tc = &self.text_config;
        let dim = tc.qk_rope_head_dim;
        let base = if compressed { tc.compress_rope_theta } else { tc.rope_theta } as f64;
        let orig_len = if compressed {
            tc.rope_scaling.original_max_position_embeddings as f64
        } else {
            0.0
        };
        let factor = tc.rope_scaling.factor as f64;
        let beta_fast = tc.rope_scaling.beta_fast as f64;
        let beta_slow = tc.rope_scaling.beta_slow as f64;

        let half = dim / 2;
        let mut freqs = vec![0.0f32; half];
        for (i, slot) in freqs.iter_mut().enumerate() {
            let mut f = 1.0 / base.powf((2 * i) as f64 / dim as f64);
            if orig_len > 0.0 {
                let corrected = |rot: f64| -> f64 {
                    (dim as f64) * (orig_len / (rot * 2.0 * std::f64::consts::PI)).ln()
                        / (2.0 * base.ln())
                };
                let low = corrected(beta_fast).floor().max(0.0);
                let high = corrected(beta_slow).ceil().min((dim - 1) as f64);
                let ramp = (((i as f64) - low) / (high - low).max(1e-3)).clamp(0.0, 1.0);
                let smooth = 1.0 - ramp;
                f = (f / factor) * (1.0 - smooth) + f * smooth;
            }
            *slot = f as f32;
        }
        freqs
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_config() -> ModelConfig {
        ModelConfig {
            bos_token_id: 0,
            eos_token_id: 1,
            pad_token_id: 2,
            image_token_id: 129264,
            text_config: TextConfig {
                vocab_size: 129280,
                hidden_size: 5120,
                moe_intermediate_size: 2304,
                num_hidden_layers: 40,
                num_attention_heads: 64,
                num_key_value_heads: 1,
                head_dim: 512,
                qk_rope_head_dim: 64,
                q_lora_rank: 1536,
                o_lora_rank: 512,
                o_groups: 8,
                swiglu_limit: 7.0,
                rms_norm_eps: 1e-6,
                max_position_embeddings: 1048576,
                rope_theta: 10000.0,
                rope_scaling: RopeScaling {
                    factor: 16.0,
                    beta_fast: 32.0,
                    beta_slow: 1.0,
                    original_max_position_embeddings: 4096,
                },
                n_routed_experts: 384,
                n_shared_experts: 1,
                num_experts_per_tok: 6,
                norm_topk_prob: true,
                routed_scaling_factor: 1.5,
                sliding_window: 128,
                compress_ratios: vec![2; 40],
                compress_rope_theta: 10000.0,
                kv_source_layer_ids: vec![2, 8, 14, 20],
                index_source_layer_ids: vec![2, 8, 14, 20, 24, 28, 32, 36],
                index_n_heads: 32,
                index_head_dim: 128,
                index_topk: 512,
                candidate_source_layer_id: 20,
                candidate_topk_blocks: 2048,
                candidate_block_size: 8,
                hc_mult: 4,
                hc_sinkhorn_iters: 20,
                hc_eps: 1e-6,
                engram_layer_ids: vec![1, 14],
                engram_num_embeddings: vec![1000, 1000],
                engram_max_ngram_size: 3,
                engram_vocab_size: 129280,
                engram_n_heads: 24,
                engram_head_dim: 256,
                engram_pad_token_id: 2,
                engram_compressed_vocab_size: 64000,
                num_nextn_predict_layers: 3,
                dspark_block_size: 5,
                dspark_noise_token_id: 128799,
                dspark_target_layer_ids: vec![37, 38, 39],
                dspark_markov_rank: 256,
                dspark_n_routed_experts: 128,
                dspark_num_experts_per_tok: 3,
            },
            vision_config: None,
        }
    }

    #[test]
    fn shard_range_works_for_tp1_tp2_tp4_tp8_and_rejects_invalid() {
        assert_eq!(shard_range(384, 0, 1).unwrap(), (0, 384));
        assert_eq!(shard_range(384, 0, 2).unwrap(), (0, 192));
        assert_eq!(shard_range(384, 1, 2).unwrap(), (192, 192));
        assert_eq!(shard_range(384, 3, 4).unwrap(), (288, 96));
        assert_eq!(shard_range(384, 7, 8).unwrap(), (336, 48));
        // Uneven remainder distributes cleanly across lower ranks
        assert_eq!(shard_range(10, 0, 4).unwrap(), (0, 3));
        assert_eq!(shard_range(10, 1, 4).unwrap(), (3, 3));
        assert_eq!(shard_range(10, 2, 4).unwrap(), (6, 2));
        assert_eq!(shard_range(10, 3, 4).unwrap(), (8, 2));
        assert!(shard_range(384, 2, 2).is_err());
        assert!(shard_range(384, 0, 0).is_err());
    }

    #[test]
    fn expert_ranges_never_panic_on_rank_gt_1() {
        let cfg = sample_config();
        assert_eq!(cfg.expert_range(2, 4).unwrap(), (192, 96));
        assert_eq!(cfg.dspark_expert_range(3, 4).unwrap(), (96, 32));
        assert!(cfg.ep2_expert_range(2).is_err());
        assert!(cfg.dspark_ep2_expert_range(5).is_err());
    }

    #[test]
    fn expert_ranges_partition_all_experts_disjointly_for_tp1_tp2_tp4_tp8() {
        let cfg = sample_config();
        for ws in [1usize, 2, 4, 8] {
            let mut cursor = 0usize;
            for r in 0..ws {
                let (st, cnt) = cfg.expert_range(r, ws).unwrap();
                assert_eq!(st, cursor);
                cursor += cnt;
            }
            assert_eq!(cursor, cfg.text_config.n_routed_experts);
        }
    }

    #[test]
    fn dspark_expert_ranges_partition_disjointly_for_tp1_tp2_tp4_tp8() {
        let cfg = sample_config();
        for ws in [1usize, 2, 4, 8] {
            let mut cursor = 0usize;
            for r in 0..ws {
                let (st, cnt) = cfg.dspark_expert_range(r, ws).unwrap();
                assert_eq!(st, cursor);
                cursor += cnt;
            }
            assert_eq!(cursor, cfg.text_config.dspark_n_routed_experts);
        }
    }

    #[test]
    fn engram_idx_only_maps_configured_layers() {
        let cfg = sample_config();
        assert_eq!(cfg.engram_idx(1), Some(0));
        assert_eq!(cfg.engram_idx(14), Some(1));
        assert_eq!(cfg.engram_idx(0), None);
        assert_eq!(cfg.engram_idx(39), None);
    }

    #[test]
    fn kv_src_and_engram_layer_mapping_matches_1214() {
        let cfg = sample_config();
        assert_eq!(cfg.kv_src_idx(0), -1);
        assert_eq!(cfg.kv_src_idx(2), 0);
        assert_eq!(cfg.kv_src_idx(7), 0);
        assert_eq!(cfg.kv_src_idx(8), 1);
        assert_eq!(cfg.kv_src_idx(14), 2);
        assert_eq!(cfg.kv_src_idx(39), 3);
        assert_eq!(cfg.engram_idx(1), Some(0));
        assert_eq!(cfg.engram_idx(14), Some(1));
        assert_eq!(cfg.engram_idx(20), None);
    }

    #[test]
    fn rope_inv_freqs_monotonic_and_yarn_scaled() {
        let cfg = sample_config();
        let base = cfg.compute_rope_inv_freqs(false);
        let comp = cfg.compute_rope_inv_freqs(true);
        assert_eq!(base.len(), 32);
        assert_eq!(comp.len(), 32);
        assert!((base[0] - 1.0).abs() < 1e-6);
        assert!(base[0] > base[31]);
        assert!(comp[31] < base[31]);
    }
}
