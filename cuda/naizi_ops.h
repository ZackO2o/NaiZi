#pragma once
#include <stdint.h>
#include <stddef.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#ifdef __cplusplus
extern "C" {
#endif

//---- Device / LUT management ----
int mz_init_luts_on_current_device(void);

//---- FP8 E4M3 + UE8M0 Block-[32,32] Linear Ops ----
int mz_fp8_linear_bf16(
    cublasHandle_t cublas,
    const void* x_bf16,
    const uint8_t* w_fp8,
    const uint8_t* w_scale,
    void* y_bf16,
    void* scratch_bf16,
    int M, int N, int K,
    int out_f32,
    int accum_f32,
    cudaStream_t stream
);

int mz_bf16_linear(
    cublasHandle_t cublas,
    const void* x_bf16,
    const void* w_bf16,
    void* y_out,
    int M, int N, int K,
    int out_f32,
    cudaStream_t stream
);

int dgx_bf16_mma_binv_linear(
    const void* x_bf16,
    const void* w_bf16,
    void* y_out,
    int M, int N, int K,
    int out_bf16,
    cudaStream_t stream
);

int mz_act_quant_dequant_fp4_bf16(void* x_bf16, int M, int K, int block_size, int use_e4m3_scale, cudaStream_t stream);

//---- Norm, mHC Sinkhorn-20, Engram, RoPE, Router, SwiGLU ----
int mz_rmsnorm_bf16(const void* x_bf16, const void* w_bf16, void* y_bf16, int M, int D, float eps, cudaStream_t stream);

int mz_prepack_hc_fn_bf16(const float* hc_fn_f32, int H, cudaStream_t stream);

int mz_mhc_sinkhorn20_bf16(
    cublasHandle_t cublas,
    const void* h4_bf16, const float* hc_fn_f32, const float* hc_scale_f32, const float* hc_base_f32,
    float* scratch_mix_25,     //[M * 25] FP32 scratch (24 dots + 1 sum_sq)
    float* out_pre, float* out_post, float* out_comb,
    int M, int H, float rms_eps, float hc_eps, int iters, cudaStream_t stream
);

int mz_mhc_pre_collapse_rmsnorm_bf16(
    const void* h4_bf16, const float* pre_mix, const void* norm_w_bf16, void* out_bf16,
    int M, int H, float eps, cudaStream_t stream
);

//Fused mHC Sinkhorn-20 + Pre-Collapse RMSNorm (1 single pass over h4 for M >= 32!)
int mz_mhc_sinkhorn20_pre_rmsnorm_bf16(
    cublasHandle_t cublas,
    const void* h4_bf16,
    const float* hc_fn_f32, const float* hc_scale_f32, const float* hc_base_f32,
    float* scratch_mix_25,
    float* out_pre_next, float* out_post, float* out_comb,
    const float* in_pre_cur, const void* norm_w_bf16, void* out_x_norm_bf16,
    int M, int H, float rms_eps, float hc_eps, int iters, cudaStream_t stream
);

int mz_mhc_post_combine_bf16(
    const void* residual_h4, const void* sub_out_bf16, const float* post_mix, const float* comb_mix,
    void* out_h4, int M, int H, cudaStream_t stream
);

int mz_engram_gate_add_bf16(
    void* h4_bf16, const void* kv_25600_bf16, const void* q_weight_bf16, const void* k_weight_bf16,
    int M, int H, float eps, cudaStream_t stream
);
int mz_engram_gate_add_split_bf16(
    void* h4_bf16, const void* kv_lo_bf16, const void* kv_hi_bf16,
    const void* q_weight_bf16, const void* k_weight_bf16,
    int M, int H, float eps, cudaStream_t stream
);
int mz_engram_gate_add_split4_bf16(
    void* h4_bf16, const void* kv_all_bf16,
    const void* q_weight_bf16, const void* k_weight_bf16,
    int M, int H, float eps, cudaStream_t stream
);

int mz_apply_rope_yarn_bf16(
    void* x_bf16, const int32_t* positions, const float* inv_freqs,
    int M, int num_heads, int head_dim, int rope_dim, int inverse, cudaStream_t stream
);

int mz_apply_rope_cpos_bf16(
    void* x_bf16, const int32_t* emit_cpos, const float* inv_freqs,
    int M, int head_dim, int rope_dim, int ratio, cudaStream_t stream
);

int mz_moe_router_sqrtsoftplus_topk6(
    cublasHandle_t cublas,
    const void* x_bf16, const void* gate_w_bf16, const float* gate_bias,
    float* scratch_logits_f32, //[M * num_experts] FP32 scratch
    int32_t* out_ids, float* out_weights,
    int M, int H, int num_experts, int topk, float route_scale, cudaStream_t stream
);

int mz_moe_router_sqrtsoftplus_topk6_vl(
    cublasHandle_t cublas,
    const void* x_bf16, const void* gate_w_bf16, const float* gate_bias,
    const float* gate_bias_vl, const uint8_t* image_mask,
    float* scratch_logits_f32,
    int32_t* out_ids, float* out_weights,
    int M, int H, int num_experts, int topk, float route_scale, int allow_prune, cudaStream_t stream
);

//Layer-Protected Energy-Proportional Top-P Router (allow_prune=0 keeps L0/L1/L14/L38/L39 at 100% Top-6!)
int mz_moe_router_sqrtsoftplus_topk6_ex(
    cublasHandle_t cublas,
    const void* x_bf16, const void* gate_w_bf16, const float* gate_bias,
    float* scratch_logits_f32,
    int32_t* out_ids, float* out_weights,
    int M, int H, int num_experts, int topk, float route_scale, int allow_prune, cudaStream_t stream
);

int mz_clamped_swiglu_bf16(const void* gate_bf16, const void* up_bf16, void* out_bf16, int num_elems, float limit, cudaStream_t stream);

int mz_expand_embed_mhc4_bf16(const void* emb_bf16, void* out_h4_bf16, float* out_pre_mix, int M, int H, cudaStream_t stream);

//---- CSA2 Attention & KV Cache Ops ----
int mz_csa2_tree_init(int num_layers);
int mz_csa2_tree_set(
    int active, int slot_id, int base_pos, int k_a, int k_b,
    const uint32_t* mask_16, const int32_t* b_idx_16,
    cudaStream_t stream
);
int mz_csa2_tree_b_commit_bf16(
    void* win_ring_bf16,
    const int32_t* kv_page_table,
    uint8_t* pool_ckv_q, uint8_t* pool_ckv_sf,
    uint8_t* pool_ik_q, uint8_t* pool_ik_sf,
    void* even_ring_ckv_bf16, void* even_ring_cgate_bf16,
    void* carry_ckv_bf16, void* carry_cgate_bf16,
    int slot_id, int base_pos, int b_offset, int k_b_acc, int new_len,
    int num_layers, int max_slots, int max_pages,
    cudaStream_t stream
);

int mz_kv_win_commit_bf16(
    const void* kv_win_bf16, const int32_t* slot_ids, const int32_t* positions,
    void* win_ring_bf16, int M, int layer_id, int num_layers, cudaStream_t stream
);

int mz_csa2_compress_pool_bf16(
    const void* ckv_bf16, const void* cgate_bf16, const void* norm_w_bf16,
    const int32_t* slot_ids, const int32_t* positions,
    void* carry_ckv_bf16, void* carry_cgate_bf16,
    void* even_ring_ckv_bf16, void* even_ring_cgate_bf16,
    void* out_latent_bf16, int32_t* out_emit_cpos,
    int M, int kv_src_idx, int ratio, float eps, cudaStream_t stream
);

int mz_csa2_commit_compressed_kv_bf16(
    const void* latent_bf16, const int32_t* slot_ids, const int32_t* emit_cpos,
    void* comp_kv_cache, int M, int kv_src_idx, int max_comp_len, cudaStream_t stream
);

int mz_csa2_commit_index_k_bf16(
    const void* index_k_bf16, const int32_t* slot_ids, const int32_t* emit_cpos,
    void* index_k_cache, int M, int kv_src_idx, int max_comp_len, cudaStream_t stream
);

//L0 Bit-Exact Physically Packed FP4 Shared Paged 1M-Context KV Pool (288B comp_kv + 68B index_k!)
int mz_csa2_ik_norm_rope_fp4_commit_bf16(
    const void* ik_bf16, const void* k_norm_bf16,
    const int32_t* slot_ids, const int32_t* emit_cpos, const float* inv_freqs,
    const int32_t* kv_page_table, uint8_t* pool_ik_q, uint8_t* pool_ik_sf,
    int M, int kv_src_idx, int max_comp_len, int max_pages, int ratio,
    float rms_eps, cudaStream_t stream
);

int mz_csa2_kv_rope_fp4_commit_bf16(
    const void* latent_bf16,
    const int32_t* slot_ids, const int32_t* emit_cpos, const float* inv_freqs,
    const int32_t* kv_page_table, uint8_t* pool_ckv_q, uint8_t* pool_ckv_sf,
    int M, int kv_src_idx, int max_comp_len, int max_pages, int ratio,
    cudaStream_t stream
);

//1-Kernel GPU Gather/Scatter Paged FP4 KV Pack & Unpack (eliminates 5,120 serial cudaMemcpyAsync!)
int mz_kv_pack_paged_fp4(
    const int32_t* kv_page_table,
    const uint8_t* pool_ckv_q, const uint8_t* pool_ckv_sf,
    const uint8_t* pool_ik_q,  const uint8_t* pool_ik_sf,
    uint8_t* dst_staging_dev,
    int slot_id, int max_pages,
    int cl0, int cl1, int cl2, int cl3,
    cudaStream_t stream
);

int mz_kv_unpack_paged_fp4(
    const int32_t* kv_page_table,
    uint8_t* pool_ckv_q, uint8_t* pool_ckv_sf,
    uint8_t* pool_ik_q,  uint8_t* pool_ik_sf,
    const uint8_t* src_staging_dev,
    int slot_id, int max_pages,
    int cl0, int cl1, int cl2, int cl3,
    cudaStream_t stream
);

int mz_csa2_iota_topk_i32(
    const int32_t* positions,
    int32_t* out_topk_idxs,
    int M, int max_comp_len, int ratio, int index_topk, cudaStream_t stream
);

int mz_csa2_indexer_topk_qrope_bf16(
    const void* iq_bf16, const void* iw_bf16,
    const int32_t* kv_page_table, const uint8_t* pool_ik_q, const uint8_t* pool_ik_sf,
    const int32_t* slot_ids, const int32_t* positions, const float* inv_freqs,
    float* scratch_scores_f32,
    int32_t* out_topk_idxs, uint8_t* cand_mask,
    int M, int kv_src_idx, int max_comp_len, int max_pages, int score_stride, int ratio,
    int index_topk, int is_cand_src, int use_cand_mask,
    int cand_topk_blocks, int cand_block_size, cudaStream_t stream
);

int mz_csa2_indexer_topk_bf16(
    const void* iq_bf16, const void* iw_bf16,
    const int32_t* kv_page_table, const uint8_t* pool_ik_q, const uint8_t* pool_ik_sf,
    const int32_t* slot_ids, const int32_t* positions,
    float* scratch_scores_f32, //[M * score_stride] FP32 scratch (fixed 64 MiB even at 1M ctx!)
    int32_t* out_topk_idxs, uint8_t* cand_mask,
    int M, int kv_src_idx, int max_comp_len, int max_pages, int score_stride, int ratio,
    int index_topk, int is_cand_src, int use_cand_mask,
    int cand_topk_blocks, int cand_block_size, cudaStream_t stream
);

int mz_csa2_flash_attn_bf16(
    const void* q_bf16, const void* kv_win_cur, const void* win_ring_bf16,
    const int32_t* kv_page_table, const uint8_t* pool_ckv_q, const uint8_t* pool_ckv_sf,
    const int32_t* topk_idxs, const float* attn_sink,
    const int32_t* slot_ids, const int32_t* positions, const float* inv_freqs,
    void* out_bf16, int M, int H_local, int layer_id, int num_layers,
    int kv_src_idx, int max_comp_len, int max_pages, int ratio, int index_topk, int swa_window,
    int swa_min_pos, cudaStream_t stream
);

int mz_csa2_flash_attn_qrope_bf16(
    const void* q_bf16, const void* kv_win_cur, const void* win_ring_bf16,
    const int32_t* kv_page_table, const uint8_t* pool_ckv_q, const uint8_t* pool_ckv_sf,
    const int32_t* topk_idxs, const float* attn_sink,
    const int32_t* slot_ids, const int32_t* positions, const float* inv_freqs,
    void* out_bf16, int M, int H_local, int layer_id, int num_layers,
    int kv_src_idx, int max_comp_len, int max_pages, int ratio, int index_topk, int swa_window,
    int swa_min_pos, int fuse_q_rope, cudaStream_t stream
);

int mz_csa2_flash_attn_sp4_mxfp8_woa(
    const void* q_bf16, const void* kv_win_cur, const void* win_ring_bf16,
    const int32_t* kv_page_table, const uint8_t* pool_ckv_q, const uint8_t* pool_ckv_sf,
    const int32_t* topk_idxs, const float* attn_sink,
    const int32_t* slot_ids, const int32_t* positions, const float* inv_freqs,
    void* out_woa_mxfp8_packed, int M, int layer_id, int num_layers,
    int kv_src_idx, int max_comp_len, int max_pages, int ratio, int index_topk, int swa_window,
    int swa_min_pos, int fuse_q_rope, cudaStream_t stream
);

//+ Fused CSA2 Attention (Paged Packed FP4 KV) + Q-RoPE + wo_a Pre-Hadamard + NVFP4 Quantization!
int mz_csa2_flash_attn_fused_woa_bf16(
    const void* q_bf16, const void* kv_win_cur, const void* win_ring_bf16,
    const int32_t* kv_page_table, const uint8_t* pool_ckv_q, const uint8_t* pool_ckv_sf,
    const int32_t* topk_idxs, const float* attn_sink,
    const int32_t* slot_ids, const int32_t* positions, const float* inv_freqs,
    const void* const* woa_suh_ptrs,
    void* out_woa_nvf4_packed, int M, int H_local, int layer_id, int num_layers,
    int kv_src_idx, int max_comp_len, int max_pages, int ratio, int index_topk, int swa_window,
    int swa_min_pos, int fuse_q_rope, cudaStream_t stream
);

//SP=2 Co-Resident 64-Head MQA (grid=(2, M_eff)): half0 & half1 sit on the SAME SM for 100% L2 KV hit!
int mz_csa2_flash_attn_fused_woa_sp2_bf16(
    const void* q0_bf16, const void* q1_bf16,
    const void* kv_win_cur, const void* win_ring_bf16,
    const int32_t* kv_page_table, const uint8_t* pool_ckv_q, const uint8_t* pool_ckv_sf,
    const int32_t* topk_idxs, const float* attn_sink0, const float* attn_sink1,
    const int32_t* slot_ids, const int32_t* positions, const float* inv_freqs,
    const void* const* woa_suh_ptrs0, const void* const* woa_suh_ptrs1,
    void* out_woa0_nvf4_packed, void* out_woa1_nvf4_packed,
    int M, int layer_id, int num_layers,
    int kv_src_idx, int max_comp_len, int max_pages, int ratio, int index_topk, int swa_window,
    int swa_min_pos, int fuse_q_rope, cudaStream_t stream
);

//---- DSpark 5-Token Speculative Decoding & Exact KV Rollback ----
int mz_capture_mhc_mean_tap_bf16(
    const void* h4_bf16, void* batch_taps_bf16,
    int M, int tap_idx, int H, cudaStream_t stream
);

int mz_qkv_half_unpack_norm_rope_bf16(
    const void* qkv_lo_bf16, const void* qkv_hi_bf16,
    const void* q_norm_bf16, const void* kv_norm_bf16,
    const int32_t* positions, const float* freqs32,
    void* qr_out_bf16, void* kv_out_bf16,
    int M, int n_qa, float eps, cudaStream_t stream
);

int mz_qkv_split4_unpack_norm_rope_bf16(
    const void* qkv_4rank_bf16,
    const void* q_norm_bf16, const void* kv_norm_bf16,
    const int32_t* positions, const float* freqs32,
    void* qr_out_bf16, void* kv_out_bf16,
    int M, int n_qa, float eps, cudaStream_t stream
);

int mz_dspark_kv_norm_rope_qdq_scatter_bf16(
    void* kv_bf16, const void* kv_norm_bf16,
    const int32_t* positions, const float* freqs32,
    const int32_t* slot_ids, void* win_kv_pool_bf16,
    int N, float eps, cudaStream_t stream
);

int mz_dspark_bidir_flash_attn_bf16(
    const void* q_local_bf16, const void* win_kv_pool_bf16,
    const int32_t* slot_ids, const int32_t* win_start, const int32_t* win_count,
    const void* chain1_kv_bf16,
    const void* draft_kv_bf16, const float* attn_sink,
    const int32_t* draft_positions, const float* freqs32,
    void* o_local_bf16, int B, int blk, int H_local, cudaStream_t stream
);

int mz_argmax_rows_f32(
    const float* logits_f32,
    void* part_scratch,
    void* out_pairs_8b,
    int M, int V_local, int vocab_off, cudaStream_t stream
);

int mz_top64_rows_f32(
    const float* logits_f32,
    void* out_pairs_8b,
    int M, int V_local, int vocab_off, cudaStream_t stream
);

int mz_spec_win_ring_snapshot_bf16(
    const void* win_ring_bf16, void* snap_ring_bf16,
    int slot_id, int base_pos, int snap_cnt, int num_layers, cudaStream_t stream
);

int mz_spec_win_ring_restore_bf16(
    const void* snap_ring_bf16, void* win_ring_bf16,
    int slot_id, int base_pos, int new_len, int restore_cnt, int num_layers, cudaStream_t stream
);

int mz_compact_blk_rows_bf16(
    const void* src_bf16, void* dst_bf16,
    int B, int blk, int K, int row_elems, cudaStream_t stream
);

int mz_spec_carry_restore_bf16(
    const void* even_ring_ckv, const void* even_ring_cgate,
    void* carry_ckv, void* carry_cgate,
    int slot_id, int max_slots, int new_len, cudaStream_t stream
);

#ifdef __cplusplus
}
#endif
