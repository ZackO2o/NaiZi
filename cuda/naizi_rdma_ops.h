#pragma once
#include <stdint.h>
#include <stddef.h>
#include <cuda_runtime.h>

#ifdef __cplusplus
extern "C" {
#endif

//Cache-line isolated control block inside coherent GB10 UMA pinned memory.
//Shared directly between GPU SMs (via cudaHostGetDevicePointer) and the
//Cortex-X925 Rust RDMA poller thread with ZERO cudaMemcpy!
typedef struct __attribute__((aligned(64))) {
    volatile uint32_t gpu_req_seq;     //GPU writes (st.release.sys) after tx_buf[slot] is ready
    volatile uint32_t gpu_req_elems;   //BF16 element count for this AllReduce
    volatile uint64_t gpu_req_tx_off;  //UINT64_MAX = legacy tx0/tx1[slot], else zero-copy byte offset in UMA MR!
    uint32_t _pad0[12];
    volatile uint32_t rdma_done_seq;   //Rust RDMA poller writes (Release) after rx_buf[slot] arrived
    uint32_t _pad1[15];
    uint32_t gpu_seq_counter;          //GPU-local monotonic counter (CUDA Graph safe!)
    uint32_t _pad2[15];
} naizi_rdma_ctrl_t;

//Allocate pinned coherent UMA buffer mapped into both host/NIC and GPU VA space.
int naizi_uma_alloc_mapped(size_t bytes, void** out_host_ptr, void** out_dev_ptr);
int naizi_uma_free_mapped(void* host_ptr);

//Zero-copy Dual-Rail RDMA AllReduce (BF16) on GB10 UMA.
//- Small/medium payloads (num_elems <= 40960, i.e., M <= 8 @ H=5120):
//  Single-block fused Stage -> st.release.sys -> spin ld.acquire.sys -> BF162 Add!
//  100% CUDA Graph captureable, single kernel launch!
//- Large payloads (num_elems > 40960, Prefill):
//  Multi-block Stage -> 1-thread Signal+Wait -> Multi-block BF162 Add (saturates 273 GB/s).
int naizi_rdma_allreduce_bf16(
    const void* local_in_bf16,
    void* tx_buf0_dev,
    void* tx_buf1_dev,
    const void* rx_buf0_dev,
    const void* rx_buf1_dev,
    naizi_rdma_ctrl_t* ctrl_dev,
    void* out_bf16,
    uint32_t num_elems,
    cudaStream_t stream
);

int naizi_rdma_allreduce_mhc_post(
    const void* local_in,
    int input_is_f32,
    const void* residual_h4_bf16,
    const float* post_mix,
    const float* comb_mix,
    void* tx_buf0_dev,
    void* tx_buf1_dev,
    const void* rx_buf0_dev,
    const void* rx_buf1_dev,
    naizi_rdma_ctrl_t* ctrl_dev,
    void* out_h4_bf16,
    void* tmp_sub_bf16,
    int M, int H,
    cudaStream_t stream
);

//Fused RDMA AllReduce + mHC Post-Combine + NEXT Sub-Layer mHC Sinkhorn-20 + Pre-Collapse RMSNorm!
//Eliminates writing & immediately re-reading 335 MB h4_nxt across 75/80 sub-layers (-25.1 GB DRAM/chunk)!
int naizi_rdma_allreduce_mhc_post_and_next_pre(
    const void* local_in,
    int input_is_f32,
    const void* residual_h4_bf16,
    const float* post_mix,
    const float* comb_mix,
    void* tx_buf0_dev,
    void* tx_buf1_dev,
    const void* rx_buf0_dev,
    const void* rx_buf1_dev,
    naizi_rdma_ctrl_t* ctrl_dev,
    void* out_h4_bf16,
    const float* next_hc_fn,
    const float* next_hc_scale,
    const float* next_hc_base,
    float* out_pre_next,
    float* out_post_next,
    float* out_comb_next,
    const float* in_pre_cur,
    const void* next_norm_w_bf16,
    void* out_x_norm_bf16,
    int M, int H,
    float rms_eps, float hc_eps, int iters,
    cudaStream_t stream
);

//Fused Ping-Pong Pipelined CX-7 RDMA AllReduce + Engram GateAdd (L1 & L14)!
//Eliminates 1.68 GB DRAM roundtrip of d_engram_kv[M, 25600] & hides 87% of CX-7 wire time!
int naizi_rdma_allreduce_engram_gate_add(
    void* h4_bf16,
    const void* local_kv_25600_bf16,
    const void* q_weight_bf16,
    const void* k_weight_bf16,
    void* tx_buf0_dev,
    void* tx_buf1_dev,
    const void* rx_buf0_dev,
    const void* rx_buf1_dev,
    naizi_rdma_ctrl_t* ctrl_dev,
    int M, int H, float eps,
    cudaStream_t stream
);

int naizi_rdma_allgather_i32(
    const int32_t* local_in,
    int32_t* peer_out,
    void* tx_buf0_dev,
    void* tx_buf1_dev,
    const void* rx_buf0_dev,
    const void* rx_buf1_dev,
    naizi_rdma_ctrl_t* ctrl_dev,
    uint32_t count_i32,
    cudaStream_t stream
);

//Row-Sharded Prefill Primitives (2.0x faster mHC, Engram, wq_a/wkv, Router, 2x less h4 DRAM!)
int naizi_rdma_allgather_bf16(
    const void* local_in_bf16,
    void* peer_out_bf16,
    void* tx_buf0_dev,
    void* tx_buf1_dev,
    const void* rx_buf0_dev,
    const void* rx_buf1_dev,
    naizi_rdma_ctrl_t* ctrl_dev,
    uint32_t num_elems,
    cudaStream_t stream
);

int naizi_rdma_prepack_hc_fn_bf16(const float* hc_fn, int H, cudaStream_t stream);
int naizi_rdma_prepack_markov_head_fp4(const void* m_head_bf16, int vocab_local, int markov_rank, cudaStream_t stream);

int naizi_rdma_allgather_bf16_mxfp8(
    const void* local_in_bf16,
    void* peer_out_bf16,
    void* tx_buf0_dev,
    void* tx_buf1_dev,
    const void* rx_buf0_dev,
    const void* rx_buf1_dev,
    naizi_rdma_ctrl_t* ctrl_dev,
    int rows, int cols,
    cudaStream_t stream
);

int naizi_rdma_allgather_mxfp8_plus_raw_begin(
    const void* local_in_bf16,
    int rows, int cols,
    const void* raw1_src, uint32_t raw1_bytes,
    const void* raw2_src, uint32_t raw2_bytes,
    void* tx_buf0_dev,
    void* tx_buf1_dev,
    naizi_rdma_ctrl_t* ctrl_dev,
    cudaStream_t stream
);

int naizi_rdma_allgather_mxfp8_plus_raw_finish(
    void* peer_out_bf16,
    int rows, int cols,
    void* raw1_dst, uint32_t raw1_bytes,
    void* raw2_dst, uint32_t raw2_bytes,
    const void* rx_buf0_dev,
    const void* rx_buf1_dev,
    naizi_rdma_ctrl_t* ctrl_dev,
    cudaStream_t stream
);

//Fused Decode (M <= 8) RoCE AllReduce + mHC Post-Combine + Current Pre-Collapse RMSNorm!
//Single-CTA kernel: 0 h4_nxt DRAM re-read, 0 hc_fn read (hc_fn runs concurrently on aux_stream!), polite nanosleep!
int naizi_rdma_allreduce_mhc_post_and_pre_norm_small(
    const void* local_in,
    int input_is_f32,
    const void* residual_h4_bf16,
    const float* post_mix,
    const float* comb_mix,
    const float* in_pre_cur,
    const void* next_norm_w_bf16,
    void* tx_buf0_dev,
    void* tx_buf1_dev,
    const void* rx_buf0_dev,
    const void* rx_buf1_dev,
    naizi_rdma_ctrl_t* ctrl_dev,
    void* out_h4_bf16,
    void* out_x_norm_bf16,
    int M, int H, float rms_eps,
    cudaStream_t stream
);

int naizi_rdma_reduce_scatter_mhc_post(
    const void* send_local_in_bf16,
    const void* my_local_in_bf16,
    const void* residual_h4_bf16,
    const float* post_mix,
    const float* comb_mix,
    void* tx_buf0_dev,
    void* tx_buf1_dev,
    const void* rx_buf0_dev,
    const void* rx_buf1_dev,
    naizi_rdma_ctrl_t* ctrl_dev,
    void* out_h4_bf16,
    int M_half, int H,
    cudaStream_t stream
);

int naizi_rdma_reduce_scatter_mhc_post_and_next_pre(
    const void* send_local_in_bf16,
    const void* my_local_in_bf16,
    const void* residual_h4_bf16,
    const float* post_mix,
    const float* comb_mix,
    void* tx_buf0_dev,
    void* tx_buf1_dev,
    const void* rx_buf0_dev,
    const void* rx_buf1_dev,
    naizi_rdma_ctrl_t* ctrl_dev,
    void* out_h4_bf16,
    const float* next_hc_fn,
    const float* next_hc_scale,
    const float* next_hc_base,
    float* out_pre_next,
    float* out_post_next,
    float* out_comb_next,
    const float* in_pre_cur,
    const void* next_norm_w_bf16,
    void* out_x_norm_bf16,
    int M_half, int H,
    float rms_eps, float hc_eps, int iters,
    cudaStream_t stream
);

//Zero-Copy Direct-from-UMA-Slab RDMA ReduceScatter (0 stage copy, overlaps wo_b/MoE my_half behind wire!)
int naizi_rdma_kick_zerocopy(
    naizi_rdma_ctrl_t* ctrl_dev,
    uint64_t tx_off_bytes,
    uint32_t num_elems,
    cudaStream_t stream
);

int naizi_rdma_finish_reduce_scatter_mhc_post_zerocopy(
    uint64_t send_tx_off_bytes,
    int first_slice_rows,
    const void* my_local_in_bf16,
    const void* residual_h4_bf16,
    const float* post_mix,
    const float* comb_mix,
    const void* rx_buf0_dev,
    const void* rx_buf1_dev,
    naizi_rdma_ctrl_t* ctrl_dev,
    void* out_h4_bf16,
    int M_half, int H,
    cudaStream_t stream
);

int naizi_rdma_finish_reduce_scatter_mhc_post_and_next_pre_zerocopy(
    uint64_t send_tx_off_bytes,
    int first_slice_rows,
    const void* my_local_in_bf16,
    const void* residual_h4_bf16,
    const float* post_mix,
    const float* comb_mix,
    const void* rx_buf0_dev,
    const void* rx_buf1_dev,
    naizi_rdma_ctrl_t* ctrl_dev,
    void* out_h4_bf16,
    const float* next_hc_fn,
    const float* next_hc_scale,
    const float* next_hc_base,
    float* out_pre_next,
    float* out_post_next,
    float* out_comb_next,
    const float* in_pre_cur,
    const void* next_norm_w_bf16,
    void* out_x_norm_bf16,
    int M_half, int H,
    float rms_eps, float hc_eps, int iters,
    cudaStream_t stream
);

//SP=2 Local Fused (part_a + part_b) + mHC Post-Combine + NEXT Sub-Layer Sinkhorn-20 + Pre-RMSNorm (ZERO RDMA!)
int naizi_local_mhc_post_and_next_pre(
    const void* part_a_bf16,
    const void* part_b_bf16,
    const void* residual_h4_bf16,
    const float* post_mix,
    const float* comb_mix,
    void* out_h4_bf16,
    const float* next_hc_fn,
    const float* next_hc_scale,
    const float* next_hc_base,
    float* out_pre_next,
    float* out_post_next,
    float* out_comb_next,
    const float* in_pre_cur,
    const void* next_norm_w_bf16,
    void* out_x_norm_bf16,
    int M_half, int H,
    float rms_eps, float hc_eps, int iters,
    cudaStream_t stream
);

int naizi_rdma_argmax_2rank(
    const void* local_pairs,
    void* tx_buf0_dev,
    void* tx_buf1_dev,
    const void* rx_buf0_dev,
    const void* rx_buf1_dev,
    naizi_rdma_ctrl_t* ctrl_dev,
    int32_t* out_global_ids,
    int M,
    cudaStream_t stream
);

// Per-step DSpark sampling parameters copied to GPU before CUDA Graph launch (0 extra Graphs!).
typedef struct {
    uint64_t seed;
    int32_t  base_pos;   // Exact abs_pos for Markov step_j == 0 (= anchor_pos + 2)
    float    inv_temp;   // <= 0.0f => exact greedy argmax; > 0.0f => exact Top-32 nucleus sampling
    float    top_p;
    int32_t  top_k;
    float    q_scale;    // Optional proposal temperature scaling for EMC (<=0 => 1.0f; 0% bias!)
    int32_t  emc_mode;   // 0 = Coupled Gumbel-Max, 1 = Exact Maximal Coupling (writes normalized q top32)
} naizi_dspark_sample_params_t;

int naizi_rdma_dspark_markov_step_2rank(
    const float* base_logits_local,
    const int32_t* prev_toks,
    const void* markov_embed_bf16,
    const void* markov_head_bf16,
    void* part_buf,
    void* tx_buf0_dev,
    void* tx_buf1_dev,
    const void* rx_buf0_dev,
    const void* rx_buf1_dev,
    naizi_rdma_ctrl_t* ctrl_dev,
    const naizi_dspark_sample_params_t* sample_params_dev,
    int32_t* draft_out_ids,
    void* out_top32_dev,
    int B, int blk_stride, int K, int step_j,
    int vocab_local, int vocab_start, int markov_rank,
    cudaStream_t stream
);

int naizi_dspark_markov_step_1rank(
    const float* base_logits_local,
    const int32_t* prev_toks,
    const void* markov_embed_bf16,
    const void* markov_head_bf16,
    void* part_buf,
    int32_t* draft_out_ids,
    int B, int blk_stride, int K, int step_j,
    int vocab_local, int vocab_start, int markov_rank,
    cudaStream_t stream
);

int naizi_rdma_dspark_markov_tree_2rank(
    const float* base_logits_local,
    const int32_t* prev_toks,
    const void* markov_embed_bf16,
    const void* markov_head_bf16,
    void* part_buf,
    void* tx_buf0_dev,
    void* tx_buf1_dev,
    const void* rx_buf0_dev,
    const void* rx_buf1_dev,
    naizi_rdma_ctrl_t* ctrl_dev,
    const naizi_dspark_sample_params_t* sample_params_dev,
    int32_t* draft_out_ids,
    float* out_conf_f32,
    void* out_top32_dev,
    int vocab_local, int vocab_start, int markov_rank, int max_steps,
    cudaStream_t stream
);

int naizi_dspark_confidence_head_tree(
    const void* draft_hidden_bf16,
    const int32_t* prev_toks,
    const int32_t* draft_ids,
    const void* markov_embed_bf16,
    const float* conf_proj_f32,
    float* out_conf_f32,
    int H, int markov_rank, int k_tree,
    cudaStream_t stream
);

int naizi_dspark_confidence_head(
    const void* draft_hidden_bf16,
    const int32_t* prev_toks,
    const int32_t* draft_ids,
    const void* markov_embed_bf16,
    const float* conf_proj_f32,
    float* out_conf_f32,
    int B, int blk_stride, int K, int H, int markov_rank,
    cudaStream_t stream
);

int naizi_argmax_extract_ids_1rank(
    const void* local_pairs,
    int32_t* out_global_ids,
    int M,
    cudaStream_t stream
);

//Helper kernel to fill BF16 test tensor on GPU for microbenchmark verification
int naizi_fill_bf16_pattern(void* dst_bf16, uint32_t num_elems, float base_val, cudaStream_t stream);
int naizi_flush_l2_readonly(const void* buf, size_t bytes, cudaStream_t stream);
int naizi_l2_prefetch_3ptrs(
    const void* p0, size_t b0,
    const void* p1, size_t b1,
    const void* p2, size_t b2,
    cudaStream_t stream
);

// ---- 4-Node Switchless 800GbE Bidirectional Ring GPU-Driven Collectives (TP4/EP4) ----
// Bit 31 of ctrl->gpu_req_elems selects Large Dual-Dir Ring AllReduce (in-place into tx[slot])
// vs 0 = 2-Hop All-to-All Exchange (leaves tx[slot], rx_prev[slot], rx_next[slot], rx_opp[slot]).
#define NAIZI_RING4_OP_LARGE_AR 0x80000000u
#define NAIZI_RING4_OP_RS_2HOP  0x40000000u

int naizi_ring4_prepack_hc_fn_bf16(const float* hc_fn, int H, cudaStream_t stream);
int naizi_ring4_prepack_markov_head_fp4(const void* m_head_bf16, int vocab_local, int markov_rank, cudaStream_t stream);

int naizi_ring4_allreduce_bf16(
    const void* local_in_bf16,
    void* tx0, void* tx1,
    const void* rx_p0, const void* rx_p1,
    const void* rx_n0, const void* rx_n1,
    const void* rx_o0, const void* rx_o1,
    naizi_rdma_ctrl_t* ctrl_dev,
    void* out_bf16,
    uint32_t num_elems,
    uint32_t max_payload_elems,
    cudaStream_t stream
);

int naizi_ring4_allreduce_mhc_post_and_pre_norm_small(
    const void* local_in,
    int input_is_f32,
    const void* residual_h4_bf16,
    const float* post_mix,
    const float* comb_mix,
    const float* in_pre_cur,
    const void* next_norm_w_bf16,
    void* tx0, void* tx1,
    const void* rx_p0, const void* rx_p1,
    const void* rx_n0, const void* rx_n1,
    const void* rx_o0, const void* rx_o1,
    naizi_rdma_ctrl_t* ctrl_dev,
    void* out_h4_bf16,
    void* out_x_norm_bf16,
    int M, int H, float rms_eps,
    cudaStream_t stream
);

int naizi_ring4_allreduce_mhc_post(
    const void* local_in,
    int input_is_f32,
    const void* residual_h4_bf16,
    const float* post_mix,
    const float* comb_mix,
    void* tx0, void* tx1,
    const void* rx_p0, const void* rx_p1,
    const void* rx_n0, const void* rx_n1,
    const void* rx_o0, const void* rx_o1,
    naizi_rdma_ctrl_t* ctrl_dev,
    void* out_h4_bf16,
    int M, int H,
    uint32_t max_payload_elems,
    cudaStream_t stream
);

int naizi_ring4_allreduce_mhc_post_and_next_pre(
    const void* local_in,
    int input_is_f32,
    const void* residual_h4_bf16,
    const float* post_mix,
    const float* comb_mix,
    void* tx0, void* tx1,
    const void* rx_p0, const void* rx_p1,
    const void* rx_n0, const void* rx_n1,
    const void* rx_o0, const void* rx_o1,
    naizi_rdma_ctrl_t* ctrl_dev,
    void* out_h4_bf16,
    const float* next_hc_fn,
    const float* next_hc_scale,
    const float* next_hc_base,
    float* out_pre_next,
    float* out_post_next,
    float* out_comb_next,
    const float* in_pre_cur,
    const void* next_norm_w_bf16,
    void* out_x_norm_bf16,
    int M, int H,
    float rms_eps, float hc_eps, int iters,
    uint32_t max_payload_elems,
    cudaStream_t stream
);

int naizi_ring4_allgather_bf16(
    const void* local_in_bf16,
    void* out_all_bf16, // [4 * chunk_elems] ordered by global rank 0..3
    void* tx0, void* tx1,
    const void* rx_p0, const void* rx_p1,
    const void* rx_n0, const void* rx_n1,
    const void* rx_o0, const void* rx_o1,
    naizi_rdma_ctrl_t* ctrl_dev,
    int rank,
    uint32_t chunk_elems,
    cudaStream_t stream
);

int naizi_ring4_allgather_qkv_unpack_norm_rope_bf16(
    const void* local_in_bf16,
    void* tx0, void* tx1,
    const void* rx_p0, const void* rx_p1,
    const void* rx_n0, const void* rx_n1,
    const void* rx_o0, const void* rx_o1,
    naizi_rdma_ctrl_t* ctrl_dev,
    const void* q_norm_bf16, const void* kv_norm_bf16,
    const int32_t* positions, const float* freqs32,
    void* qr_out_bf16, void* kv_out_bf16,
    int rank, int M, int n_qa, float eps,
    cudaStream_t stream
);

// SP4 1-Shot 4-Buffer Packed 800GbE 2-Hop AllGather (x_q4 + x_sf + topk_ids + topk_wts in ONE RDMA sync!)
int naizi_ring4_allgather_4buf_begin(
    const void* in0, uint32_t b0,
    const void* in1, uint32_t b1,
    const void* in2, uint32_t b2,
    const void* in3, uint32_t b3,
    void* tx0, void* tx1,
    naizi_rdma_ctrl_t* ctrl_dev,
    cudaStream_t stream
);

int naizi_ring4_allgather_4buf_finish(
    const void* in0, uint32_t b0, void* out0,
    const void* in1, uint32_t b1, void* out1,
    const void* in2, uint32_t b2, void* out2,
    const void* in3, uint32_t b3, void* out3,
    const void* rx_p0, const void* rx_p1,
    const void* rx_n0, const void* rx_n1,
    const void* rx_o0, const void* rx_o1,
    naizi_rdma_ctrl_t* ctrl_dev,
    int rank,
    cudaStream_t stream
);

int naizi_ring4_allgather_4buf(
    const void* in0, uint32_t b0, void* out0,
    const void* in1, uint32_t b1, void* out1,
    const void* in2, uint32_t b2, void* out2,
    const void* in3, uint32_t b3, void* out3,
    void* tx0, void* tx1,
    const void* rx_p0, const void* rx_p1,
    const void* rx_n0, const void* rx_n1,
    const void* rx_o0, const void* rx_o1,
    naizi_rdma_ctrl_t* ctrl_dev,
    int rank,
    cudaStream_t stream
);

// SP4 Zero-RDMA Local mHC Post + Next-Layer Sinkhorn-20 + Pre-RMSNorm + Direct AG TX Mirror
int naizi_ring4_local_mhc_post_and_next_pre_mxfp4_tx(
    const void* local_in_bf16,
    const void* residual_h4_bf16,
    const float* post_mix,
    const float* comb_mix,
    void* out_h4_bf16,
    const float* next_hc_fn,
    const float* next_hc_scale,
    const float* next_hc_base,
    float* out_pre_next,
    float* out_post_next,
    float* out_comb_next,
    const float* in_pre_cur,
    const void* next_norm_w_bf16,
    void* out_x_norm_bf16,
    uint8_t* out_x_q4,
    uint8_t* out_x_sf,
    void* ag_tx0,
    void* ag_tx1,
    const naizi_rdma_ctrl_t* ag_ctrl,
    uint8_t* out_x_fp8,
    uint8_t* out_x_fp8_sf,
    int M, int H,
    float rms_eps, float hc_eps, int iters,
    cudaStream_t stream
);

int naizi_ring4_local_mhc_post_and_next_pre(
    const void* local_in_bf16,
    const void* residual_h4_bf16,
    const float* post_mix,
    const float* comb_mix,
    void* out_h4_bf16,
    const float* next_hc_fn,
    const float* next_hc_scale,
    const float* next_hc_base,
    float* out_pre_next,
    float* out_post_next,
    float* out_comb_next,
    const float* in_pre_cur,
    const void* next_norm_w_bf16,
    void* out_x_norm_bf16,
    int M, int H,
    float rms_eps, float hc_eps, int iters,
    cudaStream_t stream
);

// SP4 2-Half Overlapped Zero-Stage MXFP8 Reduce-Scatter Primitives!
int naizi_ring4_rs_mxfp8_signal_only(
    naizi_rdma_ctrl_t* ctrl_dev,
    int rows, int H,
    cudaStream_t stream
);

int naizi_ring4_rs_mxfp8_wait_only(
    const naizi_rdma_ctrl_t* ctrl_dev,
    cudaStream_t stream
);

int naizi_ring4_rs_mxfp8_mhc_post_slice(
    const void* my_local_bf16,
    const void* shared_my_bf16,
    const void* residual_h4_bf16,
    const float* post_mix,
    const float* comb_mix,
    const void* rx_p0, const void* rx_p1,
    const void* rx_n0, const void* rx_n1,
    const void* rx_o0, const void* rx_o1,
    const naizi_rdma_ctrl_t* ctrl_dev,
    void* out_h4_bf16,
    const float* next_hc_fn,
    const float* next_hc_scale,
    const float* next_hc_base,
    float* out_pre_next,
    float* out_post_next,
    float* out_comb_next,
    const float* in_pre_cur,
    const void* next_norm_w_bf16,
    void* out_x_norm_bf16,
    uint8_t* out_x_fp8,
    uint8_t* out_x_fp8_sf,
    int fp8_row_off,
    int skip_bf16_x,
    int rows, int H,
    float rms_eps, float hc_eps, int iters,
    int slot_xor,
    cudaStream_t stream
);

// SP4 800GbE Direct-Target 2-Hop Reduce-Scatter + Shared-Add + mHC Post + Next-Layer Sinkhorn-20 + Pre-RMSNorm!
int naizi_ring4_reduce_scatter_mhc_post_and_next_pre(
    const void* local_all_bf16, // [4 * M_q, H] BF16 (4 rank slices of M_q rows)
    const void* shared_my_bf16, // [M_q, H] BF16 (nullable; added directly in GPU registers!)
    const void* residual_h4_bf16,
    const float* post_mix,
    const float* comb_mix,
    void* rs_tx_prev, void* rs_tx_next, void* rs_tx_opp,
    const void* rx_p0, const void* rx_p1,
    const void* rx_n0, const void* rx_n1,
    const void* rx_o0, const void* rx_o1,
    naizi_rdma_ctrl_t* ctrl_dev,
    void* out_h4_bf16,
    const float* next_hc_fn,
    const float* next_hc_scale,
    const float* next_hc_base,
    float* out_pre_next,
    float* out_post_next,
    float* out_comb_next,
    const float* in_pre_cur,
    const void* next_norm_w_bf16,
    void* out_x_norm_bf16,
    int rank,
    int M_q, int H,
    float rms_eps, float hc_eps, int iters,
    uint32_t max_payload_elems,
    cudaStream_t stream
);

int naizi_ring4_argmax_4rank(
    const void* local_pairs,
    void* tx0, void* tx1,
    const void* rx_p0, const void* rx_p1,
    const void* rx_n0, const void* rx_n1,
    const void* rx_o0, const void* rx_o1,
    naizi_rdma_ctrl_t* ctrl_dev,
    int32_t* out_global_ids,
    int M,
    cudaStream_t stream
);

int naizi_ring4_dspark_markov_step_4rank(
    const float* base_logits_local,
    const int32_t* prev_toks,
    const void* markov_embed_bf16,
    const void* markov_head_bf16,
    void* part_buf,
    void* tx0, void* tx1,
    const void* rx_p0, const void* rx_p1,
    const void* rx_n0, const void* rx_n1,
    const void* rx_o0, const void* rx_o1,
    naizi_rdma_ctrl_t* ctrl_dev,
    const naizi_dspark_sample_params_t* sample_params_dev,
    int32_t* draft_out_ids,
    void* out_top32_dev,
    int B, int blk_stride, int K, int step_j,
    int vocab_local, int vocab_start, int markov_rank,
    cudaStream_t stream
);

int naizi_ring4_dspark_markov_tree_4rank(
    const float* base_logits_local,
    const int32_t* prev_toks,
    const void* markov_embed_bf16,
    const void* markov_head_bf16,
    void* part_buf,
    void* tx0, void* tx1,
    const void* rx_p0, const void* rx_p1,
    const void* rx_n0, const void* rx_n1,
    const void* rx_o0, const void* rx_o1,
    naizi_rdma_ctrl_t* ctrl_dev,
    const naizi_dspark_sample_params_t* sample_params_dev,
    int32_t* draft_out_ids,
    float* out_conf_f32,
    void* out_top32_dev,
    int vocab_local, int vocab_start, int markov_rank, int max_steps,
    cudaStream_t stream
);

int naizi_ring4_paired_rs_step1_f32(
    const float* local_a, const float* peer_a,
    const float* local_b, const float* peer_b,
    float* out_a, float* out_b,
    uint32_t quarter_elems, cudaStream_t stream
);

int naizi_ring4_paired_rs_step2_bf16(
    const float* s01, const float* s23,
    void* dst_bf16, uint32_t quarter_elems, cudaStream_t stream
);

int naizi_ring4_sparse_swa_pack_bf16(
    const void* src_bf16, void* dst_bf16,
    uint32_t row_offset, uint32_t boundary_rows, uint32_t row_elems,
    cudaStream_t stream
);

#ifdef __cplusplus
}
#endif
