#pragma once

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Pre-allocate CUDA-Graph-safe static decode scratch (~11.1 MiB) once at startup before any graph capture.
int naizi_mxfp8_ensure_static_scratch(void);

// Pre-pack 0-ULP 64-bit W2 UE8M0 scales (18x3b delta + 8b base, bit-63 lossless fallback) once at startup.
int naizi_mxfp4_prepack_s2_u64(
    const uint8_t* const* s2_ptrs,
    int exp_count, int hidden, int inter,
    cudaStream_t stream
);

// Pre-pack 0-ULP 32-bit W1+W3 per-lane UE8M0 scales (10x2b delta + 8b base, bit-31 lossless fallback) once at startup.
int naizi_mxfp4_prepack_s13_u32(
    const uint8_t* const* s1_ptrs,
    const uint8_t* const* s3_ptrs,
    int exp_count, int hidden, int inter,
    cudaStream_t stream
);

// Native Block-32x32 MXFP8 (F8_E4M3 + F8_E8M0) Linear: Y[M, N] = X[M, K] @ W[N, K]^T
// Supports M = 1..32768, arbitrary 32-aligned N and K (including TP4 shared inter=576).
int naizi_mxfp8_linear_bf16_ex(
    const void* x_bf16,
    const uint8_t* w_fp8,
    const uint8_t* w_scale_blk32,
    void* y_out,
    int M, int N, int K,
    int out_f32, int accum_f32,
    cudaStream_t stream
);

// Fused QKV (wq_a + wkv) reading x_bf16 ONCE on decode
int naizi_mxfp8_fused_qkv_bf16(
    const void* x_bf16,
    const uint8_t* wqa_fp8, const uint8_t* wqa_sc, int n_qa,
    const uint8_t* wkv_fp8, const uint8_t* wkv_sc, int n_kv,
    void* out_qa_bf16, void* out_kv_bf16,
    int M, int K,
    cudaStream_t stream
);

// Grouped MXFP8 wo_a: G independent [N_g, K_g] projections packed contiguously in [G*N_g, K_g]
int naizi_mxfp8_grouped_wo_a_bf16(
    const void* x_bf16,
    const uint8_t* w_fp8,
    const uint8_t* w_scale_blk32,
    void* y_bf16,
    int M, int G, int K_g, int N_g,
    cudaStream_t stream
);

// Fused MXFP8 Shared MLP: y_out = W2(ClampedSwiGLU(W1(x), W3(x)))
// Supports out_f32=1 (float* y_out) or out_f32=0 (bf16* y_out, used by SP4!)
int naizi_mxfp8_shared_mlp_to_f32(
    const void* x_bf16,
    const uint8_t* w1_fp8, const uint8_t* s1_blk32,
    const uint8_t* w3_fp8, const uint8_t* s3_blk32,
    const uint8_t* w2_fp8, const uint8_t* s2_blk32,
    float* y_f32_out,
    void* gate_tmp_bf16,
    void* up_tmp_bf16,
    int M, int hidden, int inter, float swiglu_limit,
    cudaStream_t stream
);

int naizi_mxfp8_shared_mlp_to_bf16(
    const void* x_bf16,
    const uint8_t* w1_fp8, const uint8_t* s1_blk32,
    const uint8_t* w3_fp8, const uint8_t* s3_blk32,
    const uint8_t* w2_fp8, const uint8_t* s2_blk32,
    void* y_bf16_out,
    void* gate_tmp_bf16,
    void* up_tmp_bf16,
    int M, int hidden, int inter, float swiglu_limit,
    cudaStream_t stream
);

// Hardware Blackwell sm_121a BF16 -> Packed MXFP4 (e2m1 + ue8m0 block-32) Quantization
int naizi_mxfp4_quant_bf16_to_mxfp4_packed(
    const void* x_bf16,
    uint8_t* q4_out,
    uint8_t* sf_out,
    int M, int K,
    cudaStream_t stream
);

// Hardware Blackwell sm_121a BF16 -> Row-Major 8-bit MXFP8 (e4m3 + ue8m0 block-32) Quantization
int naizi_mxfp8_quant_bf16_to_mxfp8_rowmajor(
    const void* x_bf16,
    uint8_t* q8_out,
    uint8_t* sf_out,
    int M, int K,
    cudaStream_t stream
);

// Zero-Loss SP4 Native 8-bit MXFP8 (e4m3) x 4-bit MXFP4 (e2m1) Batched MoE
int naizi_mxfp4_moe_prequant_mxfp8_to_bf16(
    const uint8_t* x_q8,
    const uint8_t* x_sf,
    const int32_t* topk_ids,
    const float* topk_weights,
    const uint8_t* const* w1_ptrs, const uint8_t* const* s1_ptrs,
    const uint8_t* const* w3_ptrs, const uint8_t* const* s3_ptrs,
    const uint8_t* const* w2_ptrs, const uint8_t* const* s2_ptrs,
    void* y_bf16_out,
    void* moe_group_scratch,
    int M, int topk, int hidden, int inter,
    int exp_start, int exp_count,
    float swiglu_limit,
    cudaStream_t stream
);

// Split Stage 1 of SP4 MoE: Build Plan + Zero-Loss 8-bit MXFP8 W13 SwiGLU + W2 -> internal w2_sorted_q8/sf
int naizi_mxfp4_moe_prequant_mxfp8_w2_stage(
    const uint8_t* x_q8,
    const uint8_t* x_sf,
    const int32_t* topk_ids,
    const uint8_t* const* w1_ptrs, const uint8_t* const* s1_ptrs,
    const uint8_t* const* w3_ptrs, const uint8_t* const* s3_ptrs,
    const uint8_t* const* w2_ptrs, const uint8_t* const* s2_ptrs,
    void* moe_group_scratch,
    int M, int topk, int hidden, int inter,
    int exp_start, int exp_count,
    float swiglu_limit,
    cudaStream_t stream
);

// Split Stage 2 of SP4 MoE: Direct Zero-Stage Gather from internal w2_sorted_q8/sf ->
// my_rank BF16 slice + 3 peer MXFP8 double-buffered RDMA TX slabs (enables 2-half wire/compute overlap!)
int naizi_mxfp4_moe_gather_to_rs_mxfp8_slice(
    const void* moe_group_scratch,
    const float* topk_weights,
    void* my_local_bf16,
    void* rs_tx_prev, void* rs_tx_next, void* rs_tx_opp,
    const void* ctrl_dev,
    size_t tx_half_bytes,
    int rank, int M_q, int row_off, int rows,
    int topk, int hidden,
    cudaStream_t stream
);

int naizi_mxfp4_moe_gather_to_rs_bf16_slice(
    const void* moe_group_scratch,
    const float* topk_weights,
    void* my_local_bf16,
    void* rs_tx_prev, void* rs_tx_next, void* rs_tx_opp,
    const void* ctrl_dev,
    size_t tx_half_bytes,
    int rank, int M_q, int row_off, int rows,
    int topk, int hidden,
    cudaStream_t stream
);

// Native MXFP4 (packed I8 e2m1 + F8_E8M0 1x32 scales) EP/TP-sharded Batched MoE Forward
// Decode (M < 16): hoisted zero-spill hardware cvt.rn.f16x2.e2m1x2 + half-warp W2
// Mid-Batch (16..255): CUDA-Graph-safe BM=16 BN=64 native .e4m3.e2m1 MMA
// Prefill (M >= 256): 421-TFLOPS swizzled 3-stage m16n8k64.kind::mxf4 atomic-free grouped GEMM
int naizi_mxfp4_moe_ep_batched_forward(
    const void* x_bf16,
    const int32_t* topk_ids,
    const float* topk_weights,
    const uint8_t* const* w1_ptrs, const uint8_t* const* s1_ptrs,
    const uint8_t* const* w3_ptrs, const uint8_t* const* s3_ptrs,
    const uint8_t* const* w2_ptrs, const uint8_t* const* s2_ptrs,
    float* y_accum_f32,
    void* gate_tmp_bf16,
    void* moe_group_scratch,
    int M, int topk, int hidden, int inter,
    int exp_start, int exp_count,
    float swiglu_limit,
    cudaStream_t stream
);

// Native Lossless BF16 Vocab-Sharded LM Head: Y_f32[M, N] = X_bf16[M, K] @ W_bf16[N, K]^T
int naizi_bf16_head_linear_f32(
    cublasHandle_t cublas,
    const void* x_bf16,
    const void* w_bf16,
    float* y_f32,
    int M, int N, int K,
    cudaStream_t stream
);

// 0-ULP BINV=1 Fixed-K-Order BF16 Tensor Core Linear (M=1..192, K%32==0, out_bf16=0->FP32, 1->BF16)
int naizi_bf16_mma_binv_linear(
    const void* x_bf16,
    const void* w_bf16,
    void* y_out,
    int M, int N, int K,
    int out_bf16,
    cudaStream_t stream
);

int naizi_mxfp4_moe_prequant_mxfp8_w2_stage_split4(
    const uint8_t* my_x_q8,
    const uint8_t* my_x_sf,
    const void* rx_p0, const void* rx_p1,
    const void* rx_n0, const void* rx_n1,
    const void* rx_o0, const void* rx_o1,
    const void* ctrl_dev,
    int my_rank, int m_q, size_t sf_off, int slot_xor,
    const int32_t* topk_ids,
    const uint8_t* const* w1_ptrs, const uint8_t* const* s1_ptrs,
    const uint8_t* const* w3_ptrs, const uint8_t* const* s3_ptrs,
    const uint8_t* const* w2_ptrs, const uint8_t* const* s2_ptrs,
    void* moe_group_scratch,
    int M, int topk, int hidden, int inter,
    int exp_start, int exp_count,
    float swiglu_limit,
    cudaStream_t stream
);

int naizi_mxfp4_moe_prequant_mxfp8_w2_banded_2half_rs_split4(
    const uint8_t* my_x_q8,
    const uint8_t* my_x_sf,
    const void* rx_p0, const void* rx_p1,
    const void* rx_n0, const void* rx_n1,
    const void* rx_o0, const void* rx_o1,
    const void* ag_ctrl_dev,
    int my_rank, int m_q, size_t sf_off, int slot_xor,
    const int32_t* topk_ids,
    const float* topk_weights,
    const uint8_t* const* w1_ptrs, const uint8_t* const* s1_ptrs,
    const uint8_t* const* w3_ptrs, const uint8_t* const* s3_ptrs,
    const uint8_t* const* w2_ptrs, const uint8_t* const* s2_ptrs,
    void* moe_group_scratch,
    void* my_local_bf16,
    void* rs_tx_prev, void* rs_tx_next, void* rs_tx_opp,
    const void* rs_ctrl_dev,
    size_t tx_half_bytes,
    int h0, int h1,
    int M, int topk, int hidden, int inter,
    int exp_start, int exp_count,
    float swiglu_limit,
    cudaStream_t stream
);

int naizi_add_f32_inplace(
    float* dst_f32,
    const float* src_f32,
    int num_elems,
    cudaStream_t stream
);

int naizi_cert_head_rescore_top64_bf16(
    const void* x_bf16,
    const void* w_bf16,
    const void* top64_pairs_8b,
    void* stage_pairs_8b,
    void* out_local_pairs_8b,
    int M, int V_local, int K, int vocab_off,
    cudaStream_t stream
);

int naizi_mxfp4_prepack_dspark_dense(
    const uint8_t* w_fp8,
    const uint8_t* s_fp8,
    int N, int K,
    cudaStream_t stream
);

int naizi_mxfp4_draft_linear_bf16(
    const void* x_bf16,
    const uint8_t* w_fp8,
    const uint8_t* s_fp8,
    void* y_bf16,
    int M, int N, int K,
    cudaStream_t stream
);

int naizi_e4m3_lossless_prepack(
    const uint8_t* w_fp8,
    int N, int K,
    cudaStream_t stream
);

#ifdef __cplusplus
}
#endif
