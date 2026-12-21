#pragma once
#include <stdint.h>
#include <stddef.h>
#include <cuda_runtime.h>

#ifdef __cplusplus
extern "C" {
#endif

#define DGX_EXL3_CB_3INST 0
#define DGX_EXL3_CB_MCG   1
#define DGX_EXL3_CB_MUL1  2

//Pre-Hadamard transform: A_had_f16[M, K] = ((X_bf16[M, K] * suh_f16[K]) @ H_128) * (1/sqrt(128))
int dgx_exl3_pre_hadamard_bf16_to_f16(
    const void* x_bf16,
    const void* suh_f16,
    void* out_f16,
    int M, int K,
    cudaStream_t stream
);

int dgx_exl3_rmsnorm_pre_hadamard_bf16_to_f16(
    const void* x_bf16,
    const void* norm_w_bf16,
    const void* suh_f16,
    void* out_f16,
    int M, int K,
    float eps,
    cudaStream_t stream
);

//Bit-exact EXL3 trellis tile dequantizer to row-major FP16 [K, N]
int dgx_exl3_reconstruct_f16(
    const uint16_t* trellis,
    void* out_f16,
    int K, int N,
    int rate_x2,
    int codebook,
    cudaStream_t stream
);

//Pre-pack 6bpw LM-Head into 3-bit block-32 screening table + exact Cauchy-Schwarz L2 residuals r_v[N]
int dgx_exl3_head_int3_init(
    const uint16_t* trellis,
    const void* svh_f16,
    int N, int K,
    int rate_x2,
    int codebook,
    cudaStream_t stream
);

//Fast 3-bit block-32 LM-Head GEMV (for DSpark drafter: 144 MB vs 248 MB, -0.57ms/step, 0 IQ loss!)
int dgx_exl3_head_int3_linear(
    const void* x_bf16,
    const uint16_t* trellis,
    const void* suh_f16,
    const void* svh_f16,
    float* logits_f32_out,
    void* a_had_scratch_f16,
    int M, int N, int K,
    int rate_x2,
    int codebook,
    cudaStream_t stream
);

//CERT=2 Exact Cauchy-Schwarz LM-Head (Pass 1 3-bit screen + Pass 2 exact 6bpw EXL3 on surviving blocks!)
//top_k_mode: 1 = exact Argmax, 64 = exact Top-64 (100% bit-exact mathematical identity!)
int dgx_exl3_head_cert2_linear(
    const void* x_bf16,
    const uint16_t* trellis,
    const void* suh_f16,
    const void* svh_f16,
    float* logits_f32_out,
    void* a_had_scratch_f16,
    int M, int N, int K,
    int rate_x2,
    int codebook,
    int top_k_mode,
    cudaStream_t stream
);

//Blackwell sm_121a Tuned EXL3 Linear (auto-selects cp.async Double-Buffered Decode / Split-K / GEMM!):
//  - M <= 8 & small N (N <= 2304): Split-K=4/8 cp.async kernel -> saturates all 48 SMs!
//  - Otherwise: cp.async 2-stage double-buffered Tensor Core GEMM + in-block H_128 + svh epilogue!
//`splitk_f32_scratch`: optional FP32 [M * N] scratch (if non-null, enables Split-K for small N!).
int dgx_exl3_linear_bf16_ex(
    const void* x_bf16,
    const uint16_t* trellis,
    const void* suh_f16,
    const void* svh_f16,
    void* y_out,
    void* a_had_scratch_f16,
    float* splitk_f32_scratch,
    int M, int N, int K,
    int rate_x2,
    int codebook,
    int out_f32,
    int accum_f32,
    float scale,
    cudaStream_t stream
);

//Pre-rotated EXL3 linear (consumes FP16 a_had directly — skips pre-Hadamard launch after fused wo_a->wo_b!)
int dgx_exl3_linear_prehad_ex(
    const void* a_had_f16,
    const uint16_t* trellis,
    const void* svh_f16,
    void* y_out,
    float* splitk_f32_scratch,
    int M, int N, int K,
    int rate_x2,
    int codebook,
    int out_f32,
    int accum_f32,
    float scale,
    cudaStream_t stream
);

//Backward-compatible wrapper (splitk_f32_scratch = NULL)
int dgx_exl3_linear_bf16(
    const void* x_bf16,
    const uint16_t* trellis,
    const void* suh_f16,
    const void* svh_f16,
    void* y_out,
    void* a_had_scratch_f16,
    int M, int N, int K,
    int rate_x2,
    int codebook,
    int out_f32,
    int accum_f32,
    float scale,
    cudaStream_t stream
);

//Blackwell sm_121a Fused wq_a + wkv EXL3 Projection:
//  - M == 1: Single Split-K=4 grid (56 CTAs across 48 SMs, fused in-block H_128) -> cuts 8 launches to 2!
//  - M > 1:  Full 16-row Tensor Core batched EXL3 GEMM!
int dgx_exl3_fused_qkv_bf16(
    const void* x_bf16,
    const uint16_t* wqa_trellis, const void* wqa_suh, const void* wqa_svh, int n_qa, int rate_qa,
    const uint16_t* wkv_trellis, const void* wkv_suh, const void* wkv_svh, int n_kv, int rate_kv,
    void* qr_out_bf16,
    void* kv_out_bf16,
    void* a_had_scratch_f16,
    float* splitk_f32_scratch,
    int M, int K, int codebook,
    cudaStream_t stream
);

//TP2 Half-N Split Fused wq_a + wkv for Decode (M <= 16): computes 50% of columns (half_id in {0, 1})
//into packed [M, n_qa/2 + n_kv/2] BF16 -> halves replicated QKV LPDDR5X traffic (-131 MB/step, 100% bit-exact!)
int dgx_exl3_fused_qkv_half_bf16(
    const void* x_bf16,
    const uint16_t* wqa_trellis, const void* wqa_suh, const void* wqa_svh, int n_qa, int rate_qa,
    const uint16_t* wkv_trellis, const void* wkv_suh, const void* wkv_svh, int n_kv, int rate_kv,
    void* packed_half_out_bf16,
    void* a_had_scratch_f16,
    float* splitk_f32_scratch,
    int M, int K, int codebook, int half_id,
    cudaStream_t stream
);

//Blackwell sm_121a EP2 Batched / Expert-Grouped Routed MoE Forward (100% CUDA Graph safe!):
//  - M == 1: Direct per-slot BK=32 cp.async kernels
//  - M >= 2 (DSpark M=5/6 & Prefill M=512): On-GPU Expert Grouper + 16-row Tensor Core Grouped MoE!
//    (pass moe_group_scratch >= 128 KB for M >= 2 grouping; if NULL, falls back to per-slot)
int dgx_exl3_moe_ep2_batched_forward_v2(
    const void* x_bf16,
    const int32_t* topk_ids,
    const float* topk_weights,
    const uint16_t* const* w1_trellis_ptrs, const void* const* w1_suh_ptrs, const void* const* w1_svh_ptrs,
    const uint16_t* const* w3_trellis_ptrs, const void* const* w3_suh_ptrs, const void* const* w3_svh_ptrs,
    const uint16_t* const* w2_trellis_ptrs, const void* const* w2_suh_ptrs, const void* const* w2_svh_ptrs,
    float* y_accum_f32,
    void* gate_tmp_bf16,
    void* up_tmp_bf16,
    void* moe_group_scratch,
    float* splitk_f32_scratch,
    int M, int topk,
    int hidden, int inter,
    int exp_start, int exp_count,
    int rate_x2, int codebook,
    float swiglu_limit,
    cudaStream_t stream
);

int dgx_exl3_moe_ep2_batched_forward_ex(
    const void* x_bf16,
    const int32_t* topk_ids,
    const float* topk_weights,
    const uint16_t* const* w1_trellis_ptrs, const void* const* w1_suh_ptrs, const void* const* w1_svh_ptrs,
    const uint16_t* const* w3_trellis_ptrs, const void* const* w3_suh_ptrs, const void* const* w3_svh_ptrs,
    const uint16_t* const* w2_trellis_ptrs, const void* const* w2_suh_ptrs, const void* const* w2_svh_ptrs,
    float* y_accum_f32,
    void* gate_tmp_bf16,
    void* up_tmp_bf16,
    void* moe_group_scratch,
    int M, int topk,
    int hidden, int inter,
    int exp_start, int exp_count,
    int rate_x2, int codebook,
    float swiglu_limit,
    cudaStream_t stream
);

//Backward-compatible wrapper (moe_group_scratch = NULL)
int dgx_exl3_moe_ep2_batched_forward(
    const void* x_bf16,
    const int32_t* topk_ids,
    const float* topk_weights,
    const uint16_t* const* w1_trellis_ptrs, const void* const* w1_suh_ptrs, const void* const* w1_svh_ptrs,
    const uint16_t* const* w3_trellis_ptrs, const void* const* w3_suh_ptrs, const void* const* w3_svh_ptrs,
    const uint16_t* const* w2_trellis_ptrs, const void* const* w2_suh_ptrs, const void* const* w2_svh_ptrs,
    float* y_accum_f32,
    void* gate_tmp_bf16,
    void* up_tmp_bf16,
    int M, int topk,
    int hidden, int inter,
    int exp_start, int exp_count,
    int rate_x2, int codebook,
    float swiglu_limit,
    cudaStream_t stream
);

//Blackwell sm_121a Fused Shared Expert MLP (W1+W3 Split-K -> Fused Clamped-SwiGLU + W2 -> overwrite y_f32_out!)
//Eliminates cudaMemsetAsync(d_moe_accum) and fuses 11 launches down to 3!
int dgx_exl3_shared_mlp_to_f32_ex(
    const void* x_bf16,
    const uint16_t* w1_trellis, const void* w1_suh, const void* w1_svh,
    const uint16_t* w3_trellis, const void* w3_suh, const void* w3_svh,
    const uint16_t* w2_trellis, const void* w2_suh, const void* w2_svh,
    float* y_f32_out,
    void* gate_tmp_bf16,
    void* up_tmp_bf16,
    void* a_had_scratch_f16,
    float* splitk_f32_scratch,
    int M, int hidden, int inter,
    int rate_x2, int codebook,
    float swiglu_limit,
    cudaStream_t stream
);

int dgx_exl3_shared_mlp_to_f32(
    const void* x_bf16,
    const uint16_t* w1_trellis, const void* w1_suh, const void* w1_svh,
    const uint16_t* w3_trellis, const void* w3_suh, const void* w3_svh,
    const uint16_t* w2_trellis, const void* w2_suh, const void* w2_svh,
    float* y_f32_out,
    void* gate_tmp_bf16,
    void* up_tmp_bf16,
    float* splitk_f32_scratch,
    int M, int hidden, int inter,
    int rate_x2, int codebook,
    float swiglu_limit,
    cudaStream_t stream
);

//Blackwell sm_121a Fused Grouped wo_a EXL3 Kernel (cp.async 2x-K unrolled double-buffered!)
int dgx_exl3_grouped_wo_a_bf16_ex(
    const void* attn_out_bf16,
    const uint16_t* const* trellis_ptrs,
    const void* const* suh_ptrs,
    const void* const* svh_ptrs,
    void* wo_mid_bf16,
    void* a_had_scratch_f16,
    float* splitk_f32_scratch,
    int M, int G, int K_slice, int N_slice,
    int rate_x2, int codebook,
    cudaStream_t stream
);

//Fused wo_a -> wo_b Pre-Hadamard rotation (M <= 16, bit-exact, -43 launches & DRAM round-trips/step!)
int dgx_exl3_grouped_wo_a_to_wob_prehad_ex(
    const void* attn_out_bf16,
    const uint16_t* const* trellis_ptrs,
    const void* const* suh_ptrs,
    const void* const* svh_ptrs,
    const void* wob_suh_f16,
    void* wob_ahad_out_f16,
    void* a_had_scratch_f16,
    float* splitk_f32_scratch,
    int M, int G, int K_slice, int N_slice,
    int rate_x2, int codebook,
    cudaStream_t stream
);

int dgx_exl3_grouped_wo_a_bf16(
    const void* attn_out_bf16,
    const uint16_t* const* trellis_ptrs,
    const void* const* suh_ptrs,
    const void* const* svh_ptrs,
    void* wo_mid_bf16,
    int M, int G, int K_slice, int N_slice,
    int rate_x2, int codebook,
    cudaStream_t stream
);

int dgx_combine_f32_bf16_to_bf16(
    const float* routed_f32,
    const void* shared_bf16,
    void* out_bf16,
    int num_elems,
    cudaStream_t stream
);

int dgx_extract_group_slice_bf16(
    const void* src_bf16,
    void* dst_bf16,
    int M, int G, int g_idx, int K_slice,
    cudaStream_t stream
);

int dgx_scatter_group_slice_bf16(
    const void* src_bf16,
    void* dst_bf16,
    int M, int G, int g_idx, int N_slice,
    cudaStream_t stream
);

//============================================================================
//Blackwell sm_121a Prefill Engines (MXFP8 250 TFLOPS / NVFP4 500 TFLOPS)
//Controlled by env `NAIZI_PREFILL_PREC`:
//  0 = FP16 EXL3
//  1 = Pure MXFP8 (cuBLASLt MXFP8 Dense + Fused sm_121a MXFP8 MoE, cos~0.9993)
//  2 = Hybrid (cuBLASLt MXFP8 Dense + Fused sm_121a NVFP4 MoE)
//  3 = Full NVFP4 (cuBLASLt NVFP4 Dense + Fused sm_121a NVFP4 MoE)
//============================================================================
int dgx_exl3_blackwell_prefill_mode(void);

int dgx_exl3_blackwell_dense_linear(
    const void* x_bf16,
    const uint16_t* trellis,
    const void* suh_f16,
    const void* svh_f16,
    void* y_out,
    int M, int N, int K,
    int rate_x2, int codebook,
    int out_f32, int accum_f32, float scale,
    int use_nvfp4,
    cudaStream_t stream
);

int dgx_exl3_blackwell_grouped_wo_a(
    const void* attn_out_bf16,
    const uint16_t* const* trellis_ptrs,
    const void* const* suh_ptrs,
    const void* const* svh_ptrs,
    void* wo_mid_bf16,
    int M, int G, int K_slice, int N_slice,
    int rate_x2, int codebook,
    int use_nvfp4,
    cudaStream_t stream
);

//Pre-quantized NVFP4 grouped wo_a (reads woa_q + woa_sf directly from CSA2 fused epilogue -> ZERO prehad_quant!)
int dgx_exl3_blackwell_grouped_wo_a_prequant(
    const void* woa_packed_nvf4,
    const uint16_t* const* trellis_ptrs,
    const void* const* svh_ptrs,
    void* wo_mid_bf16,
    int M, int G, int K_slice, int N_slice,
    int rate_x2, int codebook,
    cudaStream_t stream
);

int dgx_exl3_moe_ep2_batched_forward_bf16(
    const void* x_bf16,
    const int32_t* topk_ids,
    const float* topk_weights,
    const uint16_t* const* w1_trellis_ptrs, const void* const* w1_suh_ptrs, const void* const* w1_svh_ptrs,
    const uint16_t* const* w3_trellis_ptrs, const void* const* w3_suh_ptrs, const void* const* w3_svh_ptrs,
    const uint16_t* const* w2_trellis_ptrs, const void* const* w2_suh_ptrs, const void* const* w2_svh_ptrs,
    void* y_inout_bf16,
    void* gate_tmp_bf16,
    void* up_tmp_bf16,
    int M, int topk,
    int hidden, int inter,
    int exp_start, int exp_count,
    int rate_x2, int codebook,
    float swiglu_limit,
    cudaStream_t stream
);

int dgx_exl3_moe_ep2_batched_forward_bf16_defer_gather(
    const void* x_bf16,
    const int32_t* topk_ids,
    const float* topk_weights,
    const uint16_t* const* w1_trellis_ptrs, const void* const* w1_suh_ptrs, const void* const* w1_svh_ptrs,
    const uint16_t* const* w3_trellis_ptrs, const void* const* w3_suh_ptrs, const void* const* w3_svh_ptrs,
    const uint16_t* const* w2_trellis_ptrs, const void* const* w2_suh_ptrs, const void* const* w2_svh_ptrs,
    void* y_inout_bf16,
    void* gate_tmp_bf16,
    void* up_tmp_bf16,
    int M, int topk,
    int hidden, int inter,
    int exp_start, int exp_count,
    int rate_x2, int codebook,
    float swiglu_limit,
    cudaStream_t stream
);

int dgx_exl3_blackwell_moe_gather_bf16_range(
    void* y_inout_bf16,
    const float* topk_weights,
    int total_slots,
    int row_start,
    int row_count,
    int topk,
    int hidden,
    cudaStream_t stream
);

int dgx_exl3_shared_mlp_to_bf16_ex(
    const void* x_bf16,
    const uint16_t* w1_trellis, const void* w1_suh, const void* w1_svh,
    const uint16_t* w3_trellis, const void* w3_suh, const void* w3_svh,
    const uint16_t* w2_trellis, const void* w2_suh, const void* w2_svh,
    void* y_bf16_out,
    void* gate_tmp_bf16,
    void* up_tmp_bf16,
    int M, int hidden, int inter,
    int rate_x2, int codebook,
    float swiglu_limit,
    cudaStream_t stream
);

int dgx_exl3_blackwell_shared_mlp(
    const void* x_bf16,
    const uint16_t* w1_trellis, const void* w1_suh, const void* w1_svh,
    const uint16_t* w3_trellis, const void* w3_suh, const void* w3_svh,
    const uint16_t* w2_trellis, const void* w2_suh, const void* w2_svh,
    float* y_f32_out,
    void* gate_tmp_bf16,
    void* up_tmp_bf16,
    int M, int hidden, int inter,
    int rate_x2, int codebook,
    float swiglu_limit,
    int use_nvfp4,
    int out_is_bf16,
    cudaStream_t stream
);

int dgx_exl3_blackwell_moe_forward(
    const void* x_bf16,
    const int32_t* topk_ids,
    const float* topk_weights,
    const uint16_t* const* w1_trellis_ptrs, const void* const* w1_suh_ptrs, const void* const* w1_svh_ptrs,
    const uint16_t* const* w3_trellis_ptrs, const void* const* w3_suh_ptrs, const void* const* w3_svh_ptrs,
    const uint16_t* const* w2_trellis_ptrs, const void* const* w2_suh_ptrs, const void* const* w2_svh_ptrs,
    float* y_accum_f32,
    void* gate_tmp_bf16,
    void* up_tmp_bf16,
    int M, int topk,
    int hidden, int inter,
    int exp_start, int exp_count,
    int rate_x2, int codebook,
    float swiglu_limit,
    int use_nvfp4,
    int out_is_bf16,
    cudaStream_t stream
);

int dgx_fp8_block32_mxfp8_linear_bf16(
    const void* x_bf16,
    const uint8_t* w_fp8,
    const uint8_t* w_scale_blk32,
    void* y_bf16,
    int M, int N, int K,
    cudaStream_t stream
);

#ifdef __cplusplus
}
#endif
