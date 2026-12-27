#pragma once
#include <cuda_runtime.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Native Blackwell sm_121a Block-32 MXFP8 cuBLASLt & Fused Attention Projection Kernels
int naizi_fp8_block32_mxfp8_prewarm_decode(int max_m, int max_n, int max_k);
int naizi_fp8_block32_mxfp8_prewarm_prefill_sp4(cudaStream_t stream);
int naizi_fp8_block32_mxfp8_prewarm_prefill_tp2(cudaStream_t stream);
int naizi_fp8_block32_mxfp8_precache_wsf(
    const uint8_t* w_scale_blk32,
    int N, int K,
    cudaStream_t stream
);
int naizi_fp8_block32_mxfp8_linear_bf16(
    const void* x_bf16,
    const uint8_t* w_fp8,
    const uint8_t* w_scale_blk32,
    void* y_bf16,
    int M, int N, int K,
    cudaStream_t stream
);
int naizi_fp8_block32_mxfp8_dual_linear_bf16(
    const void* x_bf16,
    const uint8_t* w1_fp8, const uint8_t* s1_blk32, void* y1_bf16, int N1,
    const uint8_t* w2_fp8, const uint8_t* s2_blk32, void* y2_bf16, int N2,
    int M, int K,
    cudaStream_t stream
);
int naizi_fp8_block32_mxfp8_dual_linear_prequant_bf16(
    const uint8_t* a_q, const uint8_t* a_sf_swz,
    const uint8_t* w1_fp8, const uint8_t* s1_blk32, void* y1_bf16, int N1,
    const uint8_t* w2_fp8, const uint8_t* s2_blk32, void* y2_bf16, int N2,
    int M, int K,
    cudaStream_t stream
);
int naizi_fp8_block32_mxfp8_swiglu_w2_bf16(
    const void* gate_bf16,
    const void* up_bf16,
    const uint8_t* w2_fp8,
    const uint8_t* s2_blk32,
    void* y_bf16,
    int M, int N, int K, float swiglu_limit,
    cudaStream_t stream
);
int naizi_fp8_block32_mxfp8_swiglu_w2_bf16_keep_act(
    void* gate_bf16_inout,
    const void* up_bf16,
    const uint8_t* w2_fp8,
    const uint8_t* s2_blk32,
    void* y_bf16,
    int M, int N, int K, float swiglu_limit,
    cudaStream_t stream
);
int naizi_fp8_block32_mxfp8_grouped_wo_a_prequant_bf16(
    const void* a_mxfp8_packed,
    const uint8_t* w_fp8,
    const uint8_t* w_scale_blk32,
    void* y_bf16,
    int M, int G, int K_g, int N_g,
    cudaStream_t stream
);
int naizi_fp8_block32_mxfp8_wqb_rope_to_mxfp8(
    const void* qr_bf16,
    const uint8_t* w_fp8,
    const uint8_t* w_scale_blk32,
    const int32_t* positions,
    const float* inv_freqs,
    void* out_q_mxfp8_packed,
    int M, int N, int K,
    cudaStream_t stream
);
int naizi_fp8_block32_mxfp8_grouped_wo_a_to_wo_b_bf16(
    const void* a_mxfp8_packed,
    const uint8_t* woa_fp8, const uint8_t* woa_scale_blk32,
    const uint8_t* wob_fp8, const uint8_t* wob_scale_blk32,
    void* y_bf16,
    int M, int G, int K_g, int N_g, int N_b,
    cudaStream_t stream
);
int naizi_fp8_block32_mxfp8_grouped_wo_a_bf16(
    const void* x_bf16,
    const uint8_t* w_fp8,
    const uint8_t* w_scale_blk32,
    void* y_bf16,
    int M, int G, int K_g, int N_g,
    cudaStream_t stream
);
int naizi_combine_f32_bf16_to_bf16(
    const float* routed_f32,
    const void* shared_bf16,
    void* out_bf16,
    int num_elems,
    cudaStream_t stream
);
int naizi_add_bf16_inplace(
    void* dst_bf16,
    const void* src_bf16,
    int num_elems,
    cudaStream_t stream
);
int naizi_set_l2_persist_window(
    cudaStream_t stream,
    void* base_ptr,
    size_t num_bytes,
    float hit_ratio
);

#ifdef __cplusplus
}
#endif
