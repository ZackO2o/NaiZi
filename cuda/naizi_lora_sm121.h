#pragma once

#include <cuda_runtime.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Row-masked Blackwell sm_121a Split-K BF16 LoRA residual add:
//   For every row m where lora_rows[m] != 0:
//     scale = lora_rows[m] * 0.01f  (100 == 1.00x; 0 == 0-ULP bit-exact skip)
//     out[m, :] += scale * ((x[m, :] @ a_t^T) @ b_t)
// Layouts:
//   x_bf16    : [M, K] BF16
//   a_t_bf16  : [R, K] BF16 (pre-scaled by alpha / R on load)
//   b_t_bf16  : [R, N] BF16 (row-major per rank for coalesced BF162 loads)
//   lora_rows : [M] uint8_t (static device pointer, CUDA-Graph safe)
//   part_f32  : [M, 8, R] FP32 scratch (R <= 64)
//   out_buf   : [M, N] BF16 (out_is_f32 == 0) or FP32 (out_is_f32 != 0)
int naizi_lora_add_sm121(
    const void* x_bf16,
    const void* a_t_bf16,
    const void* b_t_bf16,
    const uint8_t* lora_rows,
    float* part_f32,
    void* out_buf,
    int M, int K, int R, int N,
    int out_is_f32,
    cudaStream_t stream
);

#ifdef __cplusplus
}
#endif
