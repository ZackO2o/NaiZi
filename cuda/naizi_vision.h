#ifndef NAIZI_VISION_H
#define NAIZI_VISION_H

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const void* norm1_bf16;   //[D]
    const void* wqkv_w_bf16;  //[3*D, D]
    const void* wqkv_b_bf16;  //[3*D]
    const void* wo_w_bf16;    //[D, D]
    const void* wo_b_bf16;    //[D]
    const void* norm2_bf16;   //[D]
    const void* mlp_w1_bf16;  //[2*inter, D]
    const void* mlp_w2_bf16;  //[D, inter]
} VisionBlockWeightsC;

typedef struct {
    const void* patch_w_bf16;      //[D, 3*p*p]
    const void* patch_b_bf16;      //[D]
    const VisionBlockWeightsC* blocks; //[n_layers] host array
    const void* norm_bf16;         //[D]
    const void* aligner_w1_w_bf16; //[out_dim, D*r*r]
    const void* aligner_w1_b_bf16; //[out_dim]
    const void* aligner_w2_w_bf16; //[out_dim, out_dim]
    const void* aligner_w2_b_bf16; //[out_dim]
    int n_layers;
    int hidden_size;
    int n_heads;
    int inter_size;
    int patch_size;
    int downsample_ratio;
    int out_dim;
    float rope_theta;
} VisionWeightsC;

//Full lossless BF16 ViT + 3x3 Aligner forward pass on Node 0 GPU.
//  patches_bf16_host: [n_vit_h * n_vit_w, 3 * patch_size * patch_size] host BF16
//  out_aligner_bf16_host: [n_llm_h * n_llm_w, out_dim] host BF16
int naizi_vision_encode_image_bf16(
    cublasHandle_t cublas,
    const VisionWeightsC* w,
    const void* patches_bf16_host,
    int n_vit_h,
    int n_vit_w,
    void* out_aligner_bf16_host,
    cudaStream_t stream
);

#ifdef __cplusplus
}
#endif

#endif // NAIZI_VISION_H
