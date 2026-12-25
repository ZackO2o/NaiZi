// NaiZi Blackwell sm_121a Row-Masked Split-K BF16 Multi-LoRA Kernels
// 100% Original, Zero-Spill SASS, 0-ULP Early Exit (lora_rows[m] == 0), CUDA-Graph Safe.

#include "naizi_lora_sm121.h"
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

namespace naizi_lora {

__device__ __forceinline__ float warp_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__host__ __forceinline__ int pick_split_k(int K) {
    if (K >= 4096 && (K & 63) == 0) return 8;
    if (K >= 1024 && (K & 31) == 0) return 4;
    if (K >= 512  && (K & 15) == 0) return 2;
    return 1;
}

// Stage 1: Down-projection Part[m, sk, r] = sum_{k in split} X[m, k] * A_T[r, k]
// X: [M, K] BF16, A_T: [R, K] BF16 (R <= 64, pre-scaled by alpha / R).
// Grid: (M, SK), Block: 256 (8 warps). 1 KiB SMEM tile caches 512 BF16s (64 float4s).
__global__ void __launch_bounds__(256, 4)
naizi_lora_down_splitk_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ A_T,
    const uint8_t* __restrict__ lora_rows,
    float* __restrict__ Part,
    int M, int K, int R, int SK
) {
    const int m = blockIdx.x;
    const int sk = blockIdx.y;
    if (m >= M) return;
    if (__ldg(lora_rows + m) == 0u) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const int k_vec = K >> 3;
    const int v_per_sk = k_vec / SK;
    const int v_begin = sk * v_per_sk;
    const int v_end = (sk + 1 == SK) ? k_vec : (v_begin + v_per_sk);

    __shared__ float4 s_x[64];
    const float4* x_row = reinterpret_cast<const float4*>(X + static_cast<size_t>(m) * K);

    const int n_passes = (R + 7) >> 3;
    float* dst = Part + (static_cast<size_t>(m) * SK + sk) * R;
    for (int p = 0; p < n_passes; ++p) {
        const int r = (p << 3) + wid;
        const float4* a_row_base = (r < R) ? reinterpret_cast<const float4*>(A_T + static_cast<size_t>(r) * K) : nullptr;
        float sum = 0.0f;
        for (int v0 = v_begin; v0 < v_end; v0 += 64) {
            const int v_cnt = (v_end - v0 < 64) ? (v_end - v0) : 64;
            if (tid < v_cnt) {
                s_x[tid] = __ldg(x_row + v0 + tid);
            }
            __syncthreads();
            if (a_row_base != nullptr) {
                const float4* a_row = a_row_base + v0;
                for (int j = lane; j < v_cnt; j += 32) {
                    const float4 xv = s_x[j];
                    const float4 av = __ldg(a_row + j);
                    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    const __nv_bfloat162* ap = reinterpret_cast<const __nv_bfloat162*>(&av);
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const float2 xf = __bfloat1622float2(xp[q]);
                        const float2 af = __bfloat1622float2(ap[q]);
                        sum = fmaf(xf.x, af.x, sum);
                        sum = fmaf(xf.y, af.y, sum);
                    }
                }
            }
            __syncthreads();
        }
        if (r < R) {
            const float v = warp_sum_f32(sum);
            if (lane == 0) {
                dst[r] = isfinite(v) ? v : 0.0f;
            }
        }
    }
}

// Stage 2: Up-projection & in-place residual add (vectorized 2 cols/thread)
// Out[m, col] += (lora_rows[m] * 0.01f) * sum_r (sum_sk Part[m, sk, r]) * B_T[r, col]
template <bool OUT_F32>
__global__ void __launch_bounds__(256, 4)
naizi_lora_up_add_vec2_kernel(
    const float* __restrict__ Part,
    const __nv_bfloat16* __restrict__ B_T,
    const uint8_t* __restrict__ lora_rows,
    void* __restrict__ Out,
    int M, int R, int N, int SK
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const uint8_t code = __ldg(lora_rows + m);
    if (code == 0u) return;

    const int tid = threadIdx.x;
    const float row_scale = static_cast<float>(code) * 0.01f;

    __shared__ float s_h[64];
    if (tid < R) {
        float h = 0.0f;
        const float* base = Part + static_cast<size_t>(m) * SK * R + tid;
        #pragma unroll
        for (int sk = 0; sk < 8; ++sk) {
            if (sk < SK) h += base[sk * R];
        }
        const float hs = h * row_scale;
        s_h[tid] = isfinite(hs) ? hs : 0.0f;
    }
    __syncthreads();

    const int n2 = N >> 1;
    const int col2 = blockIdx.y * 256 + tid;
    if (col2 >= n2) return;

    float d0 = 0.0f, d1 = 0.0f;
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(B_T) + col2;
    for (int r = 0; r < R; ++r) {
        const float hr = s_h[r];
        const float2 bf = __bfloat1622float2(__ldg(b2 + static_cast<size_t>(r) * n2));
        d0 = fmaf(hr, bf.x, d0);
        d1 = fmaf(hr, bf.y, d1);
    }
    if (!isfinite(d0) || !isfinite(d1)) return;

    if constexpr (OUT_F32) {
        float2* out2 = reinterpret_cast<float2*>(Out) + static_cast<size_t>(m) * n2 + col2;
        float2 cur = *out2;
        cur.x += d0;
        cur.y += d1;
        *out2 = cur;
    } else {
        __nv_bfloat162* out2 = reinterpret_cast<__nv_bfloat162*>(Out) + static_cast<size_t>(m) * n2 + col2;
        const float2 cur = __bfloat1622float2(*out2);
        *out2 = __floats2bfloat162_rn(cur.x + d0, cur.y + d1);
    }
}

} // namespace naizi_lora

extern "C" int naizi_lora_add_sm121(
    const void* x_bf16,
    const void* a_t_bf16,
    const void* b_t_bf16,
    const uint8_t* lora_rows,
    float* part_f32,
    void* out_buf,
    int M, int K, int R, int N,
    int out_is_f32,
    cudaStream_t stream
) {
    if (M <= 0 || K <= 0 || R <= 0 || R > 64 || N <= 0 || (K & 7) != 0 || (N & 1) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (!x_bf16 || !a_t_bf16 || !b_t_bf16 || !lora_rows || !part_f32 || !out_buf) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int sk = naizi_lora::pick_split_k(K);
    dim3 g_down(static_cast<unsigned int>(M), static_cast<unsigned int>(sk));
    naizi_lora::naizi_lora_down_splitk_kernel<<<g_down, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16),
        reinterpret_cast<const __nv_bfloat16*>(a_t_bf16),
        lora_rows,
        part_f32,
        M, K, R, sk
    );
    const int n2 = N >> 1;
    dim3 g_up(static_cast<unsigned int>(M), static_cast<unsigned int>((n2 + 255) >> 8));
    if (out_is_f32) {
        naizi_lora::naizi_lora_up_add_vec2_kernel<true><<<g_up, 256, 0, stream>>>(
            part_f32,
            reinterpret_cast<const __nv_bfloat16*>(b_t_bf16),
            lora_rows,
            out_buf,
            M, R, N, sk
        );
    } else {
        naizi_lora::naizi_lora_up_add_vec2_kernel<false><<<g_up, 256, 0, stream>>>(
            part_f32,
            reinterpret_cast<const __nv_bfloat16*>(b_t_bf16),
            lora_rows,
            out_buf,
            M, R, N, sk
        );
    }
    return static_cast<int>(cudaGetLastError());
}
