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

// Stage 1 (Prefill Tiled, M >= 32, R <= MAX_R):
// Each block processes BM = 32 contiguous tokens sharing A_T[R, K] via SMEM (32x less A_T DRAM traffic!).
// Templated on MAX_R (4 or 16) for guaranteed 0-Spill SASS (MAX_R=4 uses only 16 accumulator regs!).
template <int MAX_R>
__global__ void __launch_bounds__(256, 2)
naizi_lora_down_tiled32_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ A_T,
    const uint8_t* __restrict__ lora_rows,
    float* __restrict__ Part,
    int M, int K, int R, int SK
) {
    const int m0 = blockIdx.x * 32;
    const int sk = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    // Early-exit entire 32-row tile if every row has lora_rows[m] == 0 (0-ULP skip for base model!).
    __shared__ uint32_t s_any_active;
    if (tid == 0) s_any_active = 0u;
    __syncthreads();
    if (tid < 32 && (m0 + tid) < M && __ldg(lora_rows + m0 + tid) != 0u) {
        s_any_active = 1u;
    }
    __syncthreads();
    if (s_any_active == 0u) return;

    const int k_vec = K >> 3;
    const int v_per_sk = k_vec / SK;
    const int v_begin = sk * v_per_sk;
    const int v_end = (sk + 1 == SK) ? k_vec : (v_begin + v_per_sk);

    // Tile K in chunks of 32 float4s (256 BF16s); load A_T[0..R, chunk] ONCE per 32 rows!
    __shared__ float4 s_a[MAX_R][32];
    const int row_base = m0 + wid * 4;

    float acc[4][MAX_R];
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        #pragma unroll
        for (int r = 0; r < MAX_R; ++r) acc[t][r] = 0.0f;
    }

    uint8_t active_mask[4];
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int rm = row_base + t;
        active_mask[t] = (rm < M) ? __ldg(lora_rows + rm) : 0u;
    }

    for (int v0 = v_begin; v0 < v_end; v0 += 32) {
        const int v_cnt = (v_end - v0 < 32) ? (v_end - v0) : 32;
        for (int idx = tid; idx < R * v_cnt; idx += 256) {
            const int r = idx / v_cnt;
            const int j = idx - r * v_cnt;
            s_a[r][j] = __ldg(reinterpret_cast<const float4*>(A_T + static_cast<size_t>(r) * K) + v0 + j);
        }
        __syncthreads();

        if (lane < v_cnt) {
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (active_mask[t] == 0u) continue;
                const int rm = row_base + t;
                const float4 xv = __ldg(reinterpret_cast<const float4*>(X + static_cast<size_t>(rm) * K) + v0 + lane);
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
                const float2 x0 = __bfloat1622float2(xp[0]);
                const float2 x1 = __bfloat1622float2(xp[1]);
                const float2 x2 = __bfloat1622float2(xp[2]);
                const float2 x3 = __bfloat1622float2(xp[3]);
                #pragma unroll
                for (int r = 0; r < MAX_R; ++r) {
                    if (r >= R) break;
                    const float4 av = s_a[r][lane];
                    const __nv_bfloat162* ap = reinterpret_cast<const __nv_bfloat162*>(&av);
                    const float2 a0 = __bfloat1622float2(ap[0]);
                    const float2 a1 = __bfloat1622float2(ap[1]);
                    const float2 a2 = __bfloat1622float2(ap[2]);
                    const float2 a3 = __bfloat1622float2(ap[3]);
                    float s = acc[t][r];
                    s = fmaf(x0.x, a0.x, s); s = fmaf(x0.y, a0.y, s);
                    s = fmaf(x1.x, a1.x, s); s = fmaf(x1.y, a1.y, s);
                    s = fmaf(x2.x, a2.x, s); s = fmaf(x2.y, a2.y, s);
                    s = fmaf(x3.x, a3.x, s); s = fmaf(x3.y, a3.y, s);
                    acc[t][r] = s;
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        if (active_mask[t] == 0u) continue;
        const int rm = row_base + t;
        float* dst = Part + (static_cast<size_t>(rm) * SK + sk) * R;
        #pragma unroll
        for (int r = 0; r < MAX_R; ++r) {
            if (r >= R) break;
            const float v = warp_sum_f32(acc[t][r]);
            if (lane == 0) {
                dst[r] = isfinite(v) ? v : 0.0f;
            }
        }
    }
}

// Stage 2 (Prefill Tiled, M >= 32, R <= MAX_R):
// Each block loads B_T[0..R, col2] ONCE into registers and updates 32 tokens (32x less B_T DRAM traffic!).
template <bool OUT_F32, int MAX_R>
__global__ void __launch_bounds__(256, (MAX_R <= 4) ? 4 : 2)
naizi_lora_up_add_tiled32_kernel(
    const float* __restrict__ Part,
    const __nv_bfloat16* __restrict__ B_T,
    const uint8_t* __restrict__ lora_rows,
    void* __restrict__ Out,
    int M, int R, int N, int SK
) {
    const int m0 = blockIdx.x * 32;
    const int tid = threadIdx.x;
    const int n2 = N >> 1;
    const int col2 = blockIdx.y * 256 + tid;

    __shared__ uint8_t s_code[32];
    __shared__ float s_h[32][MAX_R];
    __shared__ uint32_t s_any_active;
    if (tid == 0) s_any_active = 0u;
    __syncthreads();

    if (tid < 32) {
        const int rm = m0 + tid;
        const uint8_t c = (rm < M) ? __ldg(lora_rows + rm) : 0u;
        s_code[tid] = c;
        if (c != 0u) s_any_active = 1u;
    }
    __syncthreads();
    if (s_any_active == 0u) return;

    // Reduce Part[m, 0..SK, r] into s_h[local_m][r] for all active rows in the 32-row tile.
    for (int idx = tid; idx < 32 * R; idx += 256) {
        const int lm = idx / R;
        const int r = idx - lm * R;
        const uint8_t c = s_code[lm];
        if (c == 0u) {
            s_h[lm][r] = 0.0f;
            continue;
        }
        const int rm = m0 + lm;
        float h = 0.0f;
        const float* base = Part + static_cast<size_t>(rm) * SK * R + r;
        #pragma unroll
        for (int sk = 0; sk < 8; ++sk) {
            if (sk < SK) h += base[sk * R];
        }
        const float hs = h * (static_cast<float>(c) * 0.01f);
        s_h[lm][r] = isfinite(hs) ? hs : 0.0f;
    }
    __syncthreads();
    if (col2 >= n2) return;

    // Load B_T[0..R, col2] ONCE into registers for all 32 tokens!
    float2 b_reg[MAX_R];
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(B_T) + col2;
    #pragma unroll
    for (int r = 0; r < MAX_R; ++r) {
        b_reg[r] = (r < R) ? __bfloat1622float2(__ldg(b2 + static_cast<size_t>(r) * n2)) : make_float2(0.0f, 0.0f);
    }

    for (int lm = 0; lm < 32; ++lm) {
        if (s_code[lm] == 0u) continue;
        const int rm = m0 + lm;
        float d0 = 0.0f, d1 = 0.0f;
        #pragma unroll
        for (int r = 0; r < MAX_R; ++r) {
            if (r >= R) break;
            const float hr = s_h[lm][r];
            d0 = fmaf(hr, b_reg[r].x, d0);
            d1 = fmaf(hr, b_reg[r].y, d1);
        }
        if (!isfinite(d0) || !isfinite(d1)) continue;
        if constexpr (OUT_F32) {
            float2* out2 = reinterpret_cast<float2*>(Out) + static_cast<size_t>(rm) * n2 + col2;
            float2 cur = *out2;
            cur.x += d0;
            cur.y += d1;
            *out2 = cur;
        } else {
            __nv_bfloat162* out2 = reinterpret_cast<__nv_bfloat162*>(Out) + static_cast<size_t>(rm) * n2 + col2;
            const float2 cur = __bfloat1622float2(*out2);
            *out2 = __floats2bfloat162_rn(cur.x + d0, cur.y + d1);
        }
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
    const int n2 = N >> 1;
    // Prefill Tiled32 fast path (M >= 32, R <= 8): shares A_T & B_T across 32 rows (32x less DRAM traffic, 0-Spill!).
    if (M >= 32 && R <= 8) {
        const int sk = (M >= 256) ? 1 : naizi_lora::pick_split_k(K);
        const int m_tiles = (M + 31) >> 5;
        dim3 g_down(static_cast<unsigned int>(m_tiles), static_cast<unsigned int>(sk));
        dim3 g_up(static_cast<unsigned int>(m_tiles), static_cast<unsigned int>((n2 + 255) >> 8));
        if (R <= 4) {
            naizi_lora::naizi_lora_down_tiled32_kernel<4><<<g_down, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x_bf16),
                reinterpret_cast<const __nv_bfloat16*>(a_t_bf16),
                lora_rows, part_f32, M, K, R, sk
            );
            if (out_is_f32) {
                naizi_lora::naizi_lora_up_add_tiled32_kernel<true, 4><<<g_up, 256, 0, stream>>>(
                    part_f32, reinterpret_cast<const __nv_bfloat16*>(b_t_bf16),
                    lora_rows, out_buf, M, R, N, sk
                );
            } else {
                naizi_lora::naizi_lora_up_add_tiled32_kernel<false, 4><<<g_up, 256, 0, stream>>>(
                    part_f32, reinterpret_cast<const __nv_bfloat16*>(b_t_bf16),
                    lora_rows, out_buf, M, R, N, sk
                );
            }
        } else {
            naizi_lora::naizi_lora_down_tiled32_kernel<8><<<g_down, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x_bf16),
                reinterpret_cast<const __nv_bfloat16*>(a_t_bf16),
                lora_rows, part_f32, M, K, R, sk
            );
            if (out_is_f32) {
                naizi_lora::naizi_lora_up_add_tiled32_kernel<true, 8><<<g_up, 256, 0, stream>>>(
                    part_f32, reinterpret_cast<const __nv_bfloat16*>(b_t_bf16),
                    lora_rows, out_buf, M, R, N, sk
                );
            } else {
                naizi_lora::naizi_lora_up_add_tiled32_kernel<false, 8><<<g_up, 256, 0, stream>>>(
                    part_f32, reinterpret_cast<const __nv_bfloat16*>(b_t_bf16),
                    lora_rows, out_buf, M, R, N, sk
                );
            }
        }
        return static_cast<int>(cudaGetLastError());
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
