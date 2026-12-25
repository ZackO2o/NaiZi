#include "naizi_ops.h"
#include "naizi_quant_dequant.cuh"
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math.h>

using namespace naizi;

//Device-side 512B L1-cached LUT for FP8 -> BF16
__device__ __nv_bfloat16 g_fp8_bf16_lut[256];

static float host_decode_fp8(uint8_t b) {
    int sign = (b >> 7) & 1;
    int exp  = (b >> 3) & 0xF;
    int mant = b & 0x7;
    if (exp == 0) return (mant == 0) ? 0.0f : (sign ? -1.0f : 1.0f) * mant * ldexpf(1.0f, -9);
    if (exp == 15 && mant == 7) return 0.0f;
    float v = (1.0f + mant / 8.0f) * ldexpf(1.0f, exp - 7);
    return sign ? -v : v;
}

void init_fp8_lut_current_device() {
    __nv_bfloat16 h_lut[256];
    for (int i = 0; i < 256; ++i) h_lut[i] = __float2bfloat16(host_decode_fp8(static_cast<uint8_t>(i)));
    cudaMemcpyToSymbol(g_fp8_bf16_lut, h_lut, sizeof(h_lut));
}

//Helper: decode 16 FP8 bytes (uint4) ONCE into 8 x __nv_bfloat162 registers!
__device__ __forceinline__ void decode_fp8_u4_to_bf162(uint4 w, __nv_bfloat162 out[8]) {
    auto dec4 = [](uint32_t u, __nv_bfloat162& a, __nv_bfloat162& b) {
        a = __halves2bfloat162(__ldg(g_fp8_bf16_lut + (u & 0xFFu)),         __ldg(g_fp8_bf16_lut + ((u >> 8) & 0xFFu)));
        b = __halves2bfloat162(__ldg(g_fp8_bf16_lut + ((u >> 16) & 0xFFu)), __ldg(g_fp8_bf16_lut + ((u >> 24) & 0xFFu)));
    };
    dec4(w.x, out[0], out[1]);
    dec4(w.y, out[2], out[3]);
    dec4(w.z, out[4], out[5]);
    dec4(w.w, out[6], out[7]);
}

__device__ __forceinline__ float dot16_bf162(const __nv_bfloat162 w[8], const __nv_bfloat162* p0, const __nv_bfloat162* p1) {
    __nv_bfloat162 b = __hmul2(w[0], p0[0]);
    b = __hfma2(w[1], p0[1], b);
    b = __hfma2(w[2], p0[2], b);
    b = __hfma2(w[3], p0[3], b);
    b = __hfma2(w[4], p1[0], b);
    b = __hfma2(w[5], p1[1], b);
    b = __hfma2(w[6], p1[2], b);
    b = __hfma2(w[7], p1[3], b);
    float2 f = __bfloat1622float2(b);
    return f.x + f.y;
}

//Hardware Blackwell sm_121a FP8 E4M3 -> FP32 decoder (ZERO memory/LUT lookups!)
__device__ __forceinline__ void decode_fp8_u4_to_f32_sm121(uint4 w, float out[16]) {
#if __CUDA_ARCH__ >= 890
    auto dec4 = [](uint32_t u, float* dst) {
        uint32_t h01, h23;
        uint16_t lo = static_cast<uint16_t>(u & 0xFFFFu);
        uint16_t hi = static_cast<uint16_t>(u >> 16);
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h01) : "h"(lo));
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h23) : "h"(hi));
        float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h01));
        float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&h23));
        dst[0] = f01.x; dst[1] = f01.y; dst[2] = f23.x; dst[3] = f23.y;
    };
    dec4(w.x, out + 0);
    dec4(w.y, out + 4);
    dec4(w.z, out + 8);
    dec4(w.w, out + 12);
#else
    __nv_bfloat162 tmp[8];
    decode_fp8_u4_to_bf162(w, tmp);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float2 f = __bfloat1622float2(tmp[j]);
        out[2 * j] = f.x;
        out[2 * j + 1] = f.y;
    }
#endif
}

__device__ __forceinline__ uint64_t make_fp8_evict_first_policy() {
#if __CUDA_ARCH__ >= 800
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
#else
    return 0ull;
#endif
}

//Streaming L2::evict_first 128-bit load for huge FP8 weight matrices (150MB engram.wkv)
//Preserves GB10's 24 MiB L2 cache for hot activations, KV rings, and mHC states!
__device__ __forceinline__ uint4 ld_fp8_evict_first_u4(const uint4* ptr, uint64_t pol) {
#if __CUDA_ARCH__ >= 800
    uint32_t x, y, z, w;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
        : "=r"(x), "=r"(y), "=r"(z), "=r"(w)
        : "l"(ptr), "l"(pol)
    );
    return make_uint4(x, y, z, w);
#else
    (void)pol;
    return __ldg(ptr);
#endif
}

//============================================================================
//1b. Blackwell sm_121a 192-CTA Persistent Shared-X Native-FP8 GEMV (M <= 8)
//    - Caches ALL M*K inputs in Shared Memory ONCE per CTA (0 L1/L2 traffic for X!)
//    - Uses hardware cvt.rn.f16x2.e4m3x2 (0 LUT memory traffic!)
//    - Streaming L2::evict_first on w_u4 so 150MB engram.wkv never trashes 24MB L2!
//============================================================================
template <int MAX_M, bool OUT_F32, bool ACCUM_F32>
__global__ __launch_bounds__(256)
void fp8_block32_sm121_smemx_kernel(
    const __nv_bfloat16* __restrict__ x,      //[M, K]
    const uint8_t* __restrict__ w_fp8,        //[N, K]
    const uint8_t* __restrict__ w_scale,      //[N/32, K/32]
    void* __restrict__ y,                     //[M, N]
    int M, int N, int K
) {
    extern __shared__ __nv_bfloat16 s_x[]; //[M * K]
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;

    //1. Cooperatively load ALL M*K inputs into SMEM ONCE (128-bit float4 coalesced!)
    const int mk8 = (M * K) >> 3;
    const float4* x_f4 = reinterpret_cast<const float4*>(x);
    float4* sx_f4 = reinterpret_cast<float4*>(s_x);
    for (int idx = tid; idx < mk8; idx += 256) {
        sx_f4[idx] = __ldg(x_f4 + idx);
    }
    __syncthreads();

    const int k_blocks = K >> 5;
    const int k_u4     = K >> 4;
    const int stride_n = gridDim.x * 8;
    const uint64_t l2_pol = make_fp8_evict_first_policy();

    for (int n = blockIdx.x * 8 + warp_id; n < N; n += stride_n) {
        const uint8_t* s_row = w_scale + static_cast<size_t>(n >> 5) * k_blocks;
        const uint4* w_u4    = reinterpret_cast<const uint4*>(w_fp8 + static_cast<size_t>(n) * K);

        float acc[MAX_M];
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

        for (int i = lane; i < k_u4; i += 32) {
            const float sc = decode_ue8m0(__ldg(s_row + (i >> 1)));
            float dw[16];
            decode_fp8_u4_to_f32_sm121(ld_fp8_evict_first_u4(w_u4 + i, l2_pol), dw);
            #pragma unroll
            for (int j = 0; j < 16; ++j) dw[j] *= sc;

            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (MAX_M == 1 || m < M) {
                    const float4* xm4 = reinterpret_cast<const float4*>(s_x + static_cast<size_t>(m) * K + (i << 4));
                    float4 x0 = xm4[0];
                    float4 x1 = xm4[1];
                    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
                    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
                    float a = acc[m];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 f = __bfloat1622float2(p0[j]);
                        a = fmaf(dw[2 * j],     f.x, a);
                        a = fmaf(dw[2 * j + 1], f.y, a);
                    }
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 f = __bfloat1622float2(p1[j]);
                        a = fmaf(dw[8 + 2 * j],     f.x, a);
                        a = fmaf(dw[8 + 2 * j + 1], f.y, a);
                    }
                    acc[m] = a;
                }
            }
        }

        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (MAX_M == 1 || m < M) {
                float s = warp_reduce_sum(acc[m]);
                if (lane == 0) {
                    if constexpr (OUT_F32) {
                        float* yf = reinterpret_cast<float*>(y);
                        if constexpr (ACCUM_F32) yf[static_cast<size_t>(m) * N + n] += s;
                        else                     yf[static_cast<size_t>(m) * N + n]  = s;
                    } else {
                        reinterpret_cast<__nv_bfloat16*>(y)[static_cast<size_t>(m) * N + n] = __float2bfloat16(s);
                    }
                }
            }
        }
    }
}

//1c. Blackwell sm_121a Single-Pass L2-Resident-X Native-FP8 GEMV for M=9..16!
//    Streams 75 MiB engram.wkv ONCE (instead of 2x m0=0,8 passes!), 0B SMEM -> full 128 KiB L1 + 24 MiB L2 for X!
template <int MAX_M, bool OUT_F32, bool ACCUM_F32>
__global__ __launch_bounds__(256, 4)
void fp8_block32_sm121_l2x_kernel(
    const __nv_bfloat16* __restrict__ x,      //[M, K]
    const uint8_t* __restrict__ w_fp8,        //[N, K]
    const uint8_t* __restrict__ w_scale,      //[N/32, K/32]
    void* __restrict__ y,                     //[M, N]
    int M, int N, int K
) {
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;

    const int k_blocks = K >> 5;
    const int k_u4     = K >> 4;
    const int stride_n = gridDim.x * 8;
    const uint64_t l2_pol = make_fp8_evict_first_policy();

    for (int n = blockIdx.x * 8 + warp_id; n < N; n += stride_n) {
        const uint8_t* s_row = w_scale + static_cast<size_t>(n >> 5) * k_blocks;
        const uint4* w_u4    = reinterpret_cast<const uint4*>(w_fp8 + static_cast<size_t>(n) * K);

        float acc[MAX_M];
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

        for (int i = lane; i < k_u4; i += 32) {
            const float sc = decode_ue8m0(__ldg(s_row + (i >> 1)));
            float dw[16];
            decode_fp8_u4_to_f32_sm121(ld_fp8_evict_first_u4(w_u4 + i, l2_pol), dw);
            #pragma unroll
            for (int j = 0; j < 16; ++j) dw[j] *= sc;

            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < M) {
                    const float4* xm4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(m) * K + (i << 4));
                    float4 x0 = __ldg(xm4);
                    float4 x1 = __ldg(xm4 + 1);
                    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
                    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
                    float a = acc[m];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 f = __bfloat1622float2(p0[j]);
                        a = fmaf(dw[2 * j],     f.x, a);
                        a = fmaf(dw[2 * j + 1], f.y, a);
                    }
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 f = __bfloat1622float2(p1[j]);
                        a = fmaf(dw[8 + 2 * j],     f.x, a);
                        a = fmaf(dw[8 + 2 * j + 1], f.y, a);
                    }
                    acc[m] = a;
                }
            }
        }

        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                float s = warp_reduce_sum(acc[m]);
                if (lane == 0) {
                    if constexpr (OUT_F32) {
                        float* yf = reinterpret_cast<float*>(y);
                        if constexpr (ACCUM_F32) yf[static_cast<size_t>(m) * N + n] += s;
                        else                     yf[static_cast<size_t>(m) * N + n]  = s;
                    } else {
                        reinterpret_cast<__nv_bfloat16*>(y)[static_cast<size_t>(m) * N + n] = __float2bfloat16(s);
                    }
                }
            }
        }
    }
}

//============================================================================
//1. Peak-Bandwidth sm_80 Hoisted-Decode BF162 FP8 Block-[32,32] GEMV (M <= 8)
//   Decodes FP8 weights ONCE per K-tile and reuses across ALL M tokens in registers!
//============================================================================
template <int MAX_M, bool OUT_F32, bool ACCUM_F32, int WARPS_PER_BLOCK>
__global__ void fp8_block32_gemv_bf162_kernel(
    const __nv_bfloat16* __restrict__ x,      //[M, K]
    const uint8_t* __restrict__ w_fp8,        //[N, K]
    const uint8_t* __restrict__ w_scale,      //[N/32, K/32]
    void* __restrict__ y,                     //[M, N]
    int M, int N, int K
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    //Use 2-row ILP for M <= 4, 1-row for M > 4 to avoid register spills!
    constexpr int ROWS_PER_WARP = (MAX_M <= 4) ? 2 : 1;
    const int n0 = (blockIdx.x * WARPS_PER_BLOCK + warp_id) * ROWS_PER_WARP;
    if (n0 >= N) return;
    const bool has_n1 = (ROWS_PER_WARP == 2) && ((n0 + 1) < N);

    const int k_blocks = K >> 5;
    const int k_u4     = K >> 4;
    const uint8_t* s_row = w_scale + static_cast<size_t>(n0 >> 5) * k_blocks;
    const uint4* w0_u4 = reinterpret_cast<const uint4*>(w_fp8 + static_cast<size_t>(n0) * K);
    const uint4* w1_u4 = has_n1 ? reinterpret_cast<const uint4*>(w_fp8 + static_cast<size_t>(n0 + 1) * K) : w0_u4;

    float acc0[MAX_M];
    float acc1[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    for (int i = lane; i < k_u4; i += 32) {
        const float sc = decode_ue8m0(__ldg(s_row + (i >> 1)));
        __nv_bfloat162 dw0[8];
        decode_fp8_u4_to_bf162(__ldg(w0_u4 + i), dw0);
        __nv_bfloat162 dw1[8];
        if constexpr (ROWS_PER_WARP == 2) {
            if (has_n1) decode_fp8_u4_to_bf162(__ldg(w1_u4 + i), dw1);
        }

        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const float4* xm4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(m) * K + (i << 4));
                float4 x0 = __ldg(xm4);
                float4 x1 = __ldg(xm4 + 1);
                const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
                const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&x1);

                acc0[m] = fmaf(dot16_bf162(dw0, p0, p1), sc, acc0[m]);
                if constexpr (ROWS_PER_WARP == 2) {
                    if (has_n1) acc1[m] = fmaf(dot16_bf162(dw1, p0, p1), sc, acc1[m]);
                }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float s0 = warp_reduce_sum(acc0[m]);
            float s1 = (ROWS_PER_WARP == 2 && has_n1) ? warp_reduce_sum(acc1[m]) : 0.0f;
            if (lane == 0) {
                if constexpr (OUT_F32) {
                    float* yf = reinterpret_cast<float*>(y);
                    if constexpr (ACCUM_F32) {
                        yf[static_cast<size_t>(m) * N + n0] += s0;
                        if constexpr (ROWS_PER_WARP == 2) { if (has_n1) yf[static_cast<size_t>(m) * N + n0 + 1] += s1; }
                    } else {
                        yf[static_cast<size_t>(m) * N + n0] = s0;
                        if constexpr (ROWS_PER_WARP == 2) { if (has_n1) yf[static_cast<size_t>(m) * N + n0 + 1] = s1; }
                    }
                } else {
                    __nv_bfloat16* yb = reinterpret_cast<__nv_bfloat16*>(y);
                    yb[static_cast<size_t>(m) * N + n0] = __float2bfloat16(s0);
                    if constexpr (ROWS_PER_WARP == 2) { if (has_n1) yb[static_cast<size_t>(m) * N + n0 + 1] = __float2bfloat16(s1); }
                }
            }
        }
    }
}

__global__ void dequant_fp8_block32_to_bf16_kernel(
    const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ w_scale,
    __nv_bfloat16* __restrict__ w_bf16,
    int N, int K
) {
    const int k_blocks = K >> 5;
    const size_t total_u4 = static_cast<size_t>(N) * (K >> 4);
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_u4) return;

    const int u4_per_row = K >> 4;
    const int n = static_cast<int>(idx / u4_per_row);
    const int c16 = static_cast<int>(idx % u4_per_row);
    const int kb = c16 >> 1;
    const float sc = decode_ue8m0(__ldg(w_scale + static_cast<size_t>(n >> 5) * k_blocks + kb));

    float dw[16];
    decode_fp8_u4_to_f32_sm121(__ldg(reinterpret_cast<const uint4*>(w_fp8) + idx), dw);
    __nv_bfloat162 out_v[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        out_v[i] = __floats2bfloat162_rn(dw[2 * i] * sc, dw[2 * i + 1] * sc);
    }

    float4* dst = reinterpret_cast<float4*>(w_bf16 + idx * 16);
    dst[0] = reinterpret_cast<const float4*>(out_v)[0];
    dst[1] = reinterpret_cast<const float4*>(out_v)[1];
}

template <int MAX_M>
__global__ void fp8_grouped_wo_a_gemv_bf162_kernel(
    const __nv_bfloat16* __restrict__ x,      //[M, G, K]
    const uint8_t* __restrict__ w_fp8,        //[G*N, K]
    const uint8_t* __restrict__ w_scale,      //[G*N/32, K/32]
    __nv_bfloat16* __restrict__ y,            //[M, G*N]
    int M, int G, int N, int K
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    constexpr int ROWS_PER_WARP = (MAX_M <= 4) ? 2 : 1;
    const int gn0     = (blockIdx.x * 8 + warp_id) * ROWS_PER_WARP;
    const int total_n = G * N;
    if (gn0 >= total_n) return;

    const int g = gn0 / N;
    const int k_blocks = K >> 5;
    const int k_u4     = K >> 4;
    const uint8_t* s_row = w_scale + static_cast<size_t>(gn0 >> 5) * k_blocks;
    const uint4* w0_u4 = reinterpret_cast<const uint4*>(w_fp8 + static_cast<size_t>(gn0) * K);
    const uint4* w1_u4 = (ROWS_PER_WARP == 2) ? reinterpret_cast<const uint4*>(w_fp8 + static_cast<size_t>(gn0 + 1) * K) : w0_u4;

    float acc0[MAX_M], acc1[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    for (int i = lane; i < k_u4; i += 32) {
        const float sc = decode_ue8m0(__ldg(s_row + (i >> 1)));
        __nv_bfloat162 dw0[8];
        decode_fp8_u4_to_bf162(__ldg(w0_u4 + i), dw0);
        __nv_bfloat162 dw1[8];
        if constexpr (ROWS_PER_WARP == 2) {
            decode_fp8_u4_to_bf162(__ldg(w1_u4 + i), dw1);
        }

        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const float4* xm4 = reinterpret_cast<const float4*>(x + (static_cast<size_t>(m) * G + g) * K + (i << 4));
                float4 x0 = __ldg(xm4);
                float4 x1 = __ldg(xm4 + 1);
                const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
                const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&x1);

                acc0[m] = fmaf(dot16_bf162(dw0, p0, p1), sc, acc0[m]);
                if constexpr (ROWS_PER_WARP == 2) {
                    acc1[m] = fmaf(dot16_bf162(dw1, p0, p1), sc, acc1[m]);
                }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float s0 = warp_reduce_sum(acc0[m]);
            float s1 = (ROWS_PER_WARP == 2) ? warp_reduce_sum(acc1[m]) : 0.0f;
            if (lane == 0) {
                y[static_cast<size_t>(m) * total_n + gn0] = __float2bfloat16(s0);
                if constexpr (ROWS_PER_WARP == 2) {
                    y[static_cast<size_t>(m) * total_n + gn0 + 1] = __float2bfloat16(s1);
                }
            }
        }
    }
}

__global__ void act_quant_dequant_fp8_kernel(__nv_bfloat16* __restrict__ x, int M, int K) {
    const int k_blocks = K >> 5;
    const int blk_idx = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (blk_idx >= M * k_blocks) return;

    __nv_bfloat16* ptr = x + static_cast<size_t>(blk_idx) * 32;
    float v = __bfloat162float(ptr[lane]);
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    amax = fmaxf(amax, 1e-4f);
    float scale = fast_round_scale_pow2(amax * (1.0f / 448.0f));
    float q = quant_dequant_fp8_e4m3_scalar(v / scale);
    ptr[lane] = __float2bfloat16(q * scale);
}

__global__ void act_quant_dequant_fp4_kernel(
    __nv_bfloat16* __restrict__ x, int M, int K, int block_size, int use_e4m3_scale
) {
    const int groups32 = K >> 5;
    const int g_idx = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (g_idx >= M * groups32) return;

    __nv_bfloat16* ptr = x + static_cast<size_t>(g_idx) * 32;
    float v = __bfloat162float(ptr[lane]);
    float amax = fabsf(v);
    int max_off = (block_size == 16) ? 8 : 16;
    for (int off = max_off; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    float scale;
    if (use_e4m3_scale) {
        amax = fmaxf(amax, 6.0f * 0.001953125f);
        scale = quant_dequant_fp8_e4m3_scalar(amax * (1.0f / 6.0f));
    } else {
        amax = fmaxf(amax, 6.0f * 1.17549435e-38f);
        scale = fast_round_scale_pow2(amax * (1.0f / 6.0f));
    }
    float scaled = fminf(fmaxf(v / scale, -6.0f), 6.0f);
    float mag = fabsf(scaled);
    float qmag;
    if      (mag <= 0.25f) qmag = 0.0f;
    else if (mag <  0.75f) qmag = 0.5f;
    else if (mag <= 1.25f) qmag = 1.0f;
    else if (mag <  1.75f) qmag = 1.5f;
    else if (mag <= 2.50f) qmag = 2.0f;
    else if (mag <  3.50f) qmag = 3.0f;
    else if (mag <= 5.00f) qmag = 4.0f;
    else                   qmag = 6.0f;
    float q = (scaled < 0.0f) ? -qmag : qmag;
    ptr[lane] = __float2bfloat16(q * scale);
}

//Fast BF162 GEMV for lm_head & compressor/indexer (M <= 8 -> 100% parity between M=1 and M=6!)
template <int MAX_M, bool OUT_F32>
__global__ void bf16_gemv_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    void* __restrict__ y,
    int M, int N, int K
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    constexpr int ROWS_PER_WARP = (MAX_M <= 4) ? 2 : 1;
    const int n0      = (blockIdx.x * 8 + warp_id) * ROWS_PER_WARP;
    if (n0 >= N) return;
    const bool has_n1 = (ROWS_PER_WARP == 2) && ((n0 + 1) < N);

    const int k8 = K >> 3;
    const float4* w0_row = reinterpret_cast<const float4*>(w + static_cast<size_t>(n0) * K);
    const float4* w1_row = has_n1 ? reinterpret_cast<const float4*>(w + static_cast<size_t>(n0 + 1) * K) : w0_row;

    float acc0[MAX_M], acc1[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    for (int i = lane; i < k8; i += 32) {
        float4 wv0 = __ldg(w0_row + i);
        const __nv_bfloat162* wp0 = reinterpret_cast<const __nv_bfloat162*>(&wv0);
        float4 wv1;
        if constexpr (ROWS_PER_WARP == 2) {
            if (has_n1) wv1 = __ldg(w1_row + i);
        }
        const __nv_bfloat162* wp1 = reinterpret_cast<const __nv_bfloat162*>(&wv1);
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                float4 xv = __ldg(reinterpret_cast<const float4*>(x + static_cast<size_t>(m) * K) + i);
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
                __nv_bfloat162 b0 = __hmul2(wp0[0], xp[0]);
                b0 = __hfma2(wp0[1], xp[1], b0);
                b0 = __hfma2(wp0[2], xp[2], b0);
                b0 = __hfma2(wp0[3], xp[3], b0);
                float2 f0 = __bfloat1622float2(b0);
                acc0[m] += f0.x + f0.y;
                if constexpr (ROWS_PER_WARP == 2) {
                    if (has_n1) {
                        __nv_bfloat162 b1 = __hmul2(wp1[0], xp[0]);
                        b1 = __hfma2(wp1[1], xp[1], b1);
                        b1 = __hfma2(wp1[2], xp[2], b1);
                        b1 = __hfma2(wp1[3], xp[3], b1);
                        float2 f1 = __bfloat1622float2(b1);
                        acc1[m] += f1.x + f1.y;
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float s0 = warp_reduce_sum(acc0[m]);
            float s1 = (ROWS_PER_WARP == 2 && has_n1) ? warp_reduce_sum(acc1[m]) : 0.0f;
            if (lane == 0) {
                if constexpr (OUT_F32) {
                    reinterpret_cast<float*>(y)[static_cast<size_t>(m) * N + n0] = s0;
                    if constexpr (ROWS_PER_WARP == 2) { if (has_n1) reinterpret_cast<float*>(y)[static_cast<size_t>(m) * N + n0 + 1] = s1; }
                } else {
                    reinterpret_cast<__nv_bfloat16*>(y)[static_cast<size_t>(m) * N + n0] = __float2bfloat16(s0);
                    if constexpr (ROWS_PER_WARP == 2) { if (has_n1) reinterpret_cast<__nv_bfloat16*>(y)[static_cast<size_t>(m) * N + n0 + 1] = __float2bfloat16(s1); }
                }
            }
        }
    }
}

//Fused Shared Expert W1 + W3 + Clamped-SwiGLU (Hoisted FP8 decode -> 4.7x faster at M=6!)
template <int MAX_M>
__global__ void fp8_shared_w1w3_swiglu_gemv_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w1_fp8, const uint8_t* __restrict__ s1,
    const uint8_t* __restrict__ w3_fp8, const uint8_t* __restrict__ s3,
    __nv_bfloat16* __restrict__ out,
    int M, int N, int K, float swiglu_limit
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int n       = blockIdx.x * 4 + warp_id;
    if (n >= N) return;

    const int k_blocks = K >> 5;
    const int k_u4     = K >> 4;
    const uint8_t* s1_row = s1 + static_cast<size_t>(n >> 5) * k_blocks;
    const uint8_t* s3_row = s3 + static_cast<size_t>(n >> 5) * k_blocks;
    const uint4* w1_u4 = reinterpret_cast<const uint4*>(w1_fp8 + static_cast<size_t>(n) * K);
    const uint4* w3_u4 = reinterpret_cast<const uint4*>(w3_fp8 + static_cast<size_t>(n) * K);

    float acc1[MAX_M], acc3[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) { acc1[m] = 0.0f; acc3[m] = 0.0f; }

    for (int i = lane; i < k_u4; i += 32) {
        const float sc1 = decode_ue8m0(__ldg(s1_row + (i >> 1)));
        const float sc3 = decode_ue8m0(__ldg(s3_row + (i >> 1)));
        __nv_bfloat162 dw1[8], dw3[8];
        decode_fp8_u4_to_bf162(__ldg(w1_u4 + i), dw1);
        decode_fp8_u4_to_bf162(__ldg(w3_u4 + i), dw3);

        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const float4* xm4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(m) * K + (i << 4));
                float4 x0 = __ldg(xm4);
                float4 x1 = __ldg(xm4 + 1);
                const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
                const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&x1);

                acc1[m] = fmaf(dot16_bf162(dw1, p0, p1), sc1, acc1[m]);
                acc3[m] = fmaf(dot16_bf162(dw3, p0, p1), sc3, acc3[m]);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float g = warp_reduce_sum(acc1[m]);
            float u = warp_reduce_sum(acc3[m]);
            if (lane == 0) {
                if (swiglu_limit > 0.0f) {
                    g = fminf(g, swiglu_limit);
                    u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
                }
                out[static_cast<size_t>(m) * N + n] = __float2bfloat16((g / (1.0f + expf(-g))) * u);
            }
        }
    }
}

//Fused wq_a (1280) + wkv (512) = 1792 rows (Hoisted FP8 decode -> 3.5x faster at M=6!)
template <int MAX_M>
__global__ void fp8_fused_qkv_gemv_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ wq_fp8, const uint8_t* __restrict__ sq, int nq,
    const uint8_t* __restrict__ wkv_fp8, const uint8_t* __restrict__ skv, int nkv,
    __nv_bfloat16* __restrict__ yq, __nv_bfloat16* __restrict__ ykv,
    int M, int K
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    constexpr int ROWS_PER_WARP = (MAX_M <= 4) ? 2 : 1;
    const int g_row0  = (blockIdx.x * 4 + warp_id) * ROWS_PER_WARP;
    const int tot_n   = nq + nkv;
    if (g_row0 >= tot_n) return;

    const bool is_q = (g_row0 < nq);
    const int n0 = is_q ? g_row0 : (g_row0 - nq);
    const int N  = is_q ? nq : nkv;
    const uint8_t* w_base = is_q ? wq_fp8 : wkv_fp8;
    const uint8_t* s_base = is_q ? sq : skv;
    __nv_bfloat16* y_base = is_q ? yq : ykv;

    const int k_blocks = K >> 5;
    const int k_u4     = K >> 4;
    const uint8_t* s_row = s_base + static_cast<size_t>(n0 >> 5) * k_blocks;
    const uint4* w0_u4 = reinterpret_cast<const uint4*>(w_base + static_cast<size_t>(n0) * K);
    const uint4* w1_u4 = (ROWS_PER_WARP == 2) ? reinterpret_cast<const uint4*>(w_base + static_cast<size_t>(n0 + 1) * K) : w0_u4;

    float acc0[MAX_M], acc1[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    for (int i = lane; i < k_u4; i += 32) {
        const float sc = decode_ue8m0(__ldg(s_row + (i >> 1)));
        __nv_bfloat162 dw0[8];
        decode_fp8_u4_to_bf162(__ldg(w0_u4 + i), dw0);
        __nv_bfloat162 dw1[8];
        if constexpr (ROWS_PER_WARP == 2) {
            decode_fp8_u4_to_bf162(__ldg(w1_u4 + i), dw1);
        }

        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const float4* xm4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(m) * K + (i << 4));
                float4 x0 = __ldg(xm4);
                float4 x1 = __ldg(xm4 + 1);
                const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
                const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&x1);

                acc0[m] = fmaf(dot16_bf162(dw0, p0, p1), sc, acc0[m]);
                if constexpr (ROWS_PER_WARP == 2) {
                    acc1[m] = fmaf(dot16_bf162(dw1, p0, p1), sc, acc1[m]);
                }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float s0 = warp_reduce_sum(acc0[m]);
            float s1 = (ROWS_PER_WARP == 2) ? warp_reduce_sum(acc1[m]) : 0.0f;
            if (lane == 0) {
                y_base[static_cast<size_t>(m) * N + n0] = __float2bfloat16(s0);
                if constexpr (ROWS_PER_WARP == 2) {
                    y_base[static_cast<size_t>(m) * N + n0 + 1] = __float2bfloat16(s1);
                }
            }
        }
    }
}

extern "C" {

int naizi_fp8_fused_qkv_bf16(
    cublasHandle_t cublas,
    const void* x_bf16,
    const uint8_t* wq_fp8, const uint8_t* sq, int nq,
    const uint8_t* wkv_fp8, const uint8_t* skv, int nkv,
    void* yq_bf16, void* ykv_bf16,
    void* scratch_bf16,
    int M, int K,
    cudaStream_t stream
) {
    if (M <= 0) return 0;
    if (M <= 8) {
        const __nv_bfloat16* x = reinterpret_cast<const __nv_bfloat16*>(x_bf16);
        __nv_bfloat16* yq = reinterpret_cast<__nv_bfloat16*>(yq_bf16);
        __nv_bfloat16* ykv = reinterpret_cast<__nv_bfloat16*>(ykv_bf16);
        dim3 block(128);
        if (M == 1)      fp8_fused_qkv_gemv_kernel<1><<<(nq + nkv + 7) / 8, block, 0, stream>>>(x, wq_fp8, sq, nq, wkv_fp8, skv, nkv, yq, ykv, M, K);
        else if (M <= 4) fp8_fused_qkv_gemv_kernel<4><<<(nq + nkv + 7) / 8, block, 0, stream>>>(x, wq_fp8, sq, nq, wkv_fp8, skv, nkv, yq, ykv, M, K);
        else if (M == 5) fp8_fused_qkv_gemv_kernel<5><<<(nq + nkv + 3) / 4, block, 0, stream>>>(x, wq_fp8, sq, nq, wkv_fp8, skv, nkv, yq, ykv, M, K);
        else if (M == 6) fp8_fused_qkv_gemv_kernel<6><<<(nq + nkv + 3) / 4, block, 0, stream>>>(x, wq_fp8, sq, nq, wkv_fp8, skv, nkv, yq, ykv, M, K);
        else             fp8_fused_qkv_gemv_kernel<8><<<(nq + nkv + 3) / 4, block, 0, stream>>>(x, wq_fp8, sq, nq, wkv_fp8, skv, nkv, yq, ykv, M, K);
        return (int)cudaGetLastError();
    }
    int rc = naizi_fp8_linear_bf16(cublas, x_bf16, wq_fp8, sq, yq_bf16, scratch_bf16, M, nq, K, 0, 0, stream);
    if (rc != 0) return rc;
    return naizi_fp8_linear_bf16(cublas, x_bf16, wkv_fp8, skv, ykv_bf16, scratch_bf16, M, nkv, K, 0, 0, stream);
}

int naizi_fp8_shared_w1w3_swiglu_bf16(
    cublasHandle_t cublas,
    const void* x_bf16,
    const uint8_t* w1_fp8, const uint8_t* s1,
    const uint8_t* w3_fp8, const uint8_t* s3,
    void* out_bf16,
    void* scratch_bf16, void* gate_tmp, void* up_tmp,
    int M, int N, int K, float swiglu_limit,
    cudaStream_t stream
) {
    if (M <= 0) return 0;
    if (M <= 8) {
        dim3 block(128);
        dim3 grid((N + 3) / 4);
        const __nv_bfloat16* x = reinterpret_cast<const __nv_bfloat16*>(x_bf16);
        __nv_bfloat16* y = reinterpret_cast<__nv_bfloat16*>(out_bf16);
        if (M == 1)      fp8_shared_w1w3_swiglu_gemv_kernel<1><<<grid, block, 0, stream>>>(x, w1_fp8, s1, w3_fp8, s3, y, M, N, K, swiglu_limit);
        else if (M <= 4) fp8_shared_w1w3_swiglu_gemv_kernel<4><<<grid, block, 0, stream>>>(x, w1_fp8, s1, w3_fp8, s3, y, M, N, K, swiglu_limit);
        else if (M == 5) fp8_shared_w1w3_swiglu_gemv_kernel<5><<<grid, block, 0, stream>>>(x, w1_fp8, s1, w3_fp8, s3, y, M, N, K, swiglu_limit);
        else if (M == 6) fp8_shared_w1w3_swiglu_gemv_kernel<6><<<grid, block, 0, stream>>>(x, w1_fp8, s1, w3_fp8, s3, y, M, N, K, swiglu_limit);
        else             fp8_shared_w1w3_swiglu_gemv_kernel<8><<<grid, block, 0, stream>>>(x, w1_fp8, s1, w3_fp8, s3, y, M, N, K, swiglu_limit);
        return (int)cudaGetLastError();
    }
    int rc = naizi_fp8_linear_bf16(cublas, x_bf16, w1_fp8, s1, gate_tmp, scratch_bf16, M, N, K, 0, 0, stream);
    if (rc != 0) return rc;
    rc = naizi_fp8_linear_bf16(cublas, x_bf16, w3_fp8, s3, up_tmp, scratch_bf16, M, N, K, 0, 0, stream);
    if (rc != 0) return rc;
    return naizi_clamped_swiglu_bf16(gate_tmp, up_tmp, out_bf16, M * N, swiglu_limit, stream);
}

int naizi_fp8_linear_bf16(
    cublasHandle_t cublas,
    const void* x_bf16,
    const uint8_t* w_fp8,
    const uint8_t* w_scale,
    void* y_out,
    void* scratch_bf16,
    int M, int N, int K,
    int out_f32,
    int accum_f32,
    cudaStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    const __nv_bfloat16* x = reinterpret_cast<const __nv_bfloat16*>(x_bf16);

    const bool engram_fast_m = (M <= 32 && N >= 8192 && K >= 4096);
    if (M <= 8 || engram_fast_m || scratch_bf16 == nullptr) {
        static bool smem96_configured = false;
        static size_t g_max_smem = 49152;
        if (!smem96_configured) {
            smem96_configured = true;
            cudaError_t e = cudaSuccess;
            e = (e == cudaSuccess) ? cudaFuncSetAttribute(fp8_block32_sm121_smemx_kernel<1, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304) : e;
            e = (e == cudaSuccess) ? cudaFuncSetAttribute(fp8_block32_sm121_smemx_kernel<4, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304) : e;
            e = (e == cudaSuccess) ? cudaFuncSetAttribute(fp8_block32_sm121_smemx_kernel<5, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304) : e;
            e = (e == cudaSuccess) ? cudaFuncSetAttribute(fp8_block32_sm121_smemx_kernel<6, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304) : e;
            e = (e == cudaSuccess) ? cudaFuncSetAttribute(fp8_block32_sm121_smemx_kernel<8, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304) : e;
            e = (e == cudaSuccess) ? cudaFuncSetAttribute(fp8_block32_sm121_smemx_kernel<1, true,  false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304) : e;
            e = (e == cudaSuccess) ? cudaFuncSetAttribute(fp8_block32_sm121_smemx_kernel<4, true,  false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304) : e;
            e = (e == cudaSuccess) ? cudaFuncSetAttribute(fp8_block32_sm121_smemx_kernel<5, true,  false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304) : e;
            e = (e == cudaSuccess) ? cudaFuncSetAttribute(fp8_block32_sm121_smemx_kernel<6, true,  false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304) : e;
            e = (e == cudaSuccess) ? cudaFuncSetAttribute(fp8_block32_sm121_smemx_kernel<8, true,  false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304) : e;
            e = (e == cudaSuccess) ? cudaFuncSetAttribute(fp8_block32_sm121_smemx_kernel<1, true,  true >, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304) : e;
            e = (e == cudaSuccess) ? cudaFuncSetAttribute(fp8_block32_sm121_smemx_kernel<4, true,  true >, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304) : e;
            e = (e == cudaSuccess) ? cudaFuncSetAttribute(fp8_block32_sm121_smemx_kernel<5, true,  true >, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304) : e;
            e = (e == cudaSuccess) ? cudaFuncSetAttribute(fp8_block32_sm121_smemx_kernel<6, true,  true >, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304) : e;
            e = (e == cudaSuccess) ? cudaFuncSetAttribute(fp8_block32_sm121_smemx_kernel<8, true,  true >, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304) : e;
            if (e == cudaSuccess) g_max_smem = 98304;
        }
        if (M > 8 && M <= 32 && N >= 2048 && (K % 16 == 0)) {
            const int grid_ctas = (N >= 1536 * 2) ? 192 : ((N + 7) / 8);
            const size_t y_elem_bytes = out_f32 ? sizeof(float) : sizeof(__nv_bfloat16);
            #define LAUNCH_L2X(MM) do { \
                if (out_f32 && accum_f32) { \
                    fp8_block32_sm121_l2x_kernel<MM, true, true><<<grid_ctas, 256, 0, stream>>>(xm, w_fp8, w_scale, ym, cur_m, N, K); \
                } else if (out_f32) { \
                    fp8_block32_sm121_l2x_kernel<MM, true, false><<<grid_ctas, 256, 0, stream>>>(xm, w_fp8, w_scale, ym, cur_m, N, K); \
                } else { \
                    fp8_block32_sm121_l2x_kernel<MM, false, false><<<grid_ctas, 256, 0, stream>>>(xm, w_fp8, w_scale, ym, cur_m, N, K); \
                } \
            } while(0)
            for (int m0 = 0; m0 < M; m0 += 16) {
                const int cur_m = (M - m0 < 16) ? (M - m0) : 16;
                const __nv_bfloat16* xm = x + static_cast<size_t>(m0) * K;
                void* ym = static_cast<uint8_t*>(y_out) + static_cast<size_t>(m0) * N * y_elem_bytes;
                if (cur_m <= 12) { LAUNCH_L2X(12); }
                else             { LAUNCH_L2X(16); }
            }
            #undef LAUNCH_L2X
            return (int)cudaGetLastError();
        }
        const size_t y_elem_bytes = out_f32 ? sizeof(float) : sizeof(__nv_bfloat16);
        for (int m0 = 0; m0 < M; m0 += 8) {
            const int cur_m = (M - m0 < 8) ? (M - m0) : 8;
            const __nv_bfloat16* xm = x + static_cast<size_t>(m0) * K;
            void* ym = static_cast<uint8_t*>(y_out) + static_cast<size_t>(m0) * N * y_elem_bytes;
            const size_t smem_bytes = static_cast<size_t>(cur_m) * K * sizeof(__nv_bfloat16);
            if (N >= 2048 && (K % 16 == 0) && smem_bytes <= g_max_smem) {
                //Blackwell sm_121a 192-CTA Persistent Shared-X Native FP8 path (~250 GB/s!)
                const int grid_ctas = (N >= 1536 * 2) ? 192 : ((N + 7) / 8);
                #define LAUNCH_SM121(MM) do { \
                    if (out_f32 && accum_f32) { \
                        fp8_block32_sm121_smemx_kernel<MM, true, true><<<grid_ctas, 256, smem_bytes, stream>>>(xm, w_fp8, w_scale, ym, cur_m, N, K); \
                    } else if (out_f32) { \
                        fp8_block32_sm121_smemx_kernel<MM, true, false><<<grid_ctas, 256, smem_bytes, stream>>>(xm, w_fp8, w_scale, ym, cur_m, N, K); \
                    } else { \
                        fp8_block32_sm121_smemx_kernel<MM, false, false><<<grid_ctas, 256, smem_bytes, stream>>>(xm, w_fp8, w_scale, ym, cur_m, N, K); \
                    } \
                } while(0)
                if (cur_m == 1)      { LAUNCH_SM121(1); }
                else if (cur_m <= 4) { LAUNCH_SM121(4); }
                else if (cur_m == 5) { LAUNCH_SM121(5); }
                else if (cur_m == 6) { LAUNCH_SM121(6); }
                else                 { LAUNCH_SM121(8); }
                #undef LAUNCH_SM121
            } else if (N <= 1536) {
                dim3 block(128);
                #define LAUNCH_GEMV_S(MM, RPW) do { \
                    dim3 grid((N + (4 * RPW) - 1) / (4 * RPW)); \
                    if (out_f32 && accum_f32) { \
                        fp8_block32_gemv_bf162_kernel<MM, true, true, 4><<<grid, block, 0, stream>>>(xm, w_fp8, w_scale, ym, cur_m, N, K); \
                    } else if (out_f32) { \
                        fp8_block32_gemv_bf162_kernel<MM, true, false, 4><<<grid, block, 0, stream>>>(xm, w_fp8, w_scale, ym, cur_m, N, K); \
                    } else { \
                        fp8_block32_gemv_bf162_kernel<MM, false, false, 4><<<grid, block, 0, stream>>>(xm, w_fp8, w_scale, ym, cur_m, N, K); \
                    } \
                } while(0)
                if (cur_m == 1)      { LAUNCH_GEMV_S(1, 2); }
                else if (cur_m <= 4) { LAUNCH_GEMV_S(4, 2); }
                else if (cur_m == 5) { LAUNCH_GEMV_S(5, 1); }
                else if (cur_m == 6) { LAUNCH_GEMV_S(6, 1); }
                else                 { LAUNCH_GEMV_S(8, 1); }
                #undef LAUNCH_GEMV_S
            } else {
                dim3 block(256);
                #define LAUNCH_GEMV(MM, RPW) do { \
                    dim3 grid((N + (8 * RPW) - 1) / (8 * RPW)); \
                    if (out_f32 && accum_f32) { \
                        fp8_block32_gemv_bf162_kernel<MM, true, true, 8><<<grid, block, 0, stream>>>(xm, w_fp8, w_scale, ym, cur_m, N, K); \
                    } else if (out_f32) { \
                        fp8_block32_gemv_bf162_kernel<MM, true, false, 8><<<grid, block, 0, stream>>>(xm, w_fp8, w_scale, ym, cur_m, N, K); \
                    } else { \
                        fp8_block32_gemv_bf162_kernel<MM, false, false, 8><<<grid, block, 0, stream>>>(xm, w_fp8, w_scale, ym, cur_m, N, K); \
                    } \
                } while(0)
                if (cur_m == 1)      { LAUNCH_GEMV(1, 2); }
                else if (cur_m <= 4) { LAUNCH_GEMV(4, 2); }
                else if (cur_m == 5) { LAUNCH_GEMV(5, 1); }
                else if (cur_m == 6) { LAUNCH_GEMV(6, 1); }
                else                 { LAUNCH_GEMV(8, 1); }
                #undef LAUNCH_GEMV
            }
        }
        return (int)cudaGetLastError();
    }

    //M > 8 Prefill Fast Path: L2-Resident N-Tiled Dequant (N_TILE=2048 -> 12 MiB fits in GB10 24 MiB L2!)
    //+ Blackwell Tensor Core cublasGemmEx (~27x faster than looping M=8 GEMV on engram.wkv [25600, 3072]!)
    cublasSetStream(cublas, stream);
    const float alpha = 1.0f;
    const float beta  = (out_f32 && accum_f32) ? 1.0f : 0.0f;
    cudaDataType_t c_type = out_f32 ? CUDA_R_32F : CUDA_R_16BF;
    const size_t y_elem_bytes = out_f32 ? sizeof(float) : sizeof(__nv_bfloat16);
    const int k_blocks = K >> 5;
    //Choose N_TILE multiple of 32 so scratch stays <= 16 MiB (fits in d_splitk & GB10 24 MiB L2!)
    const int max_n_tile = (K > 0) ? ((8 * 1024 * 1024) / K) : 2048;
    const int n_tile_aligned = ((max_n_tile < 32 ? 32 : max_n_tile) / 32) * 32;
    const int n_tile = (N <= n_tile_aligned) ? N : n_tile_aligned;

    for (int n0 = 0; n0 < N; n0 += n_tile) {
        const int cur_n = (N - n0 < n_tile) ? (N - n0) : n_tile;
        const uint8_t* w_sub = w_fp8 + static_cast<size_t>(n0) * K;
        const uint8_t* s_sub = w_scale + static_cast<size_t>(n0 >> 5) * k_blocks;
        const size_t total_u4 = static_cast<size_t>(cur_n) * (K >> 4);
        const int threads = 256;
        const int blocks = static_cast<int>((total_u4 + threads - 1) / threads);
        dequant_fp8_block32_to_bf16_kernel<<<blocks, threads, 0, stream>>>(
            w_sub, s_sub, reinterpret_cast<__nv_bfloat16*>(scratch_bf16), cur_n, K
        );
        void* y_sub = static_cast<uint8_t*>(y_out) + static_cast<size_t>(n0) * y_elem_bytes;
        cublasStatus_t st = cublasGemmEx(
            cublas,
            CUBLAS_OP_T, CUBLAS_OP_N,
            cur_n, M, K,
            &alpha,
            scratch_bf16, CUDA_R_16BF, K,
            x_bf16,       CUDA_R_16BF, K,
            &beta,
            y_sub,        c_type,      N,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );
        if (st != CUBLAS_STATUS_SUCCESS) return (int)st;
    }
    return 0;
}

int naizi_fp8_grouped_wo_a_bf16(
    cublasHandle_t cublas,
    const void* x_bf16,
    const uint8_t* w_fp8,
    const uint8_t* w_scale,
    void* y_bf16,
    void* scratch_bf16,
    int M, int G, int N, int K,
    cudaStream_t stream
) {
    if (M <= 0) return 0;
    const __nv_bfloat16* x = reinterpret_cast<const __nv_bfloat16*>(x_bf16);
    __nv_bfloat16* y = reinterpret_cast<__nv_bfloat16*>(y_bf16);

    if (M <= 8) {
        dim3 block(256);
        if (M == 1)      fp8_grouped_wo_a_gemv_bf162_kernel<1><<<(G * N + 15) / 16, block, 0, stream>>>(x, w_fp8, w_scale, y, M, G, N, K);
        else if (M <= 4) fp8_grouped_wo_a_gemv_bf162_kernel<4><<<(G * N + 15) / 16, block, 0, stream>>>(x, w_fp8, w_scale, y, M, G, N, K);
        else if (M == 5) fp8_grouped_wo_a_gemv_bf162_kernel<5><<<(G * N + 7) / 8, block, 0, stream>>>(x, w_fp8, w_scale, y, M, G, N, K);
        else if (M == 6) fp8_grouped_wo_a_gemv_bf162_kernel<6><<<(G * N + 7) / 8, block, 0, stream>>>(x, w_fp8, w_scale, y, M, G, N, K);
        else             fp8_grouped_wo_a_gemv_bf162_kernel<8><<<(G * N + 7) / 8, block, 0, stream>>>(x, w_fp8, w_scale, y, M, G, N, K);
        return (int)cudaGetLastError();
    }

    const size_t total_u4 = static_cast<size_t>(G * N) * (K >> 4);
    const int threads = 256;
    const int blocks = static_cast<int>((total_u4 + threads - 1) / threads);
    dequant_fp8_block32_to_bf16_kernel<<<blocks, threads, 0, stream>>>(
        w_fp8, w_scale, reinterpret_cast<__nv_bfloat16*>(scratch_bf16), G * N, K
    );

    cublasSetStream(cublas, stream);
    const float alpha = 1.0f, beta = 0.0f;
    for (int g = 0; g < G; ++g) {
        const __nv_bfloat16* wg = reinterpret_cast<const __nv_bfloat16*>(scratch_bf16) + static_cast<size_t>(g) * N * K;
        const __nv_bfloat16* xg = x + static_cast<size_t>(g) * K;
        __nv_bfloat16* yg = y + static_cast<size_t>(g) * N;
        cublasStatus_t st = cublasGemmEx(
            cublas,
            CUBLAS_OP_T, CUBLAS_OP_N,
            N, M, K,
            &alpha,
            wg, CUDA_R_16BF, K,
            xg, CUDA_R_16BF, G * K,
            &beta,
            yg, CUDA_R_16BF, G * N,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );
        if (st != CUBLAS_STATUS_SUCCESS) return (int)st;
    }
    return 0;
}

int naizi_bf16_linear(
    cublasHandle_t cublas,
    const void* x_bf16,
    const void* w_bf16,
    void* y_out,
    int M, int N, int K,
    int out_f32,
    cudaStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    if (M <= 192 && (K & 31) == 0) {
        // Unified 0-ULP BF16 Tensor Core Linear across ALL M=1..192 (zero cublasGemmEx drift on comp/idx!)
        return naizi_bf16_mma_binv_linear(x_bf16, w_bf16, y_out, M, N, K, out_f32 ? 0 : 1, stream);
    }
    if (M <= 8 && (K % 8 == 0)) {
        dim3 block(256);
        const __nv_bfloat16* x = reinterpret_cast<const __nv_bfloat16*>(x_bf16);
        const __nv_bfloat16* w = reinterpret_cast<const __nv_bfloat16*>(w_bf16);
        #define LAUNCH_BF16(MM, RPW) do { \
            dim3 grid((N + (8 * RPW) - 1) / (8 * RPW)); \
            if (out_f32) bf16_gemv_kernel<MM, true><<<grid, block, 0, stream>>>(x, w, y_out, M, N, K); \
            else         bf16_gemv_kernel<MM, false><<<grid, block, 0, stream>>>(x, w, y_out, M, N, K); \
        } while(0)
        if (M == 1)      { LAUNCH_BF16(1, 2); }
        else if (M <= 4) { LAUNCH_BF16(4, 2); }
        else if (M == 5) { LAUNCH_BF16(5, 1); }
        else if (M == 6) { LAUNCH_BF16(6, 1); }
        else             { LAUNCH_BF16(8, 1); }
        #undef LAUNCH_BF16
        return (int)cudaGetLastError();
    }

    cublasSetStream(cublas, stream);
    const float alpha = 1.0f, beta = 0.0f;
    cudaDataType_t c_type = out_f32 ? CUDA_R_32F : CUDA_R_16BF;
    cublasStatus_t st = cublasGemmEx(
        cublas,
        CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        w_bf16, CUDA_R_16BF, K,
        x_bf16, CUDA_R_16BF, K,
        &beta,
        y_out,  c_type,      N,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
    return (st == CUBLAS_STATUS_SUCCESS) ? 0 : (int)st;
}

int naizi_act_quant_dequant_fp8_bf16(void* x_bf16, int M, int K, cudaStream_t stream) {
    if (M <= 0 || K <= 0) return 0;
    const int total_blks = M * (K >> 5);
    const int warps_per_block = 4;
    dim3 block(warps_per_block * 32);
    dim3 grid((total_blks + warps_per_block - 1) / warps_per_block);
    act_quant_dequant_fp8_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(x_bf16), M, K
    );
    return (int)cudaGetLastError();
}

int naizi_act_quant_dequant_fp4_bf16(void* x_bf16, int M, int K, int block_size, int use_e4m3_scale, cudaStream_t stream) {
    if (M <= 0 || K <= 0) return 0;
    const int total_g32 = M * (K >> 5);
    const int warps_per_block = 4;
    dim3 block(warps_per_block * 32);
    dim3 grid((total_g32 + warps_per_block - 1) / warps_per_block);
    act_quant_dequant_fp4_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(x_bf16), M, K, block_size, use_e4m3_scale
    );
    return (int)cudaGetLastError();
}

int naizi_init_luts_on_current_device(void) {
    init_fp8_lut_current_device();
    return (int)cudaGetLastError();
}

} //extern "C"
