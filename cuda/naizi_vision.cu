#include "naizi_vision.h"
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

namespace {

__global__ __launch_bounds__(256)
void vision_add_bias_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ bias,
    int M, int N
) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = static_cast<size_t>(M) * N;
    if (idx >= tot) return;
    int col = static_cast<int>(idx % N);
    float v = __bfloat162float(x[idx]) + __bfloat162float(bias[col]);
    x[idx] = __float2bfloat16_rn(v);
}

__global__ __launch_bounds__(256)
void vision_add_bias_residual_bf16_kernel(
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ sub,
    const __nv_bfloat16* __restrict__ bias,
    int M, int N
) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = static_cast<size_t>(M) * N;
    if (idx >= tot) return;
    int col = static_cast<int>(idx % N);
    float v = __bfloat162float(residual[idx]) + __bfloat162float(sub[idx]) + (bias ? __bfloat162float(bias[col]) : 0.0f);
    residual[idx] = __float2bfloat16_rn(v);
}

__global__ __launch_bounds__(256)
void vision_rmsnorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int M, int D, float eps
) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const __nv_bfloat16* xr = x + static_cast<size_t>(row) * D;
    __nv_bfloat16* yr = y + static_cast<size_t>(row) * D;

    float sum_sq = 0.0f;
    for (int d = tid; d < D; d += 256) {
        float v = __bfloat162float(xr[d]);
        sum_sq += v * v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, off);
    }
    __shared__ float s_w[8];
    if (lane == 0) s_w[wid] = sum_sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += s_w[i];
        s_w[0] = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float inv_rms = s_w[0];
    for (int d = tid; d < D; d += 256) {
        float v = __bfloat162float(xr[d]) * inv_rms * __bfloat162float(w[d]);
        yr[d] = __float2bfloat16_rn(v);
    }
}

// 2D rotary position embedding + QKV split into head-major [H, N, 64] layout.
__global__ __launch_bounds__(256)
void vision_qkv_rope_split_bf16_kernel(
    const __nv_bfloat16* __restrict__ qkv,  //[N, 3*D]
    const __nv_bfloat16* __restrict__ bias, //[3*D]
    __nv_bfloat16* __restrict__ q_out,      //[H, N, 64]
    __nv_bfloat16* __restrict__ k_out,      //[H, N, 64]
    __nv_bfloat16* __restrict__ v_out,      //[H, N, 64]
    int N, int n_w, int H, int D, float rope_theta
) {
    //One block per token p, 256 threads = 16 heads x 16 pairs (each thread handles 2 pairs = 4 dims)
    const int p = blockIdx.x;
    if (p >= N) return;
    const int tid = threadIdx.x;
    const int h = tid >> 4;       //0..15 (valid when H == 16)
    const int sub = tid & 15;     //0..15 -> handles j=sub (h-pos) and j=sub+16 (w-pos)
    if (h >= H) return;

    const int hi = p / n_w;
    const int wi = p - hi * n_w;
    const float inv_f = 1.0f / powf(rope_theta, static_cast<float>(2 * sub) / 32.0f);
    float s_h, c_h, s_w, c_w;
    sincosf(static_cast<float>(hi) * inv_f, &s_h, &c_h);
    sincosf(static_cast<float>(wi) * inv_f, &s_w, &c_w);

    const __nv_bfloat16* row = qkv + static_cast<size_t>(p) * (3 * D);
    const size_t head_off = (static_cast<size_t>(h) * N + p) * 64;

    //Q (offset 0) & K (offset D): split-half rotary (x1 = d[0..32], x2 = d[32..64])
    #pragma unroll
    for (int is_k = 0; is_k < 2; ++is_k) {
        const int base = is_k * D + h * 64;
        __nv_bfloat16* dst = (is_k == 0) ? (q_out + head_off) : (k_out + head_off);

        float x1_0 = __bfloat162float(row[base + sub])      + __bfloat162float(bias[base + sub]);
        float x2_0 = __bfloat162float(row[base + sub + 32]) + __bfloat162float(bias[base + sub + 32]);
        dst[sub]      = __float2bfloat16_rn(x1_0 * c_h - x2_0 * s_h);
        dst[sub + 32] = __float2bfloat16_rn(x2_0 * c_h + x1_0 * s_h);

        float x1_1 = __bfloat162float(row[base + sub + 16]) + __bfloat162float(bias[base + sub + 16]);
        float x2_1 = __bfloat162float(row[base + sub + 48]) + __bfloat162float(bias[base + sub + 48]);
        dst[sub + 16] = __float2bfloat16_rn(x1_1 * c_w - x2_1 * s_w);
        dst[sub + 48] = __float2bfloat16_rn(x2_1 * c_w + x1_1 * s_w);
    }

    //V (offset 2*D): no RoPE, just bias + transpose
    const int vbase = 2 * D + h * 64;
    __nv_bfloat16* vdst = v_out + head_off;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int d = sub + k * 16;
        vdst[d] = __float2bfloat16_rn(__bfloat162float(row[vbase + d]) + __bfloat162float(bias[vbase + d]));
    }
}

__device__ __forceinline__ void vision_mma_m16n8k16_f32_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ uint32_t pack_f32x2_to_bf162(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ uint32_t pack_bf16_pair(const __nv_bfloat16& lo, const __nv_bfloat16& hi) {
    uint16_t a = *reinterpret_cast<const uint16_t*>(&lo);
    uint16_t b = *reinterpret_cast<const uint16_t*>(&hi);
    return static_cast<uint32_t>(a) | (static_cast<uint32_t>(b) << 16);
}

//Blackwell Tensor Core (mma.m16n8k16 BF16->FP32) Zero-Spill (STACK:0) Full Bidirectional FlashAttention-2 for D=64.
//Br=64 (4 warps x 16 rows), Bc=32, zero S/P DRAM materialization, exact FP32 online softmax.
__global__ __launch_bounds__(128, 4)
void vision_flash_attn_bidir_d64_kernel(
    const __nv_bfloat16* __restrict__ q, //[H, N, 64]
    const __nv_bfloat16* __restrict__ k, //[H, N, 64]
    const __nv_bfloat16* __restrict__ v, //[H, N, 64]
    __nv_bfloat16* __restrict__ out,     //[N, H*64]
    int N, int H
) {
    const int wid   = threadIdx.x >> 5;   //0..3 (4 warps = 64 queries/CTA)
    const int lane  = threadIdx.x & 31;   //0..31
    const int group = lane >> 2;          //0..7 (MMA row group)
    const int tid4  = lane & 3;           //0..3 (MMA col pair)
    const int h     = blockIdx.y;

    const int q_base = blockIdx.x * 64 + wid * 16;
    const int q_row0 = q_base + group;
    const int q_row1 = q_base + group + 8;

    const size_t h_stride = static_cast<size_t>(N) * 64;
    const __nv_bfloat16* qh = q + h * h_stride;
    const __nv_bfloat16* kh = k + h * h_stride;
    const __nv_bfloat16* vh = v + h * h_stride;

    //Load 16x64 Q tile into registers once (4 K-slices of 16)
    uint32_t q_frag[4][4];
    const uint32_t* q0_u32 = (q_row0 < N) ? reinterpret_cast<const uint32_t*>(qh + static_cast<size_t>(q_row0) * 64) : nullptr;
    const uint32_t* q1_u32 = (q_row1 < N) ? reinterpret_cast<const uint32_t*>(qh + static_cast<size_t>(q_row1) * 64) : nullptr;
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        int u0 = ks * 8 + tid4;
        int u1 = u0 + 4;
        q_frag[ks][0] = q0_u32 ? q0_u32[u0] : 0u;
        q_frag[ks][1] = q1_u32 ? q1_u32[u0] : 0u;
        q_frag[ks][2] = q0_u32 ? q0_u32[u1] : 0u;
        q_frag[ks][3] = q1_u32 ? q1_u32[u1] : 0u;
    }

    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f,   l1 = 0.0f;
    float o[8][4];
    #pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
        o[nd][0] = 0.0f; o[nd][1] = 0.0f; o[nd][2] = 0.0f; o[nd][3] = 0.0f;
    }

    //SMEM: K packed as [32][32] uint32_t (4 KiB), V padded [32][68] bf16 (4.35 KiB, bank-conflict free!)
    __shared__ uint32_t s_k[32][32];
    __shared__ __align__(16) __nv_bfloat16 s_v[32][68];

    const uint32_t* kh_u32 = reinterpret_cast<const uint32_t*>(kh);

    for (int k0 = 0; k0 < N; k0 += 32) {
        //Cooperative load 32x64 K (1024 uint32_t -> 8 per thread) and V (2048 bf16 -> 16 per thread)
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            int lin = threadIdx.x + it * 128; //0..1023
            int j   = lin >> 5;               //0..31
            int u   = lin & 31;               //0..31 (bf16 pair)
            int gk  = k0 + j;
            if (gk < N) {
                s_k[j][u] = kh_u32[static_cast<size_t>(gk) * 32 + u];
                const __nv_bfloat16* vr = vh + static_cast<size_t>(gk) * 64;
                s_v[j][2 * u]     = vr[2 * u];
                s_v[j][2 * u + 1] = vr[2 * u + 1];
            } else {
                s_k[j][u] = 0u;
                s_v[j][2 * u]     = __float2bfloat16_rn(0.0f);
                s_v[j][2 * u + 1] = __float2bfloat16_rn(0.0f);
            }
        }
        __syncthreads();

        //1. Q @ K^T via Tensor Core mma.m16n8k16 -> S[16][32] in registers s[4][4]
        float s[4][4];
        float rmax0 = -1e30f, rmax1 = -1e30f;
        #pragma unroll
        for (int nb = 0; nb < 4; ++nb) {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            int kj = nb * 8 + group;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                uint32_t b0 = s_k[kj][ks * 8 + tid4];
                uint32_t b1 = s_k[kj][ks * 8 + tid4 + 4];
                vision_mma_m16n8k16_f32_bf16(
                    d0, d1, d2, d3,
                    q_frag[ks][0], q_frag[ks][1], q_frag[ks][2], q_frag[ks][3],
                    b0, b1
                );
            }
            d0 *= 0.125f; d1 *= 0.125f; d2 *= 0.125f; d3 *= 0.125f; //1/sqrt(64)
            int col_even = k0 + nb * 8 + tid4 * 2;
            if (col_even >= N)     { d0 = -1e30f; d2 = -1e30f; }
            if (col_even + 1 >= N) { d1 = -1e30f; d3 = -1e30f; }
            s[nb][0] = d0; s[nb][1] = d1; s[nb][2] = d2; s[nb][3] = d3;
            rmax0 = fmaxf(rmax0, fmaxf(d0, d1));
            rmax1 = fmaxf(rmax1, fmaxf(d2, d3));
        }

        //2. Exact FP32 Online Softmax (only 2 warp shuffles across the 4 lanes owning each row!)
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 1));
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 2));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 1));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 2));

        float m0_new = fmaxf(m0, rmax0);
        float m1_new = fmaxf(m1, rmax1);
        float a0 = __expf(m0 - m0_new);
        float a1 = __expf(m1 - m1_new);
        l0 *= a0; l1 *= a1;
        m0 = m0_new; m1 = m1_new;

        #pragma unroll
        for (int nd = 0; nd < 8; ++nd) {
            o[nd][0] *= a0; o[nd][1] *= a0;
            o[nd][2] *= a1; o[nd][3] *= a1;
        }

        float p0_sum = 0.0f, p1_sum = 0.0f;
        uint32_t p_a[2][4];
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int nb0 = ks * 2;
            int nb1 = nb0 + 1;
            int c0 = k0 + nb0 * 8 + tid4 * 2;
            int c1 = k0 + nb1 * 8 + tid4 * 2;
            float p00 = (c0     < N) ? __expf(s[nb0][0] - m0_new) : 0.0f;
            float p01 = (c0 + 1 < N) ? __expf(s[nb0][1] - m0_new) : 0.0f;
            float p02 = (c0     < N) ? __expf(s[nb0][2] - m1_new) : 0.0f;
            float p03 = (c0 + 1 < N) ? __expf(s[nb0][3] - m1_new) : 0.0f;
            float p10 = (c1     < N) ? __expf(s[nb1][0] - m0_new) : 0.0f;
            float p11 = (c1 + 1 < N) ? __expf(s[nb1][1] - m0_new) : 0.0f;
            float p12 = (c1     < N) ? __expf(s[nb1][2] - m1_new) : 0.0f;
            float p13 = (c1 + 1 < N) ? __expf(s[nb1][3] - m1_new) : 0.0f;
            p0_sum += (p00 + p01 + p10 + p11);
            p1_sum += (p02 + p03 + p12 + p13);
            p_a[ks][0] = pack_f32x2_to_bf162(p00, p01);
            p_a[ks][1] = pack_f32x2_to_bf162(p02, p03);
            p_a[ks][2] = pack_f32x2_to_bf162(p10, p11);
            p_a[ks][3] = pack_f32x2_to_bf162(p12, p13);
        }
        p0_sum += __shfl_xor_sync(0xFFFFFFFFu, p0_sum, 1);
        p0_sum += __shfl_xor_sync(0xFFFFFFFFu, p0_sum, 2);
        p1_sum += __shfl_xor_sync(0xFFFFFFFFu, p1_sum, 1);
        p1_sum += __shfl_xor_sync(0xFFFFFFFFu, p1_sum, 2);
        l0 += p0_sum;
        l1 += p1_sum;

        //3. P @ V via Tensor Core mma.m16n8k16 -> accumulate directly into o[8][4]
        #pragma unroll
        for (int nd = 0; nd < 8; ++nd) {
            int d_col = nd * 8 + group;
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                int vk = ks * 16 + tid4 * 2;
                uint32_t vb0 = pack_bf16_pair(s_v[vk][d_col],     s_v[vk + 1][d_col]);
                uint32_t vb1 = pack_bf16_pair(s_v[vk + 8][d_col], s_v[vk + 9][d_col]);
                vision_mma_m16n8k16_f32_bf16(
                    o[nd][0], o[nd][1], o[nd][2], o[nd][3],
                    p_a[ks][0], p_a[ks][1], p_a[ks][2], p_a[ks][3],
                    vb0, vb1
                );
            }
        }
        __syncthreads();
    }

    const bool ok0 = isfinite(l0) && l0 > 0.0f;
    const bool ok1 = isfinite(l1) && l1 > 0.0f;
    const float inv_l0 = ok0 ? (1.0f / fmaxf(l0, 1e-12f)) : 0.0f;
    const float inv_l1 = ok1 ? (1.0f / fmaxf(l1, 1e-12f)) : 0.0f;
    if (q_row0 < N) {
        uint32_t* dst0 = reinterpret_cast<uint32_t*>(out + static_cast<size_t>(q_row0) * (H * 64) + h * 64);
        #pragma unroll
        for (int nd = 0; nd < 8; ++nd) {
            float v0 = ok0 ? (o[nd][0] * inv_l0) : 0.0f;
            float v1 = ok0 ? (o[nd][1] * inv_l0) : 0.0f;
            dst0[nd * 4 + tid4] = pack_f32x2_to_bf162(isfinite(v0) ? v0 : 0.0f, isfinite(v1) ? v1 : 0.0f);
        }
    }
    if (q_row1 < N) {
        uint32_t* dst1 = reinterpret_cast<uint32_t*>(out + static_cast<size_t>(q_row1) * (H * 64) + h * 64);
        #pragma unroll
        for (int nd = 0; nd < 8; ++nd) {
            float v0 = ok1 ? (o[nd][2] * inv_l1) : 0.0f;
            float v1 = ok1 ? (o[nd][3] * inv_l1) : 0.0f;
            dst1[nd * 4 + tid4] = pack_f32x2_to_bf162(isfinite(v0) ? v0 : 0.0f, isfinite(v1) ? v1 : 0.0f);
        }
    }
}

__global__ __launch_bounds__(256)
void vision_swiglu_split_bf16_kernel(
    const __nv_bfloat16* __restrict__ gu, //[N, 2*inter]
    __nv_bfloat16* __restrict__ out,      //[N, inter]
    int N, int inter
) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = static_cast<size_t>(N) * inter;
    if (idx >= tot) return;
    int row = static_cast<int>(idx / inter);
    int col = static_cast<int>(idx - static_cast<size_t>(row) * inter);
    const __nv_bfloat16* r = gu + static_cast<size_t>(row) * (2 * inter);
    float g = __bfloat162float(r[col]);
    float u = __bfloat162float(r[col + inter]);
    float silu_g = g / (1.0f + __expf(-g));
    out[idx] = __float2bfloat16_rn(silu_g * u);
}

// Spatial patch unfold: reshape [n_h, n_w, D] -> pad to multiples of r -> unfold r x r cells
// into [n_llm_h * n_llm_w, D * r * r] with col = c * (r*r) + dr * r + dc.
__global__ __launch_bounds__(256)
void vision_aligner_unfold_bf16_kernel(
    const __nv_bfloat16* __restrict__ x, //[n_h * n_w, D]
    __nv_bfloat16* __restrict__ out,     //[n_llm_h * n_llm_w, D * r * r]
    int n_h, int n_w, int n_llm_h, int n_llm_w, int D, int r
) {
    const int rr = r * r;
    const int out_cols = D * rr;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = static_cast<size_t>(n_llm_h) * n_llm_w * out_cols;
    if (idx >= tot) return;

    int cell = static_cast<int>(idx / out_cols);
    int col  = static_cast<int>(idx - static_cast<size_t>(cell) * out_cols);
    int lh   = cell / n_llm_w;
    int lw   = cell - lh * n_llm_w;
    int c    = col / rr;
    int rem  = col - c * rr;
    int dr   = rem / r;
    int dc   = rem - dr * r;

    int sh = lh * r + dr;
    int sw = lw * r + dc;
    if (sh < n_h && sw < n_w) {
        out[idx] = x[(static_cast<size_t>(sh) * n_w + sw) * D + c];
    } else {
        out[idx] = __float2bfloat16_rn(0.0f);
    }
}

__global__ __launch_bounds__(256)
void vision_gelu_bias_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ bias,
    int M, int N
) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = static_cast<size_t>(M) * N;
    if (idx >= tot) return;
    int col = static_cast<int>(idx % N);
    float v = __bfloat162float(x[idx]) + __bfloat162float(bias[col]);
    // Exact GELU activation: 0.5 * v * (1 + erf(v / sqrt(2)))
    float g = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
    x[idx] = __float2bfloat16_rn(g);
}

static inline cudaError_t gemm_bf16(
    cublasHandle_t cublas,
    const void* x_bf16, const void* w_bf16, void* y_bf16,
    int M, int N, int K
) {
    const float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t st = cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha, w_bf16, CUDA_R_16BF, K,
        x_bf16, CUDA_R_16BF, K,
        &beta, y_bf16, CUDA_R_16BF, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
    return (st == CUBLAS_STATUS_SUCCESS) ? cudaSuccess : cudaErrorUnknown;
}

} // namespace

extern "C" int naizi_vision_encode_image_bf16(
    cublasHandle_t cublas,
    const VisionWeightsC* w,
    const void* patches_bf16_host,
    int n_vit_h,
    int n_vit_w,
    void* out_aligner_bf16_host,
    cudaStream_t stream
) {
    if (!w || !patches_bf16_host || !out_aligner_bf16_host || n_vit_h <= 0 || n_vit_w <= 0) {
        return cudaErrorInvalidValue;
    }
    const int N = n_vit_h * n_vit_w;
    const int D = w->hidden_size;      //1024
    const int H = w->n_heads;          //16
    const int inter = w->inter_size;   //2816
    const int p = w->patch_size;       //14
    const int r = w->downsample_ratio; //3
    const int out_dim = w->out_dim;    //5120
    const int patch_dim = 3 * p * p;   //588
    const int n_llm_h = (n_vit_h + r - 1) / r;
    const int n_llm_w = (n_vit_w + r - 1) / r;
    const int M_llm = n_llm_h * n_llm_w;
    const int align_in = D * r * r;    //9216

    //Compute single transient arena size (all buffers 256-byte aligned; freed immediately after encode!)
    auto align256 = [](size_t n) -> size_t { return (n + 255) & ~static_cast<size_t>(255); };
    size_t sz_patches = align256(static_cast<size_t>(N) * patch_dim * 2);
    size_t sz_x       = align256(static_cast<size_t>(N) * D * 2);
    size_t sz_norm    = align256(static_cast<size_t>(N) * D * 2);
    size_t sz_qkv     = align256(static_cast<size_t>(N) * (2 * inter > 3 * D ? 2 * inter : 3 * D) * 2); //reused for MLP gu!
    size_t sz_q       = align256(static_cast<size_t>(N) * D * 2);
    size_t sz_k       = align256(static_cast<size_t>(N) * D * 2);
    size_t sz_v       = align256(static_cast<size_t>(N) * D * 2);
    size_t sz_unfold  = align256(static_cast<size_t>(M_llm) * align_in * 2);
    size_t sz_a1      = align256(static_cast<size_t>(M_llm) * out_dim * 2);
    size_t sz_a2      = align256(static_cast<size_t>(M_llm) * out_dim * 2);
    //Alias aligner buffers with qkv+q+k+v (not live simultaneously!) to keep peak transient VRAM ~85 MiB!
    size_t vit_work   = sz_qkv + sz_q + sz_k + sz_v;
    size_t alg_work   = sz_unfold + sz_a1 + sz_a2;
    size_t total_ws   = sz_patches + sz_x + sz_norm + (vit_work > alg_work ? vit_work : alg_work);

    uint8_t* ws = nullptr;
    cudaError_t err = cudaMalloc(&ws, total_ws);
    if (err != cudaSuccess) return static_cast<int>(err);

    __nv_bfloat16* d_patches = reinterpret_cast<__nv_bfloat16*>(ws);
    __nv_bfloat16* d_x       = reinterpret_cast<__nv_bfloat16*>(ws + sz_patches);
    __nv_bfloat16* d_norm    = reinterpret_cast<__nv_bfloat16*>(ws + sz_patches + sz_x);
    uint8_t* work_base       = ws + sz_patches + sz_x + sz_norm;
    __nv_bfloat16* d_qkv     = reinterpret_cast<__nv_bfloat16*>(work_base);
    __nv_bfloat16* d_q       = reinterpret_cast<__nv_bfloat16*>(work_base + sz_qkv);
    __nv_bfloat16* d_k       = reinterpret_cast<__nv_bfloat16*>(work_base + sz_qkv + sz_q);
    __nv_bfloat16* d_v       = reinterpret_cast<__nv_bfloat16*>(work_base + sz_qkv + sz_q + sz_k);
    __nv_bfloat16* d_unfold  = reinterpret_cast<__nv_bfloat16*>(work_base);
    __nv_bfloat16* d_a1      = reinterpret_cast<__nv_bfloat16*>(work_base + sz_unfold);
    __nv_bfloat16* d_a2      = reinterpret_cast<__nv_bfloat16*>(work_base + sz_unfold + sz_a1);

    cublasSetStream(cublas, stream);

    //1. H2D patches & PatchEmbed
    err = cudaMemcpyAsync(d_patches, patches_bf16_host, static_cast<size_t>(N) * patch_dim * 2, cudaMemcpyHostToDevice, stream);
    if (err != cudaSuccess) goto cleanup;
    err = gemm_bf16(cublas, d_patches, w->patch_w_bf16, d_x, N, D, patch_dim);
    if (err != cudaSuccess) goto cleanup;
    vision_add_bias_bf16_kernel<<<(static_cast<size_t>(N) * D + 255) / 256, 256, 0, stream>>>(
        d_x, reinterpret_cast<const __nv_bfloat16*>(w->patch_b_bf16), N, D
    );

    //2. 32 ViT Blocks (full bidirectional 2D-RoPE FlashAttention + SwiGLU MLP)
    for (int l = 0; l < w->n_layers; ++l) {
        const VisionBlockWeightsC& blk = w->blocks[l];
        vision_rmsnorm_bf16_kernel<<<N, 256, 0, stream>>>(
            d_x, reinterpret_cast<const __nv_bfloat16*>(blk.norm1_bf16), d_norm, N, D, 1e-6f
        );
        err = gemm_bf16(cublas, d_norm, blk.wqkv_w_bf16, d_qkv, N, 3 * D, D);
        if (err != cudaSuccess) goto cleanup;

        vision_qkv_rope_split_bf16_kernel<<<N, 256, 0, stream>>>(
            d_qkv, reinterpret_cast<const __nv_bfloat16*>(blk.wqkv_b_bf16),
            d_q, d_k, d_v, N, n_vit_w, H, D, w->rope_theta
        );
        vision_flash_attn_bidir_d64_kernel<<<dim3((N + 63) / 64, H), 128, 0, stream>>>(
            d_q, d_k, d_v, d_norm, N, H
        );
        //wo + residual (store wo into d_q temporarily)
        err = gemm_bf16(cublas, d_norm, blk.wo_w_bf16, d_q, N, D, D);
        if (err != cudaSuccess) goto cleanup;
        vision_add_bias_residual_bf16_kernel<<<(static_cast<size_t>(N) * D + 255) / 256, 256, 0, stream>>>(
            d_x, d_q, reinterpret_cast<const __nv_bfloat16*>(blk.wo_b_bf16), N, D
        );

        //MLP: norm2 -> w1[2*inter, D] -> SwiGLU -> w2[D, inter] -> residual
        vision_rmsnorm_bf16_kernel<<<N, 256, 0, stream>>>(
            d_x, reinterpret_cast<const __nv_bfloat16*>(blk.norm2_bf16), d_norm, N, D, 1e-6f
        );
        err = gemm_bf16(cublas, d_norm, blk.mlp_w1_bf16, d_qkv, N, 2 * inter, D);
        if (err != cudaSuccess) goto cleanup;
        //d_q/d_k/d_v contiguous covers 3*N*D = 3072*N >= 2816*N (inter=2816) -> safe scratch for SwiGLU output!
        vision_swiglu_split_bf16_kernel<<<(static_cast<size_t>(N) * inter + 255) / 256, 256, 0, stream>>>(
            d_qkv, d_q, N, inter
        );
        err = gemm_bf16(cublas, d_q, blk.mlp_w2_bf16, d_norm, N, D, inter);
        if (err != cudaSuccess) goto cleanup;
        vision_add_bias_residual_bf16_kernel<<<(static_cast<size_t>(N) * D + 255) / 256, 256, 0, stream>>>(
            d_x, d_norm, nullptr, N, D
        );
    }

    //3. Final ViT RMSNorm
    vision_rmsnorm_bf16_kernel<<<N, 256, 0, stream>>>(
        d_x, reinterpret_cast<const __nv_bfloat16*>(w->norm_bf16), d_norm, N, D, 1e-6f
    );

    //4. Aligner: 3x3 zero-padded unfold -> w1 + GELU -> w2
    {
        size_t tot_u = static_cast<size_t>(M_llm) * align_in;
        vision_aligner_unfold_bf16_kernel<<<(tot_u + 255) / 256, 256, 0, stream>>>(
            d_norm, d_unfold, n_vit_h, n_vit_w, n_llm_h, n_llm_w, D, r
        );
        err = gemm_bf16(cublas, d_unfold, w->aligner_w1_w_bf16, d_a1, M_llm, out_dim, align_in);
        if (err != cudaSuccess) goto cleanup;
        size_t tot_a = static_cast<size_t>(M_llm) * out_dim;
        vision_gelu_bias_bf16_kernel<<<(tot_a + 255) / 256, 256, 0, stream>>>(
            d_a1, reinterpret_cast<const __nv_bfloat16*>(w->aligner_w1_b_bf16), M_llm, out_dim
        );
        err = gemm_bf16(cublas, d_a1, w->aligner_w2_w_bf16, d_a2, M_llm, out_dim, out_dim);
        if (err != cudaSuccess) goto cleanup;
        vision_add_bias_bf16_kernel<<<(tot_a + 255) / 256, 256, 0, stream>>>(
            d_a2, reinterpret_cast<const __nv_bfloat16*>(w->aligner_w2_b_bf16), M_llm, out_dim
        );
        err = cudaMemcpyAsync(out_aligner_bf16_host, d_a2, tot_a * 2, cudaMemcpyDeviceToHost, stream);
        if (err != cudaSuccess) goto cleanup;
    }

    err = cudaStreamSynchronize(stream);

cleanup:
    cudaFree(ws);
    return static_cast<int>(err);
}
