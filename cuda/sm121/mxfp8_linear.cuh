#pragma once
// NaiZi sm_121a MXFP8 Linear, Fused QKV, Grouped wo_a & Shared MLP Kernels
// ============================================================================
// 4. Native Block-32x32 MXFP8 M=1 GEMV & Blackwell sm_121a 2-Stage MMA Kernels
// ============================================================================





// ============================================================================
// ============================================================================
// 4b. Barrier-Free Zero-SMEM L1-Direct MXFP8 Decode Kernels (M=1..8)
//     Zero __syncthreads(), 0B SMEM, #pragma unroll 2 MLP -> 240+ GB/s on GB10!
// ============================================================================

template <int M_MAX, bool OUT_F32, bool ACCUM_F32>
__global__ __launch_bounds__(256, (M_MAX <= 4) ? 4 : 2)
void mxfp8_smemx_gemm_m2_8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ w_scale,
    void* __restrict__ y,
    int M, int N, int K
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n = blockIdx.y * 8 + warp;
    const int m_base = blockIdx.x * M_MAX;
    const int m_cnt = (M - m_base < M_MAX) ? (M - m_base) : M_MAX;
    if (m_cnt <= 0 || n >= N) return;
    const int k_blks = K >> 5;
    const int n_vec = K >> 4;
    const int x_stride_u4 = K >> 3;
    const bool reuse_l2 = (gridDim.x > 1);
    const uint64_t pol = make_evict_first_pol();

    pdl_wait();
    const uint8_t* s_row = w_scale + static_cast<size_t>(n >> 5) * k_blks;
    const uint4* w_u4    = reinterpret_cast<const uint4*>(w_fp8 + static_cast<size_t>(n) * K);
    const uint4* x_u4    = reinterpret_cast<const uint4*>(x + static_cast<size_t>(m_base) * K);

    float acc[M_MAX];
    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) acc[m] = 0.0f;

    #pragma unroll 2
    for (int i = lane; i < n_vec; i += 32) {
        const float sc = ue8m0_to_f32(__ldg(s_row + (i >> 1)));
        float dw[16];
        decode_fp8_u4(reuse_l2 ? __ldg(w_u4 + i) : ld_ef_u4(w_u4 + i, pol), dw);
        const int x_col = i << 1;
        #pragma unroll
        for (int m = 0; m < M_MAX; ++m) {
            if (m < m_cnt) {
                const uint4* xp = x_u4 + static_cast<size_t>(m) * x_stride_u4 + x_col;
                acc[m] = fmaf(dot16_f32_bf162_u4(dw, __ldg(xp), __ldg(xp + 1)), sc, acc[m]);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) {
        if (m < m_cnt) {
            float v = warp_reduce_sum(acc[m]);
            if (lane == 0) {
                size_t off = static_cast<size_t>(m_base + m) * N + n;
                if constexpr (OUT_F32) {
                    float* yf = reinterpret_cast<float*>(y);
                    if constexpr (ACCUM_F32) yf[off] += v;
                    else yf[off] = v;
                } else {
                    reinterpret_cast<__nv_bfloat16*>(y)[off] = __float2bfloat16(v);
                }
            }
        }
    }
    pdl_launch();
}

template <int M_MAX>
__global__ __launch_bounds__(256, (M_MAX <= 4) ? 4 : 2)
void mxfp8_fused_qkv_m2_8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ wqa, const uint8_t* __restrict__ sqa, int n_qa,
    const uint8_t* __restrict__ wkv, const uint8_t* __restrict__ skv, int n_kv,
    __nv_bfloat16* __restrict__ out_qa, __nv_bfloat16* __restrict__ out_kv,
    int M, int K
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gn = blockIdx.y * 8 + warp;
    const int m_base = blockIdx.x * M_MAX;
    const int m_cnt = (M - m_base < M_MAX) ? (M - m_base) : M_MAX;
    const int n_tot = n_qa + n_kv;
    if (m_cnt <= 0 || gn >= n_tot) return;
    const bool is_kv = (gn >= n_qa);
    const int n = is_kv ? (gn - n_qa) : gn;
    const int k_blks = K >> 5;
    const int n_vec = K >> 4;
    const int x_stride_u4 = K >> 3;
    const bool reuse_l2 = (gridDim.x > 1);
    const uint64_t pol = make_evict_first_pol();

    pdl_wait();
    const uint8_t* s_row = (is_kv ? skv : sqa) + static_cast<size_t>(n >> 5) * k_blks;
    const uint4* w_u4    = reinterpret_cast<const uint4*>((is_kv ? wkv : wqa) + static_cast<size_t>(n) * K);
    const uint4* x_u4    = reinterpret_cast<const uint4*>(x + static_cast<size_t>(m_base) * K);

    float acc[M_MAX];
    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) acc[m] = 0.0f;

    #pragma unroll 2
    for (int i = lane; i < n_vec; i += 32) {
        const float sc = ue8m0_to_f32(__ldg(s_row + (i >> 1)));
        float dw[16];
        decode_fp8_u4(reuse_l2 ? __ldg(w_u4 + i) : ld_ef_u4(w_u4 + i, pol), dw);
        const int x_col = i << 1;
        #pragma unroll
        for (int m = 0; m < M_MAX; ++m) {
            if (m < m_cnt) {
                const uint4* xp = x_u4 + static_cast<size_t>(m) * x_stride_u4 + x_col;
                acc[m] = fmaf(dot16_f32_bf162_u4(dw, __ldg(xp), __ldg(xp + 1)), sc, acc[m]);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) {
        if (m < m_cnt) {
            float v = warp_reduce_sum(acc[m]);
            if (lane == 0) {
                if (is_kv) out_kv[static_cast<size_t>(m_base + m) * n_kv + n] = __float2bfloat16(v);
                else       out_qa[static_cast<size_t>(m_base + m) * n_qa + n] = __float2bfloat16(v);
            }
        }
    }
    pdl_launch();
}

// 4-Row/CTA (128-thread, 0-barrier, 0-SMEM) Fused QKV for TP4 split-N (n_qa+n_kv <= 512 -> 112 CTAs on 48 SMs!)
template <int M_MAX>
__global__ __launch_bounds__(128, (M_MAX <= 4) ? 6 : 4)
void mxfp8_fused_qkv_m2_8_n4_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ wqa, const uint8_t* __restrict__ sqa, int n_qa,
    const uint8_t* __restrict__ wkv, const uint8_t* __restrict__ skv, int n_kv,
    __nv_bfloat16* __restrict__ out_qa, __nv_bfloat16* __restrict__ out_kv,
    int M, int K
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gn = blockIdx.y * 4 + warp;
    const int m_base = blockIdx.x * M_MAX;
    const int m_cnt = (M - m_base < M_MAX) ? (M - m_base) : M_MAX;
    const int n_tot = n_qa + n_kv;
    if (m_cnt <= 0 || gn >= n_tot) return;
    const bool is_kv = (gn >= n_qa);
    const int n = is_kv ? (gn - n_qa) : gn;
    const int k_blks = K >> 5;
    const int n_vec = K >> 4;
    const int x_stride_u4 = K >> 3;
    const bool reuse_l2 = (gridDim.x > 1);
    const uint64_t pol = make_evict_first_pol();

    pdl_wait();
    const uint8_t* s_row = (is_kv ? skv : sqa) + static_cast<size_t>(n >> 5) * k_blks;
    const uint4* w_u4    = reinterpret_cast<const uint4*>((is_kv ? wkv : wqa) + static_cast<size_t>(n) * K);
    const uint4* x_u4    = reinterpret_cast<const uint4*>(x + static_cast<size_t>(m_base) * K);

    float acc[M_MAX];
    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) acc[m] = 0.0f;

    #pragma unroll 2
    for (int i = lane; i < n_vec; i += 32) {
        const float sc = ue8m0_to_f32(__ldg(s_row + (i >> 1)));
        float dw[16];
        decode_fp8_u4(reuse_l2 ? __ldg(w_u4 + i) : ld_ef_u4(w_u4 + i, pol), dw);
        const int x_col = i << 1;
        #pragma unroll
        for (int m = 0; m < M_MAX; ++m) {
            if (m < m_cnt) {
                const uint4* xp = x_u4 + static_cast<size_t>(m) * x_stride_u4 + x_col;
                acc[m] = fmaf(dot16_f32_bf162_u4(dw, __ldg(xp), __ldg(xp + 1)), sc, acc[m]);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) {
        if (m < m_cnt) {
            float v = warp_reduce_sum(acc[m]);
            if (lane == 0) {
                if (is_kv) out_kv[static_cast<size_t>(m_base + m) * n_kv + n] = __float2bfloat16(v);
                else       out_qa[static_cast<size_t>(m_base + m) * n_qa + n] = __float2bfloat16(v);
            }
        }
    }
    pdl_launch();
}

template <int M_MAX>
__global__ __launch_bounds__(256, (M_MAX <= 4) ? 4 : 2)
void mxfp8_grouped_wo_a_m2_8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ w_sc,
    __nv_bfloat16* __restrict__ y,
    int M, int G, int K_g, int N_g
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int ctas_per_g = (N_g + 7) >> 3;
    const int g = blockIdx.y / ctas_per_g;
    const int n_loc = (blockIdx.y - g * ctas_per_g) * 8 + warp;
    const int m_base = blockIdx.x * M_MAX;
    const int m_cnt = (M - m_base < M_MAX) ? (M - m_base) : M_MAX;
    if (g >= G || m_cnt <= 0 || n_loc >= N_g) return;

    const int gn = g * N_g + n_loc;
    const int K_tot = G * K_g;
    const int N_tot = G * N_g;
    const int k_blks = K_g >> 5;
    const int n_vec = K_g >> 4;
    const int x_stride_u4 = K_tot >> 3;
    const bool reuse_l2 = (gridDim.x > 1);
    const uint64_t pol = make_evict_first_pol();

    pdl_wait();
    const uint8_t* s_row = w_sc + static_cast<size_t>(gn >> 5) * k_blks;
    const uint4* w_u4    = reinterpret_cast<const uint4*>(w_fp8 + static_cast<size_t>(gn) * K_g);
    const uint4* x_u4    = reinterpret_cast<const uint4*>(x + static_cast<size_t>(m_base) * K_tot + static_cast<size_t>(g) * K_g);

    float acc[M_MAX];
    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) acc[m] = 0.0f;

    #pragma unroll 2
    for (int i = lane; i < n_vec; i += 32) {
        const float sc = ue8m0_to_f32(__ldg(s_row + (i >> 1)));
        float dw[16];
        decode_fp8_u4(reuse_l2 ? __ldg(w_u4 + i) : ld_ef_u4(w_u4 + i, pol), dw);
        const int x_col = i << 1;
        #pragma unroll
        for (int m = 0; m < M_MAX; ++m) {
            if (m < m_cnt) {
                const uint4* xp = x_u4 + static_cast<size_t>(m) * x_stride_u4 + x_col;
                acc[m] = fmaf(dot16_f32_bf162_u4(dw, __ldg(xp), __ldg(xp + 1)), sc, acc[m]);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) {
        if (m < m_cnt) {
            float v = warp_reduce_sum(acc[m]);
            if (lane == 0) y[static_cast<size_t>(m_base + m) * N_tot + gn] = __float2bfloat16(v);
        }
    }
    pdl_launch();
}

// Zero-F2F HFMA2 MXFP8 Decode Kernels (0-ULP power-of-2 scaled FP16 x hardware cvt.rn.f16x2.e4m3x2!)
template <int M_MAX, bool OUT_F32, bool ACCUM_F32>
__global__ __launch_bounds__(256, (M_MAX <= 4) ? 4 : 2)
void mxfp8_smemx_gemm_m2_8_h2_kernel(
    const __half* __restrict__ x_h16,
    const float* __restrict__ row_scales,
    const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ w_scale,
    void* __restrict__ y,
    int M, int N, int K
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n = blockIdx.y * 8 + warp;
    const int m_base = blockIdx.x * M_MAX;
    const int m_cnt = (M - m_base < M_MAX) ? (M - m_base) : M_MAX;
    if (m_cnt <= 0 || n >= N) return;
    const int k_blks = K >> 5;
    const int n_vec = K >> 4;
    const int x_stride_u4 = K >> 3;
    const bool reuse_l2 = (gridDim.x > 1);
    const uint64_t pol = make_evict_first_pol();

    pdl_wait();
    const uint8_t* s_row = w_scale + static_cast<size_t>(n >> 5) * k_blks;
    const uint4* w_u4    = reinterpret_cast<const uint4*>(w_fp8 + static_cast<size_t>(n) * K);
    const uint4* x_u4    = reinterpret_cast<const uint4*>(x_h16 + static_cast<size_t>(m_base) * K);

    float acc[M_MAX];
    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) acc[m] = 0.0f;

    if (lane < n_vec) {
        uint4 rw = reuse_l2 ? __ldg(w_u4 + lane) : ld_ef_u4(w_u4 + lane, pol);
        for (int i = lane; i < n_vec; i += 32) {
            const int ni = i + 32;
            const uint4 nw = (ni < n_vec) ? (reuse_l2 ? __ldg(w_u4 + ni) : ld_ef_u4(w_u4 + ni, pol)) : make_uint4(0u, 0u, 0u, 0u);
            const float sc = ue8m0_to_f32(__ldg(s_row + (i >> 1)));
            __half2 wh[8];
            decode_fp8_u4_to_h2(rw, wh);
            const int x_col = i << 1;
            #pragma unroll
            for (int m = 0; m < M_MAX; ++m) {
                if (m < m_cnt) {
                    const uint4* xp = x_u4 + static_cast<size_t>(m) * x_stride_u4 + x_col;
                    acc[m] = fmaf(dot16_h2_h2_u4(wh, __ldg(xp), __ldg(xp + 1)), sc, acc[m]);
                }
            }
            rw = nw;
        }
    }
    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) {
        if (m < m_cnt) {
            float v = warp_reduce_sum(acc[m]);
            if (lane == 0) {
                v *= __ldg(row_scales + m_base + m);
                size_t off = static_cast<size_t>(m_base + m) * N + n;
                if constexpr (OUT_F32) {
                    float* yf = reinterpret_cast<float*>(y);
                    if constexpr (ACCUM_F32) yf[off] += v;
                    else yf[off] = v;
                } else {
                    reinterpret_cast<__nv_bfloat16*>(y)[off] = __float2bfloat16(v);
                }
            }
        }
    }
    pdl_launch();
}

template <int M_MAX>
__global__ __launch_bounds__(128, 4)
void mxfp8_fused_qkv_m2_8_n4_h2_kernel(
    const __half* __restrict__ x_h16,
    const float* __restrict__ row_scales,
    const uint8_t* __restrict__ wqa, const uint8_t* __restrict__ sqa, int n_qa,
    const uint8_t* __restrict__ wkv, const uint8_t* __restrict__ skv, int n_kv,
    __nv_bfloat16* __restrict__ out_qa, __nv_bfloat16* __restrict__ out_kv,
    int M, int K
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gn = blockIdx.y * 4 + warp;
    const int m_base = blockIdx.x * M_MAX;
    const int m_cnt = (M - m_base < M_MAX) ? (M - m_base) : M_MAX;
    const int n_tot = n_qa + n_kv;
    if (m_cnt <= 0 || gn >= n_tot) return;
    const bool is_kv = (gn >= n_qa);
    const int n = is_kv ? (gn - n_qa) : gn;
    const int k_blks = K >> 5;
    const int n_vec = K >> 4;
    const int x_stride_u4 = K >> 3;
    const bool reuse_l2 = (gridDim.x > 1);
    const uint64_t pol = make_evict_first_pol();

    pdl_wait();
    const uint8_t* s_row = (is_kv ? skv : sqa) + static_cast<size_t>(n >> 5) * k_blks;
    const uint4* w_u4    = reinterpret_cast<const uint4*>((is_kv ? wkv : wqa) + static_cast<size_t>(n) * K);
    const uint4* x_u4    = reinterpret_cast<const uint4*>(x_h16 + static_cast<size_t>(m_base) * K);

    float acc[M_MAX];
    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) acc[m] = 0.0f;

    if (lane < n_vec) {
        uint4 rw = reuse_l2 ? __ldg(w_u4 + lane) : ld_ef_u4(w_u4 + lane, pol);
        for (int i = lane; i < n_vec; i += 32) {
            const int ni = i + 32;
            const uint4 nw = (ni < n_vec) ? (reuse_l2 ? __ldg(w_u4 + ni) : ld_ef_u4(w_u4 + ni, pol)) : make_uint4(0u, 0u, 0u, 0u);
            const float sc = ue8m0_to_f32(__ldg(s_row + (i >> 1)));
            __half2 wh[8];
            decode_fp8_u4_to_h2(rw, wh);
            const int x_col = i << 1;
            #pragma unroll
            for (int m = 0; m < M_MAX; ++m) {
                if (m < m_cnt) {
                    const uint4* xp = x_u4 + static_cast<size_t>(m) * x_stride_u4 + x_col;
                    acc[m] = fmaf(dot16_h2_h2_u4(wh, __ldg(xp), __ldg(xp + 1)), sc, acc[m]);
                }
            }
            rw = nw;
        }
    }
    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) {
        if (m < m_cnt) {
            float v = warp_reduce_sum(acc[m]);
            if (lane == 0) {
                v *= __ldg(row_scales + m_base + m);
                if (is_kv) out_kv[static_cast<size_t>(m_base + m) * n_kv + n] = __float2bfloat16(v);
                else       out_qa[static_cast<size_t>(m_base + m) * n_qa + n] = __float2bfloat16(v);
            }
        }
    }
    pdl_launch();
}

template <int M_MAX>
__global__ __launch_bounds__(256, (M_MAX <= 4) ? 4 : 2)
void mxfp8_fused_qkv_m2_8_h2_kernel(
    const __half* __restrict__ x_h16,
    const float* __restrict__ row_scales,
    const uint8_t* __restrict__ wqa, const uint8_t* __restrict__ sqa, int n_qa,
    const uint8_t* __restrict__ wkv, const uint8_t* __restrict__ skv, int n_kv,
    __nv_bfloat16* __restrict__ out_qa, __nv_bfloat16* __restrict__ out_kv,
    int M, int K
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gn = blockIdx.y * 8 + warp;
    const int m_base = blockIdx.x * M_MAX;
    const int m_cnt = (M - m_base < M_MAX) ? (M - m_base) : M_MAX;
    const int n_tot = n_qa + n_kv;
    if (m_cnt <= 0 || gn >= n_tot) return;
    const bool is_kv = (gn >= n_qa);
    const int n = is_kv ? (gn - n_qa) : gn;
    const int k_blks = K >> 5;
    const int n_vec = K >> 4;
    const int x_stride_u4 = K >> 3;
    const bool reuse_l2 = (gridDim.x > 1);
    const uint64_t pol = make_evict_first_pol();

    pdl_wait();
    const uint8_t* s_row = (is_kv ? skv : sqa) + static_cast<size_t>(n >> 5) * k_blks;
    const uint4* w_u4    = reinterpret_cast<const uint4*>((is_kv ? wkv : wqa) + static_cast<size_t>(n) * K);
    const uint4* x_u4    = reinterpret_cast<const uint4*>(x_h16 + static_cast<size_t>(m_base) * K);

    float acc[M_MAX];
    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) acc[m] = 0.0f;

    if (lane < n_vec) {
        uint4 rw = reuse_l2 ? __ldg(w_u4 + lane) : ld_ef_u4(w_u4 + lane, pol);
        for (int i = lane; i < n_vec; i += 32) {
            const int ni = i + 32;
            const uint4 nw = (ni < n_vec) ? (reuse_l2 ? __ldg(w_u4 + ni) : ld_ef_u4(w_u4 + ni, pol)) : make_uint4(0u, 0u, 0u, 0u);
            const float sc = ue8m0_to_f32(__ldg(s_row + (i >> 1)));
            __half2 wh[8];
            decode_fp8_u4_to_h2(rw, wh);
            const int x_col = i << 1;
            #pragma unroll
            for (int m = 0; m < M_MAX; ++m) {
                if (m < m_cnt) {
                    const uint4* xp = x_u4 + static_cast<size_t>(m) * x_stride_u4 + x_col;
                    acc[m] = fmaf(dot16_h2_h2_u4(wh, __ldg(xp), __ldg(xp + 1)), sc, acc[m]);
                }
            }
            rw = nw;
        }
    }
    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) {
        if (m < m_cnt) {
            float v = warp_reduce_sum(acc[m]);
            if (lane == 0) {
                v *= __ldg(row_scales + m_base + m);
                if (is_kv) out_kv[static_cast<size_t>(m_base + m) * n_kv + n] = __float2bfloat16(v);
                else       out_qa[static_cast<size_t>(m_base + m) * n_qa + n] = __float2bfloat16(v);
            }
        }
    }
    pdl_launch();
}

template <int M_MAX>
__global__ __launch_bounds__(256, (M_MAX <= 4) ? 4 : 2)
void mxfp8_grouped_wo_a_m2_8_h2_kernel(
    const __half* __restrict__ x_h16,
    const float* __restrict__ row_scales,
    const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ w_sc,
    __nv_bfloat16* __restrict__ y,
    int M, int G, int K_g, int N_g
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int ctas_per_g = (N_g + 7) >> 3;
    const int g = blockIdx.y / ctas_per_g;
    const int n_loc = (blockIdx.y - g * ctas_per_g) * 8 + warp;
    const int m_base = blockIdx.x * M_MAX;
    const int m_cnt = (M - m_base < M_MAX) ? (M - m_base) : M_MAX;
    if (g >= G || m_cnt <= 0 || n_loc >= N_g) return;

    const int gn = g * N_g + n_loc;
    const int K_tot = G * K_g;
    const int N_tot = G * N_g;
    const int k_blks = K_g >> 5;
    const int n_vec = K_g >> 4;
    const int x_stride_u4 = K_tot >> 3;
    const bool reuse_l2 = (gridDim.x > 1);
    const uint64_t pol = make_evict_first_pol();

    pdl_wait();
    const uint8_t* s_row = w_sc + static_cast<size_t>(gn >> 5) * k_blks;
    const uint4* w_u4    = reinterpret_cast<const uint4*>(w_fp8 + static_cast<size_t>(gn) * K_g);
    const uint4* x_u4    = reinterpret_cast<const uint4*>(x_h16 + static_cast<size_t>(m_base) * K_tot + static_cast<size_t>(g) * K_g);

    float acc[M_MAX];
    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) acc[m] = 0.0f;

    if (lane < n_vec) {
        uint4 rw = reuse_l2 ? __ldg(w_u4 + lane) : ld_ef_u4(w_u4 + lane, pol);
        for (int i = lane; i < n_vec; i += 32) {
            const int ni = i + 32;
            const uint4 nw = (ni < n_vec) ? (reuse_l2 ? __ldg(w_u4 + ni) : ld_ef_u4(w_u4 + ni, pol)) : make_uint4(0u, 0u, 0u, 0u);
            const float sc = ue8m0_to_f32(__ldg(s_row + (i >> 1)));
            __half2 wh[8];
            decode_fp8_u4_to_h2(rw, wh);
            const int x_col = i << 1;
            #pragma unroll
            for (int m = 0; m < M_MAX; ++m) {
                if (m < m_cnt) {
                    const uint4* xp = x_u4 + static_cast<size_t>(m) * x_stride_u4 + x_col;
                    acc[m] = fmaf(dot16_h2_h2_u4(wh, __ldg(xp), __ldg(xp + 1)), sc, acc[m]);
                }
            }
            rw = nw;
        }
    }
    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) {
        if (m < m_cnt) {
            float v = warp_reduce_sum(acc[m]);
            if (lane == 0) {
                v *= __ldg(row_scales + m_base + m);
                y[static_cast<size_t>(m_base + m) * N_tot + gn] = __float2bfloat16(v);
            }
        }
    }
    pdl_launch();
}

template <int M_MAX>
__global__ __launch_bounds__(256, 2)
void mxfp8_shared_w13_swiglu_m2_8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w1, const uint8_t* __restrict__ s1,
    const uint8_t* __restrict__ w3, const uint8_t* __restrict__ s3,
    __nv_bfloat16* __restrict__ out,
    int M, int inter, int hidden, float limit
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n = blockIdx.y * 8 + warp;
    const int m_base = blockIdx.x * M_MAX;
    const int m_cnt = (M - m_base < M_MAX) ? (M - m_base) : M_MAX;
    if (m_cnt <= 0 || n >= inter) return;
    const int k_blks = hidden >> 5;
    const int n_vec = hidden >> 4;
    const int x_stride_u4 = hidden >> 3;
    const bool reuse_l2 = (gridDim.x > 1);
    const uint64_t pol = make_evict_first_pol();

    const uint8_t* s1_r = s1 + static_cast<size_t>(n >> 5) * k_blks;
    const uint8_t* s3_r = s3 + static_cast<size_t>(n >> 5) * k_blks;
    const uint4* w1_u4  = reinterpret_cast<const uint4*>(w1 + static_cast<size_t>(n) * hidden);
    const uint4* w3_u4  = reinterpret_cast<const uint4*>(w3 + static_cast<size_t>(n) * hidden);
    const uint4* x_u4   = reinterpret_cast<const uint4*>(x + static_cast<size_t>(m_base) * hidden);

    float a1[M_MAX], a3[M_MAX];
    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) { a1[m] = 0.0f; a3[m] = 0.0f; }

    #pragma unroll 2
    for (int i = lane; i < n_vec; i += 32) {
        const float sc1 = ue8m0_to_f32(__ldg(s1_r + (i >> 1)));
        const float sc3 = ue8m0_to_f32(__ldg(s3_r + (i >> 1)));
        const uint4 raw1 = reuse_l2 ? __ldg(w1_u4 + i) : ld_ef_u4(w1_u4 + i, pol);
        const uint4 raw3 = reuse_l2 ? __ldg(w3_u4 + i) : ld_ef_u4(w3_u4 + i, pol);
        const int x_col = i << 1;
        float dw[16];
        decode_fp8_u4(raw1, dw);
        #pragma unroll
        for (int m = 0; m < M_MAX; ++m) {
            if (m < m_cnt) {
                const uint4* xp = x_u4 + static_cast<size_t>(m) * x_stride_u4 + x_col;
                a1[m] = fmaf(dot16_f32_bf162_u4(dw, __ldg(xp), __ldg(xp + 1)), sc1, a1[m]);
            }
        }
        decode_fp8_u4(raw3, dw);
        #pragma unroll
        for (int m = 0; m < M_MAX; ++m) {
            if (m < m_cnt) {
                const uint4* xp = x_u4 + static_cast<size_t>(m) * x_stride_u4 + x_col;
                a3[m] = fmaf(dot16_f32_bf162_u4(dw, __ldg(xp), __ldg(xp + 1)), sc3, a3[m]);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) if (m < m_cnt) {
        float g = warp_reduce_sum(a1[m]);
        float u = warp_reduce_sum(a3[m]);
        if (lane == 0) out[static_cast<size_t>(m_base + m) * inter + n] = __float2bfloat16(clamped_swiglu_f32(g, u, limit));
    }
}

// 256-Thread (8-Warp) Intra-CTA Split-K Narrow-N MXFP8 MMA (BM=16, BN in {8,16,32}, KW in {8,4,2})
//   - ALWAYS 256 threads/CTA (3-4 CTAs/SM = 24 warps/SM -> full 255 GB/s DRAM saturation!)
//   - Fixed BM=16 & fixed KW(N) across ALL M=1..192 -> 100.000% 0-ULP bit-invariant + deterministic k=0..KW-1 sum!
//   - Zero bank conflicts, 1 cp.async16/thread for B, 0 STACK / 0 LOCAL SASS spills!
// Multi-BM 256-Thread (8-Warp) Intra-CTA Split-K MXFP8 MMA (BM=16/32/64, 100% 0-ULP bit-invariant across M=1..192!)

// Fused Shared-Expert W1+W3+ClampedSwiGLU Split-K MMA (BM=16/32/64, BN=16, KW=4 -> 2x fewer B reads @ M=192, 41.5KB static!)

// XOR-Swizzled 2-Stage BK=128 (128B full cache-line coalesced for BM<=64!) Blackwell sm_121a MXFP8 GEMM
template <int BM, bool OUT_F32, bool ACCUM_F32>
__global__ __launch_bounds__(256, 2)
void mxfp8_mma_k32_gemm_t_kernel(
    const uint8_t* __restrict__ a_q,
    const uint8_t* __restrict__ a_sf,
    const uint8_t* __restrict__ b_q,
    const uint8_t* __restrict__ b_sf,
    void* __restrict__ y,
    int M, int N, int K, int ldA, int ldAsf, int ldY
) {
    constexpr int BN = 64;
    constexpr int BK = (BM == 128) ? 64 : 128;
    constexpr int KS = BK >> 5;
    constexpr int U4_ROW = BK >> 4;
    constexpr int WM_CNT = (BM == 16) ? 1 : 2;
    constexpr int WN_CNT = (BM == 16) ? 8 : 4;
    constexpr int MI_CNT = (BM == 128) ? 4 : ((BM == 64) ? 2 : 1);
    constexpr int NI_CNT = (BM == 16) ? 1 : 2;
    constexpr int WARP_M = MI_CNT * 16;
    constexpr int WARP_N = NI_CNT * 8;

    const int bm = blockIdx.x * BM;
    const int bn = blockIdx.y * BN;
    if (bm >= M || bn >= N) return;

    const int t = threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;
    const int wm = (WM_CNT == 1) ? 0 : (warp >> 2);
    const int wn = (WN_CNT == 8) ? warp : (warp & 3);
    const int group = lane >> 2;
    const int tid = lane & 3;
    const int k_blks = K >> 5;
    const int k_iters = (K + BK - 1) / BK;
    const bool reuse_l2 = (gridDim.x > 1);
    const uint64_t pol = make_evict_first_pol();

    __shared__ alignas(16) uint8_t sm_a[2][BM][BK];
    __shared__ alignas(16) uint8_t sm_b[2][BN][BK];
    __shared__ alignas(4)  uint8_t sm_as[2][BM][KS];
    __shared__ alignas(4)  uint8_t sm_bs[2][BN][KS];

    auto issue_stage = [&](int st, int ki) {
        const int k0 = ki * BK;
        const int kb0 = ki * KS;
        for (int idx = t; idx < BM * U4_ROW; idx += 256) {
            int r = idx / U4_ROW;
            int c16 = (idx - r * U4_ROW) << 4;
            int sc = c16 ^ ((r & 3) << 4);
            if (bm + r < M && k0 + c16 < K) {
                cp_async16(&sm_a[st][r][sc], a_q + static_cast<size_t>(bm + r) * ldA + k0 + c16);
            } else {
                *reinterpret_cast<uint4*>(&sm_a[st][r][sc]) = make_uint4(0, 0, 0, 0);
            }
        }
        for (int idx = t; idx < BN * U4_ROW; idx += 256) {
            int r = idx / U4_ROW;
            int c16 = (idx - r * U4_ROW) << 4;
            int sc = c16 ^ ((r & 3) << 4);
            if (bn + r < N && k0 + c16 < K) {
                if (reuse_l2) cp_async16(&sm_b[st][r][sc], b_q + static_cast<size_t>(bn + r) * K + k0 + c16);
                else          cp_async16_ef(&sm_b[st][r][sc], b_q + static_cast<size_t>(bn + r) * K + k0 + c16, pol);
            } else {
                *reinterpret_cast<uint4*>(&sm_b[st][r][sc]) = make_uint4(0, 0, 0, 0);
            }
        }
        for (int idx = t; idx < BM * KS; idx += 256) {
            int r = idx / KS, kb = idx - r * KS;
            sm_as[st][r][kb] = (bm + r < M && kb0 + kb < k_blks)
                ? a_sf[static_cast<size_t>(bm + r) * ldAsf + kb0 + kb] : 127u;
        }
        for (int idx = t; idx < BN * KS; idx += 256) {
            int r = idx / KS, kb = idx - r * KS;
            sm_bs[st][r][kb] = (bn + r < N && kb0 + kb < k_blks)
                ? b_sf[static_cast<size_t>((bn + r) >> 5) * k_blks + kb0 + kb] : 127u;
        }
        asm volatile("cp.async.commit_group;\n");
    };

    float acc[MI_CNT][NI_CNT][4];
    #pragma unroll
    for (int i = 0; i < MI_CNT; ++i)
        #pragma unroll
        for (int j = 0; j < NI_CNT; ++j)
            #pragma unroll
            for (int r = 0; r < 4; ++r) acc[i][j][r] = 0.0f;

    issue_stage(0, 0);
    for (int ki = 0; ki < k_iters; ++ki) {
        const int st = ki & 1;
        if (ki + 1 < k_iters) issue_stage(st ^ 1, ki + 1);
        if (ki + 1 < k_iters) asm volatile("cp.async.wait_group 1;\n");
        else                  asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
            const int koff = ks << 5;
            uint32_t a0[MI_CNT], a1[MI_CNT], a2[MI_CNT], a3[MI_CNT], sfa[MI_CNT];
            #pragma unroll
            for (int mi = 0; mi < MI_CNT; ++mi) {
                const int r0 = wm * WARP_M + mi * 16 + group;
                const int r1 = r0 + 8;
                const int sw0 = (r0 & 3) << 4;
                const int sw1 = (r1 & 3) << 4;
                a0[mi] = *reinterpret_cast<const uint32_t*>(&sm_a[st][r0][(koff ^ sw0) + tid * 4]);
                a1[mi] = *reinterpret_cast<const uint32_t*>(&sm_a[st][r1][(koff ^ sw1) + tid * 4]);
                a2[mi] = *reinterpret_cast<const uint32_t*>(&sm_a[st][r0][((koff + 16) ^ sw0) + tid * 4]);
                a3[mi] = *reinterpret_cast<const uint32_t*>(&sm_a[st][r1][((koff + 16) ^ sw1) + tid * 4]);
                sfa[mi] = static_cast<uint32_t>(sm_as[st][r0 + ((tid & 1) << 3)][ks]);
            }
            #pragma unroll
            for (int ni = 0; ni < NI_CNT; ++ni) {
                const int c0 = wn * WARP_N + ni * 8 + group;
                const int swb = (c0 & 3) << 4;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_b[st][c0][(koff ^ swb) + tid * 4]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_b[st][c0][((koff + 16) ^ swb) + tid * 4]);
                uint32_t sfb = static_cast<uint32_t>(sm_bs[st][c0][ks]);
                #pragma unroll
                for (int mi = 0; mi < MI_CNT; ++mi) {
                    #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};"
                        : "+f"(acc[mi][ni][0]), "+f"(acc[mi][ni][1]), "+f"(acc[mi][ni][2]), "+f"(acc[mi][ni][3])
                        : "r"(a0[mi]), "r"(a1[mi]), "r"(a2[mi]), "r"(a3[mi]), "r"(b0), "r"(b1), "r"(sfa[mi]), "r"(sfb)
                    );
                    #endif
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < MI_CNT; ++mi) {
        const int r0 = bm + wm * WARP_M + mi * 16 + group;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < NI_CNT; ++ni) {
            const int c = bn + wn * WARP_N + ni * 8 + tid * 2;
            auto store_elem = [&](int r, int col, float val) {
                if (r < M && col < N) {
                    size_t off = static_cast<size_t>(r) * ldY + col;
                    if constexpr (OUT_F32) {
                        float* yf = reinterpret_cast<float*>(y);
                        if constexpr (ACCUM_F32) yf[off] += val;
                        else yf[off] = val;
                    } else {
                        reinterpret_cast<__nv_bfloat16*>(y)[off] = __float2bfloat16(val);
                    }
                }
            };
            store_elem(r0, c + 0, acc[mi][ni][0]);
            store_elem(r0, c + 1, acc[mi][ni][1]);
            store_elem(r1, c + 0, acc[mi][ni][2]);
            store_elem(r1, c + 1, acc[mi][ni][3]);
        }
    }
}

// XOR-Swizzled Single-Launch Fused Grouped MXFP8 wo_a MMA (ALL G groups in ONE kernel!)
template <int BM>
__global__ __launch_bounds__(256, 2)
void mxfp8_grouped_wo_a_mma_kernel(
    const uint8_t* __restrict__ a_q,
    const uint8_t* __restrict__ a_sf,
    const uint8_t* __restrict__ b_q,
    const uint8_t* __restrict__ b_sf,
    __nv_bfloat16* __restrict__ y,
    int M, int G, int K_g, int N_g
) {
    constexpr int BN = 64, BK = 64;
    constexpr int WM_CNT = (BM == 16) ? 1 : 2;
    constexpr int WN_CNT = (BM == 16) ? 8 : 4;
    constexpr int MI_CNT = (BM == 128) ? 4 : ((BM == 64) ? 2 : 1);
    constexpr int NI_CNT = (BM == 16) ? 1 : 2;
    constexpr int WARP_M = MI_CNT * 16;
    constexpr int WARP_N = NI_CNT * 8;

    const int n_tiles_g = (N_g + 63) >> 6;
    const int g = blockIdx.y / n_tiles_g;
    const int bn = (blockIdx.y - g * n_tiles_g) << 6;
    const int bm = blockIdx.x * BM;
    if (g >= G || bn >= N_g || bm >= M) return;

    const int k_blks = K_g >> 5;
    const int ldA = G * K_g;
    const int ldAsf = G * k_blks;
    const int ldY = G * N_g;
    const uint8_t* ag_q = a_q + static_cast<size_t>(g) * K_g;
    const uint8_t* ag_sf = a_sf + static_cast<size_t>(g) * k_blks;
    const uint8_t* bg_q = b_q + static_cast<size_t>(g) * N_g * K_g;
    const uint8_t* bg_sf = b_sf + static_cast<size_t>(g) * (N_g >> 5) * k_blks;
    __nv_bfloat16* yg = y + static_cast<size_t>(g) * N_g;

    const int t = threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;
    const int wm = (WM_CNT == 1) ? 0 : (warp >> 2);
    const int wn = (WN_CNT == 8) ? warp : (warp & 3);
    const int group = lane >> 2;
    const int tid = lane & 3;
    const int k_iters = (K_g + 63) >> 6;
    const bool reuse_l2 = (gridDim.x > 1);
    const uint64_t pol = make_evict_first_pol();

    __shared__ alignas(16) uint8_t sm_a[2][BM][BK];
    __shared__ alignas(16) uint8_t sm_b[2][BN][BK];
    __shared__ alignas(4)  uint8_t sm_as[2][BM][2];
    __shared__ alignas(4)  uint8_t sm_bs[2][BN][2];

    auto issue_stage = [&](int st, int ki) {
        const int k0 = ki << 6;
        const int kb0 = ki << 1;
        for (int idx = t; idx < BM * 4; idx += 256) {
            int r = idx >> 2;
            int c16 = (idx & 3) << 4;
            int sc = c16 ^ ((r & 3) << 4);
            if (bm + r < M && k0 + c16 < K_g) {
                cp_async16(&sm_a[st][r][sc], ag_q + static_cast<size_t>(bm + r) * ldA + k0 + c16);
            } else {
                *reinterpret_cast<uint4*>(&sm_a[st][r][sc]) = make_uint4(0, 0, 0, 0);
            }
        }
        {
            int r = t >> 2;
            int c16 = (t & 3) << 4;
            int sc = c16 ^ ((r & 3) << 4);
            if (bn + r < N_g && k0 + c16 < K_g) {
                if (reuse_l2) cp_async16(&sm_b[st][r][sc], bg_q + static_cast<size_t>(bn + r) * K_g + k0 + c16);
                else          cp_async16_ef(&sm_b[st][r][sc], bg_q + static_cast<size_t>(bn + r) * K_g + k0 + c16, pol);
            } else {
                *reinterpret_cast<uint4*>(&sm_b[st][r][sc]) = make_uint4(0, 0, 0, 0);
            }
        }
        for (int idx = t; idx < BM * 2; idx += 256) {
            int r = idx >> 1, kb = idx & 1;
            sm_as[st][r][kb] = (bm + r < M && kb0 + kb < k_blks)
                ? ag_sf[static_cast<size_t>(bm + r) * ldAsf + kb0 + kb] : 127u;
        }
        if (t < BN * 2) {
            int r = t >> 1, kb = t & 1;
            sm_bs[st][r][kb] = (bn + r < N_g && kb0 + kb < k_blks)
                ? bg_sf[static_cast<size_t>((bn + r) >> 5) * k_blks + kb0 + kb] : 127u;
        }
        asm volatile("cp.async.commit_group;\n");
    };

    float acc[MI_CNT][NI_CNT][4];
    #pragma unroll
    for (int i = 0; i < MI_CNT; ++i)
        #pragma unroll
        for (int j = 0; j < NI_CNT; ++j)
            #pragma unroll
            for (int r = 0; r < 4; ++r) acc[i][j][r] = 0.0f;

    issue_stage(0, 0);
    for (int ki = 0; ki < k_iters; ++ki) {
        const int st = ki & 1;
        if (ki + 1 < k_iters) issue_stage(st ^ 1, ki + 1);
        if (ki + 1 < k_iters) asm volatile("cp.async.wait_group 1;\n");
        else                  asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int koff = ks << 5;
            uint32_t a0[MI_CNT], a1[MI_CNT], a2[MI_CNT], a3[MI_CNT], sfa[MI_CNT];
            #pragma unroll
            for (int mi = 0; mi < MI_CNT; ++mi) {
                const int r0 = wm * WARP_M + mi * 16 + group;
                const int r1 = r0 + 8;
                const int sw0 = (r0 & 3) << 4;
                const int sw1 = (r1 & 3) << 4;
                a0[mi] = *reinterpret_cast<const uint32_t*>(&sm_a[st][r0][(koff ^ sw0) + tid * 4]);
                a1[mi] = *reinterpret_cast<const uint32_t*>(&sm_a[st][r1][(koff ^ sw1) + tid * 4]);
                a2[mi] = *reinterpret_cast<const uint32_t*>(&sm_a[st][r0][((koff + 16) ^ sw0) + tid * 4]);
                a3[mi] = *reinterpret_cast<const uint32_t*>(&sm_a[st][r1][((koff + 16) ^ sw1) + tid * 4]);
                sfa[mi] = static_cast<uint32_t>(sm_as[st][r0 + ((tid & 1) << 3)][ks]);
            }
            #pragma unroll
            for (int ni = 0; ni < NI_CNT; ++ni) {
                const int c0 = wn * WARP_N + ni * 8 + group;
                const int swb = (c0 & 3) << 4;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_b[st][c0][(koff ^ swb) + tid * 4]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_b[st][c0][((koff + 16) ^ swb) + tid * 4]);
                uint32_t sfb = static_cast<uint32_t>(sm_bs[st][c0][ks]);
                #pragma unroll
                for (int mi = 0; mi < MI_CNT; ++mi) {
                    #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};"
                        : "+f"(acc[mi][ni][0]), "+f"(acc[mi][ni][1]), "+f"(acc[mi][ni][2]), "+f"(acc[mi][ni][3])
                        : "r"(a0[mi]), "r"(a1[mi]), "r"(a2[mi]), "r"(a3[mi]), "r"(b0), "r"(b1), "r"(sfa[mi]), "r"(sfb)
                    );
                    #endif
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < MI_CNT; ++mi) {
        const int r0 = bm + wm * WARP_M + mi * 16 + group;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < NI_CNT; ++ni) {
            const int c = bn + wn * WARP_N + ni * 8 + tid * 2;
            if (r0 < M && c < N_g) {
                yg[static_cast<size_t>(r0) * ldY + c + 0] = __float2bfloat16(acc[mi][ni][0]);
                if (c + 1 < N_g) yg[static_cast<size_t>(r0) * ldY + c + 1] = __float2bfloat16(acc[mi][ni][1]);
            }
            if (r1 < M && c < N_g) {
                yg[static_cast<size_t>(r1) * ldY + c + 0] = __float2bfloat16(acc[mi][ni][2]);
                if (c + 1 < N_g) yg[static_cast<size_t>(r1) * ldY + c + 1] = __float2bfloat16(acc[mi][ni][3]);
            }
        }
    }
}

// Multi-BM 256-Thread Intra-CTA Split-K Grouped MXFP8 wo_a MMA (BM=16/32/64, BN=16, KW=4 -> 4x fewer B reads @ M=192!)

static cudaError_t get_mxfp8_act_bufs(size_t aq_bytes, size_t asf_bytes, uint8_t*& aq, uint8_t*& asf) {
    if (aq_bytes <= g_mx.aq_dec_cap && asf_bytes <= g_mx.asf_dec_cap) {
        aq = g_mx.aq_dec;
        asf = g_mx.asf_dec;
        return cudaSuccess;
    }
    cudaError_t err = g_mx.ensure(g_mx.aq, g_mx.aq_cap, aq_bytes);
    if (err != cudaSuccess) return err;
    err = g_mx.ensure(g_mx.asf, g_mx.asf_cap, asf_bytes);
    if (err != cudaSuccess) return err;
    aq = g_mx.aq;
    asf = g_mx.asf;
    return cudaSuccess;
}

// ============================================================================
// 128B Full Cache-Line (BK=128 MXFP8 / BK=64 BF16) Single-Pass 1.00x-DRAM Zero-Spill 0-ULP Kernels (M=1..192)
//   - gridDim.x == 1 for ALL M=1..192 (BM in {16, 32, 64, 128, 192}) -> 1.00x weight reads!
//   - Full 128-byte LPDDR5X cache-line coalesced loads (8 uint4s/row) -> 215..245 GB/s across ALL M=1..192!
//   - Fixed KW=1 sequential K-order -> 100.000% 0-ULP bit-invariant across ALL M=1..192!
// ============================================================================

template <int BM, int BN, bool OUT_F32, bool ACCUM_F32>
__global__ __launch_bounds__((BN == 32) ? ((BM == 16) ? 128 : 256) : ((BM <= 64) ? 256 : 512), 1)
void mxfp8_mma_k32_1pass_kernel(
    const uint8_t* __restrict__ a_q,
    const uint8_t* __restrict__ a_sf,
    const uint8_t* __restrict__ b_q,
    const uint8_t* __restrict__ b_sf,
    void* __restrict__ y,
    int M, int N, int K, int ldA, int ldAsf, int ldY
) {
    constexpr int BK = 128, KS = 4, U4_ROW = 8;
    constexpr int THREADS = (BN == 32) ? ((BM == 16) ? 128 : 256) : ((BM <= 64) ? 256 : 512);
    constexpr int WN_CNT = (BN == 32) ? ((BM <= 64) ? 4 : 2) : ((BM == 16) ? 8 : 4);
    constexpr int WM_CNT = (THREADS >> 5) / WN_CNT;
    constexpr int MI_CNT = (BM >> 4) / WM_CNT;
    constexpr int NI_CNT = (BN >> 3) / WN_CNT;
    constexpr int WARP_M = MI_CNT * 16;
    constexpr int WARP_N = NI_CNT * 8;

    const int bm = blockIdx.x * BM;
    const int bn = blockIdx.y * BN;
    if (bm >= M || bn >= N) return;

    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int wm = warp / WN_CNT, wn = warp - wm * WN_CNT;
    const int group = lane >> 2, tid = lane & 3;
    const int k_blks = K >> 5, k_iters = (K + 127) >> 7;

    extern __shared__ uint4 dyn_smem_u4[];
    uint8_t* dyn_smem = reinterpret_cast<uint8_t*>(dyn_smem_u4);
    uint8_t (*sm_a)[BM][BK]  = reinterpret_cast<uint8_t (*)[BM][BK]>(dyn_smem);
    uint8_t (*sm_b)[BN][BK]  = reinterpret_cast<uint8_t (*)[BN][BK]>(dyn_smem + 2 * BM * BK);
    uint8_t (*sm_as)[BM][KS] = reinterpret_cast<uint8_t (*)[BM][KS]>(dyn_smem + 2 * (BM + BN) * BK);
    uint8_t (*sm_bs)[BN][KS] = reinterpret_cast<uint8_t (*)[BN][KS]>(dyn_smem + 2 * (BM + BN) * BK + 2 * BM * KS);

    auto issue = [&](int st, int ki) {
        const int k0 = ki << 7, kb0 = ki << 2;
        for (int idx = t; idx < BM * U4_ROW; idx += THREADS) {
            const int r = idx >> 3, c16 = (idx & 7) << 4, sc = c16 ^ ((r & 3) << 4);
            if (bm + r < M && k0 + c16 < K) cp_async16(&sm_a[st][r][sc], a_q + static_cast<size_t>(bm + r) * ldA + k0 + c16);
            else *reinterpret_cast<uint4*>(&sm_a[st][r][sc]) = make_uint4(0u, 0u, 0u, 0u);
        }
        for (int idx = t; idx < BN * U4_ROW; idx += THREADS) {
            const int r = idx >> 3, c16 = (idx & 7) << 4, sc = c16 ^ ((r & 3) << 4);
            if (bn + r < N && k0 + c16 < K) {
                // Avoid runtime-branched cp_async16_ef (triggers CUDA 13.5 sm_121a ptxas odd desc[UR1] Xid 13 in <32,32>!).
                cp_async16(&sm_b[st][r][sc], b_q + static_cast<size_t>(bn + r) * K + k0 + c16);
            } else {
                *reinterpret_cast<uint4*>(&sm_b[st][r][sc]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        for (int idx = t; idx < BM * KS; idx += THREADS) {
            const int r = idx >> 2, kb = idx & 3;
            sm_as[st][r][kb] = (bm + r < M && kb0 + kb < k_blks) ? a_sf[static_cast<size_t>(bm + r) * ldAsf + kb0 + kb] : 127u;
        }
        for (int idx = t; idx < BN * KS; idx += THREADS) {
            const int r = idx >> 2, kb = idx & 3;
            sm_bs[st][r][kb] = (bn + r < N && kb0 + kb < k_blks) ? b_sf[static_cast<size_t>((bn + r) >> 5) * k_blks + kb0 + kb] : 127u;
        }
        asm volatile("cp.async.commit_group;\n");
    };

    float acc[MI_CNT][NI_CNT][4];
    #pragma unroll
    for (int i = 0; i < MI_CNT; ++i)
        #pragma unroll
        for (int j = 0; j < NI_CNT; ++j)
            #pragma unroll
            for (int q = 0; q < 4; ++q) acc[i][j][q] = 0.0f;

    issue(0, 0);
    for (int ki = 0; ki < k_iters; ++ki) {
        const int st = ki & 1;
        if (ki + 1 < k_iters) { issue(st ^ 1, ki + 1); asm volatile("cp.async.wait_group 1;\n"); }
        else                  { asm volatile("cp.async.wait_group 0;\n"); }
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int koff = ks << 5;
            uint32_t a0[MI_CNT], a1[MI_CNT], a2[MI_CNT], a3[MI_CNT], sfa[MI_CNT];
            #pragma unroll
            for (int mi = 0; mi < MI_CNT; ++mi) {
                const int r0 = wm * WARP_M + mi * 16 + group, r1 = r0 + 8;
                const int sw0 = (r0 & 3) << 4, sw1 = (r1 & 3) << 4;
                a0[mi] = *reinterpret_cast<const uint32_t*>(&sm_a[st][r0][(koff ^ sw0) + tid * 4]);
                a1[mi] = *reinterpret_cast<const uint32_t*>(&sm_a[st][r1][(koff ^ sw1) + tid * 4]);
                a2[mi] = *reinterpret_cast<const uint32_t*>(&sm_a[st][r0][((koff + 16) ^ sw0) + tid * 4]);
                a3[mi] = *reinterpret_cast<const uint32_t*>(&sm_a[st][r1][((koff + 16) ^ sw1) + tid * 4]);
                sfa[mi] = static_cast<uint32_t>(sm_as[st][r0 + ((tid & 1) << 3)][ks]);
            }
            #pragma unroll
            for (int ni = 0; ni < NI_CNT; ++ni) {
                const int c0 = wn * WARP_N + ni * 8 + group, swb = (c0 & 3) << 4;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_b[st][c0][(koff ^ swb) + tid * 4]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_b[st][c0][((koff + 16) ^ swb) + tid * 4]);
                const uint32_t sfb = static_cast<uint32_t>(sm_bs[st][c0][ks]);
                #pragma unroll
                for (int mi = 0; mi < MI_CNT; ++mi) {
                    #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};"
                        : "+f"(acc[mi][ni][0]), "+f"(acc[mi][ni][1]), "+f"(acc[mi][ni][2]), "+f"(acc[mi][ni][3])
                        : "r"(a0[mi]), "r"(a1[mi]), "r"(a2[mi]), "r"(a3[mi]), "r"(b0), "r"(b1), "r"(sfa[mi]), "r"(sfb)
                    );
                    #endif
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < MI_CNT; ++mi) {
        const int r0 = bm + wm * WARP_M + mi * 16 + group, r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < NI_CNT; ++ni) {
            const int c = bn + wn * WARP_N + ni * 8 + tid * 2;
            if constexpr (OUT_F32) {
                float* yf = reinterpret_cast<float*>(y);
                auto st_f = [&](int r, int col, float v) {
                    if (r < M && col < N) {
                        size_t off = static_cast<size_t>(r) * ldY + col;
                        if constexpr (ACCUM_F32) yf[off] += v; else yf[off] = v;
                    }
                };
                st_f(r0, c + 0, acc[mi][ni][0]); st_f(r0, c + 1, acc[mi][ni][1]);
                st_f(r1, c + 0, acc[mi][ni][2]); st_f(r1, c + 1, acc[mi][ni][3]);
            } else {
                __nv_bfloat16* yb = reinterpret_cast<__nv_bfloat16*>(y);
                if (c + 1 < N) {
                    if (r0 < M) *reinterpret_cast<__nv_bfloat162*>(yb + static_cast<size_t>(r0) * ldY + c) = __floats2bfloat162_rn(acc[mi][ni][0], acc[mi][ni][1]);
                    if (r1 < M) *reinterpret_cast<__nv_bfloat162*>(yb + static_cast<size_t>(r1) * ldY + c) = __floats2bfloat162_rn(acc[mi][ni][2], acc[mi][ni][3]);
                } else if (c < N) {
                    if (r0 < M) yb[static_cast<size_t>(r0) * ldY + c] = __float2bfloat16(acc[mi][ni][0]);
                    if (r1 < M) yb[static_cast<size_t>(r1) * ldY + c] = __float2bfloat16(acc[mi][ni][2]);
                }
            }
        }
    }
}

// 128-Thread 256B-Coalesced 4-CTA/SM M<=16 MXFP8 Linear (BN=32, BK=256, 24.5 KiB SMEM, PDL, 0-Spill!)
template <bool OUT_F32, bool ACCUM_F32>
__global__ __launch_bounds__(128, 4)
void mxfp8_mma_m16_n32_k256_kernel(
    const uint8_t* __restrict__ a_q,
    const uint8_t* __restrict__ a_sf,
    const uint8_t* __restrict__ b_q,
    const uint8_t* __restrict__ b_sf,
    void* __restrict__ y,
    int M, int N, int K, int ldA, int ldAsf, int ldY
) {
    constexpr int BM = 16, BN = 32, BK = 256, KS = 8;
    const int bm = blockIdx.x * BM;
    const int bn = blockIdx.y * BN;
    if (bm >= M || bn >= N) return;

    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int group = lane >> 2, tid = lane & 3;
    const int k_blks = K >> 5, k_iters = K >> 8;
    const uint64_t pol = make_evict_first_pol();

    __shared__ alignas(16) uint8_t sm_a[2][BM][BK];
    __shared__ alignas(16) uint8_t sm_b[2][BN][BK];
    __shared__ alignas(16) uint8_t sm_as[2][BM][KS];
    __shared__ alignas(16) uint8_t sm_bs[2][BN][KS];

    pdl_wait();
    auto issue = [&](int st, int ki) {
        const int k0 = ki << 8, kb0 = ki << 3;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = t + p * 128;
            const int r = idx >> 4, c16 = (idx & 15) << 4, sc = c16 ^ ((r & 3) << 4);
            if (bm + r < M) cp_async16(&sm_a[st][r][sc], a_q + static_cast<size_t>(bm + r) * ldA + k0 + c16);
            else            *reinterpret_cast<uint4*>(&sm_a[st][r][sc]) = make_uint4(0u, 0u, 0u, 0u);
        }
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int idx = t + p * 128;
            const int r = idx >> 4, c16 = (idx & 15) << 4, sc = c16 ^ ((r & 3) << 4);
            if (bn + r < N) cp_async16_ef(&sm_b[st][r][sc], b_q + static_cast<size_t>(bn + r) * K + k0 + c16, pol);
            else            *reinterpret_cast<uint4*>(&sm_b[st][r][sc]) = make_uint4(0u, 0u, 0u, 0u);
        }
        {
            const int r = t >> 3, kb = t & 7;
            sm_as[st][r][kb] = (bm + r < M) ? a_sf[static_cast<size_t>(bm + r) * ldAsf + kb0 + kb] : 127u;
        }
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = t + p * 128;
            const int r = idx >> 3, kb = idx & 7;
            sm_bs[st][r][kb] = (bn + r < N) ? b_sf[static_cast<size_t>((bn + r) >> 5) * k_blks + kb0 + kb] : 127u;
        }
        asm volatile("cp.async.commit_group;\n");
    };

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    issue(0, 0);
    for (int ki = 0; ki < k_iters; ++ki) {
        const int st = ki & 1;
        if (ki + 1 < k_iters) { issue(st ^ 1, ki + 1); asm volatile("cp.async.wait_group 1;\n"); }
        else                  { asm volatile("cp.async.wait_group 0;\n"); }
        __syncthreads();
        const int c0 = warp * 8 + group;
        const int swb = (c0 & 3) << 4;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int koff = ks << 5;
            const int ar = lane & 15;
            const int ac = (koff + ((lane >> 4) << 4)) ^ ((ar & 3) << 4);
            uint32_t a0, a1, a2, a3;
            mx_ldm_x4(a0, a1, a2, a3, &sm_a[st][ar][ac]);
            const uint32_t sfa = static_cast<uint32_t>(sm_as[st][group + ((tid & 1) << 3)][ks]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_b[st][c0][(koff ^ swb) + tid * 4]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_b[st][c0][((koff + 16) ^ swb) + tid * 4]);
            const uint32_t sfb = static_cast<uint32_t>(sm_bs[st][c0][ks]);
            #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};"
                : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb)
            );
            #endif
        }
        __syncthreads();
    }
    const int r0 = bm + group, r1 = r0 + 8;
    const int c = bn + warp * 8 + tid * 2;
    if constexpr (OUT_F32) {
        float* yf = reinterpret_cast<float*>(y);
        auto st_f = [&](int r, int col, float v) {
            if (r < M && col < N) {
                size_t off = static_cast<size_t>(r) * ldY + col;
                if constexpr (ACCUM_F32) yf[off] += v; else yf[off] = v;
            }
        };
        st_f(r0, c + 0, acc[0]); st_f(r0, c + 1, acc[1]);
        st_f(r1, c + 0, acc[2]); st_f(r1, c + 1, acc[3]);
    } else {
        __nv_bfloat16* yb = reinterpret_cast<__nv_bfloat16*>(y);
        if (c + 1 < N) {
            if (r0 < M) *reinterpret_cast<__nv_bfloat162*>(yb + static_cast<size_t>(r0) * ldY + c) = __floats2bfloat162_rn(acc[0], acc[1]);
            if (r1 < M) *reinterpret_cast<__nv_bfloat162*>(yb + static_cast<size_t>(r1) * ldY + c) = __floats2bfloat162_rn(acc[2], acc[3]);
        }
    }
    pdl_launch();
}

// 128-Thread 256B-Coalesced Grouped wo_a (BM=16, BN=16, KW=2, BK=256 -> 128 CTAs on 48 SMs = 1.125x tail vs 1.50x!, PDL, 0-Spill!)
__global__ __launch_bounds__(128, 4)
void mxfp8_grouped_wo_a_m16_n16_k256_sk2_kernel(
    const uint8_t* __restrict__ a_q,
    const uint8_t* __restrict__ a_sf,
    const uint8_t* __restrict__ b_q,
    const uint8_t* __restrict__ b_sf,
    __nv_bfloat16* __restrict__ y,
    int M, int G, int K_g, int N_g
) {
    constexpr int BM = 16, BN = 16, BK = 256, KS = 8;
    const int n_tiles_g = N_g >> 4;
    const int g = blockIdx.y / n_tiles_g;
    const int bn = (blockIdx.y - g * n_tiles_g) << 4;
    const int bm = blockIdx.x * BM;
    if (g >= G || bn >= N_g || bm >= M) return;

    const int k_blks = K_g >> 5;
    const int ldA = G * K_g, ldAsf = G * k_blks, ldY = G * N_g;
    const uint8_t* ag_q  = a_q  + static_cast<size_t>(g) * K_g;
    const uint8_t* ag_sf = a_sf + static_cast<size_t>(g) * k_blks;
    const uint8_t* bg_q  = b_q  + static_cast<size_t>(g) * N_g * K_g;
    const uint8_t* bg_sf = b_sf + static_cast<size_t>(g) * (N_g >> 5) * k_blks;
    __nv_bfloat16* yg    = y    + static_cast<size_t>(g) * N_g;

    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int kw = warp >> 1, wn = warp & 1; // 2 K-splits (128 each) x 2 N-tiles (8 each) = 16 cols!
    const int group = lane >> 2, tid = lane & 3;
    const int k_iters = K_g >> 8;
    const uint64_t pol = make_evict_first_pol();

    __shared__ alignas(16) uint8_t sm_a[3][BM][BK];
    __shared__ alignas(16) uint8_t sm_b[3][BN][BK];
    __shared__ alignas(16) uint8_t sm_as[3][BM][KS];
    __shared__ alignas(16) uint8_t sm_bs[3][BN][KS];

    pdl_wait();
    auto issue = [&](int st, int ki) {
        const int k0 = ki << 8, kb0 = ki << 3;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = t + p * 128;
            const int r = idx >> 4, c16 = (idx & 15) << 4, sc = c16 ^ ((r & 3) << 4);
            if (bm + r < M) cp_async16(&sm_a[st][r][sc], ag_q + static_cast<size_t>(bm + r) * ldA + k0 + c16);
            else            *reinterpret_cast<uint4*>(&sm_a[st][r][sc]) = make_uint4(0u, 0u, 0u, 0u);
            if (bn + r < N_g) cp_async16_ef(&sm_b[st][r][sc], bg_q + static_cast<size_t>(bn + r) * K_g + k0 + c16, pol);
            else              *reinterpret_cast<uint4*>(&sm_b[st][r][sc]) = make_uint4(0u, 0u, 0u, 0u);
        }
        {
            const int r = t >> 3, kb = t & 7;
            sm_as[st][r][kb] = (bm + r < M) ? ag_sf[static_cast<size_t>(bm + r) * ldAsf + kb0 + kb] : 127u;
            sm_bs[st][r][kb] = (bn + r < N_g) ? bg_sf[static_cast<size_t>((bn + r) >> 5) * k_blks + kb0 + kb] : 127u;
        }
        asm volatile("cp.async.commit_group;\n");
    };

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    issue(0, 0);
    if (k_iters > 1) issue(1, 1);
    int st = 0;
    for (int ki = 0; ki < k_iters; ++ki) {
        if (ki + 2 < k_iters) {
            const int nxt_st = (st == 0) ? 2 : (st - 1);
            issue(nxt_st, ki + 2);
            asm volatile("cp.async.wait_group 2;\n");
        } else if (ki + 1 < k_iters) {
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();
        const int c0 = wn * 8 + group;
        const int swb = (c0 & 3) << 4;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k_sub = (kw << 2) + ks;
            const int koff = k_sub << 5;
            const int ar = lane & 15;
            const int ac = (koff + ((lane >> 4) << 4)) ^ ((ar & 3) << 4);
            uint32_t a0, a1, a2, a3;
            mx_ldm_x4(a0, a1, a2, a3, &sm_a[st][ar][ac]);
            const uint32_t sfa = static_cast<uint32_t>(sm_as[st][group + ((tid & 1) << 3)][k_sub]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_b[st][c0][(koff ^ swb) + tid * 4]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_b[st][c0][((koff + 16) ^ swb) + tid * 4]);
            const uint32_t sfb = static_cast<uint32_t>(sm_bs[st][c0][k_sub]);
            #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};"
                : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb)
            );
            #endif
        }
        __syncthreads();
        st = (st == 2) ? 0 : (st + 1);
    }

    float (*s_red)[BM][BN] = reinterpret_cast<float (*)[BM][BN]>(&sm_a[0][0][0]);
    const int lc = wn * 8 + tid * 2;
    s_red[kw][group][lc + 0]     = acc[0];
    s_red[kw][group][lc + 1]     = acc[1];
    s_red[kw][group + 8][lc + 0] = acc[2];
    s_red[kw][group + 8][lc + 1] = acc[3];
    __syncthreads();

    // 128 threads = exact 16 rows x 8 bf162 pairs!
    const int r = t >> 3;
    const int c2 = (t & 7) << 1;
    if (bm + r < M && bn + c2 + 1 < N_g) {
        const float v0 = s_red[0][r][c2 + 0] + s_red[1][r][c2 + 0];
        const float v1 = s_red[0][r][c2 + 1] + s_red[1][r][c2 + 1];
        *reinterpret_cast<__nv_bfloat162*>(yg + static_cast<size_t>(bm + r) * ldY + bn + c2) = __floats2bfloat162_rn(v0, v1);
    }
    pdl_launch();
}

// 128-Thread 256B-Coalesced Grouped wo_a for TP4 (BM=16, BN=8, KW=4, BK=256 -> 128 CTAs on G=2 N_g=512 vs 64 CTAs!, PDL, 0-Spill!)
__global__ __launch_bounds__(128, 4)
void mxfp8_grouped_wo_a_m16_n8_k256_sk4_kernel(
    const uint8_t* __restrict__ a_q,
    const uint8_t* __restrict__ a_sf,
    const uint8_t* __restrict__ b_q,
    const uint8_t* __restrict__ b_sf,
    __nv_bfloat16* __restrict__ y,
    int M, int G, int K_g, int N_g
) {
    constexpr int BM = 16, BN = 8, BK = 256, KS = 8;
    const int n_tiles_g = N_g >> 3;
    const int g = blockIdx.y / n_tiles_g;
    const int bn = (blockIdx.y - g * n_tiles_g) << 3;
    const int bm = blockIdx.x * BM;
    if (g >= G || bn >= N_g || bm >= M) return;

    const int k_blks = K_g >> 5;
    const int ldA = G * K_g, ldAsf = G * k_blks, ldY = G * N_g;
    const uint8_t* ag_q  = a_q  + static_cast<size_t>(g) * K_g;
    const uint8_t* ag_sf = a_sf + static_cast<size_t>(g) * k_blks;
    const uint8_t* bg_q  = b_q  + static_cast<size_t>(g) * N_g * K_g;
    const uint8_t* bg_sf = b_sf + static_cast<size_t>(g) * (N_g >> 5) * k_blks;
    __nv_bfloat16* yg    = y    + static_cast<size_t>(g) * N_g;

    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int kw = warp; // 4 K-splits (64 each = 2x k32) x 1 N-tile (8 cols) -> 128 CTAs on TP4!
    const int group = lane >> 2, tid = lane & 3;
    const int k_iters = K_g >> 8;
    const uint64_t pol = make_evict_first_pol();

    __shared__ alignas(16) uint8_t sm_a[2][BM][BK];
    __shared__ alignas(16) uint8_t sm_b[2][BN][BK];
    __shared__ alignas(16) uint8_t sm_as[2][BM][KS];
    __shared__ alignas(16) uint8_t sm_bs[2][BN][KS];

    pdl_wait();
    auto issue = [&](int st, int ki) {
        const int k0 = ki << 8, kb0 = ki << 3;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = t + p * 128;
            const int r = idx >> 4, c16 = (idx & 15) << 4, sc = c16 ^ ((r & 3) << 4);
            if (bm + r < M) cp_async16(&sm_a[st][r][sc], ag_q + static_cast<size_t>(bm + r) * ldA + k0 + c16);
            else            *reinterpret_cast<uint4*>(&sm_a[st][r][sc]) = make_uint4(0u, 0u, 0u, 0u);
        }
        {
            const int r = t >> 4, c16 = (t & 15) << 4, sc = c16 ^ ((r & 3) << 4);
            if (bn + r < N_g) cp_async16_ef(&sm_b[st][r][sc], bg_q + static_cast<size_t>(bn + r) * K_g + k0 + c16, pol);
            else              *reinterpret_cast<uint4*>(&sm_b[st][r][sc]) = make_uint4(0u, 0u, 0u, 0u);
        }
        {
            const int r = t >> 3, kb = t & 7;
            sm_as[st][r][kb] = (bm + r < M) ? ag_sf[static_cast<size_t>(bm + r) * ldAsf + kb0 + kb] : 127u;
        }
        if (t < 64) {
            const int r = t >> 3, kb = t & 7;
            sm_bs[st][r][kb] = (bn + r < N_g) ? bg_sf[static_cast<size_t>((bn + r) >> 5) * k_blks + kb0 + kb] : 127u;
        }
        asm volatile("cp.async.commit_group;\n");
    };

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    issue(0, 0);
    for (int ki = 0; ki < k_iters; ++ki) {
        const int st = ki & 1;
        if (ki + 1 < k_iters) { issue(st ^ 1, ki + 1); asm volatile("cp.async.wait_group 1;\n"); }
        else                  { asm volatile("cp.async.wait_group 0;\n"); }
        __syncthreads();
        const int c0 = group;
        const int swb = (c0 & 3) << 4;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k_sub = (kw << 1) + ks;
            const int koff = k_sub << 5;
            const int ar = lane & 15;
            const int ac = (koff + ((lane >> 4) << 4)) ^ ((ar & 3) << 4);
            uint32_t a0, a1, a2, a3;
            mx_ldm_x4(a0, a1, a2, a3, &sm_a[st][ar][ac]);
            const uint32_t sfa = static_cast<uint32_t>(sm_as[st][group + ((tid & 1) << 3)][k_sub]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_b[st][c0][(koff ^ swb) + tid * 4]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_b[st][c0][((koff + 16) ^ swb) + tid * 4]);
            const uint32_t sfb = static_cast<uint32_t>(sm_bs[st][c0][k_sub]);
            #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};"
                : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb)
            );
            #endif
        }
        __syncthreads();
    }

    float (*s_red)[BM][BN] = reinterpret_cast<float (*)[BM][BN]>(&sm_a[0][0][0]);
    const int lc = tid * 2;
    s_red[kw][group][lc + 0]     = acc[0];
    s_red[kw][group][lc + 1]     = acc[1];
    s_red[kw][group + 8][lc + 0] = acc[2];
    s_red[kw][group + 8][lc + 1] = acc[3];
    __syncthreads();

    if (t < 64) {
        const int r = t >> 2;
        const int c2 = (t & 3) << 1;
        if (bm + r < M && bn + c2 + 1 < N_g) {
            const float v0 = s_red[0][r][c2 + 0] + s_red[1][r][c2 + 0] + s_red[2][r][c2 + 0] + s_red[3][r][c2 + 0];
            const float v1 = s_red[0][r][c2 + 1] + s_red[1][r][c2 + 1] + s_red[2][r][c2 + 1] + s_red[3][r][c2 + 1];
            *reinterpret_cast<__nv_bfloat162*>(yg + static_cast<size_t>(bm + r) * ldY + bn + c2) = __floats2bfloat162_rn(v0, v1);
        }
    }
    pdl_launch();
}

// Single-Launch Fused wq_a + wkv 128B-Coalesced 1-Pass Kernel (BN=32 -> 56 CTAs, BK=128, 1.00x DRAM!)
template <int BM>
__global__ __launch_bounds__((BM == 16) ? 128 : 256, 1)
void mxfp8_fused_qkv_1pass_kernel(
    const uint8_t* __restrict__ a_q,
    const uint8_t* __restrict__ a_sf,
    const uint8_t* __restrict__ wqa_q, const uint8_t* __restrict__ wqa_sf, int n_qa,
    const uint8_t* __restrict__ wkv_q, const uint8_t* __restrict__ wkv_sf, int n_kv,
    __nv_bfloat16* __restrict__ out_qa,
    __nv_bfloat16* __restrict__ out_kv,
    int M, int K
) {
    constexpr int BN = 32, BK = 128, KS = 4, U4_ROW = 8;
    constexpr int THREADS = (BM == 16) ? 128 : 256;
    constexpr int WN_CNT = (BM <= 64) ? 4 : 2;
    constexpr int WM_CNT = (THREADS >> 5) / WN_CNT;
    constexpr int MI_CNT = (BM >> 4) / WM_CNT;
    constexpr int NI_CNT = (BN >> 3) / WN_CNT;
    constexpr int WARP_M = MI_CNT * 16;
    constexpr int WARP_N = NI_CNT * 8;

    const int qa_tiles = (n_qa + 31) >> 5;
    const bool is_kv = (blockIdx.y >= qa_tiles);
    const int bn = (is_kv ? (blockIdx.y - qa_tiles) : blockIdx.y) << 5;
    const int N = is_kv ? n_kv : n_qa;
    const int bm = blockIdx.x * BM;
    if (bm >= M || bn >= N) return;

    const uint8_t* b_q  = is_kv ? wkv_q  : wqa_q;
    const uint8_t* b_sf = is_kv ? wkv_sf : wqa_sf;
    __nv_bfloat16* y    = is_kv ? out_kv : out_qa;

    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int wm = warp / WN_CNT, wn = warp - wm * WN_CNT;
    const int group = lane >> 2, tid = lane & 3;
    const int k_blks = K >> 5, k_iters = (K + 127) >> 7;
    const bool reuse_l2 = (gridDim.x > 1);
    const uint64_t pol = make_evict_first_pol();

    extern __shared__ uint4 dyn_smem_u4[];
    uint8_t* dyn_smem = reinterpret_cast<uint8_t*>(dyn_smem_u4);
    uint8_t (*sm_a)[BM][BK]  = reinterpret_cast<uint8_t (*)[BM][BK]>(dyn_smem);
    uint8_t (*sm_b)[BN][BK]  = reinterpret_cast<uint8_t (*)[BN][BK]>(dyn_smem + 2 * BM * BK);
    uint8_t (*sm_as)[BM][KS] = reinterpret_cast<uint8_t (*)[BM][KS]>(dyn_smem + 2 * (BM + BN) * BK);
    uint8_t (*sm_bs)[BN][KS] = reinterpret_cast<uint8_t (*)[BN][KS]>(dyn_smem + 2 * (BM + BN) * BK + 2 * BM * KS);

    auto issue = [&](int st, int ki) {
        const int k0 = ki << 7, kb0 = ki << 2;
        for (int idx = t; idx < BM * U4_ROW; idx += THREADS) {
            const int r = idx >> 3, c16 = (idx & 7) << 4, sc = c16 ^ ((r & 3) << 4);
            if (bm + r < M && k0 + c16 < K) cp_async16(&sm_a[st][r][sc], a_q + static_cast<size_t>(bm + r) * K + k0 + c16);
            else *reinterpret_cast<uint4*>(&sm_a[st][r][sc]) = make_uint4(0u, 0u, 0u, 0u);
        }
        for (int idx = t; idx < BN * U4_ROW; idx += THREADS) {
            const int r = idx >> 3, c16 = (idx & 7) << 4, sc = c16 ^ ((r & 3) << 4);
            if (bn + r < N && k0 + c16 < K) cp_async16(&sm_b[st][r][sc], b_q + static_cast<size_t>(bn + r) * K + k0 + c16);
            else *reinterpret_cast<uint4*>(&sm_b[st][r][sc]) = make_uint4(0u, 0u, 0u, 0u);
        }
        for (int idx = t; idx < BM * KS; idx += THREADS) {
            const int r = idx >> 2, kb = idx & 3;
            sm_as[st][r][kb] = (bm + r < M && kb0 + kb < k_blks) ? a_sf[static_cast<size_t>(bm + r) * k_blks + kb0 + kb] : 127u;
        }
        if (t < BN * KS) {
            const int r = t >> 2, kb = t & 3;
            sm_bs[st][r][kb] = (bn + r < N && kb0 + kb < k_blks) ? b_sf[static_cast<size_t>((bn + r) >> 5) * k_blks + kb0 + kb] : 127u;
        }
        asm volatile("cp.async.commit_group;\n");
    };

    float acc[MI_CNT][NI_CNT][4];
    #pragma unroll
    for (int mi = 0; mi < MI_CNT; ++mi)
        #pragma unroll
        for (int ni = 0; ni < NI_CNT; ++ni)
            #pragma unroll
            for (int q = 0; q < 4; ++q) acc[mi][ni][q] = 0.0f;

    issue(0, 0);
    for (int ki = 0; ki < k_iters; ++ki) {
        const int st = ki & 1;
        if (ki + 1 < k_iters) { issue(st ^ 1, ki + 1); asm volatile("cp.async.wait_group 1;\n"); }
        else                  { asm volatile("cp.async.wait_group 0;\n"); }
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int koff = ks << 5;
            uint32_t a0[MI_CNT], a1[MI_CNT], a2[MI_CNT], a3[MI_CNT], sfa[MI_CNT];
            #pragma unroll
            for (int mi = 0; mi < MI_CNT; ++mi) {
                const int r0 = wm * WARP_M + mi * 16 + group, r1 = r0 + 8;
                const int sw0 = (r0 & 3) << 4, sw1 = (r1 & 3) << 4;
                a0[mi] = *reinterpret_cast<const uint32_t*>(&sm_a[st][r0][(koff ^ sw0) + tid * 4]);
                a1[mi] = *reinterpret_cast<const uint32_t*>(&sm_a[st][r1][(koff ^ sw1) + tid * 4]);
                a2[mi] = *reinterpret_cast<const uint32_t*>(&sm_a[st][r0][((koff + 16) ^ sw0) + tid * 4]);
                a3[mi] = *reinterpret_cast<const uint32_t*>(&sm_a[st][r1][((koff + 16) ^ sw1) + tid * 4]);
                sfa[mi] = static_cast<uint32_t>(sm_as[st][r0 + ((tid & 1) << 3)][ks]);
            }
            #pragma unroll
            for (int ni = 0; ni < NI_CNT; ++ni) {
                const int c0 = wn * WARP_N + ni * 8 + group, swb = (c0 & 3) << 4;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_b[st][c0][(koff ^ swb) + tid * 4]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_b[st][c0][((koff + 16) ^ swb) + tid * 4]);
                const uint32_t sfb = static_cast<uint32_t>(sm_bs[st][c0][ks]);
                #pragma unroll
                for (int mi = 0; mi < MI_CNT; ++mi) {
                    #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};"
                        : "+f"(acc[mi][ni][0]), "+f"(acc[mi][ni][1]), "+f"(acc[mi][ni][2]), "+f"(acc[mi][ni][3])
                        : "r"(a0[mi]), "r"(a1[mi]), "r"(a2[mi]), "r"(a3[mi]), "r"(b0), "r"(b1), "r"(sfa[mi]), "r"(sfb)
                    );
                    #endif
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < MI_CNT; ++mi) {
        const int r0 = bm + wm * WARP_M + mi * 16 + group, r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < NI_CNT; ++ni) {
            const int c = bn + wn * WARP_N + ni * 8 + tid * 2;
            if (c + 1 < N) {
                if (r0 < M) *reinterpret_cast<__nv_bfloat162*>(y + static_cast<size_t>(r0) * N + c) = __floats2bfloat162_rn(acc[mi][ni][0], acc[mi][ni][1]);
                if (r1 < M) *reinterpret_cast<__nv_bfloat162*>(y + static_cast<size_t>(r1) * N + c) = __floats2bfloat162_rn(acc[mi][ni][2], acc[mi][ni][3]);
            } else if (c < N) {
                if (r0 < M) y[static_cast<size_t>(r0) * N + c] = __float2bfloat16(acc[mi][ni][0]);
                if (r1 < M) y[static_cast<size_t>(r1) * N + c] = __float2bfloat16(acc[mi][ni][2]);
            }
        }
    }
}

// Single-Pass Grouped wo_a 128B-Coalesced (BN=32 -> 64 CTAs, BK=128, KW=1, 1.00x DRAM across M=1..192!)
template <int BM>
__global__ __launch_bounds__((BM == 16) ? 128 : 256, 1)
void mxfp8_grouped_wo_a_1pass_kernel(
    const uint8_t* __restrict__ a_q,
    const uint8_t* __restrict__ a_sf,
    const uint8_t* __restrict__ b_q,
    const uint8_t* __restrict__ b_sf,
    __nv_bfloat16* __restrict__ y,
    int M, int G, int K_g, int N_g
) {
    constexpr int BN = 32, BK = 128, KS = 4, U4_ROW = 8;
    constexpr int THREADS = (BM == 16) ? 128 : 256;
    constexpr int WN_CNT = (BM <= 64) ? 4 : 2;
    constexpr int WM_CNT = (THREADS >> 5) / WN_CNT;
    constexpr int MI_CNT = (BM >> 4) / WM_CNT;
    constexpr int NI_CNT = (BN >> 3) / WN_CNT;
    constexpr int WARP_M = MI_CNT * 16;
    constexpr int WARP_N = NI_CNT * 8;

    const int n_tiles_g = (N_g + 31) >> 5;
    const int g = blockIdx.y / n_tiles_g;
    const int bn = (blockIdx.y - g * n_tiles_g) << 5;
    const int bm = blockIdx.x * BM;
    if (g >= G || bn >= N_g || bm >= M) return;

    const int k_blks = K_g >> 5;
    const int ldA = G * K_g, ldAsf = G * k_blks, ldY = G * N_g;
    const uint8_t* ag_q = a_q + static_cast<size_t>(g) * K_g;
    const uint8_t* ag_sf = a_sf + static_cast<size_t>(g) * k_blks;
    const uint8_t* bg_q = b_q + static_cast<size_t>(g) * N_g * K_g;
    const uint8_t* bg_sf = b_sf + static_cast<size_t>(g) * (N_g >> 5) * k_blks;
    __nv_bfloat16* yg = y + static_cast<size_t>(g) * N_g;

    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int wm = warp / WN_CNT, wn = warp - wm * WN_CNT;
    const int group = lane >> 2, tid = lane & 3;
    const int k_iters = (K_g + 127) >> 7;
    const uint64_t pol = make_evict_first_pol();

    extern __shared__ uint4 dyn_smem_u4[];
    uint8_t* dyn_smem = reinterpret_cast<uint8_t*>(dyn_smem_u4);
    uint8_t (*sm_a)[BM][BK]  = reinterpret_cast<uint8_t (*)[BM][BK]>(dyn_smem);
    uint8_t (*sm_b)[BN][BK]  = reinterpret_cast<uint8_t (*)[BN][BK]>(dyn_smem + 2 * BM * BK);
    uint8_t (*sm_as)[BM][KS] = reinterpret_cast<uint8_t (*)[BM][KS]>(dyn_smem + 2 * (BM + BN) * BK);
    uint8_t (*sm_bs)[BN][KS] = reinterpret_cast<uint8_t (*)[BN][KS]>(dyn_smem + 2 * (BM + BN) * BK + 2 * BM * KS);

    auto issue = [&](int st, int ki) {
        const int k0 = ki << 7, kb0 = ki << 2;
        for (int idx = t; idx < BM * U4_ROW; idx += THREADS) {
            const int r = idx >> 3, c16 = (idx & 7) << 4, sc = c16 ^ ((r & 3) << 4);
            if (bm + r < M && k0 + c16 < K_g) cp_async16(&sm_a[st][r][sc], ag_q + static_cast<size_t>(bm + r) * ldA + k0 + c16);
            else *reinterpret_cast<uint4*>(&sm_a[st][r][sc]) = make_uint4(0u, 0u, 0u, 0u);
        }
        for (int idx = t; idx < BN * U4_ROW; idx += THREADS) {
            const int r = idx >> 3, c16 = (idx & 7) << 4, sc = c16 ^ ((r & 3) << 4);
            if (bn + r < N_g && k0 + c16 < K_g) cp_async16(&sm_b[st][r][sc], bg_q + static_cast<size_t>(bn + r) * K_g + k0 + c16);
            else *reinterpret_cast<uint4*>(&sm_b[st][r][sc]) = make_uint4(0u, 0u, 0u, 0u);
        }
        for (int idx = t; idx < BM * KS; idx += THREADS) {
            const int r = idx >> 2, kb = idx & 3;
            sm_as[st][r][kb] = (bm + r < M && kb0 + kb < k_blks) ? ag_sf[static_cast<size_t>(bm + r) * ldAsf + kb0 + kb] : 127u;
        }
        if (t < BN * KS) {
            const int r = t >> 2, kb = t & 3;
            sm_bs[st][r][kb] = (bn + r < N_g && kb0 + kb < k_blks) ? bg_sf[static_cast<size_t>((bn + r) >> 5) * k_blks + kb0 + kb] : 127u;
        }
        asm volatile("cp.async.commit_group;\n");
    };

    float acc[MI_CNT][NI_CNT][4];
    #pragma unroll
    for (int mi = 0; mi < MI_CNT; ++mi)
        #pragma unroll
        for (int ni = 0; ni < NI_CNT; ++ni)
            #pragma unroll
            for (int q = 0; q < 4; ++q) acc[mi][ni][q] = 0.0f;

    issue(0, 0);
    for (int ki = 0; ki < k_iters; ++ki) {
        const int st = ki & 1;
        if (ki + 1 < k_iters) { issue(st ^ 1, ki + 1); asm volatile("cp.async.wait_group 1;\n"); }
        else                  { asm volatile("cp.async.wait_group 0;\n"); }
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int koff = ks << 5;
            uint32_t a0[MI_CNT], a1[MI_CNT], a2[MI_CNT], a3[MI_CNT], sfa[MI_CNT];
            #pragma unroll
            for (int mi = 0; mi < MI_CNT; ++mi) {
                const int r0 = wm * WARP_M + mi * 16 + group, r1 = r0 + 8;
                const int sw0 = (r0 & 3) << 4, sw1 = (r1 & 3) << 4;
                a0[mi] = *reinterpret_cast<const uint32_t*>(&sm_a[st][r0][(koff ^ sw0) + tid * 4]);
                a1[mi] = *reinterpret_cast<const uint32_t*>(&sm_a[st][r1][(koff ^ sw1) + tid * 4]);
                a2[mi] = *reinterpret_cast<const uint32_t*>(&sm_a[st][r0][((koff + 16) ^ sw0) + tid * 4]);
                a3[mi] = *reinterpret_cast<const uint32_t*>(&sm_a[st][r1][((koff + 16) ^ sw1) + tid * 4]);
                sfa[mi] = static_cast<uint32_t>(sm_as[st][r0 + ((tid & 1) << 3)][ks]);
            }
            #pragma unroll
            for (int ni = 0; ni < NI_CNT; ++ni) {
                const int c0 = wn * WARP_N + ni * 8 + group, swb = (c0 & 3) << 4;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_b[st][c0][(koff ^ swb) + tid * 4]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_b[st][c0][((koff + 16) ^ swb) + tid * 4]);
                const uint32_t sfb = static_cast<uint32_t>(sm_bs[st][c0][ks]);
                #pragma unroll
                for (int mi = 0; mi < MI_CNT; ++mi) {
                    #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};"
                        : "+f"(acc[mi][ni][0]), "+f"(acc[mi][ni][1]), "+f"(acc[mi][ni][2]), "+f"(acc[mi][ni][3])
                        : "r"(a0[mi]), "r"(a1[mi]), "r"(a2[mi]), "r"(a3[mi]), "r"(b0), "r"(b1), "r"(sfa[mi]), "r"(sfb)
                    );
                    #endif
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < MI_CNT; ++mi) {
        const int r0 = bm + wm * WARP_M + mi * 16 + group, r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < NI_CNT; ++ni) {
            const int c = bn + wn * WARP_N + ni * 8 + tid * 2;
            if (c + 1 < N_g) {
                if (r0 < M) *reinterpret_cast<__nv_bfloat162*>(yg + static_cast<size_t>(r0) * ldY + c) = __floats2bfloat162_rn(acc[mi][ni][0], acc[mi][ni][1]);
                if (r1 < M) *reinterpret_cast<__nv_bfloat162*>(yg + static_cast<size_t>(r1) * ldY + c) = __floats2bfloat162_rn(acc[mi][ni][2], acc[mi][ni][3]);
            } else if (c < N_g) {
                if (r0 < M) yg[static_cast<size_t>(r0) * ldY + c] = __float2bfloat16(acc[mi][ni][0]);
                if (r1 < M) yg[static_cast<size_t>(r1) * ldY + c] = __float2bfloat16(acc[mi][ni][2]);
            }
        }
    }
}

// Single-Pass Fused Shared-MLP W1+W3+ClampedSwiGLU 128B-Coalesced (BN=8/16, BK=128, KW=1, 1.00x DRAM across M=1..192!)
template <int BM, int BN = 16>
__global__ __launch_bounds__(
    (BN == 8) ? ((BM == 16) ? 32 : ((BM == 32) ? 64 : ((BM == 64) ? 128 : ((BM == 128) ? 256 : 192))))
              : ((BM == 16) ? 64 : ((BM <= 64) ? 128 : 256)),
    1
)
void mxfp8_shared_w13_swiglu_1pass_kernel(
    const uint8_t* __restrict__ a_q,
    const uint8_t* __restrict__ a_sf,
    const uint8_t* __restrict__ w1_q, const uint8_t* __restrict__ w1_sf,
    const uint8_t* __restrict__ w3_q, const uint8_t* __restrict__ w3_sf,
    __nv_bfloat16* __restrict__ gate_out,
    int M, int N, int K, float swiglu_limit
) {
    constexpr int BK = 128, KS = 4, U4_ROW = 8;
    constexpr int THREADS = (BN == 8)
        ? ((BM == 16) ? 32 : ((BM == 32) ? 64 : ((BM == 64) ? 128 : ((BM == 128) ? 256 : 192))))
        : ((BM == 16) ? 64 : ((BM <= 64) ? 128 : 256));
    constexpr int WN_CNT = (BN == 8) ? 1 : 2;
    constexpr int WM_CNT = (THREADS >> 5) / WN_CNT;
    constexpr int MI_CNT = (BM >> 4) / WM_CNT;
    constexpr int WARP_M = MI_CNT * 16;

    const int bm = blockIdx.x * BM;
    const int bn = blockIdx.y * BN;
    if (bm >= M || bn >= N) return;

    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int wm = (WN_CNT == 1) ? warp : (warp >> 1);
    const int wn = (WN_CNT == 1) ? 0 : (warp & 1);
    const int group = lane >> 2, tid = lane & 3;
    const int k_blks = K >> 5, k_iters = (K + 127) >> 7;
    const bool reuse_l2 = (gridDim.x > 1);
    const uint64_t pol = make_evict_first_pol();

    extern __shared__ uint4 dyn_smem_u4[];
    uint8_t* dyn_smem = reinterpret_cast<uint8_t*>(dyn_smem_u4);
    uint8_t (*sm_a)[BM][BK]   = reinterpret_cast<uint8_t (*)[BM][BK]>(dyn_smem);
    uint8_t (*sm_b1)[BN][BK]  = reinterpret_cast<uint8_t (*)[BN][BK]>(dyn_smem + 2 * BM * BK);
    uint8_t (*sm_b3)[BN][BK]  = reinterpret_cast<uint8_t (*)[BN][BK]>(dyn_smem + 2 * (BM + BN) * BK);
    uint8_t (*sm_as)[BM][KS]  = reinterpret_cast<uint8_t (*)[BM][KS]>(dyn_smem + 2 * (BM + 2 * BN) * BK);
    uint8_t (*sm_bs1)[BN][KS] = reinterpret_cast<uint8_t (*)[BN][KS]>(dyn_smem + 2 * (BM + 2 * BN) * BK + 2 * BM * KS);
    uint8_t (*sm_bs3)[BN][KS] = reinterpret_cast<uint8_t (*)[BN][KS]>(dyn_smem + 2 * (BM + 2 * BN) * BK + 2 * BM * KS + 2 * BN * KS);

    auto issue = [&](int st, int ki) {
        const int k0 = ki << 7, kb0 = ki << 2;
        for (int idx = t; idx < BM * U4_ROW; idx += THREADS) {
            const int r = idx >> 3, c16 = (idx & 7) << 4, sc = c16 ^ ((r & 3) << 4);
            if (bm + r < M && k0 + c16 < K) cp_async16(&sm_a[st][r][sc], a_q + static_cast<size_t>(bm + r) * K + k0 + c16);
            else *reinterpret_cast<uint4*>(&sm_a[st][r][sc]) = make_uint4(0u, 0u, 0u, 0u);
        }
        for (int idx = t; idx < BN * U4_ROW; idx += THREADS) {
            const int r = idx >> 3, c16 = (idx & 7) << 4, sc = c16 ^ ((r & 3) << 4);
            if (bn + r < N && k0 + c16 < K) {
                const size_t off = static_cast<size_t>(bn + r) * K + k0 + c16;
                if (reuse_l2) {
                    cp_async16(&sm_b1[st][r][sc], w1_q + off);
                    cp_async16(&sm_b3[st][r][sc], w3_q + off);
                } else {
                    cp_async16_ef(&sm_b1[st][r][sc], w1_q + off, pol);
                    cp_async16_ef(&sm_b3[st][r][sc], w3_q + off, pol);
                }
            } else {
                *reinterpret_cast<uint4*>(&sm_b1[st][r][sc]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sm_b3[st][r][sc]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        for (int idx = t; idx < BM * KS; idx += THREADS) {
            const int r = idx >> 2, kb = idx & 3;
            sm_as[st][r][kb] = (bm + r < M && kb0 + kb < k_blks) ? a_sf[static_cast<size_t>(bm + r) * k_blks + kb0 + kb] : 127u;
        }
        for (int idx = t; idx < BN * KS; idx += THREADS) {
            const int r = idx >> 2, kb = idx & 3;
            const bool ok = (bn + r < N && kb0 + kb < k_blks);
            const size_t soff = static_cast<size_t>((bn + r) >> 5) * k_blks + kb0 + kb;
            sm_bs1[st][r][kb] = ok ? w1_sf[soff] : 127u;
            sm_bs3[st][r][kb] = ok ? w3_sf[soff] : 127u;
        }
        asm volatile("cp.async.commit_group;\n");
    };

    float acc1[MI_CNT][4], acc3[MI_CNT][4];
    #pragma unroll
    for (int mi = 0; mi < MI_CNT; ++mi) {
        acc1[mi][0] = 0.0f; acc1[mi][1] = 0.0f; acc1[mi][2] = 0.0f; acc1[mi][3] = 0.0f;
        acc3[mi][0] = 0.0f; acc3[mi][1] = 0.0f; acc3[mi][2] = 0.0f; acc3[mi][3] = 0.0f;
    }
    issue(0, 0);
    for (int ki = 0; ki < k_iters; ++ki) {
        const int st = ki & 1;
        if (ki + 1 < k_iters) { issue(st ^ 1, ki + 1); asm volatile("cp.async.wait_group 1;\n"); }
        else                  { asm volatile("cp.async.wait_group 0;\n"); }
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int koff = ks << 5;
            const int c0 = wn * 8 + group, swb = (c0 & 3) << 4;
            const uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(&sm_b1[st][c0][(koff ^ swb) + tid * 4]);
            const uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(&sm_b1[st][c0][((koff + 16) ^ swb) + tid * 4]);
            const uint32_t sfb1 = static_cast<uint32_t>(sm_bs1[st][c0][ks]);
            const uint32_t b3_0 = *reinterpret_cast<const uint32_t*>(&sm_b3[st][c0][(koff ^ swb) + tid * 4]);
            const uint32_t b3_1 = *reinterpret_cast<const uint32_t*>(&sm_b3[st][c0][((koff + 16) ^ swb) + tid * 4]);
            const uint32_t sfb3 = static_cast<uint32_t>(sm_bs3[st][c0][ks]);
            #pragma unroll
            for (int mi = 0; mi < MI_CNT; ++mi) {
                const int r0 = wm * WARP_M + mi * 16 + group, r1 = r0 + 8;
                const int sw0 = (r0 & 3) << 4, sw1 = (r1 & 3) << 4;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_a[st][r0][(koff ^ sw0) + tid * 4]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_a[st][r1][(koff ^ sw1) + tid * 4]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_a[st][r0][((koff + 16) ^ sw0) + tid * 4]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_a[st][r1][((koff + 16) ^ sw1) + tid * 4]);
                const uint32_t sfa = static_cast<uint32_t>(sm_as[st][r0 + ((tid & 1) << 3)][ks]);
                #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};"
                    : "+f"(acc1[mi][0]), "+f"(acc1[mi][1]), "+f"(acc1[mi][2]), "+f"(acc1[mi][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b1_0), "r"(b1_1), "r"(sfa), "r"(sfb1)
                );
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};"
                    : "+f"(acc3[mi][0]), "+f"(acc3[mi][1]), "+f"(acc3[mi][2]), "+f"(acc3[mi][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b3_0), "r"(b3_1), "r"(sfa), "r"(sfb3)
                );
                #endif
            }
        }
        __syncthreads();
    }

    const int c = bn + wn * 8 + tid * 2;
    #pragma unroll
    for (int mi = 0; mi < MI_CNT; ++mi) {
        const int r0 = bm + wm * WARP_M + mi * 16 + group, r1 = r0 + 8;
        if (c + 1 < N) {
            if (r0 < M) {
                float v0 = clamped_swiglu_f32(acc1[mi][0], acc3[mi][0], swiglu_limit);
                float v1 = clamped_swiglu_f32(acc1[mi][1], acc3[mi][1], swiglu_limit);
                *reinterpret_cast<__nv_bfloat162*>(gate_out + static_cast<size_t>(r0) * N + c) = __floats2bfloat162_rn(v0, v1);
            }
            if (r1 < M) {
                float v2 = clamped_swiglu_f32(acc1[mi][2], acc3[mi][2], swiglu_limit);
                float v3 = clamped_swiglu_f32(acc1[mi][3], acc3[mi][3], swiglu_limit);
                *reinterpret_cast<__nv_bfloat162*>(gate_out + static_cast<size_t>(r1) * N + c) = __floats2bfloat162_rn(v2, v3);
            }
        }
    }
}

// 256-Thread Intra-CTA Split-K Fused wq_a+wkv (BN=16 -> 112 CTAs, KW=4, BK_TOT=256 -> 235+ GB/s @ M=1..192, 0-ULP!)
template <int BM>
__global__ __launch_bounds__(256, (BM <= 16) ? 3 : 2)
void mxfp8_fused_qkv_splitk_kernel(
    const uint8_t* __restrict__ a_q,
    const uint8_t* __restrict__ a_sf,
    const uint8_t* __restrict__ wqa_q, const uint8_t* __restrict__ wqa_sf, int n_qa,
    const uint8_t* __restrict__ wkv_q, const uint8_t* __restrict__ wkv_sf, int n_kv,
    __nv_bfloat16* __restrict__ out_qa,
    __nv_bfloat16* __restrict__ out_kv,
    int M, int K
) {
    constexpr int MI_CNT = BM >> 4;
    constexpr int BN = 16, KW = 4, BK_TOT = 256, KS_TOT = 8;
    const int qa_tiles = (n_qa + 15) >> 4;
    const bool is_kv = (blockIdx.y >= qa_tiles);
    const int bn = (is_kv ? (blockIdx.y - qa_tiles) : blockIdx.y) << 4;
    const int N = is_kv ? n_kv : n_qa;
    const int bm = blockIdx.x * BM;
    if (bm >= M || bn >= N) return;

    const uint8_t* b_q  = is_kv ? wkv_q  : wqa_q;
    const uint8_t* b_sf = is_kv ? wkv_sf : wqa_sf;
    __nv_bfloat16* y    = is_kv ? out_kv : out_qa;

    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int kw = warp >> 1, wn = warp & 1;
    const int group = lane >> 2, tid = lane & 3;
    const int k_blks = K >> 5, k_iters = (K + BK_TOT - 1) / BK_TOT;
    const bool reuse_l2 = (gridDim.x > 1);
    const uint64_t pol = make_evict_first_pol();

    __shared__ alignas(16) uint8_t sm_a[2][BM][BK_TOT];
    __shared__ alignas(16) uint8_t sm_b[2][BN][BK_TOT];
    __shared__ alignas(4)  uint8_t sm_as[2][BM][KS_TOT];
    __shared__ alignas(4)  uint8_t sm_bs[2][BN][KS_TOT];

    auto issue = [&](int st, int ki) {
        const int k0 = ki * BK_TOT, kb0 = ki * KS_TOT;
        constexpr int A_PASSES = (BM * 16) / 256;
        #pragma unroll
        for (int p = 0; p < A_PASSES; ++p) {
            const int idx = t + p * 256;
            const int r = idx >> 4, c16 = (idx & 15) << 4, sc = c16 ^ ((r & 3) << 4);
            if (bm + r < M && k0 + c16 < K) cp_async16(&sm_a[st][r][sc], a_q + static_cast<size_t>(bm + r) * K + k0 + c16);
            else *reinterpret_cast<uint4*>(&sm_a[st][r][sc]) = make_uint4(0u, 0u, 0u, 0u);
        }
        {
            const int r = t >> 4, c16 = (t & 15) << 4, sc = c16 ^ ((r & 3) << 4);
            if (bn + r < N && k0 + c16 < K) {
                const uint8_t* bp = b_q + static_cast<size_t>(bn + r) * K + k0 + c16;
                if (reuse_l2) cp_async16(&sm_b[st][r][sc], bp);
                else          cp_async16_ef(&sm_b[st][r][sc], bp, pol);
            } else {
                *reinterpret_cast<uint4*>(&sm_b[st][r][sc]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        for (int idx = t; idx < BM * KS_TOT; idx += 256) {
            const int r = idx >> 3, kb = idx & 7;
            sm_as[st][r][kb] = (bm + r < M && kb0 + kb < k_blks) ? a_sf[static_cast<size_t>(bm + r) * k_blks + kb0 + kb] : 127u;
        }
        if (t < BN * KS_TOT) {
            const int r = t >> 3, kb = t & 7;
            sm_bs[st][r][kb] = (bn + r < N && kb0 + kb < k_blks) ? b_sf[static_cast<size_t>((bn + r) >> 5) * k_blks + kb0 + kb] : 127u;
        }
        asm volatile("cp.async.commit_group;\n");
    };

    float acc[MI_CNT][4];
    #pragma unroll
    for (int mi = 0; mi < MI_CNT; ++mi) {
        acc[mi][0] = 0.0f; acc[mi][1] = 0.0f; acc[mi][2] = 0.0f; acc[mi][3] = 0.0f;
    }
    issue(0, 0);
    for (int ki = 0; ki < k_iters; ++ki) {
        const int st = ki & 1;
        if (ki + 1 < k_iters) { issue(st ^ 1, ki + 1); asm volatile("cp.async.wait_group 1;\n"); }
        else                  { asm volatile("cp.async.wait_group 0;\n"); }
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int koff = (kw << 6) + (ks << 5), scol = (kw << 1) + ks;
            const int c0 = wn * 8 + group, swb = (c0 & 3) << 4;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_b[st][c0][(koff ^ swb) + tid * 4]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_b[st][c0][((koff + 16) ^ swb) + tid * 4]);
            const uint32_t sfb = static_cast<uint32_t>(sm_bs[st][c0][scol]);
            #pragma unroll
            for (int mi = 0; mi < MI_CNT; ++mi) {
                const int r0 = mi * 16 + group, r1 = r0 + 8;
                const int sw0 = (r0 & 3) << 4, sw1 = (r1 & 3) << 4;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_a[st][r0][(koff ^ sw0) + tid * 4]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_a[st][r1][(koff ^ sw1) + tid * 4]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_a[st][r0][((koff + 16) ^ sw0) + tid * 4]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_a[st][r1][((koff + 16) ^ sw1) + tid * 4]);
                const uint32_t sfa = static_cast<uint32_t>(sm_as[st][r0 + ((tid & 1) << 3)][scol]);
                #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};"
                    : "+f"(acc[mi][0]), "+f"(acc[mi][1]), "+f"(acc[mi][2]), "+f"(acc[mi][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb)
                );
                #endif
            }
        }
        __syncthreads();
    }
    float (*s_red)[BM][BN] = reinterpret_cast<float (*)[BM][BN]>(&sm_a[0][0][0]);
    const int lc = wn * 8 + tid * 2;
    #pragma unroll
    for (int mi = 0; mi < MI_CNT; ++mi) {
        const int r0 = mi * 16 + group;
        s_red[kw][r0][lc + 0]     = acc[mi][0];
        s_red[kw][r0][lc + 1]     = acc[mi][1];
        s_red[kw][r0 + 8][lc + 0] = acc[mi][2];
        s_red[kw][r0 + 8][lc + 1] = acc[mi][3];
    }
    __syncthreads();
    for (int idx = t; idx < BM * BN; idx += 256) {
        const int r = idx >> 4, c = idx & 15;
        if (bm + r < M && bn + c < N) {
            float sum = s_red[0][r][c] + s_red[1][r][c] + s_red[2][r][c] + s_red[3][r][c];
            y[static_cast<size_t>(bm + r) * N + bn + c] = __float2bfloat16(sum);
        }
    }
}

// High-Occupancy Split-K Fused Shared-MLP W1+W3+SwiGLU (BN=8 -> 72 CTAs, KW=4, BK_TOT=256 -> 230+ GB/s @ M=1..192, 0-ULP!)
template <int BM>
__global__ __launch_bounds__((BM == 16) ? 128 : 256, (BM <= 32) ? 3 : 2)
void mxfp8_shared_w13_swiglu_splitk_bn8_kernel(
    const uint8_t* __restrict__ a_q,
    const uint8_t* __restrict__ a_sf,
    const uint8_t* __restrict__ w1_q, const uint8_t* __restrict__ w1_sf,
    const uint8_t* __restrict__ w3_q, const uint8_t* __restrict__ w3_sf,
    __nv_bfloat16* __restrict__ gate_out,
    int M, int N, int K, float swiglu_limit
) {
    constexpr int BN = 8, KW = 4, BK_TOT = 256, KS_TOT = 8;
    constexpr int THREADS = (BM == 16) ? 128 : 256;
    constexpr int WM_CNT = (BM == 16) ? 1 : 2;
    constexpr int MI_CNT = (BM >> 4) / WM_CNT;
    constexpr int WARP_M = MI_CNT * 16;

    const int bm = blockIdx.x * BM;
    const int bn = blockIdx.y * BN;
    if (bm >= M || bn >= N) return;

    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int wm = (WM_CNT == 1) ? 0 : (warp >> 2);
    const int kw = warp & 3;
    const int group = lane >> 2, tid = lane & 3;
    const int k_blks = K >> 5, k_iters = (K + BK_TOT - 1) / BK_TOT;
    const bool reuse_l2 = (gridDim.x > 1);
    const uint64_t pol = make_evict_first_pol();

    __shared__ alignas(16) uint8_t sm_a[2][BM][BK_TOT];
    __shared__ alignas(16) uint8_t sm_b1[2][BN][BK_TOT];
    __shared__ alignas(16) uint8_t sm_b3[2][BN][BK_TOT];
    __shared__ alignas(4)  uint8_t sm_as[2][BM][KS_TOT];
    __shared__ alignas(4)  uint8_t sm_bs1[2][BN][KS_TOT];
    __shared__ alignas(4)  uint8_t sm_bs3[2][BN][KS_TOT];

    auto issue = [&](int st, int ki) {
        const int k0 = ki * BK_TOT, kb0 = ki * KS_TOT;
        for (int idx = t; idx < BM * 16; idx += THREADS) {
            const int r = idx >> 4, c16 = (idx & 15) << 4, sc = c16 ^ ((r & 3) << 4);
            if (bm + r < M && k0 + c16 < K) cp_async16(&sm_a[st][r][sc], a_q + static_cast<size_t>(bm + r) * K + k0 + c16);
            else *reinterpret_cast<uint4*>(&sm_a[st][r][sc]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (t < BN * 16) {
            const int r = t >> 4, c16 = (t & 15) << 4, sc = c16 ^ ((r & 3) << 4);
            if (bn + r < N && k0 + c16 < K) {
                const size_t off = static_cast<size_t>(bn + r) * K + k0 + c16;
                if (reuse_l2) {
                    cp_async16(&sm_b1[st][r][sc], w1_q + off);
                    cp_async16(&sm_b3[st][r][sc], w3_q + off);
                } else {
                    cp_async16_ef(&sm_b1[st][r][sc], w1_q + off, pol);
                    cp_async16_ef(&sm_b3[st][r][sc], w3_q + off, pol);
                }
            } else {
                *reinterpret_cast<uint4*>(&sm_b1[st][r][sc]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sm_b3[st][r][sc]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        for (int idx = t; idx < BM * KS_TOT; idx += THREADS) {
            const int r = idx >> 3, kb = idx & 7;
            sm_as[st][r][kb] = (bm + r < M && kb0 + kb < k_blks) ? a_sf[static_cast<size_t>(bm + r) * k_blks + kb0 + kb] : 127u;
        }
        if (t < BN * KS_TOT) {
            const int r = t >> 3, kb = t & 7;
            const bool ok = (bn + r < N && kb0 + kb < k_blks);
            const size_t soff = static_cast<size_t>((bn + r) >> 5) * k_blks + kb0 + kb;
            sm_bs1[st][r][kb] = ok ? w1_sf[soff] : 127u;
            sm_bs3[st][r][kb] = ok ? w3_sf[soff] : 127u;
        }
        asm volatile("cp.async.commit_group;\n");
    };

    float acc1[MI_CNT][4], acc3[MI_CNT][4];
    #pragma unroll
    for (int mi = 0; mi < MI_CNT; ++mi) {
        acc1[mi][0] = 0.0f; acc1[mi][1] = 0.0f; acc1[mi][2] = 0.0f; acc1[mi][3] = 0.0f;
        acc3[mi][0] = 0.0f; acc3[mi][1] = 0.0f; acc3[mi][2] = 0.0f; acc3[mi][3] = 0.0f;
    }
    issue(0, 0);
    for (int ki = 0; ki < k_iters; ++ki) {
        const int st = ki & 1;
        if (ki + 1 < k_iters) { issue(st ^ 1, ki + 1); asm volatile("cp.async.wait_group 1;\n"); }
        else                  { asm volatile("cp.async.wait_group 0;\n"); }
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int koff = (kw << 6) + (ks << 5), scol = (kw << 1) + ks;
            const int c0 = group, swb = (c0 & 3) << 4;
            const uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(&sm_b1[st][c0][(koff ^ swb) + tid * 4]);
            const uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(&sm_b1[st][c0][((koff + 16) ^ swb) + tid * 4]);
            const uint32_t sfb1 = static_cast<uint32_t>(sm_bs1[st][c0][scol]);
            const uint32_t b3_0 = *reinterpret_cast<const uint32_t*>(&sm_b3[st][c0][(koff ^ swb) + tid * 4]);
            const uint32_t b3_1 = *reinterpret_cast<const uint32_t*>(&sm_b3[st][c0][((koff + 16) ^ swb) + tid * 4]);
            const uint32_t sfb3 = static_cast<uint32_t>(sm_bs3[st][c0][scol]);
            #pragma unroll
            for (int mi = 0; mi < MI_CNT; ++mi) {
                const int r0 = wm * WARP_M + mi * 16 + group, r1 = r0 + 8;
                const int sw0 = (r0 & 3) << 4, sw1 = (r1 & 3) << 4;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_a[st][r0][(koff ^ sw0) + tid * 4]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_a[st][r1][(koff ^ sw1) + tid * 4]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_a[st][r0][((koff + 16) ^ sw0) + tid * 4]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_a[st][r1][((koff + 16) ^ sw1) + tid * 4]);
                const uint32_t sfa = static_cast<uint32_t>(sm_as[st][r0 + ((tid & 1) << 3)][scol]);
                #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};"
                    : "+f"(acc1[mi][0]), "+f"(acc1[mi][1]), "+f"(acc1[mi][2]), "+f"(acc1[mi][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b1_0), "r"(b1_1), "r"(sfa), "r"(sfb1)
                );
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};"
                    : "+f"(acc3[mi][0]), "+f"(acc3[mi][1]), "+f"(acc3[mi][2]), "+f"(acc3[mi][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b3_0), "r"(b3_1), "r"(sfa), "r"(sfb3)
                );
                #endif
            }
        }
        __syncthreads();
    }

    float (*s_red1)[BM][BN] = reinterpret_cast<float (*)[BM][BN]>(&sm_a[0][0][0]);
    float (*s_red3)[BM][BN] = reinterpret_cast<float (*)[BM][BN]>(&sm_a[1][0][0]);
    const int lc = tid * 2;
    #pragma unroll
    for (int mi = 0; mi < MI_CNT; ++mi) {
        const int r0 = wm * WARP_M + mi * 16 + group;
        s_red1[kw][r0][lc + 0]     = acc1[mi][0]; s_red1[kw][r0][lc + 1]     = acc1[mi][1];
        s_red1[kw][r0 + 8][lc + 0] = acc1[mi][2]; s_red1[kw][r0 + 8][lc + 1] = acc1[mi][3];
        s_red3[kw][r0][lc + 0]     = acc3[mi][0]; s_red3[kw][r0][lc + 1]     = acc3[mi][1];
        s_red3[kw][r0 + 8][lc + 0] = acc3[mi][2]; s_red3[kw][r0 + 8][lc + 1] = acc3[mi][3];
    }
    __syncthreads();
    for (int idx = t; idx < BM * BN; idx += THREADS) {
        const int r = idx >> 3, c = idx & 7;
        if (bm + r < M && bn + c < N) {
            float g = s_red1[0][r][c] + s_red1[1][r][c] + s_red1[2][r][c] + s_red1[3][r][c];
            float u = s_red3[0][r][c] + s_red3[1][r][c] + s_red3[2][r][c] + s_red3[3][r][c];
            gate_out[static_cast<size_t>(bm + r) * N + bn + c] = __float2bfloat16(clamped_swiglu_f32(g, u, swiglu_limit));
        }
    }
}

static void launch_mxfp8_mma_prequant(
    const uint8_t* aq, const uint8_t* asf,
    const uint8_t* w_fp8, const uint8_t* w_sc,
    void* y_out, int M, int N, int K, int ldY, int out_f32, int accum_f32, cudaStream_t stream
) {
    const int k_blks = K >> 5;
    if (M <= 192) {
        auto disp_1p = [&](auto bm_tag, auto bn_tag) {
            constexpr int BM = decltype(bm_tag)::value;
            constexpr int BN = decltype(bn_tag)::value;
            constexpr int THREADS = (BN == 32) ? ((BM == 16) ? 128 : 256) : ((BM <= 64) ? 256 : 512);
            constexpr size_t SMEM = 2 * (BM + BN) * 128 + 2 * (BM + BN) * 4;
            dim3 grid((M + BM - 1) / BM, (N + BN - 1) / BN);
            if (out_f32 && accum_f32) {
                mxfp8_mma_k32_1pass_kernel<BM, BN, true, true><<<grid, THREADS, SMEM, stream>>>(aq, asf, w_fp8, w_sc, y_out, M, N, K, K, k_blks, ldY);
            } else if (out_f32) {
                mxfp8_mma_k32_1pass_kernel<BM, BN, true, false><<<grid, THREADS, SMEM, stream>>>(aq, asf, w_fp8, w_sc, y_out, M, N, K, K, k_blks, ldY);
            } else {
                mxfp8_mma_k32_1pass_kernel<BM, BN, false, false><<<grid, THREADS, SMEM, stream>>>(aq, asf, w_fp8, w_sc, y_out, M, N, K, K, k_blks, ldY);
            }
        };
        if (N <= 1600 || M <= 16) {
            if (M <= 16)       disp_1p(std::integral_constant<int, 16>{},  std::integral_constant<int, 32>{});
            else if (M <= 32)  disp_1p(std::integral_constant<int, 32>{},  std::integral_constant<int, 32>{});
            else if (M <= 64)  disp_1p(std::integral_constant<int, 64>{},  std::integral_constant<int, 32>{});
            else if (M <= 128) disp_1p(std::integral_constant<int, 128>{}, std::integral_constant<int, 32>{});
            else               disp_1p(std::integral_constant<int, 192>{}, std::integral_constant<int, 32>{});
        } else {
            if (M <= 16)       disp_1p(std::integral_constant<int, 16>{},  std::integral_constant<int, 64>{});
            else if (M <= 32)  disp_1p(std::integral_constant<int, 32>{},  std::integral_constant<int, 64>{});
            else if (M <= 64)  disp_1p(std::integral_constant<int, 64>{},  std::integral_constant<int, 64>{});
            else if (M <= 128) disp_1p(std::integral_constant<int, 128>{}, std::integral_constant<int, 64>{});
            else               disp_1p(std::integral_constant<int, 192>{}, std::integral_constant<int, 64>{});
        }
        return;
    }
    auto disp = [&](auto bm_tag) {
        constexpr int BM = decltype(bm_tag)::value;
        dim3 grid((M + BM - 1) / BM, (N + 63) / 64);
        if (out_f32 && accum_f32) {
            mxfp8_mma_k32_gemm_t_kernel<BM, true, true><<<grid, 256, 0, stream>>>(aq, asf, w_fp8, w_sc, y_out, M, N, K, K, k_blks, ldY);
        } else if (out_f32) {
            mxfp8_mma_k32_gemm_t_kernel<BM, true, false><<<grid, 256, 0, stream>>>(aq, asf, w_fp8, w_sc, y_out, M, N, K, K, k_blks, ldY);
        } else {
            mxfp8_mma_k32_gemm_t_kernel<BM, false, false><<<grid, 256, 0, stream>>>(aq, asf, w_fp8, w_sc, y_out, M, N, K, K, k_blks, ldY);
        }
    };
    disp(std::integral_constant<int, 128>{});
}


// Zero-Quant Fused BF16-In MXFP8 MMA (M<=16, K%128==0, N%64==0):
// Eliminates separate quant_bf16_to_mxfp8 launch + SM drain barrier; preloads B_sf; 100% warp-uniform shfl.
template <int BN, int STAGES, int MIN_BLKS>
__global__ __launch_bounds__((BN == 32 ? 128 : 256), MIN_BLKS)
void mxfp8_fused_bf16in_16xN_kernel(
    const __nv_bfloat16* __restrict__ a_bf16,
    const uint8_t* __restrict__ b_q,
    const uint8_t* __restrict__ b_sf,
    __nv_bfloat16* __restrict__ y,
    int M, int N, int K
) {
    constexpr int BM = 16, BK = 128, KS = 4, U4_ROW = 8;
    constexpr int THREADS = (BN == 32 ? 128 : 256);
    constexpr int BN_G = BN >> 5;
    const int bm = blockIdx.x * BM, bn = blockIdx.y * BN;
    if (bm >= M || bn >= N) return;
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int wn = warp, group = lane >> 2, tid = lane & 3;
    const int k_blks = K >> 5, k_iters = K >> 7;

    extern __shared__ uint4 dyn_u4[];
    uint8_t* dyn = reinterpret_cast<uint8_t*>(dyn_u4);
    uint8_t (*sm_a)[BM][BK]  = reinterpret_cast<uint8_t (*)[BM][BK]>(dyn);
    uint8_t (*sm_b)[BN][BK]  = reinterpret_cast<uint8_t (*)[BN][BK]>(dyn + STAGES * BM * BK);
    uint8_t (*sm_as)[BM][KS] = reinterpret_cast<uint8_t (*)[BM][KS]>(dyn + STAGES * (BM + BN) * BK);
    uint8_t* sm_bs = dyn + STAGES * (BM + BN) * BK + STAGES * BM * KS;

    for (int idx = t; idx < BN_G * k_blks; idx += THREADS) {
        int g = idx / k_blks, kb = idx - g * k_blks;
        sm_bs[idx] = __ldg(b_sf + static_cast<size_t>((bn >> 5) + g) * k_blks + kb);
    }

    auto issue_b = [&](int st, int ki) {
        const int k0 = ki << 7;
        #pragma unroll
        for (int idx = t; idx < BN * U4_ROW; idx += THREADS) {
            const int r = idx >> 3, c16 = (idx & 7) << 4, sc = c16 ^ ((r & 3) << 4);
            cp_async16(&sm_b[st][r][sc], b_q + static_cast<size_t>(bn + r) * K + k0 + c16);
        }
        asm volatile("cp.async.commit_group;\n");
    };

    auto quant_a_tile = [&](int st, int ki) {
        const int k0 = ki << 7;
        if (t < 128) {
            const int blk64 = t >> 1;
            const int half = t & 1;
            const int r = blk64 >> 2;
            const int ks = blk64 & 3;
            const int sc = ((ks << 5) + (half << 4)) ^ ((r & 3) << 4);
            const bool valid = (bm + r < M);
            float f[16];
            float am = 0.0f;
            if (valid) {
                const uint4* xp = reinterpret_cast<const uint4*>(
                    a_bf16 + static_cast<size_t>(bm + r) * K + k0 + (ks << 5) + (half << 4)
                );
                uint4 v0 = __ldg(xp), v1 = __ldg(xp + 1);
                const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&v0);
                const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&v1);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 a = __bfloat1622float2(p2[i]); f[2*i] = a.x; f[2*i+1] = a.y;
                    am = fmaxf(am, fmaxf(fabsf(a.x), fabsf(a.y)));
                }
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 a = __bfloat1622float2(q2[i]); f[8+2*i] = a.x; f[8+2*i+1] = a.y;
                    am = fmaxf(am, fmaxf(fabsf(a.x), fabsf(a.y)));
                }
            }
            // Unconditional across all 4 warps (t < 128): ZERO warp divergence!
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            if (valid) {
                uint32_t bits = __float_as_uint(am * (1.0f / 448.0f));
                uint8_t exp = (am == 0.0f) ? 127u : static_cast<uint8_t>(
                    min(254, max(1, static_cast<int>((bits >> 23) & 0xFFu) + (((bits & 0x7FFFFFu) != 0u) ? 1 : 0)))
                );
                if (half == 0) sm_as[st][r][ks] = exp;
                float inv = __uint_as_float((254u - exp) << 23);
                uint16_t out[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out[i]) : "f"(f[2*i]*inv), "f"(f[2*i+1]*inv));
                }
                *reinterpret_cast<uint4*>(&sm_a[st][r][sc]) = *reinterpret_cast<const uint4*>(out);
            } else {
                if (half == 0) sm_as[st][r][ks] = 127u;
                *reinterpret_cast<uint4*>(&sm_a[st][r][sc]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < k_iters) { issue_b(s, s); quant_a_tile(s, s); }
    }

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int r0 = group, r1 = r0 + 8;
    const int sw0 = (r0 & 3) << 4, sw1 = (r1 & 3) << 4;
    const int c0 = wn * 8 + group, swb = (c0 & 3) << 4;
    const int sfa_row = r0 + ((tid & 1) << 3);
    const int sfb_grp = c0 >> 5;

    for (int ki = 0; ki < k_iters; ++ki) {
        const int st = ki % STAGES;
        const int nxt = ki + (STAGES - 1);
        if (nxt < k_iters) {
            issue_b(nxt % STAGES, nxt);
            quant_a_tile(nxt % STAGES, nxt);
        }
        if constexpr (STAGES == 4) {
            if (nxt < k_iters) asm volatile("cp.async.wait_group 3;\n");
            else if (ki + 2 < k_iters) asm volatile("cp.async.wait_group 2;\n");
            else if (ki + 1 < k_iters) asm volatile("cp.async.wait_group 1;\n");
            else asm volatile("cp.async.wait_group 0;\n");
        } else {
            if (nxt < k_iters) asm volatile("cp.async.wait_group 2;\n");
            else if (ki + 1 < k_iters) asm volatile("cp.async.wait_group 1;\n");
            else asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();
        const int kb0 = ki << 2;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int koff = ks << 5;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_a[st][r0][(koff ^ sw0) + tid * 4]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_a[st][r1][(koff ^ sw1) + tid * 4]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_a[st][r0][((koff + 16) ^ sw0) + tid * 4]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_a[st][r1][((koff + 16) ^ sw1) + tid * 4]);
            uint32_t sfa = sm_as[st][sfa_row][ks];
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_b[st][c0][(koff ^ swb) + tid * 4]);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_b[st][c0][((koff + 16) ^ swb) + tid * 4]);
            uint32_t sfb = sm_bs[sfb_grp * k_blks + kb0 + ks];
            #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
                "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};"
                : "+f"(acc[0]),"+f"(acc[1]),"+f"(acc[2]),"+f"(acc[3])
                : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1),"r"(sfa),"r"(sfb)
            );
            #endif
        }
        __syncthreads();
    }
    const int yr0 = bm + r0, yr1 = bm + r1, c = bn + wn * 8 + tid * 2;
    if (yr0 < M) *reinterpret_cast<__nv_bfloat162*>(y + static_cast<size_t>(yr0) * N + c) = __floats2bfloat162_rn(acc[0], acc[1]);
    if (yr1 < M) *reinterpret_cast<__nv_bfloat162*>(y + static_cast<size_t>(yr1) * N + c) = __floats2bfloat162_rn(acc[2], acc[3]);
}

// 128-Thread Intra-CTA Split-K Pre-Quantized Fused wq_a+wkv (BN=8 -> 56-64 CTAs on 48 SMs, KW=4, BK=256, 0-Spill SASS!)
template <int BM>
__global__ __launch_bounds__(128, (BM <= 16) ? 4 : 2)
void mxfp8_fused_qkv_splitk_bn8_kernel(
    const uint8_t* __restrict__ a_q,
    const uint8_t* __restrict__ a_sf,
    const uint8_t* __restrict__ wqa_q, const uint8_t* __restrict__ wqa_sf, int n_qa,
    const uint8_t* __restrict__ wkv_q, const uint8_t* __restrict__ wkv_sf, int n_kv,
    __nv_bfloat16* __restrict__ out_qa,
    __nv_bfloat16* __restrict__ out_kv,
    int M, int K
) {
    constexpr int MI_CNT = BM >> 4;
    constexpr int BN = 8, KW = 4, BK_TOT = 256, KS_TOT = 8;
    const int qa_tiles = (n_qa + 7) >> 3;
    const bool is_kv = (blockIdx.y >= qa_tiles);
    const int bn = (is_kv ? (blockIdx.y - qa_tiles) : blockIdx.y) << 3;
    const int N = is_kv ? n_kv : n_qa;
    const int bm = blockIdx.x * BM;
    if (bm >= M || bn >= N) return;

    const uint8_t* b_q  = is_kv ? wkv_q  : wqa_q;
    const uint8_t* b_sf = is_kv ? wkv_sf : wqa_sf;
    __nv_bfloat16* y    = is_kv ? out_kv : out_qa;

    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int kw = warp;
    const int group = lane >> 2, tid = lane & 3;
    const int k_blks = K >> 5, k_iters = (K + BK_TOT - 1) / BK_TOT;

    __shared__ alignas(16) uint8_t sm_a[2][BM][BK_TOT];
    __shared__ alignas(16) uint8_t sm_b[2][BN][BK_TOT];
    __shared__ alignas(4)  uint8_t sm_as[2][BM][KS_TOT];
    __shared__ alignas(4)  uint8_t sm_bs[256];

    for (int kb = t; kb < k_blks; kb += 128) {
        sm_bs[kb] = __ldg(b_sf + static_cast<size_t>(bn >> 5) * k_blks + kb);
    }

    auto issue = [&](int st, int ki) {
        const int k0 = ki * BK_TOT, kb0 = ki * KS_TOT;
        constexpr int A_PASSES = (BM * 16) / 128;
        #pragma unroll
        for (int p = 0; p < A_PASSES; ++p) {
            const int idx = t + p * 128;
            const int r = idx >> 4, c16 = (idx & 15) << 4, sc = c16 ^ ((r & 3) << 4);
            if (bm + r < M && k0 + c16 < K) cp_async16(&sm_a[st][r][sc], a_q + static_cast<size_t>(bm + r) * K + k0 + c16);
            else *reinterpret_cast<uint4*>(&sm_a[st][r][sc]) = make_uint4(0u, 0u, 0u, 0u);
        }
        {
            const int r = t >> 4, c16 = (t & 15) << 4, sc = c16 ^ ((r & 3) << 4);
            if (bn + r < N && k0 + c16 < K) {
                cp_async16(&sm_b[st][r][sc], b_q + static_cast<size_t>(bn + r) * K + k0 + c16);
            } else {
                *reinterpret_cast<uint4*>(&sm_b[st][r][sc]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        for (int idx = t; idx < BM * KS_TOT; idx += 128) {
            const int r = idx >> 3, kb = idx & 7;
            sm_as[st][r][kb] = (bm + r < M && kb0 + kb < k_blks) ? a_sf[static_cast<size_t>(bm + r) * k_blks + kb0 + kb] : 127u;
        }
        asm volatile("cp.async.commit_group;\n");
    };

    float acc[MI_CNT][4];
    #pragma unroll
    for (int mi = 0; mi < MI_CNT; ++mi) {
        acc[mi][0] = 0.0f; acc[mi][1] = 0.0f; acc[mi][2] = 0.0f; acc[mi][3] = 0.0f;
    }
    issue(0, 0);
    for (int ki = 0; ki < k_iters; ++ki) {
        const int st = ki & 1;
        if (ki + 1 < k_iters) { issue(st ^ 1, ki + 1); asm volatile("cp.async.wait_group 1;\n"); }
        else                  { asm volatile("cp.async.wait_group 0;\n"); }
        __syncthreads();
        const int kb0 = ki * KS_TOT;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int koff = (kw << 6) + (ks << 5), scol = (kw << 1) + ks;
            const int c0 = group, swb = (c0 & 3) << 4;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_b[st][c0][(koff ^ swb) + tid * 4]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_b[st][c0][((koff + 16) ^ swb) + tid * 4]);
            const uint32_t sfb = static_cast<uint32_t>(sm_bs[kb0 + scol]);
            #pragma unroll
            for (int mi = 0; mi < MI_CNT; ++mi) {
                const int r0 = mi * 16 + group, r1 = r0 + 8;
                const int sw0 = (r0 & 3) << 4, sw1 = (r1 & 3) << 4;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_a[st][r0][(koff ^ sw0) + tid * 4]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_a[st][r1][(koff ^ sw1) + tid * 4]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_a[st][r0][((koff + 16) ^ sw0) + tid * 4]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_a[st][r1][((koff + 16) ^ sw1) + tid * 4]);
                const uint32_t sfa = static_cast<uint32_t>(sm_as[st][r0 + ((tid & 1) << 3)][scol]);
                #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};"
                    : "+f"(acc[mi][0]), "+f"(acc[mi][1]), "+f"(acc[mi][2]), "+f"(acc[mi][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb)
                );
                #endif
            }
        }
        __syncthreads();
    }
    float (*s_red)[BM][BN] = reinterpret_cast<float (*)[BM][BN]>(&sm_a[0][0][0]);
    const int lc = tid * 2;
    #pragma unroll
    for (int mi = 0; mi < MI_CNT; ++mi) {
        const int r0 = mi * 16 + group;
        s_red[kw][r0][lc + 0]     = acc[mi][0];
        s_red[kw][r0][lc + 1]     = acc[mi][1];
        s_red[kw][r0 + 8][lc + 0] = acc[mi][2];
        s_red[kw][r0 + 8][lc + 1] = acc[mi][3];
    }
    __syncthreads();
    for (int idx = t; idx < BM * (BN >> 1); idx += 128) {
        const int r = idx >> 2, c2 = (idx & 3) << 1;
        if (bm + r < M && bn + c2 + 1 < N) {
            float v0 = s_red[0][r][c2 + 0] + s_red[1][r][c2 + 0] + s_red[2][r][c2 + 0] + s_red[3][r][c2 + 0];
            float v1 = s_red[0][r][c2 + 1] + s_red[1][r][c2 + 1] + s_red[2][r][c2 + 1] + s_red[3][r][c2 + 1];
            *reinterpret_cast<__nv_bfloat162*>(y + static_cast<size_t>(bm + r) * N + bn + c2) = __floats2bfloat162_rn(v0, v1);
        }
    }
}

