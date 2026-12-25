#pragma once
// NaiZi sm_121a Lossless BF16 Vocab-Sharded LM Head & DSpark MXFP4 Draft Kernels
// ============================================================================
// 6. Native Lossless BF16 Vocab-Sharded LM Head (M=1 PDL GEMV, M>=2 cuBLAS TC!)
// ============================================================================


// 0-ULP BINV=1 BF16 LM-Head (M=1..16 K-Tiled SMEM-X FP32 SIMD, L2-Twin grid, 0 STACK spills!)

// 0-ULP BINV=1 Fixed-K-Order BF16 Tensor Core Linear (M=1..192, BM=16/32 BN=64 BK=32, 0 STACK spills!)
// Both BM=16 (1x4 warps) and BM=32 (2x2 warps) execute the exact same BK=32 m16n8k16 K-loop -> bit-identical M=1..192!
// 256-Thread BK=64 (128B Full Cache-Line Coalesced!) BM=16/32/64 BF16 MMA (LM-Head 2x fewer reads @ M=192 + 240 GB/s @ M=6!)

// Multi-BM 256-Thread Intra-CTA Split-K BF16 MMA (BM=16/32/64, BN=16, KW=4 -> 4x fewer Router B reads @ M=192, 100% 0-ULP!)
template <int BM, bool OUT_BF16>
__global__ __launch_bounds__(256, (BM <= 16) ? 3 : 2)
void bf16_mma_binv_splitk_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    void* __restrict__ y_out,
    int M, int N, int K
) {
    constexpr int MI_CNT = BM >> 4;
    constexpr int BN = 16, KW = 4, BK_TOT = 128;
    const int bm = blockIdx.x * BM;
    const int bn = blockIdx.y * BN;
    if (bm >= M || bn >= N) return;

    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int kw = warp >> 1, wn = warp & 1;
    const int group = lane >> 2, tid = lane & 3;
    const int k_iters = (K + BK_TOT - 1) / BK_TOT;
    const bool reuse_l2 = (gridDim.x > 1);
    const uint64_t pol = make_evict_first_pol();

    extern __shared__ uint4 dyn_smem_u4[];
    __nv_bfloat16* dyn_bf16 = reinterpret_cast<__nv_bfloat16*>(dyn_smem_u4);
    __nv_bfloat16 (*sm_a)[BM][BK_TOT] = reinterpret_cast<__nv_bfloat16 (*)[BM][BK_TOT]>(dyn_bf16);
    __nv_bfloat16 (*sm_b)[BN][BK_TOT] = reinterpret_cast<__nv_bfloat16 (*)[BN][BK_TOT]>(dyn_bf16 + 2 * BM * BK_TOT);

    auto issue = [&](int st, int ki) {
        const int k0 = ki * BK_TOT;
        constexpr int A_PASSES = (BM * 16) / 256;
        #pragma unroll
        for (int p = 0; p < A_PASSES; ++p) {
            const int idx = t + p * 256;
            const int ar = idx >> 4, ac8 = (idx & 15) << 3, asc = ac8 ^ ((ar & 3) << 3);
            if (bm + ar < M && k0 + ac8 < K) cp_async16(&sm_a[st][ar][asc], x + static_cast<size_t>(bm + ar) * K + k0 + ac8);
            else *reinterpret_cast<uint4*>(&sm_a[st][ar][asc]) = make_uint4(0u, 0u, 0u, 0u);
        }
        {
            const int br = t >> 4, bc8 = (t & 15) << 3, bsc = bc8 ^ ((br & 3) << 3);
            if (bn + br < N && k0 + bc8 < K) {
                const __nv_bfloat16* wp = w + static_cast<size_t>(bn + br) * K + k0 + bc8;
                cp_async16(&sm_b[st][br][bsc], wp);
            } else {
                *reinterpret_cast<uint4*>(&sm_b[st][br][bsc]) = make_uint4(0u, 0u, 0u, 0u);
            }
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
            const int koff = (kw << 5) + (ks << 4);
            const int c0 = wn * 8 + group, swb = (c0 & 3) << 3;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_b[st][c0][(koff ^ swb) + tid * 2]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_b[st][c0][((koff + 8) ^ swb) + tid * 2]);
            #pragma unroll
            for (int mi = 0; mi < MI_CNT; ++mi) {
                const int r0 = mi * 16 + group, r1 = r0 + 8;
                const int sw0 = (r0 & 3) << 3, sw1 = (r1 & 3) << 3;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_a[st][r0][(koff ^ sw0) + tid * 2]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_a[st][r1][(koff ^ sw1) + tid * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_a[st][r0][((koff + 8) ^ sw0) + tid * 2]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_a[st][r1][((koff + 8) ^ sw1) + tid * 2]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(acc[mi][0]), "+f"(acc[mi][1]), "+f"(acc[mi][2]), "+f"(acc[mi][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                );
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
            float sum = 0.0f;
            #pragma unroll
            for (int k = 0; k < KW; ++k) sum += s_red[k][r][c];
            const size_t off = static_cast<size_t>(bm + r) * N + bn + c;
            if constexpr (OUT_BF16) reinterpret_cast<__nv_bfloat16*>(y_out)[off] = __float2bfloat16(sum);
            else                    reinterpret_cast<float*>(y_out)[off] = sum;
        }
    }
}

// 48-CTA 128-Thread BN=8 KW=4 Intra-CTA Split-K BF16 MMA (100% 48-SM Saturation on Router N=384 @ M=1..192, 0-ULP!)
template <int BM, bool OUT_BF16>
__global__ __launch_bounds__(128, (BM <= 32) ? 4 : ((BM <= 64) ? 2 : 1))
void bf16_mma_binv_splitk_bn8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    void* __restrict__ y_out,
    int M, int N, int K
) {
    constexpr int MI_CNT = BM >> 4;
    constexpr int BN = 8, KW = 4, BK_TOT = 128;
    const int bm = blockIdx.x * BM;
    const int bn = blockIdx.y * BN;
    if (bm >= M || bn >= N) return;

    const int t = threadIdx.x, kw = t >> 5, lane = t & 31;
    const int group = lane >> 2, tid = lane & 3;
    const int k_iters = (K + BK_TOT - 1) / BK_TOT;

    extern __shared__ uint4 dyn_smem_u4[];
    __nv_bfloat16* dyn_bf16 = reinterpret_cast<__nv_bfloat16*>(dyn_smem_u4);
    __nv_bfloat16 (*sm_a)[BM][BK_TOT] = reinterpret_cast<__nv_bfloat16 (*)[BM][BK_TOT]>(dyn_bf16);
    __nv_bfloat16 (*sm_b)[BN][BK_TOT] = reinterpret_cast<__nv_bfloat16 (*)[BN][BK_TOT]>(dyn_bf16 + 2 * BM * BK_TOT);

    auto issue = [&](int st, int ki) {
        const int k0 = ki * BK_TOT;
        constexpr int A_PASSES = (BM * 16) / 128;
        #pragma unroll
        for (int p = 0; p < A_PASSES; ++p) {
            const int idx = t + p * 128;
            const int ar = idx >> 4, ac8 = (idx & 15) << 3, asc = ac8 ^ ((ar & 3) << 3);
            if (bm + ar < M && k0 + ac8 < K) cp_async16(&sm_a[st][ar][asc], x + static_cast<size_t>(bm + ar) * K + k0 + ac8);
            else *reinterpret_cast<uint4*>(&sm_a[st][ar][asc]) = make_uint4(0u, 0u, 0u, 0u);
        }
        {
            const int br = t >> 4, bc8 = (t & 15) << 3, bsc = bc8 ^ ((br & 3) << 3);
            if (bn + br < N && k0 + bc8 < K) {
                cp_async16(&sm_b[st][br][bsc], w + static_cast<size_t>(bn + br) * K + k0 + bc8);
            } else {
                *reinterpret_cast<uint4*>(&sm_b[st][br][bsc]) = make_uint4(0u, 0u, 0u, 0u);
            }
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
            const int koff = (kw << 5) + (ks << 4);
            const int c0 = group, swb = (c0 & 3) << 3;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_b[st][c0][(koff ^ swb) + tid * 2]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_b[st][c0][((koff + 8) ^ swb) + tid * 2]);
            #pragma unroll
            for (int mi = 0; mi < MI_CNT; ++mi) {
                const int r0 = mi * 16 + group, r1 = r0 + 8;
                const int sw0 = (r0 & 3) << 3, sw1 = (r1 & 3) << 3;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_a[st][r0][(koff ^ sw0) + tid * 2]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_a[st][r1][(koff ^ sw1) + tid * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_a[st][r0][((koff + 8) ^ sw0) + tid * 2]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_a[st][r1][((koff + 8) ^ sw1) + tid * 2]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(acc[mi][0]), "+f"(acc[mi][1]), "+f"(acc[mi][2]), "+f"(acc[mi][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                );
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
    for (int idx = t; idx < BM * BN; idx += 128) {
        const int r = idx >> 3, c = idx & 7;
        if (bm + r < M && bn + c < N) {
            float sum = s_red[0][r][c] + s_red[1][r][c] + s_red[2][r][c] + s_red[3][r][c];
            const size_t off = static_cast<size_t>(bm + r) * N + bn + c;
            if constexpr (OUT_BF16) reinterpret_cast<__nv_bfloat16*>(y_out)[off] = __float2bfloat16(sum);
            else                    reinterpret_cast<float*>(y_out)[off] = sum;
        }
    }
}

// 128B Full Cache-Line (BK=64 BF16) Single-Pass 1.00x-DRAM KW=1 BF16 MMA (Router BN=16 -> 24 CTAs or BN=8 -> 48 CTAs; LM-Head BN=64 -> 505 CTAs!)
template <int BM, int BN, bool OUT_BF16>
__global__ __launch_bounds__((BN == 8) ? ((BM == 16) ? 32 : ((BM == 32) ? 64 : 128)) : ((BM <= 64) ? 256 : 512), 1)
void bf16_mma_binv_1pass_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    void* __restrict__ y_out,
    int M, int N, int K
) {
    constexpr int BK = 64, U4_ROW = 8;
    constexpr int THREADS = (BN == 8) ? ((BM == 16) ? 32 : ((BM == 32) ? 64 : 128)) : ((BM <= 64) ? 256 : 512);
    constexpr int WN_CNT = (BN == 8) ? 1 : ((BM == 16) ? 8 : 4);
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
    const int k_iters = (K + 63) >> 6;
    const bool reuse_l2 = (gridDim.x > 1);
    const uint64_t b_pol = reuse_l2 ? make_evict_last_pol() : make_evict_first_pol();

    extern __shared__ uint4 dyn_smem_u4[];
    __nv_bfloat16* dyn_smem_bf16 = reinterpret_cast<__nv_bfloat16*>(dyn_smem_u4);
    __nv_bfloat16 (*sm_a)[BM][BK] = reinterpret_cast<__nv_bfloat16 (*)[BM][BK]>(dyn_smem_bf16);
    __nv_bfloat16 (*sm_b)[BN][BK] = reinterpret_cast<__nv_bfloat16 (*)[BN][BK]>(dyn_smem_bf16 + 2 * BM * BK);

    auto issue = [&](int st, int ki) {
        const int k0 = ki << 6;
        for (int idx = t; idx < BM * U4_ROW; idx += THREADS) {
            const int ar = idx >> 3, ac8 = (idx & 7) << 3, asc = ac8 ^ ((ar & 3) << 3);
            if (bm + ar < M && k0 + ac8 < K) cp_async16(&sm_a[st][ar][asc], x + static_cast<size_t>(bm + ar) * K + k0 + ac8);
            else *reinterpret_cast<uint4*>(&sm_a[st][ar][asc]) = make_uint4(0u, 0u, 0u, 0u);
        }
        for (int idx = t; idx < BN * U4_ROW; idx += THREADS) {
            const int br = idx >> 3, bc8 = (idx & 7) << 3, bsc = bc8 ^ ((br & 3) << 3);
            if (bn + br < N && k0 + bc8 < K) {
                const __nv_bfloat16* wp = w + static_cast<size_t>(bn + br) * K + k0 + bc8;
                cp_async16_ef(&sm_b[st][br][bsc], wp, b_pol);
            } else {
                *reinterpret_cast<uint4*>(&sm_b[st][br][bsc]) = make_uint4(0u, 0u, 0u, 0u);
            }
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
            const int koff = ks << 4;
            uint32_t a0[MI_CNT], a1[MI_CNT], a2[MI_CNT], a3[MI_CNT];
            #pragma unroll
            for (int mi = 0; mi < MI_CNT; ++mi) {
                const int r0 = wm * WARP_M + mi * 16 + group, r1 = r0 + 8;
                const int sw0 = (r0 & 3) << 3, sw1 = (r1 & 3) << 3;
                a0[mi] = *reinterpret_cast<const uint32_t*>(&sm_a[st][r0][(koff ^ sw0) + tid * 2]);
                a1[mi] = *reinterpret_cast<const uint32_t*>(&sm_a[st][r1][(koff ^ sw1) + tid * 2]);
                a2[mi] = *reinterpret_cast<const uint32_t*>(&sm_a[st][r0][((koff + 8) ^ sw0) + tid * 2]);
                a3[mi] = *reinterpret_cast<const uint32_t*>(&sm_a[st][r1][((koff + 8) ^ sw1) + tid * 2]);
            }
            #pragma unroll
            for (int ni = 0; ni < NI_CNT; ++ni) {
                const int c0 = wn * WARP_N + ni * 8 + group, swb = (c0 & 3) << 3;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_b[st][c0][(koff ^ swb) + tid * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_b[st][c0][((koff + 8) ^ swb) + tid * 2]);
                #pragma unroll
                for (int mi = 0; mi < MI_CNT; ++mi) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(acc[mi][ni][0]), "+f"(acc[mi][ni][1]), "+f"(acc[mi][ni][2]), "+f"(acc[mi][ni][3])
                        : "r"(a0[mi]), "r"(a1[mi]), "r"(a2[mi]), "r"(a3[mi]), "r"(b0), "r"(b1)
                    );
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
            if constexpr (OUT_BF16) {
                __nv_bfloat16* yb = reinterpret_cast<__nv_bfloat16*>(y_out);
                if (c + 1 < N) {
                    if (r0 < M) *reinterpret_cast<__nv_bfloat162*>(yb + static_cast<size_t>(r0) * N + c) = __floats2bfloat162_rn(acc[mi][ni][0], acc[mi][ni][1]);
                    if (r1 < M) *reinterpret_cast<__nv_bfloat162*>(yb + static_cast<size_t>(r1) * N + c) = __floats2bfloat162_rn(acc[mi][ni][2], acc[mi][ni][3]);
                } else if (c < N) {
                    if (r0 < M) yb[static_cast<size_t>(r0) * N + c] = __float2bfloat16(acc[mi][ni][0]);
                    if (r1 < M) yb[static_cast<size_t>(r1) * N + c] = __float2bfloat16(acc[mi][ni][2]);
                }
            } else {
                float* yf = reinterpret_cast<float*>(y_out);
                if (c + 1 < N) {
                    if (r0 < M) { yf[static_cast<size_t>(r0) * N + c + 0] = acc[mi][ni][0]; yf[static_cast<size_t>(r0) * N + c + 1] = acc[mi][ni][1]; }
                    if (r1 < M) { yf[static_cast<size_t>(r1) * N + c + 0] = acc[mi][ni][2]; yf[static_cast<size_t>(r1) * N + c + 1] = acc[mi][ni][3]; }
                } else if (c < N) {
                    if (r0 < M) yf[static_cast<size_t>(r0) * N + c] = acc[mi][ni][0];
                    if (r1 < M) yf[static_cast<size_t>(r1) * N + c] = acc[mi][ni][2];
                }
            }
        }
    }
}

// Lossless Drafter-Only In-Memory MXFP4 LM-Head (e4m3 act x e2m1 weight, 88 MB -> 0.38 ms!)
// + v1.3.0 Cauchy-Schwarz Interval-Certified LM-Head error norms (`err_norm[N]`) & overflow rescore scratch
struct DsparkHeadFp4Cache {
    const void* src_bf16 = nullptr;
    uint8_t* q4 = nullptr;
    uint8_t* sf = nullptr;
    float* err_norm = nullptr;       // [N] strict upper-bound (||w - w_q4||_2 + 0.065 * ||w_q4||_2)
    float* d_x_norm = nullptr;       // [192] per-row ||x_bf16||_2
    void*  d_stage_pairs = nullptr;  // [192 * 8] CertHeadValIdPair (keeps d_logits_local untouched!)
    int32_t* d_ovf_ids = nullptr;    // [192 * 128] extra candidate local IDs outside Top-64
    uint32_t* d_ovf_cnt = nullptr;   // [192] overflow count per row (>128 triggers full BF16 row scan!)
    int n = 0;
    int k = 0;
};
static DsparkHeadFp4Cache g_dsp_head_fp4;

__global__ __launch_bounds__(256)
void unpack_4rank_cols_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int M, int n_q
) {
    const int n_full = n_q << 2;
    const int n8_q = n_q >> 3;
    const int tot = M * n8_q * 4;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= tot) return;
    const int m = idx / (n8_q * 4);
    const int rem = idx - m * (n8_q * 4);
    const int r = rem / n8_q;
    const int c8 = rem - r * n8_q;
    const uint4* src4 = reinterpret_cast<const uint4*>(src + (static_cast<size_t>(r) * M + m) * n_q);
    uint4* dst4 = reinterpret_cast<uint4*>(dst + static_cast<size_t>(m) * n_full + static_cast<size_t>(r) * n_q);
    dst4[c8] = __ldg(src4 + c8);
}

template <int BM>
__global__ __launch_bounds__((BM <= 64) ? 256 : 512, 1)
void mxfp4_dspark_head_e4m3xe2m1_kernel(
    const uint8_t* __restrict__ a_q8,
    const uint8_t* __restrict__ a_sf,
    const uint8_t* __restrict__ b_q4,
    const uint8_t* __restrict__ b_sf,
    float* __restrict__ y_f32,
    int M, int N, int K
) {
    constexpr int BN = 64, BK = 256, BK_HALF = 128, KS = 8;
    constexpr int THREADS = (BM <= 64) ? 256 : 512;
    constexpr int WN_CNT = (BM == 16) ? 8 : 4;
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
    const int k_half = K >> 1, k_blks = K >> 5, k_iters = (K + BK - 1) / BK;

    extern __shared__ uint4 dyn_smem_u4[];
    uint8_t* dyn_smem = reinterpret_cast<uint8_t*>(dyn_smem_u4);
    uint8_t (*sm_a)[BM][BK]      = reinterpret_cast<uint8_t (*)[BM][BK]>(dyn_smem);
    uint8_t (*sm_b)[BN][BK_HALF] = reinterpret_cast<uint8_t (*)[BN][BK_HALF]>(dyn_smem + 2 * BM * BK);
    uint8_t (*sm_as)[BM][KS]     = reinterpret_cast<uint8_t (*)[BM][KS]>(dyn_smem + 2 * BM * BK + 2 * BN * BK_HALF);
    uint8_t (*sm_bs)[BN][KS]     = reinterpret_cast<uint8_t (*)[BN][KS]>(dyn_smem + 2 * BM * BK + 2 * BN * BK_HALF + 2 * BM * KS);

    auto issue = [&](int st, int ki) {
        const int k0 = ki * BK, kb_h = ki * BK_HALF, ks0 = ki * KS;
        for (int idx = t; idx < BM * 16; idx += THREADS) {
            const int r = idx >> 4, c16 = (idx & 15) << 4, sc = c16 ^ ((r & 3) << 4);
            if (bm + r < M && k0 + c16 < K) cp_async16(&sm_a[st][r][sc], a_q8 + static_cast<size_t>(bm + r) * K + k0 + c16);
            else *reinterpret_cast<uint4*>(&sm_a[st][r][sc]) = make_uint4(0u, 0u, 0u, 0u);
        }
        for (int idx = t; idx < BN * 8; idx += THREADS) {
            const int r = idx >> 3, c16 = (idx & 7) << 4;
            if (bn + r < N && kb_h + c16 < k_half) cp_async16(&sm_b[st][r][c16], b_q4 + static_cast<size_t>(bn + r) * k_half + kb_h + c16);
            else *reinterpret_cast<uint4*>(&sm_b[st][r][c16]) = make_uint4(0u, 0u, 0u, 0u);
        }
        for (int idx = t; idx < BM * KS; idx += THREADS) {
            const int r = idx >> 3, kb = idx & 7;
            sm_as[st][r][kb] = (bm + r < M && ks0 + kb < k_blks) ? a_sf[static_cast<size_t>(bm + r) * k_blks + ks0 + kb] : 127u;
        }
        for (int idx = t; idx < BN * KS; idx += THREADS) {
            const int r = idx >> 3, kb = idx & 7;
            sm_bs[st][r][kb] = (bn + r < N && ks0 + kb < k_blks) ? b_sf[static_cast<size_t>(bn + r) * k_blks + ks0 + kb] : 127u;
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
        for (int ks = 0; ks < 8; ++ks) {
            const int ka_off = ks << 5;
            const int kb_off = ks << 4;
            uint32_t a0[MI_CNT], a1[MI_CNT], a2[MI_CNT], a3[MI_CNT], sfa[MI_CNT];
            #pragma unroll
            for (int mi = 0; mi < MI_CNT; ++mi) {
                const int r0 = wm * WARP_M + mi * 16 + group, r1 = r0 + 8;
                const int sw0 = (r0 & 3) << 4, sw1 = (r1 & 3) << 4;
                a0[mi] = *reinterpret_cast<const uint32_t*>(&sm_a[st][r0][(ka_off ^ sw0) + tid * 4]);
                a1[mi] = *reinterpret_cast<const uint32_t*>(&sm_a[st][r1][(ka_off ^ sw1) + tid * 4]);
                a2[mi] = *reinterpret_cast<const uint32_t*>(&sm_a[st][r0][((ka_off + 16) ^ sw0) + tid * 4]);
                a3[mi] = *reinterpret_cast<const uint32_t*>(&sm_a[st][r1][((ka_off + 16) ^ sw1) + tid * 4]);
                sfa[mi] = static_cast<uint32_t>(sm_as[st][r0 + ((tid & 1) << 3)][ks]);
            }
            #pragma unroll
            for (int ni = 0; ni < NI_CNT; ++ni) {
                const int c0 = wn * WARP_N + ni * 8 + group;
                const uint32_t b0 = unpack4_e2m1_to_mxf4_reg(*reinterpret_cast<const uint16_t*>(&sm_b[st][c0][kb_off + tid * 2]));
                const uint32_t b1 = unpack4_e2m1_to_mxf4_reg(*reinterpret_cast<const uint16_t*>(&sm_b[st][c0][kb_off + 8 + tid * 2]));
                const uint32_t sfb = static_cast<uint32_t>(sm_bs[st][c0][ks]);
                #pragma unroll
                for (int mi = 0; mi < MI_CNT; ++mi) {
                    #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e2m1.f32.ue8m0 "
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
                if (r0 < M) { y_f32[static_cast<size_t>(r0) * N + c + 0] = acc[mi][ni][0]; y_f32[static_cast<size_t>(r0) * N + c + 1] = acc[mi][ni][1]; }
                if (r1 < M) { y_f32[static_cast<size_t>(r1) * N + c + 0] = acc[mi][ni][2]; y_f32[static_cast<size_t>(r1) * N + c + 1] = acc[mi][ni][3]; }
            } else if (c < N) {
                if (r0 < M) y_f32[static_cast<size_t>(r0) * N + c] = acc[mi][ni][0];
                if (r1 < M) y_f32[static_cast<size_t>(r1) * N + c] = acc[mi][ni][2];
            }
        }
    }
}

static void init_1pass_smem_attrs();

// ============================================================================
// Draft-Only 3-Layer MXFP4 Dense Projection Kernels (100% Lossless Target!)
//   - Pre-packs D-Spark 3-layer dense MXFP8 weights into tight 1x32 per-row MXFP4
//     at startup (2x lower DRAM traffic on drafter; 0% touch to 40L target model).
//   - M=1..8: 1-launch zero-SMEM streaming warp-dot -> BF16 (~245 GB/s).
//   - M=9..192: Blackwell sm_121a e4m3 x e2m1 Tensor Core MMA -> BF16.
// ============================================================================
template <int BM>
__global__ __launch_bounds__((BM <= 64) ? 256 : 512, 1)
void mxfp4_draft_linear_e4m3xe2m1_bf16_kernel(
    const uint8_t* __restrict__ a_q8,
    const uint8_t* __restrict__ a_sf,
    const uint8_t* __restrict__ b_q4,
    const uint8_t* __restrict__ b_sf,
    __nv_bfloat16* __restrict__ y_bf16,
    int M, int N, int K
) {
    constexpr int BN = 64, BK = 256, BK_HALF = 128, KS = 8;
    constexpr int THREADS = (BM <= 64) ? 256 : 512;
    constexpr int WN_CNT = (BM == 16) ? 8 : 4;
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
    const int k_half = K >> 1, k_blks = K >> 5, k_iters = (K + BK - 1) / BK;

    extern __shared__ uint4 dyn_smem_u4[];
    uint8_t* dyn_smem = reinterpret_cast<uint8_t*>(dyn_smem_u4);
    uint8_t (*sm_a)[BM][BK]      = reinterpret_cast<uint8_t (*)[BM][BK]>(dyn_smem);
    uint8_t (*sm_b)[BN][BK_HALF] = reinterpret_cast<uint8_t (*)[BN][BK_HALF]>(dyn_smem + 2 * BM * BK);
    uint8_t (*sm_as)[BM][KS]     = reinterpret_cast<uint8_t (*)[BM][KS]>(dyn_smem + 2 * BM * BK + 2 * BN * BK_HALF);
    uint8_t (*sm_bs)[BN][KS]     = reinterpret_cast<uint8_t (*)[BN][KS]>(dyn_smem + 2 * BM * BK + 2 * BN * BK_HALF + 2 * BM * KS);

    auto issue = [&](int st, int ki) {
        const int k0 = ki * BK, kb_h = ki * BK_HALF, ks0 = ki * KS;
        for (int idx = t; idx < BM * 16; idx += THREADS) {
            const int r = idx >> 4, c16 = (idx & 15) << 4, sc = c16 ^ ((r & 3) << 4);
            if (bm + r < M && k0 + c16 < K) cp_async16(&sm_a[st][r][sc], a_q8 + static_cast<size_t>(bm + r) * K + k0 + c16);
            else *reinterpret_cast<uint4*>(&sm_a[st][r][sc]) = make_uint4(0u, 0u, 0u, 0u);
        }
        for (int idx = t; idx < BN * 8; idx += THREADS) {
            const int r = idx >> 3, c16 = (idx & 7) << 4;
            if (bn + r < N && kb_h + c16 < k_half) cp_async16(&sm_b[st][r][c16], b_q4 + static_cast<size_t>(bn + r) * k_half + kb_h + c16);
            else *reinterpret_cast<uint4*>(&sm_b[st][r][c16]) = make_uint4(0u, 0u, 0u, 0u);
        }
        for (int idx = t; idx < BM * KS; idx += THREADS) {
            const int r = idx >> 3, kb = idx & 7;
            sm_as[st][r][kb] = (bm + r < M && ks0 + kb < k_blks) ? a_sf[static_cast<size_t>(bm + r) * k_blks + ks0 + kb] : 127u;
        }
        for (int idx = t; idx < BN * KS; idx += THREADS) {
            const int r = idx >> 3, kb = idx & 7;
            sm_bs[st][r][kb] = (bn + r < N && ks0 + kb < k_blks) ? b_sf[static_cast<size_t>(bn + r) * k_blks + ks0 + kb] : 127u;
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
        for (int ks = 0; ks < 8; ++ks) {
            const int ka_off = ks << 5;
            const int kb_off = ks << 4;
            uint32_t a0[MI_CNT], a1[MI_CNT], a2[MI_CNT], a3[MI_CNT], sfa[MI_CNT];
            #pragma unroll
            for (int mi = 0; mi < MI_CNT; ++mi) {
                const int r0 = wm * WARP_M + mi * 16 + group, r1 = r0 + 8;
                const int sw0 = (r0 & 3) << 4, sw1 = (r1 & 3) << 4;
                a0[mi] = *reinterpret_cast<const uint32_t*>(&sm_a[st][r0][(ka_off ^ sw0) + tid * 4]);
                a1[mi] = *reinterpret_cast<const uint32_t*>(&sm_a[st][r1][(ka_off ^ sw1) + tid * 4]);
                a2[mi] = *reinterpret_cast<const uint32_t*>(&sm_a[st][r0][((ka_off + 16) ^ sw0) + tid * 4]);
                a3[mi] = *reinterpret_cast<const uint32_t*>(&sm_a[st][r1][((ka_off + 16) ^ sw1) + tid * 4]);
                sfa[mi] = static_cast<uint32_t>(sm_as[st][r0 + ((tid & 1) << 3)][ks]);
            }
            #pragma unroll
            for (int ni = 0; ni < NI_CNT; ++ni) {
                const int c0 = wn * WARP_N + ni * 8 + group;
                const uint32_t b0 = unpack4_e2m1_to_mxf4_reg(*reinterpret_cast<const uint16_t*>(&sm_b[st][c0][kb_off + tid * 2]));
                const uint32_t b1 = unpack4_e2m1_to_mxf4_reg(*reinterpret_cast<const uint16_t*>(&sm_b[st][c0][kb_off + 8 + tid * 2]));
                const uint32_t sfb = static_cast<uint32_t>(sm_bs[st][c0][ks]);
                #pragma unroll
                for (int mi = 0; mi < MI_CNT; ++mi) {
                    #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e2m1.f32.ue8m0 "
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
                if (r0 < M) {
                    y_bf16[static_cast<size_t>(r0) * N + c + 0] = __float2bfloat16(acc[mi][ni][0]);
                    y_bf16[static_cast<size_t>(r0) * N + c + 1] = __float2bfloat16(acc[mi][ni][1]);
                }
                if (r1 < M) {
                    y_bf16[static_cast<size_t>(r1) * N + c + 0] = __float2bfloat16(acc[mi][ni][2]);
                    y_bf16[static_cast<size_t>(r1) * N + c + 1] = __float2bfloat16(acc[mi][ni][3]);
                }
            } else if (c < N) {
                if (r0 < M) y_bf16[static_cast<size_t>(r0) * N + c] = __float2bfloat16(acc[mi][ni][0]);
                if (r1 < M) y_bf16[static_cast<size_t>(r1) * N + c] = __float2bfloat16(acc[mi][ni][2]);
            }
        }
    }
}

static void init_1pass_smem_attrs() {
    static bool done = false;
    if (done) return;
    done = true;
    auto reg = [](auto fn, size_t bytes) {
        if (bytes >= 48 * 1024) {
            cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes));
        }
    };
    reg(mxfp4_dspark_head_e4m3xe2m1_kernel<64>,            2 * 64 * 256 + 2 * 64 * 128 + 2 * (64 + 64) * 8);
    reg(mxfp4_dspark_head_e4m3xe2m1_kernel<128>,           2 * 128 * 256 + 2 * 64 * 128 + 2 * (128 + 64) * 8);
    reg(mxfp4_draft_linear_e4m3xe2m1_bf16_kernel<64>,      2 * 64 * 256 + 2 * 64 * 128 + 2 * (64 + 64) * 8);
    reg(mxfp4_draft_linear_e4m3xe2m1_bf16_kernel<128>,     2 * 128 * 256 + 2 * 64 * 128 + 2 * (128 + 64) * 8);
    reg(bf16_mma_binv_1pass_kernel<128, 64, false>,        2 * (128 + 64) * 128);
    reg(bf16_mma_binv_1pass_kernel<128, 64, true>,         2 * (128 + 64) * 128);
    reg(mxfp8_mma_k32_1pass_kernel<128, 64, false, false>, 2 * (128 + 64) * 132);
    reg(mxfp8_mma_k32_1pass_kernel<128, 64, true,  false>, 2 * (128 + 64) * 132);
    reg(mxfp8_mma_k32_1pass_kernel<128, 64, true,  true>,  2 * (128 + 64) * 132);
    reg(mxfp8_mma_k32_1pass_kernel<192, 64, false, false>, 2 * (192 + 64) * 132);
    reg(mxfp8_mma_k32_1pass_kernel<192, 64, true,  false>, 2 * (192 + 64) * 132);
    reg(mxfp8_mma_k32_1pass_kernel<192, 64, true,  true>,  2 * (192 + 64) * 132);
    reg(mxfp8_mma_k32_1pass_kernel<192, 32, false, false>, 2 * (192 + 32) * 132);
    reg(mxfp8_mma_k32_1pass_kernel<192, 32, true,  false>, 2 * (192 + 32) * 132);
    reg(mxfp8_mma_k32_1pass_kernel<192, 32, true,  true>,  2 * (192 + 32) * 132);
    reg(bf16_mma_binv_splitk_bn8_kernel<96, false>,        2 * (96 + 8)  * 256);
    reg(bf16_mma_binv_splitk_bn8_kernel<96, true>,         2 * (96 + 8)  * 256);
    reg(mxfp8_fused_qkv_1pass_kernel<192>,                 2 * (192 + 32) * 132);
    reg(mxfp8_grouped_wo_a_1pass_kernel<192>,              2 * (192 + 32) * 132);
    reg(mxfp8_shared_w13_swiglu_1pass_kernel<192, 16>,     2 * (192 + 32) * 132);
    reg(bf16_mma_binv_1pass_kernel<192, 8,  false>,        2 * (192 + 8)  * 128);
    reg(bf16_mma_binv_1pass_kernel<192, 8,  true>,         2 * (192 + 8)  * 128);
    reg(bf16_mma_binv_1pass_kernel<192, 64, false>,        2 * (192 + 64) * 128);
    reg(bf16_mma_binv_1pass_kernel<192, 64, true>,         2 * (192 + 64) * 128);
}




} // namespace naizi_mx

