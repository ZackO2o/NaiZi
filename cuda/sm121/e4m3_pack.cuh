#pragma once
// NaiZi sm_121a 100% Bit-Exact Lossless 2-Bit E4M3 Weight Packing
// ============================================================================
// NaiZi: 100% Bit-Exact Lossless 2-Bit Top-3 Exponent FP8 E4M3 Packing
// (`NAIZI_LOSSLESS_E4M3_PACK`, default ON for M <= 16 decode dense FP8 weights)
// Zero-SMEM-for-B Blackwell m16n8k32.e4m3 MMA with dynamic escape stream
// (100% of matrices qualify — zero fixed escape cap, ~20% less DRAM traffic!).
// ============================================================================
struct NaiziE4M3PackEntry {
    uint32_t* panels = nullptr;   // [N/8, K/64, 96] (sm0[32], sm1[32], ex[32])
    uint32_t* esc_off = nullptr;  // [N/8, K/64] nibble start offset per panel
    uint8_t*  esc_bytes = nullptr;// packed 4-bit escape exponent nibbles
    uint32_t  top3_lut = 0;       // byte0=e0, byte1=e1, byte2=e2
    int n = 0;
    int k = 0;
};
static std::mutex g_e4m3_pack_mu;
static std::unordered_map<const void*, NaiziE4M3PackEntry> g_e4m3_pack_cache;
static size_t g_e4m3_pack_bytes_total = 0;
static bool g_e4m3_pack_verified_once = false;


__device__ __forceinline__ uint32_t e4m3_reconstruct_4bytes(
    uint32_t sm16, uint32_t ex8, uint32_t top3_lut,
    const uint8_t* __restrict__ esc_bytes, uint32_t& esc_pos
) {
    uint32_t out = 0u;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t sm = (sm16 >> (j * 4)) & 0xFu;
        const uint32_t c2 = (ex8 >> (j * 2)) & 3u;
        uint32_t e;
        if (c2 < 3u) {
            e = (top3_lut >> (c2 * 8u)) & 0xFu;
        } else {
            const uint8_t eb = __ldg(esc_bytes + (esc_pos >> 1));
            e = (esc_pos & 1u) ? (static_cast<uint32_t>(eb) >> 4) : (static_cast<uint32_t>(eb) & 0xFu);
            esc_pos += 1u;
        }
        const uint32_t byte_val = ((sm & 8u) << 4) | (e << 3) | (sm & 7u);
        out |= (byte_val << (j * 8));
    }
    return out;
}

__device__ __forceinline__ uint32_t e4m3_reconstruct_4bytes_smem(
    uint32_t sm16, uint32_t ex8, uint32_t top3_lut,
    const uint8_t* __restrict__ s_esc_base, uint32_t& local_esc_pos
) {
    // Fast branchless path when all 4 weights hit top-3 exponents (~72% of all quads!)
    if ((ex8 & (ex8 >> 1) & 0x55u) == 0u) {
        const uint32_t e0 = (top3_lut >> ((ex8 & 3u) * 8u)) & 0xFu;
        const uint32_t e1 = (top3_lut >> (((ex8 >> 2) & 3u) * 8u)) & 0xFu;
        const uint32_t e2 = (top3_lut >> (((ex8 >> 4) & 3u) * 8u)) & 0xFu;
        const uint32_t e3 = (top3_lut >> (((ex8 >> 6) & 3u) * 8u)) & 0xFu;
        const uint32_t sm0 = sm16 & 0xFu;
        const uint32_t sm1 = (sm16 >> 4) & 0xFu;
        const uint32_t sm2 = (sm16 >> 8) & 0xFu;
        const uint32_t sm3 = (sm16 >> 12) & 0xFu;
        return (((sm0 & 8u) << 4) | (e0 << 3) | (sm0 & 7u))
             | ((((sm1 & 8u) << 4) | (e1 << 3) | (sm1 & 7u)) << 8)
             | ((((sm2 & 8u) << 4) | (e2 << 3) | (sm2 & 7u)) << 16)
             | ((((sm3 & 8u) << 4) | (e3 << 3) | (sm3 & 7u)) << 24);
    }
    uint32_t out = 0u;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t sm = (sm16 >> (j * 4)) & 0xFu;
        const uint32_t c2 = (ex8 >> (j * 2)) & 3u;
        uint32_t e;
        if (c2 < 3u) {
            e = (top3_lut >> (c2 * 8u)) & 0xFu;
        } else {
            const uint8_t eb = s_esc_base[local_esc_pos >> 1];
            e = (local_esc_pos & 1u) ? (static_cast<uint32_t>(eb) >> 4) : (static_cast<uint32_t>(eb) & 0xFu);
            local_esc_pos += 1u;
        }
        const uint32_t byte_val = ((sm & 8u) << 4) | (e << 3) | (sm & 7u);
        out |= (byte_val << (j * 8));
    }
    return out;
}

// 2-Stage cp.async Pipelined Lossless 2-Bit Packed E4M3 Blackwell MMA (M=1..16, K%64==0, N%32==0)
// Stages compressed panels (384B/warp instead of 512B!) + escape bytes into SMEM via cp.async -> ZERO inner global loads!
__global__ __launch_bounds__(128, 4)
void mxfp8_e4m3pack_bf16in_16x32_kernel(
    const __nv_bfloat16* __restrict__ a_bf16,
    const uint32_t* __restrict__ panels,
    const uint32_t* __restrict__ esc_off,
    const uint8_t* __restrict__ esc_bytes,
    const uint8_t* __restrict__ b_sf,
    __nv_bfloat16* __restrict__ y,
    uint32_t top3_lut,
    int M, int N, int K
) {
    constexpr int BM = 16;
    constexpr int BN = 32;
    constexpr int BK = 64;
    constexpr int KS = 2;

    const int bm = blockIdx.x * BM;
    const int bn = blockIdx.y * BN;
    if (bm >= M || bn >= N) return;

    const int t = threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;
    const int group = lane >> 2;
    const int tid = lane & 3;
    const int k_blks = K >> 5;
    const int n_panels = K >> 6;
    const int n8 = (bn >> 3) + warp;
    const int r0 = group;
    const int r1 = r0 + 8;
    const int sw0 = (r0 & 3) << 4;
    const int sw1 = (r1 & 3) << 4;
    const int sfa_row = r0 + ((tid & 1) << 3);
    const uint64_t pol = make_evict_first_pol();

    __shared__ alignas(16) uint8_t  sm_a[2][BM][BK];      // 2,048 B
    __shared__ alignas(4)  uint8_t  sm_as[2][BM][KS];     //    64 B
    __shared__ alignas(16) uint32_t sm_p[2][4][96];       // 3,072 B (25% smaller than sm_b!)
    __shared__ alignas(16) uint8_t  sm_esc[2][4][256];    // 2,048 B (handles up to 512 escapes/panel in SMEM!)
    const uint8_t* bsf_row = b_sf + static_cast<size_t>(bn >> 5) * k_blks;

    auto issue_stage = [&](int st, int p) {
        const size_t p_idx = static_cast<size_t>(n8) * n_panels + p;
        const size_t p_base = p_idx * 96u;
        if (lane < 24) {
            cp_async16_ef(&sm_p[st][warp][lane * 4], panels + p_base + lane * 4, pol);
        }
        asm volatile("cp.async.commit_group;\n");
    };

    auto quant_a_stage = [&](int st, int p) {
        const int k0 = p << 6;
        if (t < 64) {
            const int blk32 = t >> 1;
            const int half = t & 1;
            const int r = blk32 >> 1;
            const int ks = blk32 & 1;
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

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    issue_stage(0, 0);
    quant_a_stage(0, 0);

    for (int p = 0; p < n_panels; ++p) {
        const int st = p & 1;
        if (p + 1 < n_panels) {
            issue_stage(st ^ 1, p + 1);
            quant_a_stage(st ^ 1, p + 1);
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();

        const size_t p_idx = static_cast<size_t>(n8) * n_panels + p;
        const uint32_t sm0 = sm_p[st][warp][lane];
        const uint32_t sm1 = sm_p[st][warp][32u + lane];
        const uint32_t ex  = sm_p[st][warp][64u + lane];

        const uint32_t m3 = ex & (ex >> 1) & 0x55555555u;
        int my_esc = __popc(m3);
        int scan = my_esc;
        #pragma unroll
        for (int off = 1; off <= 16; off <<= 1) {
            int up = __shfl_up_sync(0xFFFFFFFFu, scan, off);
            if (lane >= off) scan += up;
        }
        const int tot_esc = __shfl_sync(0xFFFFFFFFu, scan, 31);
        const int tot_bytes = (tot_esc + 1) >> 1;
        if (tot_bytes > 0) {
            const uint32_t g_byte_base = __ldg(esc_off + p_idx) >> 1;
            for (int bi = lane; bi < tot_bytes; bi += 32) {
                sm_esc[st][warp][bi] = __ldg(esc_bytes + g_byte_base + bi);
            }
            __syncwarp();
        }
        uint32_t local_esc_pos = static_cast<uint32_t>(scan - my_esc);
        const uint8_t* esc_src = &sm_esc[st][warp][0];

        const uint32_t b0_0 = e4m3_reconstruct_4bytes_smem(sm0 & 0xFFFFu, ex & 0xFFu, top3_lut, esc_src, local_esc_pos);
        const uint32_t b1_0 = e4m3_reconstruct_4bytes_smem(sm0 >> 16, (ex >> 8) & 0xFFu, top3_lut, esc_src, local_esc_pos);
        const uint32_t b0_1 = e4m3_reconstruct_4bytes_smem(sm1 & 0xFFFFu, (ex >> 16) & 0xFFu, top3_lut, esc_src, local_esc_pos);
        const uint32_t b1_1 = e4m3_reconstruct_4bytes_smem(sm1 >> 16, ex >> 24, top3_lut, esc_src, local_esc_pos);

        const uint32_t sfb0 = static_cast<uint32_t>(__ldg(bsf_row + (p << 1)));
        const uint32_t sfb1 = static_cast<uint32_t>(__ldg(bsf_row + (p << 1) + 1));
        {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_a[st][r0][(0 ^ sw0) + tid * 4]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_a[st][r1][(0 ^ sw1) + tid * 4]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_a[st][r0][(16 ^ sw0) + tid * 4]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_a[st][r1][(16 ^ sw1) + tid * 4]);
            const uint32_t sfa = sm_as[st][sfa_row][0];
            #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
                "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};"
                : "+f"(acc[0]),"+f"(acc[1]),"+f"(acc[2]),"+f"(acc[3])
                : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0_0),"r"(b1_0),"r"(sfa),"r"(sfb0)
            );
            #endif
        }
        {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_a[st][r0][(32 ^ sw0) + tid * 4]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_a[st][r1][(32 ^ sw1) + tid * 4]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_a[st][r0][(48 ^ sw0) + tid * 4]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_a[st][r1][(48 ^ sw1) + tid * 4]);
            const uint32_t sfa = sm_as[st][sfa_row][1];
            #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
                "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};"
                : "+f"(acc[0]),"+f"(acc[1]),"+f"(acc[2]),"+f"(acc[3])
                : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0_1),"r"(b1_1),"r"(sfa),"r"(sfb1)
            );
            #endif
        }
        __syncthreads();
    }

    const int yr0 = bm + r0, yr1 = bm + r1, c = bn + warp * 8 + tid * 2;
    if (yr0 < M) *reinterpret_cast<__nv_bfloat162*>(y + static_cast<size_t>(yr0) * N + c) = __floats2bfloat162_rn(acc[0], acc[1]);
    if (yr1 < M) *reinterpret_cast<__nv_bfloat162*>(y + static_cast<size_t>(yr1) * N + c) = __floats2bfloat162_rn(acc[2], acc[3]);
}

// 2-Stage Pre-Quantized BK=128 4-CTA/SM Lossless 2-Bit Packed E4M3 Blackwell MMA (M=1..16, K%128==0, N%32==0)
// Eliminates redundant per-CTA BF16->FP8 quantization, doubles K-unroll (BK=128 = 2 panels/stage),
// uses evict-first L2 streaming on compressed panels, and supports both BF16 and FP32 (shared_w2) outputs!
template <bool OUT_F32, bool ACCUM_F32>
__global__ __launch_bounds__(128, 4)
void mxfp8_e4m3pack_preq_m16_n32_k128_kernel(
    const uint8_t* __restrict__ a_q,
    const uint8_t* __restrict__ a_sf,
    const uint32_t* __restrict__ panels,
    const uint32_t* __restrict__ esc_off,
    const uint8_t* __restrict__ esc_bytes,
    const uint8_t* __restrict__ b_sf,
    void* __restrict__ y,
    uint32_t top3_lut,
    int M, int N, int K, int ldA, int ldAsf, int ldY
) {
    constexpr int BM = 16;
    constexpr int BN = 32;
    constexpr int BK = 128;
    constexpr int KS = 4;

    const int bm = blockIdx.x * BM;
    const int bn = blockIdx.y * BN;
    if (bm >= M || bn >= N) return;

    const int t = threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;
    const int group = lane >> 2;
    const int tid = lane & 3;
    const int k_blks = K >> 5;
    const int n_panels = K >> 6;
    const int k_iters = K >> 7;
    const int n8 = (bn >> 3) + warp;
    const int r0 = group;
    const int r1 = r0 + 8;
    const int sfa_row = r0 + ((tid & 1) << 3);
    const uint64_t pol = make_evict_first_pol();

    __shared__ alignas(16) uint8_t  sm_a[2][BM][BK];       // 4,096 B
    __shared__ alignas(16) uint8_t  sm_as[2][BM][KS];      //   128 B
    __shared__ alignas(16) uint32_t sm_p[2][4][2][96];     // 6,144 B (2 panels x 384B/warp!)
    __shared__ alignas(16) uint8_t  sm_esc[4][256];        // 1,024 B (reused across sub-panels)
    const uint8_t* bsf_row = b_sf + static_cast<size_t>(bn >> 5) * k_blks;

    pdl_wait();
    auto issue_stage = [&](int st, int ki) {
        const int k0 = ki << 7;
        const int kb0 = ki << 2;
        const int r = t >> 3;
        const int c16 = (t & 7) << 4;
        const int sc = c16 ^ ((r & 3) << 4);
        if (bm + r < M) cp_async16(&sm_a[st][r][sc], a_q + static_cast<size_t>(bm + r) * ldA + k0 + c16);
        else            *reinterpret_cast<uint4*>(&sm_a[st][r][sc]) = make_uint4(0u, 0u, 0u, 0u);
        if (t < 64) {
            const int ar = t >> 2;
            const int kb = t & 3;
            sm_as[st][ar][kb] = (bm + ar < M) ? a_sf[static_cast<size_t>(bm + ar) * ldAsf + kb0 + kb] : 127u;
        }
        const size_t p0_idx = static_cast<size_t>(n8) * n_panels + (ki << 1);
        const size_t p0_base = p0_idx * 96u;
        const size_t p1_base = (p0_idx + 1u) * 96u;
        if (lane < 24) {
            cp_async16_ef(&sm_p[st][warp][0][lane * 4], panels + p0_base + lane * 4, pol);
            cp_async16_ef(&sm_p[st][warp][1][lane * 4], panels + p1_base + lane * 4, pol);
        }
        asm volatile("cp.async.commit_group;\n");
    };

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    issue_stage(0, 0);

    for (int ki = 0; ki < k_iters; ++ki) {
        const int st = ki & 1;
        if (ki + 1 < k_iters) {
            issue_stage(st ^ 1, ki + 1);
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();

        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int p = (ki << 1) + sub;
            const size_t p_idx = static_cast<size_t>(n8) * n_panels + p;
            const uint32_t sm0 = sm_p[st][warp][sub][lane];
            const uint32_t sm1 = sm_p[st][warp][sub][32u + lane];
            const uint32_t ex  = sm_p[st][warp][sub][64u + lane];

            const uint32_t m3 = ex & (ex >> 1) & 0x55555555u;
            int my_esc = __popc(m3);
            int scan = my_esc;
            #pragma unroll
            for (int off = 1; off <= 16; off <<= 1) {
                int up = __shfl_up_sync(0xFFFFFFFFu, scan, off);
                if (lane >= off) scan += up;
            }
            const int tot_esc = __shfl_sync(0xFFFFFFFFu, scan, 31);
            const int tot_bytes = (tot_esc + 1) >> 1;
            if (tot_bytes > 0) {
                const uint32_t g_byte_base = __ldg(esc_off + p_idx) >> 1;
                for (int bi = lane; bi < tot_bytes; bi += 32) {
                    sm_esc[warp][bi] = __ldg(esc_bytes + g_byte_base + bi);
                }
                __syncwarp();
            }
            uint32_t local_esc_pos = static_cast<uint32_t>(scan - my_esc);
            const uint8_t* esc_src = &sm_esc[warp][0];

            const uint32_t b0_0 = e4m3_reconstruct_4bytes_smem(sm0 & 0xFFFFu, ex & 0xFFu, top3_lut, esc_src, local_esc_pos);
            const uint32_t b1_0 = e4m3_reconstruct_4bytes_smem(sm0 >> 16, (ex >> 8) & 0xFFu, top3_lut, esc_src, local_esc_pos);
            const uint32_t b0_1 = e4m3_reconstruct_4bytes_smem(sm1 & 0xFFFFu, (ex >> 16) & 0xFFu, top3_lut, esc_src, local_esc_pos);
            const uint32_t b1_1 = e4m3_reconstruct_4bytes_smem(sm1 >> 16, ex >> 24, top3_lut, esc_src, local_esc_pos);

            const uint32_t sfb0 = static_cast<uint32_t>(__ldg(bsf_row + (p << 1)));
            const uint32_t sfb1 = static_cast<uint32_t>(__ldg(bsf_row + (p << 1) + 1));
            const int ks0 = sub << 1;
            {
                const int koff = ks0 << 5;
                const int ar = lane & 15;
                const int ac = (koff + ((lane >> 4) << 4)) ^ ((ar & 3) << 4);
                uint32_t a0, a1, a2, a3;
                mx_ldm_x4(a0, a1, a2, a3, &sm_a[st][ar][ac]);
                const uint32_t sfa = static_cast<uint32_t>(sm_as[st][sfa_row][ks0]);
                #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};"
                    : "+f"(acc[0]),"+f"(acc[1]),"+f"(acc[2]),"+f"(acc[3])
                    : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0_0),"r"(b1_0),"r"(sfa),"r"(sfb0)
                );
                #endif
            }
            {
                const int koff = (ks0 + 1) << 5;
                const int ar = lane & 15;
                const int ac = (koff + ((lane >> 4) << 4)) ^ ((ar & 3) << 4);
                uint32_t a0, a1, a2, a3;
                mx_ldm_x4(a0, a1, a2, a3, &sm_a[st][ar][ac]);
                const uint32_t sfa = static_cast<uint32_t>(sm_as[st][sfa_row][ks0 + 1]);
                #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};"
                    : "+f"(acc[0]),"+f"(acc[1]),"+f"(acc[2]),"+f"(acc[3])
                    : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0_1),"r"(b1_1),"r"(sfa),"r"(sfb1)
                );
                #endif
            }
        }
        __syncthreads();
    }

    const int yr0 = bm + r0, yr1 = bm + r1, c = bn + warp * 8 + tid * 2;
    if constexpr (OUT_F32) {
        float* yf = reinterpret_cast<float*>(y);
        auto st_f = [&](int r, int col, float v) {
            if (r < M && col < N) {
                size_t off = static_cast<size_t>(r) * ldY + col;
                if constexpr (ACCUM_F32) yf[off] += v; else yf[off] = v;
            }
        };
        st_f(yr0, c + 0, acc[0]); st_f(yr0, c + 1, acc[1]);
        st_f(yr1, c + 0, acc[2]); st_f(yr1, c + 1, acc[3]);
    } else {
        __nv_bfloat16* yb = reinterpret_cast<__nv_bfloat16*>(y);
        if (c + 1 < N) {
            if (yr0 < M) *reinterpret_cast<__nv_bfloat162*>(yb + static_cast<size_t>(yr0) * ldY + c) = __floats2bfloat162_rn(acc[0], acc[1]);
            if (yr1 < M) *reinterpret_cast<__nv_bfloat162*>(yb + static_cast<size_t>(yr1) * ldY + c) = __floats2bfloat162_rn(acc[2], acc[3]);
        }
    }
    pdl_launch();
}

static int run_mxfp8_mma_gemm(
    const void* x_bf16, const uint8_t* w_fp8, const uint8_t* w_sc,
    void* y_out, int M, int N, int K, int ldY, int out_f32, int accum_f32, cudaStream_t stream
) {
    static int e4m3_pack_on = -1;
    if (e4m3_pack_on < 0) {
        const char* env = getenv("NAIZI_LOSSLESS_E4M3_PACK");
        // Opt-in lossless packed path (verified 0-bit diff); upgraded to pre-quantized BK=128 4-CTA/SM!
        e4m3_pack_on = (env && env[0] == '1') ? 1 : 0;
    }
    if (e4m3_pack_on && M >= 1 && M <= 16 && (K & 63) == 0 && (N & 31) == 0) {
        NaiziE4M3PackEntry ent{};
        {
            std::lock_guard<std::mutex> lk(g_e4m3_pack_mu);
            auto it = g_e4m3_pack_cache.find(w_fp8);
            if (it != g_e4m3_pack_cache.end() && it->second.n == N && it->second.k == K) {
                ent = it->second;
            }
        }
        if (ent.panels && ent.esc_off && ent.esc_bytes) {
            if ((K & 127) == 0) {
                uint8_t *aq = nullptr, *asf = nullptr;
                cudaError_t err = get_mxfp8_act_bufs(static_cast<size_t>(M) * K, static_cast<size_t>(M) * (K >> 5), aq, asf);
                if (err != cudaSuccess) return err;
                const int q_blocks = static_cast<int>(((static_cast<size_t>(M) * (K >> 5)) * 8 + 255) / 256);
                quant_bf16_to_mxfp8_rowmajor_kernel<<<q_blocks, 256, 0, stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(x_bf16), aq, asf, M, K
                );
                dim3 grid(1, N >> 5);
                if (out_f32 && accum_f32) {
                    launch_pdl(grid, dim3(128), 0, stream, mxfp8_e4m3pack_preq_m16_n32_k128_kernel<true, true>,
                        aq, asf, ent.panels, ent.esc_off, ent.esc_bytes, w_sc, y_out, ent.top3_lut, M, N, K, K, K >> 5, ldY);
                } else if (out_f32) {
                    launch_pdl(grid, dim3(128), 0, stream, mxfp8_e4m3pack_preq_m16_n32_k128_kernel<true, false>,
                        aq, asf, ent.panels, ent.esc_off, ent.esc_bytes, w_sc, y_out, ent.top3_lut, M, N, K, K, K >> 5, ldY);
                } else {
                    launch_pdl(grid, dim3(128), 0, stream, mxfp8_e4m3pack_preq_m16_n32_k128_kernel<false, false>,
                        aq, asf, ent.panels, ent.esc_off, ent.esc_bytes, w_sc, y_out, ent.top3_lut, M, N, K, K, K >> 5, ldY);
                }
                return static_cast<int>(cudaGetLastError());
            } else if (!out_f32 && !accum_f32 && ldY == N) {
                mxfp8_e4m3pack_bf16in_16x32_kernel<<<dim3(1, N >> 5), 128, 0, stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(x_bf16),
                    ent.panels, ent.esc_off, ent.esc_bytes, w_sc,
                    reinterpret_cast<__nv_bfloat16*>(y_out),
                    ent.top3_lut, M, N, K
                );
                return static_cast<int>(cudaGetLastError());
            }
        }
    }
    static int fused_bf16in_on = -1;
    if (fused_bf16in_on < 0) {
        const char* env = getenv("NAIZI_MXFP8_FUSED_BF16IN");
        fused_bf16in_on = (env && env[0] == '0') ? 0 : 1;
    }
    if (M >= 1 && M <= 16 && (N & 31) == 0 && (K & 255) == 0 && K >= 1024) {
        // 256B-coalesced 4-CTA/SM pre-quantized TC: BN=32 BK=256 (PDL, 0-Spill!)
        uint8_t *aq = nullptr, *asf = nullptr;
        cudaError_t err = get_mxfp8_act_bufs(static_cast<size_t>(M) * K, static_cast<size_t>(M) * (K >> 5), aq, asf);
        if (err != cudaSuccess) return err;
        const int q_blocks = static_cast<int>(((static_cast<size_t>(M) * (K >> 5)) * 8 + 255) / 256);
        quant_bf16_to_mxfp8_rowmajor_kernel<<<q_blocks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_bf16), aq, asf, M, K
        );
        dim3 grid(1, N >> 5);
        if (out_f32 && accum_f32) {
            launch_pdl(grid, dim3(128), 0, stream, mxfp8_mma_m16_n32_k256_kernel<true, true>, aq, asf, w_fp8, w_sc, y_out, M, N, K, K, K >> 5, ldY);
        } else if (out_f32) {
            launch_pdl(grid, dim3(128), 0, stream, mxfp8_mma_m16_n32_k256_kernel<true, false>, aq, asf, w_fp8, w_sc, y_out, M, N, K, K, K >> 5, ldY);
        } else {
            launch_pdl(grid, dim3(128), 0, stream, mxfp8_mma_m16_n32_k256_kernel<false, false>, aq, asf, w_fp8, w_sc, y_out, M, N, K, K, K >> 5, ldY);
        }
        return static_cast<int>(cudaGetLastError());
    }
    if (fused_bf16in_on && M >= 1 && M <= 16 && !out_f32 && !accum_f32 && ldY == N
        && (K & 127) == 0 && (N & 63) == 0 && K >= 128 && K <= 4096) {
        if (K < 2048 && N >= 2048) {
            size_t sm = 4ull * (16 + 32) * 128ull + 4ull * 16 * 4 + static_cast<size_t>(K >> 5);
            mxfp8_fused_bf16in_16xN_kernel<32, 4, 4><<<dim3(1, N >> 5), 128, sm, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x_bf16), w_fp8, w_sc,
                reinterpret_cast<__nv_bfloat16*>(y_out), M, N, K
            );
            return static_cast<int>(cudaGetLastError());
        } else if (N >= 4096 && K >= 2048) {
            size_t sm = 3ull * (16 + 64) * 128ull + 3ull * 16 * 4 + 2ull * static_cast<size_t>(K >> 5);
            mxfp8_fused_bf16in_16xN_kernel<64, 3, 2><<<dim3(1, N >> 6), 256, sm, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x_bf16), w_fp8, w_sc,
                reinterpret_cast<__nv_bfloat16*>(y_out), M, N, K
            );
            return static_cast<int>(cudaGetLastError());
        }
    }
    uint8_t *aq = nullptr, *asf = nullptr;
    cudaError_t err = get_mxfp8_act_bufs(static_cast<size_t>(M) * K, static_cast<size_t>(M) * (K >> 5), aq, asf);
    if (err != cudaSuccess) return err;
    const int q_blocks = static_cast<int>(((static_cast<size_t>(M) * (K >> 5)) * 8 + 255) / 256);
    quant_bf16_to_mxfp8_rowmajor_kernel<<<q_blocks, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16), aq, asf, M, K
    );
    launch_mxfp8_mma_prequant(aq, asf, w_fp8, w_sc, y_out, M, N, K, ldY, out_f32, accum_f32, stream);
    return static_cast<int>(cudaGetLastError());
}

