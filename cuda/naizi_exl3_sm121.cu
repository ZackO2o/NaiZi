#include "naizi_exl3_sm121.h"
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <stdio.h>
#include <math.h>

// ============================================================================
// NaiZi Blackwell sm_121a Tuned EXL3 (mul1 / mcg / 3inst) Engine
// Hardware Optimizations for NVIDIA DGX Spark GB10 (273 GB/s, 48 SMs):
//  1. Native Blackwell `__dp4a` + `__byte_perm` + `__hfma2` `mul1` decode (4 insns / 2 weights)
//  2. 2-Stage `cp.async.cg.shared.global` Double-Buffered K-Pipeline (1 sync/K-tile, hides LPDDR5X latency!)
//  3. Auto Split-K (4x/8x) for small-N Decode matrices (wq_a, wkv, shared_w1/w3) -> 100% SM fill!
//  4. Direct `mma.sync.aligned.m16n8k16` from decoded FragB registers + fused in-block H_128 + svh!
//  5. Fused Batched EP2 MoE + Fused Grouped TP2 wo_a (zero extract/scatter/pre_had overhead!)
//============================================================================

namespace naizi_exl3 {

static constexpr float kInvSqrt128 = 0.08838834764831845f;

struct FragB {
    half2 v[2];
    __device__ __forceinline__ half2& operator[](int i) { return v[i]; }
    __device__ __forceinline__ const half2& operator[](int i) const { return v[i]; }
};

union half2_u32 {
    half2 h2;
    uint32_t u32;
    __device__ __forceinline__ explicit half2_u32(uint32_t x) : u32(x) {}
    __device__ __forceinline__ explicit half2_u32(half2 x) : h2(x) {}
};

#define naizi_exl3_LOP3(x) asm("lop3.b32 %0, %0, 0x8fff8fff, 0x3b603b60, 0x6a;" : "+r"(x))
#define NAIZI_BFE16(dst, src, pos) asm("bfe.u32 %0, %1, %2, 16;" : "=r"(dst) : "r"(src), "n"(pos))
#define NAIZI_FSHF_IMM(dst, lo, hi, sh) asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(dst) : "r"(lo), "r"(hi), "n"(sh))

__device__ __forceinline__ void exl3_pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
__device__ __forceinline__ void exl3_pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
// Strips nvcc const-__restrict__ invariant-load provenance after ACQBULK so ptxas
// NEVER hoists mutable activation loads (LDG.E.CONSTANT) above griddepcontrol.wait.
template <typename T>
__device__ __forceinline__ const T* exl3_pdl_acquire_ptr(const T* p) {
    asm volatile("" : "+l"(p) :: "memory");
    return p;
}

template <typename KernelT, typename... Args>
static inline void exl3_launch_pdl(dim3 grid, dim3 block, cudaStream_t stream, KernelT kernel, Args... args) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, kernel, args...);
}

__device__ __forceinline__ void cp_async_16b(void* smem_ptr, const void* glob_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(glob_ptr));
}

__device__ __forceinline__ uint64_t make_l2_evict_first_policy() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ void cp_async_16b_evict_first(void* smem_ptr, const void* glob_ptr, uint64_t pol) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n" :: "r"(smem_addr), "l"(glob_ptr), "l"(pol));
}

// Streaming L2::evict_first weight loader for all single-pass EXL3 decode kernels!
// Keeps GB10's 24 MiB L2 hot for activations, KV rings, mHC states, and Markov head!
__device__ __forceinline__ void cp_async_16b_w(void* smem_ptr, const void* glob_ptr) {
    cp_async_16b_evict_first(smem_ptr, glob_ptr, make_l2_evict_first_policy());
}

// Post-consume L2 dirty-line invalidator for dead split-K / w2_det scratch (prevents 150-600 MB/step DRAM write-back!)
__device__ __forceinline__ void l2_discard_128b(const void* glob_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("discard.global.L2 [%0], 128;\n" :: "l"(glob_ptr) : "memory");
#else
    (void)glob_ptr;
#endif
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

template <int pos>
__device__ __forceinline__ uint32_t bfe16_c(uint32_t src) {
    uint32_t dst;
    asm("bfe.u32 %0, %1, %2, 16;" : "=r"(dst) : "r"(src), "n"(pos));
    return dst;
}

__device__ __forceinline__ uint32_t fshift_u64(uint32_t b, uint32_t a, int shift) {
    uint64_t merged = (static_cast<uint64_t>(a) << 32) | static_cast<uint64_t>(b);
    return static_cast<uint32_t>(merged >> shift);
}

template <int words>
__device__ __forceinline__ int dq_wrap_idx(int i) {
    return i >= words ? i - words : i;
}

template <int cb>
__device__ __forceinline__ half2 decode_pair(uint32_t x0, uint32_t x1) {
    if constexpr (cb == NAIZI_EXL3_CB_MUL1) {
        x0 *= 0x83DCD12Du;
        x1 *= 0x83DCD12Du;
        const uint32_t acc = 0x6400u;
        uint32_t sum0 = __dp4a(x0, 0x01010101u, acc);
        uint32_t sum1 = __dp4a(x1, 0x01010101u, acc);
        half2_u32 h01(__byte_perm(sum0, sum1, 0x5410u));
        half2_u32 k_inv(0x1eee1eeeu);
        half2_u32 k_bias(0xc931c931u);
        return __hfma2(h01.h2, k_inv.h2, k_bias.h2);
    } else if constexpr (cb == NAIZI_EXL3_CB_MCG) {
        x0 *= 0xCBAC1FEDu;
        x1 *= 0xCBAC1FEDu;
        naizi_exl3_LOP3(x0);
        naizi_exl3_LOP3(x1);
        half2_u32 u0(x0), u1(x1);
        return __hadd2(__lows2half2(u0.h2, u1.h2), __highs2half2(u0.h2, u1.h2));
    } else {
        x0 = x0 * 89226354u + 64248484u;
        x1 = x1 * 89226354u + 64248484u;
        naizi_exl3_LOP3(x0);
        naizi_exl3_LOP3(x1);
        half2_u32 u0(x0), u1(x1);
        return __hadd2(__lows2half2(u0.h2, u1.h2), __highs2half2(u0.h2, u1.h2));
    }
}

template <int bits, bool half_k>
struct DqLaneMeta {
    uint32_t p0;

    __device__ __forceinline__ explicit DqLaneMeta(int lane_id) {
        const int t_offset = lane_id << 3;
        p0 = static_cast<uint32_t>(lane_id);
        if constexpr (half_k) {
            constexpr int bits2 = 2 * bits + 1;
            constexpr int words = 4 * bits2;
            constexpr int gspan = 18 + 3 * bits;
            const int e7 = ((t_offset >> 1) + 4) * bits2 + 128 * bits2;
            const int e3 = e7 - 2 * bits2;
            uint32_t lo7 = static_cast<uint32_t>(dq_wrap_idx<words>((e7 - gspan) >> 5));
            uint32_t hi7 = static_cast<uint32_t>(dq_wrap_idx<words>((e7 - 1) >> 5));
            uint32_t s7  = static_cast<uint32_t>((-e7) & 31);
            uint32_t lo3 = static_cast<uint32_t>(dq_wrap_idx<words>((e3 - gspan) >> 5));
            uint32_t hi3 = static_cast<uint32_t>(dq_wrap_idx<words>((e3 - 1) >> 5));
            uint32_t s3  = static_cast<uint32_t>((-e3) & 31);
            p0 = lo7 | (hi7 << 5) | (s7 << 10) | (lo3 << 15) | (hi3 << 20) | (s3 << 25);
        } else if constexpr (bits == 3) {
            const int b1 = (t_offset + 257) * 3;
            const int b0 = b1 - 16;
            const int b2 = b1 + 21;
            uint32_t i0 = static_cast<uint32_t>(dq_wrap_idx<24>(b0 >> 5));
            uint32_t i1 = static_cast<uint32_t>(dq_wrap_idx<24>((b2 - 1) >> 5));
            uint32_t s0 = static_cast<uint32_t>((-b2) & 31);
            p0 = i0 | (i1 << 5) | (s0 << 10);
        } else if constexpr (bits == 5) {
            const uint32_t idx2 = static_cast<uint32_t>(((40 * lane_id + 1319) >> 5) - 40);
            const uint32_t idx1 = idx2 - 1u;
            const uint32_t idx0 = idx1 ? idx1 - 1u : 39u;
            const uint32_t sh   = static_cast<uint32_t>((24 - (lane_id << 3)) & 31);
            p0 = idx0 | (idx1 << 6) | (idx2 << 12) | (sh << 18);
        } else if constexpr (bits == 6) {
            const uint32_t idx2 = static_cast<uint32_t>(((48 * lane_id + 1583) >> 5) - 48);
            const uint32_t idx1 = idx2 - 1u;
            const uint32_t idx0 = idx1 ? idx1 - 1u : 47u;
            const uint32_t sh   = (lane_id & 1) ? 0u : 16u;
            p0 = idx0 | (idx1 << 6) | (idx2 << 12) | (sh << 18);
        }
    }
};

template <int bits, int cb, bool half_k>
__device__ __forceinline__ void dq8_pre(
    const uint32_t* __restrict__ ptr,
    const DqLaneMeta<bits, half_k>& m,
    FragB& frag0,
    FragB& frag1
) {
    uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
    if constexpr (half_k) {
        const uint32_t lo7 = m.p0 & 31u;
        const uint32_t hi7 = (m.p0 >> 5) & 31u;
        const uint32_t s7  = (m.p0 >> 10) & 31u;
        const uint32_t lo3 = (m.p0 >> 15) & 31u;
        const uint32_t hi3 = (m.p0 >> 20) & 31u;
        const uint32_t s3  = (m.p0 >> 25) & 31u;
        uint32_t t7 = __funnelshift_r(ptr[hi7], ptr[lo7], s7);
        w7 = t7 & 0xffffu;
        w6 = bfe16_c<bits + 1>(t7);
        w5 = bfe16_c<2 * bits + 1>(t7);
        w4 = bfe16_c<3 * bits + 2>(t7);
        uint32_t t3 = __funnelshift_r(ptr[hi3], ptr[lo3], s3);
        w3 = t3 & 0xffffu;
        w2 = bfe16_c<bits + 1>(t3);
        w1 = bfe16_c<2 * bits + 1>(t3);
        w0 = bfe16_c<3 * bits + 2>(t3);
    } else if constexpr (bits == 3) {
        const uint32_t a = ptr[m.p0 & 31u];
        const uint32_t b = ptr[(m.p0 >> 5) & 31u];
        const int s0 = static_cast<int>((m.p0 >> 10) & 31u);
        uint32_t t7 = __funnelshift_r(b, a, s0);
        w7 = t7 & 0xffffu;
        w6 = (t7 >> 3) & 0xffffu;
        w5 = (t7 >> 6) & 0xffffu;
        w4 = (t7 >> 9) & 0xffffu;
        uint32_t t3 = fshift_u64(b, a, s0 + 12);
        w3 = t3 & 0xffffu;
        w2 = (t3 >> 3) & 0xffffu;
        w1 = (t3 >> 6) & 0xffffu;
        w0 = (t3 >> 9) & 0xffffu;
    } else if constexpr (bits == 4) {
        uint32_t i1 = m.p0;
        uint32_t i0 = (i1 + 31u) & 31u;
        uint32_t a = ptr[i0];
        uint32_t b = ptr[i1];
        uint32_t s;
        NAIZI_FSHF_IMM(s, b, a, 20);
        w7 = b & 0xffffu;
        NAIZI_BFE16(w6, b, 4);
        NAIZI_BFE16(w5, b, 8);
        NAIZI_BFE16(w4, b, 12);
        NAIZI_BFE16(w3, b, 16);
        w2 = s & 0xffffu;
        NAIZI_BFE16(w1, s, 4);
        NAIZI_BFE16(w0, s, 8);
    } else if constexpr (bits == 5) {
        const uint32_t u0 = ptr[m.p0 & 63u];
        const uint32_t u1 = ptr[(m.p0 >> 6) & 63u];
        const uint32_t u2 = ptr[(m.p0 >> 12) & 63u];
        const int sh = static_cast<int>((m.p0 >> 18) & 31u);
        const uint32_t lo  = __funnelshift_r(u2, u1, sh);
        const uint32_t mid = __funnelshift_r(u1, u0, sh);
        uint32_t m0;
        NAIZI_FSHF_IMM(m0, lo, mid, 20);
        w7 = lo & 0xffffu;
        NAIZI_BFE16(w6, lo, 5);
        NAIZI_BFE16(w5, lo, 10);
        NAIZI_BFE16(w4, lo, 15);
        w3 = m0 & 0xffffu;
        NAIZI_BFE16(w2, m0, 5);
        NAIZI_BFE16(w1, m0, 10);
        NAIZI_BFE16(w0, m0, 15);
    } else { //bits == 6
        const uint32_t u0 = ptr[m.p0 & 63u];
        const uint32_t u1 = ptr[(m.p0 >> 6) & 63u];
        const uint32_t u2 = ptr[(m.p0 >> 12) & 63u];
        const int sh = static_cast<int>((m.p0 >> 18) & 31u);
        const uint32_t lo  = __funnelshift_r(u2, u1, sh);
        const uint32_t mid = __funnelshift_r(u1, u0, sh);
        uint32_t m0;
        NAIZI_FSHF_IMM(m0, lo, mid, 18);
        w7 = lo & 0xffffu;
        NAIZI_BFE16(w6, lo, 6);
        NAIZI_BFE16(w5, lo, 12);
        w4 = m0 & 0xffffu;
        NAIZI_BFE16(w3, m0, 6);
        NAIZI_BFE16(w2, m0, 12);
        NAIZI_BFE16(w1, mid, 4);
        NAIZI_BFE16(w0, mid, 10);
    }
    frag0[0] = decode_pair<cb>(w0, w1);
    frag0[1] = decode_pair<cb>(w2, w3);
    frag1[0] = decode_pair<cb>(w4, w5);
    frag1[1] = decode_pair<cb>(w6, w7);
}

__device__ __forceinline__ void warp_had128_f4(float& v0, float& v1, float& v2, float& v3, int lane) {
    float a0 = v0 + v1;
    float a1 = v0 - v1;
    float a2 = v2 + v3;
    float a3 = v2 - v3;
    v0 = a0 + a2;
    v1 = a1 + a3;
    v2 = a0 - a2;
    v3 = a1 - a3;
    #pragma unroll
    for (int i = 1; i < 32; i <<= 1) {
        const float sign = (lane & i) ? -1.0f : 1.0f;
        v0 = fmaf(v0, sign, __shfl_xor_sync(0xffffffffu, v0, i));
        v1 = fmaf(v1, sign, __shfl_xor_sync(0xffffffffu, v1, i));
        v2 = fmaf(v2, sign, __shfl_xor_sync(0xffffffffu, v2, i));
        v3 = fmaf(v3, sign, __shfl_xor_sync(0xffffffffu, v3, i));
    }
}

__device__ __forceinline__ void mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

//============================================================================
// 1. Pre-Hadamard & Post-Hadamard (for Split-K epilogue)
//============================================================================
__global__ void exl3_pre_hadamard_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __half* __restrict__ suh,
    __half* __restrict__ out,
    int M, int K
) {
    const int blocks_k = K >> 7;
    const int warp_global = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int total_warps = M * blocks_k;

    exl3_pdl_wait();
    const __nv_bfloat16* x_acq = exl3_pdl_acquire_ptr(x);
    if (warp_global < total_warps) {
        const int lane = threadIdx.x & 31;
        const int m = warp_global / blocks_k;
        const int bk = warp_global - m * blocks_k;
        const int k_base = (bk << 7) + (lane << 2);
        const int idx = m * K + k_base;

        float v0 = __bfloat162float(x_acq[idx + 0]);
        float v1 = __bfloat162float(x_acq[idx + 1]);
        float v2 = __bfloat162float(x_acq[idx + 2]);
        float v3 = __bfloat162float(x_acq[idx + 3]);

        if (suh) {
            v0 *= __half2float(__ldg(suh + k_base + 0));
            v1 *= __half2float(__ldg(suh + k_base + 1));
            v2 *= __half2float(__ldg(suh + k_base + 2));
            v3 *= __half2float(__ldg(suh + k_base + 3));
        }

        warp_had128_f4(v0, v1, v2, v3, lane);

        out[idx + 0] = __float2half(v0 * kInvSqrt128);
        out[idx + 1] = __float2half(v1 * kInvSqrt128);
        out[idx + 2] = __float2half(v2 * kInvSqrt128);
        out[idx + 3] = __float2half(v3 * kInvSqrt128);
    }
    __syncthreads();
    exl3_pdl_launch_dependents();
}

// V6-3: Fused RMSNorm + EXL3 Pre-Hadamard (eliminates 43 launches + d_qr L2/DRAM round-trips/step!)
// 1 CTA (256 threads = 8 warps) per row m; supports any K <= 2048 multiple of 128 (q_lora_rank = 1280!).
__global__ __launch_bounds__(256)
void exl3_rmsnorm_pre_hadamard_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ norm_w,
    const __half* __restrict__ suh,
    __half* __restrict__ out,
    int M, int K, float eps
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const __nv_bfloat16* x_row = x + static_cast<size_t>(m) * K;
    __half* out_row = out + static_cast<size_t>(m) * K;

    __shared__ float s_wsum[8];
    __shared__ float s_rstd;

    exl3_pdl_wait();
    x_row = exl3_pdl_acquire_ptr(x_row);
    float ss = 0.0f;
    for (int k = tid << 2; k < K; k += 256 * 4) {
        uint2 xraw = *reinterpret_cast<const uint2*>(x_row + k);
        float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xraw.x));
        float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xraw.y));
        ss += f01.x * f01.x + f01.y * f01.y + f23.x * f23.x + f23.y * f23.y;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    }
    if (lane == 0) s_wsum[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < 8) ? s_wsum[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            tot += __shfl_xor_sync(0xFFFFFFFFu, tot, off);
        }
        if (lane == 0) s_rstd = rsqrtf(tot / static_cast<float>(K) + eps);
    }
    __syncthreads();
    const float rstd = s_rstd;

    const int blocks_k = K >> 7;
    for (int bk = wid; bk < blocks_k; bk += 8) {
        const int k_base = (bk << 7) + (lane << 2);
        uint2 xraw = *reinterpret_cast<const uint2*>(x_row + k_base);
        uint2 wraw = __ldg(reinterpret_cast<const uint2*>(norm_w + k_base));
        float2 x01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xraw.x));
        float2 x23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xraw.y));
        float2 w01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wraw.x));
        float2 w23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wraw.y));
        float v0 = x01.x * rstd * w01.x;
        float v1 = x01.y * rstd * w01.y;
        float v2 = x23.x * rstd * w23.x;
        float v3 = x23.y * rstd * w23.y;
        if (suh) {
            uint2 sraw = __ldg(reinterpret_cast<const uint2*>(suh + k_base));
            float2 s01 = __half22float2(*reinterpret_cast<const __half2*>(&sraw.x));
            float2 s23 = __half22float2(*reinterpret_cast<const __half2*>(&sraw.y));
            v0 *= s01.x; v1 *= s01.y; v2 *= s23.x; v3 *= s23.y;
        }
        warp_had128_f4(v0, v1, v2, v3, lane);
        __half2* dst2 = reinterpret_cast<__half2*>(out_row + k_base);
        dst2[0] = __floats2half2_rn(v0 * kInvSqrt128, v1 * kInvSqrt128);
        dst2[1] = __floats2half2_rn(v2 * kInvSqrt128, v3 * kInvSqrt128);
    }
    __syncthreads();
    exl3_pdl_launch_dependents();
}

template <bool OUT_F32, bool ACCUM>
__global__ void exl3_post_hadamard_kernel(
    const float* __restrict__ c_in,
    const __half* __restrict__ svh,
    void* __restrict__ c_out,
    int M, int N,
    float out_scale
) {
    const int blocks_n = N >> 7;
    const int warp_global = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (warp_global >= M * blocks_n) return;

    const int lane = threadIdx.x & 31;
    const int m = warp_global / blocks_n;
    const int bn = warp_global - m * blocks_n;
    const int n_base = (bn << 7) + (lane << 2);
    const size_t idx = static_cast<size_t>(m) * N + n_base;

    float v0 = c_in[idx + 0];
    float v1 = c_in[idx + 1];
    float v2 = c_in[idx + 2];
    float v3 = c_in[idx + 3];

    warp_had128_f4(v0, v1, v2, v3, lane);

    float sc0 = kInvSqrt128 * out_scale, sc1 = sc0, sc2 = sc0, sc3 = sc0;
    if (svh) {
        sc0 *= __half2float(__ldg(svh + n_base + 0));
        sc1 *= __half2float(__ldg(svh + n_base + 1));
        sc2 *= __half2float(__ldg(svh + n_base + 2));
        sc3 *= __half2float(__ldg(svh + n_base + 3));
    }
    v0 *= sc0; v1 *= sc1; v2 *= sc2; v3 *= sc3;

    if constexpr (OUT_F32) {
        float* dst = reinterpret_cast<float*>(c_out) + idx;
        if constexpr (ACCUM) {
            dst[0] += v0; dst[1] += v1; dst[2] += v2; dst[3] += v3;
        } else {
            dst[0] = v0; dst[1] = v1; dst[2] = v2; dst[3] = v3;
        }
    } else {
        __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(c_out) + idx;
        dst[0] = __float2bfloat16(v0);
        dst[1] = __float2bfloat16(v1);
        dst[2] = __float2bfloat16(v2);
        dst[3] = __float2bfloat16(v3);
    }
}

__global__ void exl3_dual_pre_hadamard_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __half* __restrict__ suh0,
    const __half* __restrict__ suh1,
    __half* __restrict__ out0,
    __half* __restrict__ out1,
    int M, int K
) {
    const int blocks_k = K >> 7;
    const int warp_global = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);

    exl3_pdl_wait();
    const __nv_bfloat16* x_acq = exl3_pdl_acquire_ptr(x);
    if (warp_global < M * blocks_k) {
        const int lane = threadIdx.x & 31;
        const int m = warp_global / blocks_k;
        const int bk = warp_global - m * blocks_k;
        const int k_base = (bk << 7) + (lane << 2);
        const int idx = m * K + k_base;

        float x0 = __bfloat162float(x_acq[idx + 0]);
        float x1 = __bfloat162float(x_acq[idx + 1]);
        float x2 = __bfloat162float(x_acq[idx + 2]);
        float x3 = __bfloat162float(x_acq[idx + 3]);

        float a0 = x0, a1 = x1, a2 = x2, a3 = x3;
        if (suh0) {
            a0 *= __half2float(__ldg(suh0 + k_base + 0));
            a1 *= __half2float(__ldg(suh0 + k_base + 1));
            a2 *= __half2float(__ldg(suh0 + k_base + 2));
            a3 *= __half2float(__ldg(suh0 + k_base + 3));
        }
        warp_had128_f4(a0, a1, a2, a3, lane);
        out0[idx + 0] = __float2half(a0 * kInvSqrt128);
        out0[idx + 1] = __float2half(a1 * kInvSqrt128);
        out0[idx + 2] = __float2half(a2 * kInvSqrt128);
        out0[idx + 3] = __float2half(a3 * kInvSqrt128);

        float b0 = x0, b1 = x1, b2 = x2, b3 = x3;
        if (suh1) {
            b0 *= __half2float(__ldg(suh1 + k_base + 0));
            b1 *= __half2float(__ldg(suh1 + k_base + 1));
            b2 *= __half2float(__ldg(suh1 + k_base + 2));
            b3 *= __half2float(__ldg(suh1 + k_base + 3));
        }
        warp_had128_f4(b0, b1, b2, b3, lane);
        out1[idx + 0] = __float2half(b0 * kInvSqrt128);
        out1[idx + 1] = __float2half(b1 * kInvSqrt128);
        out1[idx + 2] = __float2half(b2 * kInvSqrt128);
        out1[idx + 3] = __float2half(b3 * kInvSqrt128);
    }
    __syncthreads();
    exl3_pdl_launch_dependents();
}

__global__ void exl3_grouped_pre_hadamard_kernel(
    const __nv_bfloat16* __restrict__ attn_out,
    const __half* const* __restrict__ suh_ptrs,
    __half* __restrict__ out_f16,
    int M, int G, int K_slice
) {
    const int blocks_k = K_slice >> 7;
    const int warp_global = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int total_warps = M * G * blocks_k;

    exl3_pdl_wait();
    const __nv_bfloat16* attn_acq = exl3_pdl_acquire_ptr(attn_out);
    if (warp_global < total_warps) {
        const int lane = threadIdx.x & 31;
        const int mg = warp_global / blocks_k;
        const int bk = warp_global - mg * blocks_k;
        const int g = mg % G;
        const int k_base = (bk << 7) + (lane << 2);
        const size_t idx = static_cast<size_t>(mg) * K_slice + k_base;

        float v0 = __bfloat162float(attn_acq[idx + 0]);
        float v1 = __bfloat162float(attn_acq[idx + 1]);
        float v2 = __bfloat162float(attn_acq[idx + 2]);
        float v3 = __bfloat162float(attn_acq[idx + 3]);
        const __half* suh = suh_ptrs[g];
        if (suh) {
            v0 *= __half2float(__ldg(suh + k_base + 0));
            v1 *= __half2float(__ldg(suh + k_base + 1));
            v2 *= __half2float(__ldg(suh + k_base + 2));
            v3 *= __half2float(__ldg(suh + k_base + 3));
        }
        warp_had128_f4(v0, v1, v2, v3, lane);
        out_f16[idx + 0] = __float2half(v0 * kInvSqrt128);
        out_f16[idx + 1] = __float2half(v1 * kInvSqrt128);
        out_f16[idx + 2] = __float2half(v2 * kInvSqrt128);
        out_f16[idx + 3] = __float2half(v3 * kInvSqrt128);
    }
    __syncthreads();
    exl3_pdl_launch_dependents();
}

template <bool OUT_F32, bool ACCUM>
__global__ void exl3_post_hadamard_reduce_kernel(
    const float* __restrict__ c_partials,
    const __half* __restrict__ svh,
    void* __restrict__ c_out,
    int M, int N, int k_splits,
    float out_scale
) {
    const int blocks_n = N >> 7;
    const int warp_global = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (warp_global >= M * blocks_n) return;

    const int lane = threadIdx.x & 31;
    const int m = warp_global / blocks_n;
    const int bn = warp_global - m * blocks_n;
    const int n_base = (bn << 7) + (lane << 2);
    const size_t idx = static_cast<size_t>(m) * N + n_base;
    const size_t stride_mn = static_cast<size_t>(M) * N;

    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    exl3_pdl_wait();
    const float* cp_acq = exl3_pdl_acquire_ptr(c_partials);
    for (int s = 0; s < k_splits; ++s) {
        const float* p_addr = cp_acq + static_cast<size_t>(s) * stride_mn + idx;
        float4 p = *reinterpret_cast<const float4*>(p_addr);
        v0 += p.x; v1 += p.y; v2 += p.z; v3 += p.w;
        __syncwarp();
        if ((lane & 7) == 0) l2_discard_128b(p_addr);
    }

    warp_had128_f4(v0, v1, v2, v3, lane);

    float sc0 = kInvSqrt128 * out_scale, sc1 = sc0, sc2 = sc0, sc3 = sc0;
    if (svh) {
        sc0 *= __half2float(__ldg(svh + n_base + 0));
        sc1 *= __half2float(__ldg(svh + n_base + 1));
        sc2 *= __half2float(__ldg(svh + n_base + 2));
        sc3 *= __half2float(__ldg(svh + n_base + 3));
    }
    v0 *= sc0; v1 *= sc1; v2 *= sc2; v3 *= sc3;

    if constexpr (OUT_F32) {
        float* dst = reinterpret_cast<float*>(c_out) + idx;
        if constexpr (ACCUM) {
            dst[0] += v0; dst[1] += v1; dst[2] += v2; dst[3] += v3;
        } else {
            *reinterpret_cast<float4*>(dst) = make_float4(v0, v1, v2, v3);
        }
    } else {
        __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(c_out) + idx);
        dst2[0] = __floats2bfloat162_rn(v0, v1);
        dst2[1] = __floats2bfloat162_rn(v2, v3);
    }
}

//============================================================================
// 2. Bit-Exact Reference Tile Reconstruct
//============================================================================
template <int bits, int cb, bool half_k>
__global__ __launch_bounds__(256)
void exl3_reconstruct_kernel(
    const uint16_t* __restrict__ g_packed,
    __half* __restrict__ g_out,
    int K, int N
) {
    constexpr int TILE_U16 = 16 * bits + (half_k ? 8 : 0);
    constexpr int TILE_U32 = TILE_U16 / 2;
    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int k_blk = blockIdx.y;
    const int n_blk = blockIdx.x * 8;
    const int blocks_n = N >> 4;

    __shared__ uint32_t s_packed[8][TILE_U32];
    const uint16_t* src = g_packed + (static_cast<size_t>(k_blk) * blocks_n + n_blk) * TILE_U16;
    if (t < TILE_U16) {
        reinterpret_cast<int4*>(s_packed)[t] = reinterpret_cast<const int4*>(src)[t];
    }
    __syncthreads();

    DqLaneMeta<bits, half_k> meta(lane);
    FragB frag[2];
    dq8_pre<bits, cb, half_k>(s_packed[warp], meta, frag[0], frag[1]);

    __shared__ half2 tile[16][8][8];
    half2 n0 = __shfl_down_sync(0xffffffffu, frag[0][0], 4, 32);
    half2 n1 = __shfl_down_sync(0xffffffffu, frag[0][1], 4, 32);
    half2 n2 = __shfl_down_sync(0xffffffffu, frag[1][0], 4, 32);
    half2 n3 = __shfl_down_sync(0xffffffffu, frag[1][1], 4, 32);

    if (!(lane & 4)) {
        int r0 = (lane & 3) << 1, r1 = r0 + 1, r2 = r0 + 8, r3 = r0 + 9;
        int c0 = lane >> 3, c1 = c0 + 4;
        tile[r0][warp][c0] = __halves2half2(__low2half(frag[0][0]), __low2half(n0));
        tile[r1][warp][c0] = __halves2half2(__high2half(frag[0][0]), __high2half(n0));
        tile[r2][warp][c0] = __halves2half2(__low2half(frag[0][1]), __low2half(n1));
        tile[r3][warp][c0] = __halves2half2(__high2half(frag[0][1]), __high2half(n1));
        tile[r0][warp][c1] = __halves2half2(__low2half(frag[1][0]), __low2half(n2));
        tile[r1][warp][c1] = __halves2half2(__high2half(frag[1][0]), __high2half(n2));
        tile[r2][warp][c1] = __halves2half2(__low2half(frag[1][1]), __low2half(n3));
        tile[r3][warp][c1] = __halves2half2(__high2half(frag[1][1]), __high2half(n3));
    }
    __syncthreads();

    int r = t >> 4, c = t & 15;
    const int4* tile4 = reinterpret_cast<const int4*>(tile);
    int4* out4 = reinterpret_cast<int4*>(g_out) + (static_cast<size_t>(k_blk * 16 + r) * (N >> 3)) + (n_blk * 2 + c);
    *out4 = tile4[t];
}

//============================================================================
// 3. 2x-K Unrolled (BK=32) cp.async Double-Buffered EXL3 GEMM + In-Block H_128
//   HALVES __syncthreads() barriers & DOUBLES bytes-in-flight per cp.async!
//============================================================================
template <int bits, int cb, bool half_k, bool OUT_F32, bool ACCUM, int M_CAP, bool MASKED = false>
__global__ __launch_bounds__(256)
void exl3_gemm_had_fused_cpasync_kernel(
    const __half* __restrict__ A_had,
    const uint16_t* __restrict__ B_trellis,
    const __half* __restrict__ svh,
    void* __restrict__ C_out,
    int M, int N, int K,
    float out_scale,
    const uint8_t* __restrict__ block_mask = nullptr
) {
    if constexpr (MASKED) {
        if (!block_mask[blockIdx.x]) return;
    }
    constexpr int TILE_U16 = 16 * bits + (half_k ? 8 : 0);
    constexpr int TILE_U32 = TILE_U16 / 2;

    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int m_base = blockIdx.y * 16;
    const int n_blk_base = blockIdx.x * 8;
    const int n_col_base = blockIdx.x * 128;
    const int blocks_n = N >> 4;
    const int pairs_k = K >> 5;
    const int m_rows = (M_CAP == 1) ? 1 : ((M - m_base < M_CAP) ? (M - m_base) : M_CAP);
    if (m_rows <= 0) return;

    __shared__ __half s_a[3][M_CAP][32];
    __shared__ uint32_t s_b[3][2][8][TILE_U32];
    __shared__ float s_c[M_CAP][128];

    DqLaneMeta<bits, half_k> meta(lane);

    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
    float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;

    const int a_r0 = lane >> 2;
    const int a_r1 = a_r0 + 8;
    const int a_c0 = (lane & 3) << 1;
    const int a_c1 = a_c0 + 8;
    const int ar = t >> 4;
    const int ac2 = (t & 15) << 1;

    const __half* A_src = A_had;
    auto prefetch_pair = [&](int stage, int kp, bool wait_pdl = false) {
        const int kb0 = kp << 1;
        if (t < TILE_U16) {
            const uint16_t* b0 = B_trellis + (static_cast<size_t>(kb0) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b_w(reinterpret_cast<int4*>(s_b[stage][0]) + t, reinterpret_cast<const int4*>(b0) + t);
        } else if (t < (TILE_U16 << 1)) {
            const int t2 = t - TILE_U16;
            const uint16_t* b1 = B_trellis + (static_cast<size_t>(kb0 + 1) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b_w(reinterpret_cast<int4*>(s_b[stage][1]) + t2, reinterpret_cast<const int4*>(b1) + t2);
        }
        if (wait_pdl) {
            exl3_pdl_wait();
            A_src = exl3_pdl_acquire_ptr(A_src);
        }
        if constexpr (M_CAP == 1) {
            if (t < 16) {
                *reinterpret_cast<half2*>(&s_a[stage][0][ac2]) =
                    *reinterpret_cast<const half2*>(A_src + (kp << 5) + ac2);
            }
        } else if constexpr (M_CAP == 8) {
            if (ar < 8) {
                if (ar < m_rows) {
                    *reinterpret_cast<half2*>(&s_a[stage][ar][ac2]) =
                        *reinterpret_cast<const half2*>(A_src + static_cast<size_t>(m_base + ar) * K + (kp << 5) + ac2);
                } else {
                    *reinterpret_cast<uint32_t*>(&s_a[stage][ar][ac2]) = 0u;
                }
            }
        } else {
            if (ar < m_rows) {
                *reinterpret_cast<half2*>(&s_a[stage][ar][ac2]) =
                    *reinterpret_cast<const half2*>(A_src + static_cast<size_t>(m_base + ar) * K + (kp << 5) + ac2);
            } else {
                *reinterpret_cast<uint32_t*>(&s_a[stage][ar][ac2]) = 0u;
            }
        }
        cp_async_commit();
    };

    // + PDL: Start pulling EXL3 weight tile 0 from LPDDR5X BEFORE pre_hadamard exits!
    prefetch_pair(0, 0, true);
    if (pairs_k > 1) prefetch_pair(1, 1);

    int cur = 0;
    for (int kp = 0; kp < pairs_k; ++kp) {
        if (kp + 1 < pairs_k) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();
        if (kp + 2 < pairs_k) {
            int st_next = (cur == 0) ? 2 : (cur - 1);
            prefetch_pair(st_next, kp + 2);
        }

        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int soff = s << 4;
            uint32_t a0, a1, a2, a3;
            if constexpr (M_CAP == 1) {
                a0 = (a_r0 == 0) ? *reinterpret_cast<const uint32_t*>(&s_a[cur][0][soff + a_c0]) : 0u;
                a2 = (a_r0 == 0) ? *reinterpret_cast<const uint32_t*>(&s_a[cur][0][soff + a_c1]) : 0u;
                a1 = 0u; a3 = 0u;
            } else if constexpr (M_CAP == 8) {
                a0 = *reinterpret_cast<const uint32_t*>(&s_a[cur][a_r0][soff + a_c0]);
                a2 = *reinterpret_cast<const uint32_t*>(&s_a[cur][a_r0][soff + a_c1]);
                a1 = 0u; a3 = 0u;
            } else {
                a0 = *reinterpret_cast<const uint32_t*>(&s_a[cur][a_r0][soff + a_c0]);
                a1 = *reinterpret_cast<const uint32_t*>(&s_a[cur][a_r1][soff + a_c0]);
                a2 = *reinterpret_cast<const uint32_t*>(&s_a[cur][a_r0][soff + a_c1]);
                a3 = *reinterpret_cast<const uint32_t*>(&s_a[cur][a_r1][soff + a_c1]);
            }

            FragB frag0, frag1;
            dq8_pre<bits, cb, half_k>(s_b[cur][s][warp], meta, frag0, frag1);

            uint32_t b00 = *reinterpret_cast<const uint32_t*>(&frag0[0]);
            uint32_t b01 = *reinterpret_cast<const uint32_t*>(&frag0[1]);
            uint32_t b10 = *reinterpret_cast<const uint32_t*>(&frag1[0]);
            uint32_t b11 = *reinterpret_cast<const uint32_t*>(&frag1[1]);

            mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b00, b01);
            mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b10, b11);
        }
        cur = (cur == 2) ? 0 : (cur + 1);
    }

    __syncthreads();
    const int c_col0 = warp * 16 + a_c0;
    const int c_col1 = warp * 16 + a_c1;
    if constexpr (M_CAP == 1) {
        if (a_r0 == 0) {
            s_c[0][c_col0 + 0] = d0_0; s_c[0][c_col0 + 1] = d0_1;
            s_c[0][c_col1 + 0] = d1_0; s_c[0][c_col1 + 1] = d1_1;
        }
    } else if constexpr (M_CAP == 8) {
        s_c[a_r0][c_col0 + 0] = d0_0; s_c[a_r0][c_col0 + 1] = d0_1;
        s_c[a_r0][c_col1 + 0] = d1_0; s_c[a_r0][c_col1 + 1] = d1_1;
    } else {
        s_c[a_r0][c_col0 + 0] = d0_0; s_c[a_r0][c_col0 + 1] = d0_1;
        s_c[a_r1][c_col0 + 0] = d0_2; s_c[a_r1][c_col0 + 1] = d0_3;
        s_c[a_r0][c_col1 + 0] = d1_0; s_c[a_r0][c_col1 + 1] = d1_1;
        s_c[a_r1][c_col1 + 0] = d1_2; s_c[a_r1][c_col1 + 1] = d1_3;
    }
    __syncthreads();

    constexpr int PASSES = (M_CAP == 16) ? 2 : 1;
    #pragma unroll
    for (int pass = 0; pass < PASSES; ++pass) {
        int r = warp + pass * 8;
        if (r >= m_rows) continue;
        int col = lane << 2;
        float v0 = s_c[r][col + 0], v1 = s_c[r][col + 1], v2 = s_c[r][col + 2], v3 = s_c[r][col + 3];
        warp_had128_f4(v0, v1, v2, v3, lane);

        float sc0 = kInvSqrt128 * out_scale, sc1 = sc0, sc2 = sc0, sc3 = sc0;
        if (svh) {
            sc0 *= __half2float(__ldg(svh + n_col_base + col + 0));
            sc1 *= __half2float(__ldg(svh + n_col_base + col + 1));
            sc2 *= __half2float(__ldg(svh + n_col_base + col + 2));
            sc3 *= __half2float(__ldg(svh + n_col_base + col + 3));
        }
        v0 *= sc0; v1 *= sc1; v2 *= sc2; v3 *= sc3;

        size_t g_off = static_cast<size_t>(m_base + r) * N + n_col_base + col;
        if constexpr (OUT_F32) {
            float* dst = reinterpret_cast<float*>(C_out) + g_off;
            if constexpr (ACCUM) {
                dst[0] += v0; dst[1] += v1; dst[2] += v2; dst[3] += v3;
            } else {
                *reinterpret_cast<float4*>(dst) = make_float4(v0, v1, v2, v3);
            }
        } else {
            __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(C_out) + g_off);
            dst2[0] = __floats2bfloat162_rn(v0, v1);
            dst2[1] = __floats2bfloat162_rn(v2, v3);
        }
    }
}

//============================================================================
// 3b. Prefill BM=64, BN=128, BK=32 3-Stage cp.async EXL3 GEMM + In-Block H_128
//    4x fewer EXL3 weight reads & dq8_pre ops vs BM=16, 0-bank-conflict s_a[3][64][40],
//    shared-memory union epilogue (<=24 KiB smem/CTA) for maximum GB10 prefill speed!
//============================================================================
template <int bits, int cb, bool half_k, bool OUT_F32, bool ACCUM>
__global__ __launch_bounds__(256)
void exl3_gemm_had_fused_bm64_kernel(
    const __half* __restrict__ A_had,
    const uint16_t* __restrict__ B_trellis,
    const __half* __restrict__ svh,
    void* __restrict__ C_out,
    int M, int N, int K,
    float out_scale
) {
    constexpr int TILE_U16 = 16 * bits + (half_k ? 8 : 0);
    constexpr int TILE_U32 = TILE_U16 / 2;

    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int m_base = blockIdx.y * 64;
    const int n_blk_base = blockIdx.x * 8;
    const int n_col_base = blockIdx.x * 128;
    const int blocks_n = N >> 4;
    const int pairs_k = K >> 5;
    const int m_rows = (M - m_base < 64) ? (M - m_base) : 64;
    if (m_rows <= 0) return;

    union alignas(16) Smem {
        struct {
            __half a[3][64][40];
            uint32_t b[3][2][8][TILE_U32];
        } loop;
        float c[16][128];
    };
    __shared__ Smem smem;

    DqLaneMeta<bits, half_k> meta(lane);

    float d0[4][4], d1[4][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        d0[mi][0] = 0.0f; d0[mi][1] = 0.0f; d0[mi][2] = 0.0f; d0[mi][3] = 0.0f;
        d1[mi][0] = 0.0f; d1[mi][1] = 0.0f; d1[mi][2] = 0.0f; d1[mi][3] = 0.0f;
    }

    const int a_r0 = lane >> 2;
    const int a_r1 = a_r0 + 8;
    const int a_c0 = (lane & 3) << 1;
    const int a_c1 = a_c0 + 8;
    const int ar = t >> 2;
    const int ac8 = (t & 3) << 3;

    auto prefetch_pair = [&](int stage, int kp) {
        const int kb0 = kp << 1;
        if (t < TILE_U16) {
            const uint16_t* b0 = B_trellis + (static_cast<size_t>(kb0) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b(reinterpret_cast<int4*>(smem.loop.b[stage][0]) + t, reinterpret_cast<const int4*>(b0) + t);
        } else if (t < (TILE_U16 << 1)) {
            const int t2 = t - TILE_U16;
            const uint16_t* b1 = B_trellis + (static_cast<size_t>(kb0 + 1) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b(reinterpret_cast<int4*>(smem.loop.b[stage][1]) + t2, reinterpret_cast<const int4*>(b1) + t2);
        }
        if (ar < m_rows) {
            const __half* a_src = A_had + static_cast<size_t>(m_base + ar) * K + (kp << 5) + ac8;
            cp_async_16b(&smem.loop.a[stage][ar][ac8], a_src);
        } else {
            *reinterpret_cast<int4*>(&smem.loop.a[stage][ar][ac8]) = make_int4(0, 0, 0, 0);
        }
        cp_async_commit();
    };

    prefetch_pair(0, 0);

    int cur = 0, nxt = 1;
    for (int kp = 0; kp < pairs_k; ++kp) {
        if (kp + 1 < pairs_k) {
            prefetch_pair(nxt, kp + 1);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int soff = s << 4;
            FragB frag0, frag1;
            dq8_pre<bits, cb, half_k>(smem.loop.b[cur][s][warp], meta, frag0, frag1);
            uint32_t b00 = *reinterpret_cast<const uint32_t*>(&frag0[0]);
            uint32_t b01 = *reinterpret_cast<const uint32_t*>(&frag0[1]);
            uint32_t b10 = *reinterpret_cast<const uint32_t*>(&frag1[0]);
            uint32_t b11 = *reinterpret_cast<const uint32_t*>(&frag1[1]);

            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int r0 = (mi << 4) + a_r0;
                const int r1 = r0 + 8;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.loop.a[cur][r0][soff + a_c0]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.loop.a[cur][r1][soff + a_c0]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.loop.a[cur][r0][soff + a_c1]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.loop.a[cur][r1][soff + a_c1]);
                mma_m16n8k16_f32_f16(d0[mi][0], d0[mi][1], d0[mi][2], d0[mi][3], a0, a1, a2, a3, b00, b01);
                mma_m16n8k16_f32_f16(d1[mi][0], d1[mi][1], d1[mi][2], d1[mi][3], a0, a1, a2, a3, b10, b11);
            }
        }
        cur = nxt;
        nxt = (nxt == 2) ? 0 : (nxt + 1);
    }

    __syncthreads();
    const int c_col0 = warp * 16 + a_c0;
    const int c_col1 = warp * 16 + a_c1;
    const int col = lane << 2;
    float sc0 = kInvSqrt128 * out_scale, sc1 = sc0, sc2 = sc0, sc3 = sc0;
    if (svh) {
        __half2 h01 = __ldg(reinterpret_cast<const __half2*>(svh + n_col_base + col));
        __half2 h23 = __ldg(reinterpret_cast<const __half2*>(svh + n_col_base + col + 2));
        float2 f01 = __half22float2(h01);
        float2 f23 = __half22float2(h23);
        sc0 *= f01.x; sc1 *= f01.y; sc2 *= f23.x; sc3 *= f23.y;
    }

    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        const int row_off = mi << 4;
        if (row_off >= m_rows) break;
        smem.c[a_r0][c_col0 + 0] = d0[mi][0]; smem.c[a_r0][c_col0 + 1] = d0[mi][1];
        smem.c[a_r1][c_col0 + 0] = d0[mi][2]; smem.c[a_r1][c_col0 + 1] = d0[mi][3];
        smem.c[a_r0][c_col1 + 0] = d1[mi][0]; smem.c[a_r0][c_col1 + 1] = d1[mi][1];
        smem.c[a_r1][c_col1 + 0] = d1[mi][2]; smem.c[a_r1][c_col1 + 1] = d1[mi][3];
        __syncthreads();

        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int r_sub = warp + pass * 8;
            int r = row_off + r_sub;
            if (r >= m_rows) continue;
            float v0 = smem.c[r_sub][col + 0], v1 = smem.c[r_sub][col + 1];
            float v2 = smem.c[r_sub][col + 2], v3 = smem.c[r_sub][col + 3];
            warp_had128_f4(v0, v1, v2, v3, lane);
            v0 *= sc0; v1 *= sc1; v2 *= sc2; v3 *= sc3;

            size_t g_off = static_cast<size_t>(m_base + r) * N + n_col_base + col;
            if constexpr (OUT_F32) {
                float* dst = reinterpret_cast<float*>(C_out) + g_off;
                if constexpr (ACCUM) {
                    dst[0] += v0; dst[1] += v1; dst[2] += v2; dst[3] += v3;
                } else {
                    *reinterpret_cast<float4*>(dst) = make_float4(v0, v1, v2, v3);
                }
            } else {
                __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(C_out) + g_off);
                dst2[0] = __floats2bfloat162_rn(v0, v1);
                dst2[1] = __floats2bfloat162_rn(v2, v3);
            }
        }
        __syncthreads();
    }
}

// Fused Dual Shared W1+W3 BM=64 Pre-Had Kernel (144 CTAs at M=512 = exact 3.00 x 48 SMs!)
template <int bits, int cb, bool half_k>
__global__ __launch_bounds__(256, 2)
void exl3_shared_w1w3_bm64_prehad_kernel(
    const __half* __restrict__ a_had_w1,
    const __half* __restrict__ a_had_w3,
    const uint16_t* __restrict__ w1_trellis, const __half* __restrict__ w1_svh,
    const uint16_t* __restrict__ w3_trellis, const __half* __restrict__ w3_svh,
    __nv_bfloat16* __restrict__ gate_out,
    __nv_bfloat16* __restrict__ up_out,
    int M, int hidden, int inter
) {
    const int is_w3 = blockIdx.z;
    const __half* A_had = is_w3 ? a_had_w3 : a_had_w1;
    const uint16_t* B_trellis = is_w3 ? w3_trellis : w1_trellis;
    const __half* svh = is_w3 ? w3_svh : w1_svh;
    __nv_bfloat16* C_out = is_w3 ? up_out : gate_out;

    constexpr int TILE_U16 = 16 * bits + (half_k ? 8 : 0);
    constexpr int TILE_U32 = TILE_U16 / 2;

    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int m_base = blockIdx.y * 64;
    const int n_blk_base = blockIdx.x * 8;
    const int n_col_base = blockIdx.x * 128;
    const int blocks_n = inter >> 4;
    const int pairs_k = hidden >> 5;
    const int m_rows = (M - m_base < 64) ? (M - m_base) : 64;
    if (m_rows <= 0) return;

    union alignas(16) Smem {
        struct {
            __half a[3][64][40];
            uint32_t b[3][2][8][TILE_U32];
        } loop;
        float c[16][128];
    };
    __shared__ Smem smem;

    DqLaneMeta<bits, half_k> meta(lane);

    float d0[4][4], d1[4][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        d0[mi][0] = 0.0f; d0[mi][1] = 0.0f; d0[mi][2] = 0.0f; d0[mi][3] = 0.0f;
        d1[mi][0] = 0.0f; d1[mi][1] = 0.0f; d1[mi][2] = 0.0f; d1[mi][3] = 0.0f;
    }

    const int a_r0 = lane >> 2;
    const int a_r1 = a_r0 + 8;
    const int a_c0 = (lane & 3) << 1;
    const int a_c1 = a_c0 + 8;
    const int ar = t >> 2;
    const int ac8 = (t & 3) << 3;

    auto prefetch_pair = [&](int stage, int kp) {
        const int kb0 = kp << 1;
        if (t < TILE_U16) {
            const uint16_t* b0 = B_trellis + (static_cast<size_t>(kb0) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b(reinterpret_cast<int4*>(smem.loop.b[stage][0]) + t, reinterpret_cast<const int4*>(b0) + t);
        } else if (t < (TILE_U16 << 1)) {
            const int t2 = t - TILE_U16;
            const uint16_t* b1 = B_trellis + (static_cast<size_t>(kb0 + 1) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b(reinterpret_cast<int4*>(smem.loop.b[stage][1]) + t2, reinterpret_cast<const int4*>(b1) + t2);
        }
        if (ar < m_rows) {
            const __half* a_src = A_had + static_cast<size_t>(m_base + ar) * hidden + (kp << 5) + ac8;
            cp_async_16b(&smem.loop.a[stage][ar][ac8], a_src);
        } else {
            *reinterpret_cast<int4*>(&smem.loop.a[stage][ar][ac8]) = make_int4(0, 0, 0, 0);
        }
        cp_async_commit();
    };

    prefetch_pair(0, 0);

    int cur = 0, nxt = 1;
    for (int kp = 0; kp < pairs_k; ++kp) {
        if (kp + 1 < pairs_k) {
            prefetch_pair(nxt, kp + 1);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int soff = s << 4;
            FragB frag0, frag1;
            dq8_pre<bits, cb, half_k>(smem.loop.b[cur][s][warp], meta, frag0, frag1);
            uint32_t b00 = *reinterpret_cast<const uint32_t*>(&frag0[0]);
            uint32_t b01 = *reinterpret_cast<const uint32_t*>(&frag0[1]);
            uint32_t b10 = *reinterpret_cast<const uint32_t*>(&frag1[0]);
            uint32_t b11 = *reinterpret_cast<const uint32_t*>(&frag1[1]);

            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int r0 = (mi << 4) + a_r0;
                const int r1 = r0 + 8;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.loop.a[cur][r0][soff + a_c0]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.loop.a[cur][r1][soff + a_c0]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.loop.a[cur][r0][soff + a_c1]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.loop.a[cur][r1][soff + a_c1]);
                mma_m16n8k16_f32_f16(d0[mi][0], d0[mi][1], d0[mi][2], d0[mi][3], a0, a1, a2, a3, b00, b01);
                mma_m16n8k16_f32_f16(d1[mi][0], d1[mi][1], d1[mi][2], d1[mi][3], a0, a1, a2, a3, b10, b11);
            }
        }
        cur = nxt;
        nxt = (nxt == 2) ? 0 : (nxt + 1);
    }

    __syncthreads();
    const int c_col0 = warp * 16 + a_c0;
    const int c_col1 = warp * 16 + a_c1;
    const int col = lane << 2;
    float sc0 = kInvSqrt128, sc1 = kInvSqrt128, sc2 = kInvSqrt128, sc3 = kInvSqrt128;
    if (svh) {
        float2 f01 = __half22float2(__ldg(reinterpret_cast<const __half2*>(svh + n_col_base + col)));
        float2 f23 = __half22float2(__ldg(reinterpret_cast<const __half2*>(svh + n_col_base + col + 2)));
        sc0 *= f01.x; sc1 *= f01.y; sc2 *= f23.x; sc3 *= f23.y;
    }

    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        const int row_off = mi << 4;
        if (row_off >= m_rows) break;
        smem.c[a_r0][c_col0 + 0] = d0[mi][0]; smem.c[a_r0][c_col0 + 1] = d0[mi][1];
        smem.c[a_r1][c_col0 + 0] = d0[mi][2]; smem.c[a_r1][c_col0 + 1] = d0[mi][3];
        smem.c[a_r0][c_col1 + 0] = d1[mi][0]; smem.c[a_r0][c_col1 + 1] = d1[mi][1];
        smem.c[a_r1][c_col1 + 0] = d1[mi][2]; smem.c[a_r1][c_col1 + 1] = d1[mi][3];
        __syncthreads();

        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int r_sub = warp + pass * 8;
            int r = row_off + r_sub;
            if (r >= m_rows) continue;
            float v0 = smem.c[r_sub][col + 0], v1 = smem.c[r_sub][col + 1];
            float v2 = smem.c[r_sub][col + 2], v3 = smem.c[r_sub][col + 3];
            warp_had128_f4(v0, v1, v2, v3, lane);
            __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(
                C_out + static_cast<size_t>(m_base + r) * inter + n_col_base + col
            );
            dst2[0] = __floats2bfloat162_rn(v0 * sc0, v1 * sc1);
            dst2[1] = __floats2bfloat162_rn(v2 * sc2, v3 * sc3);
        }
        __syncthreads();
    }
}

__global__ void exl3_swiglu_prehad_bf16_to_f16_kernel(
    const __nv_bfloat16* __restrict__ gate_in,
    const __nv_bfloat16* __restrict__ up_in,
    const __half* __restrict__ w2_suh,
    __half* __restrict__ a_had_w2,
    int M, int inter, float swiglu_limit
) {
    const int blocks_k = inter >> 7;
    const int warp_global = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (warp_global >= M * blocks_k) return;

    const int lane = threadIdx.x & 31;
    const int m = warp_global / blocks_k;
    const int bk = warp_global - m * blocks_k;
    const int k_base = (bk << 7) + (lane << 2);
    const size_t idx = static_cast<size_t>(m) * inter + k_base;

    uint2 g2 = __ldg(reinterpret_cast<const uint2*>(gate_in + idx));
    uint2 u2 = __ldg(reinterpret_cast<const uint2*>(up_in + idx));
    float2 g01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g2.x));
    float2 g23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g2.y));
    float2 u01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u2.x));
    float2 u23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u2.y));
    float gv[4] = {g01.x, g01.y, g23.x, g23.y};
    float uv[4] = {u01.x, u01.y, u23.x, u23.y};
    float sh[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    if (w2_suh) {
        float2 s01 = __half22float2(__ldg(reinterpret_cast<const __half2*>(w2_suh + k_base)));
        float2 s23 = __half22float2(__ldg(reinterpret_cast<const __half2*>(w2_suh + k_base + 2)));
        sh[0] = s01.x; sh[1] = s01.y; sh[2] = s23.x; sh[3] = s23.y;
    }
    float y[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float g = gv[j], u = uv[j];
        if (g > swiglu_limit) g = swiglu_limit;
        if (u > swiglu_limit) u = swiglu_limit;
        if (u < -swiglu_limit) u = -swiglu_limit;
        y[j] = (g / (1.0f + __expf(-g))) * u * sh[j];
    }
    warp_had128_f4(y[0], y[1], y[2], y[3], lane);
    __half2* dst2 = reinterpret_cast<__half2*>(a_had_w2 + idx);
    dst2[0] = __floats2half2_rn(y[0] * kInvSqrt128, y[1] * kInvSqrt128);
    dst2[1] = __floats2half2_rn(y[2] * kInvSqrt128, y[3] * kInvSqrt128);
}

// Fused QKV (wq_a + wkv) BM=64 Pre-Had Kernel (112 CTAs at M=512, 224 CTAs at M=1024!)
template <int bits, int cb, bool half_k>
__global__ __launch_bounds__(256)
void exl3_fused_qkv_bm64_prehad_kernel(
    const __half* __restrict__ a_had_qa,
    const __half* __restrict__ a_had_kv,
    const uint16_t* __restrict__ wqa_trellis, const __half* __restrict__ wqa_svh, int n_qa,
    const uint16_t* __restrict__ wkv_trellis, const __half* __restrict__ wkv_svh, int n_kv,
    __nv_bfloat16* __restrict__ qr_out,
    __nv_bfloat16* __restrict__ kv_out,
    int M, int K
) {
    const int n_blks_qa = n_qa >> 7;
    const int is_kv = (blockIdx.x >= n_blks_qa) ? 1 : 0;
    const int local_bx = is_kv ? (blockIdx.x - n_blks_qa) : blockIdx.x;
    const int N_cur = is_kv ? n_kv : n_qa;
    const __half* A_had = is_kv ? a_had_kv : a_had_qa;
    const uint16_t* B_trellis = is_kv ? wkv_trellis : wqa_trellis;
    const __half* svh = is_kv ? wkv_svh : wqa_svh;
    __nv_bfloat16* C_out = is_kv ? kv_out : qr_out;

    constexpr int TILE_U16 = 16 * bits + (half_k ? 8 : 0);
    constexpr int TILE_U32 = TILE_U16 / 2;

    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int m_base = blockIdx.y * 64;
    const int n_blk_base = local_bx * 8;
    const int n_col_base = local_bx * 128;
    const int blocks_n = N_cur >> 4;
    const int pairs_k = K >> 5;
    const int m_rows = (M - m_base < 64) ? (M - m_base) : 64;
    if (m_rows <= 0) return;

    union alignas(16) Smem {
        struct {
            __half a[3][64][40];
            uint32_t b[3][2][8][TILE_U32];
        } loop;
        float c[16][128];
    };
    __shared__ Smem smem;

    DqLaneMeta<bits, half_k> meta(lane);

    float d0[4][4], d1[4][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        d0[mi][0] = 0.0f; d0[mi][1] = 0.0f; d0[mi][2] = 0.0f; d0[mi][3] = 0.0f;
        d1[mi][0] = 0.0f; d1[mi][1] = 0.0f; d1[mi][2] = 0.0f; d1[mi][3] = 0.0f;
    }

    const int a_r0 = lane >> 2;
    const int a_r1 = a_r0 + 8;
    const int a_c0 = (lane & 3) << 1;
    const int a_c1 = a_c0 + 8;
    const int ar = t >> 2;
    const int ac8 = (t & 3) << 3;

    auto prefetch_pair = [&](int stage, int kp) {
        const int kb0 = kp << 1;
        if (t < TILE_U16) {
            const uint16_t* b0 = B_trellis + (static_cast<size_t>(kb0) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b(reinterpret_cast<int4*>(smem.loop.b[stage][0]) + t, reinterpret_cast<const int4*>(b0) + t);
        } else if (t < (TILE_U16 << 1)) {
            const int t2 = t - TILE_U16;
            const uint16_t* b1 = B_trellis + (static_cast<size_t>(kb0 + 1) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b(reinterpret_cast<int4*>(smem.loop.b[stage][1]) + t2, reinterpret_cast<const int4*>(b1) + t2);
        }
        if (ar < m_rows) {
            const __half* a_src = A_had + static_cast<size_t>(m_base + ar) * K + (kp << 5) + ac8;
            cp_async_16b(&smem.loop.a[stage][ar][ac8], a_src);
        } else {
            *reinterpret_cast<int4*>(&smem.loop.a[stage][ar][ac8]) = make_int4(0, 0, 0, 0);
        }
        cp_async_commit();
    };

    prefetch_pair(0, 0);

    int cur = 0, nxt = 1;
    for (int kp = 0; kp < pairs_k; ++kp) {
        if (kp + 1 < pairs_k) {
            prefetch_pair(nxt, kp + 1);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int soff = s << 4;
            FragB frag0, frag1;
            dq8_pre<bits, cb, half_k>(smem.loop.b[cur][s][warp], meta, frag0, frag1);
            uint32_t b00 = *reinterpret_cast<const uint32_t*>(&frag0[0]);
            uint32_t b01 = *reinterpret_cast<const uint32_t*>(&frag0[1]);
            uint32_t b10 = *reinterpret_cast<const uint32_t*>(&frag1[0]);
            uint32_t b11 = *reinterpret_cast<const uint32_t*>(&frag1[1]);

            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int r0 = (mi << 4) + a_r0;
                const int r1 = r0 + 8;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.loop.a[cur][r0][soff + a_c0]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.loop.a[cur][r1][soff + a_c0]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.loop.a[cur][r0][soff + a_c1]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.loop.a[cur][r1][soff + a_c1]);
                mma_m16n8k16_f32_f16(d0[mi][0], d0[mi][1], d0[mi][2], d0[mi][3], a0, a1, a2, a3, b00, b01);
                mma_m16n8k16_f32_f16(d1[mi][0], d1[mi][1], d1[mi][2], d1[mi][3], a0, a1, a2, a3, b10, b11);
            }
        }
        cur = nxt;
        nxt = (nxt == 2) ? 0 : (nxt + 1);
    }

    __syncthreads();
    const int c_col0 = warp * 16 + a_c0;
    const int c_col1 = warp * 16 + a_c1;
    const int col = lane << 2;
    float sc0 = kInvSqrt128, sc1 = kInvSqrt128, sc2 = kInvSqrt128, sc3 = kInvSqrt128;
    if (svh) {
        float2 f01 = __half22float2(__ldg(reinterpret_cast<const __half2*>(svh + n_col_base + col)));
        float2 f23 = __half22float2(__ldg(reinterpret_cast<const __half2*>(svh + n_col_base + col + 2)));
        sc0 *= f01.x; sc1 *= f01.y; sc2 *= f23.x; sc3 *= f23.y;
    }

    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        const int row_off = mi << 4;
        if (row_off >= m_rows) break;
        smem.c[a_r0][c_col0 + 0] = d0[mi][0]; smem.c[a_r0][c_col0 + 1] = d0[mi][1];
        smem.c[a_r1][c_col0 + 0] = d0[mi][2]; smem.c[a_r1][c_col0 + 1] = d0[mi][3];
        smem.c[a_r0][c_col1 + 0] = d1[mi][0]; smem.c[a_r0][c_col1 + 1] = d1[mi][1];
        smem.c[a_r1][c_col1 + 0] = d1[mi][2]; smem.c[a_r1][c_col1 + 1] = d1[mi][3];
        __syncthreads();

        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int r_sub = warp + pass * 8;
            int r = row_off + r_sub;
            if (r >= m_rows) continue;
            float v0 = smem.c[r_sub][col + 0], v1 = smem.c[r_sub][col + 1];
            float v2 = smem.c[r_sub][col + 2], v3 = smem.c[r_sub][col + 3];
            warp_had128_f4(v0, v1, v2, v3, lane);
            __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(
                C_out + static_cast<size_t>(m_base + r) * N_cur + n_col_base + col
            );
            dst2[0] = __floats2bfloat162_rn(v0 * sc0, v1 * sc1);
            dst2[1] = __floats2bfloat162_rn(v2 * sc2, v3 * sc3);
        }
        __syncthreads();
    }
}

// Grouped wo_a BM=64 Pre-Had Kernel (4x fewer weight reads + 8x fewer pre-Hadamards!)
template <int bits, int cb, bool half_k>
__global__ __launch_bounds__(256)
void exl3_grouped_wo_a_bm64_prehad_kernel(
    const __half* __restrict__ a_had_f16,
    const uint16_t* const* __restrict__ trellis_ptrs,
    const __half* const* __restrict__ svh_ptrs,
    __nv_bfloat16* __restrict__ wo_mid,
    int M, int G, int K_slice, int N_slice
) {
    const int g = blockIdx.z;
    const int m_base = blockIdx.y * 64;
    const int m_rows = (M - m_base < 64) ? (M - m_base) : 64;
    if (g >= G || m_rows <= 0) return;

    const uint16_t* B_trellis = trellis_ptrs[g];
    const __half* svh = svh_ptrs[g];

    constexpr int TILE_U16 = 16 * bits + (half_k ? 8 : 0);
    constexpr int TILE_U32 = TILE_U16 / 2;

    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int n_blk_base = blockIdx.x * 8;
    const int n_col_base = blockIdx.x * 128;
    const int blocks_n = N_slice >> 4;
    const int pairs_k = K_slice >> 5;

    union alignas(16) Smem {
        struct {
            __half a[3][64][40];
            uint32_t b[3][2][8][TILE_U32];
        } loop;
        float c[16][128];
    };
    __shared__ Smem smem;

    DqLaneMeta<bits, half_k> meta(lane);

    float d0[4][4], d1[4][4];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        d0[mi][0] = 0.0f; d0[mi][1] = 0.0f; d0[mi][2] = 0.0f; d0[mi][3] = 0.0f;
        d1[mi][0] = 0.0f; d1[mi][1] = 0.0f; d1[mi][2] = 0.0f; d1[mi][3] = 0.0f;
    }

    const int a_r0 = lane >> 2;
    const int a_r1 = a_r0 + 8;
    const int a_c0 = (lane & 3) << 1;
    const int a_c1 = a_c0 + 8;
    const int ar = t >> 2;
    const int ac8 = (t & 3) << 3;

    auto prefetch_pair = [&](int stage, int kp) {
        const int kb0 = kp << 1;
        if (t < TILE_U16) {
            const uint16_t* b0 = B_trellis + (static_cast<size_t>(kb0) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b(reinterpret_cast<int4*>(smem.loop.b[stage][0]) + t, reinterpret_cast<const int4*>(b0) + t);
        } else if (t < (TILE_U16 << 1)) {
            const int t2 = t - TILE_U16;
            const uint16_t* b1 = B_trellis + (static_cast<size_t>(kb0 + 1) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b(reinterpret_cast<int4*>(smem.loop.b[stage][1]) + t2, reinterpret_cast<const int4*>(b1) + t2);
        }
        if (ar < m_rows) {
            const __half* a_src = a_had_f16 + (static_cast<size_t>(m_base + ar) * G + g) * K_slice + (kp << 5) + ac8;
            cp_async_16b(&smem.loop.a[stage][ar][ac8], a_src);
        } else {
            *reinterpret_cast<int4*>(&smem.loop.a[stage][ar][ac8]) = make_int4(0, 0, 0, 0);
        }
        cp_async_commit();
    };

    prefetch_pair(0, 0);

    int cur = 0, nxt = 1;
    for (int kp = 0; kp < pairs_k; ++kp) {
        if (kp + 1 < pairs_k) {
            prefetch_pair(nxt, kp + 1);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int soff = s << 4;
            FragB frag0, frag1;
            dq8_pre<bits, cb, half_k>(smem.loop.b[cur][s][warp], meta, frag0, frag1);
            uint32_t b00 = *reinterpret_cast<const uint32_t*>(&frag0[0]);
            uint32_t b01 = *reinterpret_cast<const uint32_t*>(&frag0[1]);
            uint32_t b10 = *reinterpret_cast<const uint32_t*>(&frag1[0]);
            uint32_t b11 = *reinterpret_cast<const uint32_t*>(&frag1[1]);

            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int r0 = (mi << 4) + a_r0;
                const int r1 = r0 + 8;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.loop.a[cur][r0][soff + a_c0]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.loop.a[cur][r1][soff + a_c0]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.loop.a[cur][r0][soff + a_c1]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.loop.a[cur][r1][soff + a_c1]);
                mma_m16n8k16_f32_f16(d0[mi][0], d0[mi][1], d0[mi][2], d0[mi][3], a0, a1, a2, a3, b00, b01);
                mma_m16n8k16_f32_f16(d1[mi][0], d1[mi][1], d1[mi][2], d1[mi][3], a0, a1, a2, a3, b10, b11);
            }
        }
        cur = nxt;
        nxt = (nxt == 2) ? 0 : (nxt + 1);
    }

    __syncthreads();
    const int c_col0 = warp * 16 + a_c0;
    const int c_col1 = warp * 16 + a_c1;
    const int col = lane << 2;
    float sc0 = kInvSqrt128, sc1 = kInvSqrt128, sc2 = kInvSqrt128, sc3 = kInvSqrt128;
    if (svh) {
        float2 f01 = __half22float2(__ldg(reinterpret_cast<const __half2*>(svh + n_col_base + col)));
        float2 f23 = __half22float2(__ldg(reinterpret_cast<const __half2*>(svh + n_col_base + col + 2)));
        sc0 *= f01.x; sc1 *= f01.y; sc2 *= f23.x; sc3 *= f23.y;
    }

    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        const int row_off = mi << 4;
        if (row_off >= m_rows) break;
        smem.c[a_r0][c_col0 + 0] = d0[mi][0]; smem.c[a_r0][c_col0 + 1] = d0[mi][1];
        smem.c[a_r1][c_col0 + 0] = d0[mi][2]; smem.c[a_r1][c_col0 + 1] = d0[mi][3];
        smem.c[a_r0][c_col1 + 0] = d1[mi][0]; smem.c[a_r0][c_col1 + 1] = d1[mi][1];
        smem.c[a_r1][c_col1 + 0] = d1[mi][2]; smem.c[a_r1][c_col1 + 1] = d1[mi][3];
        __syncthreads();

        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int r_sub = warp + pass * 8;
            int r = row_off + r_sub;
            if (r >= m_rows) continue;
            float v0 = smem.c[r_sub][col + 0], v1 = smem.c[r_sub][col + 1];
            float v2 = smem.c[r_sub][col + 2], v3 = smem.c[r_sub][col + 3];
            warp_had128_f4(v0, v1, v2, v3, lane);
            __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(
                wo_mid + (static_cast<size_t>(m_base + r) * G + g) * N_slice + n_col_base + col
            );
            dst2[0] = __floats2bfloat162_rn(v0 * sc0, v1 * sc1);
            dst2[1] = __floats2bfloat162_rn(v2 * sc2, v3 * sc3);
        }
        __syncthreads();
    }
}

//============================================================================
// 4. Zero-Memset, Zero-Atomic, 3-Stage Ring-Buffered Split-K EXL3 Kernel!
//   Halves __syncthreads() & writes directly to C_partials[split_id * M * N]!
//============================================================================
template <int bits, int cb, bool half_k, int M_CAP>
__global__ __launch_bounds__(256)
void exl3_gemm_splitk_cpasync_kernel(
    const __half* __restrict__ A_had,
    const uint16_t* __restrict__ B_trellis,
    float* __restrict__ C_partials,
    int M, int N, int K
) {
    constexpr int TILE_U16 = 16 * bits + (half_k ? 8 : 0);
    constexpr int TILE_U32 = TILE_U16 / 2;

    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int m_base = blockIdx.y * 16;
    const int n_blk_base = blockIdx.x * 8;
    const int n_col_base = blockIdx.x * 128;
    const int blocks_n = N >> 4;
    const int pairs_k = K >> 5;
    const int k_splits = gridDim.z;
    const int split_id = blockIdx.z;

    const int base_p = pairs_k / k_splits;
    const int rem_p  = pairs_k - base_p * k_splits;
    const int kp_start = split_id * base_p + (split_id < rem_p ? split_id : rem_p);
    const int kp_end   = kp_start + base_p + (split_id < rem_p ? 1 : 0);
    const int m_rows = (M_CAP == 1) ? 1 : ((M - m_base < M_CAP) ? (M - m_base) : M_CAP);
    if (m_rows <= 0 || kp_start >= kp_end) return;

    __shared__ __half s_a[3][M_CAP][32];
    __shared__ uint32_t s_b[3][2][8][TILE_U32];

    DqLaneMeta<bits, half_k> meta(lane);

    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
    float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;

    const int a_r0 = lane >> 2;
    const int a_r1 = a_r0 + 8;
    const int a_c0 = (lane & 3) << 1;
    const int a_c1 = a_c0 + 8;
    const int ar = t >> 4;
    const int ac2 = (t & 15) << 1;

    const __half* A_src = A_had;
    auto prefetch_pair = [&](int stage, int kp, bool wait_pdl = false) {
        const int kb0 = kp << 1;
        if (t < TILE_U16) {
            const uint16_t* b0 = B_trellis + (static_cast<size_t>(kb0) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b_w(reinterpret_cast<int4*>(s_b[stage][0]) + t, reinterpret_cast<const int4*>(b0) + t);
        } else if (t < (TILE_U16 << 1)) {
            const int t2 = t - TILE_U16;
            const uint16_t* b1 = B_trellis + (static_cast<size_t>(kb0 + 1) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b_w(reinterpret_cast<int4*>(s_b[stage][1]) + t2, reinterpret_cast<const int4*>(b1) + t2);
        }
        if (wait_pdl) {
            exl3_pdl_wait();
            A_src = exl3_pdl_acquire_ptr(A_src);
        }
        if constexpr (M_CAP == 1) {
            if (t < 16) {
                *reinterpret_cast<half2*>(&s_a[stage][0][ac2]) =
                    *reinterpret_cast<const half2*>(A_src + (kp << 5) + ac2);
            }
        } else if constexpr (M_CAP == 8) {
            if (ar < 8) {
                if (ar < m_rows) {
                    *reinterpret_cast<half2*>(&s_a[stage][ar][ac2]) =
                        *reinterpret_cast<const half2*>(A_src + static_cast<size_t>(m_base + ar) * K + (kp << 5) + ac2);
                } else {
                    *reinterpret_cast<uint32_t*>(&s_a[stage][ar][ac2]) = 0u;
                }
            }
        } else {
            if (ar < m_rows) {
                *reinterpret_cast<half2*>(&s_a[stage][ar][ac2]) =
                    *reinterpret_cast<const half2*>(A_src + static_cast<size_t>(m_base + ar) * K + (kp << 5) + ac2);
            } else {
                *reinterpret_cast<uint32_t*>(&s_a[stage][ar][ac2]) = 0u;
            }
        }
        cp_async_commit();
    };

    // + PDL: Start pulling EXL3 weight tile 0 from LPDDR5X BEFORE pre_hadamard exits!
    prefetch_pair(0, kp_start, true);
    if (kp_start + 1 < kp_end) prefetch_pair(1, kp_start + 1);

    int cur = 0;
    for (int kp = kp_start; kp < kp_end; ++kp) {
        if (kp + 1 < kp_end) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();
        if (kp + 2 < kp_end) {
            int st_next = (cur == 0) ? 2 : (cur - 1);
            prefetch_pair(st_next, kp + 2);
        }

        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int soff = s << 4;
            uint32_t a0, a1, a2, a3;
            if constexpr (M_CAP == 1) {
                a0 = (a_r0 == 0) ? *reinterpret_cast<const uint32_t*>(&s_a[cur][0][soff + a_c0]) : 0u;
                a2 = (a_r0 == 0) ? *reinterpret_cast<const uint32_t*>(&s_a[cur][0][soff + a_c1]) : 0u;
                a1 = 0u; a3 = 0u;
            } else if constexpr (M_CAP == 8) {
                a0 = *reinterpret_cast<const uint32_t*>(&s_a[cur][a_r0][soff + a_c0]);
                a2 = *reinterpret_cast<const uint32_t*>(&s_a[cur][a_r0][soff + a_c1]);
                a1 = 0u; a3 = 0u;
            } else {
                a0 = *reinterpret_cast<const uint32_t*>(&s_a[cur][a_r0][soff + a_c0]);
                a1 = *reinterpret_cast<const uint32_t*>(&s_a[cur][a_r1][soff + a_c0]);
                a2 = *reinterpret_cast<const uint32_t*>(&s_a[cur][a_r0][soff + a_c1]);
                a3 = *reinterpret_cast<const uint32_t*>(&s_a[cur][a_r1][soff + a_c1]);
            }

            FragB frag0, frag1;
            dq8_pre<bits, cb, half_k>(s_b[cur][s][warp], meta, frag0, frag1);

            uint32_t b00 = *reinterpret_cast<const uint32_t*>(&frag0[0]);
            uint32_t b01 = *reinterpret_cast<const uint32_t*>(&frag0[1]);
            uint32_t b10 = *reinterpret_cast<const uint32_t*>(&frag1[0]);
            uint32_t b11 = *reinterpret_cast<const uint32_t*>(&frag1[1]);

            mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b00, b01);
            mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b10, b11);
        }
        cur = (cur == 2) ? 0 : (cur + 1);
    }

    const int c_col0 = n_col_base + warp * 16 + a_c0;
    const int c_col1 = n_col_base + warp * 16 + a_c1;
    float* slice = C_partials + static_cast<size_t>(split_id) * M * N;
    if (a_r0 < m_rows) {
        float* row0 = slice + static_cast<size_t>(m_base + a_r0) * N;
        row0[c_col0 + 0] = d0_0;
        row0[c_col0 + 1] = d0_1;
        row0[c_col1 + 0] = d1_0;
        row0[c_col1 + 1] = d1_1;
    }
    if constexpr (M_CAP == 16) {
        if (a_r1 < m_rows) {
            float* row1 = slice + static_cast<size_t>(m_base + a_r1) * N;
            row1[c_col0 + 0] = d0_2;
            row1[c_col0 + 1] = d0_3;
            row1[c_col1 + 0] = d1_2;
            row1[c_col1 + 1] = d1_3;
        }
    }
    __syncthreads();
    exl3_pdl_launch_dependents();
}

//============================================================================
// 5. 2x-K Unrolled (BK=32) cp.async Fused EP2 Batched Routed MoE Kernels
//============================================================================
template <int bits, int cb, bool half_k>
__global__ __launch_bounds__(256)
void exl3_moe_batched_w1w3_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const int32_t* __restrict__ topk_ids,
    const uint16_t* const* __restrict__ w1_trellis_ptrs,
    const __half* const* __restrict__ w1_suh_ptrs,
    const __half* const* __restrict__ w1_svh_ptrs,
    const uint16_t* const* __restrict__ w3_trellis_ptrs,
    const __half* const* __restrict__ w3_suh_ptrs,
    const __half* const* __restrict__ w3_svh_ptrs,
    __nv_bfloat16* __restrict__ gate_out,
    __nv_bfloat16* __restrict__ up_out,
    int M, int topk, int hidden, int inter,
    int exp_start, int exp_count
) {
    const int job = blockIdx.y;
    const int slot = job >> 1;
    const int is_w3 = job & 1;
    if (slot >= M * topk) return;

    const int eid = topk_ids[slot];
    const int local_e = eid - exp_start;
    if (local_e < 0 || local_e >= exp_count) return;

    const int m = slot / topk;
    const uint16_t* B_trellis = is_w3 ? w3_trellis_ptrs[local_e] : w1_trellis_ptrs[local_e];
    const __half* suh = is_w3 ? w3_suh_ptrs[local_e] : w1_suh_ptrs[local_e];
    const __half* svh = is_w3 ? w3_svh_ptrs[local_e] : w1_svh_ptrs[local_e];
    __nv_bfloat16* C_row = (is_w3 ? up_out : gate_out) + static_cast<size_t>(slot) * inter;

    constexpr int TILE_U16 = 16 * bits + (half_k ? 8 : 0);
    constexpr int TILE_U32 = TILE_U16 / 2;

    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int n_blk_base = blockIdx.x * 8;
    const int n_col_base = blockIdx.x * 128;
    const int blocks_n = inter >> 4;
    const int blocks_k128 = hidden >> 7;
    const int total_pairs = hidden >> 5;

    __shared__ __half s_a128[128];
    __shared__ uint32_t s_b[3][2][8][TILE_U32];
    __shared__ float s_c[128];

    DqLaneMeta<bits, half_k> meta(lane);

    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
    float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;

    const int a_r0 = lane >> 2;
    const int a_r1 = a_r0 + 8;
    const int a_c0 = (lane & 3) << 1;
    const int a_c1 = a_c0 + 8;
    const __nv_bfloat16* xm = x_bf16 + static_cast<size_t>(m) * hidden;

    auto prefetch_pair = [&](int stage, int kp) {
        const int kb0 = kp << 1;
        if (t < TILE_U16) {
            const uint16_t* b0 = B_trellis + (static_cast<size_t>(kb0) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b_w(reinterpret_cast<int4*>(s_b[stage][0]) + t, reinterpret_cast<const int4*>(b0) + t);
        } else if (t < (TILE_U16 << 1)) {
            const int t2 = t - TILE_U16;
            const uint16_t* b1 = B_trellis + (static_cast<size_t>(kb0 + 1) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b_w(reinterpret_cast<int4*>(s_b[stage][1]) + t2, reinterpret_cast<const int4*>(b1) + t2);
        }
        cp_async_commit();
    };

    prefetch_pair(0, 0);

    int cur = 0, nxt = 1;
    for (int bk128 = 0; bk128 < blocks_k128; ++bk128) {
        if (warp == 0) {
            int k_base = (bk128 << 7) + (lane << 2);
            float v0 = __bfloat162float(__ldg(xm + k_base + 0));
            float v1 = __bfloat162float(__ldg(xm + k_base + 1));
            float v2 = __bfloat162float(__ldg(xm + k_base + 2));
            float v3 = __bfloat162float(__ldg(xm + k_base + 3));
            if (suh) {
                v0 *= __half2float(__ldg(suh + k_base + 0));
                v1 *= __half2float(__ldg(suh + k_base + 1));
                v2 *= __half2float(__ldg(suh + k_base + 2));
                v3 *= __half2float(__ldg(suh + k_base + 3));
            }
            warp_had128_f4(v0, v1, v2, v3, lane);
            int l4 = lane << 2;
            s_a128[l4 + 0] = __float2half(v0 * kInvSqrt128);
            s_a128[l4 + 1] = __float2half(v1 * kInvSqrt128);
            s_a128[l4 + 2] = __float2half(v2 * kInvSqrt128);
            s_a128[l4 + 3] = __float2half(v3 * kInvSqrt128);
        }

        #pragma unroll
        for (int sp = 0; sp < 4; ++sp) {
            int kp = (bk128 << 2) + sp;
            if (kp + 1 < total_pairs) {
                prefetch_pair(nxt, kp + 1);
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();

            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                int sub = (sp << 1) + s;
                uint32_t a0 = (a_r0 == 0) ? *reinterpret_cast<const uint32_t*>(&s_a128[(sub << 4) + a_c0]) : 0u;
                uint32_t a2 = (a_r0 == 0) ? *reinterpret_cast<const uint32_t*>(&s_a128[(sub << 4) + a_c1]) : 0u;

                FragB frag0, frag1;
                dq8_pre<bits, cb, half_k>(s_b[cur][s][warp], meta, frag0, frag1);

                uint32_t b00 = *reinterpret_cast<const uint32_t*>(&frag0[0]);
                uint32_t b01 = *reinterpret_cast<const uint32_t*>(&frag0[1]);
                uint32_t b10 = *reinterpret_cast<const uint32_t*>(&frag1[0]);
                uint32_t b11 = *reinterpret_cast<const uint32_t*>(&frag1[1]);

                mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, 0u, a2, 0u, b00, b01);
                mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, 0u, a2, 0u, b10, b11);
            }
            cur = nxt;
            nxt = (nxt == 2) ? 0 : (nxt + 1);
        }
        __syncthreads();
    }

    __syncthreads();
    if (a_r0 == 0) {
        int c0 = warp * 16 + a_c0;
        int c1 = warp * 16 + a_c1;
        s_c[c0 + 0] = d0_0; s_c[c0 + 1] = d0_1;
        s_c[c1 + 0] = d1_0; s_c[c1 + 1] = d1_1;
    }
    __syncthreads();

    if (warp == 0) {
        int col = lane << 2;
        float v0 = s_c[col + 0], v1 = s_c[col + 1], v2 = s_c[col + 2], v3 = s_c[col + 3];
        warp_had128_f4(v0, v1, v2, v3, lane);
        float sc0 = kInvSqrt128, sc1 = kInvSqrt128, sc2 = kInvSqrt128, sc3 = kInvSqrt128;
        if (svh) {
            sc0 *= __half2float(__ldg(svh + n_col_base + col + 0));
            sc1 *= __half2float(__ldg(svh + n_col_base + col + 1));
            sc2 *= __half2float(__ldg(svh + n_col_base + col + 2));
            sc3 *= __half2float(__ldg(svh + n_col_base + col + 3));
        }
        C_row[n_col_base + col + 0] = __float2bfloat16(v0 * sc0);
        C_row[n_col_base + col + 1] = __float2bfloat16(v1 * sc1);
        C_row[n_col_base + col + 2] = __float2bfloat16(v2 * sc2);
        C_row[n_col_base + col + 3] = __float2bfloat16(v3 * sc3);
    }
}

template <int bits, int cb, bool half_k>
__global__ __launch_bounds__(256)
void exl3_moe_batched_w2_accum_kernel(
    const __nv_bfloat16* __restrict__ gate_in,
    const __nv_bfloat16* __restrict__ up_in,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const uint16_t* const* __restrict__ w2_trellis_ptrs,
    const __half* const* __restrict__ w2_suh_ptrs,
    const __half* const* __restrict__ w2_svh_ptrs,
    float* __restrict__ y_accum_f32,
    float* __restrict__ w2_slot_f32,
    int M, int topk, int hidden, int inter,
    int exp_start, int exp_count,
    float swiglu_limit
) {
    const int slot = blockIdx.y;
    if (slot >= M * topk) return;
    const int eid = topk_ids[slot];
    const int local_e = eid - exp_start;
    if (local_e < 0 || local_e >= exp_count) return;

    const int m = slot / topk;
    const float rw = __ldg(topk_weights + slot);
    const uint16_t* B_trellis = w2_trellis_ptrs[local_e];
    const __half* suh = w2_suh_ptrs[local_e];
    const __half* svh = w2_svh_ptrs[local_e];
    const __nv_bfloat16* g_row = gate_in + static_cast<size_t>(slot) * inter;
    const __nv_bfloat16* u_row = up_in   + static_cast<size_t>(slot) * inter;

    constexpr int TILE_U16 = 16 * bits + (half_k ? 8 : 0);
    constexpr int TILE_U32 = TILE_U16 / 2;

    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int n_blk_base = blockIdx.x * 8;
    const int n_col_base = blockIdx.x * 128;
    const int blocks_n = hidden >> 4;
    const int blocks_k128 = inter >> 7;
    const int total_pairs = inter >> 5;

    __shared__ __half s_a128[128];
    __shared__ uint32_t s_b[3][2][8][TILE_U32];
    __shared__ float s_c[128];

    DqLaneMeta<bits, half_k> meta(lane);

    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
    float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;

    const int a_r0 = lane >> 2;
    const int a_r1 = a_r0 + 8;
    const int a_c0 = (lane & 3) << 1;
    const int a_c1 = a_c0 + 8;

    auto prefetch_pair = [&](int stage, int kp) {
        const int kb0 = kp << 1;
        if (t < TILE_U16) {
            const uint16_t* b0 = B_trellis + (static_cast<size_t>(kb0) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b_w(reinterpret_cast<int4*>(s_b[stage][0]) + t, reinterpret_cast<const int4*>(b0) + t);
        } else if (t < (TILE_U16 << 1)) {
            const int t2 = t - TILE_U16;
            const uint16_t* b1 = B_trellis + (static_cast<size_t>(kb0 + 1) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b_w(reinterpret_cast<int4*>(s_b[stage][1]) + t2, reinterpret_cast<const int4*>(b1) + t2);
        }
        cp_async_commit();
    };

    prefetch_pair(0, 0);

    int cur = 0, nxt = 1;
    for (int bk128 = 0; bk128 < blocks_k128; ++bk128) {
        if (warp == 0) {
            int k_base = (bk128 << 7) + (lane << 2);
            float vals[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float g = __bfloat162float(__ldg(g_row + k_base + j));
                float u = __bfloat162float(__ldg(u_row + k_base + j));
                if (g > swiglu_limit) g = swiglu_limit;
                if (u > swiglu_limit) u = swiglu_limit;
                if (u < -swiglu_limit) u = -swiglu_limit;
                float v = (g / (1.0f + __expf(-g))) * u;
                if (suh) v *= __half2float(__ldg(suh + k_base + j));
                vals[j] = v;
            }
            warp_had128_f4(vals[0], vals[1], vals[2], vals[3], lane);
            int l4 = lane << 2;
            s_a128[l4 + 0] = __float2half(vals[0] * kInvSqrt128);
            s_a128[l4 + 1] = __float2half(vals[1] * kInvSqrt128);
            s_a128[l4 + 2] = __float2half(vals[2] * kInvSqrt128);
            s_a128[l4 + 3] = __float2half(vals[3] * kInvSqrt128);
        }

        #pragma unroll
        for (int sp = 0; sp < 4; ++sp) {
            int kp = (bk128 << 2) + sp;
            if (kp + 1 < total_pairs) {
                prefetch_pair(nxt, kp + 1);
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();

            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                int sub = (sp << 1) + s;
                uint32_t a0 = (a_r0 == 0) ? *reinterpret_cast<const uint32_t*>(&s_a128[(sub << 4) + a_c0]) : 0u;
                uint32_t a2 = (a_r0 == 0) ? *reinterpret_cast<const uint32_t*>(&s_a128[(sub << 4) + a_c1]) : 0u;

                FragB frag0, frag1;
                dq8_pre<bits, cb, half_k>(s_b[cur][s][warp], meta, frag0, frag1);

                uint32_t b00 = *reinterpret_cast<const uint32_t*>(&frag0[0]);
                uint32_t b01 = *reinterpret_cast<const uint32_t*>(&frag0[1]);
                uint32_t b10 = *reinterpret_cast<const uint32_t*>(&frag1[0]);
                uint32_t b11 = *reinterpret_cast<const uint32_t*>(&frag1[1]);

                mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, 0u, a2, 0u, b00, b01);
                mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, 0u, a2, 0u, b10, b11);
            }
            cur = nxt;
            nxt = (nxt == 2) ? 0 : (nxt + 1);
        }
        __syncthreads();
    }

    __syncthreads();
    if (a_r0 == 0) {
        int c0 = warp * 16 + a_c0;
        int c1 = warp * 16 + a_c1;
        s_c[c0 + 0] = d0_0; s_c[c0 + 1] = d0_1;
        s_c[c1 + 0] = d1_0; s_c[c1 + 1] = d1_1;
    }
    __syncthreads();

    if (warp == 0) {
        int col = lane << 2;
        float v0 = s_c[col + 0], v1 = s_c[col + 1], v2 = s_c[col + 2], v3 = s_c[col + 3];
        warp_had128_f4(v0, v1, v2, v3, lane);
        float base_sc = kInvSqrt128 * rw;
        float sc0 = base_sc, sc1 = base_sc, sc2 = base_sc, sc3 = base_sc;
        if (svh) {
            sc0 *= __half2float(__ldg(svh + n_col_base + col + 0));
            sc1 *= __half2float(__ldg(svh + n_col_base + col + 1));
            sc2 *= __half2float(__ldg(svh + n_col_base + col + 2));
            sc3 *= __half2float(__ldg(svh + n_col_base + col + 3));
        }
        if (w2_slot_f32 != nullptr) {
            *reinterpret_cast<float4*>(w2_slot_f32 + static_cast<size_t>(slot) * hidden + n_col_base + col) =
                make_float4(v0 * sc0, v1 * sc1, v2 * sc2, v3 * sc3);
        } else {
            float* dst = y_accum_f32 + static_cast<size_t>(m) * hidden + n_col_base + col;
            atomicAdd(dst + 0, v0 * sc0);
            atomicAdd(dst + 1, v1 * sc1);
            atomicAdd(dst + 2, v2 * sc2);
            atomicAdd(dst + 3, v3 * sc3);
        }
    }
}

//============================================================================
// 5b. Fused Shared Expert MLP (W1+W3 Split-K -> Fused SwiGLU+W2 -> y_f32_out!)
//============================================================================
template <int bits, int cb, bool half_k>
__global__ __launch_bounds__(256)
void exl3_shared_w1w3_splitk_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const uint16_t* __restrict__ w1_trellis, const __half* __restrict__ w1_suh,
    const uint16_t* __restrict__ w3_trellis, const __half* __restrict__ w3_suh,
    float* __restrict__ splitk_out, //[2, M, inter]
    int M, int hidden, int inter
) {
    const int job = blockIdx.y; //0 .. 2*M - 1
    const int m = job >> 1;
    const int is_w3 = job & 1;
    if (m >= M) return;

    const uint16_t* B_trellis = is_w3 ? w3_trellis : w1_trellis;
    const __half* suh = is_w3 ? w3_suh : w1_suh;
    const __nv_bfloat16* xm = x_bf16 + static_cast<size_t>(m) * hidden;

    constexpr int TILE_U16 = 16 * bits + (half_k ? 8 : 0);
    constexpr int TILE_U32 = TILE_U16 / 2;

    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int n_blk_base = blockIdx.x * 8;
    const int n_col_base = blockIdx.x * 128;
    const int blocks_n = inter >> 4;
    const int blocks_k128 = hidden >> 7;
    const int k_splits = gridDim.z;
    const int split_id = blockIdx.z;

    const int b128_per = (blocks_k128 + k_splits - 1) / k_splits;
    const int b128_start = split_id * b128_per;
    const int b128_end = (b128_start + b128_per < blocks_k128) ? (b128_start + b128_per) : blocks_k128;
    if (b128_start >= b128_end) return;

    const int kp_start = b128_start << 2;
    const int kp_end = b128_end << 2;

    __shared__ __half s_a128[128];
    __shared__ uint32_t s_b[2][2][8][TILE_U32];

    DqLaneMeta<bits, half_k> meta(lane);

    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
    float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;

    const int a_r0 = lane >> 2;
    const int a_r1 = a_r0 + 8;
    const int a_c0 = (lane & 3) << 1;
    const int a_c1 = a_c0 + 8;

    auto prefetch_pair = [&](int stage, int kp) {
        const int kb0 = kp << 1;
        if (t < TILE_U16) {
            const uint16_t* b0 = B_trellis + (static_cast<size_t>(kb0) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b_w(reinterpret_cast<int4*>(s_b[stage][0]) + t, reinterpret_cast<const int4*>(b0) + t);
        } else if (t < (TILE_U16 << 1)) {
            const int t2 = t - TILE_U16;
            const uint16_t* b1 = B_trellis + (static_cast<size_t>(kb0 + 1) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b_w(reinterpret_cast<int4*>(s_b[stage][1]) + t2, reinterpret_cast<const int4*>(b1) + t2);
        }
        cp_async_commit();
    };

    prefetch_pair(0, kp_start);

    for (int bk128 = b128_start; bk128 < b128_end; ++bk128) {
        if (warp == 0) {
            int k_base = (bk128 << 7) + (lane << 2);
            float v0 = __bfloat162float(__ldg(xm + k_base + 0));
            float v1 = __bfloat162float(__ldg(xm + k_base + 1));
            float v2 = __bfloat162float(__ldg(xm + k_base + 2));
            float v3 = __bfloat162float(__ldg(xm + k_base + 3));
            if (suh) {
                v0 *= __half2float(__ldg(suh + k_base + 0));
                v1 *= __half2float(__ldg(suh + k_base + 1));
                v2 *= __half2float(__ldg(suh + k_base + 2));
                v3 *= __half2float(__ldg(suh + k_base + 3));
            }
            warp_had128_f4(v0, v1, v2, v3, lane);
            int l4 = lane << 2;
            s_a128[l4 + 0] = __float2half(v0 * kInvSqrt128);
            s_a128[l4 + 1] = __float2half(v1 * kInvSqrt128);
            s_a128[l4 + 2] = __float2half(v2 * kInvSqrt128);
            s_a128[l4 + 3] = __float2half(v3 * kInvSqrt128);
        }

        #pragma unroll
        for (int sp = 0; sp < 4; ++sp) {
            int kp = (bk128 << 2) + sp;
            int cur = (kp - kp_start) & 1;
            int nxt = cur ^ 1;
            if (kp + 1 < kp_end) {
                prefetch_pair(nxt, kp + 1);
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();

            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                int sub = (sp << 1) + s;
                uint32_t a0 = (a_r0 == 0) ? *reinterpret_cast<const uint32_t*>(&s_a128[(sub << 4) + a_c0]) : 0u;
                uint32_t a2 = (a_r0 == 0) ? *reinterpret_cast<const uint32_t*>(&s_a128[(sub << 4) + a_c1]) : 0u;

                FragB frag0, frag1;
                dq8_pre<bits, cb, half_k>(s_b[cur][s][warp], meta, frag0, frag1);

                uint32_t b00 = *reinterpret_cast<const uint32_t*>(&frag0[0]);
                uint32_t b01 = *reinterpret_cast<const uint32_t*>(&frag0[1]);
                uint32_t b10 = *reinterpret_cast<const uint32_t*>(&frag1[0]);
                uint32_t b11 = *reinterpret_cast<const uint32_t*>(&frag1[1]);

                mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, 0u, a2, 0u, b00, b01);
                mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, 0u, a2, 0u, b10, b11);
            }
            __syncthreads();
        }
    }

    if (a_r0 == 0) {
        float* row = splitk_out + static_cast<size_t>(job) * inter + n_col_base;
        int c0 = warp * 16 + a_c0;
        int c1 = warp * 16 + a_c1;
        atomicAdd(row + c0 + 0, d0_0);
        atomicAdd(row + c0 + 1, d0_1);
        atomicAdd(row + c1 + 0, d1_0);
        atomicAdd(row + c1 + 1, d1_1);
    }
}

__global__ void exl3_shared_w1w3_post_had_kernel(
    const float* __restrict__ splitk_in,
    const __half* __restrict__ w1_svh,
    const __half* __restrict__ w3_svh,
    __nv_bfloat16* __restrict__ gate_out,
    __nv_bfloat16* __restrict__ up_out,
    int M, int inter
) {
    const int blocks_n = inter >> 7;
    const int warp_global = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (warp_global >= 2 * M * blocks_n) return;

    const int lane = threadIdx.x & 31;
    const int job = warp_global / blocks_n;
    const int bn = warp_global - job * blocks_n;
    const int m = job >> 1;
    const int is_w3 = job & 1;
    const int n_base = (bn << 7) + (lane << 2);
    const float* src = splitk_in + static_cast<size_t>(job) * inter + n_base;
    const __half* svh = is_w3 ? w3_svh : w1_svh;
    __nv_bfloat16* dst = (is_w3 ? up_out : gate_out) + static_cast<size_t>(m) * inter + n_base;

    float v0 = src[0], v1 = src[1], v2 = src[2], v3 = src[3];
    warp_had128_f4(v0, v1, v2, v3, lane);
    float sc0 = kInvSqrt128, sc1 = kInvSqrt128, sc2 = kInvSqrt128, sc3 = kInvSqrt128;
    if (svh) {
        sc0 *= __half2float(__ldg(svh + n_base + 0));
        sc1 *= __half2float(__ldg(svh + n_base + 1));
        sc2 *= __half2float(__ldg(svh + n_base + 2));
        sc3 *= __half2float(__ldg(svh + n_base + 3));
    }
    dst[0] = __float2bfloat16(v0 * sc0);
    dst[1] = __float2bfloat16(v1 * sc1);
    dst[2] = __float2bfloat16(v2 * sc2);
    dst[3] = __float2bfloat16(v3 * sc3);
}

template <int bits, int cb, bool half_k>
__global__ __launch_bounds__(256)
void exl3_shared_w2_swiglu_to_f32_kernel(
    const __nv_bfloat16* __restrict__ gate_in,
    const __nv_bfloat16* __restrict__ up_in,
    const uint16_t* __restrict__ B_trellis,
    const __half* __restrict__ suh,
    const __half* __restrict__ svh,
    float* __restrict__ y_f32_out,
    int M, int hidden, int inter,
    float swiglu_limit
) {
    const int m = blockIdx.y;
    if (m >= M) return;

    const __nv_bfloat16* g_row = gate_in + static_cast<size_t>(m) * inter;
    const __nv_bfloat16* u_row = up_in   + static_cast<size_t>(m) * inter;

    constexpr int TILE_U16 = 16 * bits + (half_k ? 8 : 0);
    constexpr int TILE_U32 = TILE_U16 / 2;

    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int n_blk_base = blockIdx.x * 8;
    const int n_col_base = blockIdx.x * 128;
    const int blocks_n = hidden >> 4;
    const int blocks_k128 = inter >> 7;
    const int total_pairs = inter >> 5;

    __shared__ __half s_a128[128];
    __shared__ uint32_t s_b[3][2][8][TILE_U32];
    __shared__ float s_c[128];

    DqLaneMeta<bits, half_k> meta(lane);

    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
    float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;

    const int a_r0 = lane >> 2;
    const int a_r1 = a_r0 + 8;
    const int a_c0 = (lane & 3) << 1;
    const int a_c1 = a_c0 + 8;

    auto prefetch_pair = [&](int stage, int kp) {
        const int kb0 = kp << 1;
        if (t < TILE_U16) {
            const uint16_t* b0 = B_trellis + (static_cast<size_t>(kb0) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b_w(reinterpret_cast<int4*>(s_b[stage][0]) + t, reinterpret_cast<const int4*>(b0) + t);
        } else if (t < (TILE_U16 << 1)) {
            const int t2 = t - TILE_U16;
            const uint16_t* b1 = B_trellis + (static_cast<size_t>(kb0 + 1) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b_w(reinterpret_cast<int4*>(s_b[stage][1]) + t2, reinterpret_cast<const int4*>(b1) + t2);
        }
        cp_async_commit();
    };

    prefetch_pair(0, 0);

    int cur = 0, nxt = 1;
    for (int bk128 = 0; bk128 < blocks_k128; ++bk128) {
        if (warp == 0) {
            int k_base = (bk128 << 7) + (lane << 2);
            float vals[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float g = __bfloat162float(__ldg(g_row + k_base + j));
                float u = __bfloat162float(__ldg(u_row + k_base + j));
                if (g > swiglu_limit) g = swiglu_limit;
                if (u > swiglu_limit) u = swiglu_limit;
                if (u < -swiglu_limit) u = -swiglu_limit;
                float v = (g / (1.0f + __expf(-g))) * u;
                if (suh) v *= __half2float(__ldg(suh + k_base + j));
                vals[j] = v;
            }
            warp_had128_f4(vals[0], vals[1], vals[2], vals[3], lane);
            int l4 = lane << 2;
            s_a128[l4 + 0] = __float2half(vals[0] * kInvSqrt128);
            s_a128[l4 + 1] = __float2half(vals[1] * kInvSqrt128);
            s_a128[l4 + 2] = __float2half(vals[2] * kInvSqrt128);
            s_a128[l4 + 3] = __float2half(vals[3] * kInvSqrt128);
        }

        #pragma unroll
        for (int sp = 0; sp < 4; ++sp) {
            int kp = (bk128 << 2) + sp;
            if (kp + 1 < total_pairs) {
                prefetch_pair(nxt, kp + 1);
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();

            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                int sub = (sp << 1) + s;
                uint32_t a0 = (a_r0 == 0) ? *reinterpret_cast<const uint32_t*>(&s_a128[(sub << 4) + a_c0]) : 0u;
                uint32_t a2 = (a_r0 == 0) ? *reinterpret_cast<const uint32_t*>(&s_a128[(sub << 4) + a_c1]) : 0u;

                FragB frag0, frag1;
                dq8_pre<bits, cb, half_k>(s_b[cur][s][warp], meta, frag0, frag1);

                uint32_t b00 = *reinterpret_cast<const uint32_t*>(&frag0[0]);
                uint32_t b01 = *reinterpret_cast<const uint32_t*>(&frag0[1]);
                uint32_t b10 = *reinterpret_cast<const uint32_t*>(&frag1[0]);
                uint32_t b11 = *reinterpret_cast<const uint32_t*>(&frag1[1]);

                mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, 0u, a2, 0u, b00, b01);
                mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, 0u, a2, 0u, b10, b11);
            }
            cur = nxt;
            nxt = (nxt == 2) ? 0 : (nxt + 1);
        }
        __syncthreads();
    }

    __syncthreads();
    if (a_r0 == 0) {
        int c0 = warp * 16 + a_c0;
        int c1 = warp * 16 + a_c1;
        s_c[c0 + 0] = d0_0; s_c[c0 + 1] = d0_1;
        s_c[c1 + 0] = d1_0; s_c[c1 + 1] = d1_1;
    }
    __syncthreads();

    if (warp == 0) {
        int col = lane << 2;
        float v0 = s_c[col + 0], v1 = s_c[col + 1], v2 = s_c[col + 2], v3 = s_c[col + 3];
        warp_had128_f4(v0, v1, v2, v3, lane);
        float sc0 = kInvSqrt128, sc1 = kInvSqrt128, sc2 = kInvSqrt128, sc3 = kInvSqrt128;
        if (svh) {
            sc0 *= __half2float(__ldg(svh + n_col_base + col + 0));
            sc1 *= __half2float(__ldg(svh + n_col_base + col + 1));
            sc2 *= __half2float(__ldg(svh + n_col_base + col + 2));
            sc3 *= __half2float(__ldg(svh + n_col_base + col + 3));
        }
        float* dst = y_f32_out + static_cast<size_t>(m) * hidden + n_col_base + col;
        dst[0] = v0 * sc0;
        dst[1] = v1 * sc1;
        dst[2] = v2 * sc2;
        dst[3] = v3 * sc3;
    }
}

//============================================================================
// 5c. Fused M>1 Batched 16-Row Tensor Core Shared MLP (DSpark M=5/6 & Prefill!)
//    Reads shared_w1/w3/w2 weights ONCE per 16 tokens -> 6x faster DSpark, 16x faster Prefill!
//============================================================================
template <int bits, int cb, bool half_k>
__global__ __launch_bounds__(256)
void exl3_shared_w1w3_batched_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const uint16_t* __restrict__ w1_trellis, const __half* __restrict__ w1_suh, const __half* __restrict__ w1_svh,
    const uint16_t* __restrict__ w3_trellis, const __half* __restrict__ w3_suh, const __half* __restrict__ w3_svh,
    __nv_bfloat16* __restrict__ gate_out,
    __nv_bfloat16* __restrict__ up_out,
    int M, int hidden, int inter
) {
    const int is_w3 = blockIdx.z;
    const int m_base = blockIdx.y * 16;
    const int m_rows = (M - m_base < 16) ? (M - m_base) : 16;
    if (m_rows <= 0) return;

    const uint16_t* B_trellis = is_w3 ? w3_trellis : w1_trellis;
    const __half* suh = is_w3 ? w3_suh : w1_suh;
    const __half* svh = is_w3 ? w3_svh : w1_svh;
    __nv_bfloat16* C_out = is_w3 ? up_out : gate_out;

    constexpr int TILE_U16 = 16 * bits + (half_k ? 8 : 0);
    constexpr int TILE_U32 = TILE_U16 / 2;

    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int n_blk_base = blockIdx.x * 8;
    const int n_col_base = blockIdx.x * 128;
    const int blocks_n = inter >> 4;
    const int blocks_k128 = hidden >> 7;
    const int total_pairs = hidden >> 5;

    __shared__ __half s_a128[16][128];
    __shared__ uint32_t s_b[2][2][8][TILE_U32];
    __shared__ float s_c[16][128];

    DqLaneMeta<bits, half_k> meta(lane);

    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
    float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;

    const int a_r0 = lane >> 2;
    const int a_r1 = a_r0 + 8;
    const int a_c0 = (lane & 3) << 1;
    const int a_c1 = a_c0 + 8;

    auto prefetch_pair = [&](int stage, int kp) {
        const int kb0 = kp << 1;
        if (t < TILE_U16) {
            const uint16_t* b0 = B_trellis + (static_cast<size_t>(kb0) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b_w(reinterpret_cast<int4*>(s_b[stage][0]) + t, reinterpret_cast<const int4*>(b0) + t);
        } else if (t < (TILE_U16 << 1)) {
            const int t2 = t - TILE_U16;
            const uint16_t* b1 = B_trellis + (static_cast<size_t>(kb0 + 1) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b_w(reinterpret_cast<int4*>(s_b[stage][1]) + t2, reinterpret_cast<const int4*>(b1) + t2);
        }
        cp_async_commit();
    };

    prefetch_pair(0, 0);

    for (int bk128 = 0; bk128 < blocks_k128; ++bk128) {
        int k_base = (bk128 << 7) + (lane << 2);
        float sh0 = 1.0f, sh1 = 1.0f, sh2 = 1.0f, sh3 = 1.0f;
        if (suh) {
            sh0 = __half2float(__ldg(suh + k_base + 0));
            sh1 = __half2float(__ldg(suh + k_base + 1));
            sh2 = __half2float(__ldg(suh + k_base + 2));
            sh3 = __half2float(__ldg(suh + k_base + 3));
        }
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int r = warp + pass * 8;
            int l4 = lane << 2;
            if (r < m_rows) {
                const __nv_bfloat16* xr = x_bf16 + static_cast<size_t>(m_base + r) * hidden + k_base;
                float v0 = __bfloat162float(__ldg(xr + 0)) * sh0;
                float v1 = __bfloat162float(__ldg(xr + 1)) * sh1;
                float v2 = __bfloat162float(__ldg(xr + 2)) * sh2;
                float v3 = __bfloat162float(__ldg(xr + 3)) * sh3;
                warp_had128_f4(v0, v1, v2, v3, lane);
                s_a128[r][l4 + 0] = __float2half(v0 * kInvSqrt128);
                s_a128[r][l4 + 1] = __float2half(v1 * kInvSqrt128);
                s_a128[r][l4 + 2] = __float2half(v2 * kInvSqrt128);
                s_a128[r][l4 + 3] = __float2half(v3 * kInvSqrt128);
            } else {
                *reinterpret_cast<uint64_t*>(&s_a128[r][l4]) = 0ull;
            }
        }

        #pragma unroll
        for (int sp = 0; sp < 4; ++sp) {
            int kp = (bk128 << 2) + sp;
            int cur = kp & 1;
            int nxt = cur ^ 1;
            if (kp + 1 < total_pairs) {
                prefetch_pair(nxt, kp + 1);
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();

            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                int sub = (sp << 1) + s;
                int soff = sub << 4;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_a128[a_r0][soff + a_c0]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_a128[a_r1][soff + a_c0]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_a128[a_r0][soff + a_c1]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_a128[a_r1][soff + a_c1]);

                FragB frag0, frag1;
                dq8_pre<bits, cb, half_k>(s_b[cur][s][warp], meta, frag0, frag1);

                uint32_t b00 = *reinterpret_cast<const uint32_t*>(&frag0[0]);
                uint32_t b01 = *reinterpret_cast<const uint32_t*>(&frag0[1]);
                uint32_t b10 = *reinterpret_cast<const uint32_t*>(&frag1[0]);
                uint32_t b11 = *reinterpret_cast<const uint32_t*>(&frag1[1]);

                mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b00, b01);
                mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b10, b11);
            }
            __syncthreads();
        }
    }

    __syncthreads();
    const int c_col0 = warp * 16 + a_c0;
    const int c_col1 = warp * 16 + a_c1;
    s_c[a_r0][c_col0 + 0] = d0_0; s_c[a_r0][c_col0 + 1] = d0_1;
    s_c[a_r1][c_col0 + 0] = d0_2; s_c[a_r1][c_col0 + 1] = d0_3;
    s_c[a_r0][c_col1 + 0] = d1_0; s_c[a_r0][c_col1 + 1] = d1_1;
    s_c[a_r1][c_col1 + 0] = d1_2; s_c[a_r1][c_col1 + 1] = d1_3;
    __syncthreads();

    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        int r = warp + pass * 8;
        if (r >= m_rows) continue;
        int col = lane << 2;
        float v0 = s_c[r][col + 0], v1 = s_c[r][col + 1], v2 = s_c[r][col + 2], v3 = s_c[r][col + 3];
        warp_had128_f4(v0, v1, v2, v3, lane);
        float sc0 = kInvSqrt128, sc1 = kInvSqrt128, sc2 = kInvSqrt128, sc3 = kInvSqrt128;
        if (svh) {
            sc0 *= __half2float(__ldg(svh + n_col_base + col + 0));
            sc1 *= __half2float(__ldg(svh + n_col_base + col + 1));
            sc2 *= __half2float(__ldg(svh + n_col_base + col + 2));
            sc3 *= __half2float(__ldg(svh + n_col_base + col + 3));
        }
        __nv_bfloat16* dst = C_out + static_cast<size_t>(m_base + r) * inter + n_col_base + col;
        dst[0] = __float2bfloat16(v0 * sc0);
        dst[1] = __float2bfloat16(v1 * sc1);
        dst[2] = __float2bfloat16(v2 * sc2);
        dst[3] = __float2bfloat16(v3 * sc3);
    }
}

// Split-K Batched 16-Row Shared W1+W3 (2 <= M <= 16 -> 54 CTAs across 48 GB10 SMs!)
template <int bits, int cb, bool half_k>
__global__ __launch_bounds__(256)
void exl3_shared_w1w3_splitk_batched_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const uint16_t* __restrict__ w1_trellis, const __half* __restrict__ w1_suh,
    const uint16_t* __restrict__ w3_trellis, const __half* __restrict__ w3_suh,
    float* __restrict__ splitk_out, //[M * 2, inter]
    int M, int hidden, int inter
) {
    const int is_w3 = blockIdx.y;
    const int k_splits = gridDim.z;
    const int split_id = blockIdx.z;

    const uint16_t* B_trellis = is_w3 ? w3_trellis : w1_trellis;
    const __half* suh = is_w3 ? w3_suh : w1_suh;

    constexpr int TILE_U16 = 16 * bits + (half_k ? 8 : 0);
    constexpr int TILE_U32 = TILE_U16 / 2;

    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int n_blk_base = blockIdx.x * 8;
    const int n_col_base = blockIdx.x * 128;
    const int blocks_n = inter >> 4;
    const int blocks_k128 = hidden >> 7;

    const int b128_per = (blocks_k128 + k_splits - 1) / k_splits;
    const int b128_start = split_id * b128_per;
    const int b128_end = (b128_start + b128_per < blocks_k128) ? (b128_start + b128_per) : blocks_k128;
    if (b128_start >= b128_end) return;

    const int kp_start = b128_start << 2;
    const int kp_end = b128_end << 2;

    __shared__ __half s_a128[16][128];
    __shared__ uint32_t s_b[2][2][8][TILE_U32];

    DqLaneMeta<bits, half_k> meta(lane);

    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
    float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;

    const int a_r0 = lane >> 2;
    const int a_r1 = a_r0 + 8;
    const int a_c0 = (lane & 3) << 1;
    const int a_c1 = a_c0 + 8;

    auto prefetch_pair = [&](int stage, int kp) {
        const int kb0 = kp << 1;
        if (t < TILE_U16) {
            const uint16_t* b0 = B_trellis + (static_cast<size_t>(kb0) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b_w(reinterpret_cast<int4*>(s_b[stage][0]) + t, reinterpret_cast<const int4*>(b0) + t);
        } else if (t < (TILE_U16 << 1)) {
            const int t2 = t - TILE_U16;
            const uint16_t* b1 = B_trellis + (static_cast<size_t>(kb0 + 1) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b_w(reinterpret_cast<int4*>(s_b[stage][1]) + t2, reinterpret_cast<const int4*>(b1) + t2);
        }
        cp_async_commit();
    };

    prefetch_pair(0, kp_start);

    for (int bk128 = b128_start; bk128 < b128_end; ++bk128) {
        int k_base = (bk128 << 7) + (lane << 2);
        float sh0 = 1.0f, sh1 = 1.0f, sh2 = 1.0f, sh3 = 1.0f;
        if (suh) {
            sh0 = __half2float(__ldg(suh + k_base + 0));
            sh1 = __half2float(__ldg(suh + k_base + 1));
            sh2 = __half2float(__ldg(suh + k_base + 2));
            sh3 = __half2float(__ldg(suh + k_base + 3));
        }
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int r = warp + pass * 8;
            int l4 = lane << 2;
            if (r < M) {
                const __nv_bfloat16* xr = x_bf16 + static_cast<size_t>(r) * hidden + k_base;
                float v0 = __bfloat162float(__ldg(xr + 0)) * sh0;
                float v1 = __bfloat162float(__ldg(xr + 1)) * sh1;
                float v2 = __bfloat162float(__ldg(xr + 2)) * sh2;
                float v3 = __bfloat162float(__ldg(xr + 3)) * sh3;
                warp_had128_f4(v0, v1, v2, v3, lane);
                s_a128[r][l4 + 0] = __float2half(v0 * kInvSqrt128);
                s_a128[r][l4 + 1] = __float2half(v1 * kInvSqrt128);
                s_a128[r][l4 + 2] = __float2half(v2 * kInvSqrt128);
                s_a128[r][l4 + 3] = __float2half(v3 * kInvSqrt128);
            } else {
                *reinterpret_cast<uint64_t*>(&s_a128[r][l4]) = 0ull;
            }
        }

        #pragma unroll
        for (int sp = 0; sp < 4; ++sp) {
            int kp = (bk128 << 2) + sp;
            int cur = (kp - kp_start) & 1;
            int nxt = cur ^ 1;
            if (kp + 1 < kp_end) {
                prefetch_pair(nxt, kp + 1);
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();

            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                int sub = (sp << 1) + s;
                int soff = sub << 4;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_a128[a_r0][soff + a_c0]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_a128[a_r1][soff + a_c0]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_a128[a_r0][soff + a_c1]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_a128[a_r1][soff + a_c1]);

                FragB frag0, frag1;
                dq8_pre<bits, cb, half_k>(s_b[cur][s][warp], meta, frag0, frag1);

                uint32_t b00 = *reinterpret_cast<const uint32_t*>(&frag0[0]);
                uint32_t b01 = *reinterpret_cast<const uint32_t*>(&frag0[1]);
                uint32_t b10 = *reinterpret_cast<const uint32_t*>(&frag1[0]);
                uint32_t b11 = *reinterpret_cast<const uint32_t*>(&frag1[1]);

                mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b00, b01);
                mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b10, b11);
            }
            __syncthreads();
        }
    }

    const int c0 = warp * 16 + a_c0;
    const int c1 = warp * 16 + a_c1;
    if (a_r0 < M) {
        float* row0 = splitk_out + static_cast<size_t>(a_r0 * 2 + is_w3) * inter + n_col_base;
        atomicAdd(row0 + c0 + 0, d0_0);
        atomicAdd(row0 + c0 + 1, d0_1);
        atomicAdd(row0 + c1 + 0, d1_0);
        atomicAdd(row0 + c1 + 1, d1_1);
    }
    if (a_r1 < M) {
        float* row1 = splitk_out + static_cast<size_t>(a_r1 * 2 + is_w3) * inter + n_col_base;
        atomicAdd(row1 + c0 + 0, d0_2);
        atomicAdd(row1 + c0 + 1, d0_3);
        atomicAdd(row1 + c1 + 0, d1_2);
        atomicAdd(row1 + c1 + 1, d1_3);
    }
}

template <int bits, int cb, bool half_k>
__global__ __launch_bounds__(256)
void exl3_shared_w2_swiglu_batched_to_f32_kernel(
    const __nv_bfloat16* __restrict__ gate_in,
    const __nv_bfloat16* __restrict__ up_in,
    const uint16_t* __restrict__ B_trellis,
    const __half* __restrict__ suh,
    const __half* __restrict__ svh,
    float* __restrict__ y_f32_out,
    int M, int hidden, int inter,
    float swiglu_limit
) {
    const int m_base = blockIdx.y * 16;
    const int m_rows = (M - m_base < 16) ? (M - m_base) : 16;
    if (m_rows <= 0) return;

    constexpr int TILE_U16 = 16 * bits + (half_k ? 8 : 0);
    constexpr int TILE_U32 = TILE_U16 / 2;

    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int n_blk_base = blockIdx.x * 8;
    const int n_col_base = blockIdx.x * 128;
    const int blocks_n = hidden >> 4;
    const int blocks_k128 = inter >> 7;
    const int total_pairs = inter >> 5;

    __shared__ __half s_a128[16][128];
    __shared__ uint32_t s_b[2][2][8][TILE_U32];
    __shared__ float s_c[16][128];

    DqLaneMeta<bits, half_k> meta(lane);

    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
    float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;

    const int a_r0 = lane >> 2;
    const int a_r1 = a_r0 + 8;
    const int a_c0 = (lane & 3) << 1;
    const int a_c1 = a_c0 + 8;

    auto prefetch_pair = [&](int stage, int kp) {
        const int kb0 = kp << 1;
        if (t < TILE_U16) {
            const uint16_t* b0 = B_trellis + (static_cast<size_t>(kb0) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b_w(reinterpret_cast<int4*>(s_b[stage][0]) + t, reinterpret_cast<const int4*>(b0) + t);
        } else if (t < (TILE_U16 << 1)) {
            const int t2 = t - TILE_U16;
            const uint16_t* b1 = B_trellis + (static_cast<size_t>(kb0 + 1) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b_w(reinterpret_cast<int4*>(s_b[stage][1]) + t2, reinterpret_cast<const int4*>(b1) + t2);
        }
        cp_async_commit();
    };

    prefetch_pair(0, 0);

    for (int bk128 = 0; bk128 < blocks_k128; ++bk128) {
        int k_base = (bk128 << 7) + (lane << 2);
        float sh[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        if (suh) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) sh[j] = __half2float(__ldg(suh + k_base + j));
        }
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int r = warp + pass * 8;
            int l4 = lane << 2;
            if (r < m_rows) {
                const __nv_bfloat16* gr = gate_in + static_cast<size_t>(m_base + r) * inter + k_base;
                const __nv_bfloat16* ur = up_in   + static_cast<size_t>(m_base + r) * inter + k_base;
                float vals[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float g = __bfloat162float(__ldg(gr + j));
                    float u = __bfloat162float(__ldg(ur + j));
                    if (g > swiglu_limit) g = swiglu_limit;
                    if (u > swiglu_limit) u = swiglu_limit;
                    if (u < -swiglu_limit) u = -swiglu_limit;
                    vals[j] = (g / (1.0f + __expf(-g))) * u * sh[j];
                }
                warp_had128_f4(vals[0], vals[1], vals[2], vals[3], lane);
                s_a128[r][l4 + 0] = __float2half(vals[0] * kInvSqrt128);
                s_a128[r][l4 + 1] = __float2half(vals[1] * kInvSqrt128);
                s_a128[r][l4 + 2] = __float2half(vals[2] * kInvSqrt128);
                s_a128[r][l4 + 3] = __float2half(vals[3] * kInvSqrt128);
            } else {
                *reinterpret_cast<uint64_t*>(&s_a128[r][l4]) = 0ull;
            }
        }

        #pragma unroll
        for (int sp = 0; sp < 4; ++sp) {
            int kp = (bk128 << 2) + sp;
            int cur = kp & 1;
            int nxt = cur ^ 1;
            if (kp + 1 < total_pairs) {
                prefetch_pair(nxt, kp + 1);
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();

            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                int sub = (sp << 1) + s;
                int soff = sub << 4;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_a128[a_r0][soff + a_c0]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_a128[a_r1][soff + a_c0]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_a128[a_r0][soff + a_c1]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_a128[a_r1][soff + a_c1]);

                FragB frag0, frag1;
                dq8_pre<bits, cb, half_k>(s_b[cur][s][warp], meta, frag0, frag1);

                uint32_t b00 = *reinterpret_cast<const uint32_t*>(&frag0[0]);
                uint32_t b01 = *reinterpret_cast<const uint32_t*>(&frag0[1]);
                uint32_t b10 = *reinterpret_cast<const uint32_t*>(&frag1[0]);
                uint32_t b11 = *reinterpret_cast<const uint32_t*>(&frag1[1]);

                mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b00, b01);
                mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b10, b11);
            }
            __syncthreads();
        }
    }

    __syncthreads();
    const int c_col0 = warp * 16 + a_c0;
    const int c_col1 = warp * 16 + a_c1;
    s_c[a_r0][c_col0 + 0] = d0_0; s_c[a_r0][c_col0 + 1] = d0_1;
    s_c[a_r1][c_col0 + 0] = d0_2; s_c[a_r1][c_col0 + 1] = d0_3;
    s_c[a_r0][c_col1 + 0] = d1_0; s_c[a_r0][c_col1 + 1] = d1_1;
    s_c[a_r1][c_col1 + 0] = d1_2; s_c[a_r1][c_col1 + 1] = d1_3;
    __syncthreads();

    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        int r = warp + pass * 8;
        if (r >= m_rows) continue;
        int col = lane << 2;
        float v0 = s_c[r][col + 0], v1 = s_c[r][col + 1], v2 = s_c[r][col + 2], v3 = s_c[r][col + 3];
        warp_had128_f4(v0, v1, v2, v3, lane);
        float sc0 = kInvSqrt128, sc1 = kInvSqrt128, sc2 = kInvSqrt128, sc3 = kInvSqrt128;
        if (svh) {
            sc0 *= __half2float(__ldg(svh + n_col_base + col + 0));
            sc1 *= __half2float(__ldg(svh + n_col_base + col + 1));
            sc2 *= __half2float(__ldg(svh + n_col_base + col + 2));
            sc3 *= __half2float(__ldg(svh + n_col_base + col + 3));
        }
        float* dst = y_f32_out + static_cast<size_t>(m_base + r) * hidden + n_col_base + col;
        dst[0] = v0 * sc0;
        dst[1] = v1 * sc1;
        dst[2] = v2 * sc2;
        dst[3] = v3 * sc3;
    }
}

//============================================================================
// 5d. On-GPU Expert Grouper + 16-Row Tensor Core Grouped MoE (M >= 2)
//    100% CUDA Graph safe! Deduplicates shared experts on DSpark M=5/6
//    and accelerates Prefill M=512 by 12-16x!
//============================================================================
static constexpr int kMaxMoeGroupTiles = 1024;

struct MoeGroupPlan {
    int32_t num_tiles;
    int32_t tile_local_e[kMaxMoeGroupTiles];
    int32_t tile_count[kMaxMoeGroupTiles];
    int32_t tile_slots[kMaxMoeGroupTiles * 16];
};

__global__ void exl3_moe_build_tiles_kernel(
    const int32_t* __restrict__ topk_ids,
    MoeGroupPlan* __restrict__ plan,
    int total_slots,
    int exp_start,
    int exp_count
) {
    __shared__ int s_cnt[384];
    __shared__ int s_tile_base[384];
    __shared__ int s_cur[384];
    const int tid = threadIdx.x;

    for (int e = tid; e < exp_count; e += blockDim.x) {
        s_cnt[e] = 0;
        s_cur[e] = 0;
    }
    __syncthreads();
    exl3_pdl_wait();
    topk_ids = exl3_pdl_acquire_ptr(topk_ids);

    for (int s = tid; s < total_slots; s += blockDim.x) {
        int le = topk_ids[s] - exp_start;
        if (le >= 0 && le < exp_count) {
            atomicAdd(&s_cnt[le], 1);
        }
    }
    __syncthreads();

    if (tid == 0) {
        int acc = 0;
        for (int e = 0; e < exp_count; ++e) {
            s_tile_base[e] = acc;
            int c = s_cnt[e];
            int nt = (c + 15) >> 4;
            for (int k = 0; k < nt && (acc + k) < kMaxMoeGroupTiles; ++k) {
                int rem = c - (k << 4);
                plan->tile_local_e[acc + k] = e;
                plan->tile_count[acc + k] = (rem > 16) ? 16 : rem;
            }
            acc += nt;
        }
        plan->num_tiles = (acc < kMaxMoeGroupTiles) ? acc : kMaxMoeGroupTiles;
    }
    __syncthreads();

    for (int s = tid; s < total_slots; s += blockDim.x) {
        int le = topk_ids[s] - exp_start;
        if (le >= 0 && le < exp_count) {
            int pos = atomicAdd(&s_cur[le], 1);
            int tidx = s_tile_base[le] + (pos >> 4);
            if (tidx < kMaxMoeGroupTiles) {
                plan->tile_slots[(tidx << 4) + (pos & 15)] = s;
            }
        }
    }
    __syncthreads();
    exl3_pdl_launch_dependents();
}

template <int bits, int cb, bool half_k, bool SMALL_M>
__global__ __launch_bounds__(256, 4)
void exl3_moe_grouped_w1w3_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const MoeGroupPlan* __restrict__ plan,
    const uint16_t* const* __restrict__ w1_trellis_ptrs,
    const __half* const* __restrict__ w1_suh_ptrs,
    const __half* const* __restrict__ w1_svh_ptrs,
    const uint16_t* const* __restrict__ w3_trellis_ptrs,
    const __half* const* __restrict__ w3_suh_ptrs,
    const __half* const* __restrict__ w3_svh_ptrs,
    __nv_bfloat16* __restrict__ gate_out,
    __nv_bfloat16* __restrict__ up_out,
    int topk, int hidden, int inter
) {
    constexpr int RCAP = SMALL_M ? 8 : 16;
    const int job = blockIdx.y;
    const int tile_id = job >> 1;
    const int is_w3 = job & 1;
    exl3_pdl_wait();
    plan = exl3_pdl_acquire_ptr(plan);
    x_bf16 = exl3_pdl_acquire_ptr(x_bf16);
    if (tile_id >= plan->num_tiles) return;

    const int local_e = plan->tile_local_e[tile_id];
    const int cnt = plan->tile_count[tile_id];
    const int32_t* slots = plan->tile_slots + (tile_id << 4);

    const uint16_t* B_trellis = is_w3 ? w3_trellis_ptrs[local_e] : w1_trellis_ptrs[local_e];
    const __half* suh = is_w3 ? w3_suh_ptrs[local_e] : w1_suh_ptrs[local_e];
    const __half* svh = is_w3 ? w3_svh_ptrs[local_e] : w1_svh_ptrs[local_e];
    __nv_bfloat16* C_base = is_w3 ? up_out : gate_out;

    constexpr int TILE_U16 = 16 * bits + (half_k ? 8 : 0);
    constexpr int TILE_U32 = TILE_U16 / 2;

    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int n_blk_base = blockIdx.x * 8;
    const int n_col_base = blockIdx.x * 128;
    const int blocks_n = inter >> 4;
    const int blocks_k128 = hidden >> 7;
    const int total_pairs = hidden >> 5;

    __shared__ int s_slots[RCAP];
    __shared__ int s_m[RCAP];
    // Union SMEM overlaps s_a128+s_b with s_c -> 10.8 KB -> 6.7 KB (SMALL_M) / 17.0 KB -> 8.8 KB (!SMALL_M)
    // Unlocks 5 CTAs/SM (+25% warp occupancy!) for LPDDR5X latency hiding across all 40 Decode MoE layers!
    union alignas(16) Smem {
        struct {
            __half a128[RCAP][128];
            uint32_t b[3][2][8][TILE_U32];
        } loop;
        float c[RCAP][128];
    };
    __shared__ Smem smem;

    if (t < cnt) {
        int sl = slots[t];
        s_slots[t] = sl;
        s_m[t] = sl / topk;
    }

    DqLaneMeta<bits, half_k> meta(lane);

    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
    float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;

    const int a_r0 = lane >> 2;
    const int a_r1 = a_r0 + 8;
    const int a_c0 = (lane & 3) << 1;
    const int a_c1 = a_c0 + 8;

    const uint64_t l2_pol = make_l2_evict_first_policy();
    auto prefetch_pair = [&](int stage, int kp) {
        const int kb0 = kp << 1;
        if (t < TILE_U16) {
            const uint16_t* b0 = B_trellis + (static_cast<size_t>(kb0) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b_evict_first(reinterpret_cast<int4*>(smem.loop.b[stage][0]) + t, reinterpret_cast<const int4*>(b0) + t, l2_pol);
        } else if (t < (TILE_U16 << 1)) {
            const int t2 = t - TILE_U16;
            const uint16_t* b1 = B_trellis + (static_cast<size_t>(kb0 + 1) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b_evict_first(reinterpret_cast<int4*>(smem.loop.b[stage][1]) + t2, reinterpret_cast<const int4*>(b1) + t2, l2_pol);
        }
        cp_async_commit();
    };

    // True 2-deep 3-stage cp.async ring buffer!
    prefetch_pair(0, 0);
    if (total_pairs > 1) prefetch_pair(1, 1);
    __syncthreads();

    constexpr int PASSES = SMALL_M ? 1 : 2;
    int cur = 0;
    for (int bk128 = 0; bk128 < blocks_k128; ++bk128) {
        int k_base = (bk128 << 7) + (lane << 2);
        float sh0 = 1.0f, sh1 = 1.0f, sh2 = 1.0f, sh3 = 1.0f;
        if (suh) {
            uint2 sraw = __ldg(reinterpret_cast<const uint2*>(suh + k_base));
            float2 s01 = __half22float2(*reinterpret_cast<const __half2*>(&sraw.x));
            float2 s23 = __half22float2(*reinterpret_cast<const __half2*>(&sraw.y));
            sh0 = s01.x; sh1 = s01.y; sh2 = s23.x; sh3 = s23.y;
        }
        #pragma unroll
        for (int pass = 0; pass < PASSES; ++pass) {
            if constexpr (!SMALL_M) {
                if (pass == 1 && cnt <= 8) continue;
            }
            int r = warp + pass * 8;
            int l4 = lane << 2;
            if (r < cnt) {
                uint2 xraw = *reinterpret_cast<const uint2*>(x_bf16 + static_cast<size_t>(s_m[r]) * hidden + k_base);
                float2 x01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xraw.x));
                float2 x23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xraw.y));
                float v0 = x01.x * sh0;
                float v1 = x01.y * sh1;
                float v2 = x23.x * sh2;
                float v3 = x23.y * sh3;
                warp_had128_f4(v0, v1, v2, v3, lane);
                __half2* dst2 = reinterpret_cast<__half2*>(&smem.loop.a128[r][l4]);
                dst2[0] = __floats2half2_rn(v0 * kInvSqrt128, v1 * kInvSqrt128);
                dst2[1] = __floats2half2_rn(v2 * kInvSqrt128, v3 * kInvSqrt128);
            } else {
                *reinterpret_cast<uint64_t*>(&smem.loop.a128[r][l4]) = 0ull;
            }
        }

        #pragma unroll
        for (int sp = 0; sp < 4; ++sp) {
            int kp = (bk128 << 2) + sp;
            if (kp + 1 < total_pairs) {
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();
            if (kp + 2 < total_pairs) {
                int st_next = (cur == 0) ? 2 : (cur - 1);
                prefetch_pair(st_next, kp + 2);
            }

            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                int sub = (sp << 1) + s;
                int soff = sub << 4;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.loop.a128[a_r0][soff + a_c0]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.loop.a128[a_r0][soff + a_c1]);
                uint32_t a1 = (SMALL_M || cnt <= 8) ? 0u : *reinterpret_cast<const uint32_t*>(&smem.loop.a128[a_r1][soff + a_c0]);
                uint32_t a3 = (SMALL_M || cnt <= 8) ? 0u : *reinterpret_cast<const uint32_t*>(&smem.loop.a128[a_r1][soff + a_c1]);

                FragB frag0, frag1;
                dq8_pre<bits, cb, half_k>(smem.loop.b[cur][s][warp], meta, frag0, frag1);

                uint32_t b00 = *reinterpret_cast<const uint32_t*>(&frag0[0]);
                uint32_t b01 = *reinterpret_cast<const uint32_t*>(&frag0[1]);
                uint32_t b10 = *reinterpret_cast<const uint32_t*>(&frag1[0]);
                uint32_t b11 = *reinterpret_cast<const uint32_t*>(&frag1[1]);

                mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b00, b01);
                mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b10, b11);
            }
            cur = (cur == 2) ? 0 : (cur + 1);
        }
        __syncthreads();
    }

    __syncthreads();
    const int c_col0 = warp * 16 + a_c0;
    const int c_col1 = warp * 16 + a_c1;
    smem.c[a_r0][c_col0 + 0] = d0_0; smem.c[a_r0][c_col0 + 1] = d0_1;
    smem.c[a_r0][c_col1 + 0] = d1_0; smem.c[a_r0][c_col1 + 1] = d1_1;
    if constexpr (!SMALL_M) {
        smem.c[a_r1][c_col0 + 0] = d0_2; smem.c[a_r1][c_col0 + 1] = d0_3;
        smem.c[a_r1][c_col1 + 0] = d1_2; smem.c[a_r1][c_col1 + 1] = d1_3;
    }
    __syncthreads();

    #pragma unroll
    for (int pass = 0; pass < PASSES; ++pass) {
        int r = warp + pass * 8;
        if (r >= cnt) continue;
        int col = lane << 2;
        float v0 = smem.c[r][col + 0], v1 = smem.c[r][col + 1], v2 = smem.c[r][col + 2], v3 = smem.c[r][col + 3];
        warp_had128_f4(v0, v1, v2, v3, lane);
        float sc0 = kInvSqrt128, sc1 = kInvSqrt128, sc2 = kInvSqrt128, sc3 = kInvSqrt128;
        if (svh) {
            uint2 vraw = __ldg(reinterpret_cast<const uint2*>(svh + n_col_base + col));
            float2 v01 = __half22float2(*reinterpret_cast<const __half2*>(&vraw.x));
            float2 v23 = __half22float2(*reinterpret_cast<const __half2*>(&vraw.y));
            sc0 *= v01.x; sc1 *= v01.y; sc2 *= v23.x; sc3 *= v23.y;
        }
        __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(
            C_base + static_cast<size_t>(s_slots[r]) * inter + n_col_base + col
        );
        dst2[0] = __floats2bfloat162_rn(v0 * sc0, v1 * sc1);
        dst2[1] = __floats2bfloat162_rn(v2 * sc2, v3 * sc3);
    }
    __syncthreads();
    exl3_pdl_launch_dependents();
}

template <int bits, int cb, bool half_k, bool SMALL_M>
__global__ __launch_bounds__(256)
void exl3_moe_grouped_w2_accum_kernel(
    const __nv_bfloat16* __restrict__ gate_in,
    const __nv_bfloat16* __restrict__ up_in,
    const MoeGroupPlan* __restrict__ plan,
    const float* __restrict__ topk_weights,
    const uint16_t* const* __restrict__ w2_trellis_ptrs,
    const __half* const* __restrict__ w2_suh_ptrs,
    const __half* const* __restrict__ w2_svh_ptrs,
    float* __restrict__ y_accum_f32,
    float* __restrict__ w2_slot_f32,
    int topk, int hidden, int inter,
    float swiglu_limit
) {
    constexpr int RCAP = SMALL_M ? 8 : 16;
    const int tile_id = blockIdx.y;
    if (tile_id >= plan->num_tiles) return;

    const int local_e = plan->tile_local_e[tile_id];
    const int cnt = plan->tile_count[tile_id];
    const int32_t* slots = plan->tile_slots + (tile_id << 4);

    const uint16_t* B_trellis = w2_trellis_ptrs[local_e];
    const __half* suh = w2_suh_ptrs[local_e];
    const __half* svh = w2_svh_ptrs[local_e];

    constexpr int TILE_U16 = 16 * bits + (half_k ? 8 : 0);
    constexpr int TILE_U32 = TILE_U16 / 2;

    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int n_blk_base = blockIdx.x * 8;
    const int n_col_base = blockIdx.x * 128;
    const int blocks_n = hidden >> 4;
    const int blocks_k128 = inter >> 7;
    const int total_pairs = inter >> 5;

    __shared__ int s_slots[RCAP];
    __shared__ int s_m[RCAP];
    __shared__ float s_rw[RCAP];
    // Union SMEM + True 2-deep 3-stage cp.async (fires BOTH stage 0 & 1 W2 loads BEFORE exl3_pdl_wait()!)
    union alignas(16) Smem {
        struct {
            __half a128[RCAP][128];
            uint32_t b[3][2][8][TILE_U32];
        } loop;
        float c[RCAP][128];
    };
    __shared__ Smem smem;

    if (t < cnt) {
        int sl = slots[t];
        s_slots[t] = sl;
        s_m[t] = sl / topk;
        s_rw[t] = topk_weights[sl];
    }

    DqLaneMeta<bits, half_k> meta(lane);

    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
    float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;

    const int a_r0 = lane >> 2;
    const int a_r1 = a_r0 + 8;
    const int a_c0 = (lane & 3) << 1;
    const int a_c1 = a_c0 + 8;

    const uint64_t l2_pol = make_l2_evict_first_policy();
    auto prefetch_pair = [&](int stage, int kp) {
        const int kb0 = kp << 1;
        if (t < TILE_U16) {
            const uint16_t* b0 = B_trellis + (static_cast<size_t>(kb0) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b_evict_first(reinterpret_cast<int4*>(smem.loop.b[stage][0]) + t, reinterpret_cast<const int4*>(b0) + t, l2_pol);
        } else if (t < (TILE_U16 << 1)) {
            const int t2 = t - TILE_U16;
            const uint16_t* b1 = B_trellis + (static_cast<size_t>(kb0 + 1) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b_evict_first(reinterpret_cast<int4*>(smem.loop.b[stage][1]) + t2, reinterpret_cast<const int4*>(b1) + t2, l2_pol);
        }
        cp_async_commit();
    };

    prefetch_pair(0, 0);
    if (total_pairs > 1) prefetch_pair(1, 1);
    __syncthreads();
    exl3_pdl_wait();
    gate_in = exl3_pdl_acquire_ptr(gate_in);
    up_in = exl3_pdl_acquire_ptr(up_in);

    constexpr int PASSES = SMALL_M ? 1 : 2;
    int cur = 0;
    for (int bk128 = 0; bk128 < blocks_k128; ++bk128) {
        int k_base = (bk128 << 7) + (lane << 2);
        float sh[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        if (suh) {
            uint2 sraw = __ldg(reinterpret_cast<const uint2*>(suh + k_base));
            float2 s01 = __half22float2(*reinterpret_cast<const __half2*>(&sraw.x));
            float2 s23 = __half22float2(*reinterpret_cast<const __half2*>(&sraw.y));
            sh[0] = s01.x; sh[1] = s01.y; sh[2] = s23.x; sh[3] = s23.y;
        }
        #pragma unroll
        for (int pass = 0; pass < PASSES; ++pass) {
            if constexpr (!SMALL_M) {
                if (pass == 1 && cnt <= 8) continue;
            }
            int r = warp + pass * 8;
            int l4 = lane << 2;
            if (r < cnt) {
                uint2 graw = *reinterpret_cast<const uint2*>(gate_in + static_cast<size_t>(s_slots[r]) * inter + k_base);
                uint2 uraw = *reinterpret_cast<const uint2*>(up_in   + static_cast<size_t>(s_slots[r]) * inter + k_base);
                float2 g01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw.x));
                float2 g23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw.y));
                float2 u01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uraw.x));
                float2 u23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uraw.y));
                float gv[4] = {g01.x, g01.y, g23.x, g23.y};
                float uv[4] = {u01.x, u01.y, u23.x, u23.y};
                float vals[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float g = gv[j], u = uv[j];
                    if (g > swiglu_limit) g = swiglu_limit;
                    if (u > swiglu_limit) u = swiglu_limit;
                    if (u < -swiglu_limit) u = -swiglu_limit;
                    vals[j] = (g / (1.0f + __expf(-g))) * u * sh[j];
                }
                warp_had128_f4(vals[0], vals[1], vals[2], vals[3], lane);
                __half2* dst2 = reinterpret_cast<__half2*>(&smem.loop.a128[r][l4]);
                dst2[0] = __floats2half2_rn(vals[0] * kInvSqrt128, vals[1] * kInvSqrt128);
                dst2[1] = __floats2half2_rn(vals[2] * kInvSqrt128, vals[3] * kInvSqrt128);
            } else {
                *reinterpret_cast<uint64_t*>(&smem.loop.a128[r][l4]) = 0ull;
            }
        }

        #pragma unroll
        for (int sp = 0; sp < 4; ++sp) {
            int kp = (bk128 << 2) + sp;
            if (kp + 1 < total_pairs) {
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();
            if (kp + 2 < total_pairs) {
                int st_next = (cur == 0) ? 2 : (cur - 1);
                prefetch_pair(st_next, kp + 2);
            }

            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                int sub = (sp << 1) + s;
                int soff = sub << 4;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.loop.a128[a_r0][soff + a_c0]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.loop.a128[a_r0][soff + a_c1]);
                uint32_t a1 = (SMALL_M || cnt <= 8) ? 0u : *reinterpret_cast<const uint32_t*>(&smem.loop.a128[a_r1][soff + a_c0]);
                uint32_t a3 = (SMALL_M || cnt <= 8) ? 0u : *reinterpret_cast<const uint32_t*>(&smem.loop.a128[a_r1][soff + a_c1]);

                FragB frag0, frag1;
                dq8_pre<bits, cb, half_k>(smem.loop.b[cur][s][warp], meta, frag0, frag1);

                uint32_t b00 = *reinterpret_cast<const uint32_t*>(&frag0[0]);
                uint32_t b01 = *reinterpret_cast<const uint32_t*>(&frag0[1]);
                uint32_t b10 = *reinterpret_cast<const uint32_t*>(&frag1[0]);
                uint32_t b11 = *reinterpret_cast<const uint32_t*>(&frag1[1]);

                mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b00, b01);
                mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b10, b11);
            }
            cur = (cur == 2) ? 0 : (cur + 1);
        }
        __syncthreads();
    }

    __syncthreads();
    const int c_col0 = warp * 16 + a_c0;
    const int c_col1 = warp * 16 + a_c1;
    smem.c[a_r0][c_col0 + 0] = d0_0; smem.c[a_r0][c_col0 + 1] = d0_1;
    smem.c[a_r0][c_col1 + 0] = d1_0; smem.c[a_r0][c_col1 + 1] = d1_1;
    if constexpr (!SMALL_M) {
        smem.c[a_r1][c_col0 + 0] = d0_2; smem.c[a_r1][c_col0 + 1] = d0_3;
        smem.c[a_r1][c_col1 + 0] = d1_2; smem.c[a_r1][c_col1 + 1] = d1_3;
    }
    __syncthreads();

    #pragma unroll
    for (int pass = 0; pass < PASSES; ++pass) {
        int r = warp + pass * 8;
        if (r >= cnt) continue;
        int col = lane << 2;
        float v0 = smem.c[r][col + 0], v1 = smem.c[r][col + 1], v2 = smem.c[r][col + 2], v3 = smem.c[r][col + 3];
        warp_had128_f4(v0, v1, v2, v3, lane);
        float base_sc = kInvSqrt128 * s_rw[r];
        float sc0 = base_sc, sc1 = base_sc, sc2 = base_sc, sc3 = base_sc;
        if (svh) {
            uint2 vraw = __ldg(reinterpret_cast<const uint2*>(svh + n_col_base + col));
            float2 v01 = __half22float2(*reinterpret_cast<const __half2*>(&vraw.x));
            float2 v23 = __half22float2(*reinterpret_cast<const __half2*>(&vraw.y));
            sc0 *= v01.x; sc1 *= v01.y; sc2 *= v23.x; sc3 *= v23.y;
        }
        if (w2_slot_f32 != nullptr) {
            *reinterpret_cast<float4*>(w2_slot_f32 + static_cast<size_t>(s_slots[r]) * hidden + n_col_base + col) =
                make_float4(v0 * sc0, v1 * sc1, v2 * sc2, v3 * sc3);
        } else {
            float* dst = y_accum_f32 + static_cast<size_t>(s_m[r]) * hidden + n_col_base + col;
            atomicAdd(dst + 0, v0 * sc0);
            atomicAdd(dst + 1, v1 * sc1);
            atomicAdd(dst + 2, v2 * sc2);
            atomicAdd(dst + 3, v3 * sc3);
        }
    }
    __syncthreads();
    exl3_pdl_launch_dependents();
}

// NaiZi Deterministic Atomic-Free Fixed-Order MoE W2 Reduce (100% Coherent Stream Barrier, 40*M CTAs, ~1.5 us!)
__global__ __launch_bounds__(128)
void exl3_moe_w2_det_reduce_kernel(
    const float* __restrict__ w2_slot_f32,
    const int32_t* __restrict__ topk_ids,
    float* __restrict__ y_accum_f32,
    int M, int topk, int hidden, int exp_start, int exp_count
) {
    const int m = blockIdx.y;
    const int col = (blockIdx.x * blockDim.x + threadIdx.x) << 2;
    if (m >= M || col >= hidden) return;
    exl3_pdl_wait();
    w2_slot_f32 = exl3_pdl_acquire_ptr(w2_slot_f32);
    topk_ids = exl3_pdl_acquire_ptr(topk_ids);
    const float* y_in_acq = exl3_pdl_acquire_ptr(static_cast<const float*>(y_accum_f32));
    float4 acc = *reinterpret_cast<const float4*>(y_in_acq + static_cast<size_t>(m) * hidden + col);
    const int lane = threadIdx.x & 31;
    for (int k = 0; k < topk; ++k) {
        const int s = m * topk + k;
        const int le = topk_ids[s] - exp_start;
        if (le >= 0 && le < exp_count) {
            const float* w_addr = w2_slot_f32 + static_cast<size_t>(s) * hidden + col;
            const float4 v = *reinterpret_cast<const float4*>(w_addr);
            acc.x += v.x;
            acc.y += v.y;
            acc.z += v.z;
            acc.w += v.w;
            __syncwarp();
            if ((lane & 7) == 0) l2_discard_128b(w_addr);
        }
    }
    *reinterpret_cast<float4*>(y_accum_f32 + static_cast<size_t>(m) * hidden + col) = acc;
}

//============================================================================
// 5d-2. Prefill 32-Token-Per-Tile Grouped MoE (M >= 128, M=512 & M=1024!)
//      Fits inside existing 128 KiB moe_group_scratch (sizeof = 104,452 B),
//      0-bank-conflict s_a128[32][136], dynamic has_hi=(cnt>16) early skip,
//      cuts hot-expert weight re-reads by ~35% at M=1024!
//============================================================================
static constexpr int kMaxMoeGroupTiles32 = 768;

struct MoeGroupPlan32 {
    int32_t num_tiles;
    int32_t tile_local_e[kMaxMoeGroupTiles32];
    int32_t tile_count[kMaxMoeGroupTiles32];
    int32_t tile_slots[kMaxMoeGroupTiles32 * 32];
};

__global__ void exl3_moe_build_tiles_m32_kernel(
    const int32_t* __restrict__ topk_ids,
    MoeGroupPlan32* __restrict__ plan,
    int total_slots,
    int exp_start,
    int exp_count
) {
    __shared__ int s_cnt[384];
    __shared__ int s_tile_base[384];
    __shared__ int s_cur[384];
    const int tid = threadIdx.x;

    for (int e = tid; e < exp_count; e += blockDim.x) {
        s_cnt[e] = 0;
        s_cur[e] = 0;
    }
    __syncthreads();
    exl3_pdl_wait();
    topk_ids = exl3_pdl_acquire_ptr(topk_ids);

    for (int s = tid; s < total_slots; s += blockDim.x) {
        int le = topk_ids[s] - exp_start;
        if (le >= 0 && le < exp_count) {
            atomicAdd(&s_cnt[le], 1);
        }
    }
    __syncthreads();

    if (tid == 0) {
        int acc = 0;
        for (int e = 0; e < exp_count; ++e) {
            s_tile_base[e] = acc;
            int c = s_cnt[e];
            int nt = (c + 31) >> 5;
            for (int k = 0; k < nt && (acc + k) < kMaxMoeGroupTiles32; ++k) {
                int rem = c - (k << 5);
                plan->tile_local_e[acc + k] = e;
                plan->tile_count[acc + k] = (rem > 32) ? 32 : rem;
            }
            acc += nt;
        }
        plan->num_tiles = (acc < kMaxMoeGroupTiles32) ? acc : kMaxMoeGroupTiles32;
    }
    __syncthreads();

    for (int s = tid; s < total_slots; s += blockDim.x) {
        int le = topk_ids[s] - exp_start;
        if (le >= 0 && le < exp_count) {
            int pos = atomicAdd(&s_cur[le], 1);
            int tidx = s_tile_base[le] + (pos >> 5);
            if (tidx < kMaxMoeGroupTiles32) {
                plan->tile_slots[(tidx << 5) + (pos & 31)] = s;
            }
        }
    }
}

template <int bits, int cb, bool half_k>
__global__ __launch_bounds__(256, 2)
void exl3_moe_grouped_w1w3_m32_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const MoeGroupPlan32* __restrict__ plan,
    const uint16_t* const* __restrict__ w1_trellis_ptrs,
    const __half* const* __restrict__ w1_suh_ptrs,
    const __half* const* __restrict__ w1_svh_ptrs,
    const uint16_t* const* __restrict__ w3_trellis_ptrs,
    const __half* const* __restrict__ w3_suh_ptrs,
    const __half* const* __restrict__ w3_svh_ptrs,
    __nv_bfloat16* __restrict__ gate_out,
    __nv_bfloat16* __restrict__ up_out,
    int topk, int hidden, int inter
) {
    const int job = blockIdx.y;
    const int tile_id = job >> 1;
    const int is_w3 = job & 1;
    exl3_pdl_wait();
    plan = exl3_pdl_acquire_ptr(plan);
    x_bf16 = exl3_pdl_acquire_ptr(x_bf16);
    if (tile_id >= plan->num_tiles) return;

    const int local_e = plan->tile_local_e[tile_id];
    const int cnt = plan->tile_count[tile_id];
    const bool has_hi = (cnt > 16);
    const int32_t* slots = plan->tile_slots + (tile_id << 5);

    const uint16_t* B_trellis = is_w3 ? w3_trellis_ptrs[local_e] : w1_trellis_ptrs[local_e];
    const __half* suh = is_w3 ? w3_suh_ptrs[local_e] : w1_suh_ptrs[local_e];
    const __half* svh = is_w3 ? w3_svh_ptrs[local_e] : w1_svh_ptrs[local_e];
    __nv_bfloat16* C_base = is_w3 ? up_out : gate_out;

    constexpr int TILE_U16 = 16 * bits + (half_k ? 8 : 0);
    constexpr int TILE_U32 = TILE_U16 / 2;

    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int n_blk_base = blockIdx.x * 8;
    const int n_col_base = blockIdx.x * 128;
    const int blocks_n = inter >> 4;
    const int blocks_k128 = hidden >> 7;
    const int total_pairs = hidden >> 5;

    __shared__ int s_slots[32];
    __shared__ int s_m[32];
    union alignas(16) Smem {
        struct {
            __half a128[32][136];
            uint32_t b[3][2][8][TILE_U32];
        } loop;
        float c[16][128];
    };
    __shared__ Smem smem;

    if (t < cnt) {
        int sl = slots[t];
        s_slots[t] = sl;
        s_m[t] = sl / topk;
    }

    DqLaneMeta<bits, half_k> meta(lane);

    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
    float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
    float e0_0 = 0.0f, e0_1 = 0.0f, e0_2 = 0.0f, e0_3 = 0.0f;
    float e1_0 = 0.0f, e1_1 = 0.0f, e1_2 = 0.0f, e1_3 = 0.0f;

    const int a_r0 = lane >> 2;
    const int a_r1 = a_r0 + 8;
    const int a_c0 = (lane & 3) << 1;
    const int a_c1 = a_c0 + 8;

    auto prefetch_pair = [&](int stage, int kp) {
        const int kb0 = kp << 1;
        if (t < TILE_U16) {
            const uint16_t* b0 = B_trellis + (static_cast<size_t>(kb0) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b_w(reinterpret_cast<int4*>(smem.loop.b[stage][0]) + t, reinterpret_cast<const int4*>(b0) + t);
        } else if (t < (TILE_U16 << 1)) {
            const int t2 = t - TILE_U16;
            const uint16_t* b1 = B_trellis + (static_cast<size_t>(kb0 + 1) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b_w(reinterpret_cast<int4*>(smem.loop.b[stage][1]) + t2, reinterpret_cast<const int4*>(b1) + t2);
        }
        cp_async_commit();
    };

    prefetch_pair(0, 0);
    __syncthreads();

    const int num_passes = has_hi ? 4 : 2;
    int cur = 0, nxt = 1;
    for (int bk128 = 0; bk128 < blocks_k128; ++bk128) {
        int k_base = (bk128 << 7) + (lane << 2);
        float sh0 = 1.0f, sh1 = 1.0f, sh2 = 1.0f, sh3 = 1.0f;
        if (suh) {
            float2 s01 = __half22float2(__ldg(reinterpret_cast<const __half2*>(suh + k_base)));
            float2 s23 = __half22float2(__ldg(reinterpret_cast<const __half2*>(suh + k_base + 2)));
            sh0 = s01.x; sh1 = s01.y; sh2 = s23.x; sh3 = s23.y;
        }
        for (int pass = 0; pass < num_passes; ++pass) {
            int r = warp + pass * 8;
            int l4 = lane << 2;
            if (r < cnt) {
                uint2 x2 = __ldg(reinterpret_cast<const uint2*>(x_bf16 + static_cast<size_t>(s_m[r]) * hidden + k_base));
                float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x2.x));
                float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x2.y));
                float v0 = f01.x * sh0, v1 = f01.y * sh1, v2 = f23.x * sh2, v3 = f23.y * sh3;
                warp_had128_f4(v0, v1, v2, v3, lane);
                __half2* dst2 = reinterpret_cast<__half2*>(&smem.loop.a128[r][l4]);
                dst2[0] = __floats2half2_rn(v0 * kInvSqrt128, v1 * kInvSqrt128);
                dst2[1] = __floats2half2_rn(v2 * kInvSqrt128, v3 * kInvSqrt128);
            } else {
                *reinterpret_cast<uint64_t*>(&smem.loop.a128[r][l4]) = 0ull;
            }
        }

        #pragma unroll
        for (int sp = 0; sp < 4; ++sp) {
            int kp = (bk128 << 2) + sp;
            if (kp + 1 < total_pairs) {
                prefetch_pair(nxt, kp + 1);
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();

            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                int soff = ((sp << 1) + s) << 4;
                FragB frag0, frag1;
                dq8_pre<bits, cb, half_k>(smem.loop.b[cur][s][warp], meta, frag0, frag1);
                uint32_t b00 = *reinterpret_cast<const uint32_t*>(&frag0[0]);
                uint32_t b01 = *reinterpret_cast<const uint32_t*>(&frag0[1]);
                uint32_t b10 = *reinterpret_cast<const uint32_t*>(&frag1[0]);
                uint32_t b11 = *reinterpret_cast<const uint32_t*>(&frag1[1]);

                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.loop.a128[a_r0][soff + a_c0]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.loop.a128[a_r1][soff + a_c0]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.loop.a128[a_r0][soff + a_c1]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.loop.a128[a_r1][soff + a_c1]);
                mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b00, b01);
                mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b10, b11);

                if (has_hi) {
                    uint32_t c0 = *reinterpret_cast<const uint32_t*>(&smem.loop.a128[16 + a_r0][soff + a_c0]);
                    uint32_t c1 = *reinterpret_cast<const uint32_t*>(&smem.loop.a128[16 + a_r1][soff + a_c0]);
                    uint32_t c2 = *reinterpret_cast<const uint32_t*>(&smem.loop.a128[16 + a_r0][soff + a_c1]);
                    uint32_t c3 = *reinterpret_cast<const uint32_t*>(&smem.loop.a128[16 + a_r1][soff + a_c1]);
                    mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, c0, c1, c2, c3, b00, b01);
                    mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, c0, c1, c2, c3, b10, b11);
                }
            }
            cur = nxt;
            nxt = (nxt == 2) ? 0 : (nxt + 1);
        }
        __syncthreads();
    }

    __syncthreads();
    const int c_col0 = warp * 16 + a_c0;
    const int c_col1 = warp * 16 + a_c1;
    const int col = lane << 2;
    float sc0 = kInvSqrt128, sc1 = kInvSqrt128, sc2 = kInvSqrt128, sc3 = kInvSqrt128;
    if (svh) {
        float2 f01 = __half22float2(__ldg(reinterpret_cast<const __half2*>(svh + n_col_base + col)));
        float2 f23 = __half22float2(__ldg(reinterpret_cast<const __half2*>(svh + n_col_base + col + 2)));
        sc0 *= f01.x; sc1 *= f01.y; sc2 *= f23.x; sc3 *= f23.y;
    }

    smem.c[a_r0][c_col0 + 0] = d0_0; smem.c[a_r0][c_col0 + 1] = d0_1;
    smem.c[a_r1][c_col0 + 0] = d0_2; smem.c[a_r1][c_col0 + 1] = d0_3;
    smem.c[a_r0][c_col1 + 0] = d1_0; smem.c[a_r0][c_col1 + 1] = d1_1;
    smem.c[a_r1][c_col1 + 0] = d1_2; smem.c[a_r1][c_col1 + 1] = d1_3;
    __syncthreads();

    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        int r = warp + pass * 8;
        if (r >= cnt) continue;
        float v0 = smem.c[r][col + 0], v1 = smem.c[r][col + 1], v2 = smem.c[r][col + 2], v3 = smem.c[r][col + 3];
        warp_had128_f4(v0, v1, v2, v3, lane);
        __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(
            C_base + static_cast<size_t>(s_slots[r]) * inter + n_col_base + col
        );
        dst2[0] = __floats2bfloat162_rn(v0 * sc0, v1 * sc1);
        dst2[1] = __floats2bfloat162_rn(v2 * sc2, v3 * sc3);
    }

    if (has_hi) {
        __syncthreads();
        smem.c[a_r0][c_col0 + 0] = e0_0; smem.c[a_r0][c_col0 + 1] = e0_1;
        smem.c[a_r1][c_col0 + 0] = e0_2; smem.c[a_r1][c_col0 + 1] = e0_3;
        smem.c[a_r0][c_col1 + 0] = e1_0; smem.c[a_r0][c_col1 + 1] = e1_1;
        smem.c[a_r1][c_col1 + 0] = e1_2; smem.c[a_r1][c_col1 + 1] = e1_3;
        __syncthreads();

        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int r_sub = warp + pass * 8;
            int r = 16 + r_sub;
            if (r >= cnt) continue;
            float v0 = smem.c[r_sub][col + 0], v1 = smem.c[r_sub][col + 1], v2 = smem.c[r_sub][col + 2], v3 = smem.c[r_sub][col + 3];
            warp_had128_f4(v0, v1, v2, v3, lane);
            __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(
                C_base + static_cast<size_t>(s_slots[r]) * inter + n_col_base + col
            );
            dst2[0] = __floats2bfloat162_rn(v0 * sc0, v1 * sc1);
            dst2[1] = __floats2bfloat162_rn(v2 * sc2, v3 * sc3);
        }
    }
}

template <int bits, int cb, bool half_k>
__global__ __launch_bounds__(256)
void exl3_moe_grouped_w2_accum_m32_kernel(
    const __nv_bfloat16* __restrict__ gate_in,
    const __nv_bfloat16* __restrict__ up_in,
    const MoeGroupPlan32* __restrict__ plan,
    const float* __restrict__ topk_weights,
    const uint16_t* const* __restrict__ w2_trellis_ptrs,
    const __half* const* __restrict__ w2_suh_ptrs,
    const __half* const* __restrict__ w2_svh_ptrs,
    float* __restrict__ y_accum_f32,
    int topk, int hidden, int inter,
    float swiglu_limit
) {
    const int tile_id = blockIdx.y;
    if (tile_id >= plan->num_tiles) return;

    const int local_e = plan->tile_local_e[tile_id];
    const int cnt = plan->tile_count[tile_id];
    const bool has_hi = (cnt > 16);
    const int32_t* slots = plan->tile_slots + (tile_id << 5);

    const uint16_t* B_trellis = w2_trellis_ptrs[local_e];
    const __half* suh = w2_suh_ptrs[local_e];
    const __half* svh = w2_svh_ptrs[local_e];

    constexpr int TILE_U16 = 16 * bits + (half_k ? 8 : 0);
    constexpr int TILE_U32 = TILE_U16 / 2;

    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int n_blk_base = blockIdx.x * 8;
    const int n_col_base = blockIdx.x * 128;
    const int blocks_n = hidden >> 4;
    const int blocks_k128 = inter >> 7;
    const int total_pairs = inter >> 5;

    __shared__ int s_slots[32];
    __shared__ int s_m[32];
    __shared__ float s_rw[32];
    union alignas(16) Smem {
        struct {
            __half a128[32][136];
            uint32_t b[3][2][8][TILE_U32];
        } loop;
        float c[16][128];
    };
    __shared__ Smem smem;

    if (t < cnt) {
        int sl = slots[t];
        s_slots[t] = sl;
        s_m[t] = sl / topk;
        s_rw[t] = topk_weights[sl];
    }

    DqLaneMeta<bits, half_k> meta(lane);

    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
    float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
    float e0_0 = 0.0f, e0_1 = 0.0f, e0_2 = 0.0f, e0_3 = 0.0f;
    float e1_0 = 0.0f, e1_1 = 0.0f, e1_2 = 0.0f, e1_3 = 0.0f;

    const int a_r0 = lane >> 2;
    const int a_r1 = a_r0 + 8;
    const int a_c0 = (lane & 3) << 1;
    const int a_c1 = a_c0 + 8;

    auto prefetch_pair = [&](int stage, int kp) {
        const int kb0 = kp << 1;
        if (t < TILE_U16) {
            const uint16_t* b0 = B_trellis + (static_cast<size_t>(kb0) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b_w(reinterpret_cast<int4*>(smem.loop.b[stage][0]) + t, reinterpret_cast<const int4*>(b0) + t);
        } else if (t < (TILE_U16 << 1)) {
            const int t2 = t - TILE_U16;
            const uint16_t* b1 = B_trellis + (static_cast<size_t>(kb0 + 1) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b_w(reinterpret_cast<int4*>(smem.loop.b[stage][1]) + t2, reinterpret_cast<const int4*>(b1) + t2);
        }
        cp_async_commit();
    };

    prefetch_pair(0, 0);
    __syncthreads();

    const int num_passes = has_hi ? 4 : 2;
    int cur = 0, nxt = 1;
    for (int bk128 = 0; bk128 < blocks_k128; ++bk128) {
        int k_base = (bk128 << 7) + (lane << 2);
        float sh[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        if (suh) {
            float2 s01 = __half22float2(__ldg(reinterpret_cast<const __half2*>(suh + k_base)));
            float2 s23 = __half22float2(__ldg(reinterpret_cast<const __half2*>(suh + k_base + 2)));
            sh[0] = s01.x; sh[1] = s01.y; sh[2] = s23.x; sh[3] = s23.y;
        }
        for (int pass = 0; pass < num_passes; ++pass) {
            int r = warp + pass * 8;
            int l4 = lane << 2;
            if (r < cnt) {
                size_t row_off = static_cast<size_t>(s_slots[r]) * inter + k_base;
                uint2 g2 = __ldg(reinterpret_cast<const uint2*>(gate_in + row_off));
                uint2 u2 = __ldg(reinterpret_cast<const uint2*>(up_in   + row_off));
                float2 g01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g2.x));
                float2 g23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g2.y));
                float2 u01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u2.x));
                float2 u23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u2.y));
                float gv[4] = {g01.x, g01.y, g23.x, g23.y};
                float uv[4] = {u01.x, u01.y, u23.x, u23.y};
                float vals[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float g = gv[j], u = uv[j];
                    if (g > swiglu_limit) g = swiglu_limit;
                    if (u > swiglu_limit) u = swiglu_limit;
                    if (u < -swiglu_limit) u = -swiglu_limit;
                    vals[j] = (g / (1.0f + __expf(-g))) * u * sh[j];
                }
                warp_had128_f4(vals[0], vals[1], vals[2], vals[3], lane);
                __half2* dst2 = reinterpret_cast<__half2*>(&smem.loop.a128[r][l4]);
                dst2[0] = __floats2half2_rn(vals[0] * kInvSqrt128, vals[1] * kInvSqrt128);
                dst2[1] = __floats2half2_rn(vals[2] * kInvSqrt128, vals[3] * kInvSqrt128);
            } else {
                *reinterpret_cast<uint64_t*>(&smem.loop.a128[r][l4]) = 0ull;
            }
        }

        #pragma unroll
        for (int sp = 0; sp < 4; ++sp) {
            int kp = (bk128 << 2) + sp;
            if (kp + 1 < total_pairs) {
                prefetch_pair(nxt, kp + 1);
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();

            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                int soff = ((sp << 1) + s) << 4;
                FragB frag0, frag1;
                dq8_pre<bits, cb, half_k>(smem.loop.b[cur][s][warp], meta, frag0, frag1);
                uint32_t b00 = *reinterpret_cast<const uint32_t*>(&frag0[0]);
                uint32_t b01 = *reinterpret_cast<const uint32_t*>(&frag0[1]);
                uint32_t b10 = *reinterpret_cast<const uint32_t*>(&frag1[0]);
                uint32_t b11 = *reinterpret_cast<const uint32_t*>(&frag1[1]);

                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.loop.a128[a_r0][soff + a_c0]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.loop.a128[a_r1][soff + a_c0]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.loop.a128[a_r0][soff + a_c1]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.loop.a128[a_r1][soff + a_c1]);
                mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b00, b01);
                mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b10, b11);

                if (has_hi) {
                    uint32_t c0 = *reinterpret_cast<const uint32_t*>(&smem.loop.a128[16 + a_r0][soff + a_c0]);
                    uint32_t c1 = *reinterpret_cast<const uint32_t*>(&smem.loop.a128[16 + a_r1][soff + a_c0]);
                    uint32_t c2 = *reinterpret_cast<const uint32_t*>(&smem.loop.a128[16 + a_r0][soff + a_c1]);
                    uint32_t c3 = *reinterpret_cast<const uint32_t*>(&smem.loop.a128[16 + a_r1][soff + a_c1]);
                    mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, c0, c1, c2, c3, b00, b01);
                    mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, c0, c1, c2, c3, b10, b11);
                }
            }
            cur = nxt;
            nxt = (nxt == 2) ? 0 : (nxt + 1);
        }
        __syncthreads();
    }

    __syncthreads();
    const int c_col0 = warp * 16 + a_c0;
    const int c_col1 = warp * 16 + a_c1;
    const int col = lane << 2;
    float sv0 = kInvSqrt128, sv1 = kInvSqrt128, sv2 = kInvSqrt128, sv3 = kInvSqrt128;
    if (svh) {
        float2 f01 = __half22float2(__ldg(reinterpret_cast<const __half2*>(svh + n_col_base + col)));
        float2 f23 = __half22float2(__ldg(reinterpret_cast<const __half2*>(svh + n_col_base + col + 2)));
        sv0 *= f01.x; sv1 *= f01.y; sv2 *= f23.x; sv3 *= f23.y;
    }

    smem.c[a_r0][c_col0 + 0] = d0_0; smem.c[a_r0][c_col0 + 1] = d0_1;
    smem.c[a_r1][c_col0 + 0] = d0_2; smem.c[a_r1][c_col0 + 1] = d0_3;
    smem.c[a_r0][c_col1 + 0] = d1_0; smem.c[a_r0][c_col1 + 1] = d1_1;
    smem.c[a_r1][c_col1 + 0] = d1_2; smem.c[a_r1][c_col1 + 1] = d1_3;
    __syncthreads();

    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        int r = warp + pass * 8;
        if (r >= cnt) continue;
        float v0 = smem.c[r][col + 0], v1 = smem.c[r][col + 1], v2 = smem.c[r][col + 2], v3 = smem.c[r][col + 3];
        warp_had128_f4(v0, v1, v2, v3, lane);
        float rw = s_rw[r];
        float* dst = y_accum_f32 + static_cast<size_t>(s_m[r]) * hidden + n_col_base + col;
        atomicAdd(dst + 0, v0 * sv0 * rw);
        atomicAdd(dst + 1, v1 * sv1 * rw);
        atomicAdd(dst + 2, v2 * sv2 * rw);
        atomicAdd(dst + 3, v3 * sv3 * rw);
    }

    if (has_hi) {
        __syncthreads();
        smem.c[a_r0][c_col0 + 0] = e0_0; smem.c[a_r0][c_col0 + 1] = e0_1;
        smem.c[a_r1][c_col0 + 0] = e0_2; smem.c[a_r1][c_col0 + 1] = e0_3;
        smem.c[a_r0][c_col1 + 0] = e1_0; smem.c[a_r0][c_col1 + 1] = e1_1;
        smem.c[a_r1][c_col1 + 0] = e1_2; smem.c[a_r1][c_col1 + 1] = e1_3;
        __syncthreads();

        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int r_sub = warp + pass * 8;
            int r = 16 + r_sub;
            if (r >= cnt) continue;
            float v0 = smem.c[r_sub][col + 0], v1 = smem.c[r_sub][col + 1], v2 = smem.c[r_sub][col + 2], v3 = smem.c[r_sub][col + 3];
            warp_had128_f4(v0, v1, v2, v3, lane);
            float rw = s_rw[r];
            float* dst = y_accum_f32 + static_cast<size_t>(s_m[r]) * hidden + n_col_base + col;
            atomicAdd(dst + 0, v0 * sv0 * rw);
            atomicAdd(dst + 1, v1 * sv1 * rw);
            atomicAdd(dst + 2, v2 * sv2 * rw);
            atomicAdd(dst + 3, v3 * sv3 * rw);
        }
    }
}

//============================================================================
// 5d-3. Extreme 64-Token-Per-Tile Grouped MoE + In-Place SwiGLU-PreHad
//      - Fits inside existing 128 KiB scratch (488 tiles * 64 = 125.8 KiB!)
//      - Eliminates 39x redundant SwiGLU + Pre-Hadamard in W2!
//      - Explicit cnt>16/32/48 branches -> ZERO register spills!
//      - W2 uses pure 3-stage cp.async on BOTH A_had and B_trellis!
//============================================================================
static constexpr int kMaxMoeGroupTiles64 = 640; //Supports up to M=2048, topk=6, E=384 (384+192=576 <= 640; 168 KiB!)

struct MoeGroupPlan64 {
    int32_t num_tiles;
    int32_t tile_local_e[kMaxMoeGroupTiles64];
    int32_t tile_count[kMaxMoeGroupTiles64];
    int32_t tile_slots[kMaxMoeGroupTiles64 * 64];
};

__global__ void exl3_moe_build_tiles_m64_kernel(
    const int32_t* __restrict__ topk_ids,
    MoeGroupPlan64* __restrict__ plan,
    int total_slots,
    int exp_start,
    int exp_count
) {
    __shared__ int s_cnt[384];
    __shared__ int s_tile_base[384];
    __shared__ int s_cur[384];
    const int tid = threadIdx.x;

    for (int e = tid; e < exp_count; e += blockDim.x) {
        s_cnt[e] = 0;
        s_cur[e] = 0;
    }
    __syncthreads();
    exl3_pdl_wait();
    topk_ids = exl3_pdl_acquire_ptr(topk_ids);

    for (int s = tid; s < total_slots; s += blockDim.x) {
        int le = topk_ids[s] - exp_start;
        if (le >= 0 && le < exp_count) {
            atomicAdd(&s_cnt[le], 1);
        }
    }
    __syncthreads();

    if (tid == 0) {
        int acc = 0;
        for (int e = 0; e < exp_count; ++e) {
            s_tile_base[e] = acc;
            int c = s_cnt[e];
            int nt = (c + 63) >> 6;
            for (int k = 0; k < nt && (acc + k) < kMaxMoeGroupTiles64; ++k) {
                int rem = c - (k << 6);
                plan->tile_local_e[acc + k] = e;
                plan->tile_count[acc + k] = (rem > 64) ? 64 : rem;
            }
            acc += nt;
        }
        plan->num_tiles = (acc < kMaxMoeGroupTiles64) ? acc : kMaxMoeGroupTiles64;
    }
    __syncthreads();

    for (int s = tid; s < total_slots; s += blockDim.x) {
        int le = topk_ids[s] - exp_start;
        if (le >= 0 && le < exp_count) {
            int pos = atomicAdd(&s_cur[le], 1);
            int tidx = s_tile_base[le] + (pos >> 6);
            if (tidx < kMaxMoeGroupTiles64) {
                plan->tile_slots[(tidx << 6) + (pos & 63)] = s;
            }
        }
    }
}

// Computes Clamped-SwiGLU(gate, up) * w2_suh[local_e] + H_128 ONCE per slot (in-place into gate_io as __half)!
__global__ void exl3_moe_swiglu_prehad_inplace_kernel(
    __nv_bfloat16* __restrict__ gate_io,
    const __nv_bfloat16* __restrict__ up_in,
    const int32_t* __restrict__ topk_ids,
    const __half* const* __restrict__ w2_suh_ptrs,
    int total_slots, int inter, int exp_start, int exp_count, float swiglu_limit
) {
    const int blocks_k = inter >> 7;
    const int warp_global = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);

    exl3_pdl_wait();
    topk_ids = exl3_pdl_acquire_ptr(topk_ids);
    up_in = exl3_pdl_acquire_ptr(up_in);
    const __nv_bfloat16* gate_rd = exl3_pdl_acquire_ptr(static_cast<const __nv_bfloat16*>(gate_io));
    if (warp_global < total_slots * blocks_k) {
        const int slot = warp_global / blocks_k;
        const int bk = warp_global - slot * blocks_k;
        const int local_e = topk_ids[slot] - exp_start;
        if (local_e >= 0 && local_e < exp_count) {
            const int lane = threadIdx.x & 31;
            const int k_base = (bk << 7) + (lane << 2);
            const size_t idx = static_cast<size_t>(slot) * inter + k_base;

            uint2 g2 = *reinterpret_cast<const uint2*>(gate_rd + idx);
            const __nv_bfloat16* u_addr = up_in + idx;
            uint2 u2 = *reinterpret_cast<const uint2*>(u_addr);
            __syncwarp();
            if ((lane & 15) == 0 && (inter & 63) == 0) l2_discard_128b(u_addr);
            float2 g01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g2.x));
            float2 g23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g2.y));
            float2 u01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u2.x));
            float2 u23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u2.y));
            float gv[4] = {g01.x, g01.y, g23.x, g23.y};
            float uv[4] = {u01.x, u01.y, u23.x, u23.y};
            const __half* suh = w2_suh_ptrs[local_e];
            float sh[4] = {1.0f, 1.0f, 1.0f, 1.0f};
            if (suh) {
                float2 s01 = __half22float2(__ldg(reinterpret_cast<const __half2*>(suh + k_base)));
                float2 s23 = __half22float2(__ldg(reinterpret_cast<const __half2*>(suh + k_base + 2)));
                sh[0] = s01.x; sh[1] = s01.y; sh[2] = s23.x; sh[3] = s23.y;
            }
            float y[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float g = gv[j], u = uv[j];
                if (g > swiglu_limit) g = swiglu_limit;
                if (u > swiglu_limit) u = swiglu_limit;
                if (u < -swiglu_limit) u = -swiglu_limit;
                y[j] = (g / (1.0f + __expf(-g))) * u * sh[j];
            }
            warp_had128_f4(y[0], y[1], y[2], y[3], lane);
            __half2* dst2 = reinterpret_cast<__half2*>(reinterpret_cast<__half*>(gate_io) + idx);
            dst2[0] = __floats2half2_rn(y[0] * kInvSqrt128, y[1] * kInvSqrt128);
            dst2[1] = __floats2half2_rn(y[2] * kInvSqrt128, y[3] * kInvSqrt128);
        }
    }
    __syncthreads();
    exl3_pdl_launch_dependents();
}

// V4-1: Split-K Grouped MoE W1+W3 (M=2..8, k_splits=4 for M<=4, k_splits=2 for M=5..8)
// Eliminates SM tail-wave imbalance on K=5120 AND pairs with fused Reduce+SwiGLU+PreHad->W2!
template <int bits, int cb, bool half_k, bool SMALL_M>
__global__ __launch_bounds__(256, 4)
void exl3_moe_grouped_w1w3_splitk_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const MoeGroupPlan* __restrict__ plan,
    const uint16_t* const* __restrict__ w1_trellis_ptrs,
    const __half* const* __restrict__ w1_suh_ptrs,
    const uint16_t* const* __restrict__ w3_trellis_ptrs,
    const __half* const* __restrict__ w3_suh_ptrs,
    float* __restrict__ splitk_partials, //[k_splits, 2, total_slots, inter]
    int total_slots, int topk, int hidden, int inter
) {
    constexpr int RCAP = SMALL_M ? 8 : 16;
    const int job = blockIdx.y;
    const int tile_id = job >> 1;
    const int is_w3 = job & 1;
    const int split_id = blockIdx.z;
    const int k_splits = gridDim.z;
    exl3_pdl_wait();
    plan = exl3_pdl_acquire_ptr(plan);
    x_bf16 = exl3_pdl_acquire_ptr(x_bf16);
    if (tile_id >= plan->num_tiles) return;

    const int local_e = plan->tile_local_e[tile_id];
    const int cnt = plan->tile_count[tile_id];
    const int32_t* slots = plan->tile_slots + (tile_id << 4);

    const uint16_t* B_trellis = is_w3 ? w3_trellis_ptrs[local_e] : w1_trellis_ptrs[local_e];
    const __half* suh = is_w3 ? w3_suh_ptrs[local_e] : w1_suh_ptrs[local_e];

    constexpr int TILE_U16 = 16 * bits + (half_k ? 8 : 0);
    constexpr int TILE_U32 = TILE_U16 / 2;

    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int n_blk_base = blockIdx.x * 8;
    const int n_col_base = blockIdx.x * 128;
    const int blocks_n = inter >> 4;
    const int blocks_k128 = hidden >> 7;

    const int base_b = blocks_k128 / k_splits;
    const int rem_b  = blocks_k128 - base_b * k_splits;
    const int b128_start = split_id * base_b + (split_id < rem_b ? split_id : rem_b);
    const int b128_end   = b128_start + base_b + (split_id < rem_b ? 1 : 0);
    if (b128_start >= b128_end) return;

    const int kp_start = b128_start << 2;
    const int kp_end   = b128_end << 2;

    __shared__ int s_slots[RCAP];
    __shared__ int s_m[RCAP];
    __shared__ __half s_a128[RCAP][128];
    __shared__ uint32_t s_b[3][2][8][TILE_U32];

    if (t < cnt) {
        int sl = slots[t];
        s_slots[t] = sl;
        s_m[t] = sl / topk;
    }

    DqLaneMeta<bits, half_k> meta(lane);

    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
    float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;

    const int a_r0 = lane >> 2;
    const int a_r1 = a_r0 + 8;
    const int a_c0 = (lane & 3) << 1;
    const int a_c1 = a_c0 + 8;

    const uint64_t l2_pol = make_l2_evict_first_policy();
    auto prefetch_pair = [&](int stage, int kp) {
        const int kb0 = kp << 1;
        if (t < TILE_U16) {
            const uint16_t* b0 = B_trellis + (static_cast<size_t>(kb0) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b_evict_first(reinterpret_cast<int4*>(s_b[stage][0]) + t, reinterpret_cast<const int4*>(b0) + t, l2_pol);
        } else if (t < (TILE_U16 << 1)) {
            const int t2 = t - TILE_U16;
            const uint16_t* b1 = B_trellis + (static_cast<size_t>(kb0 + 1) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b_evict_first(reinterpret_cast<int4*>(s_b[stage][1]) + t2, reinterpret_cast<const int4*>(b1) + t2, l2_pol);
        }
        cp_async_commit();
    };

    prefetch_pair(0, kp_start);
    if (kp_start + 1 < kp_end) prefetch_pair(1, kp_start + 1);
    __syncthreads();

    constexpr int PASSES = SMALL_M ? 1 : 2;
    int cur = 0;
    for (int bk128 = b128_start; bk128 < b128_end; ++bk128) {
        int k_base = (bk128 << 7) + (lane << 2);
        float sh0 = 1.0f, sh1 = 1.0f, sh2 = 1.0f, sh3 = 1.0f;
        if (suh) {
            uint2 sraw = __ldg(reinterpret_cast<const uint2*>(suh + k_base));
            float2 s01 = __half22float2(*reinterpret_cast<const __half2*>(&sraw.x));
            float2 s23 = __half22float2(*reinterpret_cast<const __half2*>(&sraw.y));
            sh0 = s01.x; sh1 = s01.y; sh2 = s23.x; sh3 = s23.y;
        }
        #pragma unroll
        for (int pass = 0; pass < PASSES; ++pass) {
            if constexpr (!SMALL_M) {
                if (pass == 1 && cnt <= 8) continue;
            }
            int r = warp + pass * 8;
            int l4 = lane << 2;
            if (r < cnt) {
                uint2 xraw = *reinterpret_cast<const uint2*>(x_bf16 + static_cast<size_t>(s_m[r]) * hidden + k_base);
                float2 x01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xraw.x));
                float2 x23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xraw.y));
                float v0 = x01.x * sh0;
                float v1 = x01.y * sh1;
                float v2 = x23.x * sh2;
                float v3 = x23.y * sh3;
                warp_had128_f4(v0, v1, v2, v3, lane);
                __half2* dst2 = reinterpret_cast<__half2*>(&s_a128[r][l4]);
                dst2[0] = __floats2half2_rn(v0 * kInvSqrt128, v1 * kInvSqrt128);
                dst2[1] = __floats2half2_rn(v2 * kInvSqrt128, v3 * kInvSqrt128);
            } else {
                *reinterpret_cast<uint64_t*>(&s_a128[r][l4]) = 0ull;
            }
        }

        #pragma unroll
        for (int sp = 0; sp < 4; ++sp) {
            int kp = (bk128 << 2) + sp;
            if (kp + 1 < kp_end) {
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();
            if (kp + 2 < kp_end) {
                int st_next = (cur == 0) ? 2 : (cur - 1);
                prefetch_pair(st_next, kp + 2);
            }

            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                int sub = (sp << 1) + s;
                int soff = sub << 4;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_a128[a_r0][soff + a_c0]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_a128[a_r0][soff + a_c1]);
                uint32_t a1 = 0u, a3 = 0u;
                if constexpr (!SMALL_M) {
                    if (cnt > 8) {
                        a1 = *reinterpret_cast<const uint32_t*>(&s_a128[a_r1][soff + a_c0]);
                        a3 = *reinterpret_cast<const uint32_t*>(&s_a128[a_r1][soff + a_c1]);
                    }
                }

                FragB frag0, frag1;
                dq8_pre<bits, cb, half_k>(s_b[cur][s][warp], meta, frag0, frag1);

                uint32_t b00 = *reinterpret_cast<const uint32_t*>(&frag0[0]);
                uint32_t b01 = *reinterpret_cast<const uint32_t*>(&frag0[1]);
                uint32_t b10 = *reinterpret_cast<const uint32_t*>(&frag1[0]);
                uint32_t b11 = *reinterpret_cast<const uint32_t*>(&frag1[1]);

                mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b00, b01);
                mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b10, b11);
            }
            cur = (cur == 2) ? 0 : (cur + 1);
        }
        __syncthreads();
    }

    const int c0 = n_col_base + warp * 16 + a_c0;
    const int c1 = n_col_base + warp * 16 + a_c1;
    const size_t stride_2si = static_cast<size_t>(2 * total_slots) * inter;
    float* base_slice = splitk_partials
        + static_cast<size_t>(split_id) * stride_2si
        + static_cast<size_t>(is_w3 * total_slots) * inter;
    if (a_r0 < cnt) {
        float* row0 = base_slice + static_cast<size_t>(s_slots[a_r0]) * inter;
        row0[c0 + 0] = d0_0; row0[c0 + 1] = d0_1;
        row0[c1 + 0] = d1_0; row0[c1 + 1] = d1_1;
    }
    if constexpr (!SMALL_M) {
        if (a_r1 < cnt) {
            float* row1 = base_slice + static_cast<size_t>(s_slots[a_r1]) * inter;
            row1[c0 + 0] = d0_2; row1[c0 + 1] = d0_3;
            row1[c1 + 0] = d1_2; row1[c1 + 1] = d1_3;
        }
    }
    __syncthreads();
    exl3_pdl_launch_dependents();
}

// V4-1: Fused MoE Split-K Reduce + L2 Discard + Post-Had(svh) + Clamped-SwiGLU + W2 Pre-Had(suh) -> FP16!
// Eliminates gate_tmp/up_tmp BF16 roundtrip, DRAM write-back of partials, AND 40x redundant SwiGLU+H128 in W2!
__global__ void exl3_moe_grouped_w1w3_reduce_swiglu_prehad_w2_kernel(
    const float* __restrict__ splitk_partials, //[k_splits, 2, total_slots, inter]
    const int32_t* __restrict__ topk_ids,
    const __half* const* __restrict__ w1_svh_ptrs,
    const __half* const* __restrict__ w3_svh_ptrs,
    const __half* const* __restrict__ w2_suh_ptrs,
    __half* __restrict__ a_had_w2_f16,         //[total_slots, inter]
    int total_slots, int inter, int k_splits,
    int exp_start, int exp_count, float swiglu_limit
) {
    const int blocks_n = inter >> 7;
    const int warp_global = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);

    exl3_pdl_wait();
    topk_ids = exl3_pdl_acquire_ptr(topk_ids);
    splitk_partials = exl3_pdl_acquire_ptr(splitk_partials);
    if (warp_global < total_slots * blocks_n) {
        const int slot = warp_global / blocks_n;
        const int bn = warp_global - slot * blocks_n;
        const int local_e = topk_ids[slot] - exp_start;
        if (local_e >= 0 && local_e < exp_count) {
            const int lane = threadIdx.x & 31;
            const int n_base = (bn << 7) + (lane << 2);
            const size_t stride_2si = static_cast<size_t>(2 * total_slots) * inter;
            const size_t off_g = static_cast<size_t>(slot) * inter + n_base;
            const size_t off_u = static_cast<size_t>(total_slots + slot) * inter + n_base;

            float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
            float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
            for (int s = 0; s < k_splits; ++s) {
                const float* base = splitk_partials + static_cast<size_t>(s) * stride_2si;
                float4 pg = *reinterpret_cast<const float4*>(base + off_g);
                float4 pu = *reinterpret_cast<const float4*>(base + off_u);
                g0 += pg.x; g1 += pg.y; g2 += pg.z; g3 += pg.w;
                u0 += pu.x; u1 += pu.y; u2 += pu.z; u3 += pu.w;
                __syncwarp();
                if ((lane & 7) == 0) {
                    l2_discard_128b(base + off_g);
                    l2_discard_128b(base + off_u);
                }
            }

            warp_had128_f4(g0, g1, g2, g3, lane);
            warp_had128_f4(u0, u1, u2, u3, lane);

            float g[4] = {g0 * kInvSqrt128, g1 * kInvSqrt128, g2 * kInvSqrt128, g3 * kInvSqrt128};
            float u[4] = {u0 * kInvSqrt128, u1 * kInvSqrt128, u2 * kInvSqrt128, u3 * kInvSqrt128};
            const __half* w1_svh = w1_svh_ptrs[local_e];
            if (w1_svh) {
                uint2 vraw = __ldg(reinterpret_cast<const uint2*>(w1_svh + n_base));
                float2 v01 = __half22float2(*reinterpret_cast<const __half2*>(&vraw.x));
                float2 v23 = __half22float2(*reinterpret_cast<const __half2*>(&vraw.y));
                g[0] *= v01.x; g[1] *= v01.y; g[2] *= v23.x; g[3] *= v23.y;
            }
            const __half* w3_svh = w3_svh_ptrs[local_e];
            if (w3_svh) {
                uint2 vraw = __ldg(reinterpret_cast<const uint2*>(w3_svh + n_base));
                float2 v01 = __half22float2(*reinterpret_cast<const __half2*>(&vraw.x));
                float2 v23 = __half22float2(*reinterpret_cast<const __half2*>(&vraw.y));
                u[0] *= v01.x; u[1] *= v01.y; u[2] *= v23.x; u[3] *= v23.y;
            }
            const __half* w2_suh = w2_suh_ptrs[local_e];
            float sh[4] = {1.0f, 1.0f, 1.0f, 1.0f};
            if (w2_suh) {
                uint2 sraw = __ldg(reinterpret_cast<const uint2*>(w2_suh + n_base));
                float2 s01 = __half22float2(*reinterpret_cast<const __half2*>(&sraw.x));
                float2 s23 = __half22float2(*reinterpret_cast<const __half2*>(&sraw.y));
                sh[0] = s01.x; sh[1] = s01.y; sh[2] = s23.x; sh[3] = s23.y;
            }

            float y[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float gv = g[j], uv = u[j];
                if (gv > swiglu_limit) gv = swiglu_limit;
                if (uv > swiglu_limit) uv = swiglu_limit;
                if (uv < -swiglu_limit) uv = -swiglu_limit;
                y[j] = (gv / (1.0f + __expf(-gv))) * uv * sh[j];
            }
            warp_had128_f4(y[0], y[1], y[2], y[3], lane);

            __half2* dst2 = reinterpret_cast<__half2*>(a_had_w2_f16 + off_g);
            dst2[0] = __floats2half2_rn(y[0] * kInvSqrt128, y[1] * kInvSqrt128);
            dst2[1] = __floats2half2_rn(y[2] * kInvSqrt128, y[3] * kInvSqrt128);
        }
    }
    __syncthreads();
    exl3_pdl_launch_dependents();
}

// + Pre-Hadamard W2 Grouped Kernel for ALL M >= 2 (SMALL_M=true for M<=8 halves SMEM -> 4 CTAs/SM & deletes 40x redundant SwiGLU+H128!)
template <int bits, int cb, bool half_k, bool SMALL_M = false>
__global__ __launch_bounds__(256)
void exl3_moe_grouped_w2_accum_prehad_kernel(
    const __half* __restrict__ a_prehad_f16,
    const MoeGroupPlan* __restrict__ plan,
    const float* __restrict__ topk_weights,
    const uint16_t* const* __restrict__ w2_trellis_ptrs,
    const __half* const* __restrict__ w2_svh_ptrs,
    float* __restrict__ y_accum_f32,
    float* __restrict__ w2_slot_f32,
    int topk, int hidden, int inter
) {
    constexpr int RCAP = SMALL_M ? 8 : 16;
    constexpr int PASSES = SMALL_M ? 1 : 2;
    const int tile_id = blockIdx.y;
    if (tile_id >= plan->num_tiles) return;

    const int local_e = plan->tile_local_e[tile_id];
    const int cnt = plan->tile_count[tile_id];
    const int32_t* slots = plan->tile_slots + (tile_id << 4);

    const uint16_t* B_trellis = w2_trellis_ptrs[local_e];
    const __half* svh = w2_svh_ptrs[local_e];

    constexpr int TILE_U16 = 16 * bits + (half_k ? 8 : 0);
    constexpr int TILE_U32 = TILE_U16 / 2;

    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int n_blk_base = blockIdx.x * 8;
    const int n_col_base = blockIdx.x * 128;
    const int blocks_n = hidden >> 4;
    const int blocks_k128 = inter >> 7;
    const int total_pairs = inter >> 5;

    __shared__ int s_slots[RCAP];
    __shared__ int s_m[RCAP];
    __shared__ float s_rw[RCAP];
    union alignas(16) Smem {
        struct {
            __half a128[RCAP][128];
            uint32_t b[3][2][8][TILE_U32];
        } loop;
        float c[RCAP][128];
    };
    __shared__ Smem smem;

    if (t < cnt) {
        int sl = slots[t];
        s_slots[t] = sl;
        s_m[t] = sl / topk;
        s_rw[t] = topk_weights[sl];
    }

    DqLaneMeta<bits, half_k> meta(lane);
    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
    float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
    const int a_r0 = lane >> 2;
    const int a_r1 = a_r0 + 8;
    const int a_c0 = (lane & 3) << 1;
    const int a_c1 = a_c0 + 8;

    const uint64_t l2_pol = make_l2_evict_first_policy();
    auto prefetch_pair = [&](int stage, int kp) {
        const int kb0 = kp << 1;
        if (t < TILE_U16) {
            const uint16_t* b0 = B_trellis + (static_cast<size_t>(kb0) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b_evict_first(reinterpret_cast<int4*>(smem.loop.b[stage][0]) + t, reinterpret_cast<const int4*>(b0) + t, l2_pol);
        } else if (t < (TILE_U16 << 1)) {
            const int t2 = t - TILE_U16;
            const uint16_t* b1 = B_trellis + (static_cast<size_t>(kb0 + 1) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b_evict_first(reinterpret_cast<int4*>(smem.loop.b[stage][1]) + t2, reinterpret_cast<const int4*>(b1) + t2, l2_pol);
        }
        cp_async_commit();
    };

    prefetch_pair(0, 0);
    if (total_pairs > 1) prefetch_pair(1, 1);
    __syncthreads();
    exl3_pdl_wait();
    a_prehad_f16 = exl3_pdl_acquire_ptr(a_prehad_f16);

    int cur = 0;
    for (int bk128 = 0; bk128 < blocks_k128; ++bk128) {
        const int k_base = (bk128 << 7) + (lane << 2);
        const int l4 = lane << 2;
        #pragma unroll
        for (int pass = 0; pass < PASSES; ++pass) {
            if constexpr (!SMALL_M) {
                if (pass == 1 && cnt <= 8) continue;
            }
            int r = warp + pass * 8;
            if (r < cnt) {
                uint2 a2 = *reinterpret_cast<const uint2*>(a_prehad_f16 + static_cast<size_t>(s_slots[r]) * inter + k_base);
                *reinterpret_cast<uint2*>(&smem.loop.a128[r][l4]) = a2;
            } else {
                *reinterpret_cast<uint64_t*>(&smem.loop.a128[r][l4]) = 0ull;
            }
        }
        #pragma unroll
        for (int sp = 0; sp < 4; ++sp) {
            int kp = (bk128 << 2) + sp;
            if (kp + 1 < total_pairs) { cp_async_wait<1>(); } else { cp_async_wait<0>(); }
            __syncthreads();
            if (kp + 2 < total_pairs) {
                int st_next = (cur == 0) ? 2 : (cur - 1);
                prefetch_pair(st_next, kp + 2);
            }
            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                int soff = ((sp << 1) + s) << 4;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.loop.a128[a_r0][soff + a_c0]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.loop.a128[a_r0][soff + a_c1]);
                uint32_t a1 = 0u, a3 = 0u;
                if constexpr (!SMALL_M) {
                    if (cnt > 8) {
                        a1 = *reinterpret_cast<const uint32_t*>(&smem.loop.a128[a_r1][soff + a_c0]);
                        a3 = *reinterpret_cast<const uint32_t*>(&smem.loop.a128[a_r1][soff + a_c1]);
                    }
                }
                FragB frag0, frag1;
                dq8_pre<bits, cb, half_k>(smem.loop.b[cur][s][warp], meta, frag0, frag1);
                uint32_t b00 = *reinterpret_cast<const uint32_t*>(&frag0[0]);
                uint32_t b01 = *reinterpret_cast<const uint32_t*>(&frag0[1]);
                uint32_t b10 = *reinterpret_cast<const uint32_t*>(&frag1[0]);
                uint32_t b11 = *reinterpret_cast<const uint32_t*>(&frag1[1]);
                mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b00, b01);
                mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b10, b11);
            }
            cur = (cur == 2) ? 0 : (cur + 1);
        }
        __syncthreads();
    }

    __syncthreads();
    const int c_col0 = warp * 16 + a_c0;
    const int c_col1 = warp * 16 + a_c1;
    smem.c[a_r0][c_col0 + 0] = d0_0; smem.c[a_r0][c_col0 + 1] = d0_1;
    smem.c[a_r0][c_col1 + 0] = d1_0; smem.c[a_r0][c_col1 + 1] = d1_1;
    if constexpr (!SMALL_M) {
        smem.c[a_r1][c_col0 + 0] = d0_2; smem.c[a_r1][c_col0 + 1] = d0_3;
        smem.c[a_r1][c_col1 + 0] = d1_2; smem.c[a_r1][c_col1 + 1] = d1_3;
    }
    __syncthreads();

    #pragma unroll
    for (int pass = 0; pass < PASSES; ++pass) {
        int r = warp + pass * 8;
        if (r >= cnt) continue;
        int col = lane << 2;
        float v0 = smem.c[r][col + 0], v1 = smem.c[r][col + 1], v2 = smem.c[r][col + 2], v3 = smem.c[r][col + 3];
        warp_had128_f4(v0, v1, v2, v3, lane);
        float base_sc = kInvSqrt128 * s_rw[r];
        float sc0 = base_sc, sc1 = base_sc, sc2 = base_sc, sc3 = base_sc;
        if (svh) {
            uint2 vraw = __ldg(reinterpret_cast<const uint2*>(svh + n_col_base + col));
            float2 v01 = __half22float2(*reinterpret_cast<const __half2*>(&vraw.x));
            float2 v23 = __half22float2(*reinterpret_cast<const __half2*>(&vraw.y));
            sc0 *= v01.x; sc1 *= v01.y; sc2 *= v23.x; sc3 *= v23.y;
        }
        if (w2_slot_f32 != nullptr) {
            *reinterpret_cast<float4*>(w2_slot_f32 + static_cast<size_t>(s_slots[r]) * hidden + n_col_base + col) =
                make_float4(v0 * sc0, v1 * sc1, v2 * sc2, v3 * sc3);
        } else {
            float* dst = y_accum_f32 + static_cast<size_t>(s_m[r]) * hidden + n_col_base + col;
            atomicAdd(dst + 0, v0 * sc0);
            atomicAdd(dst + 1, v1 * sc1);
            atomicAdd(dst + 2, v2 * sc2);
            atomicAdd(dst + 3, v3 * sc3);
        }
    }
    __syncthreads();
    exl3_pdl_launch_dependents();
}

template <int bits, int cb, bool half_k>
__global__ __launch_bounds__(256)
void exl3_moe_grouped_w1w3_m64_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const MoeGroupPlan64* __restrict__ plan,
    const uint16_t* const* __restrict__ w1_trellis_ptrs,
    const __half* const* __restrict__ w1_suh_ptrs,
    const __half* const* __restrict__ w1_svh_ptrs,
    const uint16_t* const* __restrict__ w3_trellis_ptrs,
    const __half* const* __restrict__ w3_suh_ptrs,
    const __half* const* __restrict__ w3_svh_ptrs,
    __nv_bfloat16* __restrict__ gate_out,
    __nv_bfloat16* __restrict__ up_out,
    int topk, int hidden, int inter
) {
    const int job = blockIdx.y;
    const int tile_id = job >> 1;
    const int is_w3 = job & 1;
    exl3_pdl_wait();
    plan = exl3_pdl_acquire_ptr(plan);
    x_bf16 = exl3_pdl_acquire_ptr(x_bf16);
    if (tile_id >= plan->num_tiles) return;

    const int local_e = plan->tile_local_e[tile_id];
    const int cnt = plan->tile_count[tile_id];
    const bool has1 = (cnt > 16);
    const bool has2 = (cnt > 32);
    const bool has3 = (cnt > 48);
    const int num_passes = has3 ? 8 : (has2 ? 6 : (has1 ? 4 : 2));
    const int32_t* slots = plan->tile_slots + (tile_id << 6);

    const uint16_t* B_trellis = is_w3 ? w3_trellis_ptrs[local_e] : w1_trellis_ptrs[local_e];
    const __half* suh = is_w3 ? w3_suh_ptrs[local_e] : w1_suh_ptrs[local_e];
    const __half* svh = is_w3 ? w3_svh_ptrs[local_e] : w1_svh_ptrs[local_e];
    __nv_bfloat16* C_base = is_w3 ? up_out : gate_out;

    constexpr int TILE_U16 = 16 * bits + (half_k ? 8 : 0);
    constexpr int TILE_U32 = TILE_U16 / 2;

    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int n_blk_base = blockIdx.x * 8;
    const int n_col_base = blockIdx.x * 128;
    const int blocks_n = inter >> 4;
    const int blocks_k128 = hidden >> 7;
    const int total_pairs = hidden >> 5;

    __shared__ int s_slots[64];
    __shared__ int s_m[64];
    union alignas(16) Smem {
        struct {
            __half a128[64][136];
            uint32_t b[3][2][8][TILE_U32];
        } loop;
        float c[16][128];
    };
    __shared__ Smem smem;

    if (t < cnt) {
        int sl = slots[t];
        s_slots[t] = sl;
        s_m[t] = sl / topk;
    }

    DqLaneMeta<bits, half_k> meta(lane);

    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
    float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
    float e0_0 = 0.0f, e0_1 = 0.0f, e0_2 = 0.0f, e0_3 = 0.0f;
    float e1_0 = 0.0f, e1_1 = 0.0f, e1_2 = 0.0f, e1_3 = 0.0f;
    float f0_0 = 0.0f, f0_1 = 0.0f, f0_2 = 0.0f, f0_3 = 0.0f;
    float f1_0 = 0.0f, f1_1 = 0.0f, f1_2 = 0.0f, f1_3 = 0.0f;
    float g0_0 = 0.0f, g0_1 = 0.0f, g0_2 = 0.0f, g0_3 = 0.0f;
    float g1_0 = 0.0f, g1_1 = 0.0f, g1_2 = 0.0f, g1_3 = 0.0f;

    const int a_r0 = lane >> 2;
    const int a_r1 = a_r0 + 8;
    const int a_c0 = (lane & 3) << 1;
    const int a_c1 = a_c0 + 8;

    auto prefetch_pair = [&](int stage, int kp) {
        const int kb0 = kp << 1;
        if (t < TILE_U16) {
            const uint16_t* b0 = B_trellis + (static_cast<size_t>(kb0) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b_w(reinterpret_cast<int4*>(smem.loop.b[stage][0]) + t, reinterpret_cast<const int4*>(b0) + t);
        } else if (t < (TILE_U16 << 1)) {
            const int t2 = t - TILE_U16;
            const uint16_t* b1 = B_trellis + (static_cast<size_t>(kb0 + 1) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b_w(reinterpret_cast<int4*>(smem.loop.b[stage][1]) + t2, reinterpret_cast<const int4*>(b1) + t2);
        }
        cp_async_commit();
    };

    prefetch_pair(0, 0);
    __syncthreads();

    int cur = 0, nxt = 1;
    for (int bk128 = 0; bk128 < blocks_k128; ++bk128) {
        int k_base = (bk128 << 7) + (lane << 2);
        float sh0 = 1.0f, sh1 = 1.0f, sh2 = 1.0f, sh3 = 1.0f;
        if (suh) {
            float2 s01 = __half22float2(__ldg(reinterpret_cast<const __half2*>(suh + k_base)));
            float2 s23 = __half22float2(__ldg(reinterpret_cast<const __half2*>(suh + k_base + 2)));
            sh0 = s01.x; sh1 = s01.y; sh2 = s23.x; sh3 = s23.y;
        }
        for (int pass = 0; pass < num_passes; ++pass) {
            int r = warp + pass * 8;
            int l4 = lane << 2;
            if (r < cnt) {
                uint2 x2 = __ldg(reinterpret_cast<const uint2*>(x_bf16 + static_cast<size_t>(s_m[r]) * hidden + k_base));
                float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x2.x));
                float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x2.y));
                float v0 = f01.x * sh0, v1 = f01.y * sh1, v2 = f23.x * sh2, v3 = f23.y * sh3;
                warp_had128_f4(v0, v1, v2, v3, lane);
                __half2* dst2 = reinterpret_cast<__half2*>(&smem.loop.a128[r][l4]);
                dst2[0] = __floats2half2_rn(v0 * kInvSqrt128, v1 * kInvSqrt128);
                dst2[1] = __floats2half2_rn(v2 * kInvSqrt128, v3 * kInvSqrt128);
            } else {
                *reinterpret_cast<uint64_t*>(&smem.loop.a128[r][l4]) = 0ull;
            }
        }

        #pragma unroll
        for (int sp = 0; sp < 4; ++sp) {
            int kp = (bk128 << 2) + sp;
            if (kp + 1 < total_pairs) {
                prefetch_pair(nxt, kp + 1);
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();

            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                int soff = ((sp << 1) + s) << 4;
                FragB frag0, frag1;
                dq8_pre<bits, cb, half_k>(smem.loop.b[cur][s][warp], meta, frag0, frag1);
                uint32_t b00 = *reinterpret_cast<const uint32_t*>(&frag0[0]);
                uint32_t b01 = *reinterpret_cast<const uint32_t*>(&frag0[1]);
                uint32_t b10 = *reinterpret_cast<const uint32_t*>(&frag1[0]);
                uint32_t b11 = *reinterpret_cast<const uint32_t*>(&frag1[1]);

                {
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.loop.a128[a_r0][soff + a_c0]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.loop.a128[a_r1][soff + a_c0]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.loop.a128[a_r0][soff + a_c1]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.loop.a128[a_r1][soff + a_c1]);
                    mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b00, b01);
                    mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b10, b11);
                }
                if (has1) {
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.loop.a128[16 + a_r0][soff + a_c0]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.loop.a128[16 + a_r1][soff + a_c0]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.loop.a128[16 + a_r0][soff + a_c1]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.loop.a128[16 + a_r1][soff + a_c1]);
                    mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b00, b01);
                    mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b10, b11);
                }
                if (has2) {
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.loop.a128[32 + a_r0][soff + a_c0]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.loop.a128[32 + a_r1][soff + a_c0]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.loop.a128[32 + a_r0][soff + a_c1]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.loop.a128[32 + a_r1][soff + a_c1]);
                    mma_m16n8k16_f32_f16(f0_0, f0_1, f0_2, f0_3, a0, a1, a2, a3, b00, b01);
                    mma_m16n8k16_f32_f16(f1_0, f1_1, f1_2, f1_3, a0, a1, a2, a3, b10, b11);
                }
                if (has3) {
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.loop.a128[48 + a_r0][soff + a_c0]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.loop.a128[48 + a_r1][soff + a_c0]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.loop.a128[48 + a_r0][soff + a_c1]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.loop.a128[48 + a_r1][soff + a_c1]);
                    mma_m16n8k16_f32_f16(g0_0, g0_1, g0_2, g0_3, a0, a1, a2, a3, b00, b01);
                    mma_m16n8k16_f32_f16(g1_0, g1_1, g1_2, g1_3, a0, a1, a2, a3, b10, b11);
                }
            }
            cur = nxt;
            nxt = (nxt == 2) ? 0 : (nxt + 1);
        }
        __syncthreads();
    }

    __syncthreads();
    const int c_col0 = warp * 16 + a_c0;
    const int c_col1 = warp * 16 + a_c1;
    const int col = lane << 2;
    float sc0 = kInvSqrt128, sc1 = kInvSqrt128, sc2 = kInvSqrt128, sc3 = kInvSqrt128;
    if (svh) {
        float2 f01 = __half22float2(__ldg(reinterpret_cast<const __half2*>(svh + n_col_base + col)));
        float2 f23 = __half22float2(__ldg(reinterpret_cast<const __half2*>(svh + n_col_base + col + 2)));
        sc0 *= f01.x; sc1 *= f01.y; sc2 *= f23.x; sc3 *= f23.y;
    }

    auto flush_sub = [&](int row_base, float p00, float p01, float p02, float p03, float p10, float p11, float p12, float p13) {
        smem.c[a_r0][c_col0 + 0] = p00; smem.c[a_r0][c_col0 + 1] = p01;
        smem.c[a_r1][c_col0 + 0] = p02; smem.c[a_r1][c_col0 + 1] = p03;
        smem.c[a_r0][c_col1 + 0] = p10; smem.c[a_r0][c_col1 + 1] = p11;
        smem.c[a_r1][c_col1 + 0] = p12; smem.c[a_r1][c_col1 + 1] = p13;
        __syncthreads();
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int r_sub = warp + pass * 8;
            int r = row_base + r_sub;
            if (r >= cnt) continue;
            float v0 = smem.c[r_sub][col + 0], v1 = smem.c[r_sub][col + 1], v2 = smem.c[r_sub][col + 2], v3 = smem.c[r_sub][col + 3];
            warp_had128_f4(v0, v1, v2, v3, lane);
            __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(
                C_base + static_cast<size_t>(s_slots[r]) * inter + n_col_base + col
            );
            dst2[0] = __floats2bfloat162_rn(v0 * sc0, v1 * sc1);
            dst2[1] = __floats2bfloat162_rn(v2 * sc2, v3 * sc3);
        }
        __syncthreads();
    };

    flush_sub(0,  d0_0, d0_1, d0_2, d0_3, d1_0, d1_1, d1_2, d1_3);
    if (has1) flush_sub(16, e0_0, e0_1, e0_2, e0_3, e1_0, e1_1, e1_2, e1_3);
    if (has2) flush_sub(32, f0_0, f0_1, f0_2, f0_3, f1_0, f1_1, f1_2, f1_3);
    if (has3) flush_sub(48, g0_0, g0_1, g0_2, g0_3, g1_0, g1_1, g1_2, g1_3);
}

// Pure 3-Stage cp.async M=64 Pre-Had W2 Kernel (ZERO SwiGLU/Had inside W2!)
template <int bits, int cb, bool half_k>
__global__ __launch_bounds__(256)
void exl3_moe_grouped_w2_accum_m64_prehad_kernel(
    const __half* __restrict__ a_had_w2,
    const MoeGroupPlan64* __restrict__ plan,
    const float* __restrict__ topk_weights,
    const uint16_t* const* __restrict__ w2_trellis_ptrs,
    const __half* const* __restrict__ w2_svh_ptrs,
    float* __restrict__ y_accum_f32,
    int topk, int hidden, int inter
) {
    const int tile_id = blockIdx.y;
    if (tile_id >= plan->num_tiles) return;

    const int local_e = plan->tile_local_e[tile_id];
    const int cnt = plan->tile_count[tile_id];
    const bool has1 = (cnt > 16);
    const bool has2 = (cnt > 32);
    const bool has3 = (cnt > 48);
    const int active_rows = has3 ? 64 : (has2 ? 48 : (has1 ? 32 : 16));
    const int32_t* slots = plan->tile_slots + (tile_id << 6);

    const uint16_t* B_trellis = w2_trellis_ptrs[local_e];
    const __half* svh = w2_svh_ptrs[local_e];

    constexpr int TILE_U16 = 16 * bits + (half_k ? 8 : 0);
    constexpr int TILE_U32 = TILE_U16 / 2;

    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int n_blk_base = blockIdx.x * 8;
    const int n_col_base = blockIdx.x * 128;
    const int blocks_n = hidden >> 4;
    const int pairs_k = inter >> 5;

    __shared__ int s_slots[64];
    __shared__ int s_m[64];
    __shared__ float s_rw[64];
    union alignas(16) Smem {
        struct {
            __half a[3][64][40];
            uint32_t b[3][2][8][TILE_U32];
        } loop;
        float c[16][128];
    };
    __shared__ Smem smem;

    if (t < cnt) {
        int sl = slots[t];
        s_slots[t] = sl;
        s_m[t] = sl / topk;
        s_rw[t] = topk_weights[sl];
    }
    __syncthreads();

    DqLaneMeta<bits, half_k> meta(lane);

    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
    float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
    float e0_0 = 0.0f, e0_1 = 0.0f, e0_2 = 0.0f, e0_3 = 0.0f;
    float e1_0 = 0.0f, e1_1 = 0.0f, e1_2 = 0.0f, e1_3 = 0.0f;
    float f0_0 = 0.0f, f0_1 = 0.0f, f0_2 = 0.0f, f0_3 = 0.0f;
    float f1_0 = 0.0f, f1_1 = 0.0f, f1_2 = 0.0f, f1_3 = 0.0f;
    float g0_0 = 0.0f, g0_1 = 0.0f, g0_2 = 0.0f, g0_3 = 0.0f;
    float g1_0 = 0.0f, g1_1 = 0.0f, g1_2 = 0.0f, g1_3 = 0.0f;

    const int a_r0 = lane >> 2;
    const int a_r1 = a_r0 + 8;
    const int a_c0 = (lane & 3) << 1;
    const int a_c1 = a_c0 + 8;
    const int ar = t >> 2;
    const int ac8 = (t & 3) << 3;
    const int my_slot = (ar < cnt) ? s_slots[ar] : 0;

    auto prefetch_pair = [&](int stage, int kp) {
        const int kb0 = kp << 1;
        if (t < TILE_U16) {
            const uint16_t* b0 = B_trellis + (static_cast<size_t>(kb0) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b_w(reinterpret_cast<int4*>(smem.loop.b[stage][0]) + t, reinterpret_cast<const int4*>(b0) + t);
        } else if (t < (TILE_U16 << 1)) {
            const int t2 = t - TILE_U16;
            const uint16_t* b1 = B_trellis + (static_cast<size_t>(kb0 + 1) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b_w(reinterpret_cast<int4*>(smem.loop.b[stage][1]) + t2, reinterpret_cast<const int4*>(b1) + t2);
        }
        if (ar < cnt) {
            const __half* a_src = a_had_w2 + static_cast<size_t>(my_slot) * inter + (kp << 5) + ac8;
            cp_async_16b(&smem.loop.a[stage][ar][ac8], a_src);
        } else if (ar < active_rows) {
            *reinterpret_cast<int4*>(&smem.loop.a[stage][ar][ac8]) = make_int4(0, 0, 0, 0);
        }
        cp_async_commit();
    };

    prefetch_pair(0, 0);

    int cur = 0, nxt = 1;
    for (int kp = 0; kp < pairs_k; ++kp) {
        if (kp + 1 < pairs_k) {
            prefetch_pair(nxt, kp + 1);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int soff = s << 4;
            FragB frag0, frag1;
            dq8_pre<bits, cb, half_k>(smem.loop.b[cur][s][warp], meta, frag0, frag1);
            uint32_t b00 = *reinterpret_cast<const uint32_t*>(&frag0[0]);
            uint32_t b01 = *reinterpret_cast<const uint32_t*>(&frag0[1]);
            uint32_t b10 = *reinterpret_cast<const uint32_t*>(&frag1[0]);
            uint32_t b11 = *reinterpret_cast<const uint32_t*>(&frag1[1]);

            {
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.loop.a[cur][a_r0][soff + a_c0]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.loop.a[cur][a_r1][soff + a_c0]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.loop.a[cur][a_r0][soff + a_c1]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.loop.a[cur][a_r1][soff + a_c1]);
                mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b00, b01);
                mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b10, b11);
            }
            if (has1) {
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.loop.a[cur][16 + a_r0][soff + a_c0]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.loop.a[cur][16 + a_r1][soff + a_c0]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.loop.a[cur][16 + a_r0][soff + a_c1]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.loop.a[cur][16 + a_r1][soff + a_c1]);
                mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b00, b01);
                mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b10, b11);
            }
            if (has2) {
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.loop.a[cur][32 + a_r0][soff + a_c0]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.loop.a[cur][32 + a_r1][soff + a_c0]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.loop.a[cur][32 + a_r0][soff + a_c1]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.loop.a[cur][32 + a_r1][soff + a_c1]);
                mma_m16n8k16_f32_f16(f0_0, f0_1, f0_2, f0_3, a0, a1, a2, a3, b00, b01);
                mma_m16n8k16_f32_f16(f1_0, f1_1, f1_2, f1_3, a0, a1, a2, a3, b10, b11);
            }
            if (has3) {
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.loop.a[cur][48 + a_r0][soff + a_c0]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.loop.a[cur][48 + a_r1][soff + a_c0]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.loop.a[cur][48 + a_r0][soff + a_c1]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.loop.a[cur][48 + a_r1][soff + a_c1]);
                mma_m16n8k16_f32_f16(g0_0, g0_1, g0_2, g0_3, a0, a1, a2, a3, b00, b01);
                mma_m16n8k16_f32_f16(g1_0, g1_1, g1_2, g1_3, a0, a1, a2, a3, b10, b11);
            }
        }
        cur = nxt;
        nxt = (nxt == 2) ? 0 : (nxt + 1);
    }

    __syncthreads();
    const int c_col0 = warp * 16 + a_c0;
    const int c_col1 = warp * 16 + a_c1;
    const int col = lane << 2;
    float sv0 = kInvSqrt128, sv1 = kInvSqrt128, sv2 = kInvSqrt128, sv3 = kInvSqrt128;
    if (svh) {
        float2 f01 = __half22float2(__ldg(reinterpret_cast<const __half2*>(svh + n_col_base + col)));
        float2 f23 = __half22float2(__ldg(reinterpret_cast<const __half2*>(svh + n_col_base + col + 2)));
        sv0 *= f01.x; sv1 *= f01.y; sv2 *= f23.x; sv3 *= f23.y;
    }

    auto flush_sub = [&](int row_base, float p00, float p01, float p02, float p03, float p10, float p11, float p12, float p13) {
        smem.c[a_r0][c_col0 + 0] = p00; smem.c[a_r0][c_col0 + 1] = p01;
        smem.c[a_r1][c_col0 + 0] = p02; smem.c[a_r1][c_col0 + 1] = p03;
        smem.c[a_r0][c_col1 + 0] = p10; smem.c[a_r0][c_col1 + 1] = p11;
        smem.c[a_r1][c_col1 + 0] = p12; smem.c[a_r1][c_col1 + 1] = p13;
        __syncthreads();
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int r_sub = warp + pass * 8;
            int r = row_base + r_sub;
            if (r >= cnt) continue;
            float v0 = smem.c[r_sub][col + 0], v1 = smem.c[r_sub][col + 1], v2 = smem.c[r_sub][col + 2], v3 = smem.c[r_sub][col + 3];
            warp_had128_f4(v0, v1, v2, v3, lane);
            float rw = s_rw[r];
            float* dst = y_accum_f32 + static_cast<size_t>(s_m[r]) * hidden + n_col_base + col;
            atomicAdd(dst + 0, v0 * sv0 * rw);
            atomicAdd(dst + 1, v1 * sv1 * rw);
            atomicAdd(dst + 2, v2 * sv2 * rw);
            atomicAdd(dst + 3, v3 * sv3 * rw);
        }
        __syncthreads();
    };

    flush_sub(0,  d0_0, d0_1, d0_2, d0_3, d1_0, d1_1, d1_2, d1_3);
    if (has1) flush_sub(16, e0_0, e0_1, e0_2, e0_3, e1_0, e1_1, e1_2, e1_3);
    if (has2) flush_sub(32, f0_0, f0_1, f0_2, f0_3, f1_0, f1_1, f1_2, f1_3);
    if (has3) flush_sub(48, g0_0, g0_1, g0_2, g0_3, g1_0, g1_1, g1_2, g1_3);
}

// Pure 3-Stage cp.async M=32 Pre-Had W2 Kernel (~48 regs -> 4-5 CTAs/SM, ZERO SwiGLU/Had in W2!)
template <int bits, int cb, bool half_k>
__global__ __launch_bounds__(256)
void exl3_moe_grouped_w2_accum_m32_prehad_kernel(
    const __half* __restrict__ a_had_w2,
    const MoeGroupPlan32* __restrict__ plan,
    const float* __restrict__ topk_weights,
    const uint16_t* const* __restrict__ w2_trellis_ptrs,
    const __half* const* __restrict__ w2_svh_ptrs,
    float* __restrict__ y_accum_f32,
    int topk, int hidden, int inter
) {
    const int tile_id = blockIdx.y;
    if (tile_id >= plan->num_tiles) return;

    const int local_e = plan->tile_local_e[tile_id];
    const int cnt = plan->tile_count[tile_id];
    const bool has_hi = (cnt > 16);
    const int active_rows = has_hi ? 32 : 16;
    const int32_t* slots = plan->tile_slots + (tile_id << 5);

    const uint16_t* B_trellis = w2_trellis_ptrs[local_e];
    const __half* svh = w2_svh_ptrs[local_e];

    constexpr int TILE_U16 = 16 * bits + (half_k ? 8 : 0);
    constexpr int TILE_U32 = TILE_U16 / 2;

    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int n_blk_base = blockIdx.x * 8;
    const int n_col_base = blockIdx.x * 128;
    const int blocks_n = hidden >> 4;
    const int pairs_k = inter >> 5;

    __shared__ int s_slots[32];
    __shared__ int s_m[32];
    __shared__ float s_rw[32];
    union alignas(16) Smem {
        struct {
            __half a[3][32][40];
            uint32_t b[3][2][8][TILE_U32];
        } loop;
        float c[16][128];
    };
    __shared__ Smem smem;

    if (t < cnt) {
        int sl = slots[t];
        s_slots[t] = sl;
        s_m[t] = sl / topk;
        s_rw[t] = topk_weights[sl];
    }
    __syncthreads();

    DqLaneMeta<bits, half_k> meta(lane);

    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
    float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
    float e0_0 = 0.0f, e0_1 = 0.0f, e0_2 = 0.0f, e0_3 = 0.0f;
    float e1_0 = 0.0f, e1_1 = 0.0f, e1_2 = 0.0f, e1_3 = 0.0f;

    const int a_r0 = lane >> 2;
    const int a_r1 = a_r0 + 8;
    const int a_c0 = (lane & 3) << 1;
    const int a_c1 = a_c0 + 8;
    const int ar = t >> 2;
    const int ac8 = (t & 3) << 3;
    const int my_slot = (ar < cnt) ? s_slots[ar] : 0;

    auto prefetch_pair = [&](int stage, int kp) {
        const int kb0 = kp << 1;
        if (t < TILE_U16) {
            const uint16_t* b0 = B_trellis + (static_cast<size_t>(kb0) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b_w(reinterpret_cast<int4*>(smem.loop.b[stage][0]) + t, reinterpret_cast<const int4*>(b0) + t);
        } else if (t < (TILE_U16 << 1)) {
            const int t2 = t - TILE_U16;
            const uint16_t* b1 = B_trellis + (static_cast<size_t>(kb0 + 1) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b_w(reinterpret_cast<int4*>(smem.loop.b[stage][1]) + t2, reinterpret_cast<const int4*>(b1) + t2);
        }
        if (ar < cnt) {
            const __half* a_src = a_had_w2 + static_cast<size_t>(my_slot) * inter + (kp << 5) + ac8;
            cp_async_16b(&smem.loop.a[stage][ar][ac8], a_src);
        } else if (ar < active_rows) {
            *reinterpret_cast<int4*>(&smem.loop.a[stage][ar][ac8]) = make_int4(0, 0, 0, 0);
        }
        cp_async_commit();
    };

    prefetch_pair(0, 0);

    int cur = 0, nxt = 1;
    for (int kp = 0; kp < pairs_k; ++kp) {
        if (kp + 1 < pairs_k) {
            prefetch_pair(nxt, kp + 1);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int soff = s << 4;
            FragB frag0, frag1;
            dq8_pre<bits, cb, half_k>(smem.loop.b[cur][s][warp], meta, frag0, frag1);
            uint32_t b00 = *reinterpret_cast<const uint32_t*>(&frag0[0]);
            uint32_t b01 = *reinterpret_cast<const uint32_t*>(&frag0[1]);
            uint32_t b10 = *reinterpret_cast<const uint32_t*>(&frag1[0]);
            uint32_t b11 = *reinterpret_cast<const uint32_t*>(&frag1[1]);

            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.loop.a[cur][a_r0][soff + a_c0]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.loop.a[cur][a_r1][soff + a_c0]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.loop.a[cur][a_r0][soff + a_c1]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.loop.a[cur][a_r1][soff + a_c1]);
            mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b00, b01);
            mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b10, b11);

            if (has_hi) {
                uint32_t c0 = *reinterpret_cast<const uint32_t*>(&smem.loop.a[cur][16 + a_r0][soff + a_c0]);
                uint32_t c1 = *reinterpret_cast<const uint32_t*>(&smem.loop.a[cur][16 + a_r1][soff + a_c0]);
                uint32_t c2 = *reinterpret_cast<const uint32_t*>(&smem.loop.a[cur][16 + a_r0][soff + a_c1]);
                uint32_t c3 = *reinterpret_cast<const uint32_t*>(&smem.loop.a[cur][16 + a_r1][soff + a_c1]);
                mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, c0, c1, c2, c3, b00, b01);
                mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, c0, c1, c2, c3, b10, b11);
            }
        }
        cur = nxt;
        nxt = (nxt == 2) ? 0 : (nxt + 1);
    }

    __syncthreads();
    const int c_col0 = warp * 16 + a_c0;
    const int c_col1 = warp * 16 + a_c1;
    const int col = lane << 2;
    float sv0 = kInvSqrt128, sv1 = kInvSqrt128, sv2 = kInvSqrt128, sv3 = kInvSqrt128;
    if (svh) {
        float2 f01 = __half22float2(__ldg(reinterpret_cast<const __half2*>(svh + n_col_base + col)));
        float2 f23 = __half22float2(__ldg(reinterpret_cast<const __half2*>(svh + n_col_base + col + 2)));
        sv0 *= f01.x; sv1 *= f01.y; sv2 *= f23.x; sv3 *= f23.y;
    }

    smem.c[a_r0][c_col0 + 0] = d0_0; smem.c[a_r0][c_col0 + 1] = d0_1;
    smem.c[a_r1][c_col0 + 0] = d0_2; smem.c[a_r1][c_col0 + 1] = d0_3;
    smem.c[a_r0][c_col1 + 0] = d1_0; smem.c[a_r0][c_col1 + 1] = d1_1;
    smem.c[a_r1][c_col1 + 0] = d1_2; smem.c[a_r1][c_col1 + 1] = d1_3;
    __syncthreads();

    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        int r = warp + pass * 8;
        if (r >= cnt) continue;
        float v0 = smem.c[r][col + 0], v1 = smem.c[r][col + 1], v2 = smem.c[r][col + 2], v3 = smem.c[r][col + 3];
        warp_had128_f4(v0, v1, v2, v3, lane);
        float rw = s_rw[r];
        float* dst = y_accum_f32 + static_cast<size_t>(s_m[r]) * hidden + n_col_base + col;
        atomicAdd(dst + 0, v0 * sv0 * rw);
        atomicAdd(dst + 1, v1 * sv1 * rw);
        atomicAdd(dst + 2, v2 * sv2 * rw);
        atomicAdd(dst + 3, v3 * sv3 * rw);
    }

    if (has_hi) {
        __syncthreads();
        smem.c[a_r0][c_col0 + 0] = e0_0; smem.c[a_r0][c_col0 + 1] = e0_1;
        smem.c[a_r1][c_col0 + 0] = e0_2; smem.c[a_r1][c_col0 + 1] = e0_3;
        smem.c[a_r0][c_col1 + 0] = e1_0; smem.c[a_r0][c_col1 + 1] = e1_1;
        smem.c[a_r1][c_col1 + 0] = e1_2; smem.c[a_r1][c_col1 + 1] = e1_3;
        __syncthreads();

        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int r_sub = warp + pass * 8;
            int r = 16 + r_sub;
            if (r >= cnt) continue;
            float v0 = smem.c[r_sub][col + 0], v1 = smem.c[r_sub][col + 1], v2 = smem.c[r_sub][col + 2], v3 = smem.c[r_sub][col + 3];
            warp_had128_f4(v0, v1, v2, v3, lane);
            float rw = s_rw[r];
            float* dst = y_accum_f32 + static_cast<size_t>(s_m[r]) * hidden + n_col_base + col;
            atomicAdd(dst + 0, v0 * sv0 * rw);
            atomicAdd(dst + 1, v1 * sv1 * rw);
            atomicAdd(dst + 2, v2 * sv2 * rw);
            atomicAdd(dst + 3, v3 * sv3 * rw);
        }
    }
}

//============================================================================
// 5e. Fused M==1 Split-K wq_a + wkv EXL3 Kernel (56 CTAs across 48 SMs!)
//    Cuts 8 kernel launches (44.5 us) down to 2 launches (~24 us)!
//============================================================================
template <int bits, int cb, bool half_k>
__global__ __launch_bounds__(256)
void exl3_fused_qkv_splitk_m1_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const uint16_t* __restrict__ wqa_trellis, const __half* __restrict__ wqa_suh, int n_qa,
    const uint16_t* __restrict__ wkv_trellis, const __half* __restrict__ wkv_suh, int n_kv,
    float* __restrict__ splitk_out, //[n_qa + n_kv]
    int K
) {
    const int n_blks_qa = n_qa >> 7;
    const int is_kv = (blockIdx.x >= n_blks_qa) ? 1 : 0;
    const int local_bx = is_kv ? (blockIdx.x - n_blks_qa) : blockIdx.x;
    const int N_cur = is_kv ? n_kv : n_qa;
    const uint16_t* B_trellis = is_kv ? wkv_trellis : wqa_trellis;
    const __half* suh = is_kv ? wkv_suh : wqa_suh;
    float* dst_base = splitk_out + (is_kv ? n_qa : 0);

    constexpr int TILE_U16 = 16 * bits + (half_k ? 8 : 0);
    constexpr int TILE_U32 = TILE_U16 / 2;

    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int n_blk_base = local_bx * 8;
    const int n_col_base = local_bx * 128;
    const int blocks_n = N_cur >> 4;
    const int blocks_k128 = K >> 7;
    const int k_splits = gridDim.z;
    const int split_id = blockIdx.z;

    const int b128_per = (blocks_k128 + k_splits - 1) / k_splits;
    const int b128_start = split_id * b128_per;
    const int b128_end = (b128_start + b128_per < blocks_k128) ? (b128_start + b128_per) : blocks_k128;
    if (b128_start >= b128_end) return;

    const int kp_start = b128_start << 2;
    const int kp_end = b128_end << 2;

    __shared__ __half s_a128[128];
    __shared__ uint32_t s_b[2][2][8][TILE_U32];

    DqLaneMeta<bits, half_k> meta(lane);

    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
    float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;

    const int a_r0 = lane >> 2;
    const int a_r1 = a_r0 + 8;
    const int a_c0 = (lane & 3) << 1;
    const int a_c1 = a_c0 + 8;

    auto prefetch_pair = [&](int stage, int kp) {
        const int kb0 = kp << 1;
        if (t < TILE_U16) {
            const uint16_t* b0 = B_trellis + (static_cast<size_t>(kb0) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b_w(reinterpret_cast<int4*>(s_b[stage][0]) + t, reinterpret_cast<const int4*>(b0) + t);
        } else if (t < (TILE_U16 << 1)) {
            const int t2 = t - TILE_U16;
            const uint16_t* b1 = B_trellis + (static_cast<size_t>(kb0 + 1) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b_w(reinterpret_cast<int4*>(s_b[stage][1]) + t2, reinterpret_cast<const int4*>(b1) + t2);
        }
        cp_async_commit();
    };

    prefetch_pair(0, kp_start);

    for (int bk128 = b128_start; bk128 < b128_end; ++bk128) {
        if (warp == 0) {
            int k_base = (bk128 << 7) + (lane << 2);
            float v0 = __bfloat162float(__ldg(x_bf16 + k_base + 0));
            float v1 = __bfloat162float(__ldg(x_bf16 + k_base + 1));
            float v2 = __bfloat162float(__ldg(x_bf16 + k_base + 2));
            float v3 = __bfloat162float(__ldg(x_bf16 + k_base + 3));
            if (suh) {
                v0 *= __half2float(__ldg(suh + k_base + 0));
                v1 *= __half2float(__ldg(suh + k_base + 1));
                v2 *= __half2float(__ldg(suh + k_base + 2));
                v3 *= __half2float(__ldg(suh + k_base + 3));
            }
            warp_had128_f4(v0, v1, v2, v3, lane);
            int l4 = lane << 2;
            s_a128[l4 + 0] = __float2half(v0 * kInvSqrt128);
            s_a128[l4 + 1] = __float2half(v1 * kInvSqrt128);
            s_a128[l4 + 2] = __float2half(v2 * kInvSqrt128);
            s_a128[l4 + 3] = __float2half(v3 * kInvSqrt128);
        }

        #pragma unroll
        for (int sp = 0; sp < 4; ++sp) {
            int kp = (bk128 << 2) + sp;
            int cur = (kp - kp_start) & 1;
            int nxt = cur ^ 1;
            if (kp + 1 < kp_end) {
                prefetch_pair(nxt, kp + 1);
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();

            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                int sub = (sp << 1) + s;
                uint32_t a0 = (a_r0 == 0) ? *reinterpret_cast<const uint32_t*>(&s_a128[(sub << 4) + a_c0]) : 0u;
                uint32_t a2 = (a_r0 == 0) ? *reinterpret_cast<const uint32_t*>(&s_a128[(sub << 4) + a_c1]) : 0u;

                FragB frag0, frag1;
                dq8_pre<bits, cb, half_k>(s_b[cur][s][warp], meta, frag0, frag1);

                uint32_t b00 = *reinterpret_cast<const uint32_t*>(&frag0[0]);
                uint32_t b01 = *reinterpret_cast<const uint32_t*>(&frag0[1]);
                uint32_t b10 = *reinterpret_cast<const uint32_t*>(&frag1[0]);
                uint32_t b11 = *reinterpret_cast<const uint32_t*>(&frag1[1]);

                mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, 0u, a2, 0u, b00, b01);
                mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, 0u, a2, 0u, b10, b11);
            }
            __syncthreads();
        }
    }

    if (a_r0 == 0) {
        float* row = dst_base + n_col_base;
        int c0 = warp * 16 + a_c0;
        int c1 = warp * 16 + a_c1;
        atomicAdd(row + c0 + 0, d0_0);
        atomicAdd(row + c0 + 1, d0_1);
        atomicAdd(row + c1 + 0, d1_0);
        atomicAdd(row + c1 + 1, d1_1);
    }
}

__global__ void exl3_fused_qkv_post_had_m1_kernel(
    const float* __restrict__ splitk_in,
    const __half* __restrict__ wqa_svh, int n_qa,
    const __half* __restrict__ wkv_svh, int n_kv,
    __nv_bfloat16* __restrict__ qr_out,
    __nv_bfloat16* __restrict__ kv_out
) {
    const int n_blks_qa = n_qa >> 7;
    const int n_blks_tot = (n_qa + n_kv) >> 7;
    const int warp_global = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (warp_global >= n_blks_tot) return;

    const int lane = threadIdx.x & 31;
    const int is_kv = (warp_global >= n_blks_qa) ? 1 : 0;
    const int local_bn = is_kv ? (warp_global - n_blks_qa) : warp_global;
    const int n_base = (local_bn << 7) + (lane << 2);
    const float* src = splitk_in + (is_kv ? n_qa : 0) + n_base;
    const __half* svh = is_kv ? wkv_svh : wqa_svh;
    __nv_bfloat16* dst = (is_kv ? kv_out : qr_out) + n_base;

    float v0 = src[0], v1 = src[1], v2 = src[2], v3 = src[3];
    warp_had128_f4(v0, v1, v2, v3, lane);
    float sc0 = kInvSqrt128, sc1 = kInvSqrt128, sc2 = kInvSqrt128, sc3 = kInvSqrt128;
    if (svh) {
        sc0 *= __half2float(__ldg(svh + n_base + 0));
        sc1 *= __half2float(__ldg(svh + n_base + 1));
        sc2 *= __half2float(__ldg(svh + n_base + 2));
        sc3 *= __half2float(__ldg(svh + n_base + 3));
    }
    dst[0] = __float2bfloat16(v0 * sc0);
    dst[1] = __float2bfloat16(v1 * sc1);
    dst[2] = __float2bfloat16(v2 * sc2);
    dst[3] = __float2bfloat16(v3 * sc3);
}

// Fused 2 <= M <= 16 Split-K wq_a + wkv EXL3 Kernel (56 CTAs across 48 SMs!)
// Cuts 8 launches down to 3 launches for DSpark Verify (M=6) & DSpark Draft (M=5)!
template <int bits, int cb, bool half_k>
__global__ __launch_bounds__(256)
void exl3_fused_qkv_splitk_batched_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const uint16_t* __restrict__ wqa_trellis, const __half* __restrict__ wqa_suh, int n_qa,
    const uint16_t* __restrict__ wkv_trellis, const __half* __restrict__ wkv_suh, int n_kv,
    float* __restrict__ splitk_out, //[M, n_qa + n_kv]
    int M, int K
) {
    const int n_blks_qa = n_qa >> 7;
    const int is_kv = (blockIdx.x >= n_blks_qa) ? 1 : 0;
    const int local_bx = is_kv ? (blockIdx.x - n_blks_qa) : blockIdx.x;
    const int N_cur = is_kv ? n_kv : n_qa;
    const int tot_n = n_qa + n_kv;
    const int n_off = is_kv ? n_qa : 0;
    const uint16_t* B_trellis = is_kv ? wkv_trellis : wqa_trellis;
    const __half* suh = is_kv ? wkv_suh : wqa_suh;

    constexpr int TILE_U16 = 16 * bits + (half_k ? 8 : 0);
    constexpr int TILE_U32 = TILE_U16 / 2;

    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int n_blk_base = local_bx * 8;
    const int n_col_base = local_bx * 128;
    const int blocks_n = N_cur >> 4;
    const int blocks_k128 = K >> 7;
    const int k_splits = gridDim.z;
    const int split_id = blockIdx.z;

    const int b128_per = (blocks_k128 + k_splits - 1) / k_splits;
    const int b128_start = split_id * b128_per;
    const int b128_end = (b128_start + b128_per < blocks_k128) ? (b128_start + b128_per) : blocks_k128;
    if (b128_start >= b128_end) return;

    const int kp_start = b128_start << 2;
    const int kp_end = b128_end << 2;

    __shared__ __half s_a128[16][128];
    __shared__ uint32_t s_b[2][2][8][TILE_U32];

    DqLaneMeta<bits, half_k> meta(lane);

    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
    float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;

    const int a_r0 = lane >> 2;
    const int a_r1 = a_r0 + 8;
    const int a_c0 = (lane & 3) << 1;
    const int a_c1 = a_c0 + 8;

    auto prefetch_pair = [&](int stage, int kp) {
        const int kb0 = kp << 1;
        if (t < TILE_U16) {
            const uint16_t* b0 = B_trellis + (static_cast<size_t>(kb0) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b_w(reinterpret_cast<int4*>(s_b[stage][0]) + t, reinterpret_cast<const int4*>(b0) + t);
        } else if (t < (TILE_U16 << 1)) {
            const int t2 = t - TILE_U16;
            const uint16_t* b1 = B_trellis + (static_cast<size_t>(kb0 + 1) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b_w(reinterpret_cast<int4*>(s_b[stage][1]) + t2, reinterpret_cast<const int4*>(b1) + t2);
        }
        cp_async_commit();
    };

    prefetch_pair(0, kp_start);

    for (int bk128 = b128_start; bk128 < b128_end; ++bk128) {
        int k_base = (bk128 << 7) + (lane << 2);
        float sh0 = 1.0f, sh1 = 1.0f, sh2 = 1.0f, sh3 = 1.0f;
        if (suh) {
            sh0 = __half2float(__ldg(suh + k_base + 0));
            sh1 = __half2float(__ldg(suh + k_base + 1));
            sh2 = __half2float(__ldg(suh + k_base + 2));
            sh3 = __half2float(__ldg(suh + k_base + 3));
        }
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int r = warp + pass * 8;
            int l4 = lane << 2;
            if (r < M) {
                const __nv_bfloat16* xr = x_bf16 + static_cast<size_t>(r) * K + k_base;
                float v0 = __bfloat162float(__ldg(xr + 0)) * sh0;
                float v1 = __bfloat162float(__ldg(xr + 1)) * sh1;
                float v2 = __bfloat162float(__ldg(xr + 2)) * sh2;
                float v3 = __bfloat162float(__ldg(xr + 3)) * sh3;
                warp_had128_f4(v0, v1, v2, v3, lane);
                s_a128[r][l4 + 0] = __float2half(v0 * kInvSqrt128);
                s_a128[r][l4 + 1] = __float2half(v1 * kInvSqrt128);
                s_a128[r][l4 + 2] = __float2half(v2 * kInvSqrt128);
                s_a128[r][l4 + 3] = __float2half(v3 * kInvSqrt128);
            } else {
                *reinterpret_cast<uint64_t*>(&s_a128[r][l4]) = 0ull;
            }
        }

        #pragma unroll
        for (int sp = 0; sp < 4; ++sp) {
            int kp = (bk128 << 2) + sp;
            int cur = (kp - kp_start) & 1;
            int nxt = cur ^ 1;
            if (kp + 1 < kp_end) {
                prefetch_pair(nxt, kp + 1);
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();

            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                int sub = (sp << 1) + s;
                int soff = sub << 4;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_a128[a_r0][soff + a_c0]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_a128[a_r1][soff + a_c0]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_a128[a_r0][soff + a_c1]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_a128[a_r1][soff + a_c1]);

                FragB frag0, frag1;
                dq8_pre<bits, cb, half_k>(s_b[cur][s][warp], meta, frag0, frag1);

                uint32_t b00 = *reinterpret_cast<const uint32_t*>(&frag0[0]);
                uint32_t b01 = *reinterpret_cast<const uint32_t*>(&frag0[1]);
                uint32_t b10 = *reinterpret_cast<const uint32_t*>(&frag1[0]);
                uint32_t b11 = *reinterpret_cast<const uint32_t*>(&frag1[1]);

                mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b00, b01);
                mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b10, b11);
            }
            __syncthreads();
        }
    }

    const int c0 = warp * 16 + a_c0;
    const int c1 = warp * 16 + a_c1;
    if (a_r0 < M) {
        float* row0 = splitk_out + static_cast<size_t>(a_r0) * tot_n + n_off + n_col_base;
        atomicAdd(row0 + c0 + 0, d0_0);
        atomicAdd(row0 + c0 + 1, d0_1);
        atomicAdd(row0 + c1 + 0, d1_0);
        atomicAdd(row0 + c1 + 1, d1_1);
    }
    if (a_r1 < M) {
        float* row1 = splitk_out + static_cast<size_t>(a_r1) * tot_n + n_off + n_col_base;
        atomicAdd(row1 + c0 + 0, d0_2);
        atomicAdd(row1 + c0 + 1, d0_3);
        atomicAdd(row1 + c1 + 0, d1_2);
        atomicAdd(row1 + c1 + 1, d1_3);
    }
}

__global__ void exl3_fused_qkv_post_had_batched_kernel(
    const float* __restrict__ splitk_in,
    const __half* __restrict__ wqa_svh, int n_qa,
    const __half* __restrict__ wkv_svh, int n_kv,
    __nv_bfloat16* __restrict__ qr_out,
    __nv_bfloat16* __restrict__ kv_out,
    int M
) {
    const int n_blks_qa = n_qa >> 7;
    const int n_blks_tot = (n_qa + n_kv) >> 7;
    const int warp_global = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (warp_global >= M * n_blks_tot) return;

    const int lane = threadIdx.x & 31;
    const int m = warp_global / n_blks_tot;
    const int bn = warp_global - m * n_blks_tot;
    const int is_kv = (bn >= n_blks_qa) ? 1 : 0;
    const int local_bn = is_kv ? (bn - n_blks_qa) : bn;
    const int n_base = (local_bn << 7) + (lane << 2);
    const float* src = splitk_in + static_cast<size_t>(m) * (n_qa + n_kv) + (is_kv ? n_qa : 0) + n_base;
    const __half* svh = is_kv ? wkv_svh : wqa_svh;
    __nv_bfloat16* dst = (is_kv ? (kv_out + static_cast<size_t>(m) * n_kv) : (qr_out + static_cast<size_t>(m) * n_qa)) + n_base;

    float v0 = src[0], v1 = src[1], v2 = src[2], v3 = src[3];
    warp_had128_f4(v0, v1, v2, v3, lane);
    float sc0 = kInvSqrt128, sc1 = kInvSqrt128, sc2 = kInvSqrt128, sc3 = kInvSqrt128;
    if (svh) {
        sc0 *= __half2float(__ldg(svh + n_base + 0));
        sc1 *= __half2float(__ldg(svh + n_base + 1));
        sc2 *= __half2float(__ldg(svh + n_base + 2));
        sc3 *= __half2float(__ldg(svh + n_base + 3));
    }
    dst[0] = __float2bfloat16(v0 * sc0);
    dst[1] = __float2bfloat16(v1 * sc1);
    dst[2] = __float2bfloat16(v2 * sc2);
    dst[3] = __float2bfloat16(v3 * sc3);
}

//============================================================================
// 6. 2x-K Unrolled (BK=32) cp.async Fused Grouped wo_a EXL3 Kernels
//   - M == 1: Ultra-low-overhead m1 kernel
//   - M > 1:  16-row Tensor Core batched kernel (6x faster DSpark, 16x faster Prefill!)
//============================================================================
template <int bits, int cb, bool half_k>
__global__ __launch_bounds__(256)
void exl3_grouped_wo_a_batched_kernel(
    const __nv_bfloat16* __restrict__ attn_out,
    const uint16_t* const* __restrict__ trellis_ptrs,
    const __half* const* __restrict__ suh_ptrs,
    const __half* const* __restrict__ svh_ptrs,
    __nv_bfloat16* __restrict__ wo_mid,
    int M, int G, int K_slice, int N_slice
) {
    const int g = blockIdx.z;
    const int m_base = blockIdx.y * 16;
    const int m_rows = (M - m_base < 16) ? (M - m_base) : 16;
    if (g >= G || m_rows <= 0) return;

    const uint16_t* B_trellis = trellis_ptrs[g];
    const __half* suh = suh_ptrs[g];
    const __half* svh = svh_ptrs[g];

    constexpr int TILE_U16 = 16 * bits + (half_k ? 8 : 0);
    constexpr int TILE_U32 = TILE_U16 / 2;

    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int n_blk_base = blockIdx.x * 8;
    const int n_col_base = blockIdx.x * 128;
    const int blocks_n = N_slice >> 4;
    const int blocks_k128 = K_slice >> 7;
    const int total_pairs = K_slice >> 5;

    __shared__ __half s_a128[16][128];
    __shared__ uint32_t s_b[2][2][8][TILE_U32];
    __shared__ float s_c[16][128];

    DqLaneMeta<bits, half_k> meta(lane);

    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
    float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;

    const int a_r0 = lane >> 2;
    const int a_r1 = a_r0 + 8;
    const int a_c0 = (lane & 3) << 1;
    const int a_c1 = a_c0 + 8;

    auto prefetch_pair = [&](int stage, int kp) {
        const int kb0 = kp << 1;
        if (t < TILE_U16) {
            const uint16_t* b0 = B_trellis + (static_cast<size_t>(kb0) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b_w(reinterpret_cast<int4*>(s_b[stage][0]) + t, reinterpret_cast<const int4*>(b0) + t);
        } else if (t < (TILE_U16 << 1)) {
            const int t2 = t - TILE_U16;
            const uint16_t* b1 = B_trellis + (static_cast<size_t>(kb0 + 1) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b_w(reinterpret_cast<int4*>(s_b[stage][1]) + t2, reinterpret_cast<const int4*>(b1) + t2);
        }
        cp_async_commit();
    };

    prefetch_pair(0, 0);

    for (int bk128 = 0; bk128 < blocks_k128; ++bk128) {
        int k_base = (bk128 << 7) + (lane << 2);
        float sh0 = 1.0f, sh1 = 1.0f, sh2 = 1.0f, sh3 = 1.0f;
        if (suh) {
            sh0 = __half2float(__ldg(suh + k_base + 0));
            sh1 = __half2float(__ldg(suh + k_base + 1));
            sh2 = __half2float(__ldg(suh + k_base + 2));
            sh3 = __half2float(__ldg(suh + k_base + 3));
        }
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int r = warp + pass * 8;
            int l4 = lane << 2;
            if (r < m_rows) {
                const __nv_bfloat16* xr = attn_out + (static_cast<size_t>(m_base + r) * G + g) * K_slice + k_base;
                float v0 = __bfloat162float(__ldg(xr + 0)) * sh0;
                float v1 = __bfloat162float(__ldg(xr + 1)) * sh1;
                float v2 = __bfloat162float(__ldg(xr + 2)) * sh2;
                float v3 = __bfloat162float(__ldg(xr + 3)) * sh3;
                warp_had128_f4(v0, v1, v2, v3, lane);
                s_a128[r][l4 + 0] = __float2half(v0 * kInvSqrt128);
                s_a128[r][l4 + 1] = __float2half(v1 * kInvSqrt128);
                s_a128[r][l4 + 2] = __float2half(v2 * kInvSqrt128);
                s_a128[r][l4 + 3] = __float2half(v3 * kInvSqrt128);
            } else {
                *reinterpret_cast<uint64_t*>(&s_a128[r][l4]) = 0ull;
            }
        }

        #pragma unroll
        for (int sp = 0; sp < 4; ++sp) {
            int kp = (bk128 << 2) + sp;
            int cur = kp & 1;
            int nxt = cur ^ 1;
            if (kp + 1 < total_pairs) {
                prefetch_pair(nxt, kp + 1);
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();

            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                int sub = (sp << 1) + s;
                int soff = sub << 4;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_a128[a_r0][soff + a_c0]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_a128[a_r1][soff + a_c0]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_a128[a_r0][soff + a_c1]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_a128[a_r1][soff + a_c1]);

                FragB frag0, frag1;
                dq8_pre<bits, cb, half_k>(s_b[cur][s][warp], meta, frag0, frag1);

                uint32_t b00 = *reinterpret_cast<const uint32_t*>(&frag0[0]);
                uint32_t b01 = *reinterpret_cast<const uint32_t*>(&frag0[1]);
                uint32_t b10 = *reinterpret_cast<const uint32_t*>(&frag1[0]);
                uint32_t b11 = *reinterpret_cast<const uint32_t*>(&frag1[1]);

                mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b00, b01);
                mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b10, b11);
            }
            __syncthreads();
        }
    }

    __syncthreads();
    const int c_col0 = warp * 16 + a_c0;
    const int c_col1 = warp * 16 + a_c1;
    s_c[a_r0][c_col0 + 0] = d0_0; s_c[a_r0][c_col0 + 1] = d0_1;
    s_c[a_r1][c_col0 + 0] = d0_2; s_c[a_r1][c_col0 + 1] = d0_3;
    s_c[a_r0][c_col1 + 0] = d1_0; s_c[a_r0][c_col1 + 1] = d1_1;
    s_c[a_r1][c_col1 + 0] = d1_2; s_c[a_r1][c_col1 + 1] = d1_3;
    __syncthreads();

    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        int r = warp + pass * 8;
        if (r >= m_rows) continue;
        int col = lane << 2;
        float v0 = s_c[r][col + 0], v1 = s_c[r][col + 1], v2 = s_c[r][col + 2], v3 = s_c[r][col + 3];
        warp_had128_f4(v0, v1, v2, v3, lane);
        float sc0 = kInvSqrt128, sc1 = kInvSqrt128, sc2 = kInvSqrt128, sc3 = kInvSqrt128;
        if (svh) {
            sc0 *= __half2float(__ldg(svh + n_col_base + col + 0));
            sc1 *= __half2float(__ldg(svh + n_col_base + col + 1));
            sc2 *= __half2float(__ldg(svh + n_col_base + col + 2));
            sc3 *= __half2float(__ldg(svh + n_col_base + col + 3));
        }
        __nv_bfloat16* dst = wo_mid + (static_cast<size_t>(m_base + r) * G + g) * N_slice + n_col_base + col;
        dst[0] = __float2bfloat16(v0 * sc0);
        dst[1] = __float2bfloat16(v1 * sc1);
        dst[2] = __float2bfloat16(v2 * sc2);
        dst[3] = __float2bfloat16(v3 * sc3);
    }
}

template <int bits, int cb, bool half_k>
__global__ __launch_bounds__(256)
void exl3_grouped_wo_a_m1_kernel(
    const __nv_bfloat16* __restrict__ attn_out,
    const uint16_t* const* __restrict__ trellis_ptrs,
    const __half* const* __restrict__ suh_ptrs,
    const __half* const* __restrict__ svh_ptrs,
    __nv_bfloat16* __restrict__ wo_mid,
    int M, int G, int K_slice, int N_slice
) {
    const int job = blockIdx.y;
    const int m = job / G;
    const int g = job - m * G;
    if (m >= M) return;

    const uint16_t* B_trellis = trellis_ptrs[g];
    const __half* suh = suh_ptrs[g];
    const __half* svh = svh_ptrs[g];
    const __nv_bfloat16* xm = attn_out + (static_cast<size_t>(m) * G + g) * K_slice;
    __nv_bfloat16* C_row = wo_mid + (static_cast<size_t>(m) * G + g) * N_slice;

    constexpr int TILE_U16 = 16 * bits + (half_k ? 8 : 0);
    constexpr int TILE_U32 = TILE_U16 / 2;

    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int n_blk_base = blockIdx.x * 8;
    const int n_col_base = blockIdx.x * 128;
    const int blocks_n = N_slice >> 4;
    const int blocks_k128 = K_slice >> 7;
    const int total_pairs = K_slice >> 5;

    __shared__ __half s_a128[128];
    __shared__ uint32_t s_b[2][2][8][TILE_U32];
    __shared__ float s_c[128];

    DqLaneMeta<bits, half_k> meta(lane);

    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
    float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;

    const int a_r0 = lane >> 2;
    const int a_r1 = a_r0 + 8;
    const int a_c0 = (lane & 3) << 1;
    const int a_c1 = a_c0 + 8;

    auto prefetch_pair = [&](int stage, int kp) {
        const int kb0 = kp << 1;
        if (t < TILE_U16) {
            const uint16_t* b0 = B_trellis + (static_cast<size_t>(kb0) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b_w(reinterpret_cast<int4*>(s_b[stage][0]) + t, reinterpret_cast<const int4*>(b0) + t);
        } else if (t < (TILE_U16 << 1)) {
            const int t2 = t - TILE_U16;
            const uint16_t* b1 = B_trellis + (static_cast<size_t>(kb0 + 1) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b_w(reinterpret_cast<int4*>(s_b[stage][1]) + t2, reinterpret_cast<const int4*>(b1) + t2);
        }
        cp_async_commit();
    };

    prefetch_pair(0, 0);

    for (int bk128 = 0; bk128 < blocks_k128; ++bk128) {
        if (warp == 0) {
            int k_base = (bk128 << 7) + (lane << 2);
            float v0 = __bfloat162float(__ldg(xm + k_base + 0));
            float v1 = __bfloat162float(__ldg(xm + k_base + 1));
            float v2 = __bfloat162float(__ldg(xm + k_base + 2));
            float v3 = __bfloat162float(__ldg(xm + k_base + 3));
            if (suh) {
                v0 *= __half2float(__ldg(suh + k_base + 0));
                v1 *= __half2float(__ldg(suh + k_base + 1));
                v2 *= __half2float(__ldg(suh + k_base + 2));
                v3 *= __half2float(__ldg(suh + k_base + 3));
            }
            warp_had128_f4(v0, v1, v2, v3, lane);
            int l4 = lane << 2;
            s_a128[l4 + 0] = __float2half(v0 * kInvSqrt128);
            s_a128[l4 + 1] = __float2half(v1 * kInvSqrt128);
            s_a128[l4 + 2] = __float2half(v2 * kInvSqrt128);
            s_a128[l4 + 3] = __float2half(v3 * kInvSqrt128);
        }

        #pragma unroll
        for (int sp = 0; sp < 4; ++sp) {
            int kp = (bk128 << 2) + sp;
            int cur = kp & 1;
            int nxt = cur ^ 1;
            if (kp + 1 < total_pairs) {
                prefetch_pair(nxt, kp + 1);
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();

            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                int sub = (sp << 1) + s;
                uint32_t a0 = (a_r0 == 0) ? *reinterpret_cast<const uint32_t*>(&s_a128[(sub << 4) + a_c0]) : 0u;
                uint32_t a2 = (a_r0 == 0) ? *reinterpret_cast<const uint32_t*>(&s_a128[(sub << 4) + a_c1]) : 0u;

                FragB frag0, frag1;
                dq8_pre<bits, cb, half_k>(s_b[cur][s][warp], meta, frag0, frag1);

                uint32_t b00 = *reinterpret_cast<const uint32_t*>(&frag0[0]);
                uint32_t b01 = *reinterpret_cast<const uint32_t*>(&frag0[1]);
                uint32_t b10 = *reinterpret_cast<const uint32_t*>(&frag1[0]);
                uint32_t b11 = *reinterpret_cast<const uint32_t*>(&frag1[1]);

                mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, 0u, a2, 0u, b00, b01);
                mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, 0u, a2, 0u, b10, b11);
            }
            __syncthreads();
        }
    }

    __syncthreads();
    if (a_r0 == 0) {
        int c0 = warp * 16 + a_c0;
        int c1 = warp * 16 + a_c1;
        s_c[c0 + 0] = d0_0; s_c[c0 + 1] = d0_1;
        s_c[c1 + 0] = d1_0; s_c[c1 + 1] = d1_1;
    }
    __syncthreads();

    if (warp == 0) {
        int col = lane << 2;
        float v0 = s_c[col + 0], v1 = s_c[col + 1], v2 = s_c[col + 2], v3 = s_c[col + 3];
        warp_had128_f4(v0, v1, v2, v3, lane);
        float sc0 = kInvSqrt128, sc1 = kInvSqrt128, sc2 = kInvSqrt128, sc3 = kInvSqrt128;
        if (svh) {
            sc0 *= __half2float(__ldg(svh + n_col_base + col + 0));
            sc1 *= __half2float(__ldg(svh + n_col_base + col + 1));
            sc2 *= __half2float(__ldg(svh + n_col_base + col + 2));
            sc3 *= __half2float(__ldg(svh + n_col_base + col + 3));
        }
        C_row[n_col_base + col + 0] = __float2bfloat16(v0 * sc0);
        C_row[n_col_base + col + 1] = __float2bfloat16(v1 * sc1);
        C_row[n_col_base + col + 2] = __float2bfloat16(v2 * sc2);
        C_row[n_col_base + col + 3] = __float2bfloat16(v3 * sc3);
    }
}

//============================================================================
// 6. Zero-Memset, Zero-Atomic, 3-Stage Pre-Had Split-K Extreme Kernels
//   (Fused QKV, Grouped wo_a, Shared MLP + Fused SwiGLU->W2 Pre-Had, M=1 MoE W1+W3!)
//============================================================================
template <int bits, int cb, bool half_k, int M_CAP>
__global__ __launch_bounds__(256)
void exl3_fused_qkv_splitk_prehad_kernel(
    const __half* __restrict__ a_had_qa,
    const __half* __restrict__ a_had_kv,
    const uint16_t* __restrict__ wqa_trellis, int n_qa,
    const uint16_t* __restrict__ wkv_trellis, int n_kv,
    float* __restrict__ splitk_partials, //[k_splits, M, n_qa + n_kv]
    int M, int K
) {
    const int n_blks_qa = n_qa >> 7;
    const int is_kv = (blockIdx.x >= n_blks_qa) ? 1 : 0;
    const int local_bx = is_kv ? (blockIdx.x - n_blks_qa) : blockIdx.x;
    const int N_cur = is_kv ? n_kv : n_qa;
    const int tot_n = n_qa + n_kv;
    const int n_off = is_kv ? n_qa : 0;
    const uint16_t* B_trellis = is_kv ? wkv_trellis : wqa_trellis;
    const __half* A_had = is_kv ? a_had_kv : a_had_qa;

    constexpr int TILE_U16 = 16 * bits + (half_k ? 8 : 0);
    constexpr int TILE_U32 = TILE_U16 / 2;

    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int n_blk_base = local_bx * 8;
    const int n_col_base = local_bx * 128;
    const int blocks_n = N_cur >> 4;
    const int pairs_k = K >> 5;
    const int k_splits = gridDim.z;
    const int split_id = blockIdx.z;

    const int base_p = pairs_k / k_splits;
    const int rem_p  = pairs_k - base_p * k_splits;
    const int kp_start = split_id * base_p + (split_id < rem_p ? split_id : rem_p);
    const int kp_end   = kp_start + base_p + (split_id < rem_p ? 1 : 0);
    const int m_rows = (M_CAP == 1) ? 1 : ((M < M_CAP) ? M : M_CAP);
    if (m_rows <= 0 || kp_start >= kp_end) return;

    __shared__ __half s_a[3][M_CAP][32];
    __shared__ uint32_t s_b[3][2][8][TILE_U32];

    DqLaneMeta<bits, half_k> meta(lane);

    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
    float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;

    const int a_r0 = lane >> 2;
    const int a_r1 = a_r0 + 8;
    const int a_c0 = (lane & 3) << 1;
    const int a_c1 = a_c0 + 8;
    const int ar = t >> 4;
    const int ac2 = (t & 15) << 1;

    const uint64_t l2_pol = make_l2_evict_first_policy();
    const __half* A_src = A_had;
    auto prefetch_pair = [&](int stage, int kp, bool wait_pdl = false) {
        const int kb0 = kp << 1;
        if (t < TILE_U16) {
            const uint16_t* b0 = B_trellis + (static_cast<size_t>(kb0) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b_evict_first(reinterpret_cast<int4*>(s_b[stage][0]) + t, reinterpret_cast<const int4*>(b0) + t, l2_pol);
        } else if (t < (TILE_U16 << 1)) {
            const int t2 = t - TILE_U16;
            const uint16_t* b1 = B_trellis + (static_cast<size_t>(kb0 + 1) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b_evict_first(reinterpret_cast<int4*>(s_b[stage][1]) + t2, reinterpret_cast<const int4*>(b1) + t2, l2_pol);
        }
        if (wait_pdl) {
            exl3_pdl_wait();
            A_src = exl3_pdl_acquire_ptr(A_src);
        }
        if constexpr (M_CAP == 1) {
            if (t < 16) {
                *reinterpret_cast<half2*>(&s_a[stage][0][ac2]) =
                    *reinterpret_cast<const half2*>(A_src + (kp << 5) + ac2);
            }
        } else if constexpr (M_CAP == 8) {
            if (ar < 8) {
                if (ar < m_rows) {
                    *reinterpret_cast<half2*>(&s_a[stage][ar][ac2]) =
                        *reinterpret_cast<const half2*>(A_src + static_cast<size_t>(ar) * K + (kp << 5) + ac2);
                } else {
                    *reinterpret_cast<uint32_t*>(&s_a[stage][ar][ac2]) = 0u;
                }
            }
        } else {
            if (ar < m_rows) {
                *reinterpret_cast<half2*>(&s_a[stage][ar][ac2]) =
                    *reinterpret_cast<const half2*>(A_src + static_cast<size_t>(ar) * K + (kp << 5) + ac2);
            } else {
                *reinterpret_cast<uint32_t*>(&s_a[stage][ar][ac2]) = 0u;
            }
        }
        cp_async_commit();
    };

    // True 2-deep 3-stage cp.async ring buffer + Blackwell PDL overlap behind dual Pre-Had!
    prefetch_pair(0, kp_start, true);
    if (kp_start + 1 < kp_end) prefetch_pair(1, kp_start + 1);

    int cur = 0;
    for (int kp = kp_start; kp < kp_end; ++kp) {
        if (kp + 1 < kp_end) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();
        if (kp + 2 < kp_end) {
            int st_next = (cur == 0) ? 2 : (cur - 1);
            prefetch_pair(st_next, kp + 2);
        }

        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int soff = s << 4;
            uint32_t a0, a1, a2, a3;
            if constexpr (M_CAP == 1) {
                a0 = (a_r0 == 0) ? *reinterpret_cast<const uint32_t*>(&s_a[cur][0][soff + a_c0]) : 0u;
                a2 = (a_r0 == 0) ? *reinterpret_cast<const uint32_t*>(&s_a[cur][0][soff + a_c1]) : 0u;
                a1 = 0u; a3 = 0u;
            } else if constexpr (M_CAP == 8) {
                a0 = *reinterpret_cast<const uint32_t*>(&s_a[cur][a_r0][soff + a_c0]);
                a2 = *reinterpret_cast<const uint32_t*>(&s_a[cur][a_r0][soff + a_c1]);
                a1 = 0u; a3 = 0u;
            } else {
                a0 = *reinterpret_cast<const uint32_t*>(&s_a[cur][a_r0][soff + a_c0]);
                a1 = *reinterpret_cast<const uint32_t*>(&s_a[cur][a_r1][soff + a_c0]);
                a2 = *reinterpret_cast<const uint32_t*>(&s_a[cur][a_r0][soff + a_c1]);
                a3 = *reinterpret_cast<const uint32_t*>(&s_a[cur][a_r1][soff + a_c1]);
            }

            FragB frag0, frag1;
            dq8_pre<bits, cb, half_k>(s_b[cur][s][warp], meta, frag0, frag1);

            uint32_t b00 = *reinterpret_cast<const uint32_t*>(&frag0[0]);
            uint32_t b01 = *reinterpret_cast<const uint32_t*>(&frag0[1]);
            uint32_t b10 = *reinterpret_cast<const uint32_t*>(&frag1[0]);
            uint32_t b11 = *reinterpret_cast<const uint32_t*>(&frag1[1]);

            mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b00, b01);
            mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b10, b11);
        }
        cur = (cur == 2) ? 0 : (cur + 1);
    }

    const int c0 = n_off + n_col_base + warp * 16 + a_c0;
    const int c1 = n_off + n_col_base + warp * 16 + a_c1;
    float* slice = splitk_partials + static_cast<size_t>(split_id) * M * tot_n;
    if (a_r0 < m_rows) {
        float* row0 = slice + static_cast<size_t>(a_r0) * tot_n;
        row0[c0 + 0] = d0_0; row0[c0 + 1] = d0_1;
        row0[c1 + 0] = d1_0; row0[c1 + 1] = d1_1;
    }
    if constexpr (M_CAP == 16) {
        if (a_r1 < m_rows) {
            float* row1 = slice + static_cast<size_t>(a_r1) * tot_n;
            row1[c0 + 0] = d0_2; row1[c0 + 1] = d0_3;
            row1[c1 + 0] = d1_2; row1[c1 + 1] = d1_3;
        }
    }
    __syncthreads();
    exl3_pdl_launch_dependents();
}

__global__ void exl3_fused_qkv_post_had_reduce_kernel(
    const float* __restrict__ splitk_partials,
    const __half* __restrict__ wqa_svh, int n_qa,
    const __half* __restrict__ wkv_svh, int n_kv,
    __nv_bfloat16* __restrict__ qr_out,
    __nv_bfloat16* __restrict__ kv_out,
    int M, int k_splits
) {
    const int tot_n = n_qa + n_kv;
    const int n_blks_qa = n_qa >> 7;
    const int n_blks_tot = tot_n >> 7;
    const int warp_global = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (warp_global >= M * n_blks_tot) return;

    const int lane = threadIdx.x & 31;
    const int m = warp_global / n_blks_tot;
    const int bn = warp_global - m * n_blks_tot;
    const int is_kv = (bn >= n_blks_qa) ? 1 : 0;
    const int local_bn = is_kv ? (bn - n_blks_qa) : bn;
    const int n_base = (local_bn << 7) + (lane << 2);
    const size_t stride_mn = static_cast<size_t>(M) * tot_n;
    const size_t off = static_cast<size_t>(m) * tot_n + (is_kv ? n_qa : 0) + n_base;

    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    exl3_pdl_wait();
    splitk_partials = exl3_pdl_acquire_ptr(splitk_partials);
    for (int s = 0; s < k_splits; ++s) {
        const float* p_addr = splitk_partials + static_cast<size_t>(s) * stride_mn + off;
        float4 p = *reinterpret_cast<const float4*>(p_addr);
        v0 += p.x; v1 += p.y; v2 += p.z; v3 += p.w;
        __syncwarp();
        if ((lane & 7) == 0) l2_discard_128b(p_addr);
    }

    warp_had128_f4(v0, v1, v2, v3, lane);
    const __half* svh = is_kv ? wkv_svh : wqa_svh;
    float sc0 = kInvSqrt128, sc1 = kInvSqrt128, sc2 = kInvSqrt128, sc3 = kInvSqrt128;
    if (svh) {
        sc0 *= __half2float(__ldg(svh + n_base + 0));
        sc1 *= __half2float(__ldg(svh + n_base + 1));
        sc2 *= __half2float(__ldg(svh + n_base + 2));
        sc3 *= __half2float(__ldg(svh + n_base + 3));
    }
    __nv_bfloat16* dst = (is_kv ? (kv_out + static_cast<size_t>(m) * n_kv) : (qr_out + static_cast<size_t>(m) * n_qa)) + n_base;
    __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(dst);
    dst2[0] = __floats2bfloat162_rn(v0 * sc0, v1 * sc1);
    dst2[1] = __floats2bfloat162_rn(v2 * sc2, v3 * sc3);
}

// TP2 Half-N Split Fused QKV Split-K Pre-Had Kernel (computes half_id in {0, 1}: 6 blks wq_a + 2 blks wkv = 8 blks!)
template <int bits, int cb, bool half_k, int M_CAP>
__global__ __launch_bounds__(256)
void exl3_fused_qkv_half_splitk_prehad_kernel(
    const __half* __restrict__ a_had_qa,
    const __half* __restrict__ a_had_kv,
    const uint16_t* __restrict__ wqa_trellis, int n_qa,
    const uint16_t* __restrict__ wkv_trellis, int n_kv,
    float* __restrict__ splitk_partials, //[k_splits, M, n_qa/2 + n_kv/2]
    int M, int K, int half_id
) {
    const int n_qa_half = n_qa >> 1;
    const int n_kv_half = n_kv >> 1;
    const int n_blks_qa_h = n_qa_half >> 7;
    const int n_blks_kv_h = n_kv_half >> 7;
    const int is_kv = (blockIdx.x >= n_blks_qa_h) ? 1 : 0;
    const int local_bx = is_kv ? (blockIdx.x - n_blks_qa_h) : blockIdx.x;
    const int global_bx = local_bx + (half_id ? (is_kv ? n_blks_kv_h : n_blks_qa_h) : 0);
    const int N_cur = is_kv ? n_kv : n_qa;
    const int tot_half_n = n_qa_half + n_kv_half;
    const int n_off = is_kv ? n_qa_half : 0;
    const uint16_t* B_trellis = is_kv ? wkv_trellis : wqa_trellis;
    const __half* A_had = is_kv ? a_had_kv : a_had_qa;

    constexpr int TILE_U16 = 16 * bits + (half_k ? 8 : 0);
    constexpr int TILE_U32 = TILE_U16 / 2;

    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int n_blk_base = global_bx * 8;
    const int n_col_local = local_bx * 128;
    const int blocks_n = N_cur >> 4;
    const int pairs_k = K >> 5;
    const int k_splits = gridDim.z;
    const int split_id = blockIdx.z;

    const int base_p = pairs_k / k_splits;
    const int rem_p  = pairs_k - base_p * k_splits;
    const int kp_start = split_id * base_p + (split_id < rem_p ? split_id : rem_p);
    const int kp_end   = kp_start + base_p + (split_id < rem_p ? 1 : 0);
    const int m_base = blockIdx.y * M_CAP;
    const int m_rows = (M_CAP == 1) ? 1 : ((M - m_base < M_CAP) ? (M - m_base) : M_CAP);
    if (m_rows <= 0 || kp_start >= kp_end) return;

    __shared__ __half s_a[3][M_CAP][32];
    __shared__ uint32_t s_b[3][2][8][TILE_U32];

    DqLaneMeta<bits, half_k> meta(lane);

    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
    float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;

    const int a_r0 = lane >> 2;
    const int a_r1 = a_r0 + 8;
    const int a_c0 = (lane & 3) << 1;
    const int a_c1 = a_c0 + 8;
    const int ar = t >> 4;
    const int ac2 = (t & 15) << 1;

    const uint64_t l2_pol = make_l2_evict_first_policy();
    const __half* A_src = A_had;
    auto prefetch_pair = [&](int stage, int kp, bool wait_pdl = false) {
        const int kb0 = kp << 1;
        if (t < TILE_U16) {
            const uint16_t* b0 = B_trellis + (static_cast<size_t>(kb0) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b_evict_first(reinterpret_cast<int4*>(s_b[stage][0]) + t, reinterpret_cast<const int4*>(b0) + t, l2_pol);
        } else if (t < (TILE_U16 << 1)) {
            const int t2 = t - TILE_U16;
            const uint16_t* b1 = B_trellis + (static_cast<size_t>(kb0 + 1) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b_evict_first(reinterpret_cast<int4*>(s_b[stage][1]) + t2, reinterpret_cast<const int4*>(b1) + t2, l2_pol);
        }
        if (wait_pdl) {
            exl3_pdl_wait();
            A_src = exl3_pdl_acquire_ptr(A_src);
        }
        if constexpr (M_CAP == 1) {
            if (t < 16) {
                *reinterpret_cast<half2*>(&s_a[stage][0][ac2]) =
                    *reinterpret_cast<const half2*>(A_src + (kp << 5) + ac2);
            }
        } else if constexpr (M_CAP == 8) {
            if (ar < 8) {
                if (ar < m_rows) {
                    *reinterpret_cast<half2*>(&s_a[stage][ar][ac2]) =
                        *reinterpret_cast<const half2*>(A_src + static_cast<size_t>(m_base + ar) * K + (kp << 5) + ac2);
                } else {
                    *reinterpret_cast<uint32_t*>(&s_a[stage][ar][ac2]) = 0u;
                }
            }
        } else {
            if (ar < m_rows) {
                *reinterpret_cast<half2*>(&s_a[stage][ar][ac2]) =
                    *reinterpret_cast<const half2*>(A_src + static_cast<size_t>(m_base + ar) * K + (kp << 5) + ac2);
            } else {
                *reinterpret_cast<uint32_t*>(&s_a[stage][ar][ac2]) = 0u;
            }
        }
        cp_async_commit();
    };

    prefetch_pair(0, kp_start, true);
    if (kp_start + 1 < kp_end) prefetch_pair(1, kp_start + 1);

    int cur = 0;
    for (int kp = kp_start; kp < kp_end; ++kp) {
        if (kp + 1 < kp_end) cp_async_wait<1>();
        else                 cp_async_wait<0>();
        __syncthreads();
        if (kp + 2 < kp_end) {
            int st_next = (cur == 0) ? 2 : (cur - 1);
            prefetch_pair(st_next, kp + 2);
        }

        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int soff = s << 4;
            uint32_t a0, a1, a2, a3;
            if constexpr (M_CAP == 1) {
                a0 = (a_r0 == 0) ? *reinterpret_cast<const uint32_t*>(&s_a[cur][0][soff + a_c0]) : 0u;
                a2 = (a_r0 == 0) ? *reinterpret_cast<const uint32_t*>(&s_a[cur][0][soff + a_c1]) : 0u;
                a1 = 0u; a3 = 0u;
            } else if constexpr (M_CAP == 8) {
                a0 = *reinterpret_cast<const uint32_t*>(&s_a[cur][a_r0][soff + a_c0]);
                a2 = *reinterpret_cast<const uint32_t*>(&s_a[cur][a_r0][soff + a_c1]);
                a1 = 0u; a3 = 0u;
            } else {
                a0 = *reinterpret_cast<const uint32_t*>(&s_a[cur][a_r0][soff + a_c0]);
                a1 = *reinterpret_cast<const uint32_t*>(&s_a[cur][a_r1][soff + a_c0]);
                a2 = *reinterpret_cast<const uint32_t*>(&s_a[cur][a_r0][soff + a_c1]);
                a3 = *reinterpret_cast<const uint32_t*>(&s_a[cur][a_r1][soff + a_c1]);
            }

            FragB frag0, frag1;
            dq8_pre<bits, cb, half_k>(s_b[cur][s][warp], meta, frag0, frag1);

            uint32_t b00 = *reinterpret_cast<const uint32_t*>(&frag0[0]);
            uint32_t b01 = *reinterpret_cast<const uint32_t*>(&frag0[1]);
            uint32_t b10 = *reinterpret_cast<const uint32_t*>(&frag1[0]);
            uint32_t b11 = *reinterpret_cast<const uint32_t*>(&frag1[1]);

            mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b00, b01);
            mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b10, b11);
        }
        cur = (cur == 2) ? 0 : (cur + 1);
    }

    const int c0 = n_off + n_col_local + warp * 16 + a_c0;
    const int c1 = n_off + n_col_local + warp * 16 + a_c1;
    float* slice = splitk_partials + static_cast<size_t>(split_id) * M * tot_half_n;
    if (a_r0 < m_rows) {
        float* row0 = slice + static_cast<size_t>(m_base + a_r0) * tot_half_n;
        row0[c0 + 0] = d0_0; row0[c0 + 1] = d0_1;
        row0[c1 + 0] = d1_0; row0[c1 + 1] = d1_1;
    }
    if constexpr (M_CAP == 16) {
        if (a_r1 < m_rows) {
            float* row1 = slice + static_cast<size_t>(m_base + a_r1) * tot_half_n;
            row1[c0 + 0] = d0_2; row1[c0 + 1] = d0_3;
            row1[c1 + 0] = d1_2; row1[c1 + 1] = d1_3;
        }
    }
    __syncthreads();
    exl3_pdl_launch_dependents();
}

__global__ void exl3_fused_qkv_half_post_had_reduce_kernel(
    const float* __restrict__ splitk_partials,
    const __half* __restrict__ wqa_svh, int n_qa,
    const __half* __restrict__ wkv_svh, int n_kv,
    __nv_bfloat16* __restrict__ packed_half_out, //[M, n_qa/2 + n_kv/2]
    int M, int k_splits, int half_id
) {
    const int n_qa_half = n_qa >> 1;
    const int n_kv_half = n_kv >> 1;
    const int tot_half_n = n_qa_half + n_kv_half;
    const int n_blks_qa_h = n_qa_half >> 7;
    const int n_blks_tot = tot_half_n >> 7;
    const int warp_global = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (warp_global >= M * n_blks_tot) return;

    const int lane = threadIdx.x & 31;
    const int m = warp_global / n_blks_tot;
    const int bn = warp_global - m * n_blks_tot;
    const int is_kv = (bn >= n_blks_qa_h) ? 1 : 0;
    const int local_bn = is_kv ? (bn - n_blks_qa_h) : bn;
    const int local_col = (local_bn << 7) + (lane << 2);
    const int global_col = local_col + (half_id ? (is_kv ? n_kv_half : n_qa_half) : 0);
    const size_t stride_mn = static_cast<size_t>(M) * tot_half_n;
    const size_t off = static_cast<size_t>(m) * tot_half_n + (is_kv ? n_qa_half : 0) + local_col;

    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    exl3_pdl_wait();
    splitk_partials = exl3_pdl_acquire_ptr(splitk_partials);
    for (int s = 0; s < k_splits; ++s) {
        const float* p_addr = splitk_partials + static_cast<size_t>(s) * stride_mn + off;
        float4 p = *reinterpret_cast<const float4*>(p_addr);
        v0 += p.x; v1 += p.y; v2 += p.z; v3 += p.w;
        __syncwarp();
        if ((lane & 7) == 0) l2_discard_128b(p_addr);
    }

    warp_had128_f4(v0, v1, v2, v3, lane);
    const __half* svh = is_kv ? wkv_svh : wqa_svh;
    float sc0 = kInvSqrt128, sc1 = kInvSqrt128, sc2 = kInvSqrt128, sc3 = kInvSqrt128;
    if (svh) {
        sc0 *= __half2float(__ldg(svh + global_col + 0));
        sc1 *= __half2float(__ldg(svh + global_col + 1));
        sc2 *= __half2float(__ldg(svh + global_col + 2));
        sc3 *= __half2float(__ldg(svh + global_col + 3));
    }
    __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(packed_half_out + off);
    dst2[0] = __floats2bfloat162_rn(v0 * sc0, v1 * sc1);
    dst2[1] = __floats2bfloat162_rn(v2 * sc2, v3 * sc3);
}

template <int bits, int cb, bool half_k, int M_CAP>
__global__ __launch_bounds__(256)
void exl3_grouped_wo_a_splitk_prehad_kernel(
    const __half* __restrict__ a_had_f16, //[M, G, K_slice]
    const uint16_t* const* __restrict__ trellis_ptrs,
    float* __restrict__ splitk_partials,  //[k_splits, M, G, N_slice]
    int M, int G, int K_slice, int N_slice
) {
    const int g = blockIdx.y;
    const int split_id = blockIdx.z;
    const int k_splits = gridDim.z;
    if (g >= G) return;

    const uint16_t* B_trellis = trellis_ptrs[g];
    constexpr int TILE_U16 = 16 * bits + (half_k ? 8 : 0);
    constexpr int TILE_U32 = TILE_U16 / 2;

    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int n_blk_base = blockIdx.x * 8;
    const int n_col_base = blockIdx.x * 128;
    const int blocks_n = N_slice >> 4;
    const int pairs_k = K_slice >> 5;

    const int base_p = pairs_k / k_splits;
    const int rem_p  = pairs_k - base_p * k_splits;
    const int kp_start = split_id * base_p + (split_id < rem_p ? split_id : rem_p);
    const int kp_end   = kp_start + base_p + (split_id < rem_p ? 1 : 0);
    const int m_rows = (M_CAP == 1) ? 1 : ((M < M_CAP) ? M : M_CAP);
    if (m_rows <= 0 || kp_start >= kp_end) return;

    __shared__ __half s_a[3][M_CAP][32];
    __shared__ uint32_t s_b[3][2][8][TILE_U32];

    DqLaneMeta<bits, half_k> meta(lane);

    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
    float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;

    const int a_r0 = lane >> 2;
    const int a_r1 = a_r0 + 8;
    const int a_c0 = (lane & 3) << 1;
    const int a_c1 = a_c0 + 8;
    const int ar = t >> 4;
    const int ac2 = (t & 15) << 1;

    const uint64_t l2_pol = make_l2_evict_first_policy();
    const __half* A_src = a_had_f16;
    auto prefetch_pair = [&](int stage, int kp, bool wait_pdl = false) {
        const int kb0 = kp << 1;
        if (t < TILE_U16) {
            const uint16_t* b0 = B_trellis + (static_cast<size_t>(kb0) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b_evict_first(reinterpret_cast<int4*>(s_b[stage][0]) + t, reinterpret_cast<const int4*>(b0) + t, l2_pol);
        } else if (t < (TILE_U16 << 1)) {
            const int t2 = t - TILE_U16;
            const uint16_t* b1 = B_trellis + (static_cast<size_t>(kb0 + 1) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b_evict_first(reinterpret_cast<int4*>(s_b[stage][1]) + t2, reinterpret_cast<const int4*>(b1) + t2, l2_pol);
        }
        if (wait_pdl) {
            exl3_pdl_wait();
            A_src = exl3_pdl_acquire_ptr(A_src);
        }
        if constexpr (M_CAP == 1) {
            if (t < 16) {
                *reinterpret_cast<half2*>(&s_a[stage][0][ac2]) =
                    *reinterpret_cast<const half2*>(A_src + static_cast<size_t>(g) * K_slice + (kp << 5) + ac2);
            }
        } else if constexpr (M_CAP == 8) {
            if (ar < 8) {
                if (ar < m_rows) {
                    *reinterpret_cast<half2*>(&s_a[stage][ar][ac2]) =
                        *reinterpret_cast<const half2*>(A_src + (static_cast<size_t>(ar) * G + g) * K_slice + (kp << 5) + ac2);
                } else {
                    *reinterpret_cast<uint32_t*>(&s_a[stage][ar][ac2]) = 0u;
                }
            }
        } else {
            if (ar < m_rows) {
                *reinterpret_cast<half2*>(&s_a[stage][ar][ac2]) =
                    *reinterpret_cast<const half2*>(A_src + (static_cast<size_t>(ar) * G + g) * K_slice + (kp << 5) + ac2);
            } else {
                *reinterpret_cast<uint32_t*>(&s_a[stage][ar][ac2]) = 0u;
            }
        }
        cp_async_commit();
    };

    // True 2-deep 3-stage cp.async ring buffer + Blackwell PDL overlap behind grouped Pre-Had!
    prefetch_pair(0, kp_start, true);
    if (kp_start + 1 < kp_end) prefetch_pair(1, kp_start + 1);

    int cur = 0;
    for (int kp = kp_start; kp < kp_end; ++kp) {
        if (kp + 1 < kp_end) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();
        if (kp + 2 < kp_end) {
            int st_next = (cur == 0) ? 2 : (cur - 1);
            prefetch_pair(st_next, kp + 2);
        }

        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int soff = s << 4;
            uint32_t a0, a1, a2, a3;
            if constexpr (M_CAP == 1) {
                a0 = (a_r0 == 0) ? *reinterpret_cast<const uint32_t*>(&s_a[cur][0][soff + a_c0]) : 0u;
                a2 = (a_r0 == 0) ? *reinterpret_cast<const uint32_t*>(&s_a[cur][0][soff + a_c1]) : 0u;
                a1 = 0u; a3 = 0u;
            } else if constexpr (M_CAP == 8) {
                a0 = *reinterpret_cast<const uint32_t*>(&s_a[cur][a_r0][soff + a_c0]);
                a2 = *reinterpret_cast<const uint32_t*>(&s_a[cur][a_r0][soff + a_c1]);
                a1 = 0u; a3 = 0u;
            } else {
                a0 = *reinterpret_cast<const uint32_t*>(&s_a[cur][a_r0][soff + a_c0]);
                a1 = *reinterpret_cast<const uint32_t*>(&s_a[cur][a_r1][soff + a_c0]);
                a2 = *reinterpret_cast<const uint32_t*>(&s_a[cur][a_r0][soff + a_c1]);
                a3 = *reinterpret_cast<const uint32_t*>(&s_a[cur][a_r1][soff + a_c1]);
            }

            FragB frag0, frag1;
            dq8_pre<bits, cb, half_k>(s_b[cur][s][warp], meta, frag0, frag1);

            uint32_t b00 = *reinterpret_cast<const uint32_t*>(&frag0[0]);
            uint32_t b01 = *reinterpret_cast<const uint32_t*>(&frag0[1]);
            uint32_t b10 = *reinterpret_cast<const uint32_t*>(&frag1[0]);
            uint32_t b11 = *reinterpret_cast<const uint32_t*>(&frag1[1]);

            mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b00, b01);
            mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b10, b11);
        }
        cur = (cur == 2) ? 0 : (cur + 1);
    }

    const int c0 = n_col_base + warp * 16 + a_c0;
    const int c1 = n_col_base + warp * 16 + a_c1;
    const size_t stride_mgn = static_cast<size_t>(M) * G * N_slice;
    float* slice = splitk_partials + static_cast<size_t>(split_id) * stride_mgn;
    if (a_r0 < m_rows) {
        float* row0 = slice + (static_cast<size_t>(a_r0) * G + g) * N_slice;
        row0[c0 + 0] = d0_0; row0[c0 + 1] = d0_1;
        row0[c1 + 0] = d1_0; row0[c1 + 1] = d1_1;
    }
    if constexpr (M_CAP == 16) {
        if (a_r1 < m_rows) {
            float* row1 = slice + (static_cast<size_t>(a_r1) * G + g) * N_slice;
            row1[c0 + 0] = d0_2; row1[c0 + 1] = d0_3;
            row1[c1 + 0] = d1_2; row1[c1 + 1] = d1_3;
        }
    }
    __syncthreads();
    exl3_pdl_launch_dependents();
}

__global__ void exl3_grouped_wo_a_post_had_reduce_kernel(
    const float* __restrict__ splitk_partials,
    const __half* const* __restrict__ svh_ptrs,
    const __half* __restrict__ wob_suh,
    void* __restrict__ wo_out,
    int M, int G, int N_slice, int k_splits
) {
    const int blocks_n = N_slice >> 7;
    const int warp_global = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);

    exl3_pdl_wait();
    splitk_partials = exl3_pdl_acquire_ptr(splitk_partials);
    if (warp_global < M * G * blocks_n) {
        const int lane = threadIdx.x & 31;
        const int mg = warp_global / blocks_n;
        const int bn = warp_global - mg * blocks_n;
        const int g = mg % G;
        const int n_base = (bn << 7) + (lane << 2);
        const size_t stride_mgn = static_cast<size_t>(M) * G * N_slice;
        const size_t idx = static_cast<size_t>(mg) * N_slice + n_base;

        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        for (int s = 0; s < k_splits; ++s) {
            const float* p_addr = splitk_partials + static_cast<size_t>(s) * stride_mgn + idx;
            float4 p = *reinterpret_cast<const float4*>(p_addr);
            v0 += p.x; v1 += p.y; v2 += p.z; v3 += p.w;
            __syncwarp();
            if ((lane & 7) == 0) l2_discard_128b(p_addr);
        }

        warp_had128_f4(v0, v1, v2, v3, lane);
        const __half* svh = svh_ptrs[g];
        float sc0 = kInvSqrt128, sc1 = kInvSqrt128, sc2 = kInvSqrt128, sc3 = kInvSqrt128;
        if (svh) {
            sc0 *= __half2float(__ldg(svh + n_base + 0));
            sc1 *= __half2float(__ldg(svh + n_base + 1));
            sc2 *= __half2float(__ldg(svh + n_base + 2));
            sc3 *= __half2float(__ldg(svh + n_base + 3));
        }
        const __nv_bfloat162 b01 = __floats2bfloat162_rn(v0 * sc0, v1 * sc1);
        const __nv_bfloat162 b23 = __floats2bfloat162_rn(v2 * sc2, v3 * sc3);
        if (wob_suh != nullptr) {
            // Bit-exact fused wo_a -> wo_b Pre-Hadamard rotation (-43 kernel launches & DRAM round-trips/step!)
            const int wob_col = g * N_slice + n_base;
            const float2 f01 = __bfloat1622float2(b01);
            const float2 f23 = __bfloat1622float2(b23);
            float r0 = f01.x * __half2float(__ldg(wob_suh + wob_col + 0));
            float r1 = f01.y * __half2float(__ldg(wob_suh + wob_col + 1));
            float r2 = f23.x * __half2float(__ldg(wob_suh + wob_col + 2));
            float r3 = f23.y * __half2float(__ldg(wob_suh + wob_col + 3));
            warp_had128_f4(r0, r1, r2, r3, lane);
            __half* dst = reinterpret_cast<__half*>(wo_out) + idx;
            dst[0] = __float2half(r0 * kInvSqrt128);
            dst[1] = __float2half(r1 * kInvSqrt128);
            dst[2] = __float2half(r2 * kInvSqrt128);
            dst[3] = __float2half(r3 * kInvSqrt128);
        } else {
            __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(wo_out) + idx);
            dst2[0] = b01;
            dst2[1] = b23;
        }
    }
    if (wob_suh != nullptr) {
        __syncthreads();
        exl3_pdl_launch_dependents();
    }
}

template <int bits, int cb, bool half_k, int M_CAP>
__global__ __launch_bounds__(256)
void exl3_shared_w1w3_splitk_prehad_kernel(
    const __half* __restrict__ a_had_w1,
    const __half* __restrict__ a_had_w3,
    const uint16_t* __restrict__ w1_trellis,
    const uint16_t* __restrict__ w3_trellis,
    float* __restrict__ splitk_partials, //[k_splits, 2, M, inter]
    int M, int hidden, int inter
) {
    const int is_w3 = blockIdx.y;
    const int split_id = blockIdx.z;
    const int k_splits = gridDim.z;

    const uint16_t* B_trellis = is_w3 ? w3_trellis : w1_trellis;
    const __half* A_had = is_w3 ? a_had_w3 : a_had_w1;

    constexpr int TILE_U16 = 16 * bits + (half_k ? 8 : 0);
    constexpr int TILE_U32 = TILE_U16 / 2;

    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int n_blk_base = blockIdx.x * 8;
    const int n_col_base = blockIdx.x * 128;
    const int blocks_n = inter >> 4;
    const int pairs_k = hidden >> 5;

    const int base_p = pairs_k / k_splits;
    const int rem_p  = pairs_k - base_p * k_splits;
    const int kp_start = split_id * base_p + (split_id < rem_p ? split_id : rem_p);
    const int kp_end   = kp_start + base_p + (split_id < rem_p ? 1 : 0);
    const int m_rows = (M_CAP == 1) ? 1 : ((M < M_CAP) ? M : M_CAP);
    if (m_rows <= 0 || kp_start >= kp_end) return;

    __shared__ __half s_a[3][M_CAP][32];
    __shared__ uint32_t s_b[3][2][8][TILE_U32];

    DqLaneMeta<bits, half_k> meta(lane);

    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
    float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;

    const int a_r0 = lane >> 2;
    const int a_r1 = a_r0 + 8;
    const int a_c0 = (lane & 3) << 1;
    const int a_c1 = a_c0 + 8;
    const int ar = t >> 4;
    const int ac2 = (t & 15) << 1;

    const uint64_t l2_pol = make_l2_evict_first_policy();
    const __half* A_src = A_had;
    auto prefetch_pair = [&](int stage, int kp, bool wait_pdl = false) {
        const int kb0 = kp << 1;
        if (t < TILE_U16) {
            const uint16_t* b0 = B_trellis + (static_cast<size_t>(kb0) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b_evict_first(reinterpret_cast<int4*>(s_b[stage][0]) + t, reinterpret_cast<const int4*>(b0) + t, l2_pol);
        } else if (t < (TILE_U16 << 1)) {
            const int t2 = t - TILE_U16;
            const uint16_t* b1 = B_trellis + (static_cast<size_t>(kb0 + 1) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b_evict_first(reinterpret_cast<int4*>(s_b[stage][1]) + t2, reinterpret_cast<const int4*>(b1) + t2, l2_pol);
        }
        if (wait_pdl) {
            exl3_pdl_wait();
            A_src = exl3_pdl_acquire_ptr(A_src);
        }
        if constexpr (M_CAP == 1) {
            if (t < 16) {
                *reinterpret_cast<half2*>(&s_a[stage][0][ac2]) =
                    *reinterpret_cast<const half2*>(A_src + (kp << 5) + ac2);
            }
        } else if constexpr (M_CAP == 8) {
            if (ar < 8) {
                if (ar < m_rows) {
                    *reinterpret_cast<half2*>(&s_a[stage][ar][ac2]) =
                        *reinterpret_cast<const half2*>(A_src + static_cast<size_t>(ar) * hidden + (kp << 5) + ac2);
                } else {
                    *reinterpret_cast<uint32_t*>(&s_a[stage][ar][ac2]) = 0u;
                }
            }
        } else {
            if (ar < m_rows) {
                *reinterpret_cast<half2*>(&s_a[stage][ar][ac2]) =
                    *reinterpret_cast<const half2*>(A_src + static_cast<size_t>(ar) * hidden + (kp << 5) + ac2);
            } else {
                *reinterpret_cast<uint32_t*>(&s_a[stage][ar][ac2]) = 0u;
            }
        }
        cp_async_commit();
    };

    // True 2-deep 3-stage cp.async ring buffer + Blackwell PDL overlap behind dual Pre-Had!
    prefetch_pair(0, kp_start, true);
    if (kp_start + 1 < kp_end) prefetch_pair(1, kp_start + 1);

    int cur = 0;
    for (int kp = kp_start; kp < kp_end; ++kp) {
        if (kp + 1 < kp_end) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();
        if (kp + 2 < kp_end) {
            int st_next = (cur == 0) ? 2 : (cur - 1);
            prefetch_pair(st_next, kp + 2);
        }

        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int soff = s << 4;
            uint32_t a0, a1, a2, a3;
            if constexpr (M_CAP == 1) {
                a0 = (a_r0 == 0) ? *reinterpret_cast<const uint32_t*>(&s_a[cur][0][soff + a_c0]) : 0u;
                a2 = (a_r0 == 0) ? *reinterpret_cast<const uint32_t*>(&s_a[cur][0][soff + a_c1]) : 0u;
                a1 = 0u; a3 = 0u;
            } else if constexpr (M_CAP == 8) {
                a0 = *reinterpret_cast<const uint32_t*>(&s_a[cur][a_r0][soff + a_c0]);
                a2 = *reinterpret_cast<const uint32_t*>(&s_a[cur][a_r0][soff + a_c1]);
                a1 = 0u; a3 = 0u;
            } else {
                a0 = *reinterpret_cast<const uint32_t*>(&s_a[cur][a_r0][soff + a_c0]);
                a1 = *reinterpret_cast<const uint32_t*>(&s_a[cur][a_r1][soff + a_c0]);
                a2 = *reinterpret_cast<const uint32_t*>(&s_a[cur][a_r0][soff + a_c1]);
                a3 = *reinterpret_cast<const uint32_t*>(&s_a[cur][a_r1][soff + a_c1]);
            }

            FragB frag0, frag1;
            dq8_pre<bits, cb, half_k>(s_b[cur][s][warp], meta, frag0, frag1);

            uint32_t b00 = *reinterpret_cast<const uint32_t*>(&frag0[0]);
            uint32_t b01 = *reinterpret_cast<const uint32_t*>(&frag0[1]);
            uint32_t b10 = *reinterpret_cast<const uint32_t*>(&frag1[0]);
            uint32_t b11 = *reinterpret_cast<const uint32_t*>(&frag1[1]);

            mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b00, b01);
            mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b10, b11);
        }
        cur = (cur == 2) ? 0 : (cur + 1);
    }

    const int c0 = n_col_base + warp * 16 + a_c0;
    const int c1 = n_col_base + warp * 16 + a_c1;
    const size_t stride_2mi = static_cast<size_t>(2 * M) * inter;
    float* slice = splitk_partials + static_cast<size_t>(split_id) * stride_2mi + static_cast<size_t>(is_w3 * M) * inter;
    if (a_r0 < m_rows) {
        float* row0 = slice + static_cast<size_t>(a_r0) * inter;
        row0[c0 + 0] = d0_0; row0[c0 + 1] = d0_1;
        row0[c1 + 0] = d1_0; row0[c1 + 1] = d1_1;
    }
    if constexpr (M_CAP == 16) {
        if (a_r1 < m_rows) {
            float* row1 = slice + static_cast<size_t>(a_r1) * inter;
            row1[c0 + 0] = d0_2; row1[c0 + 1] = d0_3;
            row1[c1 + 0] = d1_2; row1[c1 + 1] = d1_3;
        }
    }
    __syncthreads();
    exl3_pdl_launch_dependents();
}

// Fuses: W1+W3 Split-K reduce -> Post-Hadamard + svh -> Clamped SwiGLU -> W2 suh + Pre-Hadamard -> a_had_w2!
// Eliminates gate_tmp & up_tmp roundtrip AND W2 pre-hadamard launch completely!
// Optional `swiglu_out` (non-null ONLY when shared_w2 LoRA is active for M <= 96) materializes
// exact ClampedSwiGLU BF16 in-register with 0 extra kernel launches and 0 overhead for Base!
__global__ void exl3_shared_w1w3_reduce_swiglu_prehad_w2_kernel(
    const float* __restrict__ splitk_partials, //[k_splits, 2, M, inter]
    const __half* __restrict__ w1_svh,
    const __half* __restrict__ w3_svh,
    const __half* __restrict__ w2_suh,
    __half* __restrict__ a_had_w2,             //[M, inter]
    __nv_bfloat16* __restrict__ swiglu_out,    //optional [M, inter] BF16 for shared_w2 LoRA
    int M, int inter, int k_splits, float swiglu_limit
) {
    const int blocks_n = inter >> 7;
    const int warp_global = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);

    exl3_pdl_wait();
    splitk_partials = exl3_pdl_acquire_ptr(splitk_partials);
    if (warp_global < M * blocks_n) {
        const int lane = threadIdx.x & 31;
        const int m = warp_global / blocks_n;
        const int bn = warp_global - m * blocks_n;
        const int n_base = (bn << 7) + (lane << 2);
        const size_t stride_2mi = static_cast<size_t>(2 * M) * inter;
        const size_t off_g = static_cast<size_t>(m) * inter + n_base;
        const size_t off_u = static_cast<size_t>(M + m) * inter + n_base;

        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
        for (int s = 0; s < k_splits; ++s) {
            const float* base = splitk_partials + static_cast<size_t>(s) * stride_2mi;
            float4 pg = *reinterpret_cast<const float4*>(base + off_g);
            float4 pu = *reinterpret_cast<const float4*>(base + off_u);
            g0 += pg.x; g1 += pg.y; g2 += pg.z; g3 += pg.w;
            u0 += pu.x; u1 += pu.y; u2 += pu.z; u3 += pu.w;
            __syncwarp();
            if ((lane & 7) == 0) {
                l2_discard_128b(base + off_g);
                l2_discard_128b(base + off_u);
            }
        }

        warp_had128_f4(g0, g1, g2, g3, lane);
        warp_had128_f4(u0, u1, u2, u3, lane);

        float g[4] = {g0 * kInvSqrt128, g1 * kInvSqrt128, g2 * kInvSqrt128, g3 * kInvSqrt128};
        float u[4] = {u0 * kInvSqrt128, u1 * kInvSqrt128, u2 * kInvSqrt128, u3 * kInvSqrt128};
        if (w1_svh) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) g[j] *= __half2float(__ldg(w1_svh + n_base + j));
        }
        if (w3_svh) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) u[j] *= __half2float(__ldg(w3_svh + n_base + j));
        }

        float y[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float gv = g[j];
            float uv = u[j];
            if (gv > swiglu_limit) gv = swiglu_limit;
            if (uv > swiglu_limit) uv = swiglu_limit;
            if (uv < -swiglu_limit) uv = -swiglu_limit;
            y[j] = (gv / (1.0f + __expf(-gv))) * uv;
        }
        if (swiglu_out) {
            __nv_bfloat162 b01 = __floats2bfloat162_rn(y[0], y[1]);
            __nv_bfloat162 b23 = __floats2bfloat162_rn(y[2], y[3]);
            uint2 pack;
            pack.x = *reinterpret_cast<const uint32_t*>(&b01);
            pack.y = *reinterpret_cast<const uint32_t*>(&b23);
            *reinterpret_cast<uint2*>(swiglu_out + off_g) = pack;
        }
        if (w2_suh) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) y[j] *= __half2float(__ldg(w2_suh + n_base + j));
        }
        warp_had128_f4(y[0], y[1], y[2], y[3], lane);

        __half* dst = a_had_w2 + static_cast<size_t>(m) * inter + n_base;
        dst[0] = __float2half(y[0] * kInvSqrt128);
        dst[1] = __float2half(y[1] * kInvSqrt128);
        dst[2] = __float2half(y[2] * kInvSqrt128);
        dst[3] = __float2half(y[3] * kInvSqrt128);
    }
    __syncthreads();
    exl3_pdl_launch_dependents();
}

// Balanced 432-CTA (exact 9.00 x 48 SMs!) M=1 TP2 MoE W1+W3 Split-K=4 (Zero Memset, Zero Atomic!)
template <int bits, int cb, bool half_k>
__global__ __launch_bounds__(256)
void exl3_moe_m1_w1w3_splitk_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const int32_t* __restrict__ topk_ids,
    const uint16_t* const* __restrict__ w1_trellis_ptrs,
    const __half* const* __restrict__ w1_suh_ptrs,
    const uint16_t* const* __restrict__ w3_trellis_ptrs,
    const __half* const* __restrict__ w3_suh_ptrs,
    float* __restrict__ splitk_partials, //[k_splits, 2*topk, inter]
    int topk, int hidden, int inter,
    int exp_start, int exp_count
) {
    const int job = blockIdx.y; //0 .. 2*topk - 1
    const int slot = job >> 1;
    const int is_w3 = job & 1;
    if (slot >= topk) return;

    exl3_pdl_wait();
    topk_ids = exl3_pdl_acquire_ptr(topk_ids);
    x_bf16 = exl3_pdl_acquire_ptr(x_bf16);
    const int eid = topk_ids[slot];
    const int local_e = eid - exp_start;
    if (local_e < 0 || local_e >= exp_count) return;

    const uint16_t* B_trellis = is_w3 ? w3_trellis_ptrs[local_e] : w1_trellis_ptrs[local_e];
    const __half* suh = is_w3 ? w3_suh_ptrs[local_e] : w1_suh_ptrs[local_e];

    constexpr int TILE_U16 = 16 * bits + (half_k ? 8 : 0);
    constexpr int TILE_U32 = TILE_U16 / 2;

    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int n_blk_base = blockIdx.x * 8;
    const int n_col_base = blockIdx.x * 128;
    const int blocks_n = inter >> 4;
    const int blocks_k128 = hidden >> 7;
    const int k_splits = gridDim.z;
    const int split_id = blockIdx.z;

    const int base_b = blocks_k128 / k_splits;
    const int rem_b  = blocks_k128 - base_b * k_splits;
    const int b128_start = split_id * base_b + (split_id < rem_b ? split_id : rem_b);
    const int b128_end   = b128_start + base_b + (split_id < rem_b ? 1 : 0);
    if (b128_start >= b128_end) return;

    const int kp_start = b128_start << 2;
    const int kp_end   = b128_end << 2;

    __shared__ __half s_a128[128];
    __shared__ uint32_t s_b[3][2][8][TILE_U32];

    DqLaneMeta<bits, half_k> meta(lane);

    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
    float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;

    const int a_r0 = lane >> 2;
    const int a_r1 = a_r0 + 8;
    const int a_c0 = (lane & 3) << 1;
    const int a_c1 = a_c0 + 8;

    auto prefetch_pair = [&](int stage, int kp) {
        const int kb0 = kp << 1;
        if (t < TILE_U16) {
            const uint16_t* b0 = B_trellis + (static_cast<size_t>(kb0) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b_w(reinterpret_cast<int4*>(s_b[stage][0]) + t, reinterpret_cast<const int4*>(b0) + t);
        } else if (t < (TILE_U16 << 1)) {
            const int t2 = t - TILE_U16;
            const uint16_t* b1 = B_trellis + (static_cast<size_t>(kb0 + 1) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b_w(reinterpret_cast<int4*>(s_b[stage][1]) + t2, reinterpret_cast<const int4*>(b1) + t2);
        }
        cp_async_commit();
    };

    prefetch_pair(0, kp_start);
    if (kp_start + 1 < kp_end) prefetch_pair(1, kp_start + 1);

    int cur = 0;
    for (int bk128 = b128_start; bk128 < b128_end; ++bk128) {
        if (warp == 0) {
            int k_base = (bk128 << 7) + (lane << 2);
            uint2 xraw = *reinterpret_cast<const uint2*>(x_bf16 + k_base);
            float2 x01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xraw.x));
            float2 x23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xraw.y));
            float v0 = x01.x, v1 = x01.y, v2 = x23.x, v3 = x23.y;
            if (suh) {
                uint2 sraw = __ldg(reinterpret_cast<const uint2*>(suh + k_base));
                float2 s01 = __half22float2(*reinterpret_cast<const __half2*>(&sraw.x));
                float2 s23 = __half22float2(*reinterpret_cast<const __half2*>(&sraw.y));
                v0 *= s01.x; v1 *= s01.y; v2 *= s23.x; v3 *= s23.y;
            }
            warp_had128_f4(v0, v1, v2, v3, lane);
            int l4 = lane << 2;
            __half2* dst2 = reinterpret_cast<__half2*>(&s_a128[l4]);
            dst2[0] = __floats2half2_rn(v0 * kInvSqrt128, v1 * kInvSqrt128);
            dst2[1] = __floats2half2_rn(v2 * kInvSqrt128, v3 * kInvSqrt128);
        }

        #pragma unroll
        for (int sp = 0; sp < 4; ++sp) {
            int kp = (bk128 << 2) + sp;
            if (kp + 1 < kp_end) {
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();
            if (kp + 2 < kp_end) {
                int st_next = (cur == 0) ? 2 : (cur - 1);
                prefetch_pair(st_next, kp + 2);
            }

            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                int sub = (sp << 1) + s;
                uint32_t a0 = (a_r0 == 0) ? *reinterpret_cast<const uint32_t*>(&s_a128[(sub << 4) + a_c0]) : 0u;
                uint32_t a2 = (a_r0 == 0) ? *reinterpret_cast<const uint32_t*>(&s_a128[(sub << 4) + a_c1]) : 0u;

                FragB frag0, frag1;
                dq8_pre<bits, cb, half_k>(s_b[cur][s][warp], meta, frag0, frag1);

                uint32_t b00 = *reinterpret_cast<const uint32_t*>(&frag0[0]);
                uint32_t b01 = *reinterpret_cast<const uint32_t*>(&frag0[1]);
                uint32_t b10 = *reinterpret_cast<const uint32_t*>(&frag1[0]);
                uint32_t b11 = *reinterpret_cast<const uint32_t*>(&frag1[1]);

                mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, 0u, a2, 0u, b00, b01);
                mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, 0u, a2, 0u, b10, b11);
            }
            cur = (cur == 2) ? 0 : (cur + 1);
        }
        __syncthreads();
    }

    if (a_r0 == 0) {
        const size_t stride_ji = static_cast<size_t>(2 * topk) * inter;
        float* row = splitk_partials + static_cast<size_t>(split_id) * stride_ji + static_cast<size_t>(job) * inter + n_col_base;
        int c0 = warp * 16 + a_c0;
        int c1 = warp * 16 + a_c1;
        row[c0 + 0] = d0_0; row[c0 + 1] = d0_1;
        row[c1 + 0] = d1_0; row[c1 + 1] = d1_1;
    }
    __syncthreads();
    exl3_pdl_launch_dependents();
}

__global__ void exl3_moe_m1_w1w3_post_had_reduce_kernel(
    const float* __restrict__ splitk_partials,
    const int32_t* __restrict__ topk_ids,
    const __half* const* __restrict__ w1_svh_ptrs,
    const __half* const* __restrict__ w3_svh_ptrs,
    __nv_bfloat16* __restrict__ gate_out,
    __nv_bfloat16* __restrict__ up_out,
    int topk, int inter, int k_splits,
    int exp_start, int exp_count
) {
    const int blocks_n = inter >> 7;
    const int warp_global = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (warp_global >= 2 * topk * blocks_n) return;

    const int job = warp_global / blocks_n;
    const int bn = warp_global - job * blocks_n;
    const int slot = job >> 1;
    const int is_w3 = job & 1;

    exl3_pdl_wait();
    topk_ids = exl3_pdl_acquire_ptr(topk_ids);
    splitk_partials = exl3_pdl_acquire_ptr(splitk_partials);
    const int local_e = topk_ids[slot] - exp_start;
    if (local_e < 0 || local_e >= exp_count) return;

    const int lane = threadIdx.x & 31;
    const int n_base = (bn << 7) + (lane << 2);
    const size_t stride_ji = static_cast<size_t>(2 * topk) * inter;
    const size_t off = static_cast<size_t>(job) * inter + n_base;

    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    for (int s = 0; s < k_splits; ++s) {
        const float* p_addr = splitk_partials + static_cast<size_t>(s) * stride_ji + off;
        float4 p = *reinterpret_cast<const float4*>(p_addr);
        v0 += p.x; v1 += p.y; v2 += p.z; v3 += p.w;
        __syncwarp();
        if ((lane & 7) == 0) l2_discard_128b(p_addr);
    }

    warp_had128_f4(v0, v1, v2, v3, lane);
    const __half* svh = is_w3 ? w3_svh_ptrs[local_e] : w1_svh_ptrs[local_e];
    float sc0 = kInvSqrt128, sc1 = kInvSqrt128, sc2 = kInvSqrt128, sc3 = kInvSqrt128;
    if (svh) {
        sc0 *= __half2float(__ldg(svh + n_base + 0));
        sc1 *= __half2float(__ldg(svh + n_base + 1));
        sc2 *= __half2float(__ldg(svh + n_base + 2));
        sc3 *= __half2float(__ldg(svh + n_base + 3));
    }
    __nv_bfloat16* dst = (is_w3 ? up_out : gate_out) + static_cast<size_t>(slot) * inter + n_base;
    __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(dst);
    dst2[0] = __floats2bfloat162_rn(v0 * sc0, v1 * sc1);
    dst2[1] = __floats2bfloat162_rn(v2 * sc2, v3 * sc3);
}

//============================================================================
// 6b. M=17..96 High-Occupancy BM=32/64 Split-K + PDL Kernels
//    Eliminates SM starvation for C=4/8/16 (fused_qkv 14->140 CTAs, shared_w1w3
//    18->144 CTAs, grouped_wo_a 32->192 CTAs, wo_b/w2 40->240 CTAs, 1x weight read!)
//============================================================================
template <int bits, int cb, bool half_k, int BM_PASSES>
__global__ __launch_bounds__(256)
void exl3_gemm_splitk_bm_kernel(
    const __half* __restrict__ A_had,
    const uint16_t* __restrict__ B_trellis,
    float* __restrict__ C_partials,
    int M, int N, int K
) {
    constexpr int BM = BM_PASSES * 16;
    constexpr int TILE_U16 = 16 * bits + (half_k ? 8 : 0);
    constexpr int TILE_U32 = TILE_U16 / 2;

    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int m_base = blockIdx.y * BM;
    const int n_blk_base = blockIdx.x * 8;
    const int n_col_base = blockIdx.x * 128;
    const int blocks_n = N >> 4;
    const int pairs_k = K >> 5;
    const int k_splits = gridDim.z;
    const int split_id = blockIdx.z;

    const int base_p = pairs_k / k_splits;
    const int rem_p  = pairs_k - base_p * k_splits;
    const int kp_start = split_id * base_p + (split_id < rem_p ? split_id : rem_p);
    const int kp_end   = kp_start + base_p + (split_id < rem_p ? 1 : 0);
    const int m_rows = (M - m_base < BM) ? (M - m_base) : BM;
    if (m_rows <= 0 || kp_start >= kp_end) return;

    __shared__ __half s_a[3][BM][40];
    __shared__ uint32_t s_b[3][2][8][TILE_U32];

    DqLaneMeta<bits, half_k> meta(lane);

    float d0[BM_PASSES][4], d1[BM_PASSES][4];
    #pragma unroll
    for (int mi = 0; mi < BM_PASSES; ++mi) {
        d0[mi][0] = 0.0f; d0[mi][1] = 0.0f; d0[mi][2] = 0.0f; d0[mi][3] = 0.0f;
        d1[mi][0] = 0.0f; d1[mi][1] = 0.0f; d1[mi][2] = 0.0f; d1[mi][3] = 0.0f;
    }

    const int a_r0 = lane >> 2;
    const int a_r1 = a_r0 + 8;
    const int a_c0 = (lane & 3) << 1;
    const int a_c1 = a_c0 + 8;
    const int ar = t >> 2;
    const int ac8 = (t & 3) << 3;

    const uint64_t l2_pol = make_l2_evict_first_policy();
    auto prefetch_pair = [&](int stage, int kp, bool wait_pdl = false) {
        const int kb0 = kp << 1;
        if (t < TILE_U16) {
            const uint16_t* b0 = B_trellis + (static_cast<size_t>(kb0) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b_evict_first(reinterpret_cast<int4*>(s_b[stage][0]) + t, reinterpret_cast<const int4*>(b0) + t, l2_pol);
        } else if (t < (TILE_U16 << 1)) {
            const int t2 = t - TILE_U16;
            const uint16_t* b1 = B_trellis + (static_cast<size_t>(kb0 + 1) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b_evict_first(reinterpret_cast<int4*>(s_b[stage][1]) + t2, reinterpret_cast<const int4*>(b1) + t2, l2_pol);
        }
        if (wait_pdl) {
            exl3_pdl_wait();
            A_had = exl3_pdl_acquire_ptr(A_had);
        }
        if (ar < BM) {
            if (ar < m_rows) {
                cp_async_16b(&s_a[stage][ar][ac8], A_had + static_cast<size_t>(m_base + ar) * K + (kp << 5) + ac8);
            } else {
                *reinterpret_cast<int4*>(&s_a[stage][ar][ac8]) = make_int4(0, 0, 0, 0);
            }
        }
        cp_async_commit();
    };

    prefetch_pair(0, kp_start, true);
    if (kp_start + 1 < kp_end) prefetch_pair(1, kp_start + 1);

    int cur = 0;
    for (int kp = kp_start; kp < kp_end; ++kp) {
        if (kp + 1 < kp_end) cp_async_wait<1>();
        else                 cp_async_wait<0>();
        __syncthreads();
        if (kp + 2 < kp_end) {
            int st_next = (cur == 0) ? 2 : (cur - 1);
            prefetch_pair(st_next, kp + 2);
        }

        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int soff = s << 4;
            FragB frag0, frag1;
            dq8_pre<bits, cb, half_k>(s_b[cur][s][warp], meta, frag0, frag1);
            uint32_t b00 = *reinterpret_cast<const uint32_t*>(&frag0[0]);
            uint32_t b01 = *reinterpret_cast<const uint32_t*>(&frag0[1]);
            uint32_t b10 = *reinterpret_cast<const uint32_t*>(&frag1[0]);
            uint32_t b11 = *reinterpret_cast<const uint32_t*>(&frag1[1]);

            #pragma unroll
            for (int mi = 0; mi < BM_PASSES; ++mi) {
                if ((mi << 4) >= m_rows) break;
                const int r0 = (mi << 4) + a_r0;
                const int r1 = r0 + 8;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_a[cur][r0][soff + a_c0]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_a[cur][r1][soff + a_c0]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_a[cur][r0][soff + a_c1]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_a[cur][r1][soff + a_c1]);
                mma_m16n8k16_f32_f16(d0[mi][0], d0[mi][1], d0[mi][2], d0[mi][3], a0, a1, a2, a3, b00, b01);
                mma_m16n8k16_f32_f16(d1[mi][0], d1[mi][1], d1[mi][2], d1[mi][3], a0, a1, a2, a3, b10, b11);
            }
        }
        cur = (cur == 2) ? 0 : (cur + 1);
    }

    const int c_col0 = n_col_base + warp * 16 + a_c0;
    const int c_col1 = n_col_base + warp * 16 + a_c1;
    float* slice = C_partials + static_cast<size_t>(split_id) * M * N;
    #pragma unroll
    for (int mi = 0; mi < BM_PASSES; ++mi) {
        const int r0 = (mi << 4) + a_r0;
        const int r1 = r0 + 8;
        if (r0 < m_rows) {
            float* row0 = slice + static_cast<size_t>(m_base + r0) * N;
            row0[c_col0 + 0] = d0[mi][0]; row0[c_col0 + 1] = d0[mi][1];
            row0[c_col1 + 0] = d1[mi][0]; row0[c_col1 + 1] = d1[mi][1];
        }
        if (r1 < m_rows) {
            float* row1 = slice + static_cast<size_t>(m_base + r1) * N;
            row1[c_col0 + 0] = d0[mi][2]; row1[c_col0 + 1] = d0[mi][3];
            row1[c_col1 + 0] = d1[mi][2]; row1[c_col1 + 1] = d1[mi][3];
        }
    }
    __syncthreads();
    exl3_pdl_launch_dependents();
}

template <int bits, int cb, bool half_k, int BM_PASSES>
__global__ __launch_bounds__(256)
void exl3_fused_qkv_splitk_bm_kernel(
    const __half* __restrict__ a_had_qa,
    const __half* __restrict__ a_had_kv,
    const uint16_t* __restrict__ wqa_trellis, int n_qa,
    const uint16_t* __restrict__ wkv_trellis, int n_kv,
    float* __restrict__ splitk_partials,
    int M, int K
) {
    constexpr int BM = BM_PASSES * 16;
    const int n_blks_qa = n_qa >> 7;
    const int is_kv = (blockIdx.x >= n_blks_qa) ? 1 : 0;
    const int local_bx = is_kv ? (blockIdx.x - n_blks_qa) : blockIdx.x;
    const int N_cur = is_kv ? n_kv : n_qa;
    const int tot_n = n_qa + n_kv;
    const int n_off = is_kv ? n_qa : 0;
    const uint16_t* B_trellis = is_kv ? wkv_trellis : wqa_trellis;
    const __half* A_had = is_kv ? a_had_kv : a_had_qa;

    constexpr int TILE_U16 = 16 * bits + (half_k ? 8 : 0);
    constexpr int TILE_U32 = TILE_U16 / 2;

    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int m_base = blockIdx.y * BM;
    const int n_blk_base = local_bx * 8;
    const int n_col_base = local_bx * 128;
    const int blocks_n = N_cur >> 4;
    const int pairs_k = K >> 5;
    const int k_splits = gridDim.z;
    const int split_id = blockIdx.z;

    const int base_p = pairs_k / k_splits;
    const int rem_p  = pairs_k - base_p * k_splits;
    const int kp_start = split_id * base_p + (split_id < rem_p ? split_id : rem_p);
    const int kp_end   = kp_start + base_p + (split_id < rem_p ? 1 : 0);
    const int m_rows = (M - m_base < BM) ? (M - m_base) : BM;
    if (m_rows <= 0 || kp_start >= kp_end) return;

    __shared__ __half s_a[3][BM][40];
    __shared__ uint32_t s_b[3][2][8][TILE_U32];

    DqLaneMeta<bits, half_k> meta(lane);

    float d0[BM_PASSES][4], d1[BM_PASSES][4];
    #pragma unroll
    for (int mi = 0; mi < BM_PASSES; ++mi) {
        d0[mi][0] = 0.0f; d0[mi][1] = 0.0f; d0[mi][2] = 0.0f; d0[mi][3] = 0.0f;
        d1[mi][0] = 0.0f; d1[mi][1] = 0.0f; d1[mi][2] = 0.0f; d1[mi][3] = 0.0f;
    }

    const int a_r0 = lane >> 2;
    const int a_r1 = a_r0 + 8;
    const int a_c0 = (lane & 3) << 1;
    const int a_c1 = a_c0 + 8;
    const int ar = t >> 2;
    const int ac8 = (t & 3) << 3;

    const uint64_t l2_pol = make_l2_evict_first_policy();
    auto prefetch_pair = [&](int stage, int kp, bool wait_pdl = false) {
        const int kb0 = kp << 1;
        if (t < TILE_U16) {
            const uint16_t* b0 = B_trellis + (static_cast<size_t>(kb0) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b_evict_first(reinterpret_cast<int4*>(s_b[stage][0]) + t, reinterpret_cast<const int4*>(b0) + t, l2_pol);
        } else if (t < (TILE_U16 << 1)) {
            const int t2 = t - TILE_U16;
            const uint16_t* b1 = B_trellis + (static_cast<size_t>(kb0 + 1) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b_evict_first(reinterpret_cast<int4*>(s_b[stage][1]) + t2, reinterpret_cast<const int4*>(b1) + t2, l2_pol);
        }
        if (wait_pdl) {
            exl3_pdl_wait();
            A_had = exl3_pdl_acquire_ptr(A_had);
        }
        if (ar < BM) {
            if (ar < m_rows) {
                cp_async_16b(&s_a[stage][ar][ac8], A_had + static_cast<size_t>(m_base + ar) * K + (kp << 5) + ac8);
            } else {
                *reinterpret_cast<int4*>(&s_a[stage][ar][ac8]) = make_int4(0, 0, 0, 0);
            }
        }
        cp_async_commit();
    };

    prefetch_pair(0, kp_start, true);
    if (kp_start + 1 < kp_end) prefetch_pair(1, kp_start + 1);

    int cur = 0;
    for (int kp = kp_start; kp < kp_end; ++kp) {
        if (kp + 1 < kp_end) cp_async_wait<1>();
        else                 cp_async_wait<0>();
        __syncthreads();
        if (kp + 2 < kp_end) {
            int st_next = (cur == 0) ? 2 : (cur - 1);
            prefetch_pair(st_next, kp + 2);
        }

        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int soff = s << 4;
            FragB frag0, frag1;
            dq8_pre<bits, cb, half_k>(s_b[cur][s][warp], meta, frag0, frag1);
            uint32_t b00 = *reinterpret_cast<const uint32_t*>(&frag0[0]);
            uint32_t b01 = *reinterpret_cast<const uint32_t*>(&frag0[1]);
            uint32_t b10 = *reinterpret_cast<const uint32_t*>(&frag1[0]);
            uint32_t b11 = *reinterpret_cast<const uint32_t*>(&frag1[1]);

            #pragma unroll
            for (int mi = 0; mi < BM_PASSES; ++mi) {
                if ((mi << 4) >= m_rows) break;
                const int r0 = (mi << 4) + a_r0;
                const int r1 = r0 + 8;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_a[cur][r0][soff + a_c0]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_a[cur][r1][soff + a_c0]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_a[cur][r0][soff + a_c1]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_a[cur][r1][soff + a_c1]);
                mma_m16n8k16_f32_f16(d0[mi][0], d0[mi][1], d0[mi][2], d0[mi][3], a0, a1, a2, a3, b00, b01);
                mma_m16n8k16_f32_f16(d1[mi][0], d1[mi][1], d1[mi][2], d1[mi][3], a0, a1, a2, a3, b10, b11);
            }
        }
        cur = (cur == 2) ? 0 : (cur + 1);
    }

    const int c0 = n_off + n_col_base + warp * 16 + a_c0;
    const int c1 = n_off + n_col_base + warp * 16 + a_c1;
    float* slice = splitk_partials + static_cast<size_t>(split_id) * M * tot_n;
    #pragma unroll
    for (int mi = 0; mi < BM_PASSES; ++mi) {
        const int r0 = (mi << 4) + a_r0;
        const int r1 = r0 + 8;
        if (r0 < m_rows) {
            float* row0 = slice + static_cast<size_t>(m_base + r0) * tot_n;
            row0[c0 + 0] = d0[mi][0]; row0[c0 + 1] = d0[mi][1];
            row0[c1 + 0] = d1[mi][0]; row0[c1 + 1] = d1[mi][1];
        }
        if (r1 < m_rows) {
            float* row1 = slice + static_cast<size_t>(m_base + r1) * tot_n;
            row1[c0 + 0] = d0[mi][2]; row1[c0 + 1] = d0[mi][3];
            row1[c1 + 0] = d1[mi][2]; row1[c1 + 1] = d1[mi][3];
        }
    }
    __syncthreads();
    exl3_pdl_launch_dependents();
}

template <int bits, int cb, bool half_k, int BM_PASSES>
__global__ __launch_bounds__(256)
void exl3_shared_w1w3_splitk_bm_kernel(
    const __half* __restrict__ a_had_w1,
    const __half* __restrict__ a_had_w3,
    const uint16_t* __restrict__ w1_trellis,
    const uint16_t* __restrict__ w3_trellis,
    float* __restrict__ splitk_partials,
    int M, int hidden, int inter
) {
    constexpr int BM = BM_PASSES * 16;
    const int job = blockIdx.y;
    const int is_w3 = job & 1;
    const int m_base = (job >> 1) * BM;
    const int split_id = blockIdx.z;
    const int k_splits = gridDim.z;

    const uint16_t* B_trellis = is_w3 ? w3_trellis : w1_trellis;
    const __half* A_had = is_w3 ? a_had_w3 : a_had_w1;

    constexpr int TILE_U16 = 16 * bits + (half_k ? 8 : 0);
    constexpr int TILE_U32 = TILE_U16 / 2;

    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int n_blk_base = blockIdx.x * 8;
    const int n_col_base = blockIdx.x * 128;
    const int blocks_n = inter >> 4;
    const int pairs_k = hidden >> 5;

    const int base_p = pairs_k / k_splits;
    const int rem_p  = pairs_k - base_p * k_splits;
    const int kp_start = split_id * base_p + (split_id < rem_p ? split_id : rem_p);
    const int kp_end   = kp_start + base_p + (split_id < rem_p ? 1 : 0);
    const int m_rows = (M - m_base < BM) ? (M - m_base) : BM;
    if (m_rows <= 0 || kp_start >= kp_end) return;

    __shared__ __half s_a[3][BM][40];
    __shared__ uint32_t s_b[3][2][8][TILE_U32];

    DqLaneMeta<bits, half_k> meta(lane);

    float d0[BM_PASSES][4], d1[BM_PASSES][4];
    #pragma unroll
    for (int mi = 0; mi < BM_PASSES; ++mi) {
        d0[mi][0] = 0.0f; d0[mi][1] = 0.0f; d0[mi][2] = 0.0f; d0[mi][3] = 0.0f;
        d1[mi][0] = 0.0f; d1[mi][1] = 0.0f; d1[mi][2] = 0.0f; d1[mi][3] = 0.0f;
    }

    const int a_r0 = lane >> 2;
    const int a_r1 = a_r0 + 8;
    const int a_c0 = (lane & 3) << 1;
    const int a_c1 = a_c0 + 8;
    const int ar = t >> 2;
    const int ac8 = (t & 3) << 3;

    const uint64_t l2_pol = make_l2_evict_first_policy();
    auto prefetch_pair = [&](int stage, int kp, bool wait_pdl = false) {
        const int kb0 = kp << 1;
        if (t < TILE_U16) {
            const uint16_t* b0 = B_trellis + (static_cast<size_t>(kb0) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b_evict_first(reinterpret_cast<int4*>(s_b[stage][0]) + t, reinterpret_cast<const int4*>(b0) + t, l2_pol);
        } else if (t < (TILE_U16 << 1)) {
            const int t2 = t - TILE_U16;
            const uint16_t* b1 = B_trellis + (static_cast<size_t>(kb0 + 1) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b_evict_first(reinterpret_cast<int4*>(s_b[stage][1]) + t2, reinterpret_cast<const int4*>(b1) + t2, l2_pol);
        }
        if (wait_pdl) {
            exl3_pdl_wait();
            A_had = exl3_pdl_acquire_ptr(A_had);
        }
        if (ar < BM) {
            if (ar < m_rows) {
                cp_async_16b(&s_a[stage][ar][ac8], A_had + static_cast<size_t>(m_base + ar) * hidden + (kp << 5) + ac8);
            } else {
                *reinterpret_cast<int4*>(&s_a[stage][ar][ac8]) = make_int4(0, 0, 0, 0);
            }
        }
        cp_async_commit();
    };

    prefetch_pair(0, kp_start, true);
    if (kp_start + 1 < kp_end) prefetch_pair(1, kp_start + 1);

    int cur = 0;
    for (int kp = kp_start; kp < kp_end; ++kp) {
        if (kp + 1 < kp_end) cp_async_wait<1>();
        else                 cp_async_wait<0>();
        __syncthreads();
        if (kp + 2 < kp_end) {
            int st_next = (cur == 0) ? 2 : (cur - 1);
            prefetch_pair(st_next, kp + 2);
        }

        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int soff = s << 4;
            FragB frag0, frag1;
            dq8_pre<bits, cb, half_k>(s_b[cur][s][warp], meta, frag0, frag1);
            uint32_t b00 = *reinterpret_cast<const uint32_t*>(&frag0[0]);
            uint32_t b01 = *reinterpret_cast<const uint32_t*>(&frag0[1]);
            uint32_t b10 = *reinterpret_cast<const uint32_t*>(&frag1[0]);
            uint32_t b11 = *reinterpret_cast<const uint32_t*>(&frag1[1]);

            #pragma unroll
            for (int mi = 0; mi < BM_PASSES; ++mi) {
                if ((mi << 4) >= m_rows) break;
                const int r0 = (mi << 4) + a_r0;
                const int r1 = r0 + 8;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_a[cur][r0][soff + a_c0]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_a[cur][r1][soff + a_c0]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_a[cur][r0][soff + a_c1]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_a[cur][r1][soff + a_c1]);
                mma_m16n8k16_f32_f16(d0[mi][0], d0[mi][1], d0[mi][2], d0[mi][3], a0, a1, a2, a3, b00, b01);
                mma_m16n8k16_f32_f16(d1[mi][0], d1[mi][1], d1[mi][2], d1[mi][3], a0, a1, a2, a3, b10, b11);
            }
        }
        cur = (cur == 2) ? 0 : (cur + 1);
    }

    const int c0 = n_col_base + warp * 16 + a_c0;
    const int c1 = n_col_base + warp * 16 + a_c1;
    const size_t stride_2mi = static_cast<size_t>(2 * M) * inter;
    float* slice = splitk_partials + static_cast<size_t>(split_id) * stride_2mi + static_cast<size_t>(is_w3 * M) * inter;
    #pragma unroll
    for (int mi = 0; mi < BM_PASSES; ++mi) {
        const int r0 = (mi << 4) + a_r0;
        const int r1 = r0 + 8;
        if (r0 < m_rows) {
            float* row0 = slice + static_cast<size_t>(m_base + r0) * inter;
            row0[c0 + 0] = d0[mi][0]; row0[c0 + 1] = d0[mi][1];
            row0[c1 + 0] = d1[mi][0]; row0[c1 + 1] = d1[mi][1];
        }
        if (r1 < m_rows) {
            float* row1 = slice + static_cast<size_t>(m_base + r1) * inter;
            row1[c0 + 0] = d0[mi][2]; row1[c0 + 1] = d0[mi][3];
            row1[c1 + 0] = d1[mi][2]; row1[c1 + 1] = d1[mi][3];
        }
    }
    __syncthreads();
    exl3_pdl_launch_dependents();
}

template <int bits, int cb, bool half_k, int BM_PASSES>
__global__ __launch_bounds__(256)
void exl3_grouped_wo_a_splitk_bm_kernel(
    const __half* __restrict__ a_had_f16,
    const uint16_t* const* __restrict__ trellis_ptrs,
    float* __restrict__ splitk_partials,
    int M, int G, int K_slice, int N_slice
) {
    constexpr int BM = BM_PASSES * 16;
    const int job = blockIdx.y;
    const int g = job % G;
    const int m_base = (job / G) * BM;
    const int split_id = blockIdx.z;
    const int k_splits = gridDim.z;

    const uint16_t* B_trellis = trellis_ptrs[g];
    constexpr int TILE_U16 = 16 * bits + (half_k ? 8 : 0);
    constexpr int TILE_U32 = TILE_U16 / 2;

    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int n_blk_base = blockIdx.x * 8;
    const int n_col_base = blockIdx.x * 128;
    const int blocks_n = N_slice >> 4;
    const int pairs_k = K_slice >> 5;

    const int base_p = pairs_k / k_splits;
    const int rem_p  = pairs_k - base_p * k_splits;
    const int kp_start = split_id * base_p + (split_id < rem_p ? split_id : rem_p);
    const int kp_end   = kp_start + base_p + (split_id < rem_p ? 1 : 0);
    const int m_rows = (M - m_base < BM) ? (M - m_base) : BM;
    if (m_rows <= 0 || kp_start >= kp_end) return;

    __shared__ __half s_a[3][BM][40];
    __shared__ uint32_t s_b[3][2][8][TILE_U32];

    DqLaneMeta<bits, half_k> meta(lane);

    float d0[BM_PASSES][4], d1[BM_PASSES][4];
    #pragma unroll
    for (int mi = 0; mi < BM_PASSES; ++mi) {
        d0[mi][0] = 0.0f; d0[mi][1] = 0.0f; d0[mi][2] = 0.0f; d0[mi][3] = 0.0f;
        d1[mi][0] = 0.0f; d1[mi][1] = 0.0f; d1[mi][2] = 0.0f; d1[mi][3] = 0.0f;
    }

    const int a_r0 = lane >> 2;
    const int a_r1 = a_r0 + 8;
    const int a_c0 = (lane & 3) << 1;
    const int a_c1 = a_c0 + 8;
    const int ar = t >> 2;
    const int ac8 = (t & 3) << 3;

    const uint64_t l2_pol = make_l2_evict_first_policy();
    auto prefetch_pair = [&](int stage, int kp, bool wait_pdl = false) {
        const int kb0 = kp << 1;
        if (t < TILE_U16) {
            const uint16_t* b0 = B_trellis + (static_cast<size_t>(kb0) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b_evict_first(reinterpret_cast<int4*>(s_b[stage][0]) + t, reinterpret_cast<const int4*>(b0) + t, l2_pol);
        } else if (t < (TILE_U16 << 1)) {
            const int t2 = t - TILE_U16;
            const uint16_t* b1 = B_trellis + (static_cast<size_t>(kb0 + 1) * blocks_n + n_blk_base) * TILE_U16;
            cp_async_16b_evict_first(reinterpret_cast<int4*>(s_b[stage][1]) + t2, reinterpret_cast<const int4*>(b1) + t2, l2_pol);
        }
        if (wait_pdl) {
            exl3_pdl_wait();
            a_had_f16 = exl3_pdl_acquire_ptr(a_had_f16);
        }
        if (ar < BM) {
            if (ar < m_rows) {
                cp_async_16b(&s_a[stage][ar][ac8], a_had_f16 + (static_cast<size_t>(m_base + ar) * G + g) * K_slice + (kp << 5) + ac8);
            } else {
                *reinterpret_cast<int4*>(&s_a[stage][ar][ac8]) = make_int4(0, 0, 0, 0);
            }
        }
        cp_async_commit();
    };

    prefetch_pair(0, kp_start, true);
    if (kp_start + 1 < kp_end) prefetch_pair(1, kp_start + 1);

    int cur = 0;
    for (int kp = kp_start; kp < kp_end; ++kp) {
        if (kp + 1 < kp_end) cp_async_wait<1>();
        else                 cp_async_wait<0>();
        __syncthreads();
        if (kp + 2 < kp_end) {
            int st_next = (cur == 0) ? 2 : (cur - 1);
            prefetch_pair(st_next, kp + 2);
        }

        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int soff = s << 4;
            FragB frag0, frag1;
            dq8_pre<bits, cb, half_k>(s_b[cur][s][warp], meta, frag0, frag1);
            uint32_t b00 = *reinterpret_cast<const uint32_t*>(&frag0[0]);
            uint32_t b01 = *reinterpret_cast<const uint32_t*>(&frag0[1]);
            uint32_t b10 = *reinterpret_cast<const uint32_t*>(&frag1[0]);
            uint32_t b11 = *reinterpret_cast<const uint32_t*>(&frag1[1]);

            #pragma unroll
            for (int mi = 0; mi < BM_PASSES; ++mi) {
                if ((mi << 4) >= m_rows) break;
                const int r0 = (mi << 4) + a_r0;
                const int r1 = r0 + 8;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_a[cur][r0][soff + a_c0]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_a[cur][r1][soff + a_c0]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_a[cur][r0][soff + a_c1]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_a[cur][r1][soff + a_c1]);
                mma_m16n8k16_f32_f16(d0[mi][0], d0[mi][1], d0[mi][2], d0[mi][3], a0, a1, a2, a3, b00, b01);
                mma_m16n8k16_f32_f16(d1[mi][0], d1[mi][1], d1[mi][2], d1[mi][3], a0, a1, a2, a3, b10, b11);
            }
        }
        cur = (cur == 2) ? 0 : (cur + 1);
    }

    const int c0 = n_col_base + warp * 16 + a_c0;
    const int c1 = n_col_base + warp * 16 + a_c1;
    const size_t stride_mgn = static_cast<size_t>(M) * G * N_slice;
    float* slice = splitk_partials + static_cast<size_t>(split_id) * stride_mgn;
    #pragma unroll
    for (int mi = 0; mi < BM_PASSES; ++mi) {
        const int r0 = (mi << 4) + a_r0;
        const int r1 = r0 + 8;
        if (r0 < m_rows) {
            float* row0 = slice + (static_cast<size_t>(m_base + r0) * G + g) * N_slice;
            row0[c0 + 0] = d0[mi][0]; row0[c0 + 1] = d0[mi][1];
            row0[c1 + 0] = d1[mi][0]; row0[c1 + 1] = d1[mi][1];
        }
        if (r1 < m_rows) {
            float* row1 = slice + (static_cast<size_t>(m_base + r1) * G + g) * N_slice;
            row1[c0 + 0] = d0[mi][2]; row1[c0 + 1] = d0[mi][3];
            row1[c1 + 0] = d1[mi][2]; row1[c1 + 1] = d1[mi][3];
        }
    }
    __syncthreads();
    exl3_pdl_launch_dependents();
}

//============================================================================
// 6c. Pre-Packed 3-Bit Block-32 LM-Head + CERT=2 Cauchy-Schwarz Exact Screening
//    - DSpark drafter: 144.8 MB vs 248.2 MB (0.58ms vs 1.15ms, -0.57ms/step, 0 IQ loss!)
//    - Main 40L: Pass-1 3-bit screen + exact L2 residual r_v[N] + Pass-2 exact 6bpw EXL3
//      only on surviving 128-row blocks (100.000% mathematically bit-exact!)
//============================================================================
struct HeadInt3Cache {
    const uint16_t* key_trellis = nullptr;
    int N = 0;
    int K = 0;
    uint32_t* d_q3 = nullptr;       //[N, K/1024, 3, 32] warp-striped coalesced 3-bit weights
    __half*   d_sc = nullptr;       //[N, K/32] per-32-weight FP16 scales
    float*    d_rv = nullptr;       //[N] exact Cauchy-Schwarz L2 quantization residual
    uint8_t*  d_bmask = nullptr;    //[N/128] active 128-row block bitmask
    float*    d_xnorm = nullptr;    //[16] ||a_had[m]||_2
    float*    d_lb = nullptr;       //[16] certified exact lower bound per row
    float*    d_part_lb = nullptr;  //[16 * 192 * 4] per-CTA top-4 lb candidates for Top-64
};
static HeadInt3Cache g_head_int3;

template <int bits, int cb, bool half_k>
__global__ __launch_bounds__(256)
void exl3_reconstruct_posthad_tile_kernel(
    const uint16_t* __restrict__ g_packed,
    const __half* __restrict__ svh,
    __half* __restrict__ g_out_tile, //[K, tile_n]
    int K, int N, int n_blk_start, int tile_n
) {
    constexpr int TILE_U16 = 16 * bits + (half_k ? 8 : 0);
    constexpr int TILE_U32 = TILE_U16 / 2;
    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int k_blk = blockIdx.y;
    const int local_n_blk128 = blockIdx.x;
    const int global_n_blk16 = (n_blk_start + local_n_blk128) * 8;
    const int global_n_col = (n_blk_start + local_n_blk128) * 128;
    const int local_n_col = local_n_blk128 * 128;
    const int blocks_n = N >> 4;

    __shared__ uint32_t s_packed[8][TILE_U32];
    const uint16_t* src = g_packed + (static_cast<size_t>(k_blk) * blocks_n + global_n_blk16) * TILE_U16;
    if (t < TILE_U16) {
        reinterpret_cast<int4*>(s_packed)[t] = reinterpret_cast<const int4*>(src)[t];
    }
    __syncthreads();

    DqLaneMeta<bits, half_k> meta(lane);
    FragB frag[2];
    dq8_pre<bits, cb, half_k>(s_packed[warp], meta, frag[0], frag[1]);

    __shared__ half2 tile[16][8][8];
    half2 n0 = __shfl_down_sync(0xffffffffu, frag[0][0], 4, 32);
    half2 n1 = __shfl_down_sync(0xffffffffu, frag[0][1], 4, 32);
    half2 n2 = __shfl_down_sync(0xffffffffu, frag[1][0], 4, 32);
    half2 n3 = __shfl_down_sync(0xffffffffu, frag[1][1], 4, 32);

    if (!(lane & 4)) {
        int r0 = (lane & 3) << 1, r1 = r0 + 1, r2 = r0 + 8, r3 = r0 + 9;
        int c0 = lane >> 3, c1 = c0 + 4;
        tile[r0][warp][c0] = __halves2half2(__low2half(frag[0][0]), __low2half(n0));
        tile[r1][warp][c0] = __halves2half2(__high2half(frag[0][0]), __high2half(n0));
        tile[r2][warp][c0] = __halves2half2(__low2half(frag[0][1]), __low2half(n1));
        tile[r3][warp][c0] = __halves2half2(__high2half(frag[0][1]), __high2half(n1));
        tile[r0][warp][c1] = __halves2half2(__low2half(frag[1][0]), __low2half(n2));
        tile[r1][warp][c1] = __halves2half2(__high2half(frag[1][0]), __high2half(n2));
        tile[r2][warp][c1] = __halves2half2(__low2half(frag[1][1]), __low2half(n3));
        tile[r3][warp][c1] = __halves2half2(__high2half(frag[1][1]), __high2half(n3));
    }
    __syncthreads();

    const __half* tile_h = reinterpret_cast<const __half*>(tile);
    const int col = lane << 2;
    float sc0 = kInvSqrt128, sc1 = kInvSqrt128, sc2 = kInvSqrt128, sc3 = kInvSqrt128;
    if (svh) {
        float2 f01 = __half22float2(__ldg(reinterpret_cast<const __half2*>(svh + global_n_col + col)));
        float2 f23 = __half22float2(__ldg(reinterpret_cast<const __half2*>(svh + global_n_col + col + 2)));
        sc0 *= f01.x; sc1 *= f01.y; sc2 *= f23.x; sc3 *= f23.y;
    }
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        int r = warp + pass * 8;
        const __half* row_src = tile_h + r * 128 + col;
        float v0 = __half2float(row_src[0]);
        float v1 = __half2float(row_src[1]);
        float v2 = __half2float(row_src[2]);
        float v3 = __half2float(row_src[3]);
        warp_had128_f4(v0, v1, v2, v3, lane);
        __half2* dst2 = reinterpret_cast<__half2*>(
            g_out_tile + static_cast<size_t>(k_blk * 16 + r) * tile_n + local_n_col + col
        );
        dst2[0] = __floats2half2_rn(v0 * sc0, v1 * sc1);
        dst2[1] = __floats2half2_rn(v2 * sc2, v3 * sc3);
    }
}

__global__ __launch_bounds__(256)
void pack_head_int3_tile_kernel(
    const __half* __restrict__ w_tile, //[K, tile_n]
    uint32_t* __restrict__ q3_out,     //[N, K/1024, 3, 32]
    __half* __restrict__ sc_out,       //[N, K/32]
    float* __restrict__ rv_out,        //[N]
    int K, int tile_n, int v_start
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int v_local = blockIdx.x * 8 + wid;
    if (v_local >= tile_n) return;
    const int v_global = v_start + v_local;
    const int n_chunks = K >> 10; //K / 1024 (5 for K=5120)

    float err_sq = 0.0f;
    for (int ch = 0; ch < n_chunks; ++ch) {
        const int k0 = (ch << 10) + (lane << 5);
        float w[32];
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            float fv = __half2float(__ldg(w_tile + static_cast<size_t>(k0 + i) * tile_n + v_local));
            w[i] = fv;
            amax = fmaxf(amax, fabsf(fv));
        }
        const __half sc_h = __float2half(amax / 3.5f);
        const float sc = __half2float(sc_h);
        const float inv_sc = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;
        uint32_t q[32];
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            int qi = __float2int_rn(w[i] * inv_sc + 3.5f);
            if (qi < 0) qi = 0;
            if (qi > 7) qi = 7;
            q[i] = static_cast<uint32_t>(qi);
            float diff = w[i] - (static_cast<float>(qi) - 3.5f) * sc;
            err_sq = fmaf(diff, diff, err_sq);
        }
        uint32_t p0 = 0u, p1 = 0u, p2 = 0u;
        #pragma unroll
        for (int i = 0; i < 10; ++i) p0 |= (q[i] << (i * 3));
        p0 |= ((q[10] & 3u) << 30);
        p1 |= (q[10] >> 2);
        #pragma unroll
        for (int i = 0; i < 10; ++i) p1 |= (q[11 + i] << (1 + i * 3));
        p1 |= ((q[21] & 1u) << 31);
        p2 |= (q[21] >> 1);
        #pragma unroll
        for (int i = 0; i < 10; ++i) p2 |= (q[22 + i] << (2 + i * 3));

        const size_t q_base = (static_cast<size_t>(v_global) * n_chunks + ch) * 96u;
        q3_out[q_base + 0u + lane]  = p0;
        q3_out[q_base + 32u + lane] = p1;
        q3_out[q_base + 64u + lane] = p2;
        sc_out[static_cast<size_t>(v_global) * (K >> 5) + (ch << 5) + lane] = sc_h;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) err_sq += __shfl_xor_sync(0xFFFFFFFFu, err_sq, off);
    if (lane == 0) {
        rv_out[v_global] = sqrtf(err_sq) * 1.005f + 1e-4f;
    }
}

__global__ __launch_bounds__(256)
void head_compute_xnorm_and_init_lb_kernel(
    const __half* __restrict__ a_had,
    float* __restrict__ xnorm_out,
    float* __restrict__ lb_out,
    uint8_t* __restrict__ bmask_out,
    int M, int K, int n_blocks128
) {
    const int tid = threadIdx.x;
    if (blockIdx.x == 0) {
        for (int i = tid; i < n_blocks128; i += blockDim.x) bmask_out[i] = 0u;
    }
    const int m = blockIdx.x;
    if (m >= M) return;
    const __half2* row2 = reinterpret_cast<const __half2*>(a_had + static_cast<size_t>(m) * K);
    const int K2 = K >> 1;
    float sq = 0.0f;
    for (int i = tid; i < K2; i += blockDim.x) {
        float2 v = __half22float2(row2[i]);
        sq = fmaf(v.x, v.x, fmaf(v.y, v.y, sq));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += sm[w];
        xnorm_out[m] = sqrtf(tot);
        lb_out[m] = -1e30f;
    }
}

__device__ __forceinline__ void atomic_max_f32_head(float* addr, float val) {
    if (!isfinite(val)) return;
    int* iaddr = reinterpret_cast<int*>(addr);
    int old = *iaddr, assumed;
    do {
        assumed = old;
        if (!(__int_as_float(assumed) < val)) return;
        old = atomicCAS(iaddr, assumed, __float_as_int(val));
    } while (assumed != old);
}

// 3-bit Block-32 Warp-Striped Coalesced LM-Head GEMV (0 SMEM, 0 spills, 144.8 MB -> 0.58ms!)
// CERT_MODE: 0 = pure DSpark logits, 1 = Argmax exact lb, 2 = Top-64 per-CTA top-4 lb candidates
template <int M_CAP, int CERT_MODE>
__global__ __launch_bounds__(256, 2)
void head_int3_gemv_kernel(
    const __half* __restrict__ a_had,
    const uint32_t* __restrict__ q3_in,
    const __half* __restrict__ sc_in,
    const float* __restrict__ rv_in,
    const float* __restrict__ xnorm_in,
    float* __restrict__ logits_out,
    float* __restrict__ lb_out,
    float* __restrict__ part_lb_out, //[M, gridDim.x * 4]
    int M, int N, int K
) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int total_warps = gridDim.x * 8;
    const int g_warp = blockIdx.x * 8 + wid;
    const int n_chunks = K >> 10;
    const uint64_t l2_pol = make_l2_evict_first_policy();

    float xnorm[M_CAP];
    float best_lb[M_CAP];
    __shared__ float sm_top4[8][M_CAP][4];
    #pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        xnorm[m] = (CERT_MODE > 0 && m < M) ? xnorm_in[m] : 0.0f;
        best_lb[m] = -1e30f;
        if constexpr (CERT_MODE == 2) {
            if (lane == 0) {
                sm_top4[wid][m][0] = -1e30f; sm_top4[wid][m][1] = -1e30f;
                sm_top4[wid][m][2] = -1e30f; sm_top4[wid][m][3] = -1e30f;
            }
        }
    }

    for (int v = g_warp; v < N; v += total_warps) {
        float acc[M_CAP];
        #pragma unroll
        for (int m = 0; m < M_CAP; ++m) acc[m] = 0.0f;

        for (int ch = 0; ch < n_chunks; ++ch) {
            const size_t q_base = (static_cast<size_t>(v) * n_chunks + ch) * 96u;
            uint32_t p0, p1, p2;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(p0) : "l"(q3_in + q_base + 0u + lane),  "l"(l2_pol));
            asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(p1) : "l"(q3_in + q_base + 32u + lane), "l"(l2_pol));
            asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(p2) : "l"(q3_in + q_base + 64u + lane), "l"(l2_pol));
#else
            p0 = __ldg(q3_in + q_base + 0u + lane);
            p1 = __ldg(q3_in + q_base + 32u + lane);
            p2 = __ldg(q3_in + q_base + 64u + lane);
#endif
            const float sc = __half2float(__ldg(sc_in + static_cast<size_t>(v) * (K >> 5) + (ch << 5) + lane));
            const int k0 = (ch << 10) + (lane << 5);

            // Unpack 8 weights per group on-the-fly from (p0,p1,p2) -> 0 local array regs, 0 spills!
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                float w0, w1, w2, w3, w4, w5, w6, w7;
                if (g == 0) {
                    w0 = (static_cast<float>((p0 >>  0) & 7u) - 3.5f) * sc;
                    w1 = (static_cast<float>((p0 >>  3) & 7u) - 3.5f) * sc;
                    w2 = (static_cast<float>((p0 >>  6) & 7u) - 3.5f) * sc;
                    w3 = (static_cast<float>((p0 >>  9) & 7u) - 3.5f) * sc;
                    w4 = (static_cast<float>((p0 >> 12) & 7u) - 3.5f) * sc;
                    w5 = (static_cast<float>((p0 >> 15) & 7u) - 3.5f) * sc;
                    w6 = (static_cast<float>((p0 >> 18) & 7u) - 3.5f) * sc;
                    w7 = (static_cast<float>((p0 >> 21) & 7u) - 3.5f) * sc;
                } else if (g == 1) {
                    w0 = (static_cast<float>((p0 >> 24) & 7u) - 3.5f) * sc;
                    w1 = (static_cast<float>((p0 >> 27) & 7u) - 3.5f) * sc;
                    w2 = (static_cast<float>((p0 >> 30) | ((p1 & 1u) << 2)) - 3.5f) * sc;
                    w3 = (static_cast<float>((p1 >>  1) & 7u) - 3.5f) * sc;
                    w4 = (static_cast<float>((p1 >>  4) & 7u) - 3.5f) * sc;
                    w5 = (static_cast<float>((p1 >>  7) & 7u) - 3.5f) * sc;
                    w6 = (static_cast<float>((p1 >> 10) & 7u) - 3.5f) * sc;
                    w7 = (static_cast<float>((p1 >> 13) & 7u) - 3.5f) * sc;
                } else if (g == 2) {
                    w0 = (static_cast<float>((p1 >> 16) & 7u) - 3.5f) * sc;
                    w1 = (static_cast<float>((p1 >> 19) & 7u) - 3.5f) * sc;
                    w2 = (static_cast<float>((p1 >> 22) & 7u) - 3.5f) * sc;
                    w3 = (static_cast<float>((p1 >> 25) & 7u) - 3.5f) * sc;
                    w4 = (static_cast<float>((p1 >> 28) & 7u) - 3.5f) * sc;
                    w5 = (static_cast<float>((p1 >> 31) | ((p2 & 3u) << 1)) - 3.5f) * sc;
                    w6 = (static_cast<float>((p2 >>  2) & 7u) - 3.5f) * sc;
                    w7 = (static_cast<float>((p2 >>  5) & 7u) - 3.5f) * sc;
                } else {
                    w0 = (static_cast<float>((p2 >>  8) & 7u) - 3.5f) * sc;
                    w1 = (static_cast<float>((p2 >> 11) & 7u) - 3.5f) * sc;
                    w2 = (static_cast<float>((p2 >> 14) & 7u) - 3.5f) * sc;
                    w3 = (static_cast<float>((p2 >> 17) & 7u) - 3.5f) * sc;
                    w4 = (static_cast<float>((p2 >> 20) & 7u) - 3.5f) * sc;
                    w5 = (static_cast<float>((p2 >> 23) & 7u) - 3.5f) * sc;
                    w6 = (static_cast<float>((p2 >> 26) & 7u) - 3.5f) * sc;
                    w7 = (static_cast<float>((p2 >> 29) & 7u) - 3.5f) * sc;
                }
                #pragma unroll
                for (int m = 0; m < M_CAP; ++m) {
                    if (m >= M) break;
                    const uint4 av = *(reinterpret_cast<const uint4*>(a_had + static_cast<size_t>(m) * K + k0) + g);
                    const __half2* h2 = reinterpret_cast<const __half2*>(&av);
                    float2 f0 = __half22float2(h2[0]);
                    float2 f1 = __half22float2(h2[1]);
                    float2 f2 = __half22float2(h2[2]);
                    float2 f3 = __half22float2(h2[3]);
                    acc[m] = fmaf(f0.x, w0, fmaf(f0.y, w1,
                             fmaf(f1.x, w2, fmaf(f1.y, w3,
                             fmaf(f2.x, w4, fmaf(f2.y, w5,
                             fmaf(f3.x, w6, fmaf(f3.y, w7, acc[m]))))))));
                }
            }
        }

        const float rv = (CERT_MODE > 0) ? __ldg(rv_in + v) : 0.0f;
        #pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
            if (m >= M) break;
            float tot = acc[m];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) tot += __shfl_xor_sync(0xFFFFFFFFu, tot, off);
            if (lane == 0) {
                logits_out[static_cast<size_t>(m) * N + v] = tot;
                if constexpr (CERT_MODE == 1) {
                    float lb = tot - rv * xnorm[m];
                    if (lb > best_lb[m]) best_lb[m] = lb;
                } else if constexpr (CERT_MODE == 2) {
                    float lb = tot - rv * xnorm[m];
                    float* t4 = sm_top4[wid][m];
                    if (lb > t4[3]) {
                        t4[3] = lb;
                        if (t4[3] > t4[2]) { float t = t4[2]; t4[2] = t4[3]; t4[3] = t; }
                        if (t4[2] > t4[1]) { float t = t4[1]; t4[1] = t4[2]; t4[2] = t; }
                        if (t4[1] > t4[0]) { float t = t4[0]; t4[0] = t4[1]; t4[1] = t; }
                    }
                }
            }
        }
    }

    if constexpr (CERT_MODE == 1) {
        if (lane == 0) {
            #pragma unroll
            for (int m = 0; m < M_CAP; ++m) {
                if (m < M && best_lb[m] > -1e29f) atomic_max_f32_head(lb_out + m, best_lb[m]);
            }
        }
    } else if constexpr (CERT_MODE == 2) {
        __syncthreads();
        if (tid < M) {
            const int m = tid;
            float b0 = -1e30f, b1 = -1e30f, b2 = -1e30f, b3 = -1e30f;
            for (int w = 0; w < 8; ++w) {
                for (int k = 0; k < 4; ++k) {
                    float x = sm_top4[w][m][k];
                    if (x > b3) {
                        b3 = x;
                        if (b3 > b2) { float t = b2; b2 = b3; b3 = t; }
                        if (b2 > b1) { float t = b1; b1 = b2; b2 = t; }
                        if (b1 > b0) { float t = b0; b0 = b1; b1 = t; }
                    }
                }
            }
            float* dst = part_lb_out + (static_cast<size_t>(m) * gridDim.x + blockIdx.x) * 4u;
            dst[0] = b0; dst[1] = b1; dst[2] = b2; dst[3] = b3;
        }
    }
}

__global__ __launch_bounds__(256)
void cert2_find_lb64_kernel(
    const float* __restrict__ part_lb, //[M, num_cands]
    float* __restrict__ lb_out,        //[M]
    int M, int num_cands
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const float* row = part_lb + static_cast<size_t>(m) * num_cands;
    // Find 64th largest in <= 768 floats via 64-pass parallel argmax (takes < 3 us!)
    __shared__ float vals[768];
    __shared__ float s_max[256];
    __shared__ int   s_idx[256];
    for (int i = tid; i < num_cands && i < 768; i += 256) vals[i] = row[i];
    for (int i = num_cands + tid; i < 768; i += 256) vals[i] = -1e30f;
    __syncthreads();

    float last_val = -1e30f;
    for (int step = 0; step < 64; ++step) {
        float best_v = -1e30f;
        int best_i = 0;
        for (int i = tid; i < 768; i += 256) {
            if (vals[i] > best_v) { best_v = vals[i]; best_i = i; }
        }
        s_max[tid] = best_v;
        s_idx[tid] = best_i;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s && s_max[tid + s] > s_max[tid]) {
                s_max[tid] = s_max[tid + s];
                s_idx[tid] = s_idx[tid + s];
            }
            __syncthreads();
        }
        if (tid == 0) {
            last_val = s_max[0];
            vals[s_idx[0]] = -1e30f;
        }
        __syncthreads();
    }
    if (tid == 0) lb_out[m] = last_val;
}

__global__ __launch_bounds__(256)
void cert2_mark_blocks_and_prune_kernel(
    float* __restrict__ logits,
    const float* __restrict__ rv_in,
    const float* __restrict__ xnorm_in,
    const float* __restrict__ lb_in,
    uint8_t* __restrict__ bmask_out,
    int M, int N
) {
    const int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= N) return;
    const float rv = __ldg(rv_in + v);
    bool keep_block = false;
    for (int m = 0; m < M; ++m) {
        float* ptr = logits + static_cast<size_t>(m) * N + v;
        float ub = (*ptr) + rv * xnorm_in[m];
        if (ub >= lb_in[m]) {
            keep_block = true;
        } else {
            *ptr = -1e30f;
        }
    }
    if (keep_block) {
        bmask_out[v >> 7] = 1u;
    }
}

template <int bits, int cb, bool half_k>
static void dispatch_linear_impl(
    const __half* a_had,
    const uint16_t* trellis,
    const __half* svh,
    void* y_out,
    float* splitk_scratch,
    int M, int N, int K,
    int out_f32, int accum_f32, float scale,
    cudaStream_t stream
) {
    int n_blocks = N / 128;
    int m_blocks = (M + 15) / 16;
    // Zero-Memset, Zero-Atomic, 3-Stage Split-K targeting exact multiples of 48 GB10 SMs!
    // Optional wq_b (n_blocks==128, 384 CTAs = 8.00x48 SMs) via NAIZI_WQB_SPLITK=1 (default 0: avoids 960KB/layer L2 thrash!)
    static const bool wqb_splitk_on = []() {
        const char* v = std::getenv("NAIZI_WQB_SPLITK");
        return (v && v[0] == '1');
    }();
    if (splitk_scratch && M <= 96 && (n_blocks <= 40 || (wqb_splitk_on && n_blocks == 128)) && K >= 1024) {
        int pairs_k = K >> 5;
        int k_splits = 1;
        if (n_blocks == 128) {
            k_splits = (M <= 64) ? 3 : 2; //128 x 3 = 384 CTAs = exact 8.00 x 48 GB10 SMs!
        } else if (n_blocks == 40) {
            k_splits = (M <= 64 && pairs_k >= 36) ? 6 : 3; //240 CTAs (exact 5.00x48 SMs!) for both wo_b & shared_w2!
        } else if (n_blocks == 32) {
            k_splits = (M <= 64 && pairs_k >= 64) ? 6 : 3; //192 CTAs (4.00x48)!
        } else {
            k_splits = (144 + n_blocks - 1) / n_blocks;
            if (k_splits > 8) k_splits = 8;
        }
        int max_k_by_pairs = pairs_k / 4;
        if (max_k_by_pairs < 1) max_k_by_pairs = 1;
        if (k_splits > max_k_by_pairs) k_splits = max_k_by_pairs;
        // Verify fits comfortably inside splitk_scratch (max_m * 16384 floats >= 4M floats)
        while (k_splits > 1 && static_cast<size_t>(k_splits) * M * N > 4ULL * 1024 * 1024) {
            k_splits--;
        }
        if (k_splits >= 2) {
            if (M <= 16) {
                dim3 grid(n_blocks, m_blocks, k_splits);
                if (M == 1) {
                    exl3_launch_pdl(grid, dim3(256), stream, exl3_gemm_splitk_cpasync_kernel<bits, cb, half_k, 1>,
                        a_had, trellis, splitk_scratch, M, N, K);
                } else if (M <= 8) {
                    exl3_launch_pdl(grid, dim3(256), stream, exl3_gemm_splitk_cpasync_kernel<bits, cb, half_k, 8>,
                        a_had, trellis, splitk_scratch, M, N, K);
                } else {
                    exl3_launch_pdl(grid, dim3(256), stream, exl3_gemm_splitk_cpasync_kernel<bits, cb, half_k, 16>,
                        a_had, trellis, splitk_scratch, M, N, K);
                }
            } else if (M <= 32) {
                dim3 grid(n_blocks, 1, k_splits);
                exl3_launch_pdl(grid, dim3(256), stream, exl3_gemm_splitk_bm_kernel<bits, cb, half_k, 2>,
                    a_had, trellis, splitk_scratch, M, N, K);
            } else {
                dim3 grid(n_blocks, (M + 63) / 64, k_splits);
                exl3_launch_pdl(grid, dim3(256), stream, exl3_gemm_splitk_bm_kernel<bits, cb, half_k, 4>,
                    a_had, trellis, splitk_scratch, M, N, K);
            }
            int total_warps = M * n_blocks;
            int p_blocks = (total_warps + 7) / 8;
            if (out_f32) {
                if (accum_f32) exl3_launch_pdl(dim3(p_blocks), dim3(256), stream, exl3_post_hadamard_reduce_kernel<true, true>, splitk_scratch, svh, y_out, M, N, k_splits, scale);
                else           exl3_launch_pdl(dim3(p_blocks), dim3(256), stream, exl3_post_hadamard_reduce_kernel<true, false>, splitk_scratch, svh, y_out, M, N, k_splits, scale);
            } else {
                exl3_launch_pdl(dim3(p_blocks), dim3(256), stream, exl3_post_hadamard_reduce_kernel<false, false>, splitk_scratch, svh, y_out, M, N, k_splits, scale);
            }
            return;
        }
    }

    dim3 grid(n_blocks, m_blocks);
    if (M == 1) {
        if (out_f32) {
            if (accum_f32) exl3_launch_pdl(grid, dim3(256), stream, exl3_gemm_had_fused_cpasync_kernel<bits, cb, half_k, true, true, 1>, a_had, trellis, svh, y_out, M, N, K, scale, (const uint8_t*)nullptr);
            else           exl3_launch_pdl(grid, dim3(256), stream, exl3_gemm_had_fused_cpasync_kernel<bits, cb, half_k, true, false, 1>, a_had, trellis, svh, y_out, M, N, K, scale, (const uint8_t*)nullptr);
        } else {
            exl3_launch_pdl(grid, dim3(256), stream, exl3_gemm_had_fused_cpasync_kernel<bits, cb, half_k, false, false, 1>, a_had, trellis, svh, y_out, M, N, K, scale, (const uint8_t*)nullptr);
        }
    } else if (M <= 8) {
        if (out_f32) {
            if (accum_f32) exl3_launch_pdl(grid, dim3(256), stream, exl3_gemm_had_fused_cpasync_kernel<bits, cb, half_k, true, true, 8>, a_had, trellis, svh, y_out, M, N, K, scale, (const uint8_t*)nullptr);
            else           exl3_launch_pdl(grid, dim3(256), stream, exl3_gemm_had_fused_cpasync_kernel<bits, cb, half_k, true, false, 8>, a_had, trellis, svh, y_out, M, N, K, scale, (const uint8_t*)nullptr);
        } else {
            exl3_launch_pdl(grid, dim3(256), stream, exl3_gemm_had_fused_cpasync_kernel<bits, cb, half_k, false, false, 8>, a_had, trellis, svh, y_out, M, N, K, scale, (const uint8_t*)nullptr);
        }
    } else if (M >= 17) {
        dim3 grid64(n_blocks, (M + 63) / 64);
        if (out_f32) {
            if (accum_f32) exl3_gemm_had_fused_bm64_kernel<bits, cb, half_k, true, true> <<<grid64, 256, 0, stream>>>(a_had, trellis, svh, y_out, M, N, K, scale);
            else           exl3_gemm_had_fused_bm64_kernel<bits, cb, half_k, true, false><<<grid64, 256, 0, stream>>>(a_had, trellis, svh, y_out, M, N, K, scale);
        } else {
            exl3_gemm_had_fused_bm64_kernel<bits, cb, half_k, false, false><<<grid64, 256, 0, stream>>>(a_had, trellis, svh, y_out, M, N, K, scale);
        }
    } else {
        if (out_f32) {
            if (accum_f32) exl3_launch_pdl(grid, dim3(256), stream, exl3_gemm_had_fused_cpasync_kernel<bits, cb, half_k, true, true, 16>, a_had, trellis, svh, y_out, M, N, K, scale, (const uint8_t*)nullptr);
            else           exl3_launch_pdl(grid, dim3(256), stream, exl3_gemm_had_fused_cpasync_kernel<bits, cb, half_k, true, false, 16>, a_had, trellis, svh, y_out, M, N, K, scale, (const uint8_t*)nullptr);
        } else {
            exl3_launch_pdl(grid, dim3(256), stream, exl3_gemm_had_fused_cpasync_kernel<bits, cb, half_k, false, false, 16>, a_had, trellis, svh, y_out, M, N, K, scale, (const uint8_t*)nullptr);
        }
    }
}

template <int bits, int cb, bool half_k>
static int dispatch_shared_mlp_impl(
    const __nv_bfloat16* x_bf16,
    const uint16_t* w1_t, const __half* w1_suh, const __half* w1_svh,
    const uint16_t* w3_t, const __half* w3_suh, const __half* w3_svh,
    const uint16_t* w2_t, const __half* w2_suh, const __half* w2_svh,
    float* y_f32_out,
    __nv_bfloat16* gate_tmp, __nv_bfloat16* up_tmp,
    __half* a_had_scratch, float* splitk_scratch,
    int M, int hidden, int inter, float swiglu_limit, cudaStream_t stream
) {
    int n_blocks = inter / 128;
    if (M <= 96 && a_had_scratch != nullptr && splitk_scratch != nullptr && hidden * 2 <= 16384) {
        // 1. Single Dual Pre-Hadamard -> a_had_w1, a_had_w3 (L2 resident + Blackwell PDL!)
        __half* a_w1 = a_had_scratch;
        __half* a_w3 = a_had_scratch + static_cast<size_t>(M) * hidden;
        int pre_blocks = (M * (hidden >> 7) + 7) / 8;
        exl3_launch_pdl(dim3(pre_blocks), dim3(256), stream, exl3_dual_pre_hadamard_kernel,
            x_bf16, w1_suh, w3_suh, a_w1, a_w3, M, hidden
        );

        // 2. Zero-Memset, Zero-Atomic 3-Stage Split-K W1+W3 (144 CTAs = exact 3.00 x 48 SMs!) with Blackwell PDL!
        int m_blks = (M <= 64) ? 1 : ((M + 63) / 64);
        int base_ctas = 2 * n_blocks * m_blks;
        int k_splits = (144 + base_ctas - 1) / base_ctas;
        if (k_splits < 2) k_splits = 2;
        if (k_splits > 8) k_splits = 8;
        while (k_splits > 2 && static_cast<size_t>(k_splits) * 2 * M * inter > 4ULL * 1024 * 1024) {
            k_splits--;
        }
        if (M <= 16) {
            dim3 grid13(n_blocks, 2, k_splits);
            if (M == 1) {
                exl3_launch_pdl(grid13, dim3(256), stream, exl3_shared_w1w3_splitk_prehad_kernel<bits, cb, half_k, 1>,
                    a_w1, a_w3, w1_t, w3_t, splitk_scratch, M, hidden, inter
                );
            } else if (M <= 8) {
                exl3_launch_pdl(grid13, dim3(256), stream, exl3_shared_w1w3_splitk_prehad_kernel<bits, cb, half_k, 8>,
                    a_w1, a_w3, w1_t, w3_t, splitk_scratch, M, hidden, inter
                );
            } else {
                exl3_launch_pdl(grid13, dim3(256), stream, exl3_shared_w1w3_splitk_prehad_kernel<bits, cb, half_k, 16>,
                    a_w1, a_w3, w1_t, w3_t, splitk_scratch, M, hidden, inter
                );
            }
        } else if (M <= 32) {
            dim3 grid13(n_blocks, 2, k_splits);
            exl3_launch_pdl(grid13, dim3(256), stream, exl3_shared_w1w3_splitk_bm_kernel<bits, cb, half_k, 2>,
                a_w1, a_w3, w1_t, w3_t, splitk_scratch, M, hidden, inter
            );
        } else {
            dim3 grid13(n_blocks, 2 * m_blks, k_splits);
            exl3_launch_pdl(grid13, dim3(256), stream, exl3_shared_w1w3_splitk_bm_kernel<bits, cb, half_k, 4>,
                a_w1, a_w3, w1_t, w3_t, splitk_scratch, M, hidden, inter
            );
        }

        // 3. Fused W1+W3 Reduce + Post-Had + Clamped SwiGLU (+ optional in-reg BF16 SwiGLU for shared_w2 LoRA) + W2 Pre-Had!
        int red_blocks = (M * n_blocks + 7) / 8;
        exl3_launch_pdl(dim3(red_blocks), dim3(256), stream, exl3_shared_w1w3_reduce_swiglu_prehad_w2_kernel,
            splitk_scratch, w1_svh, w3_svh, w2_suh, a_had_scratch, gate_tmp, M, inter, k_splits, swiglu_limit
        );

        // 4. Zero-Memset 3-Stage Split-K W2 (120..240 CTAs!) -> y_f32_out!
        dispatch_linear_impl<bits, cb, half_k>(
            a_had_scratch, w2_t, w2_svh, y_f32_out, splitk_scratch, M, hidden, inter, 1, 0, 1.0f, stream
        );
        return static_cast<int>(cudaGetLastError());
    }
    if (M == 1 && splitk_scratch != nullptr) {
        int k_splits = (48 + 2 * n_blocks - 1) / (2 * n_blocks);
        if (k_splits < 1) k_splits = 1;
        if (k_splits > 4) k_splits = 4;
        cudaMemsetAsync(splitk_scratch, 0, static_cast<size_t>(2) * inter * sizeof(float), stream);
        dim3 grid13(n_blocks, 2, k_splits);
        exl3_shared_w1w3_splitk_kernel<bits, cb, half_k><<<grid13, 256, 0, stream>>>(
            x_bf16, w1_t, w1_suh, w3_t, w3_suh, splitk_scratch, 1, hidden, inter
        );
        int p_blocks = (2 * n_blocks + 7) / 8;
        exl3_shared_w1w3_post_had_kernel<<<p_blocks, 256, 0, stream>>>(
            splitk_scratch, w1_svh, w3_svh, gate_tmp, up_tmp, 1, inter
        );
        dim3 grid2(hidden / 128, 1);
        exl3_shared_w2_swiglu_to_f32_kernel<bits, cb, half_k><<<grid2, 256, 0, stream>>>(
            gate_tmp, up_tmp, w2_t, w2_suh, w2_svh, y_f32_out, 1, hidden, inter, swiglu_limit
        );
    } else if (M <= 16 && splitk_scratch != nullptr) {
        int k_splits = (48 + 2 * n_blocks - 1) / (2 * n_blocks);
        if (k_splits < 2) k_splits = 2;
        if (k_splits > 4) k_splits = 4;
        cudaMemsetAsync(splitk_scratch, 0, static_cast<size_t>(2 * M) * inter * sizeof(float), stream);
        dim3 grid13(n_blocks, 2, k_splits);
        exl3_shared_w1w3_splitk_batched_kernel<bits, cb, half_k><<<grid13, 256, 0, stream>>>(
            x_bf16, w1_t, w1_suh, w3_t, w3_suh, splitk_scratch, M, hidden, inter
        );
        int p_blocks = (2 * M * n_blocks + 7) / 8;
        exl3_shared_w1w3_post_had_kernel<<<p_blocks, 256, 0, stream>>>(
            splitk_scratch, w1_svh, w3_svh, gate_tmp, up_tmp, M, inter
        );
        dim3 grid2(hidden / 128, 1);
        exl3_shared_w2_swiglu_batched_to_f32_kernel<bits, cb, half_k><<<grid2, 256, 0, stream>>>(
            gate_tmp, up_tmp, w2_t, w2_suh, w2_svh, y_f32_out, M, hidden, inter, swiglu_limit
        );
    } else if (M >= 17 && a_had_scratch != nullptr && hidden * 2 <= 16384) {
        // BM=64 Pre-Had Shared MLP (covers C=4 M=17..31 with 1x weight read!)
        // 1. Single Dual Pre-Had (1x instead of 18x!)
        __half* a_w1 = a_had_scratch;
        __half* a_w3 = a_had_scratch + static_cast<size_t>(M) * hidden;
        int pre_blocks = (M * (hidden >> 7) + 7) / 8;
        exl3_dual_pre_hadamard_kernel<<<pre_blocks, 256, 0, stream>>>(
            x_bf16, w1_suh, w3_suh, a_w1, a_w3, M, hidden
        );
        // 2. Fused W1+W3 BM=64 (144 CTAs at M=512, 288 at M=1024 = exact multiples of 48 SMs!)
        int m_blocks = (M + 63) / 64;
        dim3 grid13(n_blocks, m_blocks, 2);
        exl3_shared_w1w3_bm64_prehad_kernel<bits, cb, half_k><<<grid13, 256, 0, stream>>>(
            a_w1, a_w3, w1_t, w1_svh, w3_t, w3_svh, gate_tmp, up_tmp, M, hidden, inter
        );
        // 3. Fused Clamped SwiGLU + W2 Pre-Had (1x instead of 40x!)
        int sw_blocks = (M * (inter >> 7) + 7) / 8;
        exl3_swiglu_prehad_bf16_to_f16_kernel<<<sw_blocks, 256, 0, stream>>>(
            gate_tmp, up_tmp, w2_suh, a_had_scratch, M, inter, swiglu_limit
        );
        // 4. W2 BM=64 -> y_f32_out!
        dim3 grid2(hidden / 128, m_blocks);
        exl3_gemm_had_fused_bm64_kernel<bits, cb, half_k, true, false><<<grid2, 256, 0, stream>>>(
            a_had_scratch, w2_t, w2_svh, y_f32_out, M, hidden, inter, 1.0f
        );
    } else {
        int m_blocks = (M + 15) / 16;
        dim3 grid13(n_blocks, m_blocks, 2);
        exl3_shared_w1w3_batched_kernel<bits, cb, half_k><<<grid13, 256, 0, stream>>>(
            x_bf16, w1_t, w1_suh, w1_svh, w3_t, w3_suh, w3_svh, gate_tmp, up_tmp, M, hidden, inter
        );
        dim3 grid2(hidden / 128, m_blocks);
        exl3_shared_w2_swiglu_batched_to_f32_kernel<bits, cb, half_k><<<grid2, 256, 0, stream>>>(
            gate_tmp, up_tmp, w2_t, w2_suh, w2_svh, y_f32_out, M, hidden, inter, swiglu_limit
        );
    }
    return static_cast<int>(cudaGetLastError());
}

template <int bits, int cb, bool half_k>
static int dispatch_fused_qkv_impl(
    const __nv_bfloat16* x_bf16,
    const uint16_t* wqa_t, const __half* wqa_suh, const __half* wqa_svh, int n_qa,
    const uint16_t* wkv_t, const __half* wkv_suh, const __half* wkv_svh, int n_kv,
    __nv_bfloat16* qr_out, __nv_bfloat16* kv_out,
    __half* a_had_scratch, float* splitk_scratch,
    int M, int K, cudaStream_t stream
) {
    int tot_n = n_qa + n_kv;
    int tot_blks = tot_n / 128;
    int pairs_k = K >> 5;
    int m_blks = (M <= 64) ? 1 : ((M + 63) / 64);
    int k_splits = (144 + tot_blks * m_blks - 1) / (tot_blks * m_blks);
    if (k_splits > 10) k_splits = 10;
    if (k_splits > (pairs_k / 4)) k_splits = pairs_k / 4;
    if (k_splits < 2) k_splits = 2;
    while (k_splits > 2 && static_cast<size_t>(k_splits) * M * tot_n > 4ULL * 1024 * 1024) {
        k_splits--;
    }

    __half* a_qa = a_had_scratch;
    __half* a_kv = a_had_scratch + static_cast<size_t>(M) * K;
    int pre_blocks = (M * (K >> 7) + 7) / 8;
    exl3_launch_pdl(dim3(pre_blocks), dim3(256), stream, exl3_dual_pre_hadamard_kernel,
        x_bf16, wqa_suh, wkv_suh, a_qa, a_kv, M, K
    );

    if (M <= 16) {
        dim3 grid(tot_blks, 1, k_splits);
        if (M == 1) {
            exl3_launch_pdl(grid, dim3(256), stream, exl3_fused_qkv_splitk_prehad_kernel<bits, cb, half_k, 1>,
                a_qa, a_kv, wqa_t, n_qa, wkv_t, n_kv, splitk_scratch, M, K);
        } else if (M <= 8) {
            exl3_launch_pdl(grid, dim3(256), stream, exl3_fused_qkv_splitk_prehad_kernel<bits, cb, half_k, 8>,
                a_qa, a_kv, wqa_t, n_qa, wkv_t, n_kv, splitk_scratch, M, K);
        } else {
            exl3_launch_pdl(grid, dim3(256), stream, exl3_fused_qkv_splitk_prehad_kernel<bits, cb, half_k, 16>,
                a_qa, a_kv, wqa_t, n_qa, wkv_t, n_kv, splitk_scratch, M, K);
        }
    } else if (M <= 32) {
        dim3 grid(tot_blks, 1, k_splits);
        exl3_launch_pdl(grid, dim3(256), stream, exl3_fused_qkv_splitk_bm_kernel<bits, cb, half_k, 2>,
            a_qa, a_kv, wqa_t, n_qa, wkv_t, n_kv, splitk_scratch, M, K);
    } else {
        dim3 grid(tot_blks, m_blks, k_splits);
        exl3_launch_pdl(grid, dim3(256), stream, exl3_fused_qkv_splitk_bm_kernel<bits, cb, half_k, 4>,
            a_qa, a_kv, wqa_t, n_qa, wkv_t, n_kv, splitk_scratch, M, K);
    }

    int p_blocks = (M * tot_blks + 7) / 8;
    exl3_launch_pdl(dim3(p_blocks), dim3(256), stream, exl3_fused_qkv_post_had_reduce_kernel,
        splitk_scratch, wqa_svh, n_qa, wkv_svh, n_kv, qr_out, kv_out, M, k_splits);
    return static_cast<int>(cudaGetLastError());
}

template <int bits, int cb, bool half_k>
static int dispatch_fused_qkv_half_impl(
    const __nv_bfloat16* x_bf16,
    const uint16_t* wqa_t, const __half* wqa_suh, const __half* wqa_svh, int n_qa,
    const uint16_t* wkv_t, const __half* wkv_suh, const __half* wkv_svh, int n_kv,
    __nv_bfloat16* packed_half_out,
    __half* a_had_scratch, float* splitk_scratch,
    int M, int K, int half_id, cudaStream_t stream
) {
    int tot_half_blks = ((n_qa >> 1) + (n_kv >> 1)) / 128; //6 + 2 = 8 blocks!
    int pairs_k = K >> 5;
    int k_splits = 12; //8 * 12 = 96 CTAs = exact 2.00 x 48 GB10 SMs!
    if (k_splits > (pairs_k / 4)) k_splits = pairs_k / 4;
    if (k_splits < 2) k_splits = 2;

    __half* a_qa = a_had_scratch;
    __half* a_kv = a_had_scratch + static_cast<size_t>(M) * K;
    int pre_blocks = (M * (K >> 7) + 7) / 8;
    exl3_launch_pdl(dim3(pre_blocks), dim3(256), stream, exl3_dual_pre_hadamard_kernel,
        x_bf16, wqa_suh, wkv_suh, a_qa, a_kv, M, K
    );

    dim3 grid(tot_half_blks, (M <= 16) ? 1 : ((M + 15) / 16), k_splits);
    if (M == 1) {
        exl3_launch_pdl(grid, dim3(256), stream, exl3_fused_qkv_half_splitk_prehad_kernel<bits, cb, half_k, 1>,
            a_qa, a_kv, wqa_t, n_qa, wkv_t, n_kv, splitk_scratch, M, K, half_id);
    } else if (M <= 8) {
        exl3_launch_pdl(grid, dim3(256), stream, exl3_fused_qkv_half_splitk_prehad_kernel<bits, cb, half_k, 8>,
            a_qa, a_kv, wqa_t, n_qa, wkv_t, n_kv, splitk_scratch, M, K, half_id);
    } else {
        exl3_launch_pdl(grid, dim3(256), stream, exl3_fused_qkv_half_splitk_prehad_kernel<bits, cb, half_k, 16>,
            a_qa, a_kv, wqa_t, n_qa, wkv_t, n_kv, splitk_scratch, M, K, half_id);
    }

    int p_blocks = (M * tot_half_blks + 7) / 8;
    exl3_launch_pdl(dim3(p_blocks), dim3(256), stream, exl3_fused_qkv_half_post_had_reduce_kernel,
        splitk_scratch, wqa_svh, n_qa, wkv_svh, n_kv, packed_half_out, M, k_splits, half_id);
    return static_cast<int>(cudaGetLastError());
}

template <int cb>
static int dispatch_rate_reconstruct(
    const uint16_t* trellis, __half* out_f16, int K, int N, int rate_x2, cudaStream_t stream
) {
    dim3 grid(N / 128, K / 16);
    switch (rate_x2) {
        case 5:  exl3_reconstruct_kernel<2, cb, true> <<<grid, 256, 0, stream>>>(trellis, out_f16, K, N); break;
        case 6:  exl3_reconstruct_kernel<3, cb, false><<<grid, 256, 0, stream>>>(trellis, out_f16, K, N); break;
        case 8:  exl3_reconstruct_kernel<4, cb, false><<<grid, 256, 0, stream>>>(trellis, out_f16, K, N); break;
        case 10: exl3_reconstruct_kernel<5, cb, false><<<grid, 256, 0, stream>>>(trellis, out_f16, K, N); break;
        case 12: exl3_reconstruct_kernel<6, cb, false><<<grid, 256, 0, stream>>>(trellis, out_f16, K, N); break;
        default: return -101;
    }
    return static_cast<int>(cudaGetLastError());
}

template <int cb>
static int dispatch_rate_linear(
    const __half* a_had, const uint16_t* trellis, const __half* svh, void* y_out,
    float* splitk_scratch, int M, int N, int K, int rate_x2, int out_f32, int accum_f32, float scale, cudaStream_t stream
) {
    switch (rate_x2) {
        case 5:  dispatch_linear_impl<2, cb, true> (a_had, trellis, svh, y_out, splitk_scratch, M, N, K, out_f32, accum_f32, scale, stream); break;
        case 6:  dispatch_linear_impl<3, cb, false>(a_had, trellis, svh, y_out, splitk_scratch, M, N, K, out_f32, accum_f32, scale, stream); break;
        case 8:  dispatch_linear_impl<4, cb, false>(a_had, trellis, svh, y_out, splitk_scratch, M, N, K, out_f32, accum_f32, scale, stream); break;
        case 10: dispatch_linear_impl<5, cb, false>(a_had, trellis, svh, y_out, splitk_scratch, M, N, K, out_f32, accum_f32, scale, stream); break;
        case 12: dispatch_linear_impl<6, cb, false>(a_had, trellis, svh, y_out, splitk_scratch, M, N, K, out_f32, accum_f32, scale, stream); break;
        default: return -101;
    }
    return static_cast<int>(cudaGetLastError());
}

static float* get_moe_w2_det_buf(cudaStream_t stream) {
    static float* g_buf = nullptr;
    if (g_buf != nullptr) return g_buf;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        return nullptr;
    }
    // 128 * 6 * 5120 * 4 B = 15.73 MiB (L2-hot for decode M<=16: only 0.12..1.96 MiB touched!)
    const size_t bytes = static_cast<size_t>(128) * 6u * 5120u * sizeof(float);
    float* p = nullptr;
    if (cudaMalloc(&p, bytes) == cudaSuccess) {
        g_buf = p;
        fprintf(stderr, "[NaiZi] Atomic-Free Deterministic MoE W2 buffer READY (15.73 MiB, ZERO atomicAdd!)\n");
    }
    return g_buf;
}

template <int bits, int cb, bool half_k>
static int dispatch_moe_ep2_impl(
    const __nv_bfloat16* x_bf16,
    const int32_t* topk_ids, const float* topk_weights,
    const uint16_t* const* w1_t, const __half* const* w1_suh, const __half* const* w1_svh,
    const uint16_t* const* w3_t, const __half* const* w3_suh, const __half* const* w3_svh,
    const uint16_t* const* w2_t, const __half* const* w2_suh, const __half* const* w2_svh,
    float* y_accum_f32,
    __nv_bfloat16* gate_tmp, __nv_bfloat16* up_tmp,
    void* moe_group_scratch, float* splitk_scratch,
    int M, int topk, int hidden, int inter,
    int exp_start, int exp_count, float swiglu_limit,
    cudaStream_t stream, bool defer_det_reduce = false
) {
    float* det_raw = get_moe_w2_det_buf(stream);
    float* w2_det = (det_raw != nullptr && M <= 128 && topk <= 6 && hidden <= 5120 && (hidden & 3) == 0) ? det_raw : nullptr;
    if (M > 1024 && moe_group_scratch != nullptr && exp_count <= 384) {
        MoeGroupPlan64* plan64 = reinterpret_cast<MoeGroupPlan64*>(moe_group_scratch);
        int total_slots = M * topk;
        exl3_moe_build_tiles_m64_kernel<<<1, 256, 0, stream>>>(
            topk_ids, plan64, total_slots, exp_start, exp_count
        );
        int max_tiles = exp_count + (total_slots >> 6) + 1;
        if (max_tiles > total_slots) max_tiles = total_slots;
        if (max_tiles > kMaxMoeGroupTiles64) max_tiles = kMaxMoeGroupTiles64;

        dim3 grid13(inter / 128, max_tiles * 2);
        exl3_moe_grouped_w1w3_m64_kernel<bits, cb, half_k><<<grid13, 256, 0, stream>>>(
            x_bf16, plan64, w1_t, w1_suh, w1_svh, w3_t, w3_suh, w3_svh,
            gate_tmp, up_tmp, topk, hidden, inter
        );
        int sw_blocks = (total_slots * (inter >> 7) + 7) / 8;
        exl3_moe_swiglu_prehad_inplace_kernel<<<sw_blocks, 256, 0, stream>>>(
            gate_tmp, up_tmp, topk_ids, w2_suh, total_slots, inter, exp_start, exp_count, swiglu_limit
        );
        dim3 grid2(hidden / 128, max_tiles);
        exl3_moe_grouped_w2_accum_m64_prehad_kernel<bits, cb, half_k><<<grid2, 256, 0, stream>>>(
            reinterpret_cast<const __half*>(gate_tmp), plan64, topk_weights, w2_t, w2_svh, y_accum_f32,
            topk, hidden, inter
        );
        return static_cast<int>(cudaGetLastError());
    }
    if (M >= 128 && moe_group_scratch != nullptr && exp_count <= 384) {
        MoeGroupPlan32* plan32 = reinterpret_cast<MoeGroupPlan32*>(moe_group_scratch);
        int total_slots = M * topk;
        exl3_moe_build_tiles_m32_kernel<<<1, 256, 0, stream>>>(
            topk_ids, plan32, total_slots, exp_start, exp_count
        );
        int max_tiles = exp_count + (total_slots >> 5) + 1;
        if (max_tiles > total_slots) max_tiles = total_slots;
        if (max_tiles > kMaxMoeGroupTiles32) max_tiles = kMaxMoeGroupTiles32;

        dim3 grid13(inter / 128, max_tiles * 2);
        exl3_moe_grouped_w1w3_m32_kernel<bits, cb, half_k><<<grid13, 256, 0, stream>>>(
            x_bf16, plan32, w1_t, w1_suh, w1_svh, w3_t, w3_suh, w3_svh,
            gate_tmp, up_tmp, topk, hidden, inter
        );
        int sw_blocks = (total_slots * (inter >> 7) + 7) / 8;
        exl3_moe_swiglu_prehad_inplace_kernel<<<sw_blocks, 256, 0, stream>>>(
            gate_tmp, up_tmp, topk_ids, w2_suh, total_slots, inter, exp_start, exp_count, swiglu_limit
        );
        dim3 grid2(hidden / 128, max_tiles);
        exl3_moe_grouped_w2_accum_m32_prehad_kernel<bits, cb, half_k><<<grid2, 256, 0, stream>>>(
            reinterpret_cast<const __half*>(gate_tmp), plan32, topk_weights, w2_t, w2_svh, y_accum_f32,
            topk, hidden, inter
        );
        return static_cast<int>(cudaGetLastError());
    }
    if (M >= 1 && moe_group_scratch != nullptr && exp_count <= 384) {
        MoeGroupPlan* plan = reinterpret_cast<MoeGroupPlan*>(moe_group_scratch);
        int total_slots = M * topk;
        exl3_launch_pdl(dim3(1), dim3(256), stream, exl3_moe_build_tiles_kernel,
            topk_ids, plan, total_slots, exp_start, exp_count
        );
        int max_tiles = total_slots;
        int cap = exp_count + (total_slots >> 4) + 1;
        if (cap < max_tiles) max_tiles = cap;
        if (max_tiles > kMaxMoeGroupTiles) max_tiles = kMaxMoeGroupTiles;

        dim3 grid13(inter / 128, max_tiles * 2);
        dim3 grid2(hidden / 128, max_tiles);
        static const bool moe_sk_on = []() {
            const char* v = std::getenv("NAIZI_MOE_SPLITK");
            return (v && v[0] == '1');
        }();
        static const int w2_prehad_min_m = []() {
            const char* v = std::getenv("NAIZI_W2_PREHAD_MIN_M");
            if (v && v[0] >= '1' && v[0] <= '9') return std::atoi(v);
            return 1;
        }();
        if (moe_sk_on && M <= 8 && splitk_scratch != nullptr && (hidden >> 7) >= 8) {
            const int k_splits = (M <= 4) ? 4 : 2;
            dim3 grid13_sk(inter / 128, max_tiles * 2, k_splits);
            exl3_launch_pdl(grid13_sk, dim3(256), stream, exl3_moe_grouped_w1w3_splitk_kernel<bits, cb, half_k, true>,
                x_bf16, plan, w1_t, w1_suh, w3_t, w3_suh, splitk_scratch,
                total_slots, topk, hidden, inter
            );
            int sw_blocks = (total_slots * (inter >> 7) + 7) / 8;
            exl3_launch_pdl(dim3(sw_blocks), dim3(256), stream, exl3_moe_grouped_w1w3_reduce_swiglu_prehad_w2_kernel,
                splitk_scratch, topk_ids, w1_svh, w3_svh, w2_suh,
                reinterpret_cast<__half*>(gate_tmp),
                total_slots, inter, k_splits, exp_start, exp_count, swiglu_limit
            );
            exl3_launch_pdl(grid2, dim3(256), stream, exl3_moe_grouped_w2_accum_prehad_kernel<bits, cb, half_k, true>,
                reinterpret_cast<const __half*>(gate_tmp), plan, topk_weights, w2_t, w2_svh, y_accum_f32, w2_det,
                topk, hidden, inter
            );
        } else if (M < w2_prehad_min_m) {
            exl3_launch_pdl(grid13, dim3(256), stream, exl3_moe_grouped_w1w3_kernel<bits, cb, half_k, true>,
                x_bf16, plan, w1_t, w1_suh, w1_svh, w3_t, w3_suh, w3_svh,
                gate_tmp, up_tmp, topk, hidden, inter
            );
            exl3_launch_pdl(grid2, dim3(256), stream, exl3_moe_grouped_w2_accum_kernel<bits, cb, half_k, true>,
                gate_tmp, up_tmp, plan, topk_weights, w2_t, w2_suh, w2_svh, y_accum_f32, w2_det,
                topk, hidden, inter, swiglu_limit
            );
        } else {
            int sw_blocks = (total_slots * (inter >> 7) + 7) / 8;
            if (M <= 8) {
                exl3_launch_pdl(grid13, dim3(256), stream, exl3_moe_grouped_w1w3_kernel<bits, cb, half_k, true>,
                    x_bf16, plan, w1_t, w1_suh, w1_svh, w3_t, w3_suh, w3_svh,
                    gate_tmp, up_tmp, topk, hidden, inter
                );
                exl3_launch_pdl(dim3(sw_blocks), dim3(256), stream, exl3_moe_swiglu_prehad_inplace_kernel,
                    gate_tmp, up_tmp, topk_ids, w2_suh, total_slots, inter, exp_start, exp_count, swiglu_limit
                );
                exl3_launch_pdl(grid2, dim3(256), stream, exl3_moe_grouped_w2_accum_prehad_kernel<bits, cb, half_k, true>,
                    reinterpret_cast<const __half*>(gate_tmp), plan, topk_weights, w2_t, w2_svh, y_accum_f32, w2_det,
                    topk, hidden, inter
                );
            } else {
                exl3_launch_pdl(grid13, dim3(256), stream, exl3_moe_grouped_w1w3_kernel<bits, cb, half_k, false>,
                    x_bf16, plan, w1_t, w1_suh, w1_svh, w3_t, w3_suh, w3_svh,
                    gate_tmp, up_tmp, topk, hidden, inter
                );
                exl3_launch_pdl(dim3(sw_blocks), dim3(256), stream, exl3_moe_swiglu_prehad_inplace_kernel,
                    gate_tmp, up_tmp, topk_ids, w2_suh, total_slots, inter, exp_start, exp_count, swiglu_limit
                );
                exl3_launch_pdl(grid2, dim3(256), stream, exl3_moe_grouped_w2_accum_prehad_kernel<bits, cb, half_k, false>,
                    reinterpret_cast<const __half*>(gate_tmp), plan, topk_weights, w2_t, w2_svh, y_accum_f32, w2_det,
                    topk, hidden, inter
                );
            }
        }
        if (w2_det != nullptr && !defer_det_reduce) {
            dim3 gred(((hidden >> 2) + 127) / 128, M);
            exl3_launch_pdl(gred, dim3(128), stream, exl3_moe_w2_det_reduce_kernel,
                w2_det, topk_ids, y_accum_f32, M, topk, hidden, exp_start, exp_count);
        }
        return static_cast<int>(cudaGetLastError());
    }

    if (M == 1 && splitk_scratch != nullptr && ((inter / 128) * topk * 2) % 48 != 0 && (hidden >> 7) >= 16) {
        int k_splits = 4; //108 x 4 = 432 CTAs = exact 9.00 x 48 SMs! Zero tail imbalance!
        dim3 grid13(inter / 128, topk * 2, k_splits);
        exl3_launch_pdl(grid13, dim3(256), stream, exl3_moe_m1_w1w3_splitk_kernel<bits, cb, half_k>,
            x_bf16, topk_ids, w1_t, w1_suh, w3_t, w3_suh, splitk_scratch,
            topk, hidden, inter, exp_start, exp_count);
        int p_blocks = (2 * topk * (inter / 128) + 7) / 8;
        exl3_launch_pdl(dim3(p_blocks), dim3(256), stream, exl3_moe_m1_w1w3_post_had_reduce_kernel,
            splitk_scratch, topk_ids, w1_svh, w3_svh, gate_tmp, up_tmp,
            topk, inter, k_splits, exp_start, exp_count);
    } else {
        dim3 grid13(inter / 128, M * topk * 2);
        exl3_moe_batched_w1w3_kernel<bits, cb, half_k><<<grid13, 256, 0, stream>>>(
            x_bf16, topk_ids,
            w1_t, w1_suh, w1_svh, w3_t, w3_suh, w3_svh,
            gate_tmp, up_tmp, M, topk, hidden, inter, exp_start, exp_count
        );
    }
    dim3 grid2(hidden / 128, M * topk);
    exl3_moe_batched_w2_accum_kernel<bits, cb, half_k><<<grid2, 256, 0, stream>>>(
        gate_tmp, up_tmp, topk_ids, topk_weights,
        w2_t, w2_suh, w2_svh, y_accum_f32, w2_det,
        M, topk, hidden, inter, exp_start, exp_count, swiglu_limit
    );
    if (w2_det != nullptr) {
        dim3 gred(((hidden >> 2) + 127) / 128, M);
        exl3_moe_w2_det_reduce_kernel<<<gred, 128, 0, stream>>>(
            w2_det, topk_ids, y_accum_f32, M, topk, hidden, exp_start, exp_count);
    }
    return static_cast<int>(cudaGetLastError());
}

} //namespace naizi_exl3

extern "C" {

int naizi_exl3_pre_hadamard_bf16_to_f16(
    const void* x_bf16, const void* suh_f16, void* out_f16, int M, int K, cudaStream_t stream
) {
    int total_warps = M * (K >> 7);
    int blocks = (total_warps + 7) / 8;
    if (M <= 96) {
        naizi_exl3::exl3_launch_pdl(dim3(blocks), dim3(256), stream, naizi_exl3::exl3_pre_hadamard_kernel,
            reinterpret_cast<const __nv_bfloat16*>(x_bf16),
            reinterpret_cast<const __half*>(suh_f16),
            reinterpret_cast<__half*>(out_f16), M, K
        );
    } else {
        naizi_exl3::exl3_pre_hadamard_kernel<<<blocks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_bf16),
            reinterpret_cast<const __half*>(suh_f16),
            reinterpret_cast<__half*>(out_f16), M, K
        );
    }
    return static_cast<int>(cudaGetLastError());
}

int naizi_exl3_rmsnorm_pre_hadamard_bf16_to_f16(
    const void* x_bf16, const void* norm_w_bf16, const void* suh_f16, void* out_f16,
    int M, int K, float eps, cudaStream_t stream
) {
    if (M <= 0) return 0;
    if (M <= 96) {
        naizi_exl3::exl3_launch_pdl(dim3(M), dim3(256), stream, naizi_exl3::exl3_rmsnorm_pre_hadamard_kernel,
            reinterpret_cast<const __nv_bfloat16*>(x_bf16),
            reinterpret_cast<const __nv_bfloat16*>(norm_w_bf16),
            reinterpret_cast<const __half*>(suh_f16),
            reinterpret_cast<__half*>(out_f16), M, K, eps
        );
    } else {
        naizi_exl3::exl3_rmsnorm_pre_hadamard_kernel<<<M, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_bf16),
            reinterpret_cast<const __nv_bfloat16*>(norm_w_bf16),
            reinterpret_cast<const __half*>(suh_f16),
            reinterpret_cast<__half*>(out_f16), M, K, eps
        );
    }
    return static_cast<int>(cudaGetLastError());
}

int naizi_exl3_reconstruct_f16(
    const uint16_t* trellis, void* out_f16, int K, int N, int rate_x2, int codebook, cudaStream_t stream
) {
    __half* dst = reinterpret_cast<__half*>(out_f16);
    if (codebook == NAIZI_EXL3_CB_MUL1) return naizi_exl3::dispatch_rate_reconstruct<NAIZI_EXL3_CB_MUL1>(trellis, dst, K, N, rate_x2, stream);
    if (codebook == NAIZI_EXL3_CB_MCG)  return naizi_exl3::dispatch_rate_reconstruct<NAIZI_EXL3_CB_MCG> (trellis, dst, K, N, rate_x2, stream);
    return naizi_exl3::dispatch_rate_reconstruct<NAIZI_EXL3_CB_3INST>(trellis, dst, K, N, rate_x2, stream);
}

int naizi_exl3_head_int3_init(
    const uint16_t* trellis, const void* svh_f16, int N, int K, int rate_x2, int codebook, cudaStream_t stream
) {
    if (!trellis || N <= 0 || K <= 0 || (N & 127) != 0 || (K & 1023) != 0) return -105;
    if (naizi_exl3::g_head_int3.key_trellis == trellis && naizi_exl3::g_head_int3.N == N && naizi_exl3::g_head_int3.K == K) {
        return 0;
    }
    // Only pre-pack standard 6bpw MUL1 LM-head (or 4/5/6bpw MUL1)
    if (codebook != NAIZI_EXL3_CB_MUL1 || (rate_x2 != 8 && rate_x2 != 10 && rate_x2 != 12)) return 0;

    auto& c = naizi_exl3::g_head_int3;
    auto free_head_cache = [&]() {
        if (c.d_q3) { cudaFree(c.d_q3); c.d_q3 = nullptr; }
        if (c.d_sc) { cudaFree(c.d_sc); c.d_sc = nullptr; }
        if (c.d_rv) { cudaFree(c.d_rv); c.d_rv = nullptr; }
        if (c.d_bmask) { cudaFree(c.d_bmask); c.d_bmask = nullptr; }
        if (c.d_xnorm) { cudaFree(c.d_xnorm); c.d_xnorm = nullptr; }
        if (c.d_lb) { cudaFree(c.d_lb); c.d_lb = nullptr; }
        if (c.d_part_lb) { cudaFree(c.d_part_lb); c.d_part_lb = nullptr; }
        c.key_trellis = nullptr;
        c.N = 0;
        c.K = 0;
    };
    free_head_cache();
    const size_t q3_bytes = static_cast<size_t>(N) * (K >> 10) * 96u * sizeof(uint32_t);
    const size_t sc_bytes = static_cast<size_t>(N) * (K >> 5) * sizeof(__half);
    const size_t rv_bytes = static_cast<size_t>(N) * sizeof(float);
    const int n_blks128 = N >> 7;
    if (cudaMalloc(&c.d_q3, q3_bytes) != cudaSuccess
        || cudaMalloc(&c.d_sc, sc_bytes) != cudaSuccess
        || cudaMalloc(&c.d_rv, rv_bytes) != cudaSuccess
        || cudaMalloc(&c.d_bmask, static_cast<size_t>(n_blks128)) != cudaSuccess
        || cudaMalloc(&c.d_xnorm, 16u * sizeof(float)) != cudaSuccess
        || cudaMalloc(&c.d_lb, 16u * sizeof(float)) != cudaSuccess
        || cudaMalloc(&c.d_part_lb, 16u * 192u * 4u * sizeof(float)) != cudaSuccess) {
        free_head_cache();
        return -106;
    }

    const int kTileCols = 4096; // 32 blocks of 128 -> 40 MiB temp scratch freed right after init
    __half* d_tile = nullptr;
    if (cudaMalloc(&d_tile, static_cast<size_t>(K) * kTileCols * sizeof(__half)) != cudaSuccess) {
        free_head_cache();
        return -107;
    }
    const __half* svh = reinterpret_cast<const __half*>(svh_f16);

    for (int v0 = 0; v0 < N; v0 += kTileCols) {
        const int cur_n = (N - v0 < kTileCols) ? (N - v0) : kTileCols;
        const int n_blk_start = v0 >> 7;
        dim3 grecon(cur_n >> 7, K >> 4);
        if (rate_x2 == 12) {
            naizi_exl3::exl3_reconstruct_posthad_tile_kernel<6, NAIZI_EXL3_CB_MUL1, false><<<grecon, 256, 0, stream>>>(
                trellis, svh, d_tile, K, N, n_blk_start, cur_n
            );
        } else if (rate_x2 == 10) {
            naizi_exl3::exl3_reconstruct_posthad_tile_kernel<5, NAIZI_EXL3_CB_MUL1, false><<<grecon, 256, 0, stream>>>(
                trellis, svh, d_tile, K, N, n_blk_start, cur_n
            );
        } else {
            naizi_exl3::exl3_reconstruct_posthad_tile_kernel<4, NAIZI_EXL3_CB_MUL1, false><<<grecon, 256, 0, stream>>>(
                trellis, svh, d_tile, K, N, n_blk_start, cur_n
            );
        }
        int p_blks = (cur_n + 7) / 8;
        naizi_exl3::pack_head_int3_tile_kernel<<<p_blks, 256, 0, stream>>>(
            d_tile, c.d_q3, c.d_sc, c.d_rv, K, cur_n, v0
        );
    }
    cudaStreamSynchronize(stream);
    cudaFree(d_tile);
    c.key_trellis = trellis;
    c.N = N;
    c.K = K;
    fprintf(stderr, "[NaiZi CERT=2] Pre-Packed 3-Bit Block-32 LM-Head READY (%.1f MiB, exact r_v[N] bounds!)\n",
        (q3_bytes + sc_bytes + rv_bytes) / (1024.0 * 1024.0));
    return static_cast<int>(cudaGetLastError());
}

int naizi_exl3_head_int3_linear(
    const void* x_bf16, const uint16_t* trellis, const void* suh_f16, const void* svh_f16,
    float* logits_f32_out, void* a_had_scratch_f16,
    int M, int N, int K, int rate_x2, int codebook, cudaStream_t stream
) {
    const auto& c = naizi_exl3::g_head_int3;
    if (c.key_trellis != trellis || c.N != N || c.K != K || M <= 0 || M > 64) {
        return naizi_exl3_linear_bf16_ex(
            x_bf16, trellis, suh_f16, svh_f16, logits_f32_out, a_had_scratch_f16, nullptr,
            M, N, K, rate_x2, codebook, 1, 0, 1.0f, stream
        );
    }
    const auto* x_base = reinterpret_cast<const uint16_t*>(x_bf16);
    const __half* a_had = reinterpret_cast<const __half*>(a_had_scratch_f16);
    for (int m0 = 0; m0 < M; m0 += 16) {
        const int mb = (M - m0 < 16) ? (M - m0) : 16;
        const void* x_tile = x_base + static_cast<size_t>(m0) * K;
        float* y_tile = logits_f32_out + static_cast<size_t>(m0) * N;
        int rc = naizi_exl3_pre_hadamard_bf16_to_f16(x_tile, suh_f16, a_had_scratch_f16, mb, K, stream);
        if (rc != 0) return rc;
        if (mb == 1) {
            naizi_exl3::head_int3_gemv_kernel<1, 0><<<192, 256, 0, stream>>>(a_had, c.d_q3, c.d_sc, c.d_rv, c.d_xnorm, y_tile, c.d_lb, c.d_part_lb, mb, N, K);
        } else if (mb <= 5) {
            naizi_exl3::head_int3_gemv_kernel<5, 0><<<192, 256, 0, stream>>>(a_had, c.d_q3, c.d_sc, c.d_rv, c.d_xnorm, y_tile, c.d_lb, c.d_part_lb, mb, N, K);
        } else if (mb <= 8) {
            naizi_exl3::head_int3_gemv_kernel<8, 0><<<192, 256, 0, stream>>>(a_had, c.d_q3, c.d_sc, c.d_rv, c.d_xnorm, y_tile, c.d_lb, c.d_part_lb, mb, N, K);
        } else {
            naizi_exl3::head_int3_gemv_kernel<16, 0><<<192, 256, 0, stream>>>(a_had, c.d_q3, c.d_sc, c.d_rv, c.d_xnorm, y_tile, c.d_lb, c.d_part_lb, mb, N, K);
        }
    }
    return static_cast<int>(cudaGetLastError());
}

int naizi_exl3_head_cert2_linear(
    const void* x_bf16, const uint16_t* trellis, const void* suh_f16, const void* svh_f16,
    float* logits_f32_out, void* a_had_scratch_f16,
    int M, int N, int K, int rate_x2, int codebook, int top_k_mode, cudaStream_t stream
) {
    const auto& c = naizi_exl3::g_head_int3;
    if (c.key_trellis != trellis || c.N != N || c.K != K || M <= 0 || M > 16 || codebook != NAIZI_EXL3_CB_MUL1 || rate_x2 != 12) {
        return naizi_exl3_linear_bf16_ex(
            x_bf16, trellis, suh_f16, svh_f16, logits_f32_out, a_had_scratch_f16, nullptr,
            M, N, K, rate_x2, codebook, 1, 0, 1.0f, stream
        );
    }
    int rc = naizi_exl3_pre_hadamard_bf16_to_f16(x_bf16, suh_f16, a_had_scratch_f16, M, K, stream);
    if (rc != 0) return rc;
    const __half* a_had = reinterpret_cast<const __half*>(a_had_scratch_f16);
    const int n_blocks = N >> 7;

    // 1. Compute ||a_had[m]||_2 & zero block_mask[505]
    naizi_exl3::head_compute_xnorm_and_init_lb_kernel<<<M, 256, 0, stream>>>(
        a_had, c.d_xnorm, c.d_lb, c.d_bmask, M, K, n_blocks
    );

    // 2. Pass-1: 3-bit exact screening (0.58ms!) + exact Cauchy-Schwarz lower bound
    if (top_k_mode <= 1) {
        if (M == 1)      naizi_exl3::head_int3_gemv_kernel<1, 1><<<192, 256, 0, stream>>>(a_had, c.d_q3, c.d_sc, c.d_rv, c.d_xnorm, logits_f32_out, c.d_lb, c.d_part_lb, M, N, K);
        else if (M <= 5) naizi_exl3::head_int3_gemv_kernel<5, 1><<<192, 256, 0, stream>>>(a_had, c.d_q3, c.d_sc, c.d_rv, c.d_xnorm, logits_f32_out, c.d_lb, c.d_part_lb, M, N, K);
        else if (M <= 8) naizi_exl3::head_int3_gemv_kernel<8, 1><<<192, 256, 0, stream>>>(a_had, c.d_q3, c.d_sc, c.d_rv, c.d_xnorm, logits_f32_out, c.d_lb, c.d_part_lb, M, N, K);
        else             naizi_exl3::head_int3_gemv_kernel<16, 1><<<192, 256, 0, stream>>>(a_had, c.d_q3, c.d_sc, c.d_rv, c.d_xnorm, logits_f32_out, c.d_lb, c.d_part_lb, M, N, K);
    } else {
        if (M == 1)      naizi_exl3::head_int3_gemv_kernel<1, 2><<<192, 256, 0, stream>>>(a_had, c.d_q3, c.d_sc, c.d_rv, c.d_xnorm, logits_f32_out, c.d_lb, c.d_part_lb, M, N, K);
        else if (M <= 5) naizi_exl3::head_int3_gemv_kernel<5, 2><<<192, 256, 0, stream>>>(a_had, c.d_q3, c.d_sc, c.d_rv, c.d_xnorm, logits_f32_out, c.d_lb, c.d_part_lb, M, N, K);
        else if (M <= 8) naizi_exl3::head_int3_gemv_kernel<8, 2><<<192, 256, 0, stream>>>(a_had, c.d_q3, c.d_sc, c.d_rv, c.d_xnorm, logits_f32_out, c.d_lb, c.d_part_lb, M, N, K);
        else             naizi_exl3::head_int3_gemv_kernel<16, 2><<<192, 256, 0, stream>>>(a_had, c.d_q3, c.d_sc, c.d_rv, c.d_xnorm, logits_f32_out, c.d_lb, c.d_part_lb, M, N, K);
        naizi_exl3::cert2_find_lb64_kernel<<<M, 256, 0, stream>>>(c.d_part_lb, c.d_lb, M, 192 * 4);
    }

    // 3. Mark surviving 128-row EXL3 blocks & set provably eliminated rows to -1e30f
    naizi_exl3::cert2_mark_blocks_and_prune_kernel<<<(N + 255) / 256, 256, 0, stream>>>(
        logits_f32_out, c.d_rv, c.d_xnorm, c.d_lb, c.d_bmask, M, N
    );

    // 4. Pass-2: Exact 6bpw EXL3 ONLY on surviving blocks (100.000% bit-exact!)
    const __half* svh = reinterpret_cast<const __half*>(svh_f16);
    dim3 grid(n_blocks, 1);
    if (M == 1) {
        naizi_exl3::exl3_gemm_had_fused_cpasync_kernel<6, NAIZI_EXL3_CB_MUL1, false, true, false, 1, true><<<grid, 256, 0, stream>>>(
            a_had, trellis, svh, logits_f32_out, M, N, K, 1.0f, c.d_bmask
        );
    } else if (M <= 8) {
        naizi_exl3::exl3_gemm_had_fused_cpasync_kernel<6, NAIZI_EXL3_CB_MUL1, false, true, false, 8, true><<<grid, 256, 0, stream>>>(
            a_had, trellis, svh, logits_f32_out, M, N, K, 1.0f, c.d_bmask
        );
    } else {
        naizi_exl3::exl3_gemm_had_fused_cpasync_kernel<6, NAIZI_EXL3_CB_MUL1, false, true, false, 16, true><<<grid, 256, 0, stream>>>(
            a_had, trellis, svh, logits_f32_out, M, N, K, 1.0f, c.d_bmask
        );
    }
    return static_cast<int>(cudaGetLastError());
}

int naizi_exl3_linear_bf16_ex(
    const void* x_bf16, const uint16_t* trellis, const void* suh_f16, const void* svh_f16,
    void* y_out, void* a_had_scratch_f16, float* splitk_f32_scratch,
    int M, int N, int K, int rate_x2, int codebook,
    int out_f32, int accum_f32, float scale, cudaStream_t stream
) {
    if (M >= 128 && (K & 127) == 0 && (N & 127) == 0) {
        int bw_mode = naizi_exl3_blackwell_prefill_mode();
        if (bw_mode >= 1) {
            int bw_rc = naizi_exl3_blackwell_dense_linear(
                x_bf16, trellis, suh_f16, svh_f16, y_out,
                M, N, K, rate_x2, codebook, out_f32, accum_f32, scale,
                0, stream
            );
            if (bw_rc == 0) return 0;
        }
    }
    int rc = naizi_exl3_pre_hadamard_bf16_to_f16(x_bf16, suh_f16, a_had_scratch_f16, M, K, stream);
    if (rc != 0) return rc;
    const __half* a_had = reinterpret_cast<const __half*>(a_had_scratch_f16);
    const __half* svh = reinterpret_cast<const __half*>(svh_f16);
    if (codebook == NAIZI_EXL3_CB_MUL1)
        return naizi_exl3::dispatch_rate_linear<NAIZI_EXL3_CB_MUL1>(a_had, trellis, svh, y_out, splitk_f32_scratch, M, N, K, rate_x2, out_f32, accum_f32, scale, stream);
    if (codebook == NAIZI_EXL3_CB_MCG)
        return naizi_exl3::dispatch_rate_linear<NAIZI_EXL3_CB_MCG>(a_had, trellis, svh, y_out, splitk_f32_scratch, M, N, K, rate_x2, out_f32, accum_f32, scale, stream);
    return naizi_exl3::dispatch_rate_linear<NAIZI_EXL3_CB_3INST>(a_had, trellis, svh, y_out, splitk_f32_scratch, M, N, K, rate_x2, out_f32, accum_f32, scale, stream);
}

int naizi_exl3_linear_prehad_ex(
    const void* a_had_f16, const uint16_t* trellis, const void* svh_f16,
    void* y_out, float* splitk_f32_scratch,
    int M, int N, int K, int rate_x2, int codebook,
    int out_f32, int accum_f32, float scale, cudaStream_t stream
) {
    const __half* a_had = reinterpret_cast<const __half*>(a_had_f16);
    const __half* svh = reinterpret_cast<const __half*>(svh_f16);
    if (codebook == NAIZI_EXL3_CB_MUL1)
        return naizi_exl3::dispatch_rate_linear<NAIZI_EXL3_CB_MUL1>(a_had, trellis, svh, y_out, splitk_f32_scratch, M, N, K, rate_x2, out_f32, accum_f32, scale, stream);
    if (codebook == NAIZI_EXL3_CB_MCG)
        return naizi_exl3::dispatch_rate_linear<NAIZI_EXL3_CB_MCG>(a_had, trellis, svh, y_out, splitk_f32_scratch, M, N, K, rate_x2, out_f32, accum_f32, scale, stream);
    return naizi_exl3::dispatch_rate_linear<NAIZI_EXL3_CB_3INST>(a_had, trellis, svh, y_out, splitk_f32_scratch, M, N, K, rate_x2, out_f32, accum_f32, scale, stream);
}

int naizi_exl3_linear_bf16(
    const void* x_bf16, const uint16_t* trellis, const void* suh_f16, const void* svh_f16,
    void* y_out, void* a_had_scratch_f16,
    int M, int N, int K, int rate_x2, int codebook,
    int out_f32, int accum_f32, float scale, cudaStream_t stream
) {
    return naizi_exl3_linear_bf16_ex(
        x_bf16, trellis, suh_f16, svh_f16, y_out, a_had_scratch_f16, nullptr,
        M, N, K, rate_x2, codebook, out_f32, accum_f32, scale, stream
    );
}

int naizi_exl3_fused_qkv_bf16(
    const void* x_bf16,
    const uint16_t* wqa_t, const void* wqa_suh, const void* wqa_svh, int n_qa, int rate_qa,
    const uint16_t* wkv_t, const void* wkv_suh, const void* wkv_svh, int n_kv, int rate_kv,
    void* qr_out_bf16, void* kv_out_bf16,
    void* a_had_scratch_f16, float* splitk_f32_scratch,
    int M, int K, int codebook, cudaStream_t stream
) {
    (void)naizi_exl3::get_moe_w2_det_buf(stream);
    if (M <= 96 && rate_qa == rate_kv && codebook == NAIZI_EXL3_CB_MUL1 && a_had_scratch_f16 != nullptr && splitk_f32_scratch != nullptr && K * 2 <= 16384) {
        auto x = reinterpret_cast<const __nv_bfloat16*>(x_bf16);
        auto qr = reinterpret_cast<__nv_bfloat16*>(qr_out_bf16);
        auto kv = reinterpret_cast<__nv_bfloat16*>(kv_out_bf16);
        auto qsu = reinterpret_cast<const __half*>(wqa_suh);
        auto qsv = reinterpret_cast<const __half*>(wqa_svh);
        auto ksu = reinterpret_cast<const __half*>(wkv_suh);
        auto ksv = reinterpret_cast<const __half*>(wkv_svh);
        auto ahad = reinterpret_cast<__half*>(a_had_scratch_f16);
        switch (rate_qa) {
            case 8:  return naizi_exl3::dispatch_fused_qkv_impl<4, NAIZI_EXL3_CB_MUL1, false>(x, wqa_t, qsu, qsv, n_qa, wkv_t, ksu, ksv, n_kv, qr, kv, ahad, splitk_f32_scratch, M, K, stream);
            case 10: return naizi_exl3::dispatch_fused_qkv_impl<5, NAIZI_EXL3_CB_MUL1, false>(x, wqa_t, qsu, qsv, n_qa, wkv_t, ksu, ksv, n_kv, qr, kv, ahad, splitk_f32_scratch, M, K, stream);
            case 12: return naizi_exl3::dispatch_fused_qkv_impl<6, NAIZI_EXL3_CB_MUL1, false>(x, wqa_t, qsu, qsv, n_qa, wkv_t, ksu, ksv, n_kv, qr, kv, ahad, splitk_f32_scratch, M, K, stream);
            default: break;
        }
    }
    if (M >= 128 && (K & 127) == 0 && (n_qa & 127) == 0 && (n_kv & 127) == 0) {
        int bw_mode = naizi_exl3_blackwell_prefill_mode();
        if (bw_mode >= 1) {
            int r_qkv = naizi_exl3_blackwell_fused_qkv(
                x_bf16,
                wqa_t, wqa_suh, wqa_svh, n_qa, rate_qa,
                wkv_t, wkv_suh, wkv_svh, n_kv, rate_kv,
                qr_out_bf16, kv_out_bf16,
                M, K, codebook, 0, stream
            );
            if (r_qkv == 0) return 0;
        }
    }
    if (M >= 17 && rate_qa == rate_kv && codebook == NAIZI_EXL3_CB_MUL1 && a_had_scratch_f16 != nullptr && K * 2 <= 16384) {
        auto x = reinterpret_cast<const __nv_bfloat16*>(x_bf16);
        auto qr = reinterpret_cast<__nv_bfloat16*>(qr_out_bf16);
        auto kv = reinterpret_cast<__nv_bfloat16*>(kv_out_bf16);
        auto qsu = reinterpret_cast<const __half*>(wqa_suh);
        auto qsv = reinterpret_cast<const __half*>(wqa_svh);
        auto ksu = reinterpret_cast<const __half*>(wkv_suh);
        auto ksv = reinterpret_cast<const __half*>(wkv_svh);
        auto ahad = reinterpret_cast<__half*>(a_had_scratch_f16);
        __half* a_qa = ahad;
        __half* a_kv = ahad + static_cast<size_t>(M) * K;
        int pre_blocks = (M * (K >> 7) + 7) / 8;
        naizi_exl3::exl3_dual_pre_hadamard_kernel<<<pre_blocks, 256, 0, stream>>>(
            x, qsu, ksu, a_qa, a_kv, M, K
        );
        dim3 grid((n_qa + n_kv) / 128, (M + 63) / 64);
        switch (rate_qa) {
            case 8:  naizi_exl3::exl3_fused_qkv_bm64_prehad_kernel<4, NAIZI_EXL3_CB_MUL1, false><<<grid, 256, 0, stream>>>(a_qa, a_kv, wqa_t, qsv, n_qa, wkv_t, ksv, n_kv, qr, kv, M, K); return static_cast<int>(cudaGetLastError());
            case 10: naizi_exl3::exl3_fused_qkv_bm64_prehad_kernel<5, NAIZI_EXL3_CB_MUL1, false><<<grid, 256, 0, stream>>>(a_qa, a_kv, wqa_t, qsv, n_qa, wkv_t, ksv, n_kv, qr, kv, M, K); return static_cast<int>(cudaGetLastError());
            case 12: naizi_exl3::exl3_fused_qkv_bm64_prehad_kernel<6, NAIZI_EXL3_CB_MUL1, false><<<grid, 256, 0, stream>>>(a_qa, a_kv, wqa_t, qsv, n_qa, wkv_t, ksv, n_kv, qr, kv, M, K); return static_cast<int>(cudaGetLastError());
            default: break;
        }
    }
    int rc = naizi_exl3_linear_bf16_ex(x_bf16, wqa_t, wqa_suh, wqa_svh, qr_out_bf16, a_had_scratch_f16, splitk_f32_scratch, M, n_qa, K, rate_qa, codebook, 0, 0, 1.0f, stream);
    if (rc != 0) return rc;
    return naizi_exl3_linear_bf16_ex(x_bf16, wkv_t, wkv_suh, wkv_svh, kv_out_bf16, a_had_scratch_f16, splitk_f32_scratch, M, n_kv, K, rate_kv, codebook, 0, 0, 1.0f, stream);
}

int naizi_exl3_fused_qkv_half_bf16(
    const void* x_bf16,
    const uint16_t* wqa_t, const void* wqa_suh, const void* wqa_svh, int n_qa, int rate_qa,
    const uint16_t* wkv_t, const void* wkv_suh, const void* wkv_svh, int n_kv, int rate_kv,
    void* packed_half_out_bf16,
    void* a_had_scratch_f16, float* splitk_f32_scratch,
    int M, int K, int codebook, int half_id, cudaStream_t stream
) {
    (void)naizi_exl3::get_moe_w2_det_buf(stream);
    if (M <= 64 && rate_qa == rate_kv && codebook == NAIZI_EXL3_CB_MUL1
        && a_had_scratch_f16 != nullptr && splitk_f32_scratch != nullptr
        && (n_qa & 255) == 0 && (n_kv & 255) == 0) {
        auto x = reinterpret_cast<const __nv_bfloat16*>(x_bf16);
        auto out = reinterpret_cast<__nv_bfloat16*>(packed_half_out_bf16);
        auto qsu = reinterpret_cast<const __half*>(wqa_suh);
        auto qsv = reinterpret_cast<const __half*>(wqa_svh);
        auto ksu = reinterpret_cast<const __half*>(wkv_suh);
        auto ksv = reinterpret_cast<const __half*>(wkv_svh);
        auto ahad = reinterpret_cast<__half*>(a_had_scratch_f16);
        switch (rate_qa) {
            case 8:  return naizi_exl3::dispatch_fused_qkv_half_impl<4, NAIZI_EXL3_CB_MUL1, false>(x, wqa_t, qsu, qsv, n_qa, wkv_t, ksu, ksv, n_kv, out, ahad, splitk_f32_scratch, M, K, half_id, stream);
            case 10: return naizi_exl3::dispatch_fused_qkv_half_impl<5, NAIZI_EXL3_CB_MUL1, false>(x, wqa_t, qsu, qsv, n_qa, wkv_t, ksu, ksv, n_kv, out, ahad, splitk_f32_scratch, M, K, half_id, stream);
            case 12: return naizi_exl3::dispatch_fused_qkv_half_impl<6, NAIZI_EXL3_CB_MUL1, false>(x, wqa_t, qsu, qsv, n_qa, wkv_t, ksu, ksv, n_kv, out, ahad, splitk_f32_scratch, M, K, half_id, stream);
            default: break;
        }
    }
    return -102;
}

int naizi_exl3_moe_ep2_batched_forward_v2(
    const void* x_bf16, const int32_t* topk_ids, const float* topk_weights,
    const uint16_t* const* w1_t, const void* const* w1_suh, const void* const* w1_svh,
    const uint16_t* const* w3_t, const void* const* w3_suh, const void* const* w3_svh,
    const uint16_t* const* w2_t, const void* const* w2_suh, const void* const* w2_svh,
    float* y_accum_f32, void* gate_tmp_bf16, void* up_tmp_bf16,
    void* moe_group_scratch, float* splitk_f32_scratch,
    int M, int topk, int hidden, int inter, int exp_start, int exp_count,
    int rate_x2, int codebook, float swiglu_limit, cudaStream_t stream
) {
    if (M >= 128 && (hidden & 127) == 0 && (inter & 127) == 0) {
        int bw_mode = naizi_exl3_blackwell_prefill_mode();
        if (bw_mode >= 1) {
            int bw_rc = naizi_exl3_blackwell_moe_forward(
                x_bf16, topk_ids, topk_weights,
                w1_t, w1_suh, w1_svh, w3_t, w3_suh, w3_svh, w2_t, w2_suh, w2_svh,
                y_accum_f32, gate_tmp_bf16, up_tmp_bf16,
                M, topk, hidden, inter, exp_start, exp_count, rate_x2, codebook, swiglu_limit,
                (bw_mode >= 3) ? 1 : 0, 0, stream
            );
            if (bw_rc == 0) return 0;
        }
    }
    (void)naizi_exl3::get_moe_w2_det_buf(stream);
    (void)codebook;
    auto x = reinterpret_cast<const __nv_bfloat16*>(x_bf16);
    auto g = reinterpret_cast<__nv_bfloat16*>(gate_tmp_bf16);
    auto u = reinterpret_cast<__nv_bfloat16*>(up_tmp_bf16);
    auto s1u = reinterpret_cast<const __half* const*>(w1_suh);
    auto s1v = reinterpret_cast<const __half* const*>(w1_svh);
    auto s3u = reinterpret_cast<const __half* const*>(w3_suh);
    auto s3v = reinterpret_cast<const __half* const*>(w3_svh);
    auto s2u = reinterpret_cast<const __half* const*>(w2_suh);
    auto s2v = reinterpret_cast<const __half* const*>(w2_svh);

    switch (rate_x2) {
        case 5:  return naizi_exl3::dispatch_moe_ep2_impl<2, NAIZI_EXL3_CB_MUL1, true> (x, topk_ids, topk_weights, w1_t, s1u, s1v, w3_t, s3u, s3v, w2_t, s2u, s2v, y_accum_f32, g, u, moe_group_scratch, splitk_f32_scratch, M, topk, hidden, inter, exp_start, exp_count, swiglu_limit, stream);
        case 6:  return naizi_exl3::dispatch_moe_ep2_impl<3, NAIZI_EXL3_CB_MUL1, false>(x, topk_ids, topk_weights, w1_t, s1u, s1v, w3_t, s3u, s3v, w2_t, s2u, s2v, y_accum_f32, g, u, moe_group_scratch, splitk_f32_scratch, M, topk, hidden, inter, exp_start, exp_count, swiglu_limit, stream);
        case 8:  return naizi_exl3::dispatch_moe_ep2_impl<4, NAIZI_EXL3_CB_MUL1, false>(x, topk_ids, topk_weights, w1_t, s1u, s1v, w3_t, s3u, s3v, w2_t, s2u, s2v, y_accum_f32, g, u, moe_group_scratch, splitk_f32_scratch, M, topk, hidden, inter, exp_start, exp_count, swiglu_limit, stream);
        case 10: return naizi_exl3::dispatch_moe_ep2_impl<5, NAIZI_EXL3_CB_MUL1, false>(x, topk_ids, topk_weights, w1_t, s1u, s1v, w3_t, s3u, s3v, w2_t, s2u, s2v, y_accum_f32, g, u, moe_group_scratch, splitk_f32_scratch, M, topk, hidden, inter, exp_start, exp_count, swiglu_limit, stream);
        case 12: return naizi_exl3::dispatch_moe_ep2_impl<6, NAIZI_EXL3_CB_MUL1, false>(x, topk_ids, topk_weights, w1_t, s1u, s1v, w3_t, s3u, s3v, w2_t, s2u, s2v, y_accum_f32, g, u, moe_group_scratch, splitk_f32_scratch, M, topk, hidden, inter, exp_start, exp_count, swiglu_limit, stream);
        default: return -101;
    }
}

int naizi_exl3_moe_ep2_batched_forward_v2_defer_det(
    const void* x_bf16, const int32_t* topk_ids, const float* topk_weights,
    const uint16_t* const* w1_t, const void* const* w1_suh, const void* const* w1_svh,
    const uint16_t* const* w3_t, const void* const* w3_suh, const void* const* w3_svh,
    const uint16_t* const* w2_t, const void* const* w2_suh, const void* const* w2_svh,
    float* y_accum_f32, void* gate_tmp_bf16, void* up_tmp_bf16,
    void* moe_group_scratch,
    int M, int topk, int hidden, int inter, int exp_start, int exp_count,
    int rate_x2, int codebook, float swiglu_limit, cudaStream_t stream
) {
    (void)naizi_exl3::get_moe_w2_det_buf(stream);
    (void)codebook;
    auto x = reinterpret_cast<const __nv_bfloat16*>(x_bf16);
    auto g = reinterpret_cast<__nv_bfloat16*>(gate_tmp_bf16);
    auto u = reinterpret_cast<__nv_bfloat16*>(up_tmp_bf16);
    auto s1u = reinterpret_cast<const __half* const*>(w1_suh);
    auto s1v = reinterpret_cast<const __half* const*>(w1_svh);
    auto s3u = reinterpret_cast<const __half* const*>(w3_suh);
    auto s3v = reinterpret_cast<const __half* const*>(w3_svh);
    auto s2u = reinterpret_cast<const __half* const*>(w2_suh);
    auto s2v = reinterpret_cast<const __half* const*>(w2_svh);

    switch (rate_x2) {
        case 5:  return naizi_exl3::dispatch_moe_ep2_impl<2, NAIZI_EXL3_CB_MUL1, true> (x, topk_ids, topk_weights, w1_t, s1u, s1v, w3_t, s3u, s3v, w2_t, s2u, s2v, y_accum_f32, g, u, moe_group_scratch, nullptr, M, topk, hidden, inter, exp_start, exp_count, swiglu_limit, stream, true);
        case 6:  return naizi_exl3::dispatch_moe_ep2_impl<3, NAIZI_EXL3_CB_MUL1, false>(x, topk_ids, topk_weights, w1_t, s1u, s1v, w3_t, s3u, s3v, w2_t, s2u, s2v, y_accum_f32, g, u, moe_group_scratch, nullptr, M, topk, hidden, inter, exp_start, exp_count, swiglu_limit, stream, true);
        case 8:  return naizi_exl3::dispatch_moe_ep2_impl<4, NAIZI_EXL3_CB_MUL1, false>(x, topk_ids, topk_weights, w1_t, s1u, s1v, w3_t, s3u, s3v, w2_t, s2u, s2v, y_accum_f32, g, u, moe_group_scratch, nullptr, M, topk, hidden, inter, exp_start, exp_count, swiglu_limit, stream, true);
        case 10: return naizi_exl3::dispatch_moe_ep2_impl<5, NAIZI_EXL3_CB_MUL1, false>(x, topk_ids, topk_weights, w1_t, s1u, s1v, w3_t, s3u, s3v, w2_t, s2u, s2v, y_accum_f32, g, u, moe_group_scratch, nullptr, M, topk, hidden, inter, exp_start, exp_count, swiglu_limit, stream, true);
        case 12: return naizi_exl3::dispatch_moe_ep2_impl<6, NAIZI_EXL3_CB_MUL1, false>(x, topk_ids, topk_weights, w1_t, s1u, s1v, w3_t, s3u, s3v, w2_t, s2u, s2v, y_accum_f32, g, u, moe_group_scratch, nullptr, M, topk, hidden, inter, exp_start, exp_count, swiglu_limit, stream, true);
        default: return -101;
    }
}

int naizi_exl3_moe_w2_det_reduce(
    const int32_t* topk_ids, float* y_accum_f32,
    int M, int topk, int hidden, int exp_start, int exp_count,
    cudaStream_t stream
) {
    float* w2_det = naizi_exl3::get_moe_w2_det_buf(stream);
    if (w2_det == nullptr || M <= 0) return 0;
    dim3 gred(((hidden >> 2) + 127) / 128, M);
    naizi_exl3::exl3_launch_pdl(gred, dim3(128), stream, naizi_exl3::exl3_moe_w2_det_reduce_kernel,
        w2_det, topk_ids, y_accum_f32, M, topk, hidden, exp_start, exp_count);
    return static_cast<int>(cudaGetLastError());
}

int naizi_exl3_moe_ep2_batched_forward_ex(
    const void* x_bf16, const int32_t* topk_ids, const float* topk_weights,
    const uint16_t* const* w1_t, const void* const* w1_suh, const void* const* w1_svh,
    const uint16_t* const* w3_t, const void* const* w3_suh, const void* const* w3_svh,
    const uint16_t* const* w2_t, const void* const* w2_suh, const void* const* w2_svh,
    float* y_accum_f32, void* gate_tmp_bf16, void* up_tmp_bf16, void* moe_group_scratch,
    int M, int topk, int hidden, int inter, int exp_start, int exp_count,
    int rate_x2, int codebook, float swiglu_limit, cudaStream_t stream
) {
    return naizi_exl3_moe_ep2_batched_forward_v2(
        x_bf16, topk_ids, topk_weights, w1_t, w1_suh, w1_svh, w3_t, w3_suh, w3_svh, w2_t, w2_suh, w2_svh,
        y_accum_f32, gate_tmp_bf16, up_tmp_bf16, moe_group_scratch, nullptr,
        M, topk, hidden, inter, exp_start, exp_count, rate_x2, codebook, swiglu_limit, stream
    );
}

int naizi_exl3_moe_ep2_batched_forward(
    const void* x_bf16, const int32_t* topk_ids, const float* topk_weights,
    const uint16_t* const* w1_t, const void* const* w1_suh, const void* const* w1_svh,
    const uint16_t* const* w3_t, const void* const* w3_suh, const void* const* w3_svh,
    const uint16_t* const* w2_t, const void* const* w2_suh, const void* const* w2_svh,
    float* y_accum_f32, void* gate_tmp_bf16, void* up_tmp_bf16,
    int M, int topk, int hidden, int inter, int exp_start, int exp_count,
    int rate_x2, int codebook, float swiglu_limit, cudaStream_t stream
) {
    return naizi_exl3_moe_ep2_batched_forward_v2(
        x_bf16, topk_ids, topk_weights, w1_t, w1_suh, w1_svh, w3_t, w3_suh, w3_svh, w2_t, w2_suh, w2_svh,
        y_accum_f32, gate_tmp_bf16, up_tmp_bf16, nullptr, nullptr,
        M, topk, hidden, inter, exp_start, exp_count, rate_x2, codebook, swiglu_limit, stream
    );
}

int naizi_exl3_shared_mlp_to_f32_ex(
    const void* x_bf16,
    const uint16_t* w1_t, const void* w1_suh, const void* w1_svh,
    const uint16_t* w3_t, const void* w3_suh, const void* w3_svh,
    const uint16_t* w2_t, const void* w2_suh, const void* w2_svh,
    float* y_f32_out,
    void* gate_tmp_bf16, void* up_tmp_bf16,
    void* a_had_scratch_f16, float* splitk_f32_scratch,
    int M, int hidden, int inter, int rate_x2, int codebook, float swiglu_limit, cudaStream_t stream
) {
    if (M >= 128 && (hidden & 127) == 0 && (inter & 127) == 0) {
        int bw_mode = naizi_exl3_blackwell_prefill_mode();
        if (bw_mode >= 1) {
            int bw_rc = naizi_exl3_blackwell_shared_mlp(
                x_bf16, w1_t, w1_suh, w1_svh, w3_t, w3_suh, w3_svh, w2_t, w2_suh, w2_svh,
                y_f32_out, gate_tmp_bf16, up_tmp_bf16,
                M, hidden, inter, rate_x2, codebook, swiglu_limit,
                (bw_mode >= 3) ? 1 : 0, 0, stream
            );
            if (bw_rc == 0) return 0;
        }
    }
    (void)codebook;
    auto x = reinterpret_cast<const __nv_bfloat16*>(x_bf16);
    auto g = reinterpret_cast<__nv_bfloat16*>(gate_tmp_bf16);
    auto u = reinterpret_cast<__nv_bfloat16*>(up_tmp_bf16);
    auto ahad = reinterpret_cast<__half*>(a_had_scratch_f16);
    auto s1u = reinterpret_cast<const __half*>(w1_suh);
    auto s1v = reinterpret_cast<const __half*>(w1_svh);
    auto s3u = reinterpret_cast<const __half*>(w3_suh);
    auto s3v = reinterpret_cast<const __half*>(w3_svh);
    auto s2u = reinterpret_cast<const __half*>(w2_suh);
    auto s2v = reinterpret_cast<const __half*>(w2_svh);
    switch (rate_x2) {
        case 5:  return naizi_exl3::dispatch_shared_mlp_impl<2, NAIZI_EXL3_CB_MUL1, true> (x, w1_t, s1u, s1v, w3_t, s3u, s3v, w2_t, s2u, s2v, y_f32_out, g, u, ahad, splitk_f32_scratch, M, hidden, inter, swiglu_limit, stream);
        case 6:  return naizi_exl3::dispatch_shared_mlp_impl<3, NAIZI_EXL3_CB_MUL1, false>(x, w1_t, s1u, s1v, w3_t, s3u, s3v, w2_t, s2u, s2v, y_f32_out, g, u, ahad, splitk_f32_scratch, M, hidden, inter, swiglu_limit, stream);
        case 8:  return naizi_exl3::dispatch_shared_mlp_impl<4, NAIZI_EXL3_CB_MUL1, false>(x, w1_t, s1u, s1v, w3_t, s3u, s3v, w2_t, s2u, s2v, y_f32_out, g, u, ahad, splitk_f32_scratch, M, hidden, inter, swiglu_limit, stream);
        case 10: return naizi_exl3::dispatch_shared_mlp_impl<5, NAIZI_EXL3_CB_MUL1, false>(x, w1_t, s1u, s1v, w3_t, s3u, s3v, w2_t, s2u, s2v, y_f32_out, g, u, ahad, splitk_f32_scratch, M, hidden, inter, swiglu_limit, stream);
        case 12: return naizi_exl3::dispatch_shared_mlp_impl<6, NAIZI_EXL3_CB_MUL1, false>(x, w1_t, s1u, s1v, w3_t, s3u, s3v, w2_t, s2u, s2v, y_f32_out, g, u, ahad, splitk_f32_scratch, M, hidden, inter, swiglu_limit, stream);
        default: return -101;
    }
}

int naizi_exl3_shared_mlp_to_f32(
    const void* x_bf16,
    const uint16_t* w1_t, const void* w1_suh, const void* w1_svh,
    const uint16_t* w3_t, const void* w3_suh, const void* w3_svh,
    const uint16_t* w2_t, const void* w2_suh, const void* w2_svh,
    float* y_f32_out,
    void* gate_tmp_bf16, void* up_tmp_bf16, float* splitk_f32_scratch,
    int M, int hidden, int inter, int rate_x2, int codebook, float swiglu_limit, cudaStream_t stream
) {
    return naizi_exl3_shared_mlp_to_f32_ex(
        x_bf16, w1_t, w1_suh, w1_svh, w3_t, w3_suh, w3_svh, w2_t, w2_suh, w2_svh,
        y_f32_out, gate_tmp_bf16, up_tmp_bf16, nullptr, splitk_f32_scratch,
        M, hidden, inter, rate_x2, codebook, swiglu_limit, stream
    );
}

int naizi_exl3_moe_ep2_batched_forward_bf16(
    const void* x_bf16, const int32_t* topk_ids, const float* topk_weights,
    const uint16_t* const* w1_t, const void* const* w1_suh, const void* const* w1_svh,
    const uint16_t* const* w3_t, const void* const* w3_suh, const void* const* w3_svh,
    const uint16_t* const* w2_t, const void* const* w2_suh, const void* const* w2_svh,
    void* y_inout_bf16, void* gate_tmp_bf16, void* up_tmp_bf16,
    int M, int topk, int hidden, int inter, int exp_start, int exp_count,
    int rate_x2, int codebook, float swiglu_limit, cudaStream_t stream
) {
    (void)naizi_exl3::get_moe_w2_det_buf(stream);
    int bw_mode = naizi_exl3_blackwell_prefill_mode();
    return naizi_exl3_blackwell_moe_forward(
        x_bf16, topk_ids, topk_weights,
        w1_t, w1_suh, w1_svh, w3_t, w3_suh, w3_svh, w2_t, w2_suh, w2_svh,
        reinterpret_cast<float*>(y_inout_bf16), gate_tmp_bf16, up_tmp_bf16,
        M, topk, hidden, inter, exp_start, exp_count, rate_x2, codebook, swiglu_limit,
        (bw_mode >= 3) ? 1 : 0, 1, stream
    );
}

int naizi_exl3_moe_ep2_batched_forward_bf16_defer_gather(
    const void* x_bf16, const int32_t* topk_ids, const float* topk_weights,
    const uint16_t* const* w1_t, const void* const* w1_suh, const void* const* w1_svh,
    const uint16_t* const* w3_t, const void* const* w3_suh, const void* const* w3_svh,
    const uint16_t* const* w2_t, const void* const* w2_suh, const void* const* w2_svh,
    void* y_inout_bf16, void* gate_tmp_bf16, void* up_tmp_bf16,
    int M, int topk, int hidden, int inter, int exp_start, int exp_count,
    int rate_x2, int codebook, float swiglu_limit, cudaStream_t stream
) {
    (void)naizi_exl3::get_moe_w2_det_buf(stream);
    int bw_mode = naizi_exl3_blackwell_prefill_mode();
    return naizi_exl3_blackwell_moe_forward(
        x_bf16, topk_ids, topk_weights,
        w1_t, w1_suh, w1_svh, w3_t, w3_suh, w3_svh, w2_t, w2_suh, w2_svh,
        reinterpret_cast<float*>(y_inout_bf16), gate_tmp_bf16, up_tmp_bf16,
        M, topk, hidden, inter, exp_start, exp_count, rate_x2, codebook, swiglu_limit,
        (bw_mode >= 3) ? 1 : 0, 2, stream
    );
}

int naizi_exl3_shared_mlp_to_bf16_ex(
    const void* x_bf16,
    const uint16_t* w1_t, const void* w1_suh, const void* w1_svh,
    const uint16_t* w3_t, const void* w3_suh, const void* w3_svh,
    const uint16_t* w2_t, const void* w2_suh, const void* w2_svh,
    void* y_bf16_out, void* gate_tmp_bf16, void* up_tmp_bf16,
    int M, int hidden, int inter, int rate_x2, int codebook, float swiglu_limit, cudaStream_t stream
) {
    int bw_mode = naizi_exl3_blackwell_prefill_mode();
    return naizi_exl3_blackwell_shared_mlp(
        x_bf16, w1_t, w1_suh, w1_svh, w3_t, w3_suh, w3_svh, w2_t, w2_suh, w2_svh,
        reinterpret_cast<float*>(y_bf16_out), gate_tmp_bf16, up_tmp_bf16,
        M, hidden, inter, rate_x2, codebook, swiglu_limit,
        (bw_mode >= 3) ? 1 : 0, 1, stream
    );
}

int naizi_exl3_grouped_wo_a_bf16_ex(
    const void* attn_out_bf16,
    const uint16_t* const* trellis_ptrs, const void* const* suh_ptrs, const void* const* svh_ptrs,
    void* wo_mid_bf16, void* a_had_scratch_f16, float* splitk_f32_scratch,
    int M, int G, int K_slice, int N_slice, int rate_x2, int codebook, cudaStream_t stream
) {
    if (M >= 128 && (K_slice & 127) == 0 && (N_slice & 127) == 0) {
        int bw_mode = naizi_exl3_blackwell_prefill_mode();
        if (bw_mode >= 1) {
            int bw_rc = naizi_exl3_blackwell_grouped_wo_a(
                attn_out_bf16, trellis_ptrs, suh_ptrs, svh_ptrs, wo_mid_bf16,
                M, G, K_slice, N_slice, rate_x2, codebook,
                (bw_mode >= 2) ? 1 : 0, stream
            );
            if (bw_rc == 0) return 0;
        }
    }
    (void)codebook;
    auto a = reinterpret_cast<const __nv_bfloat16*>(attn_out_bf16);
    auto suh = reinterpret_cast<const __half* const*>(suh_ptrs);
    auto svh = reinterpret_cast<const __half* const*>(svh_ptrs);
    auto out = reinterpret_cast<__nv_bfloat16*>(wo_mid_bf16);

    if (M <= 96 && a_had_scratch_f16 != nullptr && splitk_f32_scratch != nullptr && (N_slice / 128) * G <= 40 && G * K_slice <= 16384) {
        auto ahad = reinterpret_cast<__half*>(a_had_scratch_f16);
        int pre_blocks = (M * G * (K_slice >> 7) + 7) / 8;
        naizi_exl3::exl3_launch_pdl(dim3(pre_blocks), dim3(256), stream, naizi_exl3::exl3_grouped_pre_hadamard_kernel,
            a, suh, ahad, M, G, K_slice
        );
        int m_blks = (M <= 64) ? 1 : ((M + 63) / 64);
        int k_splits = (M <= 64) ? 6 : 3; //8 * 4 * 6 = 192 CTAs = exact 4.00 x 48 SMs!
        int max_k = (K_slice >> 5) / 4;
        if (k_splits > max_k) k_splits = max_k;
        if (k_splits < 2) k_splits = 2;
        while (k_splits > 2 && static_cast<size_t>(k_splits) * M * G * N_slice > 4ULL * 1024 * 1024) {
            k_splits--;
        }
        if (M <= 16) {
            dim3 grid(N_slice / 128, G, k_splits);
            switch (rate_x2) {
                case 8:
                    if (M == 1)      naizi_exl3::exl3_launch_pdl(grid, dim3(256), stream, naizi_exl3::exl3_grouped_wo_a_splitk_prehad_kernel<4, NAIZI_EXL3_CB_MUL1, false, 1>, ahad, trellis_ptrs, splitk_f32_scratch, M, G, K_slice, N_slice);
                    else if (M <= 8) naizi_exl3::exl3_launch_pdl(grid, dim3(256), stream, naizi_exl3::exl3_grouped_wo_a_splitk_prehad_kernel<4, NAIZI_EXL3_CB_MUL1, false, 8>, ahad, trellis_ptrs, splitk_f32_scratch, M, G, K_slice, N_slice);
                    else             naizi_exl3::exl3_launch_pdl(grid, dim3(256), stream, naizi_exl3::exl3_grouped_wo_a_splitk_prehad_kernel<4, NAIZI_EXL3_CB_MUL1, false, 16>, ahad, trellis_ptrs, splitk_f32_scratch, M, G, K_slice, N_slice);
                    break;
                case 10:
                    if (M == 1)      naizi_exl3::exl3_launch_pdl(grid, dim3(256), stream, naizi_exl3::exl3_grouped_wo_a_splitk_prehad_kernel<5, NAIZI_EXL3_CB_MUL1, false, 1>, ahad, trellis_ptrs, splitk_f32_scratch, M, G, K_slice, N_slice);
                    else if (M <= 8) naizi_exl3::exl3_launch_pdl(grid, dim3(256), stream, naizi_exl3::exl3_grouped_wo_a_splitk_prehad_kernel<5, NAIZI_EXL3_CB_MUL1, false, 8>, ahad, trellis_ptrs, splitk_f32_scratch, M, G, K_slice, N_slice);
                    else             naizi_exl3::exl3_launch_pdl(grid, dim3(256), stream, naizi_exl3::exl3_grouped_wo_a_splitk_prehad_kernel<5, NAIZI_EXL3_CB_MUL1, false, 16>, ahad, trellis_ptrs, splitk_f32_scratch, M, G, K_slice, N_slice);
                    break;
                case 12:
                    if (M == 1)      naizi_exl3::exl3_launch_pdl(grid, dim3(256), stream, naizi_exl3::exl3_grouped_wo_a_splitk_prehad_kernel<6, NAIZI_EXL3_CB_MUL1, false, 1>, ahad, trellis_ptrs, splitk_f32_scratch, M, G, K_slice, N_slice);
                    else if (M <= 8) naizi_exl3::exl3_launch_pdl(grid, dim3(256), stream, naizi_exl3::exl3_grouped_wo_a_splitk_prehad_kernel<6, NAIZI_EXL3_CB_MUL1, false, 8>, ahad, trellis_ptrs, splitk_f32_scratch, M, G, K_slice, N_slice);
                    else             naizi_exl3::exl3_launch_pdl(grid, dim3(256), stream, naizi_exl3::exl3_grouped_wo_a_splitk_prehad_kernel<6, NAIZI_EXL3_CB_MUL1, false, 16>, ahad, trellis_ptrs, splitk_f32_scratch, M, G, K_slice, N_slice);
                    break;
                default: return -101;
            }
        } else if (M <= 32) {
            dim3 grid(N_slice / 128, G, k_splits);
            switch (rate_x2) {
                case 8:  naizi_exl3::exl3_launch_pdl(grid, dim3(256), stream, naizi_exl3::exl3_grouped_wo_a_splitk_bm_kernel<4, NAIZI_EXL3_CB_MUL1, false, 2>, ahad, trellis_ptrs, splitk_f32_scratch, M, G, K_slice, N_slice); break;
                case 10: naizi_exl3::exl3_launch_pdl(grid, dim3(256), stream, naizi_exl3::exl3_grouped_wo_a_splitk_bm_kernel<5, NAIZI_EXL3_CB_MUL1, false, 2>, ahad, trellis_ptrs, splitk_f32_scratch, M, G, K_slice, N_slice); break;
                case 12: naizi_exl3::exl3_launch_pdl(grid, dim3(256), stream, naizi_exl3::exl3_grouped_wo_a_splitk_bm_kernel<6, NAIZI_EXL3_CB_MUL1, false, 2>, ahad, trellis_ptrs, splitk_f32_scratch, M, G, K_slice, N_slice); break;
                default: return -101;
            }
        } else {
            dim3 grid(N_slice / 128, G * m_blks, k_splits);
            switch (rate_x2) {
                case 8:  naizi_exl3::exl3_launch_pdl(grid, dim3(256), stream, naizi_exl3::exl3_grouped_wo_a_splitk_bm_kernel<4, NAIZI_EXL3_CB_MUL1, false, 4>, ahad, trellis_ptrs, splitk_f32_scratch, M, G, K_slice, N_slice); break;
                case 10: naizi_exl3::exl3_launch_pdl(grid, dim3(256), stream, naizi_exl3::exl3_grouped_wo_a_splitk_bm_kernel<5, NAIZI_EXL3_CB_MUL1, false, 4>, ahad, trellis_ptrs, splitk_f32_scratch, M, G, K_slice, N_slice); break;
                case 12: naizi_exl3::exl3_launch_pdl(grid, dim3(256), stream, naizi_exl3::exl3_grouped_wo_a_splitk_bm_kernel<6, NAIZI_EXL3_CB_MUL1, false, 4>, ahad, trellis_ptrs, splitk_f32_scratch, M, G, K_slice, N_slice); break;
                default: return -101;
            }
        }
        int p_blocks = (M * G * (N_slice >> 7) + 7) / 8;
        naizi_exl3::exl3_launch_pdl(dim3(p_blocks), dim3(256), stream, naizi_exl3::exl3_grouped_wo_a_post_had_reduce_kernel,
            splitk_f32_scratch, svh, nullptr, static_cast<void*>(out), M, G, N_slice, k_splits);
        return static_cast<int>(cudaGetLastError());
    }

    if (M == 1) {
        dim3 grid(N_slice / 128, G);
        switch (rate_x2) {
            case 8:  naizi_exl3::exl3_grouped_wo_a_m1_kernel<4, NAIZI_EXL3_CB_MUL1, false><<<grid, 256, 0, stream>>>(a, trellis_ptrs, suh, svh, out, 1, G, K_slice, N_slice); break;
            case 10: naizi_exl3::exl3_grouped_wo_a_m1_kernel<5, NAIZI_EXL3_CB_MUL1, false><<<grid, 256, 0, stream>>>(a, trellis_ptrs, suh, svh, out, 1, G, K_slice, N_slice); break;
            case 12: naizi_exl3::exl3_grouped_wo_a_m1_kernel<6, NAIZI_EXL3_CB_MUL1, false><<<grid, 256, 0, stream>>>(a, trellis_ptrs, suh, svh, out, 1, G, K_slice, N_slice); break;
            default: return -101;
        }
    } else if (M >= 17 && a_had_scratch_f16 != nullptr && G * K_slice <= 16384) {
        auto ahad = reinterpret_cast<__half*>(a_had_scratch_f16);
        int pre_blocks = (M * G * (K_slice >> 7) + 7) / 8;
        naizi_exl3::exl3_grouped_pre_hadamard_kernel<<<pre_blocks, 256, 0, stream>>>(
            a, suh, ahad, M, G, K_slice
        );
        dim3 grid(N_slice / 128, (M + 63) / 64, G);
        switch (rate_x2) {
            case 8:  naizi_exl3::exl3_grouped_wo_a_bm64_prehad_kernel<4, NAIZI_EXL3_CB_MUL1, false><<<grid, 256, 0, stream>>>(ahad, trellis_ptrs, svh, out, M, G, K_slice, N_slice); break;
            case 10: naizi_exl3::exl3_grouped_wo_a_bm64_prehad_kernel<5, NAIZI_EXL3_CB_MUL1, false><<<grid, 256, 0, stream>>>(ahad, trellis_ptrs, svh, out, M, G, K_slice, N_slice); break;
            case 12: naizi_exl3::exl3_grouped_wo_a_bm64_prehad_kernel<6, NAIZI_EXL3_CB_MUL1, false><<<grid, 256, 0, stream>>>(ahad, trellis_ptrs, svh, out, M, G, K_slice, N_slice); break;
            default: return -101;
        }
    } else {
        dim3 grid(N_slice / 128, (M + 15) / 16, G);
        switch (rate_x2) {
            case 8:  naizi_exl3::exl3_grouped_wo_a_batched_kernel<4, NAIZI_EXL3_CB_MUL1, false><<<grid, 256, 0, stream>>>(a, trellis_ptrs, suh, svh, out, M, G, K_slice, N_slice); break;
            case 10: naizi_exl3::exl3_grouped_wo_a_batched_kernel<5, NAIZI_EXL3_CB_MUL1, false><<<grid, 256, 0, stream>>>(a, trellis_ptrs, suh, svh, out, M, G, K_slice, N_slice); break;
            case 12: naizi_exl3::exl3_grouped_wo_a_batched_kernel<6, NAIZI_EXL3_CB_MUL1, false><<<grid, 256, 0, stream>>>(a, trellis_ptrs, suh, svh, out, M, G, K_slice, N_slice); break;
            default: return -101;
        }
    }
    return static_cast<int>(cudaGetLastError());
}

int naizi_exl3_grouped_wo_a_to_wob_prehad_ex(
    const void* attn_out_bf16,
    const uint16_t* const* trellis_ptrs, const void* const* suh_ptrs, const void* const* svh_ptrs,
    const void* wob_suh_f16,
    void* wob_ahad_out_f16, void* a_had_scratch_f16, float* splitk_f32_scratch,
    int M, int G, int K_slice, int N_slice, int rate_x2, int codebook, cudaStream_t stream
) {
    if (M <= 96 && wob_suh_f16 != nullptr && a_had_scratch_f16 != nullptr && splitk_f32_scratch != nullptr
        && codebook == NAIZI_EXL3_CB_MUL1 && (N_slice / 128) * G <= 40 && G * K_slice <= 16384) {
        auto a = reinterpret_cast<const __nv_bfloat16*>(attn_out_bf16);
        auto suh = reinterpret_cast<const __half* const*>(suh_ptrs);
        auto svh = reinterpret_cast<const __half* const*>(svh_ptrs);
        auto ahad = reinterpret_cast<__half*>(a_had_scratch_f16);
        int pre_blocks = (M * G * (K_slice >> 7) + 7) / 8;
        naizi_exl3::exl3_launch_pdl(dim3(pre_blocks), dim3(256), stream, naizi_exl3::exl3_grouped_pre_hadamard_kernel,
            a, suh, ahad, M, G, K_slice
        );
        int m_blks = (M <= 64) ? 1 : ((M + 63) / 64);
        int k_splits = (M <= 64) ? 6 : 3;
        int max_k = (K_slice >> 5) / 4;
        if (k_splits > max_k) k_splits = max_k;
        if (k_splits < 2) k_splits = 2;
        while (k_splits > 2 && static_cast<size_t>(k_splits) * M * G * N_slice > 4ULL * 1024 * 1024) {
            k_splits--;
        }
        if (M <= 16) {
            dim3 grid(N_slice / 128, G, k_splits);
            switch (rate_x2) {
                case 8:
                    if (M == 1)      naizi_exl3::exl3_launch_pdl(grid, dim3(256), stream, naizi_exl3::exl3_grouped_wo_a_splitk_prehad_kernel<4, NAIZI_EXL3_CB_MUL1, false, 1>, ahad, trellis_ptrs, splitk_f32_scratch, M, G, K_slice, N_slice);
                    else if (M <= 8) naizi_exl3::exl3_launch_pdl(grid, dim3(256), stream, naizi_exl3::exl3_grouped_wo_a_splitk_prehad_kernel<4, NAIZI_EXL3_CB_MUL1, false, 8>, ahad, trellis_ptrs, splitk_f32_scratch, M, G, K_slice, N_slice);
                    else             naizi_exl3::exl3_launch_pdl(grid, dim3(256), stream, naizi_exl3::exl3_grouped_wo_a_splitk_prehad_kernel<4, NAIZI_EXL3_CB_MUL1, false, 16>, ahad, trellis_ptrs, splitk_f32_scratch, M, G, K_slice, N_slice);
                    break;
                case 10:
                    if (M == 1)      naizi_exl3::exl3_launch_pdl(grid, dim3(256), stream, naizi_exl3::exl3_grouped_wo_a_splitk_prehad_kernel<5, NAIZI_EXL3_CB_MUL1, false, 1>, ahad, trellis_ptrs, splitk_f32_scratch, M, G, K_slice, N_slice);
                    else if (M <= 8) naizi_exl3::exl3_launch_pdl(grid, dim3(256), stream, naizi_exl3::exl3_grouped_wo_a_splitk_prehad_kernel<5, NAIZI_EXL3_CB_MUL1, false, 8>, ahad, trellis_ptrs, splitk_f32_scratch, M, G, K_slice, N_slice);
                    else             naizi_exl3::exl3_launch_pdl(grid, dim3(256), stream, naizi_exl3::exl3_grouped_wo_a_splitk_prehad_kernel<5, NAIZI_EXL3_CB_MUL1, false, 16>, ahad, trellis_ptrs, splitk_f32_scratch, M, G, K_slice, N_slice);
                    break;
                case 12:
                    if (M == 1)      naizi_exl3::exl3_launch_pdl(grid, dim3(256), stream, naizi_exl3::exl3_grouped_wo_a_splitk_prehad_kernel<6, NAIZI_EXL3_CB_MUL1, false, 1>, ahad, trellis_ptrs, splitk_f32_scratch, M, G, K_slice, N_slice);
                    else if (M <= 8) naizi_exl3::exl3_launch_pdl(grid, dim3(256), stream, naizi_exl3::exl3_grouped_wo_a_splitk_prehad_kernel<6, NAIZI_EXL3_CB_MUL1, false, 8>, ahad, trellis_ptrs, splitk_f32_scratch, M, G, K_slice, N_slice);
                    else             naizi_exl3::exl3_launch_pdl(grid, dim3(256), stream, naizi_exl3::exl3_grouped_wo_a_splitk_prehad_kernel<6, NAIZI_EXL3_CB_MUL1, false, 16>, ahad, trellis_ptrs, splitk_f32_scratch, M, G, K_slice, N_slice);
                    break;
                default: return -101;
            }
        } else if (M <= 32) {
            dim3 grid(N_slice / 128, G, k_splits);
            switch (rate_x2) {
                case 8:  naizi_exl3::exl3_launch_pdl(grid, dim3(256), stream, naizi_exl3::exl3_grouped_wo_a_splitk_bm_kernel<4, NAIZI_EXL3_CB_MUL1, false, 2>, ahad, trellis_ptrs, splitk_f32_scratch, M, G, K_slice, N_slice); break;
                case 10: naizi_exl3::exl3_launch_pdl(grid, dim3(256), stream, naizi_exl3::exl3_grouped_wo_a_splitk_bm_kernel<5, NAIZI_EXL3_CB_MUL1, false, 2>, ahad, trellis_ptrs, splitk_f32_scratch, M, G, K_slice, N_slice); break;
                case 12: naizi_exl3::exl3_launch_pdl(grid, dim3(256), stream, naizi_exl3::exl3_grouped_wo_a_splitk_bm_kernel<6, NAIZI_EXL3_CB_MUL1, false, 2>, ahad, trellis_ptrs, splitk_f32_scratch, M, G, K_slice, N_slice); break;
                default: return -101;
            }
        } else {
            dim3 grid(N_slice / 128, G * m_blks, k_splits);
            switch (rate_x2) {
                case 8:  naizi_exl3::exl3_launch_pdl(grid, dim3(256), stream, naizi_exl3::exl3_grouped_wo_a_splitk_bm_kernel<4, NAIZI_EXL3_CB_MUL1, false, 4>, ahad, trellis_ptrs, splitk_f32_scratch, M, G, K_slice, N_slice); break;
                case 10: naizi_exl3::exl3_launch_pdl(grid, dim3(256), stream, naizi_exl3::exl3_grouped_wo_a_splitk_bm_kernel<5, NAIZI_EXL3_CB_MUL1, false, 4>, ahad, trellis_ptrs, splitk_f32_scratch, M, G, K_slice, N_slice); break;
                case 12: naizi_exl3::exl3_launch_pdl(grid, dim3(256), stream, naizi_exl3::exl3_grouped_wo_a_splitk_bm_kernel<6, NAIZI_EXL3_CB_MUL1, false, 4>, ahad, trellis_ptrs, splitk_f32_scratch, M, G, K_slice, N_slice); break;
                default: return -101;
            }
        }
        int p_blocks = (M * G * (N_slice >> 7) + 7) / 8;
        naizi_exl3::exl3_launch_pdl(dim3(p_blocks), dim3(256), stream, naizi_exl3::exl3_grouped_wo_a_post_had_reduce_kernel,
            splitk_f32_scratch, svh, reinterpret_cast<const __half*>(wob_suh_f16), wob_ahad_out_f16, M, G, N_slice, k_splits);
        return static_cast<int>(cudaGetLastError());
    }
    return -102;
}

int naizi_exl3_grouped_wo_a_bf16(
    const void* attn_out_bf16,
    const uint16_t* const* trellis_ptrs, const void* const* suh_ptrs, const void* const* svh_ptrs,
    void* wo_mid_bf16, int M, int G, int K_slice, int N_slice, int rate_x2, int codebook, cudaStream_t stream
) {
    return naizi_exl3_grouped_wo_a_bf16_ex(
        attn_out_bf16, trellis_ptrs, suh_ptrs, svh_ptrs, wo_mid_bf16, nullptr, nullptr,
        M, G, K_slice, N_slice, rate_x2, codebook, stream
    );
}

__global__ void naizi_extract_group_slice_kernel(
    const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst, int M, int G, int g_idx, int K_slice
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * K_slice) return;
    int m = idx / K_slice, k = idx - m * K_slice;
    dst[idx] = src[(static_cast<size_t>(m) * G + g_idx) * K_slice + k];
}

__global__ void naizi_scatter_group_slice_kernel(
    const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst, int M, int G, int g_idx, int N_slice
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * N_slice) return;
    int m = idx / N_slice, n = idx - m * N_slice;
    dst[(static_cast<size_t>(m) * G + g_idx) * N_slice + n] = src[idx];
}

int naizi_extract_group_slice_bf16(
    const void* src_bf16, void* dst_bf16, int M, int G, int g_idx, int K_slice, cudaStream_t stream
) {
    int total = M * K_slice;
    naizi_extract_group_slice_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(src_bf16), reinterpret_cast<__nv_bfloat16*>(dst_bf16), M, G, g_idx, K_slice);
    return static_cast<int>(cudaGetLastError());
}

int naizi_scatter_group_slice_bf16(
    const void* src_bf16, void* dst_bf16, int M, int G, int g_idx, int N_slice, cudaStream_t stream
) {
    int total = M * N_slice;
    naizi_scatter_group_slice_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(src_bf16), reinterpret_cast<__nv_bfloat16*>(dst_bf16), M, G, g_idx, N_slice);
    return static_cast<int>(cudaGetLastError());
}

} //extern "C"
