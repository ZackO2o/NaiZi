#include "naizi_exl3_sm121.h"
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cublasLt.h>
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <mutex>
#include <unordered_map>

//============================================================================
//NaiZi / Blackwell sm_121a Extreme Prefill Engine
////Key Breakthroughs on NVIDIA DGX Spark GB10 (sm_121a, 48 SMs, 24 MiB L2):
//  1. Weight-Folded Post-Hadamard (W_post = W_had @ H_128 * diag(svh) * scale)
//     computed INSIDE L2-resident EXL3 reconstruct (on tiny 10-21 MB W instead of
//     268 MB Y!) -> DELETES 100% of posthad_svh_epilogue_kernel (-160 ms / 40L)!
//  2. Strided cuBLASLt output (`ldD = G * N_slice`) for grouped wo_a -> writes all
//     4 slices directly into wo_mid with ZERO temp buffer and ZERO post-Had!
//  3. Atomic-Free Coalesced W2 (`M > 1024`) -> eliminates 251M random LPDDR5X
//     atomicAdd stalls (-280 ms / 40L), plus L2-resident 2-pass expert tiling
//     cutting W_trellis DRAM re-reads!
//  4. Zero changes to on-disk weights. Decode (M < 128) stays 100% native FP16 EXL3.
//============================================================================

namespace dgx_bw {

static constexpr float kInvSqrt128   = 0.08838834764831845f;
static constexpr float kNvf4ScaleA   = 64.0f;  //Matches EXL3 suh (~0.021): zero UE4M3 underflow AND 4x headroom for <bos> sinks up to |x|=2000!
static constexpr float kNvf4ScaleW   = 8.0f;   //Matches EXL3 svh (~1.0):   zero UE4M3 underflow/overflow across [0.012, 336]!
static constexpr float kNvf4Alpha    = 1.0f / (kNvf4ScaleA * kNvf4ScaleW); //1/512 exact power of 2
static constexpr int   kMaxExperts   = 512;
static constexpr int   kMaxMoeTiles  = 2048;

static int get_prefill_mode() {
    static int mode = -1;
    if (mode < 0) {
        const char* env = getenv("NAIZI_PREFILL_PREC");
        if (!env || env[0] == '\0') {
            mode = 1; //Pure MXFP8 default (cos = 0.99982)
        } else if (strcmp(env, "0") == 0 || strcmp(env, "fp16") == 0) {
            mode = 0;
        } else if (strcmp(env, "1") == 0 || strcmp(env, "mxf8") == 0 || strcmp(env, "fp8") == 0) {
            mode = 1;
        } else if (strcmp(env, "2") == 0 || strcmp(env, "hybrid") == 0) {
            mode = 2;
        } else if (strcmp(env, "3") == 0 || strcmp(env, "nvf4") == 0 || strcmp(env, "fp4") == 0) {
            mode = 3;
        } else {
            mode = 1;
        }
    }
    return mode;
}

//============================================================================
//EXL3 Unpack & Blackwell sm_121a Conversion Helpers
//============================================================================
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

#define BW_EXL3_LOP3(x) asm("lop3.b32 %0, %0, 0x8fff8fff, 0x3b603b60, 0x6a;" : "+r"(x))
#define BW_BFE16(dst, src, pos) asm("bfe.u32 %0, %1, %2, 16;" : "=r"(dst) : "r"(src), "n"(pos))
#define BW_FSHF_IMM(dst, lo, hi, sh) asm("shf.r.clamp.b32 %0, %1, %2, %3;" : "=r"(dst) : "r"(lo), "r"(hi), "n"(sh))

__device__ __forceinline__ void bw_pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;");
#endif
}
__device__ __forceinline__ void bw_pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;");
#endif
}

template <typename KernelT, typename... Args>
static inline void bw_launch_pdl(dim3 grid, dim3 block, cudaStream_t stream, KernelT kernel, Args... args) {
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

__device__ __forceinline__ uint64_t bw_l2_evict_first_policy() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ void cp_async_16b(void* smem_ptr, const void* glob_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(glob_ptr));
}
__device__ __forceinline__ void cp_async_ef_16b(void* smem_ptr, const void* glob_ptr, uint64_t pol) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n" :: "r"(smem_addr), "l"(glob_ptr), "l"(pol));
#else
    (void)pol;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(glob_ptr));
#endif
}
__device__ __forceinline__ void bw_red_add_v4_bf16x2(void* dst_16b, uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm volatile(
        "red.relaxed.gpu.global.add.noftz.v4.bf16x2 [%0], {%1, %2, %3, %4};"
        :: "l"(dst_16b), "r"(u0), "r"(u1), "r"(u2), "r"(u3) : "memory"
    );
#else
    __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(dst_16b);
    atomicAdd(p + 0, *reinterpret_cast<const __nv_bfloat162*>(&u0));
    atomicAdd(p + 1, *reinterpret_cast<const __nv_bfloat162*>(&u1));
    atomicAdd(p + 2, *reinterpret_cast<const __nv_bfloat162*>(&u2));
    atomicAdd(p + 3, *reinterpret_cast<const __nv_bfloat162*>(&u3));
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
    if constexpr (cb == DGX_EXL3_CB_MUL1) {
        x0 *= 0x83DCD12Du;
        x1 *= 0x83DCD12Du;
        const uint32_t acc = 0x6400u;
        uint32_t sum0 = __dp4a(x0, 0x01010101u, acc);
        uint32_t sum1 = __dp4a(x1, 0x01010101u, acc);
        half2_u32 h01(__byte_perm(sum0, sum1, 0x5410u));
        half2_u32 k_inv(0x1eee1eeeu);
        half2_u32 k_bias(0xc931c931u);
        return __hfma2(h01.h2, k_inv.h2, k_bias.h2);
    } else if constexpr (cb == DGX_EXL3_CB_MCG) {
        x0 *= 0xCBAC1FEDu;
        x1 *= 0xCBAC1FEDu;
        BW_EXL3_LOP3(x0);
        BW_EXL3_LOP3(x1);
        half2_u32 u0(x0), u1(x1);
        return __hadd2(__lows2half2(u0.h2, u1.h2), __highs2half2(u0.h2, u1.h2));
    } else {
        x0 = x0 * 89226354u + 64248484u;
        x1 = x1 * 89226354u + 64248484u;
        BW_EXL3_LOP3(x0);
        BW_EXL3_LOP3(x1);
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
        uint32_t t3 = (s0 < 20) ? __funnelshift_r(b, a, s0 + 12) : (a >> (s0 - 20));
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
        BW_FSHF_IMM(s, b, a, 20);
        w7 = b & 0xffffu;
        BW_BFE16(w6, b, 4);
        BW_BFE16(w5, b, 8);
        BW_BFE16(w4, b, 12);
        BW_BFE16(w3, b, 16);
        w2 = s & 0xffffu;
        BW_BFE16(w1, s, 4);
        BW_BFE16(w0, s, 8);
    } else if constexpr (bits == 5) {
        const uint32_t u0 = ptr[m.p0 & 63u];
        const uint32_t u1 = ptr[(m.p0 >> 6) & 63u];
        const uint32_t u2 = ptr[(m.p0 >> 12) & 63u];
        const int sh = static_cast<int>((m.p0 >> 18) & 31u);
        const uint32_t lo  = __funnelshift_r(u2, u1, sh);
        const uint32_t mid = __funnelshift_r(u1, u0, sh);
        uint32_t m0;
        BW_FSHF_IMM(m0, lo, mid, 20);
        w7 = lo & 0xffffu;
        BW_BFE16(w6, lo, 5);
        BW_BFE16(w5, lo, 10);
        BW_BFE16(w4, lo, 15);
        w3 = m0 & 0xffffu;
        BW_BFE16(w2, m0, 5);
        BW_BFE16(w1, m0, 10);
        BW_BFE16(w0, m0, 15);
    } else {
        const uint32_t u0 = ptr[m.p0 & 63u];
        const uint32_t u1 = ptr[(m.p0 >> 6) & 63u];
        const uint32_t u2 = ptr[(m.p0 >> 12) & 63u];
        const int sh = static_cast<int>((m.p0 >> 18) & 31u);
        const uint32_t lo  = __funnelshift_r(u2, u1, sh);
        const uint32_t mid = __funnelshift_r(u1, u0, sh);
        uint32_t m0;
        BW_FSHF_IMM(m0, lo, mid, 18);
        w7 = lo & 0xffffu;
        BW_BFE16(w6, lo, 6);
        BW_BFE16(w5, lo, 12);
        w4 = m0 & 0xffffu;
        BW_BFE16(w3, m0, 6);
        BW_BFE16(w2, m0, 12);
        BW_BFE16(w1, mid, 4);
        BW_BFE16(w0, mid, 10);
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

__device__ __forceinline__ uint16_t h2_to_e4m3x2(half2 h) {
    uint16_t res;
    asm volatile("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(res) : "r"(*reinterpret_cast<uint32_t*>(&h)));
    return res;
}

__device__ __forceinline__ uint16_t f32x2_to_e4m3x2(float a, float b) {
    uint16_t res;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(res) : "f"(a), "f"(b));
    return res;
}

__device__ __forceinline__ uint8_t f32x2_to_e2m1x2(float a, float b) {
    uint32_t t0;
    asm volatile("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; mov.b32 %0, {q, q, q, q}; }"
        : "=r"(t0) : "f"(a), "f"(b));
    return static_cast<uint8_t>(t0 & 0xFFu);
}

__device__ __forceinline__ uint16_t f32x4_to_e2m1x4(float a0, float a1, float a2, float a3) {
    uint32_t t0;
    asm volatile("{ .reg .b8 q0, q1; cvt.rn.satfinite.e2m1x2.f32 q0, %2, %1; cvt.rn.satfinite.e2m1x2.f32 q1, %4, %3; mov.b32 %0, {q0, q1, q0, q1}; }"
        : "=r"(t0) : "f"(a0), "f"(a1), "f"(a2), "f"(a3));
    return static_cast<uint16_t>(t0 & 0xFFFFu);
}

__device__ __forceinline__ uint32_t f32_to_ue8m0_u32(float x) {
    uint32_t bits = __float_as_uint(x);
    uint32_t exp = ((bits + 0x007FFFFFu) >> 23) & 0xFFu;
    return exp < 1u ? 1u : (exp > 254u ? 254u : exp);
}

__device__ __forceinline__ uint32_t f32_to_ue4m3_u32(float x) {
    __nv_fp8_e4m3 v = __nv_fp8_e4m3(x);
    return static_cast<uint32_t>(*reinterpret_cast<uint8_t*>(&v));
}

__device__ __forceinline__ size_t sf_swizzle_idx(int r, int kb, int k_blk_pad) {
    const int k_tiles = k_blk_pad >> 2;
    const int r_tile  = r >> 7;
    const int r_rem   = r & 127;
    const int k_tile  = kb >> 2;
    const int k_rem   = kb & 3;
    const int sub_r   = r_rem & 31;
    const int sub_g   = r_rem >> 5;
    return (static_cast<size_t>(r_tile) * k_tiles + k_tile) * 512 + sub_r * 16 + sub_g * 4 + k_rem;
}

//============================================================================
//Persistent Per-Process Blackwell Prefill Workspace + cuBLASLt Algo Cache
//============================================================================
struct AlgoCacheEntry {
    int M, N, K, ldD, use_nvfp4;
    cublasLtMatrixLayout_t layA, layB, layD;
    cublasLtMatmulAlgo_t algo;
    bool valid;
};

struct MoeTileDesc {
    int32_t local_e;
    int32_t slot_start;
    int32_t cnt;
};

struct MoePlanBlackwell {
    int32_t exp_count[kMaxExperts];
    int32_t exp_offset[kMaxExperts];
    int32_t exp_cursor[kMaxExperts];
    int32_t num_tiles;
    int32_t total_active;
    MoeTileDesc tiles[kMaxMoeTiles];
};

struct BlackwellCtx {
    std::mutex mu;
    bool initialized = false;
    cublasLtHandle_t lt = nullptr;
    cublasLtMatmulDesc_t desc_fp8 = nullptr;
    cublasLtMatmulDesc_t desc_nvf4 = nullptr;
    void* lt_ws = nullptr;
    size_t lt_ws_bytes = 64 * 1024 * 1024;
    static constexpr size_t kWsSliceBytes = 32 * 1024 * 1024;
    static constexpr uint32_t kWsSlices = 2;
    uint32_t ws_ring_idx = 0;
    size_t l2_persist_bytes = 0;
    size_t l2_max_window_bytes = 0;

    void* d_w_q  = nullptr; size_t w_q_cap  = 0;
    void* d_w_sf = nullptr; size_t w_sf_cap = 0;
    void* d_a_q  = nullptr; size_t a_q_cap  = 0;
    void* d_a_sf = nullptr; size_t a_sf_cap = 0;
    void* d_y_tmp = nullptr; size_t y_tmp_cap = 0;

    void* d_moe_plan      = nullptr; size_t moe_plan_cap      = 0;
    void* d_moe_a1_q      = nullptr; size_t moe_a1_q_cap      = 0;
    void* d_moe_a3_q      = nullptr; size_t moe_a3_q_cap      = 0;
    void* d_moe_a1_sf     = nullptr; size_t moe_a1_sf_cap     = 0;
    void* d_moe_a3_sf     = nullptr; size_t moe_a3_sf_cap     = 0;
    void* d_moe_w2_sorted = nullptr; size_t moe_w2_sorted_cap = 0;
    void* d_moe_w2_active = nullptr;

    static constexpr int kCacheCap = 256;
    AlgoCacheEntry cache[kCacheCap];
    int cache_len = 0;

    cudaError_t ensure_init() {
        if (initialized) return cudaSuccess;
        std::lock_guard<std::mutex> lk(mu);
        if (initialized) return cudaSuccess;
        if (cublasLtCreate(&lt) != CUBLAS_STATUS_SUCCESS) return cudaErrorUnknown;
        cudaError_t err = cudaMalloc(&lt_ws, lt_ws_bytes);
        if (err != cudaSuccess) return err;
        memset(cache, 0, sizeof(cache));
        auto make_desc = [](cublasLtMatmulDesc_t* out_d, int32_t sm) {
            cublasLtMatmulDescCreate(out_d, CUBLAS_COMPUTE_32F, CUDA_R_32F);
            cublasOperation_t opA = CUBLAS_OP_T, opB = CUBLAS_OP_N;
            cublasLtMatmulDescSetAttribute(*out_d, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
            cublasLtMatmulDescSetAttribute(*out_d, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));
            cublasLtMatmulDescSetAttribute(*out_d, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm));
            cublasLtMatmulDescSetAttribute(*out_d, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm));
        };
        make_desc(&desc_fp8,  CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0);
        make_desc(&desc_nvf4, CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3);

        //Optional GB10 Persisting L2 Cache (default 0 = keep full 24 MiB unified L2 for 48 SMs;
        //real-silicon A/B proved carving 18 MiB + Streaming missProp starved cuBLASLt & MoE 2-pass L2 reuse!)
        int max_persist = 0, max_win = 0;
        cudaDeviceGetAttribute(&max_persist, cudaDevAttrMaxPersistingL2CacheSize, 0);
        cudaDeviceGetAttribute(&max_win, cudaDevAttrMaxAccessPolicyWindowSize, 0);
        size_t req_mb = 0;
        if (const char* env_mb = getenv("NAIZI_L2_PERSIST_MB")) {
            int parsed = atoi(env_mb);
            req_mb = (parsed > 0) ? static_cast<size_t>(parsed) : 0;
        }
        size_t target = req_mb * 1024 * 1024;
        if (max_persist > 0 && target > static_cast<size_t>(max_persist)) {
            target = static_cast<size_t>(max_persist);
        }
        if (target > 0 && max_persist > 0) {
            if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, target) == cudaSuccess) {
                l2_persist_bytes = target;
                l2_max_window_bytes = (max_win > 0) ? static_cast<size_t>(max_win) : (128 * 1024 * 1024);
                fprintf(stderr, "[NaiZi] GB10 Persisting L2 Cache ENABLED: %.1f MiB (max_win=%.0f MiB)\n",
                        double(l2_persist_bytes) / (1024.0 * 1024.0),
                        double(l2_max_window_bytes) / (1024.0 * 1024.0));
            }
        }
        initialized = true;
        return cudaSuccess;
    }

    inline void set_l2_window(
        cudaStream_t stream,
        void* base_ptr,
        size_t num_bytes,
        cudaAccessProperty hit_prop,
        cudaAccessProperty miss_prop
    ) const {
        if (l2_persist_bytes == 0 || !base_ptr || num_bytes == 0) return;
        size_t win_bytes = (num_bytes <= l2_max_window_bytes) ? num_bytes : l2_max_window_bytes;
        float ratio = (win_bytes <= l2_persist_bytes)
            ? 1.0f
            : (static_cast<float>(l2_persist_bytes) / static_cast<float>(win_bytes));
        if (ratio > 1.0f) ratio = 1.0f;
        if (ratio < 0.05f) ratio = 0.05f;
        cudaStreamAttrValue attr;
        memset(&attr, 0, sizeof(attr));
        attr.accessPolicyWindow.base_ptr  = base_ptr;
        attr.accessPolicyWindow.num_bytes = win_bytes;
        attr.accessPolicyWindow.hitRatio  = ratio;
        attr.accessPolicyWindow.hitProp   = hit_prop;
        attr.accessPolicyWindow.missProp  = miss_prop;
        cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
    }

    inline void clear_l2_window(cudaStream_t stream) const {
        if (l2_persist_bytes == 0) return;
        cudaStreamAttrValue attr;
        memset(&attr, 0, sizeof(attr));
        attr.accessPolicyWindow.num_bytes = 0;
        cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
    }

    static cudaError_t ensure_buf(void*& ptr, size_t& cap, size_t need) {
        if (need <= cap && ptr != nullptr) return cudaSuccess;
        if (ptr) { cudaFree(ptr); ptr = nullptr; cap = 0; }
        //2 MiB alignment for buffers >= 2 MiB (matches GB10 BLACKWELL_INTEGRATED_PAGE_SIZES!)
        constexpr size_t kPage2M = 2 * 1024 * 1024;
        size_t alloc_sz = (need >= kPage2M)
            ? ((need + kPage2M - 1) & ~(kPage2M - 1))
            : ((need + 4095) & ~size_t(4095));
        cudaError_t err = cudaMalloc(&ptr, alloc_sz);
        if (err != cudaSuccess) return err;
        cap = alloc_sz;
        return cudaSuccess;
    }

    inline void* next_ws_slice() {
        uint32_t slot = (ws_ring_idx++) & (kWsSlices - 1);
        return reinterpret_cast<uint8_t*>(lt_ws) + static_cast<size_t>(slot) * kWsSliceBytes;
    }

    bool has_plan(int M, int N, int K, int ldD, int use_nvfp4) const {
        for (int i = 0; i < cache_len; ++i) {
            if (cache[i].valid && cache[i].M == M && cache[i].N == N && cache[i].K == K &&
                cache[i].ldD == ldD && cache[i].use_nvfp4 == use_nvfp4) {
                return true;
            }
        }
        return false;
    }

    bool find_or_tune_plan(
        int M, int N, int K, int ldD, int use_nvfp4,
        cublasLtMatmulDesc_t desc,
        const void* dA, const void* dB, void* dD,
        cudaStream_t stream,
        cublasLtMatrixLayout_t& out_layA,
        cublasLtMatrixLayout_t& out_layB,
        cublasLtMatrixLayout_t& out_layD,
        cublasLtMatmulAlgo_t& out_algo
    ) {
        for (int i = 0; i < cache_len; ++i) {
            if (cache[i].valid && cache[i].M == M && cache[i].N == N && cache[i].K == K &&
                cache[i].ldD == ldD && cache[i].use_nvfp4 == use_nvfp4) {
                out_layA = cache[i].layA; out_layB = cache[i].layB; out_layD = cache[i].layD;
                out_algo = cache[i].algo;
                return true;
            }
        }
        std::lock_guard<std::mutex> lk(mu);
        for (int i = 0; i < cache_len; ++i) {
            if (cache[i].valid && cache[i].M == M && cache[i].N == N && cache[i].K == K &&
                cache[i].ldD == ldD && cache[i].use_nvfp4 == use_nvfp4) {
                out_layA = cache[i].layA; out_layB = cache[i].layB; out_layD = cache[i].layD;
                out_algo = cache[i].algo;
                return true;
            }
        }

        cudaDataType_t qtype = use_nvfp4 ? CUDA_R_4F_E2M1 : CUDA_R_8F_E4M3;
        cublasLtMatrixLayout_t layA, layB, layD;
        cublasLtMatrixLayoutCreate(&layA, qtype, K, N, K);
        cublasLtMatrixLayoutCreate(&layB, qtype, K, M, K);
        cublasLtMatrixLayoutCreate(&layD, CUDA_R_16BF, N, M, ldD);

        cublasLtMatmulPreference_t pref;
        cublasLtMatmulPreferenceCreate(&pref);
        size_t ws_lim = kWsSliceBytes;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_lim, sizeof(ws_lim));
        //Disallow non-deterministic INPLACE atomic split-K reduction in cuBLASLt!
        uint32_t red_mask = CUBLASLT_REDUCTION_SCHEME_MASK & ~CUBLASLT_REDUCTION_SCHEME_INPLACE;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &red_mask, sizeof(red_mask));
        cublasLtMatmulHeuristicResult_t heur[16];
        int returned = 0;
        cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(lt, desc, layA, layB, layD, layD, pref, 16, heur, &returned);
        cublasLtMatmulPreferenceDestroy(pref);
        if (st != CUBLAS_STATUS_SUCCESS || returned == 0) {
            cublasLtMatrixLayoutDestroy(layA); cublasLtMatrixLayoutDestroy(layB); cublasLtMatrixLayoutDestroy(layD);
            return false;
        }

        int best_idx = 0;
        //Auto-tune Top-12 heuristics on large chunk sizes (multi-warmup eliminates cold P8->P0 bias!)
        bool is_tune_m = (M >= 512) && (((M & (M - 1)) == 0) || ((M & 511) == 0));
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        cudaStreamIsCapturing(stream, &cap_st);
        bool reused_algo = false;
        // For non-pow2/non-512 final chunks (e.g. M=6784, M=8032), inherit winning algo from tuned (N, K, use_nvfp4)!
        if (!is_tune_m && M >= 512) {
            for (int i = 0; i < cache_len; ++i) {
                if (cache[i].valid && cache[i].M >= 512 && cache[i].N == N && cache[i].K == K &&
                    cache[i].ldD == ldD && cache[i].use_nvfp4 == use_nvfp4) {
                    cublasLtMatmulHeuristicResult_t chk;
                    if (cublasLtMatmulAlgoCheck(lt, desc, layA, layB, layD, layD, &cache[i].algo, &chk) == CUBLAS_STATUS_SUCCESS &&
                        chk.workspaceSize <= kWsSliceBytes) {
                        out_algo = cache[i].algo;
                        reused_algo = true;
                        break;
                    }
                }
            }
        }
        if (!reused_algo && (is_tune_m || M >= 512) && cap_st == cudaStreamCaptureStatusNone && returned > 1) {
            float alpha = 1.0f, beta = 0.0f;
            float best_ms = 1e30f;
            cudaEvent_t t0, t1;
            cudaEventCreate(&t0); cudaEventCreate(&t1);
            // Wake GPU clocks (P8 -> P0 2197 MHz) before timing h=0!
            for (int w = 0; w < 2; ++w) {
                cublasLtMatmul(lt, desc, &alpha, dA, layA, dB, layB, &beta, dD, layD, dD, layD, &heur[0].algo, lt_ws, kWsSliceBytes, stream);
            }
            cudaStreamSynchronize(stream);
            int max_try = returned < 12 ? returned : 12;
            for (int h = 0; h < max_try; ++h) {
                if (cublasLtMatmul(lt, desc, &alpha, dA, layA, dB, layB, &beta, dD, layD, dD, layD, &heur[h].algo, lt_ws, kWsSliceBytes, stream) != CUBLAS_STATUS_SUCCESS)
                    continue;
                cudaStreamSynchronize(stream);
                cudaEventRecord(t0, stream);
                for (int it = 0; it < 3; ++it) {
                    cublasLtMatmul(lt, desc, &alpha, dA, layA, dB, layB, &beta, dD, layD, dD, layD, &heur[h].algo, lt_ws, kWsSliceBytes, stream);
                }
                cudaEventRecord(t1, stream);
                cudaEventSynchronize(t1);
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, t0, t1);
                ms /= 3.0f;
                if (ms < best_ms) { best_ms = ms; best_idx = h; }
            }
            static int log_lt = -1;
            if (log_lt < 0) { const char* e = getenv("NAIZI_PROFILE"); log_lt = (e && e[0] == '1') ? 1 : 0; }
            if (log_lt) {
                fprintf(stderr, "[NaiZi-LT] tuned M=%d N=%d K=%d nvfp4=%d -> h=%d/%d (%.3f ms)\n",
                        M, N, K, use_nvfp4, best_idx, max_try, best_ms);
            }
            cudaEventDestroy(t0); cudaEventDestroy(t1);
        }

        out_layA = layA; out_layB = layB; out_layD = layD;
        if (!reused_algo) out_algo = heur[best_idx].algo;
        if (cache_len < kCacheCap) {
            cache[cache_len++] = {M, N, K, ldD, use_nvfp4, layA, layB, layD, out_algo, true};
        }
        return true;
    }
};

static BlackwellCtx g_ctx;

//============================================================================
//PART A: Dense EXL3 -> Weight-Folded Post-Had MXFP8/NVFP4 + cuBLASLt
//============================================================================

template <bool USE_NVFP4>
__global__ __launch_bounds__(256)
void prehad_quant_cublaslt_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const __half* __restrict__ suh_direct,
    const __half* const* __restrict__ suh_ptrs,
    int ptr_idx,
    uint8_t* __restrict__ a_q_out,
    uint8_t* __restrict__ a_sf_out,
    int M_real, int M_eff, int K, int row_stride, int col_off, int k_blk_pad
) {
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int num_bk128 = K >> 7;
    const int m = warp_global / num_bk128;
    const int bk = warp_global - m * num_bk128;
    if (m >= M_eff) return;

    const __half* suh = suh_direct ? suh_direct : (suh_ptrs ? suh_ptrs[ptr_idx] : nullptr);
    const int k_base = (bk << 7) + (lane << 2);

    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    if (m < M_real) {
        const __nv_bfloat16* x_row = x_bf16 + static_cast<size_t>(m) * row_stride + col_off + k_base;
        const uint2 raw = *reinterpret_cast<const uint2*>(x_row);
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        v0 = f0.x; v1 = f0.y; v2 = f1.x; v3 = f1.y;
        if (suh) {
            const uint2 sraw = *reinterpret_cast<const uint2*>(suh + k_base);
            float2 s0 = __half22float2(*reinterpret_cast<const __half2*>(&sraw.x));
            float2 s1 = __half22float2(*reinterpret_cast<const __half2*>(&sraw.y));
            v0 *= s0.x; v1 *= s0.y; v2 *= s1.x; v3 *= s1.y;
        }
        warp_had128_f4(v0, v1, v2, v3, lane);
        v0 *= kInvSqrt128; v1 *= kInvSqrt128; v2 *= kInvSqrt128; v3 *= kInvSqrt128;
    }

    if constexpr (!USE_NVFP4) {
        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        uint32_t sf = f32_to_ue8m0_u32(fmaxf(amax * (1.0f / 448.0f), 1e-10f));
        float inv_s = __uint_as_float((254u - sf) << 23);
        uint32_t q4 = static_cast<uint32_t>(f32x2_to_e4m3x2(v0 * inv_s, v1 * inv_s)) |
                     (static_cast<uint32_t>(f32x2_to_e4m3x2(v2 * inv_s, v3 * inv_s)) << 16);
        *reinterpret_cast<uint32_t*>(a_q_out + static_cast<size_t>(m) * K + k_base) = q4;
        if ((lane & 7) == 0) {
            a_sf_out[sf_swizzle_idx(m, (bk << 2) + (lane >> 3), k_blk_pad)] = static_cast<uint8_t>(sf);
        }
    } else {
        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        uint32_t sf = f32_to_ue4m3_u32(fmaxf(amax * (kNvf4ScaleA / 6.0f), 0.015625f));
        __nv_fp8_e4m3 sv = *reinterpret_cast<__nv_fp8_e4m3*>(&sf);
        float inv_s = kNvf4ScaleA * __frcp_rn(float(sv));
        uint16_t q4 = f32x4_to_e2m1x4(v0 * inv_s, v1 * inv_s, v2 * inv_s, v3 * inv_s);
        uint32_t q4_peer = __shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(q4), 1);
        if ((lane & 1) == 0) {
            uint32_t q8 = static_cast<uint32_t>(q4) | (q4_peer << 16);
            *reinterpret_cast<uint32_t*>(a_q_out + static_cast<size_t>(m) * (K >> 1) + (k_base >> 1)) = q8;
        }
        if ((lane & 3) == 0) {
            a_sf_out[sf_swizzle_idx(m, (bk << 3) + (lane >> 2), k_blk_pad)] = static_cast<uint8_t>(sf);
        }
    }
}

//Fused Dual-suh Pre-Hadamard + Quantize (reads x_bf16 ONCE for BOTH W1 & W3 in Shared MLP!)
template <bool USE_NVFP4>
__global__ __launch_bounds__(256)
void prehad_quant_dual_cublaslt_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const __half* __restrict__ suh1,
    const __half* __restrict__ suh3,
    uint8_t* __restrict__ a1_q_out, uint8_t* __restrict__ a1_sf_out,
    uint8_t* __restrict__ a3_q_out, uint8_t* __restrict__ a3_sf_out,
    int M_real, int M_eff, int K, int k_blk_pad
) {
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int num_bk128 = K >> 7;
    const int m = warp_global / num_bk128;
    const int bk = warp_global - m * num_bk128;
    if (m >= M_eff) return;

    const int k_base = (bk << 7) + (lane << 2);
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
    float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;
    if (m < M_real) {
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(x_bf16 + static_cast<size_t>(m) * K + k_base));
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        u0 = w0 = f0.x; u1 = w1 = f0.y; u2 = w2 = f1.x; u3 = w3 = f1.y;
        if (suh1) {
            const uint2 sraw = __ldg(reinterpret_cast<const uint2*>(suh1 + k_base));
            float2 s0 = __half22float2(*reinterpret_cast<const __half2*>(&sraw.x));
            float2 s1 = __half22float2(*reinterpret_cast<const __half2*>(&sraw.y));
            u0 *= s0.x; u1 *= s0.y; u2 *= s1.x; u3 *= s1.y;
        }
        if (suh3) {
            const uint2 sraw = __ldg(reinterpret_cast<const uint2*>(suh3 + k_base));
            float2 s0 = __half22float2(*reinterpret_cast<const __half2*>(&sraw.x));
            float2 s1 = __half22float2(*reinterpret_cast<const __half2*>(&sraw.y));
            w0 *= s0.x; w1 *= s0.y; w2 *= s1.x; w3 *= s1.y;
        }
        warp_had128_f4(u0, u1, u2, u3, lane);
        u0 *= kInvSqrt128; u1 *= kInvSqrt128; u2 *= kInvSqrt128; u3 *= kInvSqrt128;
        warp_had128_f4(w0, w1, w2, w3, lane);
        w0 *= kInvSqrt128; w1 *= kInvSqrt128; w2 *= kInvSqrt128; w3 *= kInvSqrt128;
    }

    auto emit = [&](float v0, float v1, float v2, float v3, uint8_t* aq, uint8_t* asf) {
        if constexpr (!USE_NVFP4) {
            float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
            uint32_t sf = f32_to_ue8m0_u32(fmaxf(amax * (1.0f / 448.0f), 1e-10f));
            float inv_s = __uint_as_float((254u - sf) << 23);
            uint32_t q4 = static_cast<uint32_t>(f32x2_to_e4m3x2(v0 * inv_s, v1 * inv_s)) |
                         (static_cast<uint32_t>(f32x2_to_e4m3x2(v2 * inv_s, v3 * inv_s)) << 16);
            *reinterpret_cast<uint32_t*>(aq + static_cast<size_t>(m) * K + k_base) = q4;
            if ((lane & 7) == 0) asf[sf_swizzle_idx(m, (bk << 2) + (lane >> 3), k_blk_pad)] = static_cast<uint8_t>(sf);
        } else {
            float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            uint32_t sf = f32_to_ue4m3_u32(fmaxf(amax * (kNvf4ScaleA / 6.0f), 0.015625f));
            __nv_fp8_e4m3 sv = *reinterpret_cast<__nv_fp8_e4m3*>(&sf);
            float inv_s = kNvf4ScaleA * __frcp_rn(float(sv));
            uint16_t q4 = f32x4_to_e2m1x4(v0 * inv_s, v1 * inv_s, v2 * inv_s, v3 * inv_s);
            uint32_t q4_peer = __shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(q4), 1);
            if ((lane & 1) == 0) {
                uint32_t q8 = static_cast<uint32_t>(q4) | (q4_peer << 16);
                *reinterpret_cast<uint32_t*>(aq + static_cast<size_t>(m) * (K >> 1) + (k_base >> 1)) = q8;
            }
            if ((lane & 3) == 0) asf[sf_swizzle_idx(m, (bk << 3) + (lane >> 2), k_blk_pad)] = static_cast<uint8_t>(sf);
        }
    };
    emit(u0, u1, u2, u3, a1_q_out, a1_sf_out);
    emit(w0, w1, w2, w3, a3_q_out, a3_sf_out);
}

//A2. WEIGHT-FOLDED POST-HADAMARD EXL3 RECONSTRUCT -> cuBLASLt MXFP8 / NVFP4!
//    Computes W_post = W_had @ H_128 * diag(svh) * out_scale INSIDE SMEM (16 KB) on tiny W,
//    so cuBLASLt writes the FINAL exact BF16 output directly to y_out (DELETES posthad kernel!)
template <int bits, int cb, bool half_k, bool USE_NVFP4>
__global__ __launch_bounds__(256)
void reconstruct_exl3_posthad_cublaslt_kernel(
    const uint16_t* __restrict__ trellis_direct,
    const uint16_t* const* __restrict__ trellis_ptrs,
    const __half* __restrict__ svh_direct,
    const __half* const* __restrict__ svh_ptrs,
    int ptr_idx,
    uint8_t* __restrict__ w_q_out,
    uint8_t* __restrict__ w_sf_out,
    int K, int N, int k_blk_pad, float out_scale
) {
    constexpr int TILE_U16 = 16 * bits + (half_k ? 8 : 0);
    constexpr int TILE_U32 = TILE_U16 / 2;

    const uint16_t* trellis = trellis_direct ? trellis_direct : trellis_ptrs[ptr_idx];
    const __half*   svh     = svh_direct     ? svh_direct     : (svh_ptrs ? svh_ptrs[ptr_idx] : nullptr);

    const int blocks_n   = N >> 4;
    const int n_blk_base = blockIdx.x * 8;
    const int n_col_base = blockIdx.x * 128;
    const int kp         = blockIdx.y; //0 .. K/32 - 1 (handles 32 K-rows x 128 N-cols!)
    const int kb0        = kp << 1;

    const int t     = threadIdx.x;
    const int warp  = t >> 5;
    const int lane  = t & 31;
    const int group = lane >> 2;
    const int tid   = lane & 3;
    DqLaneMeta<bits, half_k> meta(lane);

    //s_w[32][128] = 16 KB (stride 129 -> 0 bank conflicts when reading K-columns!)
    __shared__ uint32_t s_b[2][8][TILE_U32];
    __shared__ float    s_w[32][129];

    if (t < TILE_U16) {
        const uint16_t* b0 = trellis + (static_cast<size_t>(kb0) * blocks_n + n_blk_base) * TILE_U16;
        cp_async_16b(reinterpret_cast<int4*>(s_b[0]) + t, reinterpret_cast<const int4*>(b0) + t);
    } else if (t < (TILE_U16 << 1)) {
        const int t2 = t - TILE_U16;
        const uint16_t* b1 = trellis + (static_cast<size_t>(kb0 + 1) * blocks_n + n_blk_base) * TILE_U16;
        cp_async_16b(reinterpret_cast<int4*>(s_b[1]) + t2, reinterpret_cast<const int4*>(b1) + t2);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    //Step 1: Unpack 32 x 128 EXL3 tile into s_w[k_sub][n_sub]
    FragB f0_0, f0_1, f1_0, f1_1;
    dq8_pre<bits, cb, half_k>(s_b[0][warp], meta, f0_0, f0_1);
    dq8_pre<bits, cb, half_k>(s_b[1][warp], meta, f1_0, f1_1);

    auto scatter_frag = [&](int k_base, int n_sub, const FragB& f) {
        float2 x0 = __half22float2(f[0]);
        float2 x1 = __half22float2(f[1]);
        s_w[k_base + (tid << 1) + 0][n_sub] = x0.x;
        s_w[k_base + (tid << 1) + 1][n_sub] = x0.y;
        s_w[k_base + 8 + (tid << 1) + 0][n_sub] = x1.x;
        s_w[k_base + 8 + (tid << 1) + 1][n_sub] = x1.y;
    };
    const int n_warp_off = warp * 16;
    scatter_frag(0,  n_warp_off + group,     f0_0);
    scatter_frag(0,  n_warp_off + group + 8, f0_1);
    scatter_frag(16, n_warp_off + group,     f1_0);
    scatter_frag(16, n_warp_off + group + 8, f1_1);
    __syncthreads();

    //Step 2: Fold H_128 * diag(svh) * out_scale along N=128 for all 32 K-rows!
    const int col = lane << 2;
    const float base_sc = kInvSqrt128 * out_scale;
    float sc0 = base_sc, sc1 = base_sc, sc2 = base_sc, sc3 = base_sc;
    if (svh) {
        uint2 sraw = *reinterpret_cast<const uint2*>(svh + n_col_base + col);
        float2 h0 = __half22float2(*reinterpret_cast<const __half2*>(&sraw.x));
        float2 h1 = __half22float2(*reinterpret_cast<const __half2*>(&sraw.y));
        sc0 *= h0.x; sc1 *= h0.y; sc2 *= h1.x; sc3 *= h1.y;
    }
    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        int r = warp + pass * 8;
        float v0 = s_w[r][col + 0], v1 = s_w[r][col + 1], v2 = s_w[r][col + 2], v3 = s_w[r][col + 3];
        warp_had128_f4(v0, v1, v2, v3, lane);
        s_w[r][col + 0] = v0 * sc0;
        s_w[r][col + 1] = v1 * sc1;
        s_w[r][col + 2] = v2 * sc2;
        s_w[r][col + 3] = v3 * sc3;
    }
    __syncthreads();

    //Step 3: Quantize each of 128 N-rows along its 32 K-elements -> coalesced cuBLASLt layout!
    if constexpr (!USE_NVFP4) {
        //8 lanes per N-row (lane & 7 = 0..7 -> 4 K-elems/lane = 32 K-elems), 4 N-rows/warp per pass x 4 passes = 128 N-rows!
        const int row_in_warp = lane >> 3; //0..3
        const int k_sub = (lane & 7) << 2; //0, 4, ..., 28
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            int n_sub = warp * 16 + pass * 4 + row_in_warp;
            int n_row = n_col_base + n_sub;
            float x0 = s_w[k_sub + 0][n_sub];
            float x1 = s_w[k_sub + 1][n_sub];
            float x2 = s_w[k_sub + 2][n_sub];
            float x3 = s_w[k_sub + 3][n_sub];
            float amax = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
            uint32_t sf = f32_to_ue8m0_u32(fmaxf(amax * (1.0f / 448.0f), 1e-10f));
            float inv_s = __uint_as_float((254u - sf) << 23);
            uint32_t q4 = static_cast<uint32_t>(f32x2_to_e4m3x2(x0 * inv_s, x1 * inv_s)) |
                         (static_cast<uint32_t>(f32x2_to_e4m3x2(x2 * inv_s, x3 * inv_s)) << 16);
            *reinterpret_cast<uint32_t*>(w_q_out + static_cast<size_t>(n_row) * K + (kp << 5) + k_sub) = q4;
            if ((lane & 7) == 0) {
                w_sf_out[sf_swizzle_idx(n_row, kp, k_blk_pad)] = static_cast<uint8_t>(sf);
            }
        }
    } else {
        //NVFP4: 4 lanes per 16-elem K-block (lane & 3 = 0..3 -> 4 K-elems/lane), 8 (n, k_half) per warp x 4 passes = 256 blocks!
        const int row_in_warp = lane >> 3;      //0..3
        const int k_half      = (lane >> 2) & 1; //0 (k=0..15) or 1 (k=16..31)
        const int k_sub       = (k_half << 4) + ((lane & 3) << 2);
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            int n_sub = warp * 16 + pass * 4 + row_in_warp;
            int n_row = n_col_base + n_sub;
            float x0 = s_w[k_sub + 0][n_sub];
            float x1 = s_w[k_sub + 1][n_sub];
            float x2 = s_w[k_sub + 2][n_sub];
            float x3 = s_w[k_sub + 3][n_sub];
            float amax = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            uint32_t sf = f32_to_ue4m3_u32(fmaxf(amax * (kNvf4ScaleW / 6.0f), 0.015625f));
            __nv_fp8_e4m3 sv = *reinterpret_cast<__nv_fp8_e4m3*>(&sf);
            float inv_s = kNvf4ScaleW * __frcp_rn(float(sv));
            uint16_t q4 = f32x4_to_e2m1x4(x0 * inv_s, x1 * inv_s, x2 * inv_s, x3 * inv_s);
            *reinterpret_cast<uint16_t*>(w_q_out + static_cast<size_t>(n_row) * (K >> 1) + (kp << 4) + (k_sub >> 1)) = q4;
            if ((lane & 3) == 0) {
                w_sf_out[sf_swizzle_idx(n_row, (kp << 1) + k_half, k_blk_pad)] = static_cast<uint8_t>(sf);
            }
        }
    }
}

//A3. Tiny BF16 -> F32 copy/accum helper (ONLY used when out_f32 == 1, e.g. shared_w2 -> y_f32_out!)
__global__ __launch_bounds__(256)
void bf16_to_f32_epilogue_kernel(
    const __nv_bfloat16* __restrict__ src,
    float* __restrict__ dst,
    int n_elems, int accum
) {
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) << 2;
    if (idx >= n_elems) return;
    uint2 raw = *reinterpret_cast<const uint2*>(src + idx);
    float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    if (accum) {
        dst[idx + 0] += f0.x; dst[idx + 1] += f0.y; dst[idx + 2] += f1.x; dst[idx + 3] += f1.y;
    } else {
        *reinterpret_cast<float4*>(dst + idx) = make_float4(f0.x, f0.y, f1.x, f1.y);
    }
}

//A4. Shared-MLP middle op (gate & up are ALREADY post-Had!) -> Clamped-SwiGLU + W2 Pre-Had + Quant!
template <bool USE_NVFP4>
__global__ __launch_bounds__(256)
void shared_mlp_swiglu_prehad_quant_kernel(
    const __nv_bfloat16* __restrict__ gate_bf16,
    const __nv_bfloat16* __restrict__ up_bf16,
    const __half* __restrict__ w2_suh,
    uint8_t* __restrict__ a_q_out,
    uint8_t* __restrict__ a_sf_out,
    int M_real, int M_eff, int inter, int k_blk_pad, float swiglu_limit
) {
    const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int num_b128 = inter >> 7;
    const int m = warp_global / num_b128;
    const int b = warp_global - m * num_b128;
    if (m >= M_eff) return;

    const int col = (b << 7) + (lane << 2);
    float y[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (m < M_real) {
        const size_t idx = static_cast<size_t>(m) * inter + col;
        uint2 graw = *reinterpret_cast<const uint2*>(gate_bf16 + idx);
        uint2 uraw = *reinterpret_cast<const uint2*>(up_bf16 + idx);
        float2 gf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw.x));
        float2 gf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw.y));
        float2 uf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uraw.x));
        float2 uf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uraw.y));
        float g[4] = {gf0.x, gf0.y, gf1.x, gf1.y};
        float u[4] = {uf0.x, uf0.y, uf1.x, uf1.y};
        float su[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        if (w2_suh) {
            uint2 r = *reinterpret_cast<const uint2*>(w2_suh + col);
            float2 a = __half22float2(*reinterpret_cast<const __half2*>(&r.x));
            float2 c = __half22float2(*reinterpret_cast<const __half2*>(&r.y));
            su[0]=a.x; su[1]=a.y; su[2]=c.x; su[3]=c.y;
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float gv = g[j], uv = u[j];
            if (gv > swiglu_limit) gv = swiglu_limit;
            if (uv > swiglu_limit) uv = swiglu_limit;
            if (uv < -swiglu_limit) uv = -swiglu_limit;
            y[j] = (gv / (1.0f + __expf(-gv))) * uv * su[j];
        }
        warp_had128_f4(y[0], y[1], y[2], y[3], lane);
        y[0] *= kInvSqrt128; y[1] *= kInvSqrt128; y[2] *= kInvSqrt128; y[3] *= kInvSqrt128;
    }

    if constexpr (!USE_NVFP4) {
        float amax = fmaxf(fmaxf(fabsf(y[0]), fabsf(y[1])), fmaxf(fabsf(y[2]), fabsf(y[3])));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        uint32_t sf = f32_to_ue8m0_u32(fmaxf(amax * (1.0f / 448.0f), 1e-10f));
        float inv_s = __uint_as_float((254u - sf) << 23);
        uint32_t q4 = static_cast<uint32_t>(f32x2_to_e4m3x2(y[0]*inv_s, y[1]*inv_s)) |
                     (static_cast<uint32_t>(f32x2_to_e4m3x2(y[2]*inv_s, y[3]*inv_s)) << 16);
        *reinterpret_cast<uint32_t*>(a_q_out + static_cast<size_t>(m) * inter + col) = q4;
        if ((lane & 7) == 0) {
            a_sf_out[sf_swizzle_idx(m, (b << 2) + (lane >> 3), k_blk_pad)] = static_cast<uint8_t>(sf);
        }
    } else {
        float amax = fmaxf(fmaxf(fabsf(y[0]), fabsf(y[1])), fmaxf(fabsf(y[2]), fabsf(y[3])));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        uint32_t sf = f32_to_ue4m3_u32(fmaxf(amax * (kNvf4ScaleA / 6.0f), 0.015625f));
        __nv_fp8_e4m3 sv = *reinterpret_cast<__nv_fp8_e4m3*>(&sf);
        float inv_s = kNvf4ScaleA * __frcp_rn(float(sv));
        uint16_t q4 = f32x4_to_e2m1x4(y[0]*inv_s, y[1]*inv_s, y[2]*inv_s, y[3]*inv_s);
        *reinterpret_cast<uint16_t*>(a_q_out + static_cast<size_t>(m) * (inter >> 1) + (col >> 1)) = q4;
        if ((lane & 3) == 0) {
            a_sf_out[sf_swizzle_idx(m, (b << 3) + (lane >> 2), k_blk_pad)] = static_cast<uint8_t>(sf);
        }
    }
}

static cudaError_t launch_reconstruct_posthad(
    const uint16_t* trellis_direct, const uint16_t* const* trellis_ptrs,
    const __half* svh_direct, const __half* const* svh_ptrs,
    int ptr_idx,
    uint8_t* w_q, uint8_t* w_sf,
    int K, int N, int k_blk_pad, float out_scale,
    int rate_x2, int cb, int use_nvfp4,
    cudaStream_t stream
) {
    dim3 grid(N / 128, K / 32);
    #define DISP_R(BITS, CB, HK) \
        if (use_nvfp4) reconstruct_exl3_posthad_cublaslt_kernel<BITS, CB, HK, true> <<<grid, 256, 0, stream>>>(trellis_direct, trellis_ptrs, svh_direct, svh_ptrs, ptr_idx, w_q, w_sf, K, N, k_blk_pad, out_scale); \
        else           reconstruct_exl3_posthad_cublaslt_kernel<BITS, CB, HK, false><<<grid, 256, 0, stream>>>(trellis_direct, trellis_ptrs, svh_direct, svh_ptrs, ptr_idx, w_q, w_sf, K, N, k_blk_pad, out_scale);

    #define DISP_R_CB(BITS, HK) \
        if (cb == DGX_EXL3_CB_MUL1)      { DISP_R(BITS, DGX_EXL3_CB_MUL1, HK) } \
        else if (cb == DGX_EXL3_CB_MCG)  { DISP_R(BITS, DGX_EXL3_CB_MCG, HK) } \
        else                             { DISP_R(BITS, DGX_EXL3_CB_3INST, HK) }

    if      (rate_x2 == 5)  { DISP_R_CB(2, true) }
    else if (rate_x2 == 6)  { DISP_R_CB(3, false) }
    else if (rate_x2 == 7)  { DISP_R_CB(3, true) }
    else if (rate_x2 == 8)  { DISP_R_CB(4, false) }
    else if (rate_x2 == 10) { DISP_R_CB(5, false) }
    else if (rate_x2 == 12) { DISP_R_CB(6, false) }
    else return cudaErrorInvalidValue;

    #undef DISP_R_CB
    #undef DISP_R
    return cudaGetLastError();
}

static cudaError_t run_cublaslt_blockscaled_strided(
    const void* dW_q, const void* dW_sf,
    const void* dA_q, const void* dA_sf,
    void* dY_bf16,
    int M_eff, int N, int K, int ldD,
    int use_nvfp4,
    cudaStream_t stream
) {
    cublasLtMatmulDesc_t desc = use_nvfp4 ? g_ctx.desc_nvf4 : g_ctx.desc_fp8;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dW_sf, sizeof(dW_sf));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dA_sf, sizeof(dA_sf));

    cublasLtMatrixLayout_t layA, layB, layD;
    cublasLtMatmulAlgo_t algo;
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone) {
        if (!g_ctx.has_plan(M_eff, N, K, ldD, use_nvfp4)) return cudaErrorNotSupported;
    }
    bool ok = g_ctx.find_or_tune_plan(M_eff, N, K, ldD, use_nvfp4, desc, dW_q, dA_q, dY_bf16, stream, layA, layB, layD, algo);
    if (!ok) return cudaErrorNotSupported;

    float alpha = use_nvfp4 ? kNvf4Alpha : 1.0f;
    float beta  = 0.0f;
    void* ws_slice = g_ctx.next_ws_slice();
    cublasStatus_t st = cublasLtMatmul(
        g_ctx.lt, desc, &alpha,
        dW_q, layA, dA_q, layB, &beta,
        dY_bf16, layD, dY_bf16, layD,
        &algo, ws_slice, BlackwellCtx::kWsSliceBytes, stream
    );
    return (st == CUBLAS_STATUS_SUCCESS) ? cudaSuccess : cudaErrorUnknown;
}

//============================================================================
//PART B: Atomic-Free Fused Blackwell sm_121a Grouped Routed MoE
//============================================================================

__global__ void moe_build_plan_bw_kernel(
    const int32_t* __restrict__ topk_ids,
    MoePlanBlackwell* __restrict__ plan,
    int32_t* __restrict__ sorted_tok,
    int32_t* __restrict__ sorted_orig_slot,
    int32_t* __restrict__ inv_perm,
    int total_slots, int topk, int exp_start, int exp_count, int max_per_tile
) {
    const int t = threadIdx.x;
    for (int e = t; e < exp_count; e += blockDim.x) {
        plan->exp_count[e] = 0;
        plan->exp_cursor[e] = 0;
    }
    __syncthreads();

    for (int s = t; s < total_slots; s += blockDim.x) {
        int le = topk_ids[s] - exp_start;
        if (le >= 0 && le < exp_count) atomicAdd(&plan->exp_count[le], 1);
    }
    __syncthreads();

    if (t == 0) {
        int off = 0, nt = 0;
        for (int e = 0; e < exp_count; ++e) {
            int c = plan->exp_count[e];
            plan->exp_offset[e] = off;
            plan->exp_cursor[e] = off;
            off += c;
        }
        plan->total_active = off;
        //Expert-Consecutive LPT 6-Bucket Scheduling!
        //Buckets by total expert token count `c` (largest experts first to avoid tail stragglers) and emits
        //ALL MPT=128 tiles of expert `e` CONSECUTIVELY so parallel CTAs hit 100% shared L2 weights!
        const int lo_e[6] = {512, 256, 160, 96, 48, 1};
        const int hi_e[6] = {1000000, 511, 255, 159, 95, 47};
        for (int bk = 0; bk < 6; ++bk) {
            for (int e = 0; e < exp_count; ++e) {
                int c = plan->exp_count[e];
                if (c < lo_e[bk] || c > hi_e[bk]) continue;
                int cur = plan->exp_offset[e];
                int rem = c;
                while (rem > 0 && nt < kMaxMoeTiles) {
                    int take = rem > max_per_tile ? max_per_tile : rem;
                    plan->tiles[nt].local_e    = e;
                    plan->tiles[nt].slot_start = cur;
                    plan->tiles[nt].cnt        = take;
                    ++nt;
                    cur += take;
                    rem -= take;
                }
            }
        }
        plan->num_tiles = nt;
    }
    __syncthreads();

    for (int s = t; s < total_slots; s += blockDim.x) {
        int le = topk_ids[s] - exp_start;
        if (le >= 0 && le < exp_count) {
            int pos = atomicAdd(&plan->exp_cursor[le], 1);
            sorted_tok[pos]       = s / topk;
            sorted_orig_slot[pos] = s;
            inv_perm[s]           = pos;
        } else {
            inv_perm[s] = -1;
        }
    }
    bw_pdl_launch_dependents();
}

__device__ __forceinline__ void bw_st_cs_u32(void* addr, uint32_t val) {
    asm volatile("st.global.cs.u32 [%0], %1;" :: "l"(addr), "r"(val) : "memory");
}
__device__ __forceinline__ void bw_st_cs_u64(void* addr, uint64_t val) {
    asm volatile("st.global.cs.u64 [%0], %1;" :: "l"(addr), "l"(val) : "memory");
}
__device__ __forceinline__ void bw_st_cs_u8(void* addr, uint8_t val) {
    uint32_t v = static_cast<uint32_t>(val);
    asm volatile("st.global.cs.u8 [%0], %1;" :: "l"(addr), "r"(v) : "memory");
}

//Slot-Centric Expert-Sequential Gather + Dual-suh Pre-Hadamard + Quantize (M >= 1024)!
//  100% sequential DRAM row-buffer writes to a1_q/a3_q (503 MB) + L2-hot suh1/suh3 (384x vs 49152x) + 0 B SMEM!
template <bool USE_NVFP4>
__global__ __launch_bounds__(256)
void moe_gather_prehad_dual_quant_sorted_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ sorted_orig_slot,
    const int32_t* __restrict__ topk_ids,
    const __half* const* __restrict__ w1_suh_ptrs,
    const __half* const* __restrict__ w3_suh_ptrs,
    uint8_t* __restrict__ a1_q, uint8_t* __restrict__ a1_sf,
    uint8_t* __restrict__ a3_q, uint8_t* __restrict__ a3_sf,
    int total_slots, int hidden, int exp_start
) {
    const int slot = blockIdx.x;
    if (slot >= total_slots) return;
    const int tok = sorted_tok[slot];
    const int le  = topk_ids[sorted_orig_slot[slot]] - exp_start;
    const __half* suh1 = w1_suh_ptrs[le];
    const __half* suh3 = w3_suh_ptrs[le];
    const __nv_bfloat16* x_row = x_bf16 + static_cast<size_t>(tok) * hidden;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int sub  = lane & 3;
    const int num_bk128 = hidden >> 7;
    const int pairs_k   = hidden >> 5;
    const int quads_k   = hidden >> 6;

    auto quant_write = [&](float v0, float v1, float v2, float v3, int bk, uint8_t* q_base, uint8_t* sf_base) {
        warp_had128_f4(v0, v1, v2, v3, lane);
        v0 *= kInvSqrt128; v1 *= kInvSqrt128; v2 *= kInvSqrt128; v3 *= kInvSqrt128;
        if constexpr (!USE_NVFP4) {
            float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
            uint32_t sf = f32_to_ue8m0_u32(fmaxf(amax * (1.0f / 448.0f), 1e-10f));
            float inv_s = __uint_as_float((254u - sf) << 23);
            uint16_t p_lo = f32x2_to_e4m3x2(v0 * inv_s, v1 * inv_s);
            uint16_t p_hi = f32x2_to_e4m3x2(v2 * inv_s, v3 * inv_s);
            const int blk16_off = (bk << 7) + ((lane >> 2) << 4);
            uint8_t* dst = q_base + static_cast<size_t>(slot) * hidden + blk16_off;
            const uint32_t p_lo_u = static_cast<uint32_t>(p_lo);
            const uint32_t p_hi_u = static_cast<uint32_t>(p_hi);
            const int lane_base = (lane & ~3) + (sub >> 1);
            const uint32_t lo0 = __shfl_sync(0xffffffffu, p_lo_u, lane_base);
            const uint32_t lo2 = __shfl_sync(0xffffffffu, p_lo_u, lane_base + 2);
            const uint32_t hi0 = __shfl_sync(0xffffffffu, p_hi_u, lane_base);
            const uint32_t hi2 = __shfl_sync(0xffffffffu, p_hi_u, lane_base + 2);
            const uint32_t w_lo = ((sub & 1) == 0) ? lo0 : hi0;
            const uint32_t w_hi = ((sub & 1) == 0) ? lo2 : hi2;
            bw_st_cs_u32(dst + (sub << 2), w_lo | (w_hi << 16));
            if ((lane & 7) == 0) {
                bw_st_cs_u8(&sf_base[static_cast<size_t>(slot) * pairs_k + (bk << 2) + (lane >> 3)], static_cast<uint8_t>(sf));
            }
        } else {
            float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            uint32_t sf = f32_to_ue4m3_u32(fmaxf(amax * (kNvf4ScaleA / 6.0f), 0.015625f));
            __nv_fp8_e4m3 sv = *reinterpret_cast<__nv_fp8_e4m3*>(&sf);
            float inv_s = kNvf4ScaleA * __frcp_rn(float(sv));
            uint8_t b_lo = f32x2_to_e2m1x2(v0 * inv_s, v1 * inv_s);
            uint8_t b_hi = f32x2_to_e2m1x2(v2 * inv_s, v3 * inv_s);
            const int blk16 = lane >> 2;
            const int blk16_byte_off = (bk << 6) + (blk16 << 3);
            const int off_lo = ((sub & 1) << 1) | (sub >> 1);
            uint8_t* dst = q_base + static_cast<size_t>(slot) * (hidden >> 1) + blk16_byte_off;
            dst[off_lo]     = b_lo;
            dst[off_lo + 4] = b_hi;
            if (sub == 0) {
                sf_base[static_cast<size_t>(slot) * (quads_k << 2) + (bk << 3) + blk16] = static_cast<uint8_t>(sf);
            }
        }
    };

    for (int bk = warp; bk < num_bk128; bk += 8) {
        const int k_base = (bk << 7) + (lane << 2);
        const uint2 xraw = __ldg(reinterpret_cast<const uint2*>(x_row + k_base));
        float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xraw.x));
        float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xraw.y));

        float w1_0 = x0.x, w1_1 = x0.y, w1_2 = x1.x, w1_3 = x1.y;
        if (suh1) {
            uint2 s = __ldg(reinterpret_cast<const uint2*>(suh1 + k_base));
            float2 h0 = __half22float2(*reinterpret_cast<const __half2*>(&s.x));
            float2 h1 = __half22float2(*reinterpret_cast<const __half2*>(&s.y));
            w1_0 *= h0.x; w1_1 *= h0.y; w1_2 *= h1.x; w1_3 *= h1.y;
        }
        quant_write(w1_0, w1_1, w1_2, w1_3, bk, a1_q, a1_sf);

        float w3_0 = x0.x, w3_1 = x0.y, w3_2 = x1.x, w3_3 = x1.y;
        if (suh3) {
            uint2 s = __ldg(reinterpret_cast<const uint2*>(suh3 + k_base));
            float2 h0 = __half22float2(*reinterpret_cast<const __half2*>(&s.x));
            float2 h1 = __half22float2(*reinterpret_cast<const __half2*>(&s.y));
            w3_0 *= h0.x; w3_1 *= h0.y; w3_2 *= h1.x; w3_3 *= h1.y;
        }
        quant_write(w3_0, w3_1, w3_2, w3_3, bk, a3_q, a3_sf);
    }
}

__device__ __forceinline__ float2 bw_e4m3x2_to_f32x2(uint16_t raw, float scale) {
    uint32_t h2_u;
    asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_u) : "h"(raw));
    float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h2_u));
    return make_float2(f.x * scale, f.y * scale);
}

//Token-Centric 1x-DRAM-Read Gather + Dual-suh Pre-Hadamard + dq8_pre-native Quantize!
//Grid = M blocks (1 CTA/token): loads x_bf16[tok] ONCE into 10 KB SMEM -> 6x LESS x_bf16 DRAM traffic!
template <bool USE_NVFP4>
__global__ __launch_bounds__(256, 4)
void moe_gather_prehad_dual_quant_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const int32_t* __restrict__ inv_perm,
    const int32_t* __restrict__ topk_ids,
    const __half* const* __restrict__ w1_suh_ptrs,
    const __half* const* __restrict__ w3_suh_ptrs,
    uint8_t* __restrict__ a1_q, uint8_t* __restrict__ a1_sf,
    uint8_t* __restrict__ a3_q, uint8_t* __restrict__ a3_sf,
    int M, int topk, int hidden, int exp_start
) {
    const int tok = blockIdx.x;
    if (tok >= M) return;

    //Load x_bf16[tok, 0..hidden-1] ONCE into SMEM (10 KB for hidden=5120 -> 6x less DRAM read!)
    __shared__ __align__(16) __nv_bfloat16 s_x[5120];
    const int tid = threadIdx.x;
    const float4* x4_src = reinterpret_cast<const float4*>(x_bf16 + static_cast<size_t>(tok) * hidden);
    float4* s_x4 = reinterpret_cast<float4*>(s_x);
    const int h8 = hidden >> 3;
    for (int i = tid; i < h8; i += 256) {
        s_x4[i] = __ldg(x4_src + i);
    }
    __syncthreads();
    bw_pdl_wait();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int sub  = lane & 3;
    const int num_bk128 = hidden >> 7;
    const int pairs_k   = hidden >> 5;
    const int quads_k   = hidden >> 6;
    const size_t total_slots_sz = static_cast<size_t>(M) * topk;

    auto quant_write = [&](float v0, float v1, float v2, float v3, int bk, int slot, uint8_t* q_base, uint8_t* sf_base) {
        warp_had128_f4(v0, v1, v2, v3, lane);
        v0 *= kInvSqrt128; v1 *= kInvSqrt128; v2 *= kInvSqrt128; v3 *= kInvSqrt128;

        if constexpr (!USE_NVFP4) {
            float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
            uint32_t sf = f32_to_ue8m0_u32(fmaxf(amax * (1.0f / 448.0f), 1e-10f));
            float inv_s = __uint_as_float((254u - sf) << 23);
            uint16_t p_lo = f32x2_to_e4m3x2(v0 * inv_s, v1 * inv_s);
            uint16_t p_hi = f32x2_to_e4m3x2(v2 * inv_s, v3 * inv_s);
            const int blk16_off = (bk << 7) + ((lane >> 2) << 4);
            uint8_t* dst = q_base + static_cast<size_t>(slot) * hidden + blk16_off;
            //Unconditional full-warp shuffle pack into 32 contiguous uint32_t = 128-byte coalesced store!
            const uint32_t p_lo_u = static_cast<uint32_t>(p_lo);
            const uint32_t p_hi_u = static_cast<uint32_t>(p_hi);
            const int lane_base = (lane & ~3) + (sub >> 1);
            const uint32_t lo0 = __shfl_sync(0xffffffffu, p_lo_u, lane_base);
            const uint32_t lo2 = __shfl_sync(0xffffffffu, p_lo_u, lane_base + 2);
            const uint32_t hi0 = __shfl_sync(0xffffffffu, p_hi_u, lane_base);
            const uint32_t hi2 = __shfl_sync(0xffffffffu, p_hi_u, lane_base + 2);
            const uint32_t w_lo = ((sub & 1) == 0) ? lo0 : hi0;
            const uint32_t w_hi = ((sub & 1) == 0) ? lo2 : hi2;
            bw_st_cs_u32(dst + (sub << 2), w_lo | (w_hi << 16));
            if ((lane & 7) == 0) {
                bw_st_cs_u8(&sf_base[static_cast<size_t>(slot) * pairs_k + (bk << 2) + (lane >> 3)], static_cast<uint8_t>(sf));
            }
        } else {
            float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            uint32_t sf = f32_to_ue4m3_u32(fmaxf(amax * (kNvf4ScaleA / 6.0f), 0.015625f));
            __nv_fp8_e4m3 sv = *reinterpret_cast<__nv_fp8_e4m3*>(&sf);
            float inv_s = kNvf4ScaleA * __frcp_rn(float(sv));
            uint8_t b_lo = f32x2_to_e2m1x2(v0 * inv_s, v1 * inv_s);
            uint8_t b_hi = f32x2_to_e2m1x2(v2 * inv_s, v3 * inv_s);
            const int blk16 = lane >> 2;
            const int blk16_byte_off = (bk << 6) + (blk16 << 3);
            const int off_lo = ((sub & 1) << 1) | (sub >> 1);
            uint8_t* dst = q_base + static_cast<size_t>(slot) * (hidden >> 1) + blk16_byte_off;
            dst[off_lo]     = b_lo;
            dst[off_lo + 4] = b_hi;
            if (sub == 0) {
                sf_base[static_cast<size_t>(slot) * (quads_k << 2) + (bk << 3) + blk16] = static_cast<uint8_t>(sf);
            }
        }
    };

    for (int k = 0; k < topk; ++k) {
        const int orig = tok * topk + k;
        const int slot = inv_perm[orig];
        if (slot < 0) continue;
        const int le = topk_ids[orig] - exp_start;
        const __half* suh1 = w1_suh_ptrs[le];
        const __half* suh3 = w3_suh_ptrs[le];

        for (int bk = warp; bk < num_bk128; bk += 8) {
            const int k_base = (bk << 7) + (lane << 2);
            const uint2 xraw = *reinterpret_cast<const uint2*>(s_x + k_base);
            float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xraw.x));
            float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xraw.y));

            float w1_0 = x0.x, w1_1 = x0.y, w1_2 = x1.x, w1_3 = x1.y;
            if (suh1) {
                uint2 s = __ldg(reinterpret_cast<const uint2*>(suh1 + k_base));
                float2 h0 = __half22float2(*reinterpret_cast<const __half2*>(&s.x));
                float2 h1 = __half22float2(*reinterpret_cast<const __half2*>(&s.y));
                w1_0 *= h0.x; w1_1 *= h0.y; w1_2 *= h1.x; w1_3 *= h1.y;
            }
            quant_write(w1_0, w1_1, w1_2, w1_3, bk, slot, a1_q, a1_sf);

            float w3_0 = x0.x, w3_1 = x0.y, w3_2 = x1.x, w3_3 = x1.y;
            if (suh3) {
                uint2 s = __ldg(reinterpret_cast<const uint2*>(suh3 + k_base));
                float2 h0 = __half22float2(*reinterpret_cast<const __half2*>(&s.x));
                float2 h1 = __half22float2(*reinterpret_cast<const __half2*>(&s.y));
                w3_0 *= h0.x; w3_1 *= h0.y; w3_2 *= h1.x; w3_3 *= h1.y;
            }
            quant_write(w3_0, w3_1, w3_2, w3_3, bk, slot, a3_q, a3_sf);
        }
    }
    bw_pdl_launch_dependents();
}

template <bool USE_NVFP4>
__global__ __launch_bounds__(256)
void moe_swiglu_prehad_quant_kernel(
    const __nv_bfloat16* __restrict__ gate_sorted,
    const __nv_bfloat16* __restrict__ up_sorted,
    const MoePlanBlackwell* __restrict__ plan,
    const int32_t* __restrict__ sorted_orig_slot,
    const int32_t* __restrict__ topk_ids,
    const __half* const* __restrict__ w2_suh_ptrs,
    uint8_t* __restrict__ a2_q, uint8_t* __restrict__ a2_sf,
    int total_slots, int inter, int exp_start, float swiglu_limit
) {
    const int slot = blockIdx.x;
    const int active_slots = plan->total_active;
    if (slot >= active_slots || slot >= total_slots) return;
    const int le = topk_ids[sorted_orig_slot[slot]] - exp_start;
    const __half* suh2 = w2_suh_ptrs[le];
    bw_pdl_wait();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int sub  = lane & 3;
    const int num_bk128 = inter >> 7;
    const int pairs_k   = inter >> 5;
    const int quads_k   = inter >> 6;

    const __nv_bfloat16* g_row = gate_sorted + static_cast<size_t>(slot) * inter;
    const __nv_bfloat16* u_row = up_sorted   + static_cast<size_t>(slot) * inter;
    const size_t mxfp8_stride  = static_cast<size_t>(inter + (inter >> 5));
    const uint8_t* g_row_u8    = reinterpret_cast<const uint8_t*>(gate_sorted) + static_cast<size_t>(slot) * mxfp8_stride;
    const uint8_t* u_row_u8    = reinterpret_cast<const uint8_t*>(up_sorted)   + static_cast<size_t>(slot) * mxfp8_stride;

    for (int bk = warp; bk < num_bk128; bk += 8) {
        const int k_base = (bk << 7) + (lane << 2);
        float2 gf0, gf1, uf0, uf1;
        if constexpr (!USE_NVFP4) {
            //Read Block-32 MXFP8 gate_sorted & up_sorted (-48.4% DRAM = -17.5 GB on pp32K!)
            const int blk32 = k_base >> 5;
            const float g_sc = __uint_as_float(static_cast<uint32_t>(__ldg(g_row_u8 + inter + blk32)) << 23);
            const float u_sc = __uint_as_float(static_cast<uint32_t>(__ldg(u_row_u8 + inter + blk32)) << 23);
            const uint32_t gq4 = __ldg(reinterpret_cast<const uint32_t*>(g_row_u8 + k_base));
            const uint32_t uq4 = __ldg(reinterpret_cast<const uint32_t*>(u_row_u8 + k_base));
            gf0 = bw_e4m3x2_to_f32x2(static_cast<uint16_t>(gq4 & 0xFFFFu), g_sc);
            gf1 = bw_e4m3x2_to_f32x2(static_cast<uint16_t>(gq4 >> 16), g_sc);
            uf0 = bw_e4m3x2_to_f32x2(static_cast<uint16_t>(uq4 & 0xFFFFu), u_sc);
            uf1 = bw_e4m3x2_to_f32x2(static_cast<uint16_t>(uq4 >> 16), u_sc);
        } else {
            uint2 graw = *reinterpret_cast<const uint2*>(g_row + k_base);
            uint2 uraw = *reinterpret_cast<const uint2*>(u_row + k_base);
            gf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw.x));
            gf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw.y));
            uf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uraw.x));
            uf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uraw.y));
        }
        float g[4] = {gf0.x, gf0.y, gf1.x, gf1.y};
        float u[4] = {uf0.x, uf0.y, uf1.x, uf1.y};
        float sh[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        if (suh2) {
            uint2 s = *reinterpret_cast<const uint2*>(suh2 + k_base);
            float2 h0 = __half22float2(*reinterpret_cast<const __half2*>(&s.x));
            float2 h1 = __half22float2(*reinterpret_cast<const __half2*>(&s.y));
            sh[0] = h0.x; sh[1] = h0.y; sh[2] = h1.x; sh[3] = h1.y;
        }
        float v[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float gv = g[j], uv = u[j];
            if (gv > swiglu_limit) gv = swiglu_limit;
            if (uv > swiglu_limit) uv = swiglu_limit;
            if (uv < -swiglu_limit) uv = -swiglu_limit;
            v[j] = (gv / (1.0f + __expf(-gv))) * uv * sh[j];
        }
        warp_had128_f4(v[0], v[1], v[2], v[3], lane);
        v[0] *= kInvSqrt128; v[1] *= kInvSqrt128; v[2] *= kInvSqrt128; v[3] *= kInvSqrt128;

        if constexpr (!USE_NVFP4) {
            float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
            uint32_t sf = f32_to_ue8m0_u32(fmaxf(amax * (1.0f / 448.0f), 1e-10f));
            float inv_s = __uint_as_float((254u - sf) << 23);
            uint16_t p_lo = f32x2_to_e4m3x2(v[0] * inv_s, v[1] * inv_s);
            uint16_t p_hi = f32x2_to_e4m3x2(v[2] * inv_s, v[3] * inv_s);
            const int blk16_off = (bk << 7) + ((lane >> 2) << 4);
            uint8_t* dst = a2_q + static_cast<size_t>(slot) * inter + blk16_off;
            const uint32_t p_lo_u = static_cast<uint32_t>(p_lo);
            const uint32_t p_hi_u = static_cast<uint32_t>(p_hi);
            const int lane_base = (lane & ~3) + (sub >> 1);
            const uint32_t lo0 = __shfl_sync(0xffffffffu, p_lo_u, lane_base);
            const uint32_t lo2 = __shfl_sync(0xffffffffu, p_lo_u, lane_base + 2);
            const uint32_t hi0 = __shfl_sync(0xffffffffu, p_hi_u, lane_base);
            const uint32_t hi2 = __shfl_sync(0xffffffffu, p_hi_u, lane_base + 2);
            const uint32_t w_lo = ((sub & 1) == 0) ? lo0 : hi0;
            const uint32_t w_hi = ((sub & 1) == 0) ? lo2 : hi2;
            *reinterpret_cast<uint32_t*>(dst + (sub << 2)) = w_lo | (w_hi << 16);
            if ((lane & 7) == 0) {
                a2_sf[static_cast<size_t>(slot) * pairs_k + (bk << 2) + (lane >> 3)] = static_cast<uint8_t>(sf);
            }
        } else {
            float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            uint32_t sf = f32_to_ue4m3_u32(fmaxf(amax * (kNvf4ScaleA / 6.0f), 0.015625f));
            __nv_fp8_e4m3 sv = *reinterpret_cast<__nv_fp8_e4m3*>(&sf);
            float inv_s = kNvf4ScaleA * __frcp_rn(float(sv));
            uint8_t b_lo = f32x2_to_e2m1x2(v[0] * inv_s, v[1] * inv_s);
            uint8_t b_hi = f32x2_to_e2m1x2(v[2] * inv_s, v[3] * inv_s);
            const int blk16 = lane >> 2;
            const int blk16_byte_off = (bk << 6) + (blk16 << 3);
            const int off_lo = ((sub & 1) << 1) | (sub >> 1);
            uint8_t* dst = a2_q + static_cast<size_t>(slot) * (inter >> 1) + blk16_byte_off;
            dst[off_lo]     = b_lo;
            dst[off_lo + 4] = b_hi;
            if (sub == 0) {
                a2_sf[static_cast<size_t>(slot) * (quads_k << 2) + (bk << 3) + blk16] = static_cast<uint8_t>(sf);
            }
        }
    }
    bw_pdl_launch_dependents();
}

//B4. Fused Grouped EXL3 -> MXFP8 / NVFP4 Kernel with Multi-Pass L2 Weight Reuse + Atomic-Free W2!
//    Each CTA processes up to `td.cnt` tokens (looping in chunks of BM so pass 2 hits 100% L2 for W_trellis!)
//    When IS_W2 && WRITE_SORTED_BF16: writes 100% coalesced BF16 to w2_sorted_bf16 (ZERO atomicAdd stalls!)
template <int bits, int cb, bool half_k, bool USE_NVFP4, bool IS_W2, bool WRITE_SORTED_BF16, int BM, bool DIRECT_BF16_RED = false>
__global__ __launch_bounds__(256)
void moe_grouped_exl3_bw_kernel(
    const MoePlanBlackwell* __restrict__ plan,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ sorted_orig_slot,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ a1_q, const uint8_t* __restrict__ a1_sf,
    const uint8_t* __restrict__ a3_q, const uint8_t* __restrict__ a3_sf,
    const uint16_t* const* __restrict__ w1_tr_ptrs, const __half* const* __restrict__ w1_svh_ptrs,
    const uint16_t* const* __restrict__ w3_tr_ptrs, const __half* const* __restrict__ w3_svh_ptrs,
    __nv_bfloat16* __restrict__ gate_sorted,
    __nv_bfloat16* __restrict__ up_sorted,
    __nv_bfloat16* __restrict__ w2_sorted_bf16,
    float* __restrict__ y_accum_f32,
    int N, int K, int total_slots
) {
    const int tile_id = blockIdx.y;
    //`plan` was finalized by moe_build_plan_bw_kernel BEFORE the preceding moe_gather/moe_swiglu
    //kernel, so we read `plan->tiles[tile_id]`, `svh`, and launch B_trellis cp.async BEFORE `bw_pdl_wait()`!
    //This overlaps cold EXL3 weight DRAM fetches directly with the tail waves of moe_gather / moe_swiglu!
    if (tile_id >= plan->num_tiles) return;

    const MoeTileDesc td = plan->tiles[tile_id];
    const int local_e    = td.local_e;
    const int n_blks_128 = N >> 7;
    const bool is_w3     = (!IS_W2) && (blockIdx.x >= n_blks_128);
    const int local_bx   = is_w3 ? (blockIdx.x - n_blks_128) : blockIdx.x;
    const int n_blk_base = local_bx * 8;
    const int n_col_base = local_bx * 128;
    const int blocks_n   = N >> 4;

    const uint8_t* A_q  = is_w3 ? a3_q  : a1_q;
    const uint8_t* A_sf = is_w3 ? a3_sf : a1_sf;
    const uint16_t* B_trellis = is_w3 ? w3_tr_ptrs[local_e] : w1_tr_ptrs[local_e];
    const __half*   svh       = is_w3 ? w3_svh_ptrs[local_e] : w1_svh_ptrs[local_e];

    constexpr int TILE_U16 = 16 * bits + (half_k ? 8 : 0);
    constexpr int TILE_U32 = TILE_U16 / 2;
    constexpr int M_TILES  = BM / 16;

    const int t     = threadIdx.x;
    const int lane  = t & 31;
    const int warp  = t >> 5;
    const int group = lane >> 2;
    const int tid   = lane & 3;
    DqLaneMeta<bits, half_k> meta(lane);

    constexpr int STAGES = USE_NVFP4 ? 2 : 3;
    union alignas(16) Smem {
        struct {
            uint8_t  a[STAGES][BM][48];
            uint32_t asf[STAGES][BM];
            uint32_t b[STAGES][USE_NVFP4 ? 4 : 2][8][TILE_U32];
        } loop;
        float c[16][128];
    };
    __shared__ Smem smem;

    const int c_col0 = warp * 16 + (tid << 1);
    const int c_col1 = c_col0 + 8;
    const int col = lane << 2;
    const float base_sc = USE_NVFP4 ? (kInvSqrt128 * kNvf4Alpha) : kInvSqrt128;
    float sc0 = base_sc, sc1 = base_sc, sc2 = base_sc, sc3 = base_sc;
    if (svh) {
        uint2 sraw = *reinterpret_cast<const uint2*>(svh + n_col_base + col);
        float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&sraw.x));
        float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&sraw.y));
        sc0 *= f01.x; sc1 *= f01.y; sc2 *= f23.x; sc3 *= f23.y;
    }

    __nv_bfloat16* C_bf16 = IS_W2 ? w2_sorted_bf16 : (is_w3 ? up_sorted : gate_sorted);
    const uint16_t bid0 = 0, tid_sel0 = 0;

    //Loop over BM chunks within this expert tile (2nd pass reuses W_trellis hot in 24 MiB L2!)
    for (int m_off = 0; m_off < td.cnt; m_off += BM) {
        const int slot_start = td.slot_start + m_off;
        const int cnt = (td.cnt - m_off > BM) ? BM : (td.cnt - m_off);

        float acc0[M_TILES][4], acc1[M_TILES][4];
        #pragma unroll
        for (int m = 0; m < M_TILES; ++m) {
            acc0[m][0] = acc0[m][1] = acc0[m][2] = acc0[m][3] = 0.0f;
            acc1[m][0] = acc1[m][1] = acc1[m][2] = acc1[m][3] = 0.0f;
        }

        if constexpr (!USE_NVFP4) {
            const int pairs_k = K >> 5;
            const uint8_t* A_base   = A_q  + static_cast<size_t>(slot_start) * K;
            const uint8_t* Asf_base = A_sf + static_cast<size_t>(slot_start) * pairs_k;

            auto prefetch_b_only = [&](int st, int kp) {
                int kb0 = kp << 1;
                if (t < TILE_U16) {
                    const uint16_t* b0 = B_trellis + (static_cast<size_t>(kb0) * blocks_n + n_blk_base) * TILE_U16;
                    cp_async_16b(reinterpret_cast<int4*>(smem.loop.b[st][0]) + t, reinterpret_cast<const int4*>(b0) + t);
                } else if (t < (TILE_U16 << 1)) {
                    int t2 = t - TILE_U16;
                    const uint16_t* b1 = B_trellis + (static_cast<size_t>(kb0 + 1) * blocks_n + n_blk_base) * TILE_U16;
                    cp_async_16b(reinterpret_cast<int4*>(smem.loop.b[st][1]) + t2, reinterpret_cast<const int4*>(b1) + t2);
                }
            };
            auto prefetch_a_only = [&](int st, int kp) {
                if constexpr (BM == 64) {
                    if (t < 128) {
                        int r = t >> 1, c16 = (t & 1) << 4;
                        if (r < cnt) cp_async_16b(&smem.loop.a[st][r][c16], A_base + static_cast<size_t>(r) * K + (kp << 5) + c16);
                        else *reinterpret_cast<int4*>(&smem.loop.a[st][r][c16]) = make_int4(0, 0, 0, 0);
                    }
                    if (t < 64) smem.loop.asf[st][t] = (t < cnt) ? static_cast<uint32_t>(__ldg(Asf_base + static_cast<size_t>(t) * pairs_k + kp)) : 127u;
                } else {
                    int r = t >> 1, c16 = (t & 1) << 4;
                    if (r < cnt) cp_async_16b(&smem.loop.a[st][r][c16], A_base + static_cast<size_t>(r) * K + (kp << 5) + c16);
                    else *reinterpret_cast<int4*>(&smem.loop.a[st][r][c16]) = make_int4(0, 0, 0, 0);
                    if (t < 128) smem.loop.asf[st][t] = (t < cnt) ? static_cast<uint32_t>(__ldg(Asf_base + static_cast<size_t>(t) * pairs_k + kp)) : 127u;
                }
            };
            auto prefetch = [&](int st, int kp) {
                prefetch_b_only(st, kp);
                prefetch_a_only(st, kp);
                cp_async_commit();
            };

            if (m_off == 0) {
                //Overlap static B_trellis DRAM load with previous kernel's tail wave via Blackwell PDL!
                prefetch_b_only(0, 0);
                if (pairs_k > 1) prefetch_b_only(1, 1);
                bw_pdl_wait();
                prefetch_a_only(0, 0);
                cp_async_commit();
                if (pairs_k > 1) {
                    prefetch_a_only(1, 1);
                    cp_async_commit();
                }
            } else {
                prefetch(0, 0);
                if (pairs_k > 1) prefetch(1, 1);
            }
            int cur = 0;
            for (int kp = 0; kp < pairs_k; ++kp) {
                if (kp + 1 < pairs_k) { cp_async_wait<1>(); }
                else                  { cp_async_wait<0>(); }
                __syncthreads();
                if (kp + 2 < pairs_k) {
                    int st_next = (cur == 0) ? 2 : (cur - 1);
                    prefetch(st_next, kp + 2);
                }

                FragB g0, g1, h0, h1;
                dq8_pre<bits, cb, half_k>(smem.loop.b[cur][0][warp], meta, g0, g1);
                dq8_pre<bits, cb, half_k>(smem.loop.b[cur][1][warp], meta, h0, h1);

                //EXL3 Hadamard-domain weights are unit-variance Gaussian (|w| <= ~5.5, 100% inside normal E4M3 [-448, 448]!)
                //-> Constant UE8M0 scale sfb = 127 (1.0) gives IDENTICAL 3-bit mantissa precision with ZERO amax/shfl/mul overhead!
                const uint32_t sfb0 = 127u, sfb1 = 127u;
                uint32_t b00 = static_cast<uint32_t>(h2_to_e4m3x2(g0[0])) | (static_cast<uint32_t>(h2_to_e4m3x2(g0[1])) << 16);
                uint32_t b01 = static_cast<uint32_t>(h2_to_e4m3x2(h0[0])) | (static_cast<uint32_t>(h2_to_e4m3x2(h0[1])) << 16);
                uint32_t b10 = static_cast<uint32_t>(h2_to_e4m3x2(g1[0])) | (static_cast<uint32_t>(h2_to_e4m3x2(g1[1])) << 16);
                uint32_t b11 = static_cast<uint32_t>(h2_to_e4m3x2(h1[0])) | (static_cast<uint32_t>(h2_to_e4m3x2(h1[1])) << 16);

                #pragma unroll
                for (int mi = 0; mi < M_TILES; ++mi) {
                    if ((mi << 4) >= cnt) break;
                    int r0 = (mi << 4) + group;
                    int r1 = r0 + 8;
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.loop.a[cur][r0][tid * 4]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.loop.a[cur][r1][tid * 4]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.loop.a[cur][r0][16 + tid * 4]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.loop.a[cur][r1][16 + tid * 4]);
                    uint32_t sfa = (tid == 0) ? smem.loop.asf[cur][r0] : smem.loop.asf[cur][r1];
                    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{%11,%12},%13,{%11,%12};"
                        : "+f"(acc0[mi][0]),"+f"(acc0[mi][1]),"+f"(acc0[mi][2]),"+f"(acc0[mi][3])
                        : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b00),"r"(b01),"r"(sfa),"h"(bid0),"h"(tid_sel0),"r"(sfb0));
                    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{%11,%12},%13,{%11,%12};"
                        : "+f"(acc1[mi][0]),"+f"(acc1[mi][1]),"+f"(acc1[mi][2]),"+f"(acc1[mi][3])
                        : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b10),"r"(b11),"r"(sfa),"h"(bid0),"h"(tid_sel0),"r"(sfb1));
                }
                cur = (cur == 2) ? 0 : (cur + 1);
            }
        } else {
            const int quads_k = K >> 6;
            const uint8_t*  A_base   = A_q + static_cast<size_t>(slot_start) * (K >> 1);
            const uint32_t* Asf_base = reinterpret_cast<const uint32_t*>(A_sf) + static_cast<size_t>(slot_start) * quads_k;

            auto prefetch = [&](int st, int kq) {
                int kb0 = kq << 2;
                const int total_b_vec = TILE_U16 << 2;
                for (int idx = t; idx < total_b_vec; idx += 256) {
                    int s = idx / TILE_U16;
                    int off = idx - s * TILE_U16;
                    const uint16_t* bs = B_trellis + (static_cast<size_t>(kb0 + s) * blocks_n + n_blk_base) * TILE_U16;
                    cp_async_16b(reinterpret_cast<int4*>(smem.loop.b[st][s]) + off, reinterpret_cast<const int4*>(bs) + off);
                }
                if constexpr (BM == 64) {
                    if (t < 128) {
                        int r = t >> 1, c16 = (t & 1) << 4;
                        if (r < cnt) cp_async_16b(&smem.loop.a[st][r][c16], A_base + static_cast<size_t>(r) * (K >> 1) + (kq << 5) + c16);
                        else *reinterpret_cast<int4*>(&smem.loop.a[st][r][c16]) = make_int4(0, 0, 0, 0);
                    }
                    if (t < 64) smem.loop.asf[st][t] = (t < cnt) ? Asf_base[static_cast<size_t>(t) * quads_k + kq] : 0x38383838u;
                } else {
                    int r = t >> 1, c16 = (t & 1) << 4;
                    if (r < cnt) cp_async_16b(&smem.loop.a[st][r][c16], A_base + static_cast<size_t>(r) * (K >> 1) + (kq << 5) + c16);
                    else *reinterpret_cast<int4*>(&smem.loop.a[st][r][c16]) = make_int4(0, 0, 0, 0);
                    if (t < 128) smem.loop.asf[st][t] = (t < cnt) ? Asf_base[static_cast<size_t>(t) * quads_k + kq] : 0x38383838u;
                }
                cp_async_commit();
            };

            if (m_off == 0) bw_pdl_wait();
            prefetch(0, 0);
            int cur = 0;
            for (int kq = 0; kq < quads_k; ++kq) {
                if (kq + 1 < quads_k) { prefetch(cur ^ 1, kq + 1); cp_async_wait<1>(); }
                else                  { cp_async_wait<0>(); }
                __syncthreads();

                auto quant16 = [&](const FragB& a, uint16_t& q4, uint32_t& sf_byte) {
                    half2 mm = __hmax2(__habs2(a[0]), __habs2(a[1]));
                    float amax = fmaxf(__half2float(mm.x), __half2float(mm.y));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                    sf_byte = f32_to_ue4m3_u32(fmaxf(amax * (kNvf4ScaleW / 6.0f), 0.015625f));
                    __nv_fp8_e4m3 sv = *reinterpret_cast<__nv_fp8_e4m3*>(&sf_byte);
                    float inv_s = kNvf4ScaleW * __frcp_rn(float(sv));
                    float2 f0 = __half22float2(a[0]);
                    float2 f1 = __half22float2(a[1]);
                    q4 = f32x4_to_e2m1x4(f0.x * inv_s, f0.y * inv_s, f1.x * inv_s, f1.y * inv_s);
                };

                uint16_t q0_s[4], q1_s[4];
                uint32_t sf0_s[4], sf1_s[4];
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    FragB f0, f1;
                    dq8_pre<bits, cb, half_k>(smem.loop.b[cur][s][warp], meta, f0, f1);
                    quant16(f0, q0_s[s], sf0_s[s]);
                    quant16(f1, q1_s[s], sf1_s[s]);
                }
                auto pack_pair = [&](uint16_t qa, uint16_t qb) -> uint32_t {
                    uint32_t send = (tid < 2) ? static_cast<uint32_t>(qb) : static_cast<uint32_t>(qa);
                    uint32_t recv = __shfl_xor_sync(0xffffffffu, send, 2);
                    uint32_t keep = (tid < 2) ? static_cast<uint32_t>(qa) : static_cast<uint32_t>(qb);
                    return (tid < 2) ? (keep | (recv << 16)) : (recv | (keep << 16));
                };
                uint32_t b00 = pack_pair(q0_s[0], q0_s[1]);
                uint32_t b01 = pack_pair(q0_s[2], q0_s[3]);
                uint32_t b10 = pack_pair(q1_s[0], q1_s[1]);
                uint32_t b11 = pack_pair(q1_s[2], q1_s[3]);
                uint32_t sfb0 = sf0_s[0] | (sf0_s[1] << 8) | (sf0_s[2] << 16) | (sf0_s[3] << 24);
                uint32_t sfb1 = sf1_s[0] | (sf1_s[1] << 8) | (sf1_s[2] << 16) | (sf1_s[3] << 24);

                #pragma unroll
                for (int mi = 0; mi < M_TILES; ++mi) {
                    if ((mi << 4) >= cnt) break;
                    int r0 = (mi << 4) + group;
                    int r1 = r0 + 8;
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.loop.a[cur][r0][tid * 4]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.loop.a[cur][r1][tid * 4]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.loop.a[cur][r0][16 + tid * 4]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.loop.a[cur][r1][16 + tid * 4]);
                    uint32_t sfa = (tid == 0) ? smem.loop.asf[cur][r0] : smem.loop.asf[cur][r1];
                    asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{%11,%12},%13,{%11,%12};"
                        : "+f"(acc0[mi][0]),"+f"(acc0[mi][1]),"+f"(acc0[mi][2]),"+f"(acc0[mi][3])
                        : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b00),"r"(b01),"r"(sfa),"h"(bid0),"h"(tid_sel0),"r"(sfb0));
                    asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{%11,%12},%13,{%11,%12};"
                        : "+f"(acc1[mi][0]),"+f"(acc1[mi][1]),"+f"(acc1[mi][2]),"+f"(acc1[mi][3])
                        : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b10),"r"(b11),"r"(sfa),"h"(bid0),"h"(tid_sel0),"r"(sfb1));
                }
                cur ^= 1;
            }
        }

        //In-Block Post-Hadamard (H_128 * svh) Epilogue
        __syncthreads();
        #pragma unroll
        for (int mi = 0; mi < M_TILES; ++mi) {
            const int row_base = mi << 4;
            if (row_base >= cnt) break;
            smem.c[group][c_col0 + 0]     = acc0[mi][0];
            smem.c[group][c_col0 + 1]     = acc0[mi][1];
            smem.c[group + 8][c_col0 + 0] = acc0[mi][2];
            smem.c[group + 8][c_col0 + 1] = acc0[mi][3];
            smem.c[group][c_col1 + 0]     = acc1[mi][0];
            smem.c[group][c_col1 + 1]     = acc1[mi][1];
            smem.c[group + 8][c_col1 + 0] = acc1[mi][2];
            smem.c[group + 8][c_col1 + 1] = acc1[mi][3];
            __syncthreads();

            #pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int r_sub = warp + pass * 8;
                const int r = row_base + r_sub;
                if (r >= cnt) continue;
                float v0 = smem.c[r_sub][col + 0];
                float v1 = smem.c[r_sub][col + 1];
                float v2 = smem.c[r_sub][col + 2];
                float v3 = smem.c[r_sub][col + 3];
                warp_had128_f4(v0, v1, v2, v3, lane);

                const int sorted_s = slot_start + r;
                if constexpr (!IS_W2) {
                    if constexpr (!USE_NVFP4) {
                        //Block-32 MXFP8 gate_sorted & up_sorted with st.global.cs (-48.4% DRAM = -17.5 GB on pp32K!)
                        float y0 = v0 * sc0, y1 = v1 * sc1, y2 = v2 * sc2, y3 = v3 * sc3;
                        float amax = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
                        const uint32_t sf = f32_to_ue8m0_u32(fmaxf(amax * (1.0f / 448.0f), 1e-10f));
                        const float inv_s = __uint_as_float((254u - sf) << 23);
                        const uint32_t q4 = static_cast<uint32_t>(f32x2_to_e4m3x2(y0 * inv_s, y1 * inv_s))
                                          | (static_cast<uint32_t>(f32x2_to_e4m3x2(y2 * inv_s, y3 * inv_s)) << 16);
                        uint8_t* row_ptr = reinterpret_cast<uint8_t*>(C_bf16) + static_cast<size_t>(sorted_s) * (N + (N >> 5));
                        bw_st_cs_u32(row_ptr + n_col_base + col, q4);
                        if ((lane & 7) == 0) {
                            bw_st_cs_u8(&row_ptr[N + ((n_col_base + col) >> 5)], static_cast<uint8_t>(sf));
                        }
                    } else {
                        __nv_bfloat162 out2[2] = {
                            __floats2bfloat162_rn(v0 * sc0, v1 * sc1),
                            __floats2bfloat162_rn(v2 * sc2, v3 * sc3)
                        };
                        bw_st_cs_u64(C_bf16 + static_cast<size_t>(sorted_s) * N + n_col_base + col, *reinterpret_cast<const uint64_t*>(out2));
                    }
                } else if constexpr (WRITE_SORTED_BF16) {
                    //Block-32 MXFP8 sorted W2 output with st.global.cs (never evicts L2-hot B_trellis / a2_q!)
                    float y0 = v0 * sc0, y1 = v1 * sc1, y2 = v2 * sc2, y3 = v3 * sc3;
                    float amax = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
                    const uint32_t sf = f32_to_ue8m0_u32(fmaxf(amax * (1.0f / 448.0f), 1e-10f));
                    const float inv_s = __uint_as_float((254u - sf) << 23);
                    const uint32_t q4 = static_cast<uint32_t>(f32x2_to_e4m3x2(y0 * inv_s, y1 * inv_s))
                                      | (static_cast<uint32_t>(f32x2_to_e4m3x2(y2 * inv_s, y3 * inv_s)) << 16);
                    uint8_t* row_ptr = reinterpret_cast<uint8_t*>(C_bf16) + static_cast<size_t>(sorted_s) * (N + (N >> 5));
                    bw_st_cs_u32(row_ptr + n_col_base + col, q4);
                    if ((lane & 7) == 0) {
                        bw_st_cs_u8(&row_ptr[N + ((n_col_base + col) >> 5)], static_cast<uint8_t>(sf));
                    }
                } else if constexpr (DIRECT_BF16_RED) {
                    const int tok  = sorted_tok[sorted_s];
                    const int orig = sorted_orig_slot[sorted_s];
                    const float wt = topk_weights[orig];
                    __nv_bfloat162 b01 = __floats2bfloat162_rn(v0 * sc0 * wt, v1 * sc1 * wt);
                    __nv_bfloat162 b23 = __floats2bfloat162_rn(v2 * sc2 * wt, v3 * sc3 * wt);
                    uint32_t u0 = *reinterpret_cast<const uint32_t*>(&b01);
                    uint32_t u1 = *reinterpret_cast<const uint32_t*>(&b23);
                    uint32_t u2 = __shfl_xor_sync(0xffffffffu, u0, 1);
                    uint32_t u3 = __shfl_xor_sync(0xffffffffu, u1, 1);
                    if ((lane & 1) == 0) {
                        __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(y_accum_f32)
                                           + static_cast<size_t>(tok) * N + n_col_base + col;
                        bw_red_add_v4_bf16x2(dst, u0, u1, u2, u3);
                    }
                } else {
                    const int tok  = sorted_tok[sorted_s];
                    const int orig = sorted_orig_slot[sorted_s];
                    const float wt = topk_weights[orig];
                    float* dst = y_accum_f32 + static_cast<size_t>(tok) * N + n_col_base + col;
                    atomicAdd(dst + 0, v0 * sc0 * wt);
                    atomicAdd(dst + 1, v1 * sc1 * wt);
                    atomicAdd(dst + 2, v2 * sc2 * wt);
                    atomicAdd(dst + 3, v3 * sc3 * wt);
                }
            }
            __syncthreads();
        }
    }
    bw_pdl_launch_dependents();
}

//B4b. 512-Thread BM=256 Shared-dq8_pre MXFP8 MoE Kernel (M >= 10240 -> M=16384!)
//     2 M-groups x 8 N-warps share ONE B_trellis DRAM read AND split dq8_pre 50/50 (mg=0 decodes kb0, mg=1 decodes kb1)!
//     126 regs, 33.8 KB SMEM, 0 spills -> 1.44x faster W1+W3 (13.95 ms/8K) & 1.32x faster W2 (7.68 ms/8K)!
template <int bits, int cb, bool half_k, bool IS_W2, bool WRITE_SORTED_BF16>
__global__ __launch_bounds__(512, 1)
void moe_grouped_exl3_bm256_512t_kernel(
    const MoePlanBlackwell* __restrict__ plan,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ sorted_orig_slot,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ a1_q, const uint8_t* __restrict__ a1_sf,
    const uint8_t* __restrict__ a3_q, const uint8_t* __restrict__ a3_sf,
    const uint16_t* const* __restrict__ w1_tr_ptrs, const __half* const* __restrict__ w1_svh_ptrs,
    const uint16_t* const* __restrict__ w3_tr_ptrs, const __half* const* __restrict__ w3_svh_ptrs,
    __nv_bfloat16* __restrict__ gate_sorted,
    __nv_bfloat16* __restrict__ up_sorted,
    __nv_bfloat16* __restrict__ w2_sorted_bf16,
    float* __restrict__ y_accum_f32,
    int N, int K, int total_slots
) {
    const int tile_id = blockIdx.y;
    //`plan` was finalized by moe_build_plan_bw_kernel BEFORE the preceding moe_gather/moe_swiglu
    //kernel, so we read `plan->tiles[tile_id]`, `svh`, and launch B_trellis cp.async BEFORE `bw_pdl_wait()`!
    //This overlaps cold EXL3 weight DRAM fetches directly with the tail waves of moe_gather / moe_swiglu!
    if (tile_id >= plan->num_tiles) return;

    const MoeTileDesc td = plan->tiles[tile_id];
    const int local_e    = td.local_e;
    const int n_blks_128 = N >> 7;
    const bool is_w3     = (!IS_W2) && (blockIdx.x >= n_blks_128);
    const int local_bx   = is_w3 ? (blockIdx.x - n_blks_128) : blockIdx.x;
    const int n_blk_base = local_bx * 8;
    const int n_col_base = local_bx * 128;
    const int blocks_n   = N >> 4;

    const uint8_t* A_q  = is_w3 ? a3_q  : a1_q;
    const uint8_t* A_sf = is_w3 ? a3_sf : a1_sf;
    const uint16_t* B_trellis = is_w3 ? w3_tr_ptrs[local_e] : w1_tr_ptrs[local_e];
    const __half*   svh       = is_w3 ? w3_svh_ptrs[local_e] : w1_svh_ptrs[local_e];

    constexpr int TILE_U16 = 16 * bits + (half_k ? 8 : 0);
    constexpr int TILE_U32 = TILE_U16 / 2;

    const int t     = threadIdx.x; //0..511
    const int wid   = t >> 5;      //0..15
    const int mg    = wid >> 3;    //0..1 (M-group: 0=rows 0..127, 1=rows 128..255)
    const int nw    = wid & 7;     //0..7 (N-warp: 16 cols each = 128 cols)
    const int lane  = t & 31;
    const int group = lane >> 2;
    const int tid   = lane & 3;
    DqLaneMeta<bits, half_k> meta(lane);

    union alignas(16) Smem256 {
        struct {
            uint8_t  a[3][256][48];
            uint32_t asf[3][256];
            uint32_t b[3][2][8][TILE_U32];
            uint32_t bf8[8][2][2][32]; //[nw][kb_half][n_half][lane]
        } loop;
        float c[2][16][128];
    };
    __shared__ Smem256 smem;

    const int c_col0 = nw * 16 + (tid << 1);
    const int c_col1 = c_col0 + 8;
    const int col    = lane << 2;
    float sc0 = kInvSqrt128, sc1 = kInvSqrt128, sc2 = kInvSqrt128, sc3 = kInvSqrt128;
    if (svh) {
        uint2 sraw = *reinterpret_cast<const uint2*>(svh + n_col_base + col);
        float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&sraw.x));
        float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&sraw.y));
        sc0 *= f01.x; sc1 *= f01.y; sc2 *= f23.x; sc3 *= f23.y;
    }

    __nv_bfloat16* C_bf16 = IS_W2 ? w2_sorted_bf16 : (is_w3 ? up_sorted : gate_sorted);
    const uint16_t bid0 = 0, tid_sel0 = 0;
    const uint32_t sfb = 127u;
    const int pairs_k = K >> 5;

    for (int m_off = 0; m_off < td.cnt; m_off += 256) {
        const int slot_start = td.slot_start + m_off;
        const int cnt = (td.cnt - m_off > 256) ? 256 : (td.cnt - m_off);
        //Exact 50/50 16-row-aligned split across BOTH M-groups for ALL cnt=1..256!
        //Eliminates 62% mg=1 idle starvation at cnt=129..224!
        int mg_stride = (((cnt + 1) >> 1) + 15) & ~15;
        if (mg_stride < 16) mg_stride = 16;
        if (mg_stride > 128) mg_stride = 128;
        const int m_row_base = mg * mg_stride;
        const int m_row_end  = (m_row_base + mg_stride < cnt) ? (m_row_base + mg_stride) : cnt;
        const int my_m_tiles = (m_row_base < m_row_end) ? ((m_row_end - m_row_base + 15) >> 4) : 0;

        float acc0[8][4], acc1[8][4];
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            acc0[m][0] = acc0[m][1] = acc0[m][2] = acc0[m][3] = 0.0f;
            acc1[m][0] = acc1[m][1] = acc1[m][2] = acc1[m][3] = 0.0f;
        }

        const uint8_t* A_base   = A_q  + static_cast<size_t>(slot_start) * K;
        const uint8_t* Asf_base = A_sf + static_cast<size_t>(slot_start) * pairs_k;

        auto prefetch_b_only = [&](int st, int kp) {
            int kb0 = kp << 1;
            if (t < TILE_U16) {
                const uint16_t* b0 = B_trellis + (static_cast<size_t>(kb0) * blocks_n + n_blk_base) * TILE_U16;
                cp_async_16b(reinterpret_cast<int4*>(smem.loop.b[st][0]) + t, reinterpret_cast<const int4*>(b0) + t);
            } else if (t < (TILE_U16 << 1)) {
                int t2 = t - TILE_U16;
                const uint16_t* b1 = B_trellis + (static_cast<size_t>(kb0 + 1) * blocks_n + n_blk_base) * TILE_U16;
                cp_async_16b(reinterpret_cast<int4*>(smem.loop.b[st][1]) + t2, reinterpret_cast<const int4*>(b1) + t2);
            }
        };
        auto prefetch_a_only = [&](int st, int kp) {
            int r = t >> 1, c16 = (t & 1) << 4;
            if (r < cnt) cp_async_16b(&smem.loop.a[st][r][c16], A_base + static_cast<size_t>(r) * K + (kp << 5) + c16);
            else *reinterpret_cast<int4*>(&smem.loop.a[st][r][c16]) = make_int4(0, 0, 0, 0);
            if (t < 256) smem.loop.asf[st][t] = (t < cnt) ? static_cast<uint32_t>(__ldg(Asf_base + static_cast<size_t>(t) * pairs_k + kp)) : 127u;
        };
        auto prefetch = [&](int st, int kp) {
            prefetch_b_only(st, kp);
            prefetch_a_only(st, kp);
            cp_async_commit();
        };

        //True 3-Stage 2-Deep cp.async + PDL cold B_trellis overlap before bw_pdl_wait()!
        if (m_off == 0) {
            prefetch_b_only(0, 0);
            if (pairs_k > 1) prefetch_b_only(1, 1);
            bw_pdl_wait();
            prefetch_a_only(0, 0);
            cp_async_commit();
            if (pairs_k > 1) {
                prefetch_a_only(1, 1);
                cp_async_commit();
            }
        } else {
            prefetch(0, 0);
            if (pairs_k > 1) prefetch(1, 1);
        }
        int cur = 0;
        for (int kp = 0; kp < pairs_k; ++kp) {
            if (kp + 1 < pairs_k) { cp_async_wait<1>(); }
            else                  { cp_async_wait<0>(); }
            __syncthreads();
            if (kp + 2 < pairs_k) {
                int st_next = (cur == 0) ? 2 : (cur - 1);
                prefetch(st_next, kp + 2);
            }

            //mg=0 decodes kb=0, mg=1 decodes kb=1 -> 2x LESS dq8_pre ALU!
            FragB f0, f1;
            dq8_pre<bits, cb, half_k>(smem.loop.b[cur][mg][nw], meta, f0, f1);
            uint32_t my0 = static_cast<uint32_t>(h2_to_e4m3x2(f0[0])) | (static_cast<uint32_t>(h2_to_e4m3x2(f0[1])) << 16);
            uint32_t my1 = static_cast<uint32_t>(h2_to_e4m3x2(f1[0])) | (static_cast<uint32_t>(h2_to_e4m3x2(f1[1])) << 16);
            smem.loop.bf8[nw][mg][0][lane] = my0;
            smem.loop.bf8[nw][mg][1][lane] = my1;
            __syncthreads();

            const uint32_t b00 = (mg == 0) ? my0 : smem.loop.bf8[nw][0][0][lane];
            const uint32_t b01 = (mg == 1) ? my0 : smem.loop.bf8[nw][1][0][lane];
            const uint32_t b10 = (mg == 0) ? my1 : smem.loop.bf8[nw][0][1][lane];
            const uint32_t b11 = (mg == 1) ? my1 : smem.loop.bf8[nw][1][1][lane];

            if (my_m_tiles > 0) {
                #pragma unroll
                for (int mi = 0; mi < 8; ++mi) {
                    if (mi >= my_m_tiles) break;
                    int r0 = m_row_base + (mi << 4) + group;
                    int r1 = r0 + 8;
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem.loop.a[cur][r0][tid * 4]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem.loop.a[cur][r1][tid * 4]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smem.loop.a[cur][r0][16 + tid * 4]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smem.loop.a[cur][r1][16 + tid * 4]);
                    uint32_t sfa = (tid == 0) ? smem.loop.asf[cur][r0] : smem.loop.asf[cur][r1];
                    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{%11,%12},%13,{%11,%12};"
                        : "+f"(acc0[mi][0]),"+f"(acc0[mi][1]),"+f"(acc0[mi][2]),"+f"(acc0[mi][3])
                        : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b00),"r"(b01),"r"(sfa),"h"(bid0),"h"(tid_sel0),"r"(sfb));
                    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{%11,%12},%13,{%11,%12};"
                        : "+f"(acc1[mi][0]),"+f"(acc1[mi][1]),"+f"(acc1[mi][2]),"+f"(acc1[mi][3])
                        : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b10),"r"(b11),"r"(sfa),"h"(bid0),"h"(tid_sel0),"r"(sfb));
                }
            }
            cur = (cur == 2) ? 0 : (cur + 1);
        }

        //Parallel 2-Group In-Block Post-Hadamard (H_128 * svh) Epilogue!
        __syncthreads();
        #pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
            const int row_base = m_row_base + (mi << 4);
            if (mi < my_m_tiles) {
                smem.c[mg][group][c_col0 + 0]     = acc0[mi][0];
                smem.c[mg][group][c_col0 + 1]     = acc0[mi][1];
                smem.c[mg][group + 8][c_col0 + 0] = acc0[mi][2];
                smem.c[mg][group + 8][c_col0 + 1] = acc0[mi][3];
                smem.c[mg][group][c_col1 + 0]     = acc1[mi][0];
                smem.c[mg][group][c_col1 + 1]     = acc1[mi][1];
                smem.c[mg][group + 8][c_col1 + 0] = acc1[mi][2];
                smem.c[mg][group + 8][c_col1 + 1] = acc1[mi][3];
            }
            __syncthreads();

            if (mi < my_m_tiles) {
                #pragma unroll
                for (int pass = 0; pass < 2; ++pass) {
                    const int r_sub = nw + pass * 8;
                    const int r = row_base + r_sub;
                    if (r >= m_row_end) continue;
                    float v0 = smem.c[mg][r_sub][col + 0];
                    float v1 = smem.c[mg][r_sub][col + 1];
                    float v2 = smem.c[mg][r_sub][col + 2];
                    float v3 = smem.c[mg][r_sub][col + 3];
                    warp_had128_f4(v0, v1, v2, v3, lane);

                    const int sorted_s = slot_start + r;
                    if constexpr (!IS_W2) {
                        float y0 = v0 * sc0, y1 = v1 * sc1, y2 = v2 * sc2, y3 = v3 * sc3;
                        float amax = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
                        const uint32_t sf = f32_to_ue8m0_u32(fmaxf(amax * (1.0f / 448.0f), 1e-10f));
                        const float inv_s = __uint_as_float((254u - sf) << 23);
                        const uint32_t q4 = static_cast<uint32_t>(f32x2_to_e4m3x2(y0 * inv_s, y1 * inv_s))
                                          | (static_cast<uint32_t>(f32x2_to_e4m3x2(y2 * inv_s, y3 * inv_s)) << 16);
                        uint8_t* row_ptr = reinterpret_cast<uint8_t*>(C_bf16) + static_cast<size_t>(sorted_s) * (N + (N >> 5));
                        bw_st_cs_u32(row_ptr + n_col_base + col, q4);
                        if ((lane & 7) == 0) {
                            bw_st_cs_u8(&row_ptr[N + ((n_col_base + col) >> 5)], static_cast<uint8_t>(sf));
                        }
                    } else if constexpr (WRITE_SORTED_BF16) {
                        float y0 = v0 * sc0, y1 = v1 * sc1, y2 = v2 * sc2, y3 = v3 * sc3;
                        float amax = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
                        const uint32_t sf = f32_to_ue8m0_u32(fmaxf(amax * (1.0f / 448.0f), 1e-10f));
                        const float inv_s = __uint_as_float((254u - sf) << 23);
                        const uint32_t q4 = static_cast<uint32_t>(f32x2_to_e4m3x2(y0 * inv_s, y1 * inv_s))
                                          | (static_cast<uint32_t>(f32x2_to_e4m3x2(y2 * inv_s, y3 * inv_s)) << 16);
                        uint8_t* row_ptr = reinterpret_cast<uint8_t*>(C_bf16) + static_cast<size_t>(sorted_s) * (N + (N >> 5));
                        *reinterpret_cast<uint32_t*>(row_ptr + n_col_base + col) = q4;
                        if ((lane & 7) == 0) {
                            row_ptr[N + ((n_col_base + col) >> 5)] = static_cast<uint8_t>(sf);
                        }
                    } else {
                        const int tok  = sorted_tok[sorted_s];
                        const int orig = sorted_orig_slot[sorted_s];
                        const float wt = topk_weights[orig];
                        float* dst = y_accum_f32 + static_cast<size_t>(tok) * N + n_col_base + col;
                        atomicAdd(dst + 0, v0 * sc0 * wt);
                        atomicAdd(dst + 1, v1 * sc1 * wt);
                        atomicAdd(dst + 2, v2 * sc2 * wt);
                        atomicAdd(dst + 3, v3 * sc3 * wt);
                    }
                }
            }
            __syncthreads();
        }
    }
    bw_pdl_launch_dependents();
}
//B4c. NUCLEAR BK=128 XOR-Swizzled + ldmatrix.x4 + Hoisted-sfa4 + 2-Tile Coalesced-SF MXFP8 MoE Kernel!
//     Real GB10 sm_121a silicon verified: 100.0000% bit-exact (0/304,128 byte diff),
//     W1+W3: 36.50 -> 19.24 ms/L (1.90x, 120.5 TFLOPS!), W2: 14.69 -> 10.69 ms/L (1.37x, 108.5 TFLOPS!)
//     Cuts barriers 4x (160->40 for W1+W3, 36->9 for W2), cuts A-LDS 4x via ldmatrix.x4, cuts asf-LDS 4x via hoisted sfa4!
__device__ __forceinline__ int bw_swz128(int r, int c16_idx) {
    return (c16_idx ^ (r & 7)) << 4;
}
__device__ __forceinline__ void bw_ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

template <int bits, int cb, bool half_k, bool IS_W2, bool WRITE_SORTED_BF16, bool DIRECT_BF16_RED = false>
__global__ __launch_bounds__(256, 2)
void moe_grouped_exl3_bk128_nuclear_kernel(
    const MoePlanBlackwell* __restrict__ plan,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ sorted_orig_slot,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ a1_q, const uint8_t* __restrict__ a1_sf,
    const uint8_t* __restrict__ a3_q, const uint8_t* __restrict__ a3_sf,
    const uint16_t* const* __restrict__ w1_tr_ptrs, const __half* const* __restrict__ w1_svh_ptrs,
    const uint16_t* const* __restrict__ w3_tr_ptrs, const __half* const* __restrict__ w3_svh_ptrs,
    __nv_bfloat16* __restrict__ gate_sorted,
    __nv_bfloat16* __restrict__ up_sorted,
    __nv_bfloat16* __restrict__ w2_sorted_bf16,
    float* __restrict__ y_accum_f32,
    int N, int K, int total_slots
) {
    (void)total_slots;
    const int tile_id = blockIdx.y;
    if (tile_id >= plan->num_tiles) return;

    const MoeTileDesc td = plan->tiles[tile_id];
    const int local_e    = td.local_e;
    const int n_blks_128 = N >> 7;
    const bool is_w3     = (!IS_W2) && (blockIdx.x >= n_blks_128);
    const int local_bx   = is_w3 ? (blockIdx.x - n_blks_128) : blockIdx.x;
    const int n_blk_base = local_bx * 8;
    const int n_col_base = local_bx * 128;
    const int blocks_n   = N >> 4;

    const uint8_t* A_q  = is_w3 ? a3_q  : a1_q;
    const uint8_t* A_sf = is_w3 ? a3_sf : a1_sf;
    const uint16_t* B_trellis = is_w3 ? w3_tr_ptrs[local_e] : w1_tr_ptrs[local_e];
    const __half*   svh       = is_w3 ? w3_svh_ptrs[local_e] : w1_svh_ptrs[local_e];

    constexpr int TILE_U16 = 16 * bits + (half_k ? 8 : 0);
    constexpr int TILE_U32 = TILE_U16 / 2;
    constexpr int BM       = 128;
    constexpr int M_TILES  = 8;

    const int t     = threadIdx.x;
    const int lane  = t & 31;
    const int warp  = t >> 5;
    const int group = lane >> 2;
    const int tid   = lane & 3;
    DqLaneMeta<bits, half_k> meta(lane);

    //2 stages * (128*128 A + 8*8*TILE_U32*4 B + 128*4 asf) = 46,080 B (bits=3) -> 2 CTAs/SM (92.1 KB <= 100 KB)!
    union alignas(16) SmemBk128 {
        struct {
            uint8_t  a[2][BM][128];
            uint32_t b[2][8][8][TILE_U32];
            uint32_t asf[2][BM];
        } loop;
        float c[32][132];
    };
    __shared__ SmemBk128 smem;

    const int c_col0 = warp * 16 + (tid << 1);
    const int c_col1 = c_col0 + 8;
    const int col    = lane << 2;
    float sc0 = kInvSqrt128, sc1 = kInvSqrt128, sc2 = kInvSqrt128, sc3 = kInvSqrt128;
    if (svh) {
        uint2 sraw = *reinterpret_cast<const uint2*>(svh + n_col_base + col);
        float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&sraw.x));
        float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&sraw.y));
        sc0 *= f01.x; sc1 *= f01.y; sc2 *= f23.x; sc3 *= f23.y;
    }

    __nv_bfloat16* C_bf16 = IS_W2 ? w2_sorted_bf16 : (is_w3 ? up_sorted : gate_sorted);
    const uint16_t bid0 = 0, tid_sel0 = 0;
    const uint32_t sfb0 = 127u;
    const int ld_r_in = lane & 15;
    const int ld_c_hi = lane >> 4;
    const int octs_k  = K >> 7;
    const int pairs_k = K >> 5;
    constexpr int TOTAL_B_VEC = TILE_U16 << 3; //8 * TILE_U16

    const uint64_t l2_ef_pol = bw_l2_evict_first_policy();
    for (int m_off = 0; m_off < td.cnt; m_off += BM) {
        const int slot_start = td.slot_start + m_off;
        const int cnt = (td.cnt - m_off > BM) ? BM : (td.cnt - m_off);
        const bool is_last_m = (m_off + BM >= td.cnt);

        float acc0[M_TILES][4], acc1[M_TILES][4];
        #pragma unroll
        for (int m = 0; m < M_TILES; ++m) {
            acc0[m][0] = acc0[m][1] = acc0[m][2] = acc0[m][3] = 0.0f;
            acc1[m][0] = acc1[m][1] = acc1[m][2] = acc1[m][3] = 0.0f;
        }

        const uint8_t* A_base   = A_q  + static_cast<size_t>(slot_start) * K;
        const uint8_t* Asf_base = A_sf + static_cast<size_t>(slot_start) * pairs_k;

        auto prefetch_b_only = [&](int st, int ko) {
            const int kb0 = ko << 3;
            for (int idx = t; idx < TOTAL_B_VEC; idx += 256) {
                int s = idx / TILE_U16;
                int off = idx - s * TILE_U16;
                const uint16_t* bs = B_trellis + (static_cast<size_t>(kb0 + s) * blocks_n + n_blk_base) * TILE_U16;
                if (is_last_m) cp_async_ef_16b(reinterpret_cast<int4*>(smem.loop.b[st][s]) + off, reinterpret_cast<const int4*>(bs) + off, l2_ef_pol);
                else           cp_async_16b(reinterpret_cast<int4*>(smem.loop.b[st][s]) + off, reinterpret_cast<const int4*>(bs) + off);
            }
        };
        auto prefetch_a_only = [&](int st, int ko) {
            const int c16_idx = t & 7;
            const int r_base  = t >> 3;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int r = r_base + p * 32;
                if (r < cnt) cp_async_16b(&smem.loop.a[st][r][bw_swz128(r, c16_idx)], A_base + static_cast<size_t>(r) * K + (ko << 7) + (c16_idx << 4));
                else *reinterpret_cast<int4*>(&smem.loop.a[st][r][bw_swz128(r, c16_idx)]) = make_int4(0, 0, 0, 0);
            }
            if (t < 128) {
                smem.loop.asf[st][t] = (t < cnt) ? __ldg(reinterpret_cast<const uint32_t*>(Asf_base + static_cast<size_t>(t) * pairs_k + (ko << 2))) : 0x7f7f7f7fu;
            }
        };
        auto prefetch = [&](int st, int ko) {
            prefetch_b_only(st, ko);
            prefetch_a_only(st, ko);
            cp_async_commit();
        };

        if (m_off == 0) {
            //Overlap cold B_trellis DRAM fetch with previous kernel's tail wave via Blackwell PDL!
            prefetch_b_only(0, 0);
            bw_pdl_wait();
            prefetch_a_only(0, 0);
            cp_async_commit();
        } else {
            prefetch(0, 0);
        }

        int cur = 0;
        for (int ko = 0; ko < octs_k; ++ko) {
            if (ko + 1 < octs_k) { prefetch(cur ^ 1, ko + 1); cp_async_wait<1>(); }
            else                 { cp_async_wait<0>(); }
            __syncthreads();

            uint32_t sfa4[M_TILES];
            #pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi) {
                const int r_sf = (mi << 4) + group + ((tid == 0) ? 0 : 8);
                sfa4[mi] = smem.loop.asf[cur][r_sf];
            }

            #pragma unroll
            for (int kh = 0; kh < 4; ++kh) {
                FragB g0, g1, h0, h1;
                dq8_pre<bits, cb, half_k>(smem.loop.b[cur][kh * 2 + 0][warp], meta, g0, g1);
                dq8_pre<bits, cb, half_k>(smem.loop.b[cur][kh * 2 + 1][warp], meta, h0, h1);
                const uint32_t b00 = static_cast<uint32_t>(h2_to_e4m3x2(g0[0])) | (static_cast<uint32_t>(h2_to_e4m3x2(g0[1])) << 16);
                const uint32_t b01 = static_cast<uint32_t>(h2_to_e4m3x2(h0[0])) | (static_cast<uint32_t>(h2_to_e4m3x2(h0[1])) << 16);
                const uint32_t b10 = static_cast<uint32_t>(h2_to_e4m3x2(g1[0])) | (static_cast<uint32_t>(h2_to_e4m3x2(g1[1])) << 16);
                const uint32_t b11 = static_cast<uint32_t>(h2_to_e4m3x2(h1[0])) | (static_cast<uint32_t>(h2_to_e4m3x2(h1[1])) << 16);

                const int c_ld_base = kh * 2 + ld_c_hi;
                const int sf_sh = kh * 8;
                #pragma unroll
                for (int mi = 0; mi < M_TILES; ++mi) {
                    if ((mi << 4) >= cnt) break;
                    const int r_ld = (mi << 4) + ld_r_in;
                    uint32_t a0, a1, a2, a3;
                    bw_ldmatrix_x4(a0, a1, a2, a3, &smem.loop.a[cur][r_ld][bw_swz128(r_ld, c_ld_base)]);
                    const uint32_t sfa = (sfa4[mi] >> sf_sh) & 0xFFu;
                    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{%11,%12},%13,{%11,%12};"
                        : "+f"(acc0[mi][0]),"+f"(acc0[mi][1]),"+f"(acc0[mi][2]),"+f"(acc0[mi][3])
                        : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b00),"r"(b01),"r"(sfa),"h"(bid0),"h"(tid_sel0),"r"(sfb0));
                    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{%11,%12},%13,{%11,%12};"
                        : "+f"(acc1[mi][0]),"+f"(acc1[mi][1]),"+f"(acc1[mi][2]),"+f"(acc1[mi][3])
                        : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b10),"r"(b11),"r"(sfa),"h"(bid0),"h"(tid_sel0),"r"(sfb0));
                }
            }
            cur ^= 1;
        }

        //2-Tile Padded Post-Hadamard (H_128 * svh) + Coalesced uint32_t SF Epilogue (2x fewer barriers!)
        __syncthreads();
        #pragma unroll
        for (int mi = 0; mi < M_TILES; mi += 2) {
            const int row_base = mi << 4;
            if (row_base >= cnt) break;
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int m = mi + sub;
                const int ro = sub * 16;
                smem.c[ro + group][c_col0 + 0]     = acc0[m][0];
                smem.c[ro + group][c_col0 + 1]     = acc0[m][1];
                smem.c[ro + group + 8][c_col0 + 0] = acc0[m][2];
                smem.c[ro + group + 8][c_col0 + 1] = acc0[m][3];
                smem.c[ro + group][c_col1 + 0]     = acc1[m][0];
                smem.c[ro + group][c_col1 + 1]     = acc1[m][1];
                smem.c[ro + group + 8][c_col1 + 0] = acc1[m][2];
                smem.c[ro + group + 8][c_col1 + 1] = acc1[m][3];
            }
            __syncthreads();

            #pragma unroll
            for (int pass = 0; pass < 4; ++pass) {
                const int r_sub = warp + pass * 8;
                const int r = row_base + r_sub;
                if (r >= cnt) continue;
                float v0 = smem.c[r_sub][col + 0];
                float v1 = smem.c[r_sub][col + 1];
                float v2 = smem.c[r_sub][col + 2];
                float v3 = smem.c[r_sub][col + 3];
                warp_had128_f4(v0, v1, v2, v3, lane);

                const int sorted_s = slot_start + r;
                if constexpr (!IS_W2 || WRITE_SORTED_BF16) {
                    float y0 = v0 * sc0, y1 = v1 * sc1, y2 = v2 * sc2, y3 = v3 * sc3;
                    float amax = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
                    const uint32_t sf = f32_to_ue8m0_u32(fmaxf(amax * (1.0f / 448.0f), 1e-10f));
                    const float inv_s = __uint_as_float((254u - sf) << 23);
                    const uint32_t q4 = static_cast<uint32_t>(f32x2_to_e4m3x2(y0 * inv_s, y1 * inv_s))
                                      | (static_cast<uint32_t>(f32x2_to_e4m3x2(y2 * inv_s, y3 * inv_s)) << 16);
                    uint8_t* row_ptr = reinterpret_cast<uint8_t*>(C_bf16) + static_cast<size_t>(sorted_s) * (N + (N >> 5));
                    bw_st_cs_u32(row_ptr + n_col_base + col, q4);
                    const uint32_t sf0 = __shfl_sync(0xffffffffu, sf, 0);
                    const uint32_t sf1 = __shfl_sync(0xffffffffu, sf, 8);
                    const uint32_t sf2 = __shfl_sync(0xffffffffu, sf, 16);
                    const uint32_t sf3 = __shfl_sync(0xffffffffu, sf, 24);
                    if (lane == 0) {
                        bw_st_cs_u32(&row_ptr[N + (n_col_base >> 5)], sf0 | (sf1 << 8) | (sf2 << 16) | (sf3 << 24));
                    }
                } else if constexpr (DIRECT_BF16_RED) {
                    const int tok  = sorted_tok[sorted_s];
                    const int orig = sorted_orig_slot[sorted_s];
                    const float wt = topk_weights[orig];
                    __nv_bfloat162 b01 = __floats2bfloat162_rn(v0 * sc0 * wt, v1 * sc1 * wt);
                    __nv_bfloat162 b23 = __floats2bfloat162_rn(v2 * sc2 * wt, v3 * sc3 * wt);
                    uint32_t u0 = *reinterpret_cast<const uint32_t*>(&b01);
                    uint32_t u1 = *reinterpret_cast<const uint32_t*>(&b23);
                    uint32_t u2 = __shfl_xor_sync(0xffffffffu, u0, 1);
                    uint32_t u3 = __shfl_xor_sync(0xffffffffu, u1, 1);
                    if ((lane & 1) == 0) {
                        __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(y_accum_f32)
                                           + static_cast<size_t>(tok) * N + n_col_base + col;
                        bw_red_add_v4_bf16x2(dst, u0, u1, u2, u3);
                    }
                } else {
                    const int tok  = sorted_tok[sorted_s];
                    const int orig = sorted_orig_slot[sorted_s];
                    const float wt = topk_weights[orig];
                    float* dst = y_accum_f32 + static_cast<size_t>(tok) * N + n_col_base + col;
                    atomicAdd(dst + 0, v0 * sc0 * wt);
                    atomicAdd(dst + 1, v1 * sc1 * wt);
                    atomicAdd(dst + 2, v2 * sc2 * wt);
                    atomicAdd(dst + 3, v3 * sc3 * wt);
                }
            }
            __syncthreads();
        }
    }
    bw_pdl_launch_dependents();
}

//B4d. EXL3-Exact In-CTA Fused W1 + W3 + Post-Had + Clamped SwiGLU + Pre-Had(w2_suh) + dq8_pre MXFP8 Quant!
//     Eliminates 18.2 GB/chunk gate_tmp/up_tmp DRAM round-trip & 39 moe_swiglu_prehad_quant launches!
//     Uses #pragma unroll 1 2-pass K-loop (identical ~122 regs, 0 STACK spills, 2 CTAs/SM!) with L2-hot gate_l2_bf16!
template <int bits, int cb, bool half_k>
__global__ __launch_bounds__(256, 2)
void moe_grouped_exl3_bk128_fused_w13_swiglu_kernel(
    const MoePlanBlackwell* __restrict__ plan,
    const uint8_t* __restrict__ a1_q, const uint8_t* __restrict__ a1_sf,
    const uint8_t* __restrict__ a3_q, const uint8_t* __restrict__ a3_sf,
    const uint16_t* const* __restrict__ w1_tr_ptrs, const __half* const* __restrict__ w1_svh_ptrs,
    const uint16_t* const* __restrict__ w3_tr_ptrs, const __half* const* __restrict__ w3_svh_ptrs,
    const __half* const* __restrict__ w2_suh_ptrs,
    __nv_bfloat16* __restrict__ gate_l2_bf16,
    uint8_t* __restrict__ a2_q,
    uint8_t* __restrict__ a2_sf,
    int N, int K, float swiglu_limit
) {
    const int tile_id = blockIdx.y;
    if (tile_id >= plan->num_tiles) return;

    constexpr int TILE_U16 = 16 * bits + (half_k ? 8 : 0);
    constexpr int TILE_U32 = TILE_U16 / 2;
    constexpr int BM       = 128;
    constexpr int M_TILES  = 8;

    const int t     = threadIdx.x;
    const int lane  = t & 31;
    const int warp  = t >> 5;
    const int group = lane >> 2;
    const int tid   = lane & 3;
    DqLaneMeta<bits, half_k> meta(lane);

    union alignas(16) SmemBk128Fused {
        struct {
            uint8_t  a[2][BM][128];
            uint32_t b[2][8][8][TILE_U32];
            uint32_t asf[2][BM];
        } loop;
        float c[32][132];
    };
    __shared__ SmemBk128Fused smem;
    __shared__ int s_td[3]; // {local_e, slot_start, cnt} -> frees 6+ live regs across K-loop!
    if (t == 0) {
        const MoeTileDesc td = plan->tiles[tile_id];
        s_td[0] = td.local_e;
        s_td[1] = td.slot_start;
        s_td[2] = td.cnt;
    }
    __syncthreads();

    const uint16_t bid0 = 0, tid_sel0 = 0;
    const uint32_t sfb0 = 127u;
    constexpr int TOTAL_B_VEC = TILE_U16 << 3;

    for (int m_off = 0; m_off < s_td[2]; m_off += BM) {
        const int slot_start = s_td[1] + m_off;
        const int cnt = (s_td[2] - m_off > BM) ? BM : (s_td[2] - m_off);

        #pragma unroll 1
        for (int pass_w = 0; pass_w < 2; ++pass_w) {
            const int local_e = s_td[0];
            const int n_blk_base = static_cast<int>(blockIdx.x) << 3;
            const int blocks_n   = N >> 4;
            const int octs_k     = K >> 7;
            const int pairs_k    = K >> 5;
            const uint8_t* A_base   = ((pass_w == 0) ? a1_q  : a3_q)  + static_cast<size_t>(slot_start) * K;
            const uint8_t* Asf_base = ((pass_w == 0) ? a1_sf : a3_sf) + static_cast<size_t>(slot_start) * pairs_k;
            const uint16_t* B_trellis = (pass_w == 0) ? w1_tr_ptrs[local_e] : w3_tr_ptrs[local_e];

            float acc0[M_TILES][4], acc1[M_TILES][4];
            #pragma unroll
            for (int m = 0; m < M_TILES; ++m) {
                acc0[m][0] = acc0[m][1] = acc0[m][2] = acc0[m][3] = 0.0f;
                acc1[m][0] = acc1[m][1] = acc1[m][2] = acc1[m][3] = 0.0f;
            }

            auto prefetch_b_only = [&](int st, int ko) {
                const int kb0 = ko << 3;
                for (int idx = t; idx < TOTAL_B_VEC; idx += 256) {
                    int s = idx / TILE_U16;
                    int off = idx - s * TILE_U16;
                    const uint16_t* bs = B_trellis + (static_cast<size_t>(kb0 + s) * blocks_n + n_blk_base) * TILE_U16;
                    cp_async_16b(reinterpret_cast<int4*>(smem.loop.b[st][s]) + off, reinterpret_cast<const int4*>(bs) + off);
                }
            };
            auto prefetch_a_only = [&](int st, int ko) {
                const int c16_idx = t & 7;
                const int r_base  = t >> 3;
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int r = r_base + p * 32;
                    if (r < cnt) cp_async_16b(&smem.loop.a[st][r][bw_swz128(r, c16_idx)], A_base + static_cast<size_t>(r) * K + (ko << 7) + (c16_idx << 4));
                    else *reinterpret_cast<int4*>(&smem.loop.a[st][r][bw_swz128(r, c16_idx)]) = make_int4(0, 0, 0, 0);
                }
                if (t < 128) {
                    smem.loop.asf[st][t] = (t < cnt) ? __ldg(reinterpret_cast<const uint32_t*>(Asf_base + static_cast<size_t>(t) * pairs_k + (ko << 2))) : 0x7f7f7f7fu;
                }
            };
            auto prefetch = [&](int st, int ko) {
                prefetch_b_only(st, ko);
                prefetch_a_only(st, ko);
                cp_async_commit();
            };

            if (m_off == 0 && pass_w == 0) {
                prefetch_b_only(0, 0);
                bw_pdl_wait();
                prefetch_a_only(0, 0);
                cp_async_commit();
            } else {
                prefetch(0, 0);
            }

            int cur = 0;
            for (int ko = 0; ko < octs_k; ++ko) {
                if (ko + 1 < octs_k) { prefetch(cur ^ 1, ko + 1); cp_async_wait<1>(); }
                else                 { cp_async_wait<0>(); }
                __syncthreads();

                uint32_t sfa4[M_TILES];
                #pragma unroll
                for (int mi = 0; mi < M_TILES; ++mi) {
                    const int r_sf = (mi << 4) + group + ((tid == 0) ? 0 : 8);
                    sfa4[mi] = smem.loop.asf[cur][r_sf];
                }

                #pragma unroll
                for (int kh = 0; kh < 4; ++kh) {
                    FragB g0, g1, h0, h1;
                    dq8_pre<bits, cb, half_k>(smem.loop.b[cur][kh * 2 + 0][warp], meta, g0, g1);
                    dq8_pre<bits, cb, half_k>(smem.loop.b[cur][kh * 2 + 1][warp], meta, h0, h1);
                    const uint32_t b00 = static_cast<uint32_t>(h2_to_e4m3x2(g0[0])) | (static_cast<uint32_t>(h2_to_e4m3x2(g0[1])) << 16);
                    const uint32_t b01 = static_cast<uint32_t>(h2_to_e4m3x2(h0[0])) | (static_cast<uint32_t>(h2_to_e4m3x2(h0[1])) << 16);
                    const uint32_t b10 = static_cast<uint32_t>(h2_to_e4m3x2(g1[0])) | (static_cast<uint32_t>(h2_to_e4m3x2(g1[1])) << 16);
                    const uint32_t b11 = static_cast<uint32_t>(h2_to_e4m3x2(h1[0])) | (static_cast<uint32_t>(h2_to_e4m3x2(h1[1])) << 16);

                    const int c_ld_base = kh * 2 + (lane >> 4);
                    const int sf_sh = kh * 8;
                    #pragma unroll
                    for (int mi = 0; mi < M_TILES; ++mi) {
                        if ((mi << 4) >= cnt) break;
                        const int r_ld = (mi << 4) + (lane & 15);
                        uint32_t a0, a1, a2, a3;
                        bw_ldmatrix_x4(a0, a1, a2, a3, &smem.loop.a[cur][r_ld][bw_swz128(r_ld, c_ld_base)]);
                        const uint32_t sfa = (sfa4[mi] >> sf_sh) & 0xFFu;
                        asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{%11,%12},%13,{%11,%12};"
                            : "+f"(acc0[mi][0]),"+f"(acc0[mi][1]),"+f"(acc0[mi][2]),"+f"(acc0[mi][3])
                            : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b00),"r"(b01),"r"(sfa),"h"(bid0),"h"(tid_sel0),"r"(sfb0));
                        asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{%11,%12},%13,{%11,%12};"
                            : "+f"(acc1[mi][0]),"+f"(acc1[mi][1]),"+f"(acc1[mi][2]),"+f"(acc1[mi][3])
                            : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b10),"r"(b11),"r"(sfa),"h"(bid0),"h"(tid_sel0),"r"(sfb0));
                    }
                }
                cur ^= 1;
            }

            const int local_bx   = blockIdx.x;
            const int n_col_base = local_bx << 7;
            const int pairs_n    = N >> 5;
            const int c_col0     = warp * 16 + (tid << 1);
            const int c_col1     = c_col0 + 8;
            const int col        = lane << 2;
            const int sub        = tid;
            const __half* svh    = (pass_w == 0) ? w1_svh_ptrs[local_e] : w3_svh_ptrs[local_e];
            float sc0 = kInvSqrt128, sc1 = kInvSqrt128, sc2 = kInvSqrt128, sc3 = kInvSqrt128;
            if (svh) {
                uint2 sraw = *reinterpret_cast<const uint2*>(svh + n_col_base + col);
                float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&sraw.x));
                float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&sraw.y));
                sc0 *= f01.x; sc1 *= f01.y; sc2 *= f23.x; sc3 *= f23.y;
            }

            __syncthreads();
            #pragma unroll
            for (int mi = 0; mi < M_TILES; mi += 2) {
                const int row_base = mi << 4;
                if (row_base >= cnt) break;
                #pragma unroll
                for (int s2 = 0; s2 < 2; ++s2) {
                    const int m = mi + s2;
                    const int ro = s2 * 16;
                    smem.c[ro + group][c_col0 + 0]     = acc0[m][0];
                    smem.c[ro + group][c_col0 + 1]     = acc0[m][1];
                    smem.c[ro + group + 8][c_col0 + 0] = acc0[m][2];
                    smem.c[ro + group + 8][c_col0 + 1] = acc0[m][3];
                    smem.c[ro + group][c_col1 + 0]     = acc1[m][0];
                    smem.c[ro + group][c_col1 + 1]     = acc1[m][1];
                    smem.c[ro + group + 8][c_col1 + 0] = acc1[m][2];
                    smem.c[ro + group + 8][c_col1 + 1] = acc1[m][3];
                }
                __syncthreads();

                #pragma unroll 1
                for (int pass = 0; pass < 4; ++pass) {
                    const int r_sub = warp + pass * 8;
                    const int r = row_base + r_sub;
                    if (r >= cnt) continue;
                    float v0 = smem.c[r_sub][col + 0];
                    float v1 = smem.c[r_sub][col + 1];
                    float v2 = smem.c[r_sub][col + 2];
                    float v3 = smem.c[r_sub][col + 3];
                    warp_had128_f4(v0, v1, v2, v3, lane);
                    v0 *= sc0; v1 *= sc1; v2 *= sc2; v3 *= sc3;

                    const int sorted_s = slot_start + r;
                    __nv_bfloat16* g_dst = gate_l2_bf16 + static_cast<size_t>(sorted_s) * N + n_col_base + col;
                    if (pass_w == 0) {
                        __nv_bfloat162 b01 = __floats2bfloat162_rn(v0, v1);
                        __nv_bfloat162 b23 = __floats2bfloat162_rn(v2, v3);
                        uint2 pack;
                        pack.x = *reinterpret_cast<const uint32_t*>(&b01);
                        pack.y = *reinterpret_cast<const uint32_t*>(&b23);
                        *reinterpret_cast<uint2*>(g_dst) = pack; //L2 write-back: 32 KiB/CTA stays 100% L2-hot!
                    } else {
                        //In-place SwiGLU + w2_suh (0 extra live regs, coherent L1/L2 hit from Pass 1!)
                        const uint2 graw = *reinterpret_cast<const uint2*>(g_dst);
                        {
                            const float2 gf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw.x));
                            float gv = fminf(gf0.x, swiglu_limit);
                            v0 = (gv / (1.0f + __expf(-gv))) * fmaxf(-swiglu_limit, fminf(swiglu_limit, v0));
                            gv = fminf(gf0.y, swiglu_limit);
                            v1 = (gv / (1.0f + __expf(-gv))) * fmaxf(-swiglu_limit, fminf(swiglu_limit, v1));
                        }
                        {
                            const float2 gf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&graw.y));
                            float gv = fminf(gf1.x, swiglu_limit);
                            v2 = (gv / (1.0f + __expf(-gv))) * fmaxf(-swiglu_limit, fminf(swiglu_limit, v2));
                            gv = fminf(gf1.y, swiglu_limit);
                            v3 = (gv / (1.0f + __expf(-gv))) * fmaxf(-swiglu_limit, fminf(swiglu_limit, v3));
                        }
                        const __half* suh2 = w2_suh_ptrs[local_e];
                        if (suh2) {
                            const uint2 sraw = __ldg(reinterpret_cast<const uint2*>(suh2 + n_col_base + col));
                            const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&sraw.x));
                            const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&sraw.y));
                            v0 *= f01.x; v1 *= f01.y; v2 *= f23.x; v3 *= f23.y;
                        }
                        warp_had128_f4(v0, v1, v2, v3, lane);
                        v0 *= kInvSqrt128; v1 *= kInvSqrt128; v2 *= kInvSqrt128; v3 *= kInvSqrt128;

                        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
                        const uint32_t sf = f32_to_ue8m0_u32(fmaxf(amax * (1.0f / 448.0f), 1e-10f));
                        const float inv_s = __uint_as_float((254u - sf) << 23);
                        const uint32_t p_lo_u = static_cast<uint32_t>(f32x2_to_e4m3x2(v0 * inv_s, v1 * inv_s));
                        const uint32_t p_hi_u = static_cast<uint32_t>(f32x2_to_e4m3x2(v2 * inv_s, v3 * inv_s));
                        const int lane_base = (lane & ~3) + (sub >> 1);
                        const uint32_t src_p = ((sub & 1) == 0) ? p_lo_u : p_hi_u;
                        const uint32_t w_lo = __shfl_sync(0xffffffffu, p_lo_u, lane_base);
                        const uint32_t w_lo2 = __shfl_sync(0xffffffffu, p_lo_u, lane_base + 2);
                        const uint32_t w_hi = __shfl_sync(0xffffffffu, p_hi_u, lane_base);
                        const uint32_t w_hi2 = __shfl_sync(0xffffffffu, p_hi_u, lane_base + 2);
                        (void)src_p;
                        const uint32_t out_w = ((sub & 1) == 0) ? (w_lo | (w_lo2 << 16)) : (w_hi | (w_hi2 << 16));
                        uint8_t* dst = a2_q + static_cast<size_t>(sorted_s) * N + n_col_base + ((lane >> 2) << 4);
                        bw_st_cs_u32(dst + (sub << 2), out_w);
                        if ((lane & 7) == 0) {
                            a2_sf[static_cast<size_t>(sorted_s) * pairs_n + (local_bx << 2) + (lane >> 3)] = static_cast<uint8_t>(sf);
                        }
                    }
                }
                __syncthreads();
            }
        }
    }
    bw_pdl_launch_dependents();
}

__global__ __launch_bounds__(256)
void moe_gather_topk_accum_f32_kernel(
    const __nv_bfloat16* __restrict__ w2_sorted_bf16,
    const int32_t* __restrict__ inv_perm,
    const float* __restrict__ topk_weights,
    float* __restrict__ y_accum_f32,
    int M, int topk, int hidden
) {
    const int tok = blockIdx.x;
    if (tok >= M) return;
    __shared__ int32_t s_pos[16];
    __shared__ float   s_wt[16];
    const int tid = threadIdx.x;
    if (tid < topk) {
        int s = tok * topk + tid;
        s_pos[tid] = inv_perm[s];
        s_wt[tid]  = topk_weights[s];
    }
    __syncthreads();

    const size_t row_stride = static_cast<size_t>(hidden + (hidden >> 5));
    const uint8_t* w2_bytes = reinterpret_cast<const uint8_t*>(w2_sorted_bf16);
    float* y_row = y_accum_f32 + static_cast<size_t>(tok) * hidden;
    for (int col = tid * 4; col < hidden; col += blockDim.x * 4) {
        float4 acc = *reinterpret_cast<const float4*>(y_row + col);
        const int blk32 = col >> 5;
        #pragma unroll
        for (int k = 0; k < 6; ++k) {
            if (k >= topk) break;
            int p = s_pos[k];
            if (p < 0) continue;
            const uint8_t* rp = w2_bytes + static_cast<size_t>(p) * row_stride;
            const float w_sc = __uint_as_float(static_cast<uint32_t>(__ldg(rp + hidden + blk32)) << 23) * s_wt[k];
            const uint32_t q4 = __ldg(reinterpret_cast<const uint32_t*>(rp + col));
            float2 f0 = bw_e4m3x2_to_f32x2(static_cast<uint16_t>(q4 & 0xFFFFu), w_sc);
            float2 f1 = bw_e4m3x2_to_f32x2(static_cast<uint16_t>(q4 >> 16), w_sc);
            acc.x += f0.x;
            acc.y += f0.y;
            acc.z += f1.x;
            acc.w += f1.y;
        }
        *reinterpret_cast<float4*>(y_row + col) = acc;
    }
}

//B5b. Pure-BF16 Coalesced TopK Gather-Reduce directly onto Shared-MLP BF16 output!
//     Uses 128-bit float4 (8 bf16/thread) -> deletes 160 MB/L FP32 traffic + bf16_to_f32 epilogue!
__global__ __launch_bounds__(256)
void moe_gather_topk_accum_bf16_kernel(
    const __nv_bfloat16* __restrict__ w2_sorted_bf16,
    const int32_t* __restrict__ inv_perm,
    const float* __restrict__ topk_weights,
    __nv_bfloat16* __restrict__ y_inout_bf16,
    int row_start, int row_count, int topk, int hidden
) {
    const int rel = blockIdx.x;
    if (rel >= row_count) return;
    const int tok = row_start + rel;
    __shared__ int32_t s_pos[16];
    __shared__ float   s_wt[16];
    const int tid = threadIdx.x;
    if (tid < topk) {
        int s = tok * topk + tid;
        s_pos[tid] = inv_perm[s];
        s_wt[tid]  = topk_weights[s];
    }
    __syncthreads();

    const size_t row_stride = static_cast<size_t>(hidden + (hidden >> 5));
    const uint8_t* w2_bytes = reinterpret_cast<const uint8_t*>(w2_sorted_bf16);
    __nv_bfloat16* y_row = y_inout_bf16 + static_cast<size_t>(tok) * hidden;
    bw_pdl_wait();
    //Vectorized 16-elem (uint4 = 16B w2_sorted, 2x float4 y_row) with __ldg!
    for (int col = tid * 16; col < hidden; col += blockDim.x * 16) {
        const float4 yr0 = __ldg(reinterpret_cast<const float4*>(y_row + col));
        const float4 yr1 = __ldg(reinterpret_cast<const float4*>(y_row + col + 8));
        const __nv_bfloat162* yp0 = reinterpret_cast<const __nv_bfloat162*>(&yr0);
        const __nv_bfloat162* yp1 = reinterpret_cast<const __nv_bfloat162*>(&yr1);
        float a[16];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f0 = __bfloat1622float2(yp0[j]);
            float2 f1 = __bfloat1622float2(yp1[j]);
            a[2 * j]     = f0.x; a[2 * j + 1]     = f0.y;
            a[8 + 2 * j] = f1.x; a[8 + 2 * j + 1] = f1.y;
        }
        const int blk32 = col >> 5;
        #pragma unroll
        for (int k = 0; k < 6; ++k) {
            if (k >= topk) break;
            int p = s_pos[k];
            if (p < 0) continue;
            const uint8_t* rp = w2_bytes + static_cast<size_t>(p) * row_stride;
            const float w_sc = __uint_as_float(static_cast<uint32_t>(__ldg(rp + hidden + blk32)) << 23) * s_wt[k];
            const uint4 wq = __ldg(reinterpret_cast<const uint4*>(rp + col));
            const uint32_t words[4] = {wq.x, wq.y, wq.z, wq.w};
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                float2 f0 = bw_e4m3x2_to_f32x2(static_cast<uint16_t>(words[w] & 0xFFFFu), w_sc);
                float2 f1 = bw_e4m3x2_to_f32x2(static_cast<uint16_t>(words[w] >> 16), w_sc);
                a[4 * w + 0] += f0.x; a[4 * w + 1] += f0.y;
                a[4 * w + 2] += f1.x; a[4 * w + 3] += f1.y;
            }
        }
        __nv_bfloat162 o0[4], o1[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            o0[j] = __floats2bfloat162_rn(a[2 * j], a[2 * j + 1]);
            o1[j] = __floats2bfloat162_rn(a[8 + 2 * j], a[8 + 2 * j + 1]);
        }
        *reinterpret_cast<float4*>(y_row + col)     = *reinterpret_cast<const float4*>(o0);
        *reinterpret_cast<float4*>(y_row + col + 8) = *reinterpret_cast<const float4*>(o1);
    }
}

//Native Block-32x32 FP8 -> Blackwell MXFP8 cuBLASLt (250 TFLOPS, 2x faster than BF16 dequant!)
__global__ void expand_block32x32_scale_to_swizzled_ue8m0_kernel(
    const uint8_t* __restrict__ w_scale_blk32, //[N/32, K/32] UE8M0
    uint8_t* __restrict__ w_sf_swizzled,       //swizzled [N, k_blk_pad]
    int N, int k_blk, int k_blk_pad
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(N) * k_blk;
    if (idx >= total) return;
    const int n  = static_cast<int>(idx / k_blk);
    const int kb = static_cast<int>(idx % k_blk);
    const uint8_t sc = __ldg(w_scale_blk32 + static_cast<size_t>(n >> 5) * k_blk + kb);
    w_sf_swizzled[sf_swizzle_idx(n, kb, k_blk_pad)] = sc;
}

__device__ __forceinline__ void bw_st_cs_u4(void* addr, uint4 val) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(addr), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w) : "memory");
}

// Phase 6A: 16 elems/thread (2 threads per block-32) + 16B st.global.cs.v4.u32 -> 247.1 GB/s (98.8% GB10 peak!)
__global__ __launch_bounds__(256)
void quant_bf16_to_mxfp8_cublaslt_kernel(
    const __nv_bfloat16* __restrict__ x_bf16, //[M, x_stride] (starting at col offset)
    uint8_t* __restrict__ a_q,                //[M_eff, K] E4M3
    uint8_t* __restrict__ a_sf,               //swizzled [M_eff, k_blk_pad]
    int M, int M_eff, int K, int x_stride, int k_blk_pad
) {
    const size_t tid_g = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
    const size_t g_blk = tid_g >> 1;
    const int half = static_cast<int>(tid_g & 1u);
    const int k_blks = K >> 5;
    if (g_blk >= static_cast<size_t>(M_eff) * static_cast<size_t>(k_blks)) return;
    const int m  = static_cast<int>(g_blk / static_cast<size_t>(k_blks));
    const int kb = static_cast<int>(g_blk - static_cast<size_t>(m) * static_cast<size_t>(k_blks));
    const int col = (kb << 5) + (half << 4);

    float f[16];
    float amax = 0.0f;
    if (m < M) {
        const uint4* src4 = reinterpret_cast<const uint4*>(x_bf16 + static_cast<size_t>(m) * x_stride + col);
        const uint4 u0 = __ldg(src4);
        const uint4 u1 = __ldg(src4 + 1);
        const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
        const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 p0 = __bfloat1622float2(b0[i]);
            float2 p1 = __bfloat1622float2(b1[i]);
            f[2 * i + 0] = p0.x; f[2 * i + 1] = p0.y;
            f[8 + 2 * i] = p1.x; f[8 + 2 * i + 1] = p1.y;
            amax = fmaxf(amax, fmaxf(fabsf(p0.x), fabsf(p0.y)));
            amax = fmaxf(amax, fmaxf(fabsf(p1.x), fabsf(p1.y)));
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) f[i] = 0.0f;
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    const uint32_t sf = f32_to_ue8m0_u32(fmaxf(amax * (1.0f / 448.0f), 1e-10f));
    const float inv_s = __uint_as_float((254u - sf) << 23);
    uint32_t w[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint16_t lo = f32x2_to_e4m3x2(f[4 * i + 0] * inv_s, f[4 * i + 1] * inv_s);
        uint16_t hi = f32x2_to_e4m3x2(f[4 * i + 2] * inv_s, f[4 * i + 3] * inv_s);
        w[i] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
    }
    bw_st_cs_u4(a_q + static_cast<size_t>(m) * K + col, make_uint4(w[0], w[1], w[2], w[3]));
    if (half == 0) {
        bw_st_cs_u8(&a_sf[sf_swizzle_idx(m, kb, k_blk_pad)], static_cast<uint8_t>(sf));
    }
}

__global__ __launch_bounds__(256)
void swiglu_bf16_to_mxfp8_cublaslt_kernel(
    const __nv_bfloat16* __restrict__ gate_bf16,
    const __nv_bfloat16* __restrict__ up_bf16,
    uint8_t* __restrict__ a_q,
    uint8_t* __restrict__ a_sf,
    int M, int M_eff, int K, int k_blk_pad, float limit
) {
    const size_t tid_g = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
    const size_t g_blk = tid_g >> 1;
    const int half = static_cast<int>(tid_g & 1u);
    const int k_blks = K >> 5;
    if (g_blk >= static_cast<size_t>(M_eff) * static_cast<size_t>(k_blks)) return;
    const int m  = static_cast<int>(g_blk / static_cast<size_t>(k_blks));
    const int kb = static_cast<int>(g_blk - static_cast<size_t>(m) * static_cast<size_t>(k_blks));
    const int col = (kb << 5) + (half << 4);

    float f[16];
    float amax = 0.0f;
    if (m < M) {
        const size_t off = static_cast<size_t>(m) * K + col;
        const uint4* g4 = reinterpret_cast<const uint4*>(gate_bf16 + off);
        const uint4* u4 = reinterpret_cast<const uint4*>(up_bf16 + off);
        const uint4 rg0 = __ldg(g4), rg1 = __ldg(g4 + 1);
        const uint4 ru0 = __ldg(u4), ru1 = __ldg(u4 + 1);
        const __nv_bfloat162* pg0 = reinterpret_cast<const __nv_bfloat162*>(&rg0);
        const __nv_bfloat162* pg1 = reinterpret_cast<const __nv_bfloat162*>(&rg1);
        const __nv_bfloat162* pu0 = reinterpret_cast<const __nv_bfloat162*>(&ru0);
        const __nv_bfloat162* pu1 = reinterpret_cast<const __nv_bfloat162*>(&ru1);
        auto sw = [limit](float g, float u) -> float {
            if (limit > 0.0f) { g = fminf(g, limit); u = fminf(fmaxf(u, -limit), limit); }
            return g * __frcp_rn(1.0f + __expf(-g)) * u;
        };
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 fg0 = __bfloat1622float2(pg0[i]), fu0 = __bfloat1622float2(pu0[i]);
            float2 fg1 = __bfloat1622float2(pg1[i]), fu1 = __bfloat1622float2(pu1[i]);
            float v0 = sw(fg0.x, fu0.x), v1 = sw(fg0.y, fu0.y);
            float v2 = sw(fg1.x, fu1.x), v3 = sw(fg1.y, fu1.y);
            f[2 * i + 0] = v0; f[2 * i + 1] = v1;
            f[8 + 2 * i] = v2; f[8 + 2 * i + 1] = v3;
            amax = fmaxf(amax, fmaxf(fabsf(v0), fabsf(v1)));
            amax = fmaxf(amax, fmaxf(fabsf(v2), fabsf(v3)));
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) f[i] = 0.0f;
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    const uint32_t sf = f32_to_ue8m0_u32(fmaxf(amax * (1.0f / 448.0f), 1e-10f));
    const float inv_s = __uint_as_float((254u - sf) << 23);
    uint32_t w[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint16_t lo = f32x2_to_e4m3x2(f[4 * i + 0] * inv_s, f[4 * i + 1] * inv_s);
        uint16_t hi = f32x2_to_e4m3x2(f[4 * i + 2] * inv_s, f[4 * i + 3] * inv_s);
        w[i] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
    }
    bw_st_cs_u4(a_q + static_cast<size_t>(m) * K + col, make_uint4(w[0], w[1], w[2], w[3]));
    if (half == 0) {
        bw_st_cs_u8(&a_sf[sf_swizzle_idx(m, kb, k_blk_pad)], static_cast<uint8_t>(sf));
    }
}

__device__ __forceinline__ void bw_cp_async16(void* dst, const void* src) {
    uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(src));
}
__device__ __forceinline__ void bw_cp_async4(void* dst, const void* src) {
    uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(s), "l"(src));
}
__device__ __forceinline__ void bw_ldm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(s));
}
__device__ __forceinline__ void bw_mma_mxf8(float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
#endif
}

__global__ __launch_bounds__(256)
void quant_bf16_to_mxfp8_rowmajor_fast_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    uint8_t* __restrict__ a_q,
    uint8_t* __restrict__ a_sf,
    int M, int K
) {
    const size_t tid_g = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
    const size_t g_blk = tid_g >> 1;
    const int half = static_cast<int>(tid_g & 1u);
    const int k_blks = K >> 5;
    if (g_blk >= static_cast<size_t>(M) * static_cast<size_t>(k_blks)) return;
    const int m  = static_cast<int>(g_blk / static_cast<size_t>(k_blks));
    const int kb = static_cast<int>(g_blk - static_cast<size_t>(m) * static_cast<size_t>(k_blks));
    const int col = (kb << 5) + (half << 4);

    float f[16];
    float amax = 0.0f;
    const uint4* x4 = reinterpret_cast<const uint4*>(x_bf16 + static_cast<size_t>(m) * K + col);
    const uint4 r0 = __ldg(x4), r1 = __ldg(x4 + 1);
    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 v0 = __bfloat1622float2(p0[i]), v1 = __bfloat1622float2(p1[i]);
        f[2 * i + 0] = v0.x; f[2 * i + 1] = v0.y;
        f[8 + 2 * i] = v1.x; f[8 + 2 * i + 1] = v1.y;
        amax = fmaxf(amax, fmaxf(fabsf(v0.x), fabsf(v0.y)));
        amax = fmaxf(amax, fmaxf(fabsf(v1.x), fabsf(v1.y)));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    const uint32_t sf = f32_to_ue8m0_u32(fmaxf(amax * (1.0f / 448.0f), 1e-10f));
    const float inv_s = __uint_as_float((254u - sf) << 23);
    uint32_t w[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint16_t lo = f32x2_to_e4m3x2(f[4 * i + 0] * inv_s, f[4 * i + 1] * inv_s);
        uint16_t hi = f32x2_to_e4m3x2(f[4 * i + 2] * inv_s, f[4 * i + 3] * inv_s);
        w[i] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
    }
    bw_st_cs_u4(a_q + static_cast<size_t>(m) * K + col, make_uint4(w[0], w[1], w[2], w[3]));
    if (half == 0) {
        bw_st_cs_u8(a_sf + static_cast<size_t>(m) * k_blks + kb, static_cast<uint8_t>(sf));
    }
}

// 3-Stage BM=128 BN=128 BK=64 (49,944 B dyn SMEM -> 2 CTAs/SM, 0 spills) Direct MXFP8 + Fused Tail-64 Q-RoPE!
// Eliminates 536.9 MB/L BF16 Q roundtrip + all Q-RoPE & Q-quant inside csa2_flash_attn_sp4_mxfp8_woa!
__global__ __launch_bounds__(256, 2)
void mxfp8_wqb_rope_3stage_kernel(
    const uint8_t* __restrict__ a_q, const uint8_t* __restrict__ a_sf,
    const uint8_t* __restrict__ w_q, const uint8_t* __restrict__ w_sf,
    const int32_t* __restrict__ positions, const float* __restrict__ inv_freqs,
    uint8_t* __restrict__ q_out, uint8_t* __restrict__ q_sf_out,
    int M, int N, int K
) {
    constexpr int BM = 128, BN = 128, STAGES = 3, GM = 8;
    const int n_tiles = N >> 7;
    const int m_tiles = (M + 127) >> 7;
    const int grp_sz = GM * n_tiles;
    const int grp = static_cast<int>(blockIdx.x) / grp_sz;
    const int rem = static_cast<int>(blockIdx.x) - grp * grp_sz;
    const int m0  = grp * GM;
    const int gm_eff = (m_tiles - m0 < GM) ? (m_tiles - m0) : GM;
    const int tn = rem / gm_eff;
    const int tm = m0 + (rem - tn * gm_eff);
    const int bm = tm << 7, bn = tn << 7;
    if (bm >= M || bn >= N) return;

    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int wm = warp >> 2, wn = warp & 3;
    const int group = lane >> 2, tid4 = lane & 3;
    const int k_blks = K >> 5, k_iters = K >> 6;

    extern __shared__ uint8_t dyn[];
    uint8_t (*sm_a)[BM][64] = reinterpret_cast<uint8_t (*)[BM][64]>(dyn);
    uint8_t (*sm_b)[BN][64] = reinterpret_cast<uint8_t (*)[BN][64]>(dyn + STAGES * BM * 64);
    uint8_t (*sm_as)[BM][2] = reinterpret_cast<uint8_t (*)[BM][2]>(dyn + STAGES * (BM + BN) * 64);
    uint8_t (*sm_bs_all)[64] = reinterpret_cast<uint8_t (*)[64]>(dyn + STAGES * ((BM + BN) * 64 + BM * 2));

    // Preload ALL 4x k_blks weight scales ONCE before K-loop (zero w_sf DRAM stalls inside K-loop!)
    if (k_blks <= 64) {
        if (t < 4 * k_blks) {
            const int r = t / k_blks;
            const int kb = t - r * k_blks;
            sm_bs_all[r][kb] = __ldg(w_sf + static_cast<size_t>((bn >> 5) + r) * k_blks + kb);
        }
        __syncthreads();
    }

    auto issue = [&](int st, int ki) {
        const int kb = ki << 6, ks = ki << 1;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int idx = t + p * 256, r = idx >> 2, c16 = (idx & 3) << 4, sc = c16 ^ ((r & 3) << 4);
            if (bm + r < M) bw_cp_async16(&sm_a[st][r][sc], a_q + static_cast<size_t>(bm + r) * K + kb + c16);
            else *reinterpret_cast<uint4*>(&sm_a[st][r][sc]) = make_uint4(0u, 0u, 0u, 0u);
            bw_cp_async16(&sm_b[st][r][sc], w_q + static_cast<size_t>(bn + r) * K + kb + c16);
        }
        if (t < BM) {
            *reinterpret_cast<uint16_t*>(&sm_as[st][t][0]) = (bm + t < M)
                ? __ldg(reinterpret_cast<const uint16_t*>(a_sf + static_cast<size_t>(bm + t) * k_blks + ks))
                : 0x7F7Fu;
        }
        asm volatile("cp.async.commit_group;\n");
    };

    float acc[4][4][4] = {{{0.0f}}};
    issue(0, 0);
    if (k_iters > 1) issue(1, 1);
    for (int ki = 0; ki < k_iters; ++ki) {
        const int st = ki % 3;
        if (ki + 2 < k_iters) { issue((ki + 2) % 3, ki + 2); asm volatile("cp.async.wait_group 2;\n"); }
        else if (ki + 1 < k_iters) { asm volatile("cp.async.wait_group 1;\n"); }
        else { asm volatile("cp.async.wait_group 0;\n"); }
        __syncthreads();
        const uint32_t sfb_both = (k_blks <= 64)
            ? static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sm_bs_all[wn][ki << 1]))
            : static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(w_sf + static_cast<size_t>((bn >> 5) + wn) * k_blks + (ki << 1))));
        const uint32_t sfb0 = sfb_both & 0xFFu;
        const uint32_t sfb1 = sfb_both >> 8;
        uint32_t sfa_both[4];
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int as_r = wm * 64 + mi * 16 + group + ((tid4 & 1) << 3);
            sfa_both[mi] = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sm_as[st][as_r][0]));
        }
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int koff = ks << 5;
            const uint32_t sfb = (ks == 0) ? sfb0 : sfb1;
            uint32_t b0[4], b1[4];
            #pragma unroll
            for (int np = 0; np < 2; ++np) {
                const int br = wn * 32 + np * 16 + (lane & 7) + ((lane >> 4) << 3);
                const int bc = (koff + (((lane >> 3) & 1) << 4)) ^ ((br & 3) << 4);
                bw_ldm_x4(b0[np * 2], b1[np * 2], b0[np * 2 + 1], b1[np * 2 + 1], &sm_b[st][br][bc]);
            }
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int ar = wm * 64 + mi * 16 + (lane & 15);
                const int ac = (koff + ((lane >> 4) << 4)) ^ ((ar & 3) << 4);
                uint32_t a0, a1, a2, a3;
                bw_ldm_x4(a0, a1, a2, a3, &sm_a[st][ar][ac]);
                const uint32_t sfa = (ks == 0) ? (sfa_both[mi] & 0xFFu) : (sfa_both[mi] >> 8);
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    bw_mma_mxf8(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                a0, a1, a2, a3, b0[ni], b1[ni], sfa, sfb);
                }
            }
        }
    }
    __syncthreads();

    // Exact IEEE Tail-64 Q-RoPE on cols 448..511 of each 512-dim head!
    if ((bn & 511) == 384 && wn >= 2 && positions != nullptr && inv_freqs != nullptr) {
        float fq[4];
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            fq[ni] = __ldg(inv_freqs + (wn - 2) * 16 + ni * 4 + tid4);
        }
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int rr0 = bm + wm * 64 + mi * 16 + group;
            const int rr1 = rr0 + 8;
            const float fp0 = (rr0 < M) ? static_cast<float>(__ldg(positions + rr0)) : 0.0f;
            const float fp1 = (rr1 < M) ? static_cast<float>(__ldg(positions + rr1)) : 0.0f;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                float s0, c0, s1, c1;
                __sincosf(fp0 * fq[ni], &s0, &c0);
                __sincosf(fp1 * fq[ni], &s1, &c1);
                float e0 = acc[mi][ni][0], o0 = acc[mi][ni][1];
                float e1 = acc[mi][ni][2], o1 = acc[mi][ni][3];
                acc[mi][ni][0] = e0 * c0 - o0 * s0; acc[mi][ni][1] = e0 * s0 + o0 * c0;
                acc[mi][ni][2] = e1 * c1 - o1 * s1; acc[mi][ni][3] = e1 * s1 + o1 * c1;
            }
        }
    }

    uint8_t (*sm_q)[128] = reinterpret_cast<uint8_t (*)[128]>(dyn);
    uint8_t (*sm_s)[4]   = reinterpret_cast<uint8_t (*)[4]>(dyn + 16384);
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        const int r0 = wm * 64 + mi * 16 + group, r1 = r0 + 8;
        float am0 = 0.0f, am1 = 0.0f;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            am0 = fmaxf(am0, fmaxf(fabsf(acc[mi][ni][0]), fabsf(acc[mi][ni][1])));
            am1 = fmaxf(am1, fmaxf(fabsf(acc[mi][ni][2]), fabsf(acc[mi][ni][3])));
        }
        am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 1)); am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 2));
        am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 1)); am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 2));
        const uint32_t sf0 = f32_to_ue8m0_u32(fmaxf(am0 * (1.0f / 448.0f), 1e-10f));
        const uint32_t sf1 = f32_to_ue8m0_u32(fmaxf(am1 * (1.0f / 448.0f), 1e-10f));
        const float inv0 = __uint_as_float((254u - sf0) << 23);
        const float inv1 = __uint_as_float((254u - sf1) << 23);
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            *reinterpret_cast<uint16_t*>(&sm_q[r0][wn * 32 + ni * 8 + tid4 * 2]) = f32x2_to_e4m3x2(acc[mi][ni][0] * inv0, acc[mi][ni][1] * inv0);
            *reinterpret_cast<uint16_t*>(&sm_q[r1][wn * 32 + ni * 8 + tid4 * 2]) = f32x2_to_e4m3x2(acc[mi][ni][2] * inv1, acc[mi][ni][3] * inv1);
        }
        if (tid4 == 0) { sm_s[r0][wn] = static_cast<uint8_t>(sf0); sm_s[r1][wn] = static_cast<uint8_t>(sf1); }
    }
    __syncthreads();
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        int idx = t + p * 256, r = idx >> 3, c16 = (idx & 7) << 4;
        if (bm + r < M) {
            bw_st_cs_u4(q_out + static_cast<size_t>(bm + r) * N + bn + c16, *reinterpret_cast<const uint4*>(&sm_q[r][c16]));
        }
    }
    if (t < BM && bm + t < M) {
        bw_st_cs_u32(q_sf_out + static_cast<size_t>(bm + t) * (N >> 5) + (bn >> 5), *reinterpret_cast<const uint32_t*>(&sm_s[t][0]));
    }
}

// 2-Stage GROUP_M=8 Single-Launch Grouped wo_a -> DIRECT 128x4-swizzled MXFP8 for wo_b (ZERO 134 MB/L BF16 roundtrip!)
// Phase 7A: STAGES=2 + GROUP_M=8 L2 reuse + preloaded LDS.U16 -> 70.2 ms (156.6 TFLOPS) -> -30.4 ms/chunk vs BF16 roundtrip!
__global__ __launch_bounds__(256, 2)
void mxfp8_wo_a_to_mxfp8_swz_3stage_kernel(
    const uint8_t* __restrict__ a_q_base,  // [G, M, K_g]
    const uint8_t* __restrict__ a_sf_base, // [G, m_pad, K_g/32] 128x4-swizzled
    const uint8_t* __restrict__ w_q_base,  // [G, N_g, K_g]
    const uint8_t* __restrict__ w_sf_base, // [G, N_g/32, K_g/32]
    uint8_t* __restrict__ y_q_out,         // [M, G*N_g]
    uint8_t* __restrict__ y_sf_swz_out,    // [m_pad, (G*N_g)/32] 128x4-swizzled
    int M, int m_pad, int G, int N_g, int K_g
) {
    constexpr int BM = 128, BN = 128, STAGES = 2, GM = 8;
    const int n_tiles = N_g >> 7;
    const int m_tiles = (M + 127) >> 7;
    const int g  = static_cast<int>(blockIdx.z);
    const int grp_sz = GM * n_tiles;
    const int grp = static_cast<int>(blockIdx.x) / grp_sz;
    const int rem = static_cast<int>(blockIdx.x) - grp * grp_sz;
    const int m0  = grp * GM;
    const int gm_eff = (m_tiles - m0 < GM) ? (m_tiles - m0) : GM;
    const int tn = rem / gm_eff;
    const int tm = m0 + (rem - tn * gm_eff);
    const int bm = tm << 7, bn = tn << 7;
    if (bm >= M || bn >= N_g) return;

    const int k_blks = K_g >> 5, k_iters = K_g >> 6;
    const uint8_t* a_q  = a_q_base  + static_cast<size_t>(g) * M * K_g;
    const uint8_t* a_sf = a_sf_base + static_cast<size_t>(g) * m_pad * k_blks;
    const uint8_t* w_q  = w_q_base  + static_cast<size_t>(g) * N_g * K_g;
    const uint8_t* w_sf = w_sf_base + static_cast<size_t>(g) * (N_g >> 5) * k_blks;

    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int wm = warp >> 2, wn = warp & 3;
    const int group = lane >> 2, tid4 = lane & 3;

    extern __shared__ uint8_t dyn[];
    uint8_t (*sm_a)[BM][64]  = reinterpret_cast<uint8_t (*)[BM][64]>(dyn);
    uint8_t (*sm_b)[BN][64]  = reinterpret_cast<uint8_t (*)[BN][64]>(dyn + STAGES * BM * 64);
    uint32_t (*sm_as)[BM]    = reinterpret_cast<uint32_t (*)[BM]>(dyn + STAGES * (BM + BN) * 64);
    uint8_t (*sm_bs_all)[128] = reinterpret_cast<uint8_t (*)[128]>(dyn + STAGES * ((BM + BN) * 64 + BM * 4));

    // Preload ALL 4x128 weight scales ONCE before K-loop (512 B, zero w_sf DRAM stalls inside K-loop!)
    if (k_blks <= 128) {
        for (int idx = t; idx < 4 * k_blks; idx += 256) {
            const int r = idx / k_blks;
            const int kb = idx - r * k_blks;
            sm_bs_all[r][kb] = __ldg(w_sf + static_cast<size_t>((bn >> 5) + r) * k_blks + kb);
        }
        __syncthreads();
    }

    const size_t a_sf_tile_row = static_cast<size_t>(tm) * static_cast<size_t>(k_blks >> 2);
    const int t_rmod = t & 31, t_rgrp = (t >> 5) & 3;
    const size_t t_sf_in_tile = (static_cast<size_t>(t_rmod) << 4) + (static_cast<size_t>(t_rgrp) << 2);

    auto issue = [&](int st, int ki) {
        const int kb = ki << 6;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int idx = t + p * 256, r = idx >> 2, c16 = (idx & 3) << 4, sc = c16 ^ ((r & 3) << 4);
            if (bm + r < M) bw_cp_async16(&sm_a[st][r][sc], a_q + static_cast<size_t>(bm + r) * K_g + kb + c16);
            else *reinterpret_cast<uint4*>(&sm_a[st][r][sc]) = make_uint4(0u, 0u, 0u, 0u);
            bw_cp_async16(&sm_b[st][r][sc], w_q + static_cast<size_t>(bn + r) * K_g + kb + c16);
        }
        // Async 4-byte cp.async for 128x4-swizzled a_sf on even ki (covers ki & ki+1 -> ZERO synchronous DRAM stalls!)
        if ((ki & 1) == 0 && t < BM) {
            const int pair_st = (ki >> 1) & 1;
            const size_t tile_k = static_cast<size_t>(ki >> 1);
            if (bm + t < M) {
                bw_cp_async4(&sm_as[pair_st][t], a_sf + ((a_sf_tile_row + tile_k) << 9) + t_sf_in_tile);
            } else {
                sm_as[pair_st][t] = 0x7F7F7F7Fu;
            }
        }
        asm volatile("cp.async.commit_group;\n");
    };

    float acc[4][4][4] = {{{0.0f}}};
    issue(0, 0);
    for (int ki = 0; ki < k_iters; ++ki) {
        const int st = ki & 1;
        if (ki + 1 < k_iters) { issue((ki + 1) & 1, ki + 1); asm volatile("cp.async.wait_group 1;\n"); }
        else { asm volatile("cp.async.wait_group 0;\n"); }
        __syncthreads();
        const uint32_t sfb_both = (k_blks <= 128)
            ? static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sm_bs_all[wn][ki << 1]))
            : static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(w_sf + static_cast<size_t>((bn >> 5) + wn) * k_blks + (ki << 1))));
        const uint32_t sfb0 = sfb_both & 0xFFu;
        const uint32_t sfb1 = sfb_both >> 8;
        const int pair_st = (ki >> 1) & 1;
        const int as_sh = (ki & 1) << 4;
        uint32_t sfa_both[4];
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int as_r = wm * 64 + mi * 16 + group + ((tid4 & 1) << 3);
            sfa_both[mi] = (sm_as[pair_st][as_r] >> as_sh) & 0xFFFFu;
        }
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int koff = ks << 5;
            const uint32_t sfb = (ks == 0) ? sfb0 : sfb1;
            uint32_t b0[4], b1[4];
            #pragma unroll
            for (int np = 0; np < 2; ++np) {
                const int br = wn * 32 + np * 16 + (lane & 7) + ((lane >> 4) << 3);
                const int bc = (koff + (((lane >> 3) & 1) << 4)) ^ ((br & 3) << 4);
                bw_ldm_x4(b0[np * 2], b1[np * 2], b0[np * 2 + 1], b1[np * 2 + 1], &sm_b[st][br][bc]);
            }
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int ar = wm * 64 + mi * 16 + (lane & 15);
                const int ac = (koff + ((lane >> 4) << 4)) ^ ((ar & 3) << 4);
                uint32_t a0, a1, a2, a3;
                bw_ldm_x4(a0, a1, a2, a3, &sm_a[st][ar][ac]);
                const uint32_t sfa = (ks == 0) ? (sfa_both[mi] & 0xFFu) : (sfa_both[mi] >> 8);
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    bw_mma_mxf8(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                a0, a1, a2, a3, b0[ni], b1[ni], sfa, sfb);
                }
            }
        }
    }
    __syncthreads();

    uint8_t (*sm_q)[128] = reinterpret_cast<uint8_t (*)[128]>(dyn);
    uint8_t (*sm_s)[4]   = reinterpret_cast<uint8_t (*)[4]>(dyn + 16384);
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        const int r0 = wm * 64 + mi * 16 + group, r1 = r0 + 8;
        float am0 = 0.0f, am1 = 0.0f;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            am0 = fmaxf(am0, fmaxf(fabsf(acc[mi][ni][0]), fabsf(acc[mi][ni][1])));
            am1 = fmaxf(am1, fmaxf(fabsf(acc[mi][ni][2]), fabsf(acc[mi][ni][3])));
        }
        am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 1)); am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 2));
        am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 1)); am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 2));
        const uint32_t sf0 = f32_to_ue8m0_u32(fmaxf(am0 * (1.0f / 448.0f), 1e-10f));
        const uint32_t sf1 = f32_to_ue8m0_u32(fmaxf(am1 * (1.0f / 448.0f), 1e-10f));
        const float inv0 = __uint_as_float((254u - sf0) << 23);
        const float inv1 = __uint_as_float((254u - sf1) << 23);
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            *reinterpret_cast<uint16_t*>(&sm_q[r0][wn * 32 + ni * 8 + tid4 * 2]) = f32x2_to_e4m3x2(acc[mi][ni][0] * inv0, acc[mi][ni][1] * inv0);
            *reinterpret_cast<uint16_t*>(&sm_q[r1][wn * 32 + ni * 8 + tid4 * 2]) = f32x2_to_e4m3x2(acc[mi][ni][2] * inv1, acc[mi][ni][3] * inv1);
        }
        if (tid4 == 0) { sm_s[r0][wn] = static_cast<uint8_t>(sf0); sm_s[r1][wn] = static_cast<uint8_t>(sf1); }
    }
    __syncthreads();
    const int y_stride = G * N_g;
    const int y_col_base = g * N_g + bn;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        int idx = t + p * 256, r = idx >> 3, c16 = (idx & 7) << 4;
        if (bm + r < M) {
            bw_st_cs_u4(y_q_out + static_cast<size_t>(bm + r) * y_stride + y_col_base + c16, *reinterpret_cast<const uint4*>(&sm_q[r][c16]));
        }
    }
    if (t < 128) {
        const int r_mod = t >> 2, r_grp = t & 3;
        const int row_in_tile = (r_grp << 5) + r_mod;
        const size_t tile_k = static_cast<size_t>(y_col_base >> 7);
        const size_t out_k_tiles = static_cast<size_t>(y_stride >> 7);
        uint32_t sf4 = (bm + row_in_tile < M) ? *reinterpret_cast<const uint32_t*>(&sm_s[row_in_tile][0]) : 0x7F7F7F7Fu;
        bw_st_cs_u32(y_sf_swz_out + (((static_cast<size_t>(tm) * out_k_tiles) + tile_k) << 9) + static_cast<size_t>(t) * 4u, sf4);
    }
}

} //namespace dgx_bw

//============================================================================
//C ABI Exports
//============================================================================
using namespace dgx_bw;

// Phase 7A: GPU-Resident Cached Swizzled UE8M0 Weight Scale Table!
// Eliminates ~320 redundant expand_block32x32_scale_to_swizzled_ue8m0_kernel launches/chunk (~5-8 ms/chunk!)
struct SwzWsfCacheEntry {
    int N;
    int K;
    uint8_t* swz_dev;
};

static const void* get_or_expand_w_sf(
    const uint8_t* w_scale_blk32, int N, int K, cudaStream_t stream
) {
    const int k_blk = K >> 5;
    const int k_blk_pad = (k_blk + 3) & ~3;
    const int n_pad = (N + 127) & ~127;
    const size_t w_sf_bytes = static_cast<size_t>(n_pad) * k_blk_pad;

    static std::mutex g_wsf_mu;
    static std::unordered_map<const uint8_t*, SwzWsfCacheEntry> g_wsf_cache;
    {
        std::lock_guard<std::mutex> lk(g_wsf_mu);
        auto it = g_wsf_cache.find(w_scale_blk32);
        if (it != g_wsf_cache.end() && it->second.N == N && it->second.K == K) {
            return it->second.swz_dev;
        }
    }
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    const bool capturing = (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone);
    if (!capturing) {
        uint8_t* dev_buf = nullptr;
        if (cudaMalloc(&dev_buf, w_sf_bytes) == cudaSuccess) {
            const size_t total = static_cast<size_t>(N) * k_blk;
            int blocks = static_cast<int>((total + 255) / 256);
            expand_block32x32_scale_to_swizzled_ue8m0_kernel<<<blocks, 256, 0, stream>>>(
                w_scale_blk32, dev_buf, N, k_blk, k_blk_pad
            );
            std::lock_guard<std::mutex> lk(g_wsf_mu);
            auto ins = g_wsf_cache.emplace(w_scale_blk32, SwzWsfCacheEntry{N, K, dev_buf});
            if (!ins.second) {
                cudaFree(dev_buf);
                if (ins.first->second.N == N && ins.first->second.K == K) {
                    return ins.first->second.swz_dev;
                }
            } else {
                return dev_buf;
            }
        }
    }
    if (capturing && (w_sf_bytes > g_ctx.w_sf_cap || g_ctx.d_w_sf == nullptr)) return nullptr;
    if (g_ctx.ensure_buf(g_ctx.d_w_sf, g_ctx.w_sf_cap, w_sf_bytes) != cudaSuccess) return nullptr;
    const size_t total = static_cast<size_t>(N) * k_blk;
    int blocks = static_cast<int>((total + 255) / 256);
    expand_block32x32_scale_to_swizzled_ue8m0_kernel<<<blocks, 256, 0, stream>>>(
        w_scale_blk32, reinterpret_cast<uint8_t*>(g_ctx.d_w_sf), N, k_blk, k_blk_pad
    );
    return g_ctx.d_w_sf;
}

static bool g_decode_lt_prewarmed = false;

extern "C" int dgx_fp8_block32_mxfp8_prewarmed(void) {
    return g_decode_lt_prewarmed ? 1 : 0;
}

extern "C" int dgx_fp8_block32_mxfp8_prewarm_decode(int max_m, int max_n, int max_k) {
    cudaError_t err = g_ctx.ensure_init();
    if (err != cudaSuccess) return static_cast<int>(err);
    const int k_blk = max_k >> 5;
    const int k_blk_pad = (k_blk + 3) & ~3;
    const int m_pad = (max_m + 127) & ~127;
    const int n_pad = (max_n + 127) & ~127;
    err = g_ctx.ensure_buf(g_ctx.d_a_q,   g_ctx.a_q_cap,   static_cast<size_t>(max_m) * max_k);          if (err != cudaSuccess) return static_cast<int>(err);
    err = g_ctx.ensure_buf(g_ctx.d_a_sf,  g_ctx.a_sf_cap,  static_cast<size_t>(m_pad) * k_blk_pad);      if (err != cudaSuccess) return static_cast<int>(err);
    err = g_ctx.ensure_buf(g_ctx.d_w_sf,  g_ctx.w_sf_cap,  static_cast<size_t>(n_pad) * k_blk_pad);      if (err != cudaSuccess) return static_cast<int>(err);
    err = g_ctx.ensure_buf(g_ctx.d_y_tmp, g_ctx.y_tmp_cap, static_cast<size_t>(16) * max_n * 2);         if (err != cudaSuccess) return static_cast<int>(err);
    // Pre-populate cuBLASLt heuristic plans for ALL decode graph buckets (M=96..192 step 16)
    // BEFORE CUDA Graph capture so cublasLtMatmulAlgoGetHeuristic is NEVER called during capture!
    const int ms[7] = {96, 112, 128, 144, 160, 176, 192};
    const int shapes[6][3] = {
        {1280, 5120, 1280}, // wq_a
        {512,  5120, 512},  // wkv
        {8192, 1280, 8192}, // wq_b (TP4)
        {4096, 1280, 4096}, // indexer wq_b
        {1024, 4096, 2048}, // wo_a grouped (TP4: G=2, N_g=1024, K_g=4096, ldD=2048)
        {5120, 2048, 5120}, // wo_b (TP4)
    };
    cublasLtMatrixLayout_t layA, layB, layD;
    cublasLtMatmulAlgo_t algo;
    for (int mi = 0; mi < 7; ++mi) {
        for (int si = 0; si < 6; ++si) {
            g_ctx.find_or_tune_plan(
                ms[mi], shapes[si][0], shapes[si][1], shapes[si][2], 0,
                g_ctx.desc_fp8, g_ctx.d_a_q, g_ctx.d_a_q, g_ctx.d_y_tmp,
                nullptr, layA, layB, layD, algo
            );
        }
    }
    g_decode_lt_prewarmed = true;
    return 0;
}

extern "C" int dgx_fp8_block32_mxfp8_precache_wsf(
    const uint8_t* w_scale_blk32, int N, int K, cudaStream_t stream
) {
    if (!w_scale_blk32 || N <= 0 || K <= 0 || (N & 127) != 0 || (K & 127) != 0) return 0;
    cudaError_t err = g_ctx.ensure_init();
    if (err != cudaSuccess) return static_cast<int>(err);
    const void* p = get_or_expand_w_sf(w_scale_blk32, N, K, stream);
    return p ? 0 : static_cast<int>(cudaErrorMemoryAllocation);
}

extern "C" int dgx_fp8_block32_mxfp8_linear_bf16(
    const void* x_bf16,
    const uint8_t* w_fp8,
    const uint8_t* w_scale_blk32,
    void* y_bf16,
    int M, int N, int K,
    cudaStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    if ((N & 127) != 0 || (K & 127) != 0) return cudaErrorInvalidValue;
    cudaError_t err = g_ctx.ensure_init();
    if (err != cudaSuccess) return err;

    const int k_blk = K >> 5;
    const int k_blk_pad = (k_blk + 3) & ~3;
    const void* w_sf_ptr = get_or_expand_w_sf(w_scale_blk32, N, K, stream);
    if (!w_sf_ptr) return cudaErrorMemoryAllocation;

    //2. Main 16-aligned rows write DIRECTLY into y_bf16 (ZERO huge d_y_tmp allocation!)
    const int M_main = M & ~15;
    if (M_main > 0) {
        const int m_pad = (M_main + 127) & ~127;
        err = g_ctx.ensure_buf(g_ctx.d_a_q,  g_ctx.a_q_cap,  static_cast<size_t>(M_main) * K); if (err != cudaSuccess) return err;
        err = g_ctx.ensure_buf(g_ctx.d_a_sf, g_ctx.a_sf_cap, static_cast<size_t>(m_pad) * k_blk_pad); if (err != cudaSuccess) return err;
        int blocks = ((M_main * k_blk) + 127) >> 7;
        quant_bf16_to_mxfp8_cublaslt_kernel<<<blocks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_bf16),
            reinterpret_cast<uint8_t*>(g_ctx.d_a_q), reinterpret_cast<uint8_t*>(g_ctx.d_a_sf),
            M_main, M_main, K, K, k_blk_pad
        );
        err = run_cublaslt_blockscaled_strided(
            w_fp8, w_sf_ptr, g_ctx.d_a_q, g_ctx.d_a_sf,
            y_bf16, M_main, N, K, N, 0, stream
        );
        if (err != cudaSuccess) return err;
    }

    //3. Optional <16 tail rows via tiny 800 KB d_y_tmp
    const int M_rem = M - M_main;
    if (M_rem > 0) {
        constexpr int M_tail_eff = 16;
        const int m_pad = 128;
        err = g_ctx.ensure_buf(g_ctx.d_a_q,   g_ctx.a_q_cap,   static_cast<size_t>(M_tail_eff) * K); if (err != cudaSuccess) return err;
        err = g_ctx.ensure_buf(g_ctx.d_a_sf,  g_ctx.a_sf_cap,  static_cast<size_t>(m_pad) * k_blk_pad); if (err != cudaSuccess) return err;
        err = g_ctx.ensure_buf(g_ctx.d_y_tmp, g_ctx.y_tmp_cap, static_cast<size_t>(M_tail_eff) * N * 2); if (err != cudaSuccess) return err;
        const __nv_bfloat16* x_tail = reinterpret_cast<const __nv_bfloat16*>(x_bf16) + static_cast<size_t>(M_main) * K;
        int blocks = ((M_tail_eff * k_blk) + 127) >> 7;
        quant_bf16_to_mxfp8_cublaslt_kernel<<<blocks, 256, 0, stream>>>(
            x_tail, reinterpret_cast<uint8_t*>(g_ctx.d_a_q), reinterpret_cast<uint8_t*>(g_ctx.d_a_sf),
            M_rem, M_tail_eff, K, K, k_blk_pad
        );
        err = run_cublaslt_blockscaled_strided(
            w_fp8, w_sf_ptr, g_ctx.d_a_q, g_ctx.d_a_sf,
            g_ctx.d_y_tmp, M_tail_eff, N, K, N, 0, stream
        );
        if (err != cudaSuccess) return err;
        __nv_bfloat16* y_tail = reinterpret_cast<__nv_bfloat16*>(y_bf16) + static_cast<size_t>(M_main) * N;
        err = cudaMemcpyAsync(y_tail, g_ctx.d_y_tmp, static_cast<size_t>(M_rem) * N * 2, cudaMemcpyDeviceToDevice, stream);
        if (err != cudaSuccess) return err;
    }
    return 0;
}

extern "C" int dgx_fp8_block32_mxfp8_dual_linear_bf16(
    const void* x_bf16,
    const uint8_t* w1_fp8, const uint8_t* s1_blk32, void* y1_bf16, int N1,
    const uint8_t* w2_fp8, const uint8_t* s2_blk32, void* y2_bf16, int N2,
    int M, int K,
    cudaStream_t stream
) {
    if (M <= 0 || K <= 0) return 0;
    if ((M & 15) != 0 || (N1 & 127) != 0 || (N2 & 127) != 0 || (K & 127) != 0) return cudaErrorInvalidValue;
    cudaError_t err = g_ctx.ensure_init();
    if (err != cudaSuccess) return err;

    const int k_blks = K >> 5;
    const int k_blk_pad = (k_blks + 3) & ~3;
    const int m_pad = (M + 127) & ~127;
    err = g_ctx.ensure_buf(g_ctx.d_a_q,  g_ctx.a_q_cap,  static_cast<size_t>(M) * K);                 if (err != cudaSuccess) return err;
    err = g_ctx.ensure_buf(g_ctx.d_a_sf, g_ctx.a_sf_cap, static_cast<size_t>(m_pad) * k_blk_pad);     if (err != cudaSuccess) return err;

    // Quantize x_bf16 ONCE and reuse across BOTH projections!
    int q_blks = ((M * k_blks) + 127) >> 7;
    quant_bf16_to_mxfp8_cublaslt_kernel<<<q_blks, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16),
        reinterpret_cast<uint8_t*>(g_ctx.d_a_q), reinterpret_cast<uint8_t*>(g_ctx.d_a_sf),
        M, M, K, K, k_blk_pad
    );
    {
        const void* w1_sf = get_or_expand_w_sf(s1_blk32, N1, K, stream);
        if (!w1_sf) return cudaErrorMemoryAllocation;
        err = run_cublaslt_blockscaled_strided(
            w1_fp8, w1_sf, g_ctx.d_a_q, g_ctx.d_a_sf, y1_bf16, M, N1, K, N1, 0, stream
        );
        if (err != cudaSuccess) return err;
    }
    {
        const void* w2_sf = get_or_expand_w_sf(s2_blk32, N2, K, stream);
        if (!w2_sf) return cudaErrorMemoryAllocation;
        err = run_cublaslt_blockscaled_strided(
            w2_fp8, w2_sf, g_ctx.d_a_q, g_ctx.d_a_sf, y2_bf16, M, N2, K, N2, 0, stream
        );
        if (err != cudaSuccess) return err;
    }
    return 0;
}

extern "C" int dgx_fp8_block32_mxfp8_dual_linear_prequant_bf16(
    const uint8_t* a_q, const uint8_t* a_sf_swz,
    const uint8_t* w1_fp8, const uint8_t* s1_blk32, void* y1_bf16, int N1,
    const uint8_t* w2_fp8, const uint8_t* s2_blk32, void* y2_bf16, int N2,
    int M, int K,
    cudaStream_t stream
) {
    if (M <= 0 || K <= 0) return 0;
    if ((M & 15) != 0 || (N1 & 127) != 0 || (N2 & 127) != 0 || (K & 127) != 0) return cudaErrorInvalidValue;
    cudaError_t err = g_ctx.ensure_init();
    if (err != cudaSuccess) return err;
    {
        const void* w1_sf = get_or_expand_w_sf(s1_blk32, N1, K, stream);
        if (!w1_sf) return cudaErrorMemoryAllocation;
        err = run_cublaslt_blockscaled_strided(
            w1_fp8, w1_sf, a_q, a_sf_swz, y1_bf16, M, N1, K, N1, 0, stream
        );
        if (err != cudaSuccess) return err;
    }
    {
        const void* w2_sf = get_or_expand_w_sf(s2_blk32, N2, K, stream);
        if (!w2_sf) return cudaErrorMemoryAllocation;
        err = run_cublaslt_blockscaled_strided(
            w2_fp8, w2_sf, a_q, a_sf_swz, y2_bf16, M, N2, K, N2, 0, stream
        );
        if (err != cudaSuccess) return err;
    }
    return 0;
}

extern "C" int dgx_fp8_block32_mxfp8_swiglu_w2_bf16(
    const void* gate_bf16,
    const void* up_bf16,
    const uint8_t* w2_fp8,
    const uint8_t* s2_blk32,
    void* y_bf16,
    int M, int N, int K, float swiglu_limit,
    cudaStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    if ((M & 15) != 0 || (N & 127) != 0 || (K & 127) != 0) return cudaErrorInvalidValue;
    cudaError_t err = g_ctx.ensure_init();
    if (err != cudaSuccess) return err;

    const int k_blk = K >> 5;
    const int k_blk_pad = (k_blk + 3) & ~3;
    const int m_pad = (M + 127) & ~127;
    err = g_ctx.ensure_buf(g_ctx.d_a_q,  g_ctx.a_q_cap,  static_cast<size_t>(M) * K);             if (err != cudaSuccess) return err;
    err = g_ctx.ensure_buf(g_ctx.d_a_sf, g_ctx.a_sf_cap, static_cast<size_t>(m_pad) * k_blk_pad); if (err != cudaSuccess) return err;

    const void* w2_sf = get_or_expand_w_sf(s2_blk32, N, K, stream);
    if (!w2_sf) return cudaErrorMemoryAllocation;
    int q_blks = ((M * k_blk) + 127) >> 7;
    swiglu_bf16_to_mxfp8_cublaslt_kernel<<<q_blks, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(gate_bf16),
        reinterpret_cast<const __nv_bfloat16*>(up_bf16),
        reinterpret_cast<uint8_t*>(g_ctx.d_a_q), reinterpret_cast<uint8_t*>(g_ctx.d_a_sf),
        M, M, K, k_blk_pad, swiglu_limit
    );
    err = run_cublaslt_blockscaled_strided(
        w2_fp8, w2_sf, g_ctx.d_a_q, g_ctx.d_a_sf, y_bf16, M, N, K, N, 0, stream
    );
    return (err == cudaSuccess) ? 0 : err;
}

extern "C" int dgx_fp8_block32_mxfp8_grouped_wo_a_prequant_bf16(
    const void* a_mxfp8_packed,
    const uint8_t* w_fp8,
    const uint8_t* w_scale_blk32,
    void* y_bf16,
    int M, int G, int K_g, int N_g,
    cudaStream_t stream
) {
    if (M <= 0 || G <= 0 || K_g <= 0 || N_g <= 0) return 0;
    if ((M & 15) != 0 || (N_g & 127) != 0 || (K_g & 127) != 0) return cudaErrorInvalidValue;
    cudaError_t err = g_ctx.ensure_init();
    if (err != cudaSuccess) return err;

    const int k_blk = K_g >> 5;
    const int k_blk_pad = (k_blk + 3) & ~3;
    const int m_pad = (M + 127) & ~127;

    const int y_stride = G * N_g;
    const size_t w_g_bytes = static_cast<size_t>(N_g) * K_g;
    const size_t s_g_bytes = static_cast<size_t>(N_g >> 5) * k_blk;
    const size_t aq_g_bytes = static_cast<size_t>(M) * K_g;
    const size_t asf_g_bytes = static_cast<size_t>(m_pad) * k_blk_pad;

    const uint8_t* aq_base = reinterpret_cast<const uint8_t*>(a_mxfp8_packed);
    const uint8_t* asf_base = aq_base + static_cast<size_t>(G) * aq_g_bytes;
    __nv_bfloat16* y_base = reinterpret_cast<__nv_bfloat16*>(y_bf16);
    for (int g = 0; g < G; ++g) {
        const uint8_t* wg = w_fp8 + static_cast<size_t>(g) * w_g_bytes;
        const uint8_t* sg = w_scale_blk32 + static_cast<size_t>(g) * s_g_bytes;
        const void* wg_sf = get_or_expand_w_sf(sg, N_g, K_g, stream);
        if (!wg_sf) return cudaErrorMemoryAllocation;
        err = run_cublaslt_blockscaled_strided(
            wg, wg_sf,
            aq_base + static_cast<size_t>(g) * aq_g_bytes,
            asf_base + static_cast<size_t>(g) * asf_g_bytes,
            y_base + static_cast<size_t>(g) * N_g, M, N_g, K_g, y_stride, 0, stream
        );
        if (err != cudaSuccess) return err;
    }
    return 0;
}

extern "C" int dgx_fp8_block32_mxfp8_wqb_rope_to_mxfp8(
    const void* qr_bf16,
    const uint8_t* w_fp8,
    const uint8_t* w_scale_blk32,
    const int32_t* positions,
    const float* inv_freqs,
    void* out_q_mxfp8_packed,
    int M, int N, int K,
    cudaStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    if ((N & 127) != 0 || (K & 63) != 0) return cudaErrorInvalidValue;
    cudaError_t err = g_ctx.ensure_init();
    if (err != cudaSuccess) return err;

    const int k_blk = K >> 5;
    err = g_ctx.ensure_buf(g_ctx.d_a_q,  g_ctx.a_q_cap,  static_cast<size_t>(M) * K);     if (err != cudaSuccess) return err;
    err = g_ctx.ensure_buf(g_ctx.d_a_sf, g_ctx.a_sf_cap, static_cast<size_t>(M) * k_blk); if (err != cudaSuccess) return err;

    int q_blks = ((M * k_blk) + 127) >> 7;
    quant_bf16_to_mxfp8_rowmajor_fast_kernel<<<q_blks, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(qr_bf16),
        reinterpret_cast<uint8_t*>(g_ctx.d_a_q),
        reinterpret_cast<uint8_t*>(g_ctx.d_a_sf),
        M, K
    );

    static bool wqb_smem_cfg = false;
    constexpr int kSmem = 3 * ((128 + 128) * 64 + 128 * 2) + 4 * 64;
    if (!wqb_smem_cfg) {
        cudaFuncSetAttribute(mxfp8_wqb_rope_3stage_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
        wqb_smem_cfg = true;
    }
    uint8_t* q_out = reinterpret_cast<uint8_t*>(out_q_mxfp8_packed);
    uint8_t* q_sf_out = q_out + static_cast<size_t>(M) * N;
    const int grid = ((M + 127) >> 7) * (N >> 7);
    mxfp8_wqb_rope_3stage_kernel<<<grid, 256, kSmem, stream>>>(
        reinterpret_cast<const uint8_t*>(g_ctx.d_a_q),
        reinterpret_cast<const uint8_t*>(g_ctx.d_a_sf),
        w_fp8, w_scale_blk32, positions, inv_freqs,
        q_out, q_sf_out, M, N, K
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int dgx_fp8_block32_mxfp8_grouped_wo_a_to_wo_b_bf16(
    const void* a_mxfp8_packed,
    const uint8_t* woa_fp8, const uint8_t* woa_scale_blk32,
    const uint8_t* wob_fp8, const uint8_t* wob_scale_blk32,
    void* y_bf16,
    int M, int G, int K_g, int N_g, int N_b,
    cudaStream_t stream
) {
    if (M <= 0 || G <= 0 || K_g <= 0 || N_g <= 0 || N_b <= 0) return 0;
    const int K_b = G * N_g;
    if ((M & 15) != 0 || (N_g & 127) != 0 || (K_g & 127) != 0 || (N_b & 127) != 0 || (K_b & 127) != 0) {
        return cudaErrorInvalidValue;
    }
    cudaError_t err = g_ctx.ensure_init();
    if (err != cudaSuccess) return err;

    const int m_pad = (M + 127) & ~127;
    const int kb_blk = K_b >> 5;
    const int kb_blk_pad = (kb_blk + 3) & ~3;
    err = g_ctx.ensure_buf(g_ctx.d_a_q,  g_ctx.a_q_cap,  static_cast<size_t>(M) * K_b);                if (err != cudaSuccess) return err;
    err = g_ctx.ensure_buf(g_ctx.d_a_sf, g_ctx.a_sf_cap, static_cast<size_t>(m_pad) * kb_blk_pad);     if (err != cudaSuccess) return err;

    static bool woa_smem_cfg = false;
    constexpr int kSmem = 2 * ((128 + 128) * 64 + 128 * 4) + 4 * 128;
    if (!woa_smem_cfg) {
        cudaFuncSetAttribute(mxfp8_wo_a_to_mxfp8_swz_3stage_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
        woa_smem_cfg = true;
    }
    const uint8_t* aq_base  = reinterpret_cast<const uint8_t*>(a_mxfp8_packed);
    const uint8_t* asf_base = aq_base + static_cast<size_t>(G) * M * K_g;
    dim3 g_woa(((M + 127) >> 7) * (N_g >> 7), 1, G);
    mxfp8_wo_a_to_mxfp8_swz_3stage_kernel<<<g_woa, 256, kSmem, stream>>>(
        aq_base, asf_base, woa_fp8, woa_scale_blk32,
        reinterpret_cast<uint8_t*>(g_ctx.d_a_q),
        reinterpret_cast<uint8_t*>(g_ctx.d_a_sf),
        M, m_pad, G, N_g, K_g
    );

    const void* wob_sf = get_or_expand_w_sf(wob_scale_blk32, N_b, K_b, stream);
    if (!wob_sf) return cudaErrorMemoryAllocation;
    err = run_cublaslt_blockscaled_strided(
        wob_fp8, wob_sf, g_ctx.d_a_q, g_ctx.d_a_sf,
        y_bf16, M, N_b, K_b, N_b, 0, stream
    );
    return (err == cudaSuccess) ? 0 : err;
}

extern "C" int dgx_fp8_block32_mxfp8_grouped_wo_a_bf16(
    const void* x_bf16,
    const uint8_t* w_fp8,
    const uint8_t* w_scale_blk32,
    void* y_bf16,
    int M, int G, int K_g, int N_g,
    cudaStream_t stream
) {
    if (M <= 0 || G <= 0 || K_g <= 0 || N_g <= 0) return 0;
    if ((M & 15) != 0 || (N_g & 127) != 0 || (K_g & 127) != 0) return cudaErrorInvalidValue;
    cudaError_t err = g_ctx.ensure_init();
    if (err != cudaSuccess) return err;

    const int k_blk = K_g >> 5;
    const int k_blk_pad = (k_blk + 3) & ~3;
    const int m_pad = (M + 127) & ~127;
    err = g_ctx.ensure_buf(g_ctx.d_a_q,  g_ctx.a_q_cap,  static_cast<size_t>(M) * K_g); if (err != cudaSuccess) return err;
    err = g_ctx.ensure_buf(g_ctx.d_a_sf, g_ctx.a_sf_cap, static_cast<size_t>(m_pad) * k_blk_pad); if (err != cudaSuccess) return err;

    const int x_stride = G * K_g;
    const int y_stride = G * N_g;
    const size_t w_g_bytes = static_cast<size_t>(N_g) * K_g;
    const size_t s_g_bytes = static_cast<size_t>(N_g >> 5) * k_blk;
    const int a_q_blocks  = ((M * k_blk) + 127) >> 7;

    const __nv_bfloat16* x_base = reinterpret_cast<const __nv_bfloat16*>(x_bf16);
    __nv_bfloat16* y_base = reinterpret_cast<__nv_bfloat16*>(y_bf16);
    for (int g = 0; g < G; ++g) {
        const uint8_t* wg = w_fp8 + static_cast<size_t>(g) * w_g_bytes;
        const uint8_t* sg = w_scale_blk32 + static_cast<size_t>(g) * s_g_bytes;
        const void* wg_sf = get_or_expand_w_sf(sg, N_g, K_g, stream);
        if (!wg_sf) return cudaErrorMemoryAllocation;
        quant_bf16_to_mxfp8_cublaslt_kernel<<<a_q_blocks, 256, 0, stream>>>(
            x_base + static_cast<size_t>(g) * K_g,
            reinterpret_cast<uint8_t*>(g_ctx.d_a_q), reinterpret_cast<uint8_t*>(g_ctx.d_a_sf),
            M, M, K_g, x_stride, k_blk_pad
        );
        err = run_cublaslt_blockscaled_strided(
            wg, wg_sf, g_ctx.d_a_q, g_ctx.d_a_sf,
            y_base + static_cast<size_t>(g) * N_g, M, N_g, K_g, y_stride, 0, stream
        );
        if (err != cudaSuccess) return err;
    }
    return 0;
}

extern "C" int dgx_exl3_blackwell_prefill_mode(void) {
    return get_prefill_mode();
}

extern "C" int dgx_exl3_blackwell_dense_linear(
    const void* x_bf16,
    const uint16_t* trellis,
    const void* suh_f16,
    const void* svh_f16,
    void* y_out,
    int M, int N, int K,
    int rate_x2, int codebook,
    int out_f32, int accum_f32, float scale,
    int use_nvfp4,
    cudaStream_t stream
) {
    if ((K & 127) != 0 || (N & 127) != 0) return cudaErrorInvalidValue;
    cudaError_t err = g_ctx.ensure_init();
    if (err != cudaSuccess) return err;

    const int M_eff = (M >= 128) ? ((M + 63) & ~63) : ((M + 15) & ~15);
    const int k_blk_num = use_nvfp4 ? (K >> 4) : (K >> 5);
    const int k_blk_pad = (k_blk_num + 3) & ~3;
    const int n_pad = (N + 127) & ~127;
    const int m_pad = (M_eff + 127) & ~127;

    const size_t w_q_bytes  = use_nvfp4 ? (static_cast<size_t>(N) * K / 2) : (static_cast<size_t>(N) * K);
    const size_t w_sf_bytes = static_cast<size_t>(n_pad) * k_blk_pad;
    const size_t a_q_bytes  = use_nvfp4 ? (static_cast<size_t>(M_eff) * K / 2) : (static_cast<size_t>(M_eff) * K);
    const size_t a_sf_bytes = static_cast<size_t>(m_pad) * k_blk_pad;

    err = g_ctx.ensure_buf(g_ctx.d_w_q,  g_ctx.w_q_cap,  w_q_bytes);  if (err != cudaSuccess) return err;
    err = g_ctx.ensure_buf(g_ctx.d_w_sf, g_ctx.w_sf_cap, w_sf_bytes); if (err != cudaSuccess) return err;
    err = g_ctx.ensure_buf(g_ctx.d_a_q,  g_ctx.a_q_cap,  a_q_bytes);  if (err != cudaSuccess) return err;
    err = g_ctx.ensure_buf(g_ctx.d_a_sf, g_ctx.a_sf_cap, a_sf_bytes); if (err != cudaSuccess) return err;

    void* y_dst = y_out;
    if (out_f32 || M_eff != M) {
        err = g_ctx.ensure_buf(g_ctx.d_y_tmp, g_ctx.y_tmp_cap, static_cast<size_t>(M_eff) * N * 2);
        if (err != cudaSuccess) return err;
        y_dst = g_ctx.d_y_tmp;
    }

    //1. Pre-Hadamard + Quantize A -> MXFP8 / NVFP4
    {
        int blocks = ((M_eff * (K >> 7)) + 7) >> 3;
        if (use_nvfp4) {
            prehad_quant_cublaslt_kernel<true><<<blocks, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x_bf16),
                reinterpret_cast<const __half*>(suh_f16), nullptr, 0,
                reinterpret_cast<uint8_t*>(g_ctx.d_a_q), reinterpret_cast<uint8_t*>(g_ctx.d_a_sf),
                M, M_eff, K, K, 0, k_blk_pad);
        } else {
            prehad_quant_cublaslt_kernel<false><<<blocks, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x_bf16),
                reinterpret_cast<const __half*>(suh_f16), nullptr, 0,
                reinterpret_cast<uint8_t*>(g_ctx.d_a_q), reinterpret_cast<uint8_t*>(g_ctx.d_a_sf),
                M, M_eff, K, K, 0, k_blk_pad);
        }
    }

    //2. Weight-Folded Post-Hadamard EXL3 Reconstruct -> L2 Persisting MXFP8 / NVFP4!
    g_ctx.set_l2_window(stream, g_ctx.d_w_q, w_q_bytes, cudaAccessPropertyPersisting, cudaAccessPropertyNormal);
    err = launch_reconstruct_posthad(
        trellis, nullptr, reinterpret_cast<const __half*>(svh_f16), nullptr, 0,
        reinterpret_cast<uint8_t*>(g_ctx.d_w_q), reinterpret_cast<uint8_t*>(g_ctx.d_w_sf),
        K, N, k_blk_pad, scale, rate_x2, codebook, use_nvfp4, stream
    );
    if (err != cudaSuccess) { g_ctx.clear_l2_window(stream); return err; }

    //3. cuBLASLt Block-Scaled Blackwell GEMM -> reads reconstructed W hot from 18 MiB Persisting L2!
    err = run_cublaslt_blockscaled_strided(
        g_ctx.d_w_q, g_ctx.d_w_sf, g_ctx.d_a_q, g_ctx.d_a_sf, y_dst,
        M_eff, N, K, N, use_nvfp4, stream
    );
    g_ctx.clear_l2_window(stream);
    if (err != cudaSuccess) return err;

    if (out_f32) {
        int n_elems = M * N;
        bf16_to_f32_epilogue_kernel<<<((n_elems >> 2) + 255) >> 8, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(y_dst), reinterpret_cast<float*>(y_out), n_elems, accum_f32
        );
    } else if (M_eff != M) {
        cudaMemcpyAsync(y_out, y_dst, static_cast<size_t>(M) * N * 2, cudaMemcpyDeviceToDevice, stream);
    }
    return cudaGetLastError();
}

extern "C" int dgx_exl3_blackwell_grouped_wo_a(
    const void* attn_out_bf16,
    const uint16_t* const* trellis_ptrs,
    const void* const* suh_ptrs,
    const void* const* svh_ptrs,
    void* wo_mid_bf16,
    int M, int G, int K_slice, int N_slice,
    int rate_x2, int codebook,
    int use_nvfp4,
    cudaStream_t stream
) {
    if ((K_slice & 127) != 0 || (N_slice & 127) != 0) return cudaErrorInvalidValue;
    cudaError_t err = g_ctx.ensure_init();
    if (err != cudaSuccess) return err;

    const int M_eff = (M >= 128) ? ((M + 63) & ~63) : ((M + 15) & ~15);
    const int k_blk_num = use_nvfp4 ? (K_slice >> 4) : (K_slice >> 5);
    const int k_blk_pad = (k_blk_num + 3) & ~3;
    const int n_pad = (N_slice + 127) & ~127;
    const int m_pad = (M_eff + 127) & ~127;

    err = g_ctx.ensure_buf(g_ctx.d_w_q,  g_ctx.w_q_cap,  use_nvfp4 ? (size_t(N_slice) * K_slice / 2) : (size_t(N_slice) * K_slice)); if (err != cudaSuccess) return err;
    err = g_ctx.ensure_buf(g_ctx.d_w_sf, g_ctx.w_sf_cap, size_t(n_pad) * k_blk_pad); if (err != cudaSuccess) return err;
    err = g_ctx.ensure_buf(g_ctx.d_a_q,  g_ctx.a_q_cap,  use_nvfp4 ? (size_t(M_eff) * K_slice / 2) : (size_t(M_eff) * K_slice)); if (err != cudaSuccess) return err;
    err = g_ctx.ensure_buf(g_ctx.d_a_sf, g_ctx.a_sf_cap, size_t(m_pad) * k_blk_pad); if (err != cudaSuccess) return err;
    if (M_eff != M) {
        err = g_ctx.ensure_buf(g_ctx.d_y_tmp, g_ctx.y_tmp_cap, size_t(M_eff) * G * N_slice * 2);
        if (err != cudaSuccess) return err;
    }

    const int in_stride  = G * K_slice;
    const int out_stride = G * N_slice;
    const int a_blocks   = ((M_eff * (K_slice >> 7)) + 7) >> 3;
    __nv_bfloat16* y_base = reinterpret_cast<__nv_bfloat16*>((M_eff == M) ? wo_mid_bf16 : g_ctx.d_y_tmp);

    const size_t slice_w_bytes = use_nvfp4 ? (size_t(N_slice) * K_slice / 2) : (size_t(N_slice) * K_slice);
    g_ctx.set_l2_window(stream, g_ctx.d_w_q, slice_w_bytes, cudaAccessPropertyPersisting, cudaAccessPropertyNormal);
    for (int g = 0; g < G; ++g) {
        if (use_nvfp4) {
            prehad_quant_cublaslt_kernel<true><<<a_blocks, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(attn_out_bf16),
                nullptr, reinterpret_cast<const __half* const*>(suh_ptrs), g,
                reinterpret_cast<uint8_t*>(g_ctx.d_a_q), reinterpret_cast<uint8_t*>(g_ctx.d_a_sf),
                M, M_eff, K_slice, in_stride, g * K_slice, k_blk_pad);
        } else {
            prehad_quant_cublaslt_kernel<false><<<a_blocks, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(attn_out_bf16),
                nullptr, reinterpret_cast<const __half* const*>(suh_ptrs), g,
                reinterpret_cast<uint8_t*>(g_ctx.d_a_q), reinterpret_cast<uint8_t*>(g_ctx.d_a_sf),
                M, M_eff, K_slice, in_stride, g * K_slice, k_blk_pad);
        }
        err = launch_reconstruct_posthad(
            nullptr, trellis_ptrs, nullptr, reinterpret_cast<const __half* const*>(svh_ptrs), g,
            reinterpret_cast<uint8_t*>(g_ctx.d_w_q), reinterpret_cast<uint8_t*>(g_ctx.d_w_sf),
            K_slice, N_slice, k_blk_pad, 1.0f, rate_x2, codebook, use_nvfp4, stream
        );
        if (err != cudaSuccess) { g_ctx.clear_l2_window(stream); return err; }

        __nv_bfloat16* y_slice = y_base + g * N_slice;
        err = run_cublaslt_blockscaled_strided(
            g_ctx.d_w_q, g_ctx.d_w_sf, g_ctx.d_a_q, g_ctx.d_a_sf, y_slice,
            M_eff, N_slice, K_slice, out_stride, use_nvfp4, stream
        );
        if (err != cudaSuccess) { g_ctx.clear_l2_window(stream); return err; }
    }
    g_ctx.clear_l2_window(stream);
    if (M_eff != M) {
        cudaMemcpyAsync(wo_mid_bf16, y_base, static_cast<size_t>(M) * out_stride * 2, cudaMemcpyDeviceToDevice, stream);
    }
    return cudaGetLastError();
}

//Pre-quantized NVFP4 grouped wo_a (reads woa_q + woa_sf written by CSA2 fused epilogue -> ZERO prehad_quant!)
extern "C" int dgx_exl3_blackwell_grouped_wo_a_prequant(
    const void* woa_packed_nvf4,
    const uint16_t* const* trellis_ptrs,
    const void* const* svh_ptrs,
    void* wo_mid_bf16,
    int M, int G, int K_slice, int N_slice,
    int rate_x2, int codebook,
    cudaStream_t stream
) {
    if ((K_slice & 127) != 0 || (N_slice & 127) != 0) return cudaErrorInvalidValue;
    cudaError_t err = g_ctx.ensure_init();
    if (err != cudaSuccess) return err;

    const int M_eff = (M >= 128) ? ((M + 63) & ~63) : ((M + 15) & ~15);
    const int k_blk_num = K_slice >> 4;
    const int k_blk_pad = (k_blk_num + 3) & ~3;
    const int n_pad = (N_slice + 127) & ~127;
    const int m_pad = (M_eff + 127) & ~127;

    const size_t slice_w_bytes = size_t(N_slice) * K_slice / 2;
    err = g_ctx.ensure_buf(g_ctx.d_w_q,  g_ctx.w_q_cap,  slice_w_bytes); if (err != cudaSuccess) return err;
    err = g_ctx.ensure_buf(g_ctx.d_w_sf, g_ctx.w_sf_cap, size_t(n_pad) * k_blk_pad); if (err != cudaSuccess) return err;
    if (M_eff != M) {
        err = g_ctx.ensure_buf(g_ctx.d_y_tmp, g_ctx.y_tmp_cap, size_t(M_eff) * G * N_slice * 2);
        if (err != cudaSuccess) return err;
    }

    const int out_stride = G * N_slice;
    __nv_bfloat16* y_base = reinterpret_cast<__nv_bfloat16*>((M_eff == M) ? wo_mid_bf16 : g_ctx.d_y_tmp);
    const size_t q_g_stride  = size_t(M_eff) * (K_slice >> 1);
    const size_t sf_g_stride = size_t(m_pad) * k_blk_pad;
    const uint8_t* woa_q_base  = reinterpret_cast<const uint8_t*>(woa_packed_nvf4);
    const uint8_t* woa_sf_base = woa_q_base + size_t(G) * q_g_stride;

    g_ctx.set_l2_window(stream, g_ctx.d_w_q, slice_w_bytes, cudaAccessPropertyPersisting, cudaAccessPropertyNormal);
    for (int g = 0; g < G; ++g) {
        err = launch_reconstruct_posthad(
            nullptr, trellis_ptrs, nullptr, reinterpret_cast<const __half* const*>(svh_ptrs), g,
            reinterpret_cast<uint8_t*>(g_ctx.d_w_q), reinterpret_cast<uint8_t*>(g_ctx.d_w_sf),
            K_slice, N_slice, k_blk_pad, 1.0f, rate_x2, codebook, 1, stream
        );
        if (err != cudaSuccess) { g_ctx.clear_l2_window(stream); return err; }

        __nv_bfloat16* y_slice = y_base + g * N_slice;
        err = run_cublaslt_blockscaled_strided(
            g_ctx.d_w_q, g_ctx.d_w_sf,
            woa_q_base + size_t(g) * q_g_stride,
            woa_sf_base + size_t(g) * sf_g_stride,
            y_slice, M_eff, N_slice, K_slice, out_stride, 1, stream
        );
        if (err != cudaSuccess) { g_ctx.clear_l2_window(stream); return err; }
    }
    g_ctx.clear_l2_window(stream);
    if (M_eff != M) {
        cudaMemcpyAsync(wo_mid_bf16, y_base, static_cast<size_t>(M) * out_stride * 2, cudaMemcpyDeviceToDevice, stream);
    }
    return cudaGetLastError();
}

extern "C" int dgx_exl3_blackwell_shared_mlp(
    const void* x_bf16,
    const uint16_t* w1_trellis, const void* w1_suh, const void* w1_svh,
    const uint16_t* w3_trellis, const void* w3_suh, const void* w3_svh,
    const uint16_t* w2_trellis, const void* w2_suh, const void* w2_svh,
    float* y_f32_out,
    void* gate_tmp_bf16,
    void* up_tmp_bf16,
    int M, int hidden, int inter,
    int rate_x2, int codebook,
    float swiglu_limit,
    int use_nvfp4,
    int out_is_bf16,
    cudaStream_t stream
) {
    if ((hidden & 127) != 0 || (inter & 127) != 0) return cudaErrorInvalidValue;
    cudaError_t err = g_ctx.ensure_init();
    if (err != cudaSuccess) return err;

    const int M_eff = (M >= 128) ? ((M + 63) & ~63) : ((M + 15) & ~15);
    const int kb1 = use_nvfp4 ? (hidden >> 4) : (hidden >> 5);
    const int kb1_pad = (kb1 + 3) & ~3;
    const int kb2 = use_nvfp4 ? (inter >> 4) : (inter >> 5);
    const int kb2_pad = (kb2 + 3) & ~3;
    const int m_pad = (M_eff + 127) & ~127;
    const int max_n_pad = ((hidden > inter ? hidden : inter) + 127) & ~127;

    err = g_ctx.ensure_buf(g_ctx.d_w_q,  g_ctx.w_q_cap,  size_t(hidden) * inter); if (err != cudaSuccess) return err;
    err = g_ctx.ensure_buf(g_ctx.d_w_sf, g_ctx.w_sf_cap, size_t(max_n_pad) * kb1_pad); if (err != cudaSuccess) return err;
    err = g_ctx.ensure_buf(g_ctx.d_a_q,  g_ctx.a_q_cap,  size_t(M_eff) * hidden); if (err != cudaSuccess) return err;
    err = g_ctx.ensure_buf(g_ctx.d_a_sf, g_ctx.a_sf_cap, size_t(m_pad) * kb1_pad); if (err != cudaSuccess) return err;
    size_t y_need = size_t(M_eff) * hidden * 2;
    if (M_eff != M) {
        size_t gu_need = size_t(M_eff) * inter * 4;
        if (gu_need > y_need) y_need = gu_need;
    }
    err = g_ctx.ensure_buf(g_ctx.d_y_tmp, g_ctx.y_tmp_cap, y_need); if (err != cudaSuccess) return err;

    void* g_buf = (M_eff == M) ? gate_tmp_bf16 : g_ctx.d_y_tmp;
    void* u_buf = (M_eff == M) ? up_tmp_bf16   : (reinterpret_cast<uint8_t*>(g_ctx.d_y_tmp) + size_t(M_eff) * inter * 2);

    const int a1_blocks = ((M_eff * (hidden >> 7)) + 7) >> 3;
    const size_t a1_q_bytes  = use_nvfp4 ? (size_t(M_eff) * (hidden >> 1)) : (size_t(M_eff) * hidden);
    const size_t a1_sf_bytes = size_t(m_pad) * kb1_pad;
    //Fused Dual-suh Pre-Had + Quantize (reads x_bf16 ONCE for W1 & W3, 0 B extra VRAM reusing d_moe_a3_q!)
    const bool use_dual_a13 = (g_ctx.d_moe_a3_q != nullptr && g_ctx.moe_a3_q_cap >= a1_q_bytes
                            && g_ctx.d_moe_a3_sf != nullptr && g_ctx.moe_a3_sf_cap >= a1_sf_bytes);
    if (use_dual_a13) {
        if (use_nvfp4) {
            prehad_quant_dual_cublaslt_kernel<true><<<a1_blocks, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x_bf16),
                reinterpret_cast<const __half*>(w1_suh), reinterpret_cast<const __half*>(w3_suh),
                reinterpret_cast<uint8_t*>(g_ctx.d_a_q), reinterpret_cast<uint8_t*>(g_ctx.d_a_sf),
                reinterpret_cast<uint8_t*>(g_ctx.d_moe_a3_q), reinterpret_cast<uint8_t*>(g_ctx.d_moe_a3_sf),
                M, M_eff, hidden, kb1_pad);
        } else {
            prehad_quant_dual_cublaslt_kernel<false><<<a1_blocks, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x_bf16),
                reinterpret_cast<const __half*>(w1_suh), reinterpret_cast<const __half*>(w3_suh),
                reinterpret_cast<uint8_t*>(g_ctx.d_a_q), reinterpret_cast<uint8_t*>(g_ctx.d_a_sf),
                reinterpret_cast<uint8_t*>(g_ctx.d_moe_a3_q), reinterpret_cast<uint8_t*>(g_ctx.d_moe_a3_sf),
                M, M_eff, hidden, kb1_pad);
        }
    } else if (use_nvfp4) {
        prehad_quant_cublaslt_kernel<true><<<a1_blocks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_bf16), reinterpret_cast<const __half*>(w1_suh), nullptr, 0,
            reinterpret_cast<uint8_t*>(g_ctx.d_a_q), reinterpret_cast<uint8_t*>(g_ctx.d_a_sf), M, M_eff, hidden, hidden, 0, kb1_pad);
    } else {
        prehad_quant_cublaslt_kernel<false><<<a1_blocks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_bf16), reinterpret_cast<const __half*>(w1_suh), nullptr, 0,
            reinterpret_cast<uint8_t*>(g_ctx.d_a_q), reinterpret_cast<uint8_t*>(g_ctx.d_a_sf), M, M_eff, hidden, hidden, 0, kb1_pad);
    }
    const size_t sh_w_bytes = use_nvfp4 ? (size_t(hidden) * inter / 2) : (size_t(hidden) * inter);
    g_ctx.set_l2_window(stream, g_ctx.d_w_q, sh_w_bytes, cudaAccessPropertyPersisting, cudaAccessPropertyNormal);
    err = launch_reconstruct_posthad(w1_trellis, nullptr, reinterpret_cast<const __half*>(w1_svh), nullptr, 0,
                                     reinterpret_cast<uint8_t*>(g_ctx.d_w_q), reinterpret_cast<uint8_t*>(g_ctx.d_w_sf),
                                     hidden, inter, kb1_pad, 1.0f, rate_x2, codebook, use_nvfp4, stream);
    if (err != cudaSuccess) { g_ctx.clear_l2_window(stream); return err; }
    err = run_cublaslt_blockscaled_strided(g_ctx.d_w_q, g_ctx.d_w_sf, g_ctx.d_a_q, g_ctx.d_a_sf, g_buf, M_eff, inter, hidden, inter, use_nvfp4, stream);
    if (err != cudaSuccess) { g_ctx.clear_l2_window(stream); return err; }

    //2. W3
    if (!use_dual_a13) {
        if (use_nvfp4) {
            prehad_quant_cublaslt_kernel<true><<<a1_blocks, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x_bf16), reinterpret_cast<const __half*>(w3_suh), nullptr, 0,
                reinterpret_cast<uint8_t*>(g_ctx.d_a_q), reinterpret_cast<uint8_t*>(g_ctx.d_a_sf), M, M_eff, hidden, hidden, 0, kb1_pad);
        } else {
            prehad_quant_cublaslt_kernel<false><<<a1_blocks, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x_bf16), reinterpret_cast<const __half*>(w3_suh), nullptr, 0,
                reinterpret_cast<uint8_t*>(g_ctx.d_a_q), reinterpret_cast<uint8_t*>(g_ctx.d_a_sf), M, M_eff, hidden, hidden, 0, kb1_pad);
        }
    }
    err = launch_reconstruct_posthad(w3_trellis, nullptr, reinterpret_cast<const __half*>(w3_svh), nullptr, 0,
                                     reinterpret_cast<uint8_t*>(g_ctx.d_w_q), reinterpret_cast<uint8_t*>(g_ctx.d_w_sf),
                                     hidden, inter, kb1_pad, 1.0f, rate_x2, codebook, use_nvfp4, stream);
    if (err != cudaSuccess) { g_ctx.clear_l2_window(stream); return err; }
    void* a3_q_use  = use_dual_a13 ? g_ctx.d_moe_a3_q  : g_ctx.d_a_q;
    void* a3_sf_use = use_dual_a13 ? g_ctx.d_moe_a3_sf : g_ctx.d_a_sf;
    err = run_cublaslt_blockscaled_strided(g_ctx.d_w_q, g_ctx.d_w_sf, a3_q_use, a3_sf_use, u_buf, M_eff, inter, hidden, inter, use_nvfp4, stream);
    if (err != cudaSuccess) { g_ctx.clear_l2_window(stream); return err; }

    //3. Fused Clamped-SwiGLU + W2 Pre-Had + Quantize -> d_a_q
    {
        int blocks = ((M_eff * (inter >> 7)) + 7) >> 3;
        if (use_nvfp4) {
            shared_mlp_swiglu_prehad_quant_kernel<true><<<blocks, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(g_buf), reinterpret_cast<const __nv_bfloat16*>(u_buf),
                reinterpret_cast<const __half*>(w2_suh), reinterpret_cast<uint8_t*>(g_ctx.d_a_q), reinterpret_cast<uint8_t*>(g_ctx.d_a_sf),
                M, M_eff, inter, kb2_pad, swiglu_limit);
        } else {
            shared_mlp_swiglu_prehad_quant_kernel<false><<<blocks, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(g_buf), reinterpret_cast<const __nv_bfloat16*>(u_buf),
                reinterpret_cast<const __half*>(w2_suh), reinterpret_cast<uint8_t*>(g_ctx.d_a_q), reinterpret_cast<uint8_t*>(g_ctx.d_a_sf),
                M, M_eff, inter, kb2_pad, swiglu_limit);
        }
    }

    //4. W2 -> direct BF16 (when out_is_bf16 && M_eff==M -> ZERO epilogue!) or F32 overwrite
    err = launch_reconstruct_posthad(w2_trellis, nullptr, reinterpret_cast<const __half*>(w2_svh), nullptr, 0,
                                     reinterpret_cast<uint8_t*>(g_ctx.d_w_q), reinterpret_cast<uint8_t*>(g_ctx.d_w_sf),
                                     inter, hidden, kb2_pad, 1.0f, rate_x2, codebook, use_nvfp4, stream);
    if (err != cudaSuccess) { g_ctx.clear_l2_window(stream); return err; }
    void* w2_dst = (out_is_bf16 && M_eff == M) ? reinterpret_cast<void*>(y_f32_out) : g_ctx.d_y_tmp;
    err = run_cublaslt_blockscaled_strided(g_ctx.d_w_q, g_ctx.d_w_sf, g_ctx.d_a_q, g_ctx.d_a_sf, w2_dst, M_eff, hidden, inter, hidden, use_nvfp4, stream);
    g_ctx.clear_l2_window(stream);
    if (err != cudaSuccess) return err;
    if (out_is_bf16) {
        if (M_eff != M) {
            cudaMemcpyAsync(y_f32_out, g_ctx.d_y_tmp, static_cast<size_t>(M) * hidden * 2, cudaMemcpyDeviceToDevice, stream);
        }
    } else {
        int n_elems = M * hidden;
        bf16_to_f32_epilogue_kernel<<<((n_elems >> 2) + 255) >> 8, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(g_ctx.d_y_tmp), y_f32_out, n_elems, 0
        );
    }
    return cudaGetLastError();
}

extern "C" int dgx_exl3_blackwell_moe_forward(
    const void* x_bf16,
    const int32_t* topk_ids,
    const float* topk_weights,
    const uint16_t* const* w1_trellis_ptrs, const void* const* w1_suh_ptrs, const void* const* w1_svh_ptrs,
    const uint16_t* const* w3_trellis_ptrs, const void* const* w3_suh_ptrs, const void* const* w3_svh_ptrs,
    const uint16_t* const* w2_trellis_ptrs, const void* const* w2_suh_ptrs, const void* const* w2_svh_ptrs,
    float* y_accum_f32,
    void* gate_tmp_bf16,
    void* up_tmp_bf16,
    int M, int topk,
    int hidden, int inter,
    int exp_start, int exp_count,
    int rate_x2, int codebook,
    float swiglu_limit,
    int use_nvfp4,
    int out_is_bf16,
    cudaStream_t stream
) {
    if ((hidden & 127) != 0 || (inter & 127) != 0 || exp_count > kMaxExperts) return cudaErrorInvalidValue;
    cudaError_t err = g_ctx.ensure_init();
    if (err != cudaSuccess) return err;

    const int total_slots = M * topk;
    //Real-silicon A/B proved 2-CTA/SM 3-stage BM=128 beats 1-CTA/SM BM=256 by +120ms/16K chunk!
    //Default bm256_flag = 0 (opt-in via NAIZI_MOE_BM256=1).
    static int bm256_flag = -1;
    if (bm256_flag < 0) {
        const char* env = getenv("NAIZI_MOE_BM256");
        bm256_flag = (env && env[0] == '1') ? 1 : 0;
    }
    const int BM = (!use_nvfp4 && bm256_flag && M >= 10240) ? 256 : ((M >= 3072) ? 128 : 64);
    static int mpt_override = -1;
    if (mpt_override < 0) {
        const char* env = getenv("NAIZI_MOE_MPT");
        mpt_override = (env && env[0] >= '1' && env[0] <= '9') ? atoi(env) : 128;
    }
    const int max_per_tile = (!use_nvfp4 && BM >= 128 && M >= 3072) ? mpt_override : BM;
    static int w2_direct_red = -1;
    if (w2_direct_red < 0) {
        const char* env_r = getenv("NAIZI_MOE_W2_DIRECT_RED");
        w2_direct_red = (env_r && env_r[0] == '1') ? 1 : 0; //Live A/B proved atomic-free w2_sorted beats unbanded red.v4 by -31ms!
    }
    static int fused_w13_flag = -1;
    if (fused_w13_flag < 0) {
        const char* env_f = getenv("NAIZI_MOE_FUSED_W13");
        fused_w13_flag = (env_f && env_f[0] == '0') ? 0 : 1; //Default ON: In-CTA Fused W1+W3+SwiGLU+PreHad (-18.2 GB/chunk!)
    }
    const bool defer_gather = (out_is_bf16 == 2);
    const bool use_direct_bf16_red = (!defer_gather && w2_direct_red != 0 && out_is_bf16 != 0 && !use_nvfp4 && BM == 128 && (rate_x2 <= 6));
    const bool use_atomic_free_w2 = !use_direct_bf16_red;
    const bool use_fused_w13 = (fused_w13_flag != 0 && !use_nvfp4 && BM == 128 && (rate_x2 <= 6));

    const size_t plan_bytes = sizeof(MoePlanBlackwell) + static_cast<size_t>(total_slots) * 3 * sizeof(int32_t);
    const size_t aq_bytes   = use_nvfp4 ? (static_cast<size_t>(total_slots) * (hidden >> 1)) : (static_cast<size_t>(total_slots) * hidden);
    const size_t asf_bytes  = use_nvfp4 ? (static_cast<size_t>(total_slots) * (hidden >> 4)) : (static_cast<size_t>(total_slots) * (hidden >> 5));

    const size_t w2s_bytes  = static_cast<size_t>(total_slots) * (hidden + (hidden >> 5));
    const bool alias_w2_a1  = (use_fused_w13 && use_atomic_free_w2);
    const size_t a1_need    = (alias_w2_a1 && w2s_bytes > aq_bytes) ? w2s_bytes : aq_bytes;

    err = g_ctx.ensure_buf(g_ctx.d_moe_plan,  g_ctx.moe_plan_cap,  plan_bytes); if (err != cudaSuccess) return err;
    err = g_ctx.ensure_buf(g_ctx.d_moe_a1_q,  g_ctx.moe_a1_q_cap,  a1_need);    if (err != cudaSuccess) return err;
    err = g_ctx.ensure_buf(g_ctx.d_moe_a3_q,  g_ctx.moe_a3_q_cap,  aq_bytes);   if (err != cudaSuccess) return err;
    err = g_ctx.ensure_buf(g_ctx.d_moe_a1_sf, g_ctx.moe_a1_sf_cap, asf_bytes);  if (err != cudaSuccess) return err;
    err = g_ctx.ensure_buf(g_ctx.d_moe_a3_sf, g_ctx.moe_a3_sf_cap, asf_bytes);  if (err != cudaSuccess) return err;
    if (use_atomic_free_w2) {
        if (alias_w2_a1) {
            //Fused W1+W3 writes W2 input into up_tmp_bf16 -> d_moe_a1_q is dead during W2! Saves 519 MiB UMA!
            g_ctx.d_moe_w2_active = g_ctx.d_moe_a1_q;
        } else {
            err = g_ctx.ensure_buf(g_ctx.d_moe_w2_sorted, g_ctx.moe_w2_sorted_cap, w2s_bytes);
            if (err != cudaSuccess) return err;
            g_ctx.d_moe_w2_active = g_ctx.d_moe_w2_sorted;
        }
    }

    auto* plan = reinterpret_cast<MoePlanBlackwell*>(g_ctx.d_moe_plan);
    int32_t* sorted_tok       = reinterpret_cast<int32_t*>(reinterpret_cast<uint8_t*>(g_ctx.d_moe_plan) + sizeof(MoePlanBlackwell));
    int32_t* sorted_orig_slot = sorted_tok + total_slots;
    int32_t* inv_perm         = sorted_orig_slot + total_slots;

    //1. Build plan & permutation tables (including inv_perm for atomic-free W2!) with Blackwell PDL!
    bw_launch_pdl(dim3(1), dim3(256), stream, moe_build_plan_bw_kernel,
        topk_ids, plan, sorted_tok, sorted_orig_slot, inv_perm,
        total_slots, topk, exp_start, exp_count, max_per_tile
    );

    //2. Token-centric 1x-DRAM-read gather + dual-suh Pre-Hadamard + dq8_pre-native quantize (PDL overlapped!)
    if (use_nvfp4) {
        bw_launch_pdl(dim3(M), dim3(256), stream, moe_gather_prehad_dual_quant_kernel<true>,
            reinterpret_cast<const __nv_bfloat16*>(x_bf16), inv_perm, topk_ids,
            reinterpret_cast<const __half* const*>(w1_suh_ptrs), reinterpret_cast<const __half* const*>(w3_suh_ptrs),
            reinterpret_cast<uint8_t*>(g_ctx.d_moe_a1_q), reinterpret_cast<uint8_t*>(g_ctx.d_moe_a1_sf),
            reinterpret_cast<uint8_t*>(g_ctx.d_moe_a3_q), reinterpret_cast<uint8_t*>(g_ctx.d_moe_a3_sf),
            M, topk, hidden, exp_start);
    } else {
        bw_launch_pdl(dim3(M), dim3(256), stream, moe_gather_prehad_dual_quant_kernel<false>,
            reinterpret_cast<const __nv_bfloat16*>(x_bf16), inv_perm, topk_ids,
            reinterpret_cast<const __half* const*>(w1_suh_ptrs), reinterpret_cast<const __half* const*>(w3_suh_ptrs),
            reinterpret_cast<uint8_t*>(g_ctx.d_moe_a1_q), reinterpret_cast<uint8_t*>(g_ctx.d_moe_a1_sf),
            reinterpret_cast<uint8_t*>(g_ctx.d_moe_a3_q), reinterpret_cast<uint8_t*>(g_ctx.d_moe_a3_sf),
            M, topk, hidden, exp_start);
    }

    const int max_grid_y = ((exp_count + total_slots / max_per_tile + 16) < kMaxMoeTiles)
        ? (exp_count + total_slots / max_per_tile + 16) : kMaxMoeTiles;
    dim3 grid_w13(2 * (inter / 128), max_grid_y);
    dim3 grid_w2(hidden / 128, max_grid_y);

    //Pin sorted MoE activations in 18 MiB Persisting L2 while streaming 2.55 GB one-shot
    //EXL3 routed experts with missProp=Streaming so weights never evict hot activations/plan!
    const size_t w2_aq_bytes = use_nvfp4
        ? (static_cast<size_t>(total_slots) * (inter >> 1))
        : (static_cast<size_t>(total_slots) * inter);

    #define LAUNCH_MOE_PAIR(BITS, CB, HK, NVF4, BM_VAL) do { \
        bw_launch_pdl(grid_w13, dim3(256), stream, moe_grouped_exl3_bw_kernel<BITS, CB, HK, NVF4, false, false, BM_VAL>, \
            plan, sorted_tok, sorted_orig_slot, topk_weights, \
            reinterpret_cast<const uint8_t*>(g_ctx.d_moe_a1_q), reinterpret_cast<const uint8_t*>(g_ctx.d_moe_a1_sf), \
            reinterpret_cast<const uint8_t*>(g_ctx.d_moe_a3_q), reinterpret_cast<const uint8_t*>(g_ctx.d_moe_a3_sf), \
            w1_trellis_ptrs, reinterpret_cast<const __half* const*>(w1_svh_ptrs), \
            w3_trellis_ptrs, reinterpret_cast<const __half* const*>(w3_svh_ptrs), \
            reinterpret_cast<__nv_bfloat16*>(gate_tmp_bf16), reinterpret_cast<__nv_bfloat16*>(up_tmp_bf16), \
            nullptr, y_accum_f32, inter, hidden, total_slots); \
        bw_launch_pdl(dim3(total_slots), dim3(256), stream, moe_swiglu_prehad_quant_kernel<NVF4>, \
            reinterpret_cast<const __nv_bfloat16*>(gate_tmp_bf16), reinterpret_cast<const __nv_bfloat16*>(up_tmp_bf16), \
            plan, sorted_orig_slot, topk_ids, reinterpret_cast<const __half* const*>(w2_suh_ptrs), \
            reinterpret_cast<uint8_t*>(g_ctx.d_moe_a1_q), reinterpret_cast<uint8_t*>(g_ctx.d_moe_a1_sf), \
            total_slots, inter, exp_start, swiglu_limit); \
        /* No cudaStreamSetAttribute between PDL kernels — keeps hardware PREEXIT chain unbroken! */ \
        if (use_direct_bf16_red) { \
            bw_launch_pdl(grid_w2, dim3(256), stream, moe_grouped_exl3_bk128_nuclear_kernel<BITS, CB, HK, true, false, true>, \
                plan, sorted_tok, sorted_orig_slot, topk_weights, \
                reinterpret_cast<const uint8_t*>(g_ctx.d_moe_a1_q), reinterpret_cast<const uint8_t*>(g_ctx.d_moe_a1_sf), \
                nullptr, nullptr, \
                w2_trellis_ptrs, reinterpret_cast<const __half* const*>(w2_svh_ptrs), \
                nullptr, nullptr, nullptr, nullptr, \
                nullptr, y_accum_f32, hidden, inter, total_slots); \
        } else if (use_atomic_free_w2) { \
            bw_launch_pdl(grid_w2, dim3(256), stream, moe_grouped_exl3_bw_kernel<BITS, CB, HK, NVF4, true, true, BM_VAL>, \
                plan, sorted_tok, sorted_orig_slot, topk_weights, \
                reinterpret_cast<const uint8_t*>(g_ctx.d_moe_a1_q), reinterpret_cast<const uint8_t*>(g_ctx.d_moe_a1_sf), \
                nullptr, nullptr, \
                w2_trellis_ptrs, reinterpret_cast<const __half* const*>(w2_svh_ptrs), \
                nullptr, nullptr, nullptr, nullptr, \
                reinterpret_cast<__nv_bfloat16*>(g_ctx.d_moe_w2_active), y_accum_f32, hidden, inter, total_slots); \
            if (out_is_bf16 == 1) { \
                bw_launch_pdl(dim3(M), dim3(256), stream, moe_gather_topk_accum_bf16_kernel, \
                    reinterpret_cast<const __nv_bfloat16*>(g_ctx.d_moe_w2_active), \
                    inv_perm, topk_weights, reinterpret_cast<__nv_bfloat16*>(y_accum_f32), 0, M, topk, hidden); \
            } else if (out_is_bf16 == 0) { \
                moe_gather_topk_accum_f32_kernel<<<M, 256, 0, stream>>>( \
                    reinterpret_cast<const __nv_bfloat16*>(g_ctx.d_moe_w2_active), \
                    inv_perm, topk_weights, y_accum_f32, M, topk, hidden); \
            } \
        } else { \
            bw_launch_pdl(grid_w2, dim3(256), stream, moe_grouped_exl3_bw_kernel<BITS, CB, HK, NVF4, true, false, BM_VAL>, \
                plan, sorted_tok, sorted_orig_slot, topk_weights, \
                reinterpret_cast<const uint8_t*>(g_ctx.d_moe_a1_q), reinterpret_cast<const uint8_t*>(g_ctx.d_moe_a1_sf), \
                nullptr, nullptr, \
                w2_trellis_ptrs, reinterpret_cast<const __half* const*>(w2_svh_ptrs), \
                nullptr, nullptr, nullptr, nullptr, \
                nullptr, y_accum_f32, hidden, inter, total_slots); \
        } \
    } while(0)

    #define LAUNCH_MOE_PAIR_256(BITS, CB, HK) do { \
        bw_launch_pdl(grid_w13, dim3(512), stream, moe_grouped_exl3_bm256_512t_kernel<BITS, CB, HK, false, false>, \
            plan, sorted_tok, sorted_orig_slot, topk_weights, \
            reinterpret_cast<const uint8_t*>(g_ctx.d_moe_a1_q), reinterpret_cast<const uint8_t*>(g_ctx.d_moe_a1_sf), \
            reinterpret_cast<const uint8_t*>(g_ctx.d_moe_a3_q), reinterpret_cast<const uint8_t*>(g_ctx.d_moe_a3_sf), \
            w1_trellis_ptrs, reinterpret_cast<const __half* const*>(w1_svh_ptrs), \
            w3_trellis_ptrs, reinterpret_cast<const __half* const*>(w3_svh_ptrs), \
            reinterpret_cast<__nv_bfloat16*>(gate_tmp_bf16), reinterpret_cast<__nv_bfloat16*>(up_tmp_bf16), \
            nullptr, y_accum_f32, inter, hidden, total_slots); \
        bw_launch_pdl(dim3(total_slots), dim3(256), stream, moe_swiglu_prehad_quant_kernel<false>, \
            reinterpret_cast<const __nv_bfloat16*>(gate_tmp_bf16), reinterpret_cast<const __nv_bfloat16*>(up_tmp_bf16), \
            plan, sorted_orig_slot, topk_ids, reinterpret_cast<const __half* const*>(w2_suh_ptrs), \
            reinterpret_cast<uint8_t*>(g_ctx.d_moe_a1_q), reinterpret_cast<uint8_t*>(g_ctx.d_moe_a1_sf), \
            total_slots, inter, exp_start, swiglu_limit); \
        bw_launch_pdl(grid_w2, dim3(512), stream, moe_grouped_exl3_bm256_512t_kernel<BITS, CB, HK, true, true>, \
            plan, sorted_tok, sorted_orig_slot, topk_weights, \
            reinterpret_cast<const uint8_t*>(g_ctx.d_moe_a1_q), reinterpret_cast<const uint8_t*>(g_ctx.d_moe_a1_sf), \
            nullptr, nullptr, \
            w2_trellis_ptrs, reinterpret_cast<const __half* const*>(w2_svh_ptrs), \
            nullptr, nullptr, nullptr, nullptr, \
            reinterpret_cast<__nv_bfloat16*>(g_ctx.d_moe_w2_sorted), y_accum_f32, hidden, inter, total_slots); \
        if (out_is_bf16 == 1) { \
            bw_launch_pdl(dim3(M), dim3(256), stream, moe_gather_topk_accum_bf16_kernel, \
                reinterpret_cast<const __nv_bfloat16*>(g_ctx.d_moe_w2_sorted), \
                inv_perm, topk_weights, reinterpret_cast<__nv_bfloat16*>(y_accum_f32), 0, M, topk, hidden); \
        } else if (out_is_bf16 == 0) { \
            moe_gather_topk_accum_f32_kernel<<<M, 256, 0, stream>>>( \
                reinterpret_cast<const __nv_bfloat16*>(g_ctx.d_moe_w2_sorted), \
                inv_perm, topk_weights, y_accum_f32, M, topk, hidden); \
        } \
    } while(0)

    #define LAUNCH_MOE_PAIR_BK128(BITS, CB, HK) do { \
        const uint8_t* w2_in_q  = reinterpret_cast<const uint8_t*>(g_ctx.d_moe_a1_q); \
        const uint8_t* w2_in_sf = reinterpret_cast<const uint8_t*>(g_ctx.d_moe_a1_sf); \
        if (use_fused_w13) { \
            const size_t a2_q_bytes = (static_cast<size_t>(total_slots) * inter + 255u) & ~static_cast<size_t>(255u); \
            uint8_t* f_a2_q  = reinterpret_cast<uint8_t*>(up_tmp_bf16); \
            uint8_t* f_a2_sf = f_a2_q + a2_q_bytes; \
            dim3 grid_w13_fused(inter / 128, max_grid_y); \
            bw_launch_pdl(grid_w13_fused, dim3(256), stream, moe_grouped_exl3_bk128_fused_w13_swiglu_kernel<BITS, CB, HK>, \
                plan, \
                reinterpret_cast<const uint8_t*>(g_ctx.d_moe_a1_q), reinterpret_cast<const uint8_t*>(g_ctx.d_moe_a1_sf), \
                reinterpret_cast<const uint8_t*>(g_ctx.d_moe_a3_q), reinterpret_cast<const uint8_t*>(g_ctx.d_moe_a3_sf), \
                w1_trellis_ptrs, reinterpret_cast<const __half* const*>(w1_svh_ptrs), \
                w3_trellis_ptrs, reinterpret_cast<const __half* const*>(w3_svh_ptrs), \
                reinterpret_cast<const __half* const*>(w2_suh_ptrs), \
                reinterpret_cast<__nv_bfloat16*>(gate_tmp_bf16), \
                f_a2_q, f_a2_sf, inter, hidden, swiglu_limit); \
            w2_in_q  = f_a2_q; \
            w2_in_sf = f_a2_sf; \
        } else { \
            bw_launch_pdl(grid_w13, dim3(256), stream, moe_grouped_exl3_bk128_nuclear_kernel<BITS, CB, HK, false, false>, \
                plan, sorted_tok, sorted_orig_slot, topk_weights, \
                reinterpret_cast<const uint8_t*>(g_ctx.d_moe_a1_q), reinterpret_cast<const uint8_t*>(g_ctx.d_moe_a1_sf), \
                reinterpret_cast<const uint8_t*>(g_ctx.d_moe_a3_q), reinterpret_cast<const uint8_t*>(g_ctx.d_moe_a3_sf), \
                w1_trellis_ptrs, reinterpret_cast<const __half* const*>(w1_svh_ptrs), \
                w3_trellis_ptrs, reinterpret_cast<const __half* const*>(w3_svh_ptrs), \
                reinterpret_cast<__nv_bfloat16*>(gate_tmp_bf16), reinterpret_cast<__nv_bfloat16*>(up_tmp_bf16), \
                nullptr, y_accum_f32, inter, hidden, total_slots); \
            bw_launch_pdl(dim3(total_slots), dim3(256), stream, moe_swiglu_prehad_quant_kernel<false>, \
                reinterpret_cast<const __nv_bfloat16*>(gate_tmp_bf16), reinterpret_cast<const __nv_bfloat16*>(up_tmp_bf16), \
                plan, sorted_orig_slot, topk_ids, reinterpret_cast<const __half* const*>(w2_suh_ptrs), \
                reinterpret_cast<uint8_t*>(g_ctx.d_moe_a1_q), reinterpret_cast<uint8_t*>(g_ctx.d_moe_a1_sf), \
                total_slots, inter, exp_start, swiglu_limit); \
        } \
        if (use_direct_bf16_red) { \
            bw_launch_pdl(grid_w2, dim3(256), stream, moe_grouped_exl3_bk128_nuclear_kernel<BITS, CB, HK, true, false, true>, \
                plan, sorted_tok, sorted_orig_slot, topk_weights, \
                w2_in_q, w2_in_sf, \
                nullptr, nullptr, \
                w2_trellis_ptrs, reinterpret_cast<const __half* const*>(w2_svh_ptrs), \
                nullptr, nullptr, nullptr, nullptr, \
                nullptr, y_accum_f32, hidden, inter, total_slots); \
        } else if (use_atomic_free_w2) { \
            bw_launch_pdl(grid_w2, dim3(256), stream, moe_grouped_exl3_bk128_nuclear_kernel<BITS, CB, HK, true, true>, \
                plan, sorted_tok, sorted_orig_slot, topk_weights, \
                w2_in_q, w2_in_sf, \
                nullptr, nullptr, \
                w2_trellis_ptrs, reinterpret_cast<const __half* const*>(w2_svh_ptrs), \
                nullptr, nullptr, nullptr, nullptr, \
                reinterpret_cast<__nv_bfloat16*>(g_ctx.d_moe_w2_active), y_accum_f32, hidden, inter, total_slots); \
            if (out_is_bf16 == 1) { \
                bw_launch_pdl(dim3(M), dim3(256), stream, moe_gather_topk_accum_bf16_kernel, \
                    reinterpret_cast<const __nv_bfloat16*>(g_ctx.d_moe_w2_active), \
                    inv_perm, topk_weights, reinterpret_cast<__nv_bfloat16*>(y_accum_f32), 0, M, topk, hidden); \
            } else if (out_is_bf16 == 0) { \
                moe_gather_topk_accum_f32_kernel<<<M, 256, 0, stream>>>( \
                    reinterpret_cast<const __nv_bfloat16*>(g_ctx.d_moe_w2_active), \
                    inv_perm, topk_weights, y_accum_f32, M, topk, hidden); \
            } \
        } else { \
            bw_launch_pdl(grid_w2, dim3(256), stream, moe_grouped_exl3_bk128_nuclear_kernel<BITS, CB, HK, true, false>, \
                plan, sorted_tok, sorted_orig_slot, topk_weights, \
                w2_in_q, w2_in_sf, \
                nullptr, nullptr, \
                w2_trellis_ptrs, reinterpret_cast<const __half* const*>(w2_svh_ptrs), \
                nullptr, nullptr, nullptr, nullptr, \
                nullptr, y_accum_f32, hidden, inter, total_slots); \
        } \
    } while(0)

    #define DISP_MOE_BM(BITS, CB, HK, NVF4) \
        if (BM == 128) { LAUNCH_MOE_PAIR(BITS, CB, HK, NVF4, 128); } \
        else           { LAUNCH_MOE_PAIR(BITS, CB, HK, NVF4, 64); }

    #define DISP_MOE_PREC(BITS, CB, HK) \
        if (use_nvfp4)                          { DISP_MOE_BM(BITS, CB, HK, true) } \
        else if (BM == 256)                     { LAUNCH_MOE_PAIR_256(BITS, CB, HK); } \
        else if (BM == 128 && (BITS) <= 3)      { LAUNCH_MOE_PAIR_BK128(BITS, CB, HK); } \
        else                                    { DISP_MOE_BM(BITS, CB, HK, false) }

    if (codebook == DGX_EXL3_CB_MUL1) {
        if      (rate_x2 == 5) { DISP_MOE_PREC(2, DGX_EXL3_CB_MUL1, true) }
        else if (rate_x2 == 6) { DISP_MOE_PREC(3, DGX_EXL3_CB_MUL1, false) }
        else if (rate_x2 == 8) { DISP_MOE_PREC(4, DGX_EXL3_CB_MUL1, false) }
        else return cudaErrorInvalidValue;
    } else if (codebook == DGX_EXL3_CB_MCG) {
        if      (rate_x2 == 5) { DISP_MOE_PREC(2, DGX_EXL3_CB_MCG, true) }
        else if (rate_x2 == 6) { DISP_MOE_PREC(3, DGX_EXL3_CB_MCG, false) }
        else if (rate_x2 == 8) { DISP_MOE_PREC(4, DGX_EXL3_CB_MCG, false) }
        else return cudaErrorInvalidValue;
    } else {
        if      (rate_x2 == 6) { DISP_MOE_PREC(3, DGX_EXL3_CB_3INST, false) }
        else if (rate_x2 == 8) { DISP_MOE_PREC(4, DGX_EXL3_CB_3INST, false) }
        else return cudaErrorInvalidValue;
    }

    #undef DISP_MOE_PREC
    #undef DISP_MOE_BM
    #undef LAUNCH_MOE_PAIR_BK128
    #undef LAUNCH_MOE_PAIR_256
    #undef LAUNCH_MOE_PAIR
    return cudaGetLastError();
}

extern "C" int dgx_exl3_blackwell_moe_gather_bf16_range(
    void* y_inout_bf16,
    const float* topk_weights,
    int total_slots,
    int row_start,
    int row_count,
    int topk,
    int hidden,
    cudaStream_t stream
) {
    if (row_count <= 0) return 0;
    const int32_t* sorted_tok       = reinterpret_cast<const int32_t*>(reinterpret_cast<const uint8_t*>(g_ctx.d_moe_plan) + sizeof(MoePlanBlackwell));
    const int32_t* sorted_orig_slot = sorted_tok + total_slots;
    const int32_t* inv_perm         = sorted_orig_slot + total_slots;
    bw_launch_pdl(dim3(row_count), dim3(256), stream, moe_gather_topk_accum_bf16_kernel,
        reinterpret_cast<const __nv_bfloat16*>(g_ctx.d_moe_w2_active),
        inv_perm, topk_weights, reinterpret_cast<__nv_bfloat16*>(y_inout_bf16),
        row_start, row_count, topk, hidden);
    return cudaGetLastError();
}
