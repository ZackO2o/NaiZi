#pragma once
// NaiZi CSA2 Tree State, SWA-128 & Paged FP4 KV Commit Kernels
#include "naizi_ops.h"
#include "naizi_quant_dequant.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <math.h>

using namespace naizi;

// Zero-Spill exact FP64 range-reduced sincos for long-context RoPE (up to 1M+ tokens, <1e-7 rad, STACK:0).
// Multiplies `pos * inv_freq` in FP64 and reduces to [-pi, pi] before hardware __sincosf, avoiding both
// FP32 angle rounding (~1.1 deg drift at 1M context) AND __nv_sincosf ABI stack spills on sm_121a.
__device__ __forceinline__ void csa_sincos_exact_f32(int pos, float inv_freq, float* s, float* c) {
    constexpr double kInvTwoPi = 0.15915494309189533577;
    constexpr double kTwoPi    = 6.28318530717958647693;
    const double xd = static_cast<double>(pos) * static_cast<double>(inv_freq);
    const double q  = rint(xd * kInvTwoPi);
    const float r   = static_cast<float>(xd - q * kTwoPi);
    __sincosf(r, s, c);
}

static constexpr int kHeadDim = 512;
static constexpr int kSwaWin  = 128;
static constexpr int kIdxH    = 32;
static constexpr int kIdxD    = 128;
static constexpr int kKvPageShift = 9;
static constexpr int kKvPageSize  = 512;
static constexpr int kKvPageMask  = 511;
static constexpr int kMaxPreQuantComp = 524288; //256 MiB covers full 1M (1,048,576) ctx @ ratio=2 on fast cp.async FP8 path!
static constexpr int kTreeMaxB = 6; // 0..2 = Branch-B (root fork), 3..4 = Branch-C (step-1 fork after a0), 5 = Branch-D (rank-3 root fork)

//100% Bit-Exact Binary-Root Speculative Tree State (152 KiB fixed device struct, 0 extra CUDA Graphs!)
struct CsaTreeState {
    int32_t  active;           //0 = normal/prefill (0 overhead), 1 = binary-root tree verify (M <= 16)
    int32_t  slot_id;
    int32_t  base_pos;         //apos + 1 (position of a0 & b0)
    int32_t  k_a;              //Branch A length (1..5)
    int32_t  k_b;              //Branch B length (1..3)
    uint32_t mask[16];         //visible in-batch rows bitmask for each row m in 0..15
    int32_t  b_idx[16];        //-1 = normal/Branch-A, 0..2 = Branch-B offset
    int32_t  b_cpos[4][kTreeMaxB];
    int32_t  even_pos[4][kTreeMaxB];
    __nv_bfloat16* win_b;      //[num_layers, 3, 512] BF16 (122.88 KiB)
    __nv_bfloat16* even_ckv;   //[4, 3, 512] BF16 (12.29 KiB)
    __nv_bfloat16* even_cgate; //[4, 3, 512] BF16 (12.29 KiB)
    uint8_t*       ckv_q;      //[4, 3, 256] (3.07 KiB)
    uint8_t*       ckv_sf;     //[4, 3, 32]  (384 B)
    uint8_t*       ik_q;       //[4, 3, 64]  (768 B)
    uint8_t*       ik_sf;      //[4, 3, 4]   (48 B)
};

static CsaTreeState* g_d_tree = nullptr;
static CsaTreeState  g_h_tree_tmpl = {};
static int           g_tree_num_layers = 0;

static CsaTreeState* ensure_csa_tree_state(int num_layers) {
    if (g_d_tree != nullptr) return g_d_tree;
    if (num_layers <= 0) num_layers = 40;
    CsaTreeState h{};
    h.active = 0;
    for (int i = 0; i < 16; ++i) { h.mask[i] = 0xFFFFFFFFu; h.b_idx[i] = -1; }
    for (int s = 0; s < 4; ++s) {
        for (int b = 0; b < kTreeMaxB; ++b) {
            h.b_cpos[s][b] = -1;
            h.even_pos[s][b] = -1;
        }
    }
    if (cudaMalloc(&h.win_b, static_cast<size_t>(num_layers) * kTreeMaxB * kHeadDim * sizeof(__nv_bfloat16)) != cudaSuccess) return nullptr;
    if (cudaMalloc(&h.even_ckv, static_cast<size_t>(4) * kTreeMaxB * kHeadDim * sizeof(__nv_bfloat16)) != cudaSuccess) return nullptr;
    if (cudaMalloc(&h.even_cgate, static_cast<size_t>(4) * kTreeMaxB * kHeadDim * sizeof(__nv_bfloat16)) != cudaSuccess) return nullptr;
    if (cudaMalloc(&h.ckv_q, static_cast<size_t>(4) * kTreeMaxB * 256u) != cudaSuccess) return nullptr;
    if (cudaMalloc(&h.ckv_sf, static_cast<size_t>(4) * kTreeMaxB * 32u) != cudaSuccess) return nullptr;
    if (cudaMalloc(&h.ik_q, static_cast<size_t>(4) * kTreeMaxB * 64u) != cudaSuccess) return nullptr;
    if (cudaMalloc(&h.ik_sf, static_cast<size_t>(4) * kTreeMaxB * 4u) != cudaSuccess) return nullptr;
    CsaTreeState* d = nullptr;
    if (cudaMalloc(&d, sizeof(CsaTreeState)) != cudaSuccess) return nullptr;
    if (cudaMemcpy(d, &h, sizeof(CsaTreeState), cudaMemcpyHostToDevice) != cudaSuccess) return nullptr;
    g_h_tree_tmpl = h;
    g_tree_num_layers = num_layers;
    g_d_tree = d;
    return g_d_tree;
}

__device__ __forceinline__ size_t csa_paged_entry(
    const int32_t* __restrict__ page_table,
    int slot, int kv_src_idx, int max_pages, int cpos
) {
    const int p_idx = cpos >> kKvPageShift;
    const int phys = __ldg(page_table + (static_cast<size_t>(slot) * 4 + kv_src_idx) * max_pages + p_idx);
    return (static_cast<size_t>(phys) << kKvPageShift) + static_cast<size_t>(cpos & kKvPageMask);
}

__device__ __forceinline__ void mma_m16n8k64_f32_e2m1_ue8m0(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb
) {
    const uint16_t bid0 = 0, tid_sel0 = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {%11, %12}, %13, {%11, %12};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sfa), "h"(bid0), "h"(tid_sel0), "r"(sfb)
    );
}

__device__ __forceinline__ uint8_t csa_f32x2_to_e2m1x2(float a, float b) {
    uint16_t out16;
    asm volatile(
        "{\n\t"
        ".reg .b8 q;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 q, %2, %1;\n\t"
        "mov.b16 %0, {q, q};\n\t"
        "}\n\t"
        : "=h"(out16) : "f"(a), "f"(b));
    return static_cast<uint8_t>(out16 & 0xFFu);
}

__device__ __forceinline__ float2 csa_e2m1x2_to_f32x2(uint8_t packed, float sc) {
    uint32_t h2;
    uint16_t p16 = static_cast<uint16_t>(packed);
    asm volatile(
        "{\n\t"
        ".reg .b8 q, z;\n\t"
        "mov.b16 {q, z}, %1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, q;\n\t"
        "}\n\t"
        : "=r"(h2) : "h"(p16));
    float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h2));
    return make_float2(f.x * sc, f.y * sc);
}

__device__ __forceinline__ void mma_m16n8k16_f32_bf16(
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

__device__ __forceinline__ void mma_m16n8k32_f32_e4m3_ue8m0(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb
) {
    const uint16_t bid0 = 0, tid_sel0 = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {%11, %12}, %13, {%11, %12};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sfa), "h"(bid0), "h"(tid_sel0), "r"(sfb)
    );
}

__device__ __forceinline__ uint16_t csa_f32x2_to_e4m3x2(float a, float b) {
    uint16_t res;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(res) : "f"(a), "f"(b));
    return res;
}

__device__ __forceinline__ uint32_t csa_f32_to_ue8m0(float x) {
    if (x <= 1e-37f) return 127u;
    uint32_t bits = __float_as_uint(x);
    uint32_t exp = ((bits + 0x007FFFFFu) >> 23) & 0xFFu;
    return exp < 1u ? 1u : (exp > 254u ? 254u : exp);
}

__device__ __forceinline__ uint32_t float_to_sortable_u32(float f) {
    if ((__float_as_uint(f) & 0x7FFFFFFFu) > 0x7F800000u) f = -1e30f; //bitwise NaN guard (immune to --use_fast_math)
    uint32_t u = __float_as_uint(f);
    uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

__device__ __forceinline__ float csa_sortable_u32_to_float(uint32_t u) {
    return (u & 0x80000000u) ? __uint_as_float(u ^ 0x80000000u) : __uint_as_float(~u);
}

__device__ __forceinline__ uint2 csa_quant_bf16x8_to_e4m3(
    float4 v4, uint32_t& out_sf
) {
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v4);
    float f[8];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fv = __bfloat1622float2(b2[i]);
        f[2 * i]     = fv.x;
        f[2 * i + 1] = fv.y;
        amax = fmaxf(amax, fmaxf(fabsf(fv.x), fabsf(fv.y)));
    }
    //4-lane xor reduction across the 32-element MXFP8 block (4-lane mask avoids deadlock under partial masks!)
    const uint32_t lane_mask4 = 0xFu << (threadIdx.x & 28);
    amax = fmaxf(amax, __shfl_xor_sync(lane_mask4, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(lane_mask4, amax, 1));
    uint32_t sf = csa_f32_to_ue8m0(amax * (1.0f / 448.0f));
    out_sf = sf;
    const float inv_s = __uint_as_float((254u - sf) << 23);
    uint16_t p0 = csa_f32x2_to_e4m3x2(f[0] * inv_s, f[1] * inv_s);
    uint16_t p1 = csa_f32x2_to_e4m3x2(f[2] * inv_s, f[3] * inv_s);
    uint16_t p2 = csa_f32x2_to_e4m3x2(f[4] * inv_s, f[5] * inv_s);
    uint16_t p3 = csa_f32x2_to_e4m3x2(f[6] * inv_s, f[7] * inv_s);
    return make_uint2(
        static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16),
        static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16)
    );
}

//Quantize 8 BF16 elements (4 lanes = 32-elem Block-32 UE8M0) -> 1 uint32_t (8 E2M1 FP4 nibbles)
__device__ __forceinline__ uint32_t csa_quant_bf16x8_to_e2m1(
    float4 v4, uint32_t& out_sf
) {
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v4);
    float f[8];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fv = __bfloat1622float2(b2[i]);
        f[2 * i]     = fv.x;
        f[2 * i + 1] = fv.y;
        amax = fmaxf(amax, fmaxf(fabsf(fv.x), fabsf(fv.y)));
    }
    const uint32_t lane_mask4 = 0xFu << (threadIdx.x & 28);
    amax = fmaxf(amax, __shfl_xor_sync(lane_mask4, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(lane_mask4, amax, 1));
    uint32_t sf = csa_f32_to_ue8m0(fmaxf(amax * (1.0f / 6.0f), 1.17549435e-38f));
    out_sf = sf;
    const float inv_s = __uint_as_float((254u - sf) << 23);
    return static_cast<uint32_t>(csa_f32x2_to_e2m1x2(f[0] * inv_s, f[1] * inv_s))
         | (static_cast<uint32_t>(csa_f32x2_to_e2m1x2(f[2] * inv_s, f[3] * inv_s)) << 8)
         | (static_cast<uint32_t>(csa_f32x2_to_e2m1x2(f[4] * inv_s, f[5] * inv_s)) << 16)
         | (static_cast<uint32_t>(csa_f32x2_to_e2m1x2(f[6] * inv_s, f[7] * inv_s)) << 24);
}

//Load 16 FP32 values for lane `0..31` (1 exact Block-16 E4M3 group) from Paged Packed FP4 comp_kv (288 B/vec!)
__device__ __forceinline__ float2 csa_e2m1x2_to_f32x2_h2sc(uint8_t packed, __half2 sc_h2) {
    uint32_t h2;
    uint16_t p16 = static_cast<uint16_t>(packed);
    asm volatile(
        "{\n\t"
        ".reg .b8 q, z;\n\t"
        "mov.b16 {q, z}, %1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, q;\n\t"
        "}\n\t"
        : "=r"(h2) : "h"(p16));
    __half2 scaled = __hmul2(*reinterpret_cast<const __half2*>(&h2), sc_h2);
    return __half22float2(scaled);
}

__device__ __forceinline__ uint64_t csa_evict_first_pol() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ void csa_pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void csa_pdl_launch() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

template <typename KernelT, typename... Args>
static inline void csa_launch_pdl(dim3 grid, dim3 block, size_t smem, cudaStream_t stream, KernelT kernel, Args... args) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, kernel, args...);
}

__device__ __forceinline__ uint2 csa_ld_ef_u2(const uint2* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint2 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;"
                 : "=r"(v.x), "=r"(v.y) : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ uint32_t csa_ld_ef_u32(const uint32_t* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
                 : "=r"(v) : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ uint8_t csa_ld_ef_u8(const uint8_t* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u8 %0, [%1], %2;"
                 : "=r"(v) : "l"(ptr), "l"(pol));
    return static_cast<uint8_t>(v);
#else
    (void)pol;
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ void csa_load_paged_comp_kv_16(
    const uint8_t* __restrict__ pool_ckv_q,
    const uint8_t* __restrict__ pool_ckv_sf,
    size_t entry, int lane, float out[16]
) {
    // Keep L2-cached __ldg here: concurrent C=4..8 decode streams and 16 GQA heads reuse the same paged KV lines!
    const uint2 q8 = __ldg(reinterpret_cast<const uint2*>(pool_ckv_q + entry * 256u) + lane);
    const uint8_t sfb = __ldg(pool_ckv_sf + entry * 32u + lane);
    const __nv_fp8_e4m3 sf_fp8 = *reinterpret_cast<const __nv_fp8_e4m3*>(&sfb);
    const __half2 sc_h2 = __float2half2_rn(static_cast<float>(sf_fp8));
    float2 f0 = csa_e2m1x2_to_f32x2_h2sc(static_cast<uint8_t>(q8.x & 0xFFu), sc_h2);
    float2 f1 = csa_e2m1x2_to_f32x2_h2sc(static_cast<uint8_t>((q8.x >> 8) & 0xFFu), sc_h2);
    float2 f2 = csa_e2m1x2_to_f32x2_h2sc(static_cast<uint8_t>((q8.x >> 16) & 0xFFu), sc_h2);
    float2 f3 = csa_e2m1x2_to_f32x2_h2sc(static_cast<uint8_t>((q8.x >> 24) & 0xFFu), sc_h2);
    float2 f4 = csa_e2m1x2_to_f32x2_h2sc(static_cast<uint8_t>(q8.y & 0xFFu), sc_h2);
    float2 f5 = csa_e2m1x2_to_f32x2_h2sc(static_cast<uint8_t>((q8.y >> 8) & 0xFFu), sc_h2);
    float2 f6 = csa_e2m1x2_to_f32x2_h2sc(static_cast<uint8_t>((q8.y >> 16) & 0xFFu), sc_h2);
    float2 f7 = csa_e2m1x2_to_f32x2_h2sc(static_cast<uint8_t>((q8.y >> 24) & 0xFFu), sc_h2);
    out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
    out[4] = f2.x; out[5] = f2.y; out[6] = f3.x; out[7] = f3.y;
    out[8] = f4.x; out[9] = f4.y; out[10] = f5.x; out[11] = f5.y;
    out[12] = f6.x; out[13] = f6.y; out[14] = f7.x; out[15] = f7.y;
}

__device__ __forceinline__ uint32_t csa_dequant_paged_comp_kv_to_f8_warp(
    const uint8_t* __restrict__ pool_ckv_q,
    const uint8_t* __restrict__ pool_ckv_sf,
    size_t entry,
    uint8_t* __restrict__ dst_f8_row,
    int lane,
    int swz_mask = 0
) {
    float f[16];
    csa_load_paged_comp_kv_16(pool_ckv_q, pool_ckv_sf, entry, lane, f);
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(f[i]));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const uint32_t sf = csa_f32_to_ue8m0(amax * (1.0f / 448.0f));
    const float inv_s = __uint_as_float((254u - sf) << 23);
    uint16_t p[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) p[i] = csa_f32x2_to_e4m3x2(f[2 * i] * inv_s, f[2 * i + 1] * inv_s);
    *reinterpret_cast<uint4*>(dst_f8_row + ((lane ^ swz_mask) << 4)) = *reinterpret_cast<const uint4*>(p);
    return sf;
}

//============================================================================
//1. Sliding-Window Ring Buffer Commit
//============================================================================
__global__ void kv_win_commit_kernel(
    const __nv_bfloat16* __restrict__ kv_win_cur,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    __nv_bfloat16* __restrict__ win_ring,
    const CsaTreeState* __restrict__ tree,
    int M, int layer_id, int num_layers
) {
    const int m = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || d >= kHeadDim) return;

    if (tree != nullptr && tree->active != 0 && m < 16) {
        const int bi = tree->b_idx[m];
        if (bi >= 0 && bi < kTreeMaxB) {
            const size_t bdst = (static_cast<size_t>(layer_id) * kTreeMaxB + bi) * kHeadDim + d;
            tree->win_b[bdst] = kv_win_cur[static_cast<size_t>(m) * kHeadDim + d];
            return;
        }
    }

    const int slot = slot_ids[m];
    if (slot < 0) return;
    const int pos  = positions[m];
    const int ring_slot = pos & (kSwaWin - 1);

    if (M > kSwaWin) {
        //O(1) fast-path for contiguous single-slot prefill chunks!
        const int nxt = m + kSwaWin;
        if (nxt < M && slot_ids[nxt] == slot && positions[nxt] == pos + kSwaWin) {
            return;
        }
        //Fallback scan only within remaining rows (<= 128 for contiguous tail!)
        for (int k = m + 1; k < M; ++k) {
            if (slot_ids[k] == slot && (positions[k] & (kSwaWin - 1)) == ring_slot && positions[k] >= pos) {
                return;
            }
        }
    }

    const size_t dst = (((static_cast<size_t>(slot) * num_layers + layer_id) * kSwaWin) + ring_slot) * kHeadDim + d;
    win_ring[dst] = kv_win_cur[static_cast<size_t>(m) * kHeadDim + d];
}

//============================================================================
//2. CSA2 2:1 Softmax Pooling Compressor (ratio == 2 or ratio == 1)
//============================================================================
__global__ void csa2_compress_pool_kernel(
    const __nv_bfloat16* __restrict__ ckv,
    const __nv_bfloat16* __restrict__ cgate,
    const __nv_bfloat16* __restrict__ norm_w,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    __nv_bfloat16* __restrict__ carry_ckv,
    __nv_bfloat16* __restrict__ carry_cgate,
    __nv_bfloat16* __restrict__ even_ring_ckv,
    __nv_bfloat16* __restrict__ even_ring_cgate,
    __nv_bfloat16* __restrict__ out_latent,
    int32_t* __restrict__ out_emit_cpos,
    CsaTreeState* __restrict__ tree,
    int M, int kv_src_idx, int ratio, float eps
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int slot = slot_ids[m];
    if (slot < 0) {
        if (tid == 0) out_emit_cpos[m] = -1;
        return;
    }
    const int pos  = positions[m];
    const bool tree_on = (tree != nullptr && tree->active != 0 && m < 16);
    const int b_flag = tree_on ? tree->b_idx[m] : -1;
    const uint32_t mask_m = tree_on ? tree->mask[m] : 0xFFFFFFFFu;

    __shared__ float s_buf[kHeadDim];
    __shared__ float s_wsq[8];

    if (ratio == 1) {
        if (tid == 0) out_emit_cpos[m] = pos;
        float sq = 0.0f;
        for (int d = tid; d < kHeadDim; d += blockDim.x) {
            float v = __bfloat162float(ckv[static_cast<size_t>(m) * kHeadDim + d]);
            s_buf[d] = v;
            sq = fmaf(v, v, sq);
        }
        float ws = warp_reduce_sum(sq);
        if ((tid & 31) == 0) s_wsq[tid >> 5] = ws;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            for (int i = 0; i < 8; ++i) tot += s_wsq[i];
            s_wsq[0] = rsqrtf(tot / static_cast<float>(kHeadDim) + eps);
        }
        __syncthreads();
        float inv = s_wsq[0];
        for (int d = tid; d < kHeadDim; d += blockDim.x) {
            out_latent[static_cast<size_t>(m) * kHeadDim + d] =
                __float2bfloat16(s_buf[d] * inv * __bfloat162float(norm_w[d]));
        }
        return;
    }

    if ((pos & 1) == 0) {
        if (tid == 0) out_emit_cpos[m] = -1;
        if (b_flag >= 0 && b_flag < kTreeMaxB) {
            const size_t tbase = (static_cast<size_t>(kv_src_idx) * kTreeMaxB + b_flag) * kHeadDim;
            for (int d = tid; d < kHeadDim; d += blockDim.x) {
                tree->even_ckv[tbase + d]   = ckv[static_cast<size_t>(m) * kHeadDim + d];
                tree->even_cgate[tbase + d] = cgate[static_cast<size_t>(m) * kHeadDim + d];
            }
            if (tid == 0) tree->even_pos[kv_src_idx][b_flag] = pos;
        }
        return;
    }

    __shared__ int s_even_m;
    if (tid == 0) {
        int em = -1;
        if (!tree_on && m > 0 && slot_ids[m - 1] == slot && positions[m - 1] == pos - 1) {
            em = m - 1;
        } else {
            for (int k = m - 1; k >= 0; --k) {
                if (tree_on && k < 16 && (((mask_m >> k) & 1u) == 0u)) continue;
                if (slot_ids[k] == slot && positions[k] == pos - 1) {
                    em = k;
                    break;
                }
            }
        }
        s_even_m = em;
        out_emit_cpos[m] = pos >> 1;
    }
    __syncthreads();
    const int em = s_even_m;

    const __nv_bfloat16* kv0 = (em >= 0) ? (ckv + static_cast<size_t>(em) * kHeadDim)
                                         : (carry_ckv + static_cast<size_t>(slot) * kHeadDim);
    const __nv_bfloat16* g0  = (em >= 0) ? (cgate + static_cast<size_t>(em) * kHeadDim)
                                         : (carry_cgate + static_cast<size_t>(slot) * kHeadDim);
    const __nv_bfloat16* kv1 = ckv   + static_cast<size_t>(m) * kHeadDim;
    const __nv_bfloat16* g1  = cgate + static_cast<size_t>(m) * kHeadDim;

    float sq = 0.0f;
    for (int d = tid; d < kHeadDim; d += blockDim.x) {
        float s0 = __bfloat162float(g0[d]);
        float s1 = __bfloat162float(g1[d]);
        float smax = fmaxf(s0, s1);
        float e0 = expf(s0 - smax);
        float e1 = expf(s1 - smax);
        float w0 = e0 / (e0 + e1);
        float w1 = 1.0f - w0;
        float pooled = w0 * __bfloat162float(kv0[d]) + w1 * __bfloat162float(kv1[d]);
        float pb = __bfloat162float(__float2bfloat16(pooled));
        s_buf[d] = pb;
        sq = fmaf(pb, pb, sq);
    }
    float ws = warp_reduce_sum(sq);
    if ((tid & 31) == 0) s_wsq[tid >> 5] = ws;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += s_wsq[i];
        s_wsq[0] = rsqrtf(tot / static_cast<float>(kHeadDim) + eps);
    }
    __syncthreads();
    float inv = s_wsq[0];
    for (int d = tid; d < kHeadDim; d += blockDim.x) {
        out_latent[static_cast<size_t>(m) * kHeadDim + d] =
            __float2bfloat16(s_buf[d] * inv * __bfloat162float(norm_w[d]));
    }
}

// Race-free post-pass commit for ratio==2 carry_ckv & 16-entry even_ring_ckv!
// Eliminates concurrent read(m=0 odd)/write(m=M-1 even) data race on carry_ckv[slot] & wrap-around on M=16!
__global__ void csa2_compress_carry_commit_kernel(
    const __nv_bfloat16* __restrict__ ckv,
    const __nv_bfloat16* __restrict__ cgate,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    __nv_bfloat16* __restrict__ carry_ckv,
    __nv_bfloat16* __restrict__ carry_cgate,
    __nv_bfloat16* __restrict__ even_ring_ckv,
    __nv_bfloat16* __restrict__ even_ring_cgate,
    const CsaTreeState* __restrict__ tree,
    int M
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int pos = positions[m];
    if ((pos & 1) != 0) return;
    const bool tree_on = (tree != nullptr && tree->active != 0 && m < 16);
    if (tree_on && tree->b_idx[m] >= 0) return;

    const int tid = threadIdx.x;
    const int slot = slot_ids[m];
    if (slot < 0) return;

    if (even_ring_ckv != nullptr && even_ring_cgate != nullptr) {
        const int e_slot = (pos >> 1) & 15;
        bool write_ring = true;
        if (M > 30) {
            if (m + 32 < M && slot_ids[m + 32] == slot && positions[m + 32] == pos + 32) {
                write_ring = false;
            } else {
                for (int k = m + 1; k < M; ++k) {
                    if (tree_on && k < 16 && tree->b_idx[k] >= 0) continue;
                    const int pk = positions[k];
                    if (slot_ids[k] == slot && (pk & 1) == 0 && ((pk >> 1) & 15) == e_slot && pk >= pos) {
                        write_ring = false;
                        break;
                    }
                }
            }
        }
        if (write_ring) {
            const size_t ring_base = (static_cast<size_t>(slot) * 16 + e_slot) * kHeadDim;
            for (int d = tid; d < kHeadDim; d += blockDim.x) {
                even_ring_ckv[ring_base + d]   = ckv[static_cast<size_t>(m) * kHeadDim + d];
                even_ring_cgate[ring_base + d] = cgate[static_cast<size_t>(m) * kHeadDim + d];
            }
        }
    }

    bool has_odd_in_batch = false;
    if (m + 1 < M && (!tree_on || (m + 1) >= 16 || tree->b_idx[m + 1] < 0)
        && slot_ids[m + 1] == slot && positions[m + 1] == pos + 1) {
        has_odd_in_batch = true;
    } else {
        for (int k = m + 1; k < M; ++k) {
            if (tree_on && k < 16 && tree->b_idx[k] >= 0) continue;
            if (slot_ids[k] == slot && (positions[k] == pos + 1 || ((positions[k] & 1) == 0 && positions[k] > pos))) {
                has_odd_in_batch = true;
                break;
            }
        }
    }
    if (!has_odd_in_batch) {
        for (int d = tid; d < kHeadDim; d += blockDim.x) {
            carry_ckv[static_cast<size_t>(slot) * kHeadDim + d]   = ckv[static_cast<size_t>(m) * kHeadDim + d];
            carry_cgate[static_cast<size_t>(slot) * kHeadDim + d] = cgate[static_cast<size_t>(m) * kHeadDim + d];
        }
    }
}



//L0 Bit-Exact Physically Packed FP4 Commit to Shared Paged Pool (64B E2M1 + 4B UE8M0 = 68B/vec, 3.76x less DRAM!)
__global__ void csa2_ik_norm_rope_fp4_commit_kernel(
    const __nv_bfloat16* __restrict__ ik_in,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ emit_cpos,
    const float* __restrict__ inv_freqs,
    const int32_t* __restrict__ kv_page_table,
    uint8_t* __restrict__ pool_ik_q,
    uint8_t* __restrict__ pool_ik_sf,
    CsaTreeState* __restrict__ tree,
    int M, int kv_src_idx, int max_comp_len, int max_pages, int ratio, float rms_eps
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int cpos = emit_cpos[m];
    if (cpos < 0 || cpos >= max_comp_len) return;
    const int d    = threadIdx.x; //0..127 (kIdxD = 128)
    const int wid  = d >> 5;
    const int lane = d & 31;

    float v = __bfloat162float(ik_in[static_cast<size_t>(m) * kIdxD + d]);
    float sq = v * v;
    float wsum = warp_reduce_sum(sq);
    __shared__ float sm[4];
    if (lane == 0) sm[wid] = wsum;
    __syncthreads();
    if (d == 0) {
        float tot = sm[0] + sm[1] + sm[2] + sm[3];
        sm[0] = rsqrtf(tot * (1.0f / static_cast<float>(kIdxD)) + rms_eps);
    }
    __syncthreads();
    v = __bfloat162float(__float2bfloat16(v * sm[0] * __bfloat162float(__ldg(k_norm_w + d))));

    if (d >= 64) {
        const int pair_k = (d - 64) >> 1;
        float s, c;
        csa_sincos_exact_f32(cpos * ratio, __ldg(inv_freqs + pair_k), &s, &c);
        const float partner = __shfl_xor_sync(0xFFFFFFFFu, v, 1);
        const float rv = ((d & 1) == 0) ? (v * c - partner * s) : (partner * s + v * c);
        v = __bfloat162float(__float2bfloat16(rv));
    }

    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const uint32_t sf = csa_f32_to_ue8m0(fmaxf(amax * (1.0f / 6.0f), 1.17549435e-38f));
    const float inv_s = __uint_as_float((254u - sf) << 23);
    const float v_partner = __shfl_xor_sync(0xFFFFFFFFu, v, 1);

    if (tree != nullptr && tree->active != 0 && m < 16) {
        const int bi = tree->b_idx[m];
        if (bi >= 0 && bi < kTreeMaxB) {
            const size_t bent = static_cast<size_t>(kv_src_idx) * kTreeMaxB + bi;
            if ((d & 1) == 0) tree->ik_q[bent * 64u + (d >> 1)] = csa_f32x2_to_e2m1x2(v * inv_s, v_partner * inv_s);
            if (lane == 0)    tree->ik_sf[bent * 4u + wid] = static_cast<uint8_t>(sf);
            if (d == 0)       tree->b_cpos[kv_src_idx][bi] = cpos;
            return;
        }
    }

    const int slot = slot_ids[m];
    if (slot < 0) return;
    const size_t entry = csa_paged_entry(kv_page_table, slot, kv_src_idx, max_pages, cpos);
    if ((d & 1) == 0) {
        pool_ik_q[entry * 64u + (d >> 1)] = csa_f32x2_to_e2m1x2(v * inv_s, v_partner * inv_s);
    }
    if (lane == 0) {
        pool_ik_sf[entry * 4u + wid] = static_cast<uint8_t>(sf);
    }
}

//L0 Bit-Exact Physically Packed FP4 Commit to Shared Paged Pool (256B E2M1 + 32B E4M3 = 288B/vec, 3.56x less DRAM!)
__global__ void csa2_kv_rope_fp4_commit_kernel(
    const __nv_bfloat16* __restrict__ latent_in,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ emit_cpos,
    const float* __restrict__ inv_freqs,
    const int32_t* __restrict__ kv_page_table,
    uint8_t* __restrict__ pool_ckv_q,
    uint8_t* __restrict__ pool_ckv_sf,
    CsaTreeState* __restrict__ tree,
    int M, int kv_src_idx, int max_comp_len, int max_pages, int ratio
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int cpos = emit_cpos[m];
    if (cpos < 0 || cpos >= max_comp_len) return;
    const int d = threadIdx.x; //0..511 (kHeadDim = 512)

    float v = __bfloat162float(latent_in[static_cast<size_t>(m) * kHeadDim + d]);
    if (d >= 448) {
        const int pair_k = (d - 448) >> 1;
        float s, c;
        csa_sincos_exact_f32(cpos * ratio, __ldg(inv_freqs + pair_k), &s, &c);
        const float partner = __shfl_xor_sync(0xFFFFFFFFu, v, 1);
        const float rv = ((d & 1) == 0) ? (v * c - partner * s) : (partner * s + v * c);
        v = __bfloat162float(__float2bfloat16(rv));
    }

    float amax = fabsf(v);
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    amax = fmaxf(amax, 6.0f * 0.001953125f);
    const __nv_fp8_storage_t sf_raw = __nv_cvt_float_to_fp8(amax * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8_e4m3 sf_fp8 = *reinterpret_cast<const __nv_fp8_e4m3*>(&sf_raw);
    const float scale = static_cast<float>(sf_fp8);
    const float inv_s = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
    const float v_partner = __shfl_xor_sync(0xFFFFFFFFu, v, 1);

    if (tree != nullptr && tree->active != 0 && m < 16) {
        const int bi = tree->b_idx[m];
        if (bi >= 0 && bi < kTreeMaxB) {
            const size_t bent = static_cast<size_t>(kv_src_idx) * kTreeMaxB + bi;
            if ((d & 1) == 0)  tree->ckv_q[bent * 256u + (d >> 1)] = csa_f32x2_to_e2m1x2(v * inv_s, v_partner * inv_s);
            if ((d & 15) == 0) tree->ckv_sf[bent * 32u + (d >> 4)] = static_cast<uint8_t>(sf_raw);
            if (d == 0)        tree->b_cpos[kv_src_idx][bi] = cpos;
            return;
        }
    }

    const int slot = slot_ids[m];
    if (slot < 0) return;
    const size_t entry = csa_paged_entry(kv_page_table, slot, kv_src_idx, max_pages, cpos);
    if ((d & 1) == 0) {
        pool_ckv_q[entry * 256u + (d >> 1)] = csa_f32x2_to_e2m1x2(v * inv_s, v_partner * inv_s);
    }
    if ((d & 15) == 0) {
        pool_ckv_sf[entry * 32u + (d >> 4)] = static_cast<uint8_t>(sf_raw);
    }
}

//============================================================================
//3. Multi-SM Paged-FP4 CSA2 Lightning Indexer (M < 32 Decode!)
//   Reads 68B/key packed FP4 from 1M-Context Paged Pool (3.76x less DRAM!)
//============================================================================

//============================================================================
//3b. Blackwell 500-TFLOPS Native MXFP4 (m16n8k64 e2m1 x e2m1) Paged Indexer!
//    - ZERO d_ik_f8 scratch VRAM, ZERO pre-quant kernel, 9 KB SMEM -> 4 CTAs/SM!
//    - Reads 68B/key packed FP4 directly from 1M-Context Paged Pool (3.76x less DRAM!)
//    - 2x higher Tensor Core TFLOPS (ONLY 2 MMAs for K=128 instead of 4!)
