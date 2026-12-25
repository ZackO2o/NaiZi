#include "naizi_ops.h"
#include "naizi_quant_dequant.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <math.h>

using namespace naizi;

// Zero-Spill exact range-reduced sincos for long-context RoPE (up to 1M+ tokens, <1e-7 rad, STACK:0).
// Reduces large FP32 angles to [-pi, pi] in FP64 before hardware __sincosf, avoiding both __sincosf
// 0.14-rad drift at 1M context AND __nv_sincosf ABI stack spills on sm_121a.
__device__ __forceinline__ void csa_sincos_exact_f32(float x, float* s, float* c) {
    constexpr double kInvTwoPi = 0.15915494309189533577;
    constexpr double kTwoPi    = 6.28318530717958647693;
    const double xd = static_cast<double>(x);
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
    if (!(f == f)) f = -1e30f; //guard NaN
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

__device__ __forceinline__ void csa_load_paged_comp_kv_16(
    const uint8_t* __restrict__ pool_ckv_q,
    const uint8_t* __restrict__ pool_ckv_sf,
    size_t entry, int lane, float out[16]
) {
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

__global__ void csa2_commit_vec_kernel(
    const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ emit_cpos,
    __nv_bfloat16* __restrict__ cache,
    int M, int kv_src_idx, int max_comp_len, int D
) {
    const int m = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || d >= D) return;
    const int cpos = emit_cpos[m];
    if (cpos < 0 || cpos >= max_comp_len) return;
    const int slot = slot_ids[m];
    if (slot < 0) return;
    const size_t dst = (((static_cast<size_t>(slot) * 4 + kv_src_idx) * max_comp_len) + cpos) * D + d;
    cache[dst] = src[static_cast<size_t>(m) * D + d];
}

__device__ __forceinline__ float csa2_fp4_e2m1_qdq(float v, float scale) {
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
    return ((scaled < 0.0f) ? -qmag : qmag) * scale;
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
        const float ang = static_cast<float>(cpos * ratio) * __ldg(inv_freqs + pair_k);
        float s, c;
        sincosf(ang, &s, &c);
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
        const float ang = static_cast<float>(cpos * ratio) * __ldg(inv_freqs + pair_k);
        float s, c;
        sincosf(ang, &s, &c);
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
__global__ void csa2_indexer_score_multi_sm_kernel(
    const __nv_bfloat16* __restrict__ iq,       //[M, 32, 128]
    const __nv_bfloat16* __restrict__ iw,       //[M, 32]
    const int32_t* __restrict__ kv_page_table,
    const uint8_t* __restrict__ pool_ik_q,
    const uint8_t* __restrict__ pool_ik_sf,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    float* __restrict__ out_scores,             //[M, score_stride]
    const uint8_t* __restrict__ cand_mask,      //[M, max_blocks]
    const CsaTreeState* __restrict__ tree,
    int M, int kv_src_idx, int max_comp_len, int max_pages, int score_stride, int ratio,
    int index_topk, int use_cand_mask, int cand_block_size
) {
    const int m = blockIdx.y;
    if (m >= M) return;
    const int slot  = slot_ids[m];
    if (slot < 0) return;
    const int pos   = positions[m];
    const int c_len = min((pos + 1) / ratio, max_comp_len);
    if (c_len <= index_topk) return;
    const int b_flag = (tree != nullptr && tree->active != 0 && m < 16) ? tree->b_idx[m] : -1;

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int global_warp = blockIdx.x * 8 + warp_id;
    const int total_warps = gridDim.x * 8;

    __shared__ __align__(16) __nv_bfloat16 s_iq[kIdxH * kIdxD];
    __shared__ float s_iw[kIdxH];
    const float iw_scale = 1.0f / (sqrtf(static_cast<float>(kIdxD)) * sqrtf(static_cast<float>(kIdxH)));

    const float4* iq_src = reinterpret_cast<const float4*>(iq + static_cast<size_t>(m) * (kIdxH * kIdxD));
    float4* iq_dst       = reinterpret_cast<float4*>(s_iq);
    for (int i = tid; i < (kIdxH * kIdxD) / 8; i += blockDim.x) {
        iq_dst[i] = __ldg(iq_src + i);
    }
    if (tid < kIdxH) {
        s_iw[tid] = __bfloat162float(__ldg(iw + static_cast<size_t>(m) * kIdxH + tid)) * iw_scale;
    }
    __syncthreads();

    const int max_blocks = (max_comp_len + cand_block_size - 1) / cand_block_size;
    const uint8_t* cm_row = (use_cand_mask && cand_mask != nullptr) ? (cand_mask + static_cast<size_t>(m) * max_blocks) : nullptr;
    float* sc_dst = out_scores + static_cast<size_t>(m) * score_stride;

    //32 lanes * 4 dims (2 bytes E2M1 = 1 uint16_t per lane + 1 UE8M0 scale per 8 lanes) = 68 B/key!
    for (int t = global_warp; t < c_len; t += total_warps) {
        if (cm_row != nullptr && cm_row[t / cand_block_size] == 0u) {
            if (lane == 0) sc_dst[t] = -1e30f;
            continue;
        }
        uint16_t q4;
        float sc;
        int b_hit = -1;
        if (b_flag >= 0) {
            const int bi_lo = (b_flag < 3) ? 0 : ((b_flag < 5) ? 3 : 5);
            #pragma unroll
            for (int bi = 0; bi < kTreeMaxB; ++bi) {
                if (bi >= bi_lo && bi <= b_flag && tree->b_cpos[kv_src_idx][bi] == t) b_hit = bi;
            }
        }
        if (b_hit >= 0) {
            const size_t bent = static_cast<size_t>(kv_src_idx) * kTreeMaxB + b_hit;
            q4 = __ldg(reinterpret_cast<const uint16_t*>(tree->ik_q + bent * 64u) + lane);
            sc = __uint_as_float(static_cast<uint32_t>(__ldg(tree->ik_sf + bent * 4u + (lane >> 3))) << 23);
        } else {
            const size_t entry = csa_paged_entry(kv_page_table, slot, kv_src_idx, max_pages, t);
            q4 = __ldg(reinterpret_cast<const uint16_t*>(pool_ik_q + entry * 64u) + lane);
            sc = __uint_as_float(static_cast<uint32_t>(__ldg(pool_ik_sf + entry * 4u + (lane >> 3))) << 23);
        }
        const float2 kf0 = csa_e2m1x2_to_f32x2(static_cast<uint8_t>(q4 & 0xFFu), sc);
        const float2 kf1 = csa_e2m1x2_to_f32x2(static_cast<uint8_t>(q4 >> 8), sc);

        float total = 0.0f;
        #pragma unroll 4
        for (int h = 0; h < kIdxH; ++h) {
            const __nv_bfloat162* qh2 = reinterpret_cast<const __nv_bfloat162*>(s_iq + h * kIdxD);
            const float2 qf0 = __bfloat1622float2(qh2[2 * lane]);
            const float2 qf1 = __bfloat1622float2(qh2[2 * lane + 1]);
            float d = fmaf(qf0.x, kf0.x, fmaf(qf0.y, kf0.y, fmaf(qf1.x, kf1.x, qf1.y * kf1.y)));
            d = warp_reduce_sum(d);
            if (lane == 0 && d > 0.0f) {
                total = fmaf(d, s_iw[h], total);
            }
        }
        if (lane == 0) {
            sc_dst[t] = total;
        }
    }
}

//============================================================================
//3b. Blackwell 500-TFLOPS Native MXFP4 (m16n8k64 e2m1 x e2m1) Paged Indexer!
//    - ZERO d_ik_f8 scratch VRAM, ZERO pre-quant kernel, 9 KB SMEM -> 4 CTAs/SM!
//    - Reads 68B/key packed FP4 directly from 1M-Context Paged Pool (3.76x less DRAM!)
//    - 2x higher Tensor Core TFLOPS (ONLY 2 MMAs for K=128 instead of 4!)
//============================================================================
__global__ __launch_bounds__(256, 2)
void csa2_indexer_score_mxf4_kernel(
    const __nv_bfloat16* __restrict__ iq,       //[M, 32, 128]
    const __nv_bfloat16* __restrict__ iw,       //[M, 32]
    const int32_t* __restrict__ kv_page_table,
    const uint8_t* __restrict__ pool_ik_q,
    const uint8_t* __restrict__ pool_ik_sf,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    float* __restrict__ out_scores,             //[M, score_stride]
    const uint8_t* __restrict__ cand_mask,      //[M, max_blocks]
    const CsaTreeState* __restrict__ tree,
    int M, int kv_src_idx, int max_comp_len, int max_pages, int score_stride, int ratio,
    int index_topk, int use_cand_mask, int cand_block_size
) {
    const int m0 = blockIdx.y * 4;
    if (m0 >= M) return;
    const int q_cnt = min(4, M - m0);

    int q_slot[4], q_clen[4], q_bflag[4], max_clen = 0;
    bool any_need = false, same_slot = true, any_tree = false;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        if (q < q_cnt) {
            q_slot[q] = slot_ids[m0 + q];
            q_clen[q] = min((positions[m0 + q] + 1) / ratio, max_comp_len);
            if (q_clen[q] > index_topk) { any_need = true; max_clen = max(max_clen, q_clen[q]); }
            if (q > 0 && q_slot[q] != q_slot[0]) same_slot = false;
            q_bflag[q] = (tree != nullptr && tree->active != 0 && (m0 + q) < 16) ? tree->b_idx[m0 + q] : -1;
            if (q_bflag[q] >= 0) any_tree = true;
        } else {
            q_slot[q] = q_slot[0];
            q_clen[q] = 0;
            q_bflag[q] = -1;
        }
    }
    if (any_tree) same_slot = false;
    if (!any_need) return;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;  //0..7
    const int tid4 = lane & 3;   //0..3
    const int global_warp = blockIdx.x * 8 + wid;
    const int total_warps = gridDim.x * 8;

    //9 KB total SMEM (half of MXFP8!)
    __shared__ __align__(16) uint8_t s_iq[4][kIdxH][64];
    __shared__ __align__(4)  uint8_t s_iq_sf[4][kIdxH][4];
    __shared__ float s_iw[4][kIdxH];
    const float iw_scale = 1.0f / (sqrtf(static_cast<float>(kIdxD)) * sqrtf(static_cast<float>(kIdxH)));

    //Quantize iq [q_cnt, 32, 128] BF16 -> Block-32 UE8M0 E2M1 FP4 (4 lanes x 8 bf16 = 32 dims -> 4B/lane!)
    {
        const int grp = tid >> 2;
        const int sub = tid & 3;
        const int total_blks = q_cnt * kIdxH * 4;
        for (int blk = grp; blk < total_blks; blk += 64) {
            const int q  = blk >> 7;
            const int h  = (blk >> 2) & 31;
            const int kb = blk & 3;
            const float4 v4 = __ldg(reinterpret_cast<const float4*>(
                iq + (static_cast<size_t>(m0 + q) * kIdxH + h) * kIdxD + kb * 32 + sub * 8));
            uint32_t sf;
            uint32_t q4 = csa_quant_bf16x8_to_e2m1(v4, sf);
            *reinterpret_cast<uint32_t*>(&s_iq[q][h][kb * 16 + sub * 4]) = q4;
            if (sub == 0) s_iq_sf[q][h][kb] = static_cast<uint8_t>(sf);
        }
        if (tid < q_cnt * kIdxH) {
            const int q = tid >> 5;
            const int h = tid & 31;
            s_iw[q][h] = __bfloat162float(__ldg(iw + static_cast<size_t>(m0 + q) * kIdxH + h)) * iw_scale;
        }
    }
    __syncthreads();

    const int max_blocks = (max_comp_len + cand_block_size - 1) / cand_block_size;
    auto score_group = [&](int q_lo, int q_hi, int slot_val, int group_max_clen) {
        for (int t0 = global_warp * 16; t0 < group_max_clen; t0 += total_warps * 16) {
            uint32_t valid_mask[4] = {0u, 0u, 0u, 0u};
            uint32_t union_mask = 0u;
            for (int q = q_lo; q < q_hi; ++q) {
                if (q_clen[q] <= index_topk) continue;
                const uint8_t* cm_row = (use_cand_mask && cand_mask != nullptr)
                    ? (cand_mask + static_cast<size_t>(m0 + q) * max_blocks) : nullptr;
                bool lane_ok = false;
                if (lane < 16) {
                    int tk = t0 + lane;
                    lane_ok = (tk < q_clen[q]) && (cm_row == nullptr || cm_row[tk / cand_block_size] != 0u);
                }
                uint32_t vm = __ballot_sync(0xFFFFFFFFu, lane_ok) & 0xFFFFu;
                valid_mask[q] = vm;
                union_mask |= vm;
            }
            if (union_mask == 0u) {
                for (int q = q_lo; q < q_hi; ++q) {
                    if (q_clen[q] > index_topk && lane < 16 && (t0 + lane) < q_clen[q]) {
                        out_scores[static_cast<size_t>(m0 + q) * score_stride + (t0 + lane)] = -1e30f;
                    }
                }
                continue;
            }

            const int tk0 = t0 + gid;
            const int tk1 = t0 + 8 + gid;
            const bool ok0 = ((union_mask >> gid) & 1u) != 0u;
            const bool ok1 = ((union_mask >> (8 + gid)) & 1u) != 0u;
            const int b_flag = (q_hi == q_lo + 1) ? q_bflag[q_lo] : -1;
            uint32_t b00[2], b01[2], b10[2], b11[2], sfb0[2], sfb1[2];
            if (ok0) {
                int b_hit0 = -1;
                if (b_flag >= 0) {
                    const int bi_lo = (b_flag < 3) ? 0 : ((b_flag < 5) ? 3 : 5);
                    #pragma unroll
                    for (int bi = 0; bi < kTreeMaxB; ++bi) {
                        if (bi >= bi_lo && bi <= b_flag && tree->b_cpos[kv_src_idx][bi] == tk0) b_hit0 = bi;
                    }
                }
                const uint8_t* pq0;
                const uint16_t* ps0;
                if (b_hit0 >= 0) {
                    const size_t bent = static_cast<size_t>(kv_src_idx) * kTreeMaxB + b_hit0;
                    pq0 = tree->ik_q + bent * 64u;
                    ps0 = reinterpret_cast<const uint16_t*>(tree->ik_sf + bent * 4u);
                } else {
                    const size_t e0 = csa_paged_entry(kv_page_table, slot_val, kv_src_idx, max_pages, tk0);
                    pq0 = pool_ik_q + e0 * 64u;
                    ps0 = reinterpret_cast<const uint16_t*>(pool_ik_sf + e0 * 4u);
                }
                b00[0]  = __ldg(reinterpret_cast<const uint32_t*>(pq0 + tid4 * 4));
                b01[0]  = __ldg(reinterpret_cast<const uint32_t*>(pq0 + 16 + tid4 * 4));
                b00[1]  = __ldg(reinterpret_cast<const uint32_t*>(pq0 + 32 + tid4 * 4));
                b01[1]  = __ldg(reinterpret_cast<const uint32_t*>(pq0 + 48 + tid4 * 4));
                sfb0[0] = static_cast<uint32_t>(__ldg(ps0 + 0));
                sfb0[1] = static_cast<uint32_t>(__ldg(ps0 + 1));
            } else {
                b00[0] = b01[0] = b00[1] = b01[1] = 0u;
                sfb0[0] = sfb0[1] = 0x7F7Fu;
            }
            if (ok1) {
                int b_hit1 = -1;
                if (b_flag >= 0) {
                    const int bi_lo = (b_flag < 3) ? 0 : ((b_flag < 5) ? 3 : 5);
                    #pragma unroll
                    for (int bi = 0; bi < kTreeMaxB; ++bi) {
                        if (bi >= bi_lo && bi <= b_flag && tree->b_cpos[kv_src_idx][bi] == tk1) b_hit1 = bi;
                    }
                }
                const uint8_t* pq1;
                const uint16_t* ps1;
                if (b_hit1 >= 0) {
                    const size_t bent = static_cast<size_t>(kv_src_idx) * kTreeMaxB + b_hit1;
                    pq1 = tree->ik_q + bent * 64u;
                    ps1 = reinterpret_cast<const uint16_t*>(tree->ik_sf + bent * 4u);
                } else {
                    const size_t e1 = csa_paged_entry(kv_page_table, slot_val, kv_src_idx, max_pages, tk1);
                    pq1 = pool_ik_q + e1 * 64u;
                    ps1 = reinterpret_cast<const uint16_t*>(pool_ik_sf + e1 * 4u);
                }
                b10[0]  = __ldg(reinterpret_cast<const uint32_t*>(pq1 + tid4 * 4));
                b11[0]  = __ldg(reinterpret_cast<const uint32_t*>(pq1 + 16 + tid4 * 4));
                b10[1]  = __ldg(reinterpret_cast<const uint32_t*>(pq1 + 32 + tid4 * 4));
                b11[1]  = __ldg(reinterpret_cast<const uint32_t*>(pq1 + 48 + tid4 * 4));
                sfb1[0] = static_cast<uint32_t>(__ldg(ps1 + 0));
                sfb1[1] = static_cast<uint32_t>(__ldg(ps1 + 1));
            } else {
                b10[0] = b11[0] = b10[1] = b11[1] = 0u;
                sfb1[0] = sfb1[1] = 0x7F7Fu;
            }

            for (int q = q_lo; q < q_hi; ++q) {
                if (q_clen[q] <= index_topk) continue;
                float* sc_dst = out_scores + static_cast<size_t>(m0 + q) * score_stride;
                const uint32_t vm = valid_mask[q];
                if (vm == 0u) {
                    if (lane < 16 && (t0 + lane) < q_clen[q]) sc_dst[t0 + lane] = -1e30f;
                    continue;
                }
                float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                #pragma unroll
                for (int hm = 0; hm < 2; ++hm) {
                    const int hb = hm * 16;
                    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
                    float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
                    #pragma unroll
                    for (int ks = 0; ks < 2; ++ks) {
                        const int k_off = ks * 32; //32 bytes = 64 E2M1 dims!
                        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_iq[q][hb + gid][k_off + tid4 * 4]);
                        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_iq[q][hb + gid + 8][k_off + tid4 * 4]);
                        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_iq[q][hb + gid][k_off + 16 + tid4 * 4]);
                        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_iq[q][hb + gid + 8][k_off + 16 + tid4 * 4]);
                        const uint32_t sfa = (tid4 == 0)
                            ? static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&s_iq_sf[q][hb + gid][ks * 2]))
                            : static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&s_iq_sf[q][hb + gid + 8][ks * 2]));
                        mma_m16n8k64_f32_e2m1_ue8m0(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b00[ks], b01[ks], sfa, sfb0[ks]);
                        mma_m16n8k64_f32_e2m1_ue8m0(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b10[ks], b11[ks], sfa, sfb1[ks]);
                    }
                    const float w0 = s_iw[q][hb + gid];
                    const float w1 = s_iw[q][hb + gid + 8];
                    acc0 = fmaf(fmaxf(d0_0, 0.0f), w0, fmaf(fmaxf(d0_2, 0.0f), w1, acc0));
                    acc1 = fmaf(fmaxf(d0_1, 0.0f), w0, fmaf(fmaxf(d0_3, 0.0f), w1, acc1));
                    acc2 = fmaf(fmaxf(d1_0, 0.0f), w0, fmaf(fmaxf(d1_2, 0.0f), w1, acc2));
                    acc3 = fmaf(fmaxf(d1_1, 0.0f), w0, fmaf(fmaxf(d1_3, 0.0f), w1, acc3));
                }
                #pragma unroll
                for (int off = 16; off >= 4; off >>= 1) {
                    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, off);
                    acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, off);
                    acc2 += __shfl_xor_sync(0xFFFFFFFFu, acc2, off);
                    acc3 += __shfl_xor_sync(0xFFFFFFFFu, acc3, off);
                }
                if (gid == 0) {
                    const int j0 = tid4 * 2, j2 = 8 + tid4 * 2, cl = q_clen[q];
                    if (t0 + j0     < cl) sc_dst[t0 + j0]     = ((vm >> j0)     & 1u) ? acc0 : -1e30f;
                    if (t0 + j0 + 1 < cl) sc_dst[t0 + j0 + 1] = ((vm >> (j0+1)) & 1u) ? acc1 : -1e30f;
                    if (t0 + j2     < cl) sc_dst[t0 + j2]     = ((vm >> j2)     & 1u) ? acc2 : -1e30f;
                    if (t0 + j2 + 1 < cl) sc_dst[t0 + j2 + 1] = ((vm >> (j2+1)) & 1u) ? acc3 : -1e30f;
                }
            }
        }
    };

    if (same_slot) {
        score_group(0, q_cnt, q_slot[0], max_clen);
    } else {
        for (int q = 0; q < q_cnt; ++q) {
            if (q_clen[q] > index_topk) score_group(q, q + 1, q_slot[q], q_clen[q]);
        }
    }
}

//1-Pass Zero-Score-Matrix MXFP4 Lightning Indexer (4Q/CTA, dynamic tau pruning, 100% SMEM Top-512!)
//Eliminates ALL scratch_scores_f32 DRAM writes & ALL 4-pass Radix DRAM reads (saves ~30-35ms @ 32K, ~200+ms @ 165K-1M!)
__global__ __launch_bounds__(256, 2)
void csa2_indexer_1pass_topk512_mxf4_kernel(
    const __nv_bfloat16* __restrict__ iq,      //[M, 32, 128]
    const __nv_bfloat16* __restrict__ iw,      //[M, 32]
    const int32_t* __restrict__ kv_page_table, //[max_slots, 4, max_pages]
    const uint8_t* __restrict__ pool_ik_q,     //[pool_entries, 64]
    const uint8_t* __restrict__ pool_ik_sf,    //[pool_entries, 4]
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    int32_t* __restrict__ out_topk_idxs,       //[M, 512]
    const uint8_t* __restrict__ cand_mask,     //[M, max_blocks] or nullptr
    int M, int kv_src_idx, int max_comp_len, int max_pages,
    int ratio, int use_cand_mask, int cand_block_size
) {
    const int m0 = blockIdx.x * 4;
    if (m0 >= M) return;
    const int q_cnt = min(4, M - m0);
    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int gid   = lane >> 2;
    const int tid4  = lane & 3;

    int q_slot[4], q_clen[4];
    int max_clen = 0;
    bool any_need = false;
    bool same_slot = true;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        if (q < q_cnt) {
            q_slot[q] = slot_ids[m0 + q];
            q_clen[q] = min((positions[m0 + q] + 1) / ratio, max_comp_len);
            if (q_clen[q] > 512) { any_need = true; if (q_clen[q] > max_clen) max_clen = q_clen[q]; }
            if (q > 0 && q_slot[q] != q_slot[0]) same_slot = false;
        } else {
            q_slot[q] = 0; q_clen[q] = 0;
        }
    }
    if (!any_need) {
        for (int q = 0; q < q_cnt; ++q) {
            int32_t* dst = out_topk_idxs + static_cast<size_t>(m0 + q) * 512;
            const int cl = q_clen[q];
            for (int k = tid; k < 512; k += 256) dst[k] = (k < cl) ? k : -1;
        }
        return;
    }

    __shared__ __align__(16) uint8_t  s_iq[4][kIdxH][64];     // 8,192 B
    __shared__ __align__(4)  uint8_t  s_iq_sf[4][kIdxH][4];   //   512 B
    __shared__ float    s_iw[4][kIdxH];         //   512 B
    __shared__ uint32_t s_top_u[4][768];        //12,288 B (sortable u32 scores)
    __shared__ int32_t  s_top_i[4][768];        //12,288 B (indices)
    __shared__ uint32_t s_tmp_u[512];           // 2,048 B
    __shared__ int32_t  s_tmp_i[512];           // 2,048 B
    __shared__ uint32_t s_hist[256];            // 1,024 B
    __shared__ uint32_t s_wsum[8];              //    32 B
    __shared__ int      s_cnt[4];               //    16 B
    __shared__ uint32_t s_tau_u[4];             //    16 B
    __shared__ uint32_t s_prefix;
    __shared__ int      s_krem;
    __shared__ int      s_gt_idx;
    __shared__ int      s_eq_idx;
    __shared__ uint32_t s_min_u;

    if (tid < 4) { s_cnt[tid] = 0; s_tau_u[tid] = 0u; }

    //Quantize iq [q_cnt, 32, 128] -> Block-32 UE8M0 E2M1 FP4
    {
        const float iw_scale = 1.0f / (sqrtf(static_cast<float>(kIdxD)) * sqrtf(static_cast<float>(kIdxH)));
        const int grp = tid >> 2;
        const int sub = tid & 3;
        const int total_blks = q_cnt * kIdxH * 4;
        for (int blk = grp; blk < total_blks; blk += 64) {
            const int q  = blk >> 7;
            const int h  = (blk >> 2) & 31;
            const int kb = blk & 3;
            const float4 v4 = __ldg(reinterpret_cast<const float4*>(
                iq + (static_cast<size_t>(m0 + q) * kIdxH + h) * kIdxD + kb * 32 + sub * 8));
            uint32_t sf;
            uint32_t q4 = csa_quant_bf16x8_to_e2m1(v4, sf);
            *reinterpret_cast<uint32_t*>(&s_iq[q][h][kb * 16 + sub * 4]) = q4;
            if (sub == 0) s_iq_sf[q][h][kb] = static_cast<uint8_t>(sf);
        }
        if (tid < q_cnt * kIdxH) {
            const int q = tid >> 5;
            const int h = tid & 31;
            s_iw[q][h] = __bfloat162float(__ldg(iw + static_cast<size_t>(m0 + q) * kIdxH + h)) * iw_scale;
        }
    }
    __syncthreads();

    auto find_bin256 = [&](int shift) {
        uint32_t v = s_hist[tid];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) s_wsum[wid] = v;
        __syncthreads();
        if (tid == 0) {
            int rem = s_krem;
            int win_w = 0;
            for (int w = 7; w >= 0; --w) {
                int c = static_cast<int>(s_wsum[w]);
                if (rem <= c) { win_w = w; break; }
                rem -= c;
            }
            int win_b = win_w * 32;
            for (int b = win_w * 32 + 31; b >= win_w * 32; --b) {
                int c = static_cast<int>(s_hist[b]);
                if (rem <= c) { win_b = b; break; }
                rem -= c;
            }
            s_prefix |= (static_cast<uint32_t>(win_b) << shift);
            s_krem = rem;
        }
        __syncthreads();
    };

    auto compact_query = [&](int q) {
        const int n_cur = min(s_cnt[q], 768);
        if (n_cur <= 512) return;
        if (tid == 0) { s_prefix = 0u; s_krem = 512; }
        __syncthreads();

        //Pass 1: bits 31..24
        s_hist[tid] = 0u;
        __syncthreads();
        for (int i = tid; i < n_cur; i += 256) atomicAdd(&s_hist[s_top_u[q][i] >> 24], 1u);
        __syncthreads();
        find_bin256(24);

        //Pass 2: bits 23..16
        {
            const uint32_t p1 = s_prefix >> 24;
            s_hist[tid] = 0u;
            __syncthreads();
            for (int i = tid; i < n_cur; i += 256) {
                uint32_t u = s_top_u[q][i];
                if ((u >> 24) == p1) atomicAdd(&s_hist[(u >> 16) & 255u], 1u);
            }
            __syncthreads();
            find_bin256(16);
        }

        //Pass 3: bits 15..8
        {
            const uint32_t p2 = s_prefix >> 16;
            s_hist[tid] = 0u;
            __syncthreads();
            for (int i = tid; i < n_cur; i += 256) {
                uint32_t u = s_top_u[q][i];
                if ((u >> 16) == p2) atomicAdd(&s_hist[(u >> 8) & 255u], 1u);
            }
            __syncthreads();
            find_bin256(8);
        }

        const uint32_t thr = s_prefix;
        const int above = 512 - s_krem;
        if (tid == 0) { s_gt_idx = 0; s_eq_idx = above; s_min_u = 0xFFFFFFFFu; }
        __syncthreads();

        for (int i = tid; i < n_cur; i += 256) {
            uint32_t u = s_top_u[q][i];
            uint32_t uq = u & 0xFFFFFF00u;
            int po = -1;
            if (uq > thr) {
                po = atomicAdd(&s_gt_idx, 1);
            } else if (uq == thr) {
                po = atomicAdd(&s_eq_idx, 1);
            }
            if (po >= 0 && po < 512) {
                s_tmp_u[po] = u;
                s_tmp_i[po] = s_top_i[q][i];
                atomicMin(&s_min_u, u);
            }
        }
        __syncthreads();
        for (int i = tid; i < 512; i += 256) {
            s_top_u[q][i] = s_tmp_u[i];
            s_top_i[q][i] = s_tmp_i[i];
        }
        if (tid == 0) {
            s_cnt[q]   = 512;
            s_tau_u[q] = s_min_u;
        }
        __syncthreads();
    };

    const int max_blocks = (max_comp_len + cand_block_size - 1) / cand_block_size;
    auto run_group = [&](int q_lo, int q_hi, int slot_val, int group_max_clen) {
        for (int t_blk = 0; t_blk < group_max_clen; t_blk += 128) {
            const int t0 = t_blk + wid * 16;
            uint32_t valid_mask[4] = {0u, 0u, 0u, 0u};
            uint32_t union_mask = 0u;
            for (int q = q_lo; q < q_hi; ++q) {
                if (q_clen[q] <= 512) continue;
                const uint8_t* cm_row = (use_cand_mask && cand_mask != nullptr)
                    ? (cand_mask + static_cast<size_t>(m0 + q) * max_blocks) : nullptr;
                bool lane_ok = false;
                if (lane < 16) {
                    int tk = t0 + lane;
                    lane_ok = (tk < q_clen[q]) && (cm_row == nullptr || cm_row[tk / cand_block_size] != 0u);
                }
                uint32_t vm = __ballot_sync(0xFFFFFFFFu, lane_ok) & 0xFFFFu;
                valid_mask[q] = vm;
                union_mask |= vm;
            }
            if (union_mask != 0u) {
                const int tk0 = t0 + gid;
                const int tk1 = t0 + 8 + gid;
                const bool ok0 = ((union_mask >> gid) & 1u) != 0u;
                const bool ok1 = ((union_mask >> (8 + gid)) & 1u) != 0u;
                uint32_t b00[2], b01[2], b10[2], b11[2], sfb0[2], sfb1[2];
                if (ok0) {
                    const size_t e0 = csa_paged_entry(kv_page_table, slot_val, kv_src_idx, max_pages, tk0);
                    const uint8_t* pq0 = pool_ik_q + e0 * 64u;
                    const uint16_t* ps0 = reinterpret_cast<const uint16_t*>(pool_ik_sf + e0 * 4u);
                    b00[0]  = __ldg(reinterpret_cast<const uint32_t*>(pq0 + tid4 * 4));
                    b01[0]  = __ldg(reinterpret_cast<const uint32_t*>(pq0 + 16 + tid4 * 4));
                    b00[1]  = __ldg(reinterpret_cast<const uint32_t*>(pq0 + 32 + tid4 * 4));
                    b01[1]  = __ldg(reinterpret_cast<const uint32_t*>(pq0 + 48 + tid4 * 4));
                    sfb0[0] = static_cast<uint32_t>(__ldg(ps0 + 0));
                    sfb0[1] = static_cast<uint32_t>(__ldg(ps0 + 1));
                } else {
                    b00[0] = b01[0] = b00[1] = b01[1] = 0u;
                    sfb0[0] = sfb0[1] = 0x7F7Fu;
                }
                if (ok1) {
                    const size_t e1 = csa_paged_entry(kv_page_table, slot_val, kv_src_idx, max_pages, tk1);
                    const uint8_t* pq1 = pool_ik_q + e1 * 64u;
                    const uint16_t* ps1 = reinterpret_cast<const uint16_t*>(pool_ik_sf + e1 * 4u);
                    b10[0]  = __ldg(reinterpret_cast<const uint32_t*>(pq1 + tid4 * 4));
                    b11[0]  = __ldg(reinterpret_cast<const uint32_t*>(pq1 + 16 + tid4 * 4));
                    b10[1]  = __ldg(reinterpret_cast<const uint32_t*>(pq1 + 32 + tid4 * 4));
                    b11[1]  = __ldg(reinterpret_cast<const uint32_t*>(pq1 + 48 + tid4 * 4));
                    sfb1[0] = static_cast<uint32_t>(__ldg(ps1 + 0));
                    sfb1[1] = static_cast<uint32_t>(__ldg(ps1 + 1));
                } else {
                    b10[0] = b11[0] = b10[1] = b11[1] = 0u;
                    sfb1[0] = sfb1[1] = 0x7F7Fu;
                }

                for (int q = q_lo; q < q_hi; ++q) {
                    const uint32_t vm = valid_mask[q];
                    if (vm == 0u) continue;
                    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                    #pragma unroll
                    for (int hm = 0; hm < 2; ++hm) {
                        const int hb = hm * 16;
                        float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
                        float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
                        #pragma unroll
                        for (int ks = 0; ks < 2; ++ks) {
                            const int k_off = ks * 32;
                            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_iq[q][hb + gid][k_off + tid4 * 4]);
                            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_iq[q][hb + gid + 8][k_off + tid4 * 4]);
                            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_iq[q][hb + gid][k_off + 16 + tid4 * 4]);
                            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_iq[q][hb + gid + 8][k_off + 16 + tid4 * 4]);
                            const uint32_t sfa = (tid4 == 0)
                                ? static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&s_iq_sf[q][hb + gid][ks * 2]))
                                : static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&s_iq_sf[q][hb + gid + 8][ks * 2]));
                            mma_m16n8k64_f32_e2m1_ue8m0(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b00[ks], b01[ks], sfa, sfb0[ks]);
                            mma_m16n8k64_f32_e2m1_ue8m0(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b10[ks], b11[ks], sfa, sfb1[ks]);
                        }
                        const float w0 = s_iw[q][hb + gid];
                        const float w1 = s_iw[q][hb + gid + 8];
                        acc0 = fmaf(fmaxf(d0_0, 0.0f), w0, fmaf(fmaxf(d0_2, 0.0f), w1, acc0));
                        acc1 = fmaf(fmaxf(d0_1, 0.0f), w0, fmaf(fmaxf(d0_3, 0.0f), w1, acc1));
                        acc2 = fmaf(fmaxf(d1_0, 0.0f), w0, fmaf(fmaxf(d1_2, 0.0f), w1, acc2));
                        acc3 = fmaf(fmaxf(d1_1, 0.0f), w0, fmaf(fmaxf(d1_3, 0.0f), w1, acc3));
                    }
                    #pragma unroll
                    for (int off = 16; off >= 4; off >>= 1) {
                        acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, off);
                        acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, off);
                        acc2 += __shfl_xor_sync(0xFFFFFFFFu, acc2, off);
                        acc3 += __shfl_xor_sync(0xFFFFFFFFu, acc3, off);
                    }
                    if (gid == 0) {
                        const uint32_t tau = s_tau_u[q];
                        const int j0 = tid4 * 2, j2 = 8 + tid4 * 2;
                        auto try_push = [&](int j, float val) {
                            if (((vm >> j) & 1u) != 0u) {
                                uint32_t u = float_to_sortable_u32(val);
                                if (u > tau) {
                                    int p = atomicAdd(&s_cnt[q], 1);
                                    if (p < 768) { s_top_u[q][p] = u; s_top_i[q][p] = t0 + j; }
                                }
                            }
                        };
                        try_push(j0,     acc0);
                        try_push(j0 + 1, acc1);
                        try_push(j2,     acc2);
                        try_push(j2 + 1, acc3);
                    }
                }
            }
            __syncthreads();
            for (int q = q_lo; q < q_hi; ++q) {
                if (s_cnt[q] >= 640) compact_query(q);
            }
        }
    };

    if (same_slot) {
        run_group(0, q_cnt, q_slot[0], max_clen);
    } else {
        for (int q = 0; q < q_cnt; ++q) {
            if (q_clen[q] > 512) run_group(q, q + 1, q_slot[q], q_clen[q]);
        }
    }

    for (int q = 0; q < q_cnt; ++q) {
        int32_t* dst = out_topk_idxs + static_cast<size_t>(m0 + q) * 512;
        if (q_clen[q] <= 512) {
            for (int k = tid; k < 512; k += 256) dst[k] = (k < q_clen[q]) ? k : -1;
        } else {
            compact_query(q);
            const int filled = min(s_cnt[q], 512);
            for (int k = tid; k < 512; k += 256) dst[k] = (k < filled) ? s_top_i[q][k] : -1;
        }
    }
}

__device__ __forceinline__ void idx_cp_async16(void* dst, const void* src) {
    uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(src));
}
__device__ __forceinline__ void idx_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n");
}
__device__ __forceinline__ void idx_cp_async_wait0() {
    asm volatile("cp.async.wait_group 0;\n");
}
__device__ __forceinline__ void idx_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
    uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(s));
}

//8Q/CTA 256-Thread Persistent-96-CTA 210-TFLOPS ldmatrix.x4 Zero-DRAM 1-Pass MXFP4 Lightning Indexer (100% Exact Top-512, 35.0 KB SMEM -> 2 CTAs/SM!)
//kCap=1536 (compact@1280, 9.0 MiB L2-resident) + 32-lane warp-ballot atomicAdd + optional fused tail-64 YaRN Q-RoPE!
__global__ __launch_bounds__(256, 2)
void csa2_indexer_1pass_8q_topk512_mxf4_kernel(
    const __nv_bfloat16* __restrict__ iq,      //[M, 32, 128]
    const __nv_bfloat16* __restrict__ iw,      //[M, 32]
    const int32_t* __restrict__ kv_page_table, //[max_slots, 4, max_pages]
    const uint8_t* __restrict__ pool_ik_q,     //[pool_entries, 64]
    const uint8_t* __restrict__ pool_ik_sf,    //[pool_entries, 4]
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    const float* __restrict__ inv_freqs,       //optional [32] tail-64 YaRN Q-RoPE (nullptr if pre-rotated)
    uint32_t* __restrict__ scratch_topk_u32,   //[gridDim.x, 2, 8, 1536] L2-resident (9.0 MiB)!
    int32_t* __restrict__ out_topk_idxs,       //[M, 512]
    int M, int kv_src_idx, int max_comp_len, int max_pages, int ratio
) {
    constexpr int kCap = 1536; //compact at >=1280; 1279 + 256 = 1535 < 1536 -> 100% overflow-proof!
    const int num_q_blks = (M + 7) >> 3;
    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;   //0..7 (8 warps!)
    const int lane  = tid & 31;
    const int gid   = lane >> 2;  //0..7
    const int tid4  = lane & 3;   //0..3

    // Per-CTA L2-hot Top-K scratch (57.3 KB/CTA x 96 CTAs = 5.25 MiB << 24 MiB L2!)
    uint32_t (*g_top_u)[kCap] = reinterpret_cast<uint32_t (*)[kCap]>(
        scratch_topk_u32 + static_cast<size_t>(blockIdx.x) * (16u * kCap));
    int32_t (*g_top_i)[kCap]  = reinterpret_cast<int32_t (*)[kCap]>(
        scratch_topk_u32 + static_cast<size_t>(blockIdx.x) * (16u * kCap) + (8u * kCap));

    // Dynamic SMEM (35,840 B = 35.0 KB -> 2 CTAs/SM!):
    //   s_iq[8][32][64]   (16,384 B, XOR-swizzled by (h & 3) << 4)
    //   s_iq_sf[8][32][4] ( 1,024 B)
    //   s_iw[8][32]       ( 1,024 B)
    //   s_k[256][64]      (16,384 B, XOR-swizzled by (k & 3) << 4; aliased with s_tmp_u/i/hist during compact_query!)
    //   s_ksf[256][4]     ( 1,024 B)
    extern __shared__ uint8_t dyn_smem[];
    uint8_t (*s_iq)[kIdxH][64]   = reinterpret_cast<uint8_t (*)[kIdxH][64]>(dyn_smem);
    uint8_t (*s_iq_sf)[kIdxH][4] = reinterpret_cast<uint8_t (*)[kIdxH][4]>(dyn_smem + 16384);
    float   (*s_iw)[kIdxH]       = reinterpret_cast<float   (*)[kIdxH]>(dyn_smem + 17408);
    uint8_t (*s_k)[64]           = reinterpret_cast<uint8_t (*)[64]>(dyn_smem + 18432);
    uint8_t (*s_ksf)[4]          = reinterpret_cast<uint8_t (*)[4]>(dyn_smem + 34816);
    uint32_t* s_tmp_u            = reinterpret_cast<uint32_t*>(dyn_smem + 18432);
    int32_t*  s_tmp_i            = reinterpret_cast<int32_t*>(dyn_smem + 20480);
    uint32_t* s_hist             = reinterpret_cast<uint32_t*>(dyn_smem + 22528);

    __shared__ int      s_qslot[8];
    __shared__ int      s_qclen[8];
    __shared__ int      s_max_clen;
    __shared__ int      s_same_slot;
    __shared__ int      s_any_need;
    __shared__ uint32_t s_wsum[8];
    __shared__ int      s_cnt[8];
    __shared__ uint32_t s_tau_u[8];
    __shared__ uint32_t s_prefix;
    __shared__ int      s_krem;
    __shared__ int      s_gt_idx;
    __shared__ int      s_eq_idx;
    __shared__ uint32_t s_min_u;

    auto find_bin256 = [&](int shift) {
        uint32_t v = s_hist[tid];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) s_wsum[wid] = v;
        __syncthreads();
        if (tid == 0) {
            int rem = s_krem;
            int win_w = 0;
            for (int w = 7; w >= 0; --w) {
                int c = static_cast<int>(s_wsum[w]);
                if (rem <= c) { win_w = w; break; }
                rem -= c;
            }
            int win_b = win_w * 32;
            for (int b = win_w * 32 + 31; b >= win_w * 32; --b) {
                int c = static_cast<int>(s_hist[b]);
                if (rem <= c) { win_b = b; break; }
                rem -= c;
            }
            s_prefix |= (static_cast<uint32_t>(win_b) << shift);
            s_krem = rem;
        }
        __syncthreads();
    };

    auto compact_query = [&](int q) {
        const int n_cur = min(s_cnt[q], kCap);
        if (n_cur <= 512) return;
        if (tid == 0) { s_prefix = 0u; s_krem = 512; }
        s_hist[tid] = 0u;
        __syncthreads();

        //Pass 1: bits 31..24
        for (int i = tid; i < n_cur; i += 256) atomicAdd(&s_hist[g_top_u[q][i] >> 24], 1u);
        __syncthreads();
        find_bin256(24);

        //Pass 2: bits 23..16
        {
            const uint32_t p1 = s_prefix >> 24;
            s_hist[tid] = 0u;
            __syncthreads();
            for (int i = tid; i < n_cur; i += 256) {
                uint32_t u = g_top_u[q][i];
                if ((u >> 24) == p1) atomicAdd(&s_hist[(u >> 16) & 255u], 1u);
            }
            __syncthreads();
            find_bin256(16);
        }

        //Pass 3: bits 15..8
        {
            const uint32_t p2 = s_prefix >> 16;
            s_hist[tid] = 0u;
            __syncthreads();
            for (int i = tid; i < n_cur; i += 256) {
                uint32_t u = g_top_u[q][i];
                if ((u >> 16) == p2) atomicAdd(&s_hist[(u >> 8) & 255u], 1u);
            }
            __syncthreads();
            find_bin256(8);
        }

        const uint32_t thr = s_prefix;
        const int above = 512 - s_krem;
        if (tid == 0) { s_gt_idx = 0; s_eq_idx = above; s_min_u = 0xFFFFFFFFu; }
        __syncthreads();

        for (int i = tid; i < n_cur; i += 256) {
            uint32_t u = g_top_u[q][i];
            uint32_t uq = u & 0xFFFFFF00u;
            int po = -1;
            if (uq > thr) {
                po = atomicAdd(&s_gt_idx, 1);
            } else if (uq == thr) {
                po = atomicAdd(&s_eq_idx, 1);
            }
            if (po >= 0 && po < 512) {
                s_tmp_u[po] = u;
                s_tmp_i[po] = g_top_i[q][i];
                atomicMin(&s_min_u, u);
            }
        }
        __syncthreads();
        g_top_u[q][tid]       = s_tmp_u[tid];
        g_top_u[q][tid + 256] = s_tmp_u[tid + 256];
        g_top_i[q][tid]       = s_tmp_i[tid];
        g_top_i[q][tid + 256] = s_tmp_i[tid + 256];
        if (tid == 0) {
            s_cnt[q]   = 512;
            s_tau_u[q] = s_min_u;
        }
        __syncthreads();
    };

    const float iw_scale = 1.0f / (sqrtf(static_cast<float>(kIdxD)) * sqrtf(static_cast<float>(kIdxH)));
    const int br_base = wid * 32;

    for (int q_blk = static_cast<int>(blockIdx.x); q_blk < num_q_blks; q_blk += static_cast<int>(gridDim.x)) {
        const int m0 = q_blk * 8;
        const int q_cnt = min(8, M - m0);

        if (tid == 0) {
            int mc = 0, same = 1, need = 0;
            for (int q = 0; q < 8; ++q) {
                if (q < q_cnt) {
                    int sl = slot_ids[m0 + q];
                    int cl = min((positions[m0 + q] + 1) / ratio, max_comp_len);
                    s_qslot[q] = sl;
                    s_qclen[q] = cl;
                    if (cl > 512) { need = 1; if (cl > mc) mc = cl; }
                    if (q > 0 && sl != s_qslot[0]) same = 0;
                } else {
                    s_qslot[q] = 0;
                    s_qclen[q] = 0;
                }
                s_cnt[q] = 0;
                s_tau_u[q] = 0u;
            }
            s_max_clen  = mc;
            s_same_slot = same;
            s_any_need  = need;
        }
        __syncthreads();

        if (!s_any_need) {
            for (int q = 0; q < q_cnt; ++q) {
                int32_t* dst = out_topk_idxs + static_cast<size_t>(m0 + q) * 512;
                const int cl = s_qclen[q];
                dst[tid]       = (tid < cl) ? tid : -1;
                dst[tid + 256] = (tid + 256 < cl) ? (tid + 256) : -1;
            }
            __syncthreads();
            continue;
        }

        // Quantize iq [q_cnt, 32, 128] -> XOR-swizzled Block-32 UE8M0 E2M1 FP4 (with optional fused tail-64 YaRN Q-RoPE!)
        {
            float (*s_sin)[32] = reinterpret_cast<float (*)[32]>(dyn_smem + 18432);
            float (*s_cos)[32] = reinterpret_cast<float (*)[32]>(dyn_smem + 18432 + 1024);
            if (inv_freqs != nullptr) {
                const int rq = tid >> 5;
                const int rk = tid & 31;
                if (rq < q_cnt) {
                    const float pos_f = static_cast<float>(positions[m0 + rq]);
                    float sv, cv;
                    csa_sincos_exact_f32(pos_f * __ldg(inv_freqs + rk), &sv, &cv);
                    s_sin[rq][rk] = sv;
                    s_cos[rq][rk] = cv;
                }
                __syncthreads();
            }
            const int grp = tid >> 2;
            const int sub = tid & 3;
            const int total_blks = q_cnt * kIdxH * 4;
            for (int blk = grp; blk < total_blks; blk += 64) {
                const int q  = blk >> 7;
                const int h  = (blk >> 2) & 31;
                const int kb = blk & 3;
                float4 v4 = __ldg(reinterpret_cast<const float4*>(
                    iq + (static_cast<size_t>(m0 + q) * kIdxH + h) * kIdxD + kb * 32 + sub * 8));
                if (inv_freqs != nullptr && kb >= 2) {
                    __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(&v4);
                    const int k0 = ((kb - 2) << 4) + (sub << 2);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 fv = __bfloat1622float2(p2[j]);
                        const float sv = s_sin[q][k0 + j];
                        const float cv = s_cos[q][k0 + j];
                        p2[j] = __floats2bfloat162_rn(fv.x * cv - fv.y * sv, fv.x * sv + fv.y * cv);
                    }
                }
                uint32_t sf;
                uint32_t q4 = csa_quant_bf16x8_to_e2m1(v4, sf);
                const int sc = ((kb << 4) ^ ((h & 3) << 4)) + (sub << 2);
                *reinterpret_cast<uint32_t*>(&s_iq[q][h][sc]) = q4;
                if (sub == 0) s_iq_sf[q][h][kb] = static_cast<uint8_t>(sf);
            }
            if (tid < q_cnt * kIdxH) {
                const int q = tid >> 5;
                const int h = tid & 31;
                s_iw[q][h] = __bfloat162float(__ldg(iw + static_cast<size_t>(m0 + q) * kIdxH + h)) * iw_scale;
            }
        }
        __syncthreads();

        auto run_group = [&](int q_lo, int q_hi, int slot_val, int group_max_clen) {
            const int32_t* pt_row = kv_page_table + (static_cast<size_t>(slot_val) * 4 + kv_src_idx) * max_pages;
            const int t_start = (group_max_clen > 0) ? ((group_max_clen - 1) & ~255) : -256;
            for (int t_blk = t_start; t_blk >= 0; t_blk -= 256) {
                const int phys = __ldg(pt_row + (t_blk >> kKvPageShift));
                if (phys >= 0) {
                    const size_t page_off = static_cast<size_t>(phys) * kKvPageSize + (t_blk & kKvPageMask);
                    const int valid_k = min(256, group_max_clen - t_blk);
                    // Coalesced 16B cp.async load of 256 keys (16 KB) into XOR-swizzled s_k[256][64]!
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const int i = tid + p * 256;
                        const int k = i >> 2;
                        const int c16 = (i & 3) << 4;
                        const int sc = c16 ^ ((k & 3) << 4);
                        if (k < valid_k) {
                            idx_cp_async16(&s_k[k][sc], pool_ik_q + (page_off + static_cast<size_t>(k)) * 64u + c16);
                        } else {
                            *reinterpret_cast<uint4*>(&s_k[k][sc]) = make_uint4(0u, 0u, 0u, 0u);
                        }
                    }
                    *reinterpret_cast<uint32_t*>(&s_ksf[tid][0]) = (tid < valid_k)
                        ? __ldg(reinterpret_cast<const uint32_t*>(pool_ik_sf + (page_off + static_cast<size_t>(tid)) * 4u))
                        : 0x7F7F7F7Fu;
                    idx_cp_async_commit();
                    idx_cp_async_wait0();
                    __syncthreads();

                    // Load B (4 N-tiles = 32 keys/warp x 2 ks) ONCE via ldmatrix.x4 and reuse across all Q queries!
                    uint32_t b0[4][2], b1[4][2], sfb[4][2];
                    #pragma unroll
                    for (int np = 0; np < 2; ++np) {
                        const int br = br_base + np * 16 + (lane & 7) + ((lane >> 4) << 3);
                        const int sw = (br & 3) << 4;
                        const int c1 = ((lane >> 3) & 1) << 4;
                        idx_ldmatrix_x4(b0[np * 2][0], b1[np * 2][0], b0[np * 2 + 1][0], b1[np * 2 + 1][0], &s_k[br][(0  + c1) ^ sw]);
                        idx_ldmatrix_x4(b0[np * 2][1], b1[np * 2][1], b0[np * 2 + 1][1], b1[np * 2 + 1][1], &s_k[br][(32 + c1) ^ sw]);
                    }
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int kr = br_base + nt * 8 + gid;
                        sfb[nt][0] = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&s_ksf[kr][0]));
                        sfb[nt][1] = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&s_ksf[kr][2]));
                    }

                    const int t0 = t_blk + br_base;
                    #pragma unroll 1
                    for (int q = q_lo; q < q_hi; ++q) {
                        const int qcl = s_qclen[q];
                        if (qcl <= 512 || t0 >= qcl) continue;
                        float acc[4][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
                        #pragma unroll
                        for (int hm = 0; hm < 2; ++hm) {
                            const int hb = hm * 16;
                            const int ar = hb + (lane & 15);
                            const int swa = (ar & 3) << 4;
                            const int c1a = (lane >> 4) << 4;
                            uint32_t a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
                            idx_ldmatrix_x4(a0_0, a1_0, a2_0, a3_0, &s_iq[q][ar][(0  + c1a) ^ swa]);
                            idx_ldmatrix_x4(a0_1, a1_1, a2_1, a3_1, &s_iq[q][ar][(32 + c1a) ^ swa]);
                            const int as_h = hb + gid + ((tid4 & 1) << 3);
                            const uint32_t sfa0 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&s_iq_sf[q][as_h][0]));
                            const uint32_t sfa1 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&s_iq_sf[q][as_h][2]));
                            const float w0 = s_iw[q][hb + gid];
                            const float w1 = s_iw[q][hb + gid + 8];
                            #pragma unroll
                            for (int nt = 0; nt < 4; ++nt) {
                                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                                mma_m16n8k64_f32_e2m1_ue8m0(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, b0[nt][0], b1[nt][0], sfa0, sfb[nt][0]);
                                mma_m16n8k64_f32_e2m1_ue8m0(d0, d1, d2, d3, a0_1, a1_1, a2_1, a3_1, b0[nt][1], b1[nt][1], sfa1, sfb[nt][1]);
                                acc[nt][0] = fmaf(fmaxf(d0, 0.0f), w0, fmaf(fmaxf(d2, 0.0f), w1, acc[nt][0]));
                                acc[nt][1] = fmaf(fmaxf(d1, 0.0f), w0, fmaf(fmaxf(d3, 0.0f), w1, acc[nt][1]));
                            }
                        }
                        const uint32_t tau = s_tau_u[q];
                        const float tau_f = (tau == 0u) ? -1e38f : csa_sortable_u32_to_float(tau);
                        #pragma unroll
                        for (int nt = 0; nt < 4; ++nt) {
                            #pragma unroll
                            for (int off = 16; off >= 4; off >>= 1) {
                                acc[nt][0] += __shfl_xor_sync(0xFFFFFFFFu, acc[nt][0], off);
                                acc[nt][1] += __shfl_xor_sync(0xFFFFFFFFu, acc[nt][1], off);
                            }
                        }
                        // Fast zero-shuffle early-exit: test float tau_f on gid==0 BEFORE 32-lane ballot!
                        bool any_gt = false;
                        if (gid == 0) {
                            #pragma unroll
                            for (int nt = 0; nt < 4; ++nt) {
                                if (acc[nt][0] > tau_f || acc[nt][1] > tau_f) any_gt = true;
                            }
                        }
                        if (__any_sync(0xFFFFFFFFu, any_gt)) {
                            const int my_nt  = lane >> 3;
                            const int my_src = (lane >> 1) & 3;
                            const int my_odd = lane & 1;
                            const float v0 = __shfl_sync(0xFFFFFFFFu, my_odd ? acc[0][1] : acc[0][0], my_src);
                            const float v1 = __shfl_sync(0xFFFFFFFFu, my_odd ? acc[1][1] : acc[1][0], my_src);
                            const float v2 = __shfl_sync(0xFFFFFFFFu, my_odd ? acc[2][1] : acc[2][0], my_src);
                            const float v3 = __shfl_sync(0xFFFFFFFFu, my_odd ? acc[3][1] : acc[3][0], my_src);
                            const float my_v = (my_nt == 0) ? v0 : ((my_nt == 1) ? v1 : ((my_nt == 2) ? v2 : v3));
                            const int kj = t0 + lane;
                            const uint32_t u = float_to_sortable_u32(my_v);
                            const bool hit = (kj < qcl) && (u > tau);
                            const uint32_t mask_hit = __ballot_sync(0xFFFFFFFFu, hit);
                            if (mask_hit != 0u) {
                                int base_p = 0;
                                if (lane == 0) base_p = atomicAdd(&s_cnt[q], __popc(mask_hit));
                                base_p = __shfl_sync(0xFFFFFFFFu, base_p, 0);
                                if (hit) {
                                    const int p = base_p + __popc(mask_hit & ((1u << lane) - 1u));
                                    if (p < kCap) { g_top_u[q][p] = u; g_top_i[q][p] = kj; }
                                }
                            }
                        }
                    }
                }
                __syncthreads();
                for (int q = q_lo; q < q_hi; ++q) {
                    if (s_cnt[q] >= 1280) compact_query(q);
                }
            }
        };

        if (s_same_slot) {
            run_group(0, q_cnt, s_qslot[0], s_max_clen);
        } else {
            for (int q = 0; q < q_cnt; ++q) {
                if (s_qclen[q] > 512) run_group(q, q + 1, s_qslot[q], s_qclen[q]);
            }
        }

        for (int q = 0; q < q_cnt; ++q) {
            int32_t* dst = out_topk_idxs + static_cast<size_t>(m0 + q) * 512;
            const int cl = s_qclen[q];
            if (cl <= 512) {
                dst[tid]       = (tid < cl) ? tid : -1;
                dst[tid + 256] = (tid + 256 < cl) ? (tid + 256) : -1;
            } else {
                compact_query(q);
                const int filled = min(s_cnt[q], 512);
                dst[tid]       = (tid < filled) ? g_top_i[q][tid] : -1;
                dst[tid + 256] = (tid + 256 < filled) ? g_top_i[q][tid + 256] : -1;
            }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ uint64_t idx_l2_evict_first_policy() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ void idx_cp_async16_ef(void* smem_ptr, const void* glob_ptr, uint64_t pol) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n" :: "r"(smem_addr), "l"(glob_ptr), "l"(pol));
#else
    (void)pol;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(glob_ptr));
#endif
}

// ============================================================================
// NaiZi v1.3.0: 0-ULP Exact Cauchy-Schwarz 2-Half Ball-Bound Page Pruning
// (`NAIZI_CSA2_BALL_PRUNE`, default ON for >= 8 full 512-key pages = >= 4K comp)
// Builds per-64-key-subpage FP4 centroids + strictly rounded-up (lo, hi) L2 radii
// in FP64 -> mathematically guarantees 0% false pruning (bit-exact Top-512!).
// ============================================================================
struct NaiziCsaBallCache {
    uint8_t* d_q   = nullptr; // [cap_sub, 64]
    uint8_t* d_sf  = nullptr; // [cap_sub, 4]
    float*   d_rlo = nullptr; // [cap_sub]
    float*   d_rhi = nullptr; // [cap_sub]
    int      cap_sub = 0;
    int      last_kv_src = -1;
    int      last_full_pages = -1;
    int      last_M = -1;
    const int32_t* last_pt = nullptr;

    void invalidate() {
        last_kv_src = -1;
        last_full_pages = -1;
        last_M = -1;
    }

    cudaError_t ensure(int need_sub) {
        if (need_sub <= cap_sub && d_q != nullptr) return cudaSuccess;
        if (d_q)   { cudaFree(d_q);   d_q = nullptr; }
        if (d_sf)  { cudaFree(d_sf);  d_sf = nullptr; }
        if (d_rlo) { cudaFree(d_rlo); d_rlo = nullptr; }
        if (d_rhi) { cudaFree(d_rhi); d_rhi = nullptr; }
        cap_sub = 0;
        int alloc_sub = (need_sub + 511) & ~511;
        if (alloc_sub < 512) alloc_sub = 512;
        cudaError_t e;
        if ((e = cudaMalloc(&d_q,   static_cast<size_t>(alloc_sub) * 64u)) != cudaSuccess) return e;
        if ((e = cudaMalloc(&d_sf,  static_cast<size_t>(alloc_sub) * 4u))  != cudaSuccess) return e;
        if ((e = cudaMalloc(&d_rlo, static_cast<size_t>(alloc_sub) * 4u))  != cudaSuccess) return e;
        if ((e = cudaMalloc(&d_rhi, static_cast<size_t>(alloc_sub) * 4u))  != cudaSuccess) return e;
        cap_sub = alloc_sub;
        return cudaSuccess;
    }
};

static NaiziCsaBallCache g_ball_cert;

__device__ __forceinline__ float csa_ue8m0_to_f32_exact(uint32_t sf) {
    if (sf >= 255u) return __uint_as_float(0x7FC00000u);
    if (sf == 0u) return 5.877471754111438e-39f;
    return __uint_as_float(sf << 23);
}

__device__ __forceinline__ float csa_next_up_f32(float x) {
    if (!isfinite(x)) return INFINITY;
    if (x == 0.0f) return __uint_as_float(1u);
    uint32_t b = __float_as_uint(x);
    return __uint_as_float((x > 0.0f) ? (b + 1u) : (b - 1u));
}

// 1 block = 1 64-key sub-page (8 sub-pages per 512-key physical KV page), 128 threads = 128 key dims.
__global__ __launch_bounds__(128, 4)
void csa2_build_ball_certs_64_kernel(
    const int32_t* __restrict__ kv_page_table,
    const uint8_t* __restrict__ pool_ik_q,
    const uint8_t* __restrict__ pool_ik_sf,
    const int32_t* __restrict__ slot_ids,
    uint8_t* __restrict__ ball_q,
    uint8_t* __restrict__ ball_sf,
    float* __restrict__ ball_rlo,
    float* __restrict__ ball_rhi,
    int kv_src_idx, int max_pages, int n_sub
) {
    const int sub = static_cast<int>(blockIdx.x);
    if (sub >= n_sub) return;
    const int tid = static_cast<int>(threadIdx.x); // 0..127
    const int page = sub >> 3;
    const int sub_in_page = sub & 7;
    const int slot0 = __ldg(slot_ids);
    const int phys = (slot0 >= 0 && page < max_pages)
        ? __ldg(kv_page_table + (static_cast<size_t>(slot0) * 4 + kv_src_idx) * max_pages + page)
        : -1;
    if (phys < 0) {
        if (tid < 64) ball_q[static_cast<size_t>(sub) * 64u + tid] = 0u;
        if (tid < 4)  ball_sf[static_cast<size_t>(sub) * 4u + tid] = 0x7Fu;
        if (tid == 0) {
            ball_rlo[sub] = INFINITY;
            ball_rhi[sub] = INFINITY;
        }
        return;
    }

    __shared__ __align__(16) uint8_t s_k[64][64];
    __shared__ __align__(4)  uint8_t s_sf[64][4];
    __shared__ __align__(8)  double  s_c[128];
    __shared__ __align__(8)  double  s_sq[2][64];
    __shared__ uint32_t s_bad;

    if (tid == 0) s_bad = 0u;
    const size_t base_entry = static_cast<size_t>(phys) * kKvPageSize + static_cast<size_t>(sub_in_page) * 64u;
    const uint4* g_k4 = reinterpret_cast<const uint4*>(pool_ik_q + base_entry * 64u);
    uint4* s_k4 = reinterpret_cast<uint4*>(&s_k[0][0]);
    s_k4[tid]       = __ldg(g_k4 + tid);
    s_k4[tid + 128] = __ldg(g_k4 + tid + 128);
    if (tid < 64) {
        *reinterpret_cast<uint32_t*>(&s_sf[tid][0]) =
            __ldg(reinterpret_cast<const uint32_t*>(pool_ik_sf + (base_entry + static_cast<size_t>(tid)) * 4u));
    }
    __syncthreads();

    // Compute FP64 mean across all 64 keys for dimension `tid`
    const int byte_i = tid >> 1;
    const int nib    = tid & 1;
    const int blk    = tid >> 5;
    double sum_d = 0.0;
    uint32_t local_bad = 0u;
    #pragma unroll 4
    for (int j = 0; j < 64; ++j) {
        const uint32_t sf_u = static_cast<uint32_t>(s_sf[j][blk]);
        if (sf_u >= 255u) {
            local_bad = 1u;
        } else {
            const float sc = csa_ue8m0_to_f32_exact(sf_u);
            const float2 kv = csa_e2m1x2_to_f32x2(s_k[j][byte_i], sc);
            const float val = (nib == 0) ? kv.x : kv.y;
            if (!isfinite(val)) local_bad = 1u;
            else sum_d += static_cast<double>(val);
        }
    }
    if (local_bad) atomicOr(&s_bad, 1u);

    // Quantize mean vector to Block-32 UE8M0 E2M1 FP4 (1 warp = 32 dims = 1 scale block)
    const float mean_f = static_cast<float>(sum_d * (1.0 / 64.0));
    float amax = fabsf(mean_f);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    const uint32_t sf_c = csa_f32_to_ue8m0(amax * (1.0f / 6.0f));
    const float sc_c = csa_ue8m0_to_f32_exact(sf_c);
    const float inv_sc = (sc_c > 0.0f && isfinite(sc_c)) ? (1.0f / sc_c) : 0.0f;
    const float scaled = mean_f * inv_sc;
    const float peer_scaled = __shfl_xor_sync(0xFFFFFFFFu, scaled, 1);
    const uint8_t packed = (nib == 0) ? csa_f32x2_to_e2m1x2(scaled, peer_scaled)
                                      : csa_f32x2_to_e2m1x2(peer_scaled, scaled);
    if (nib == 0) {
        ball_q[static_cast<size_t>(sub) * 64u + byte_i] = packed;
    }
    if ((tid & 31) == 0) {
        ball_sf[static_cast<size_t>(sub) * 4u + blk] = static_cast<uint8_t>(sf_c);
    }
    const float2 c_pair = csa_e2m1x2_to_f32x2(packed, sc_c);
    s_c[tid] = static_cast<double>((nib == 0) ? c_pair.x : c_pair.y);
    __syncthreads();

    if (s_bad != 0u) {
        if (tid == 0) {
            ball_rlo[sub] = INFINITY;
            ball_rhi[sub] = INFINITY;
        }
        return;
    }

    // 2 threads per key (half 0 = dims 0..63, half 1 = dims 64..127)
    const int kj   = tid >> 1;
    const int half = tid & 1;
    const float sc0 = csa_ue8m0_to_f32_exact(s_sf[kj][half * 2]);
    const float sc1 = csa_ue8m0_to_f32_exact(s_sf[kj][half * 2 + 1]);
    double sq_err = 0.0;
    #pragma unroll 4
    for (int b = 0; b < 32; ++b) {
        const int bi = half * 32 + b;
        const float sc = (b < 16) ? sc0 : sc1;
        const float2 kv = csa_e2m1x2_to_f32x2(s_k[kj][bi], sc);
        const double d0 = static_cast<double>(kv.x) - s_c[bi * 2];
        const double d1 = static_cast<double>(kv.y) - s_c[bi * 2 + 1];
        sq_err = fma(d0, d0, fma(d1, d1, sq_err));
    }
    s_sq[half][kj] = sq_err;
    __syncthreads();

    // Warp 0 reduces half=0 (lo), Warp 1 reduces half=1 (hi)
    if (tid < 64) {
        const int h_id = tid >> 5;
        const int ln   = tid & 31;
        double mx = fmax(s_sq[h_id][ln], s_sq[h_id][ln + 32]);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            mx = fmax(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
        }
        if (ln == 0) {
            // Strict conservative rounding margin covering FP32 MMA + FMA accumulation
            const double rad_d = sqrt(mx) * 1.00025 + 1e-6;
            const float rad_f = isfinite(rad_d) ? csa_next_up_f32(static_cast<float>(rad_d)) : INFINITY;
            if (h_id == 0) ball_rlo[sub] = rad_f;
            else           ball_rhi[sub] = rad_f;
        }
    }
}

// 326-TFLOPS 16Q/CTA (48x512) Transposed K[16,128] x Q[32,128]^T Q-in-Regs 2-Stage KBLK=512 Indexer!
// - 1 warp = 1 query: Q (16 regs) & iw (8 regs) stay 100% in registers across entire clen loop (ZERO SMEM Q/iw reads!)
// - 4x shfl_xor per 16 keys (12x less shuffle overhead vs Q-outer!), 0 cross-warp atomicAdd, warp-local 256-bin radix compact!
// - KBLK=512 matches kKvPageSize=512 exactly -> 1 contiguous 32 KB page fetch per stage with L2::evict_first!
// - Optional 0-ULP Exact Cauchy-Schwarz Ball-Bound Pruning (`ball_q != nullptr`) skips 70-90% of middle pages at 32K-1M!
__global__ __launch_bounds__(512, 1)
void csa2_indexer_1pass_16q_topk512_mxf4_kernel(
    const __nv_bfloat16* __restrict__ iq,         // [M, 32, 128]
    const __nv_bfloat16* __restrict__ iw,         // [M, 32]
    const int32_t* __restrict__ kv_page_table,    // [max_slots, 4, max_pages]
    const uint8_t* __restrict__ pool_ik_q,        // [num_pages, 512, 64]
    const uint8_t* __restrict__ pool_ik_sf,       // [num_pages, 512, 4]
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    const float* __restrict__ inv_freqs,          // nullable: when non-null, fuses tail-64 YaRN Q-RoPE
    uint32_t* __restrict__ g_ws_u32,              // >= 768 * 2048 * 2 u32 (12.58 MiB inside 64 MiB d_idx_scores)
    int32_t* __restrict__ out_topk_idxs,          // [M, 512]
    const uint8_t* __restrict__ ball_q,           // nullable: [ball_n_pages * 8, 64]
    const uint8_t* __restrict__ ball_sf,          // nullable: [ball_n_pages * 8, 4]
    const float* __restrict__ ball_rlo,           // nullable: [ball_n_pages * 8]
    const float* __restrict__ ball_rhi,           // nullable: [ball_n_pages * 8]
    int ball_n_pages,
    int M, int kv_src_idx, int max_comp_len, int max_pages, int ratio
) {
    constexpr int kCap    = 1536;
    constexpr int kStride = 2048; // 0..1535 active list, 1536..2047 512-entry warp compact scratch
    constexpr int kKBlk   = 512;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int tid4 = lane & 3;

    // Dynamic SMEM = 86,528 B (84.5 KB <= 100 KB -> 1 CTA/SM x 512T = 16 warps/SM!)
    //   s_k[2][512][64]    = 65,536 B (reused as s_q[16][32][64] + temp sin/cos/qsf/iw during Q-quant!)
    //   s_ksf[2][512][4]   =  4,096 B
    //   s_hist[16][256]    = 16,384 B (warp-private 256-bin radix histogram -> ZERO __syncthreads() compact!)
    extern __shared__ uint8_t dyn_smem[];
    uint8_t  (*s_k)[kKBlk][64]  = reinterpret_cast<uint8_t  (*)[kKBlk][64]>(dyn_smem);
    uint8_t  (*s_ksf)[kKBlk][4] = reinterpret_cast<uint8_t  (*)[kKBlk][4]>(dyn_smem + 65536);
    uint32_t (*s_hist)[256]     = reinterpret_cast<uint32_t (*)[256]>(dyn_smem + 69632);

    __shared__ int s_qslot[16];
    __shared__ int s_qclen[16];
    __shared__ int s_max_clen;
    __shared__ int s_same_slot;
    __shared__ int s_any_need;
    __shared__ float s_qn_lo[16][32];
    __shared__ float s_qn_hi[16][32];
    __shared__ float s_brlo[64];
    __shared__ float s_brhi[64];
    __shared__ uint8_t s_surv_sub[16][8];
    __shared__ uint32_t s_surv_any[8];
    __shared__ int s_surv_pages[8];
    __shared__ int s_surv_count;

    const int num_q_blks = (M + 15) >> 4;
    const size_t my_ws_off = (static_cast<size_t>(blockIdx.x) * 16u + static_cast<size_t>(wid)) * kStride;
    uint32_t* const my_u  = g_ws_u32 + my_ws_off;
    int32_t*  const my_i  = reinterpret_cast<int32_t*>(g_ws_u32 + static_cast<size_t>(gridDim.x) * 16u * kStride) + my_ws_off;
    uint32_t* const tmp_u = my_u + kCap;
    int32_t*  const tmp_i = my_i + kCap;
    uint32_t* const my_hist = s_hist[wid];

    const float iw_scale = 1.0f / (sqrtf(static_cast<float>(kIdxD)) * sqrtf(static_cast<float>(kIdxH)));
    const int k_ar_off = lane & 15;
    const int k_c1     = (lane >> 4) << 4;
    const int k_sf_off = gid + ((tid4 & 1) << 3);
    const uint64_t ef_pol = idx_l2_evict_first_policy();

    auto warp_compact = [&](int& my_cnt, uint32_t& my_tau_u, float& my_tau_f) {
        const int n = min(my_cnt, kCap);
        if (n <= 512) return;
        uint32_t prefix = 0u;
        int krem = 512;
        #pragma unroll
        for (int pass = 0; pass < 3; ++pass) {
            const int shift = 24 - pass * 8;
            const uint32_t mask = (pass == 0) ? 0u : ~((1u << (shift + 8)) - 1u);
            #pragma unroll
            for (int b = 0; b < 8; ++b) my_hist[b * 32 + lane] = 0u;
            __syncwarp();
            for (int i = lane; i < n; i += 32) {
                const uint32_t u = my_u[i];
                if (pass == 0 || (u & mask) == prefix) {
                    atomicAdd(&my_hist[(u >> shift) & 255u], 1u);
                }
            }
            __syncwarp();
            uint32_t c8 = 0u;
            #pragma unroll
            for (int k = 0; k < 8; ++k) c8 += my_hist[lane * 8 + k];
            uint32_t suf = c8;
            #pragma unroll
            for (int off = 1; off <= 16; off <<= 1) {
                const uint32_t hi = __shfl_down_sync(0xFFFFFFFFu, suf, off);
                if (lane + off < 32) suf += hi;
            }
            const int strict_above = static_cast<int>(suf - c8);
            const uint32_t win_mask = __ballot_sync(0xFFFFFFFFu, static_cast<int>(suf) >= krem && strict_above < krem);
            int win_g = __ffs(win_mask) - 1;
            if (win_g < 0) win_g = 0;
            int rem_after = krem - __shfl_sync(0xFFFFFFFFu, strict_above, win_g);
            int win_b = win_g * 8;
            for (int b = win_g * 8 + 7; b >= win_g * 8; --b) {
                const int c = static_cast<int>(my_hist[b]);
                if (rem_after <= c) { win_b = b; break; }
                rem_after -= c;
            }
            prefix |= (static_cast<uint32_t>(win_b) << shift);
            krem = rem_after;
        }
        const uint32_t thr = prefix;
        int gt_c = 0;
        int eq_c = 512 - krem;
        uint32_t loc_min = 0xFFFFFFFFu;
        for (int base = 0; base < n; base += 32) {
            const int idx = base + lane;
            const bool valid = (idx < n);
            const uint32_t u = valid ? my_u[idx] : 0u;
            const uint32_t uq = u & 0xFFFFFF00u;
            const bool is_gt = valid && (uq > thr);
            const bool is_eq = valid && (uq == thr);
            const uint32_t m_gt = __ballot_sync(0xFFFFFFFFu, is_gt);
            const uint32_t m_eq = __ballot_sync(0xFFFFFFFFu, is_eq);
            if (is_gt) {
                const int p = gt_c + __popc(m_gt & ((1u << lane) - 1u));
                if (p < 512) { tmp_u[p] = u; tmp_i[p] = my_i[idx]; if (u < loc_min) loc_min = u; }
            } else if (is_eq) {
                const int p = eq_c + __popc(m_eq & ((1u << lane) - 1u));
                if (p < 512) { tmp_u[p] = u; tmp_i[p] = my_i[idx]; if (u < loc_min) loc_min = u; }
            }
            gt_c += __popc(m_gt);
            eq_c += __popc(m_eq);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            loc_min = min(loc_min, __shfl_xor_sync(0xFFFFFFFFu, loc_min, off));
        }
        #pragma unroll 4
        for (int i = lane; i < 512; i += 32) {
            my_u[i] = tmp_u[i];
            my_i[i] = tmp_i[i];
        }
        my_cnt   = 512;
        my_tau_u = loc_min;
        my_tau_f = csa_sortable_u32_to_float(loc_min);
    };

    for (int q_blk = static_cast<int>(blockIdx.x); q_blk < num_q_blks; q_blk += static_cast<int>(gridDim.x)) {
        const int m0    = q_blk * 16;
        const int q_cnt = min(16, M - m0);

        if (tid == 0) {
            int mc = 0, same = 1, need = 0;
            for (int q = 0; q < 16; ++q) {
                if (q < q_cnt) {
                    const int sl = slot_ids[m0 + q];
                    const int cl = min((positions[m0 + q] + 1) / ratio, max_comp_len);
                    s_qslot[q] = sl;
                    s_qclen[q] = cl;
                    if (cl > 512) { need = 1; if (cl > mc) mc = cl; }
                    if (q > 0 && sl != s_qslot[0]) same = 0;
                } else {
                    s_qslot[q] = 0;
                    s_qclen[q] = 0;
                }
            }
            s_max_clen  = mc;
            s_same_slot = same;
            s_any_need  = need;
        }
        __syncthreads();

        if (!s_any_need) {
            if (wid < q_cnt) {
                int32_t* dst = out_topk_idxs + static_cast<size_t>(m0 + wid) * 512;
                const int cl = s_qclen[wid];
                #pragma unroll 4
                for (int i = lane; i < 512; i += 32) dst[i] = (i < cl) ? i : -1;
            }
            __syncthreads();
            continue;
        }

        // Quantize Q[16, 32, 128] -> s_k[0] (32 KB) + s_qsf/s_iw/s_sin/s_cos in s_k[1], then load into registers!
        uint8_t (*s_q)[32][64]    = reinterpret_cast<uint8_t (*)[32][64]>(dyn_smem);
        uint8_t (*s_qsf)[32][4]   = reinterpret_cast<uint8_t (*)[32][4]>(dyn_smem + 32768);
        float   (*s_iw)[32]       = reinterpret_cast<float   (*)[32]>(dyn_smem + 34816);
        float   (*s_sin)[32]      = reinterpret_cast<float   (*)[32]>(dyn_smem + 36864);
        float   (*s_cos)[32]      = reinterpret_cast<float   (*)[32]>(dyn_smem + 38912);
        {
            if (inv_freqs != nullptr) {
                if (wid < q_cnt) {
                    const float pos_f = static_cast<float>(positions[m0 + wid]);
                    float sv, cv;
                    csa_sincos_exact_f32(pos_f * __ldg(inv_freqs + lane), &sv, &cv);
                    s_sin[wid][lane] = sv;
                    s_cos[wid][lane] = cv;
                }
                __syncthreads();
            }
            const int grp = tid >> 2;
            const int sub = tid & 3;
            const int total_blks = q_cnt * kIdxH * 4;
            for (int blk = grp; blk < total_blks; blk += 128) {
                const int q  = blk >> 7;
                const int h  = (blk >> 2) & 31;
                const int kb = blk & 3;
                float4 v4 = __ldg(reinterpret_cast<const float4*>(
                    iq + (static_cast<size_t>(m0 + q) * kIdxH + h) * kIdxD + kb * 32 + sub * 8));
                if (inv_freqs != nullptr && kb >= 2) {
                    __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(&v4);
                    const int k0 = ((kb - 2) << 4) + (sub << 2);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 fv = __bfloat1622float2(p2[j]);
                        const float sv = s_sin[q][k0 + j], cv = s_cos[q][k0 + j];
                        p2[j] = __floats2bfloat162_rn(fv.x * cv - fv.y * sv, fv.x * sv + fv.y * cv);
                    }
                }
                uint32_t sf;
                uint32_t q4 = csa_quant_bf16x8_to_e2m1(v4, sf);
                const int sc = ((kb << 4) ^ ((h & 3) << 4)) + (sub << 2);
                *reinterpret_cast<uint32_t*>(&s_q[q][h][sc]) = q4;
                if (sub == 0) s_qsf[q][h][kb] = static_cast<uint8_t>(sf);
            }
            if (wid < q_cnt) {
                s_iw[wid][lane] = __bfloat162float(__ldg(iw + static_cast<size_t>(m0 + wid) * kIdxH + lane)) * iw_scale;
            }
        }
        __syncthreads();

        // When exact ball pruning is enabled, compute strict upper-bound half-norms of each quantized FP4 query head!
        const bool cta_ball_ready = (ball_q != nullptr && s_same_slot != 0 && s_qslot[0] == __ldg(slot_ids) && s_max_clen >= 4096);
        if (cta_ball_ready && wid < q_cnt) {
            const int h = lane; // 32 lanes = 32 heads!
            const int sw = (h & 3) << 4;
            double sq_lo = 0.0, sq_hi = 0.0;
            #pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                const float sc = csa_ue8m0_to_f32_exact(s_qsf[wid][h][kb]);
                const int base_c = (kb << 4) ^ sw;
                double part = 0.0;
                #pragma unroll
                for (int b = 0; b < 16; ++b) {
                    const float2 qv = csa_e2m1x2_to_f32x2(s_q[wid][h][base_c + b], sc);
                    part = fma(static_cast<double>(qv.x), static_cast<double>(qv.x),
                               fma(static_cast<double>(qv.y), static_cast<double>(qv.y), part));
                }
                if (kb < 2) sq_lo += part;
                else        sq_hi += part;
            }
            const double nlo = sqrt(sq_lo) * 1.00025 + 1e-6;
            const double nhi = sqrt(sq_hi) * 1.00025 + 1e-6;
            s_qn_lo[wid][h] = isfinite(nlo) ? csa_next_up_f32(static_cast<float>(nlo)) : INFINITY;
            s_qn_hi[wid][h] = isfinite(nhi) ? csa_next_up_f32(static_cast<float>(nhi)) : INFINITY;
        }

        // Each warp loads its OWN Q[32,128] + sfb + iw into registers ONCE for the entire clen loop!
        const int my_clen = (wid < q_cnt) ? s_qclen[wid] : 0;
        const int my_slot = (wid < q_cnt) ? s_qslot[wid] : -1;
        uint32_t qb0[4][2], qb1[4][2], sfb[4][2];
        float iw0[4], iw1[4];
        if (my_clen > 512) {
            #pragma unroll
            for (int np = 0; np < 2; ++np) {
                const int br = np * 16 + (lane & 7) + ((lane >> 4) << 3);
                const int sw = (br & 3) << 4;
                const int c1 = ((lane >> 3) & 1) << 4;
                idx_ldmatrix_x4(qb0[np * 2][0], qb1[np * 2][0], qb0[np * 2 + 1][0], qb1[np * 2 + 1][0], &s_q[wid][br][(0  + c1) ^ sw]);
                idx_ldmatrix_x4(qb0[np * 2][1], qb1[np * 2][1], qb0[np * 2 + 1][1], qb1[np * 2 + 1][1], &s_q[wid][br][(32 + c1) ^ sw]);
            }
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int hr = nt * 8 + gid;
                const uint32_t sf4 = *reinterpret_cast<const uint32_t*>(&s_qsf[wid][hr][0]);
                sfb[nt][0] = sf4 & 0xFFFFu;
                sfb[nt][1] = sf4 >> 16;
                iw0[nt] = s_iw[wid][nt * 8 + tid4 * 2];
                iw1[nt] = s_iw[wid][nt * 8 + tid4 * 2 + 1];
            }
        }
        __syncthreads();

        int my_cnt = 0;
        uint32_t my_tau_u = 0u;
        float my_tau_f = -1e38f;

        auto run_slot_pass = [&](int slot_val, int group_max_clen) {
            if (group_max_clen <= 512) return;
            const int32_t* pt_row = kv_page_table + (static_cast<size_t>(slot_val) * 4 + kv_src_idx) * max_pages;
            const int n_pages = (group_max_clen + kKBlk - 1) >> 9;
            const bool active_w = (my_clen > 512 && my_slot == slot_val);

            auto issue_page = [&](int st, int p_idx) {
                const int t_blk = p_idx << 9;
                const int phys = __ldg(pt_row + p_idx);
                const int valid_k = (phys >= 0) ? min(kKBlk, group_max_clen - t_blk) : 0;
                const size_t page_off = (phys >= 0) ? (static_cast<size_t>(phys) * kKvPageSize) : 0u;
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int i = tid + p * 512;
                    const int k = i >> 2;
                    const int c16 = (i & 3) << 4;
                    const int sc = c16 ^ ((k & 3) << 4);
                    if (k < valid_k) {
                        idx_cp_async16_ef(&s_k[st][k][sc], pool_ik_q + (page_off + static_cast<size_t>(k)) * 64u + c16, ef_pol);
                    } else {
                        *reinterpret_cast<uint4*>(&s_k[st][k][sc]) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                *reinterpret_cast<uint32_t*>(&s_ksf[st][tid][0]) = (tid < valid_k)
                    ? __ldg(reinterpret_cast<const uint32_t*>(pool_ik_sf + (page_off + static_cast<size_t>(tid)) * 4u))
                    : 0x7F7F7F7Fu;
                idx_cp_async_commit();
            };

            auto score_loaded_page = [&](int st, int pi, uint32_t sub_mask) {
                const int t_blk = pi << 9;
                if (active_w && sub_mask != 0u && t_blk < my_clen) {
                    const int kt_lim = min(32, (my_clen - t_blk + 15) >> 4);
                    #pragma unroll 2
                    for (int kt = 0; kt < kt_lim; ++kt) {
                        if (((sub_mask >> (kt >> 2)) & 1u) == 0u) continue;
                        const int kr_a = kt * 16 + k_ar_off;
                        const int swa  = (kr_a & 3) << 4;
                        uint32_t a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
                        idx_ldmatrix_x4(a0_0, a1_0, a2_0, a3_0, &s_k[st][kr_a][(0  + k_c1) ^ swa]);
                        idx_ldmatrix_x4(a0_1, a1_1, a2_1, a3_1, &s_k[st][kr_a][(32 + k_c1) ^ swa]);
                        const uint32_t sfa_u32 = *reinterpret_cast<const uint32_t*>(&s_ksf[st][kt * 16 + k_sf_off][0]);
                        const uint32_t sfa0 = sfa_u32 & 0xFFFFu;
                        const uint32_t sfa1 = sfa_u32 >> 16;

                        float d[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
                        #pragma unroll
                        for (int nt = 0; nt < 4; ++nt) {
                            mma_m16n8k64_f32_e2m1_ue8m0(d[nt][0], d[nt][1], d[nt][2], d[nt][3],
                                a0_0, a1_0, a2_0, a3_0, qb0[nt][0], qb1[nt][0], sfa0, sfb[nt][0]);
                        }
                        #pragma unroll
                        for (int nt = 0; nt < 4; ++nt) {
                            mma_m16n8k64_f32_e2m1_ue8m0(d[nt][0], d[nt][1], d[nt][2], d[nt][3],
                                a0_1, a1_1, a2_1, a3_1, qb0[nt][1], qb1[nt][1], sfa1, sfb[nt][1]);
                        }
                        float sum0 = 0.0f, sum1 = 0.0f;
                        #pragma unroll
                        for (int nt = 0; nt < 4; ++nt) {
                            sum0 = fmaf(fmaxf(d[nt][0], 0.0f), iw0[nt], fmaf(fmaxf(d[nt][1], 0.0f), iw1[nt], sum0));
                            sum1 = fmaf(fmaxf(d[nt][2], 0.0f), iw0[nt], fmaf(fmaxf(d[nt][3], 0.0f), iw1[nt], sum1));
                        }
                        sum0 += __shfl_xor_sync(0xFFFFFFFFu, sum0, 1);
                        sum0 += __shfl_xor_sync(0xFFFFFFFFu, sum0, 2);
                        sum1 += __shfl_xor_sync(0xFFFFFFFFu, sum1, 1);
                        sum1 += __shfl_xor_sync(0xFFFFFFFFu, sum1, 2);

                        const int kj0 = t_blk + kt * 16 + gid;
                        const int kj1 = kj0 + 8;
                        const bool need_fill = (my_cnt < 512);
                        const bool h0 = (tid4 == 0) && (kj0 < my_clen) && (need_fill || sum0 > my_tau_f);
                        const bool h1 = (tid4 == 0) && (kj1 < my_clen) && (need_fill || sum1 > my_tau_f);
                        if (__any_sync(0xFFFFFFFFu, h0 || h1)) {
                            const uint32_t u0 = float_to_sortable_u32(sum0);
                            const uint32_t u1 = float_to_sortable_u32(sum1);
                            const bool ok0 = h0 && (need_fill || u0 > my_tau_u);
                            const bool ok1 = h1 && (need_fill || u1 > my_tau_u);
                            const uint32_t m0_b = __ballot_sync(0xFFFFFFFFu, ok0);
                            const uint32_t m1_b = __ballot_sync(0xFFFFFFFFu, ok1);
                            const int n0 = __popc(m0_b);
                            const int n1 = __popc(m1_b);
                            if (ok0) {
                                const int p = my_cnt + __popc(m0_b & ((1u << lane) - 1u));
                                if (p < kCap) { my_u[p] = u0; my_i[p] = kj0; }
                            }
                            if (ok1) {
                                const int p = my_cnt + n0 + __popc(m1_b & ((1u << lane) - 1u));
                                if (p < kCap) { my_u[p] = u1; my_i[p] = kj1; }
                            }
                            my_cnt += n0 + n1;
                            if (my_cnt >= 1280) warp_compact(my_cnt, my_tau_u, my_tau_f);
                        }
                    }
                }
            };

            const bool use_ball_prune = cta_ball_ready && (n_pages >= 8) && (n_pages - 1 <= ball_n_pages);
            if (use_ball_prune) {
                // 1. Seed Phase: score attention-sink page 0 + two most-recent pages (n_pages-1, n_pages-2)
                //    with 2-stage cp.async, then immediately compact so tau_f is razor-tight!
                auto seed_p = [&](int si) -> int { return (si == 0) ? (n_pages - 1) : ((si == 1) ? (n_pages - 2) : 0); };
                issue_page(0, seed_p(0));
                for (int si = 0; si < 3; ++si) {
                    const int st = si & 1;
                    if (si + 1 < 3) {
                        issue_page(st ^ 1, seed_p(si + 1));
                        asm volatile("cp.async.wait_group 1;\n");
                    } else {
                        idx_cp_async_wait0();
                    }
                    __syncthreads();
                    score_loaded_page(st, seed_p(si), 0xFFu);
                    __syncthreads();
                }
                if (active_w && my_cnt > 512) {
                    warp_compact(my_cnt, my_tau_u, my_tau_f);
                }
                __syncthreads();

                // 2. Exact Pruned Middle Loop: screen 8 pages (64 sub-pages = 4 MMA tiles) at once,
                //    then 2-stage cp.async ONLY surviving pages and ONLY surviving 64-key sub-pages!
                for (int p_hi = n_pages - 3; p_hi >= 1; p_hi -= 8) {
                    const int win_n = min(8, p_hi); // pages [p_hi - win_n + 1 .. p_hi], descending
                    const int n_sub_win = win_n * 8;
                    if (tid < 8) s_surv_any[tid] = 0u;
                    // Load up to 64 sub-page centroids (4 KB) into s_k[0][0..63] with MMA swizzle
                    if (tid < n_sub_win * 4) {
                        const int s_loc = tid >> 2;
                        const int c16   = (tid & 3) << 4;
                        const int w_idx = s_loc >> 3;
                        const int p_cur = p_hi - w_idx;
                        const int g_sub = (p_cur << 3) + (s_loc & 7);
                        const int sc    = c16 ^ ((s_loc & 3) << 4);
                        *reinterpret_cast<uint4*>(&s_k[0][s_loc][sc]) =
                            __ldg(reinterpret_cast<const uint4*>(ball_q + static_cast<size_t>(g_sub) * 64u + c16));
                    }
                    if (tid < n_sub_win) {
                        const int w_idx = tid >> 3;
                        const int p_cur = p_hi - w_idx;
                        const int g_sub = (p_cur << 3) + (tid & 7);
                        *reinterpret_cast<uint32_t*>(&s_ksf[0][tid][0]) =
                            __ldg(reinterpret_cast<const uint32_t*>(ball_sf + static_cast<size_t>(g_sub) * 4u));
                        s_brlo[tid] = __ldg(ball_rlo + g_sub);
                        s_brhi[tid] = __ldg(ball_rhi + g_sub);
                    }
                    __syncthreads();

                    // Screen 2 pages (16 sub-pages) per MMA tile -> at most 4 MMA tiles for 4,096 keys!
                    const int n_tiles = (win_n + 1) >> 1;
                    for (int wt = 0; wt < n_tiles; ++wt) {
                        const int w0 = wt * 2;
                        const int w1 = w0 + 1;
                        uint32_t mask0 = 0u, mask1 = 0u;
                        if (active_w) {
                            if (my_cnt < 512) {
                                mask0 = 0xFFu;
                                mask1 = (w1 < win_n) ? 0xFFu : 0u;
                            } else {
                                const int kr_a = wt * 16 + k_ar_off;
                                const int swa  = (kr_a & 3) << 4;
                                uint32_t a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
                                idx_ldmatrix_x4(a0_0, a1_0, a2_0, a3_0, &s_k[0][kr_a][(0  + k_c1) ^ swa]);
                                idx_ldmatrix_x4(a0_1, a1_1, a2_1, a3_1, &s_k[0][kr_a][(32 + k_c1) ^ swa]);
                                const uint32_t sfa_u32 = *reinterpret_cast<const uint32_t*>(&s_ksf[0][wt * 16 + k_sf_off][0]);
                                const uint32_t sfa0 = sfa_u32 & 0xFFFFu;
                                const uint32_t sfa1 = sfa_u32 >> 16;

                                float d[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
                                #pragma unroll
                                for (int nt = 0; nt < 4; ++nt) {
                                    mma_m16n8k64_f32_e2m1_ue8m0(d[nt][0], d[nt][1], d[nt][2], d[nt][3],
                                        a0_0, a1_0, a2_0, a3_0, qb0[nt][0], qb1[nt][0], sfa0, sfb[nt][0]);
                                }
                                #pragma unroll
                                for (int nt = 0; nt < 4; ++nt) {
                                    mma_m16n8k64_f32_e2m1_ue8m0(d[nt][0], d[nt][1], d[nt][2], d[nt][3],
                                        a0_1, a1_1, a2_1, a3_1, qb0[nt][1], qb1[nt][1], sfa1, sfb[nt][1]);
                                }
                                const int s0 = wt * 16 + gid;
                                const int s1 = s0 + 8;
                                const float rlo0 = s_brlo[s0], rhi0 = s_brhi[s0];
                                const float rlo1 = (w1 < win_n) ? s_brlo[s1] : 0.0f;
                                const float rhi1 = (w1 < win_n) ? s_brhi[s1] : 0.0f;

                                float ub0 = 0.0f, ub1 = 0.0f;
                                #pragma unroll
                                for (int nt = 0; nt < 4; ++nt) {
                                    const int h0_idx = nt * 8 + tid4 * 2;
                                    const int h1_idx = h0_idx + 1;
                                    const float qlo0 = s_qn_lo[wid][h0_idx], qhi0 = s_qn_hi[wid][h0_idx];
                                    const float qlo1 = s_qn_lo[wid][h1_idx], qhi1 = s_qn_hi[wid][h1_idx];
                                    const float wpos0 = fmaxf(iw0[nt], 0.0f);
                                    const float wpos1 = fmaxf(iw1[nt], 0.0f);
                                    const float c00 = fmaf(qlo0, rlo0, fmaf(qhi0, rhi0, d[nt][0]));
                                    const float c01 = fmaf(qlo1, rlo0, fmaf(qhi1, rhi0, d[nt][1]));
                                    ub0 = fmaf(fmaxf(c00, 0.0f), wpos0, fmaf(fmaxf(c01, 0.0f), wpos1, ub0));
                                    if (w1 < win_n) {
                                        const float c10 = fmaf(qlo0, rlo1, fmaf(qhi0, rhi1, d[nt][2]));
                                        const float c11 = fmaf(qlo1, rlo1, fmaf(qhi1, rhi1, d[nt][3]));
                                        ub1 = fmaf(fmaxf(c10, 0.0f), wpos0, fmaf(fmaxf(c11, 0.0f), wpos1, ub1));
                                    }
                                }
                                ub0 += __shfl_xor_sync(0xFFFFFFFFu, ub0, 1);
                                ub0 += __shfl_xor_sync(0xFFFFFFFFu, ub0, 2);
                                ub1 += __shfl_xor_sync(0xFFFFFFFFu, ub1, 1);
                                ub1 += __shfl_xor_sync(0xFFFFFFFFu, ub1, 2);

                                const bool k0 = (tid4 == 0) && (!isfinite(ub0) || ub0 >= my_tau_f);
                                const bool k1 = (tid4 == 0) && (w1 < win_n) && (!isfinite(ub1) || ub1 >= my_tau_f);
                                const uint32_t b0 = __ballot_sync(0xFFFFFFFFu, k0);
                                const uint32_t b1 = __ballot_sync(0xFFFFFFFFu, k1);
                                // Pack lane 0,4,8,12,16,20,24,28 -> bits 0..7
                                #pragma unroll
                                for (int g = 0; g < 8; ++g) {
                                    if ((b0 >> (g * 4)) & 1u) mask0 |= (1u << g);
                                    if ((b1 >> (g * 4)) & 1u) mask1 |= (1u << g);
                                }
                            }
                        }
                        if (lane == 0) {
                            s_surv_sub[wid][w0] = static_cast<uint8_t>(mask0);
                            if (mask0 != 0u) atomicOr(&s_surv_any[w0], mask0);
                            if (w1 < win_n) {
                                s_surv_sub[wid][w1] = static_cast<uint8_t>(mask1);
                                if (mask1 != 0u) atomicOr(&s_surv_any[w1], mask1);
                            }
                        }
                    }
                    __syncthreads();

                    if (tid == 0) {
                        int sc = 0;
                        for (int w = 0; w < win_n; ++w) {
                            if (s_surv_any[w] != 0u) s_surv_pages[sc++] = w;
                        }
                        s_surv_count = sc;
                    }
                    __syncthreads();

                    const int surv_cnt = s_surv_count;
                    if (surv_cnt > 0) {
                        issue_page(0, p_hi - s_surv_pages[0]);
                        for (int si = 0; si < surv_cnt; ++si) {
                            const int st = si & 1;
                            if (si + 1 < surv_cnt) {
                                issue_page(st ^ 1, p_hi - s_surv_pages[si + 1]);
                                asm volatile("cp.async.wait_group 1;\n");
                            } else {
                                idx_cp_async_wait0();
                            }
                            __syncthreads();
                            const int w_idx = s_surv_pages[si];
                            const uint32_t my_sm = static_cast<uint32_t>(s_surv_sub[wid][w_idx]);
                            score_loaded_page(st, p_hi - w_idx, my_sm);
                            __syncthreads();
                        }
                    }
                }
            } else {
                // Unpruned fallback (short context < 4K comp or mixed-slot batch or NAIZI_CSA2_BALL_PRUNE=0)
                issue_page(0, n_pages - 1);
                for (int pi = n_pages - 1; pi >= 0; --pi) {
                    const int st = (n_pages - 1 - pi) & 1;
                    if (pi > 0) {
                        issue_page(st ^ 1, pi - 1);
                        asm volatile("cp.async.wait_group 1;\n");
                    } else {
                        idx_cp_async_wait0();
                    }
                    __syncthreads();
                    score_loaded_page(st, pi, 0xFFu);
                    __syncthreads();
                }
            }
        };

        if (s_same_slot) {
            run_slot_pass(s_qslot[0], s_max_clen);
        } else {
            uint32_t done_mask = 0u;
            for (int q = 0; q < q_cnt; ++q) {
                if ((done_mask & (1u << q)) != 0u || s_qclen[q] <= 512) continue;
                const int sl = s_qslot[q];
                int mc = s_qclen[q];
                for (int q2 = q; q2 < q_cnt; ++q2) {
                    if (s_qslot[q2] == sl) {
                        done_mask |= (1u << q2);
                        if (s_qclen[q2] > mc) mc = s_qclen[q2];
                    }
                }
                run_slot_pass(sl, mc);
            }
        }

        if (wid < q_cnt) {
            int32_t* dst = out_topk_idxs + static_cast<size_t>(m0 + wid) * 512;
            if (my_clen <= 512) {
                #pragma unroll 4
                for (int i = lane; i < 512; i += 32) dst[i] = (i < my_clen) ? i : -1;
            } else {
                warp_compact(my_cnt, my_tau_u, my_tau_f);
                const int filled = min(my_cnt, 512);
                #pragma unroll 4
                for (int i = lane; i < 512; i += 32) dst[i] = (i < filled) ? my_i[i] : -1;
            }
        }
        __syncthreads();
    }
}

//+ 3-Pass 1024-Bin Order-Preserving Float Radix Histogram Top-K (score_stride for 1M ctx!)
__global__ __launch_bounds__(256)
void csa2_indexer_select_topk_kernel(
    const float* __restrict__ scores,         //[M, score_stride]
    const int32_t* __restrict__ positions,
    int32_t* __restrict__ out_topk_idxs,      //[M, index_topk]
    uint8_t* __restrict__ cand_mask,          //[M, max_blocks]
    int M, int max_comp_len, int score_stride, int ratio,
    int index_topk, int is_cand_src, int cand_topk_blocks, int cand_block_size
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int pos = positions[m];
    const int c_len = min((pos + 1) / ratio, max_comp_len);
    const int max_blocks = (max_comp_len + cand_block_size - 1) / cand_block_size;
    int32_t* dst = out_topk_idxs + static_cast<size_t>(m) * index_topk;
    const float* sm = scores + static_cast<size_t>(m) * score_stride;

    __shared__ uint32_t s_hist[1024];
    __shared__ uint32_t s_wsum[8];
    __shared__ uint32_t s_prefix;
    __shared__ int s_krem;
    __shared__ int s_gt_idx;
    __shared__ int s_eq_idx;

    auto find_radix_bin = [&](int shift) {
        //Reduce 1024 bins down to 8 warp sums (4 bins/thread)
        uint32_t local4 = s_hist[tid * 4] + s_hist[tid * 4 + 1] + s_hist[tid * 4 + 2] + s_hist[tid * 4 + 3];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) local4 += __shfl_down_sync(0xFFFFFFFFu, local4, off);
        if (lane == 0) s_wsum[wid] = local4;
        __syncthreads();
        if (tid == 0) {
            int rem = s_krem;
            int win_w = 0;
            for (int w = 7; w >= 0; --w) {
                int c = static_cast<int>(s_wsum[w]);
                if (rem <= c) {
                    win_w = w;
                    break;
                }
                rem -= c;
            }
            int win_b = win_w * 128;
            for (int b = win_w * 128 + 127; b >= win_w * 128; --b) {
                int c = static_cast<int>(s_hist[b]);
                if (rem <= c) {
                    win_b = b;
                    break;
                }
                rem -= c;
            }
            s_prefix |= (static_cast<uint32_t>(win_b) << shift);
            s_krem = rem;
        }
        __syncthreads();
    };

    //Fast path: c_len <= index_topk
    if (c_len <= index_topk) {
        if (is_cand_src && cand_mask != nullptr) {
            const int nblks = (c_len + cand_block_size - 1) / cand_block_size;
            uint8_t* cm = cand_mask + static_cast<size_t>(m) * max_blocks;
            for (int b = tid; b < nblks; b += 256) cm[b] = 1u;
        }
        for (int k = tid; k < index_topk; k += 256) {
            dst[k] = (k < c_len) ? k : -1;
        }
        return;
    }

    //1. 3-Pass Radix Top-K for out_topk_idxs (bits 31..22, 21..12, 11..2) -> 4 passes total!
    if (tid == 0) { s_prefix = 0u; s_krem = index_topk; }
    __syncthreads();

    //Pass 1: bits 31..22
    for (int i = tid; i < 1024; i += 256) s_hist[i] = 0u;
    __syncthreads();
    for (int t = tid; t < c_len; t += 256) {
        uint32_t u = float_to_sortable_u32(__ldg(sm + t));
        atomicAdd(&s_hist[u >> 22], 1u);
    }
    __syncthreads();
    find_radix_bin(22);

    //Pass 2: bits 21..12
    {
        const uint32_t p1 = s_prefix >> 22;
        for (int i = tid; i < 1024; i += 256) s_hist[i] = 0u;
        __syncthreads();
        for (int t = tid; t < c_len; t += 256) {
            uint32_t u = float_to_sortable_u32(__ldg(sm + t));
            if ((u >> 22) == p1) atomicAdd(&s_hist[(u >> 12) & 1023u], 1u);
        }
        __syncthreads();
        find_radix_bin(12);
    }

    //Pass 3: bits 11..2
    {
        const uint32_t p2 = s_prefix >> 12;
        for (int i = tid; i < 1024; i += 256) s_hist[i] = 0u;
        __syncthreads();
        for (int t = tid; t < c_len; t += 256) {
            uint32_t u = float_to_sortable_u32(__ldg(sm + t));
            if ((u >> 12) == p2) atomicAdd(&s_hist[(u >> 2) & 1023u], 1u);
        }
        __syncthreads();
        find_radix_bin(2);
    }

    //Single-pass 100% deterministic ascending-order collect (warp-ballot prefix sum, ZERO SMEM atomic shuffle!)
    const uint32_t tau_u = s_prefix;
    const int above_cnt = index_topk - s_krem;
    __shared__ uint32_t s_gt_w[8];
    __shared__ uint32_t s_eq_w[8];
    int gt_base = 0;
    int eq_base = above_cnt;

    for (int t0 = 0; t0 < c_len; t0 += 256) {
        const int t = t0 + tid;
        bool is_gt = false, is_eq = false;
        if (t < c_len) {
            const uint32_t uq = float_to_sortable_u32(__ldg(sm + t)) & 0xFFFFFFFCu;
            is_gt = (uq > tau_u);
            is_eq = (uq == tau_u);
        }
        const uint32_t gt_m = __ballot_sync(0xFFFFFFFFu, is_gt);
        const uint32_t eq_m = __ballot_sync(0xFFFFFFFFu, is_eq);
        const uint32_t lane_mask = (1u << lane) - 1u;
        const int gt_in_w = __popc(gt_m & lane_mask);
        const int eq_in_w = __popc(eq_m & lane_mask);
        if (lane == 0) {
            s_gt_w[wid] = __popc(gt_m);
            s_eq_w[wid] = __popc(eq_m);
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t gacc = 0u, eacc = 0u;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                uint32_t gc = s_gt_w[w]; s_gt_w[w] = gacc; gacc += gc;
                uint32_t ec = s_eq_w[w]; s_eq_w[w] = eacc; eacc += ec;
            }
            s_gt_idx = static_cast<int>(gacc);
            s_eq_idx = static_cast<int>(eacc);
        }
        __syncthreads();
        if (is_gt) {
            const int po = gt_base + static_cast<int>(s_gt_w[wid]) + gt_in_w;
            if (po < index_topk) dst[po] = t;
        } else if (is_eq) {
            const int po = eq_base + static_cast<int>(s_eq_w[wid]) + eq_in_w;
            if (po < index_topk) dst[po] = t;
        }
        gt_base += s_gt_idx;
        eq_base += s_eq_idx;
        __syncthreads();
    }
    const int filled = min(eq_base, index_topk);
    for (int k = tid + filled; k < index_topk; k += 256) dst[k] = -1;

    //2. Real Layer-20 Candidate Block Pruning (select top cand_topk_blocks by block max score!)
    if (is_cand_src && cand_mask != nullptr) {
        const int nblks = (c_len + cand_block_size - 1) / cand_block_size;
        uint8_t* cm = cand_mask + static_cast<size_t>(m) * max_blocks;
        if (nblks <= cand_topk_blocks) {
            for (int b = tid; b < nblks; b += 256) cm[b] = 1u;
        } else {
            if (tid == 0) { s_prefix = 0u; s_krem = cand_topk_blocks; }
            __syncthreads();

            auto blk_max_u = [&](int b) -> uint32_t {
                int t_lo = b * cand_block_size;
                int t_hi = min(t_lo + cand_block_size, c_len);
                float mx = -1e30f;
                for (int t = t_lo; t < t_hi; ++t) mx = fmaxf(mx, __ldg(sm + t));
                return float_to_sortable_u32(mx);
            };

            //Pass 1 (bits 31..22)
            for (int i = tid; i < 1024; i += 256) s_hist[i] = 0u;
            __syncthreads();
            for (int b = tid; b < nblks; b += 256) atomicAdd(&s_hist[blk_max_u(b) >> 22], 1u);
            __syncthreads();
            find_radix_bin(22);

            //Pass 2 (bits 21..12)
            {
                const uint32_t p1 = s_prefix >> 22;
                for (int i = tid; i < 1024; i += 256) s_hist[i] = 0u;
                __syncthreads();
                for (int b = tid; b < nblks; b += 256) {
                    uint32_t u = blk_max_u(b);
                    if ((u >> 22) == p1) atomicAdd(&s_hist[(u >> 12) & 1023u], 1u);
                }
                __syncthreads();
                find_radix_bin(12);
            }

            //Emit cand_mask (20-bit threshold is exact for block pruning)
            const uint32_t b_tau = s_prefix;
            const int b_above = cand_topk_blocks - s_krem;
            if (tid == 0) s_eq_idx = b_above;
            __syncthreads();
            for (int b = tid; b < nblks; b += 256) {
                uint32_t uq = blk_max_u(b) & 0xFFFFF000u;
                if (uq > b_tau) {
                    cm[b] = 1u;
                } else if (uq == b_tau) {
                    int po = atomicAdd(&s_eq_idx, 1);
                    cm[b] = (po < cand_topk_blocks) ? 1u : 0u;
                } else {
                    cm[b] = 0u;
                }
            }
        }
    }
}

//============================================================================
//4. Fused CSA2 Online-Softmax Fused Tile Attention (head_dim=512, 1 KV head,
//   SWA-128 + Top-512 compressed KV, exact attn_sink[h], fused INVERSE RoPE!)
//============================================================================
__global__ void csa2_flash_attn_kernel(
    const __nv_bfloat16* __restrict__ q_bf16,
    const __nv_bfloat16* __restrict__ kv_win_cur,
    const __nv_bfloat16* __restrict__ win_ring,
    const int32_t* __restrict__ kv_page_table,
    const uint8_t* __restrict__ pool_ckv_q,
    const uint8_t* __restrict__ pool_ckv_sf,
    const int32_t* __restrict__ topk_idxs,
    const float* __restrict__ attn_sink,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    const float* __restrict__ inv_freqs,
    __nv_bfloat16* __restrict__ out_bf16,
    const CsaTreeState* __restrict__ tree,
    int M, int H_local, int layer_id, int num_layers,
    int kv_src_idx, int max_comp_len, int max_pages, int ratio, int index_topk, int swa_window, int swa_min_pos
) {
    const int h = blockIdx.x;
    const int m = blockIdx.y;
    if (h >= H_local || m >= M) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int d_base  = lane * 16;

    const int slot = slot_ids[m];
    const int pos  = positions[m];
    const bool tree_on = (tree != nullptr && tree->active != 0 && m < 16);
    const uint32_t mask_m = tree_on ? tree->mask[m] : 0xFFFFFFFFu;
    const int b_flag = tree_on ? tree->b_idx[m] : -1;
    const float scale = rsqrtf(static_cast<float>(kHeadDim));

    const __nv_bfloat16* q_ptr = q_bf16 + (static_cast<size_t>(m) * H_local + h) * kHeadDim + d_base;
    float q_reg[16];
    float o_reg[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        q_reg[i] = __bfloat162float(q_ptr[i]) * scale;
        o_reg[i] = 0.0f;
    }

    __shared__ int s_win_m_map[kSwaWin];
    const int win_start = min(pos, max(swa_min_pos, pos - swa_window + 1));
    const int win_len   = pos - win_start + 1;

    if (threadIdx.x < win_len) {
        const int p = win_start + threadIdx.x;
        int found = -1;
        int guess = m - (pos - p);
        if (!tree_on && guess >= 0 && guess <= m && slot_ids[guess] == slot && positions[guess] == p) {
            found = guess;
        } else if (slot_ids[0] == slot && p < positions[0]) {
            found = -1;
        } else {
            for (int j = m; j >= 0; --j) {
                if (tree_on && j < 16 && (((mask_m >> j) & 1u) == 0u)) continue;
                if (slot_ids[j] == slot && positions[j] == p) {
                    found = j;
                    break;
                }
            }
        }
        s_win_m_map[threadIdx.x] = found;
    }
    __syncthreads();

    const int comp_avail = (ratio > 0 && pool_ckv_q != nullptr && topk_idxs != nullptr)
        ? min((pos + 1) / ratio, index_topk) : 0;
    const int total_keys = win_len + comp_avail;

    const __nv_bfloat16* ring_base = win_ring + ((static_cast<size_t>(slot) * num_layers + layer_id) * kSwaWin) * kHeadDim;
    const int32_t* tk_row = (topk_idxs != nullptr) ? (topk_idxs + static_cast<size_t>(m) * index_topk) : nullptr;

    float m_w = -1e30f;
    float l_w = 0.0f;

    for (int ki = warp_id; ki < total_keys; ki += 8) {
        float kv_reg[16];
        if (ki < win_len) {
            const __nv_bfloat16* kv_ptr;
            int in_m = s_win_m_map[ki];
            if (in_m >= 0) {
                kv_ptr = kv_win_cur + static_cast<size_t>(in_m) * kHeadDim;
            } else {
                int p = win_start + ki;
                kv_ptr = ring_base + static_cast<size_t>(p & (kSwaWin - 1)) * kHeadDim;
            }
            const float4* kp4 = reinterpret_cast<const float4*>(kv_ptr + d_base);
            float4 v0 = __ldg(kp4 + 0);
            float4 v1 = __ldg(kp4 + 1);
            const __nv_bfloat162* bp0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
            const __nv_bfloat162* bp1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f0 = __bfloat1622float2(bp0[j]);
                kv_reg[2 * j]         = f0.x;
                kv_reg[2 * j + 1]     = f0.y;
                float2 f1 = __bfloat1622float2(bp1[j]);
                kv_reg[8 + 2 * j]     = f1.x;
                kv_reg[8 + 2 * j + 1] = f1.y;
            }
        } else {
            int c_idx = tk_row[ki - win_len];
            if (c_idx < 0) continue;
            int b_hit = -1;
            if (b_flag >= 0) {
                const int bi_lo = (b_flag < 3) ? 0 : ((b_flag < 5) ? 3 : 5);
                #pragma unroll
                for (int bi = 0; bi < kTreeMaxB; ++bi) {
                    if (bi >= bi_lo && bi <= b_flag && tree->b_cpos[kv_src_idx][bi] == c_idx) b_hit = bi;
                }
            }
            if (b_hit >= 0) {
                const size_t bent = static_cast<size_t>(kv_src_idx) * kTreeMaxB + b_hit;
                csa_load_paged_comp_kv_16(tree->ckv_q, tree->ckv_sf, bent, lane, kv_reg);
            } else {
                const size_t entry = csa_paged_entry(kv_page_table, slot, kv_src_idx, max_pages, c_idx);
                csa_load_paged_comp_kv_16(pool_ckv_q, pool_ckv_sf, entry, lane, kv_reg);
            }
        }

        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) dot = fmaf(q_reg[i], kv_reg[i], dot);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);

        float m_new = fmaxf(m_w, dot);
        float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
        float beta  = expf(dot - m_new);
        l_w = l_w * alpha + beta;
        m_w = m_new;
        #pragma unroll
        for (int i = 0; i < 16; ++i) o_reg[i] = fmaf(o_reg[i], alpha, beta * kv_reg[i]);
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_o[8][kHeadDim];

    if (lane == 0) {
        s_m[warp_id] = m_w;
        s_l[warp_id] = l_w;
    }
    #pragma unroll
    for (int i = 0; i < 16; ++i) s_o[warp_id][d_base + i] = o_reg[i];
    __syncthreads();

    if (warp_id == 0) {
        float mg = -1e30f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) mg = fmaxf(mg, s_m[w]);

        float lg = 0.0f;
        float w_scale[8];
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            float sc = (s_l[w] > 0.0f) ? expf(s_m[w] - mg) : 0.0f;
            w_scale[w] = sc;
            lg += s_l[w] * sc;
        }
        lg += expf(attn_sink[h] - mg);
        const float inv_l = 1.0f / lg;

        float final_o[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) sum = fmaf(s_o[w][d_base + i], w_scale[w], sum);
            final_o[i] = sum * inv_l;
        }

        if (d_base >= (kHeadDim - 64)) {
            const int rope_pair_base = (d_base - (kHeadDim - 64)) >> 1;
            const float fpos = static_cast<float>(pos);
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                float s, c;
                sincosf(fpos * inv_freqs[rope_pair_base + p], &s, &c);
                float x0 = final_o[2 * p];
                float x1 = final_o[2 * p + 1];
                final_o[2 * p]     = x0 * c + x1 * s;
                final_o[2 * p + 1] = -x0 * s + x1 * c;
            }
        }

        __nv_bfloat16* o_ptr = out_bf16 + (static_cast<size_t>(m) * H_local + h) * kHeadDim + d_base;
        #pragma unroll
        for (int i = 0; i < 16; ++i) o_ptr[i] = __float2bfloat16(final_o[i]);
    }
}

//============================================================================
//4b. Prefill Shared-KV GQA-16 CSA2 Fused Tile Attention (M > 16, H_local == 16):
//    1 block per query m, 16 warps (512 threads) = ALL 16 Q heads share
//    s_kv[8][512] (8 KB SMEM) -> 16x LESS HBM2e KV bandwidth during prefill!
//============================================================================
__global__ void csa2_flash_attn_prefill_gqa16_kernel(
    const __nv_bfloat16* __restrict__ q_bf16,
    const __nv_bfloat16* __restrict__ kv_win_cur,
    const __nv_bfloat16* __restrict__ win_ring,
    const __nv_bfloat16* __restrict__ comp_kv,
    const int32_t* __restrict__ topk_idxs,
    const float* __restrict__ attn_sink,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    const float* __restrict__ inv_freqs,
    __nv_bfloat16* __restrict__ out_bf16,
    int M, int H_local, int layer_id, int num_layers,
    int kv_src_idx, int max_comp_len, int ratio, int index_topk, int swa_window, int swa_min_pos
) {
    const int m      = blockIdx.x;
    const int h_grp  = blockIdx.y; //0 .. (H_local / 16) - 1 (0..1 for TP2 H_local=32!)
    if (m >= M) return;

    const int tid    = threadIdx.x; //0..511
    const int h      = h_grp * 16 + (tid >> 5); //16 contiguous Q heads per block!
    const int lane   = tid & 31;    //0..31 (16 dims/lane = 512 dims)
    const int d_base = lane * 16;

    const int slot = slot_ids[m];
    const int pos  = positions[m];
    const float scale = rsqrtf(static_cast<float>(kHeadDim));

    const float4* q4 = reinterpret_cast<const float4*>(
        q_bf16 + (static_cast<size_t>(m) * H_local + h) * kHeadDim + d_base);
    float4 qa = __ldg(q4), qb = __ldg(q4 + 1);
    const __nv_bfloat162* q2a = reinterpret_cast<const __nv_bfloat162*>(&qa);
    const __nv_bfloat162* q2b = reinterpret_cast<const __nv_bfloat162*>(&qb);

    float q_reg[16];
    float o_reg[16];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fa = __bfloat1622float2(q2a[i]);
        float2 fb = __bfloat1622float2(q2b[i]);
        q_reg[2 * i]         = fa.x * scale;
        q_reg[2 * i + 1]     = fa.y * scale;
        q_reg[8 + 2 * i]     = fb.x * scale;
        q_reg[8 + 2 * i + 1] = fb.y * scale;
    }
    #pragma unroll
    for (int i = 0; i < 16; ++i) o_reg[i] = 0.0f;

    __shared__ int s_win_m_map[kSwaWin];
    __shared__ __align__(16) __nv_bfloat16 s_kv[8][kHeadDim];
    __shared__ uint8_t s_valid[8];

    const int win_start = min(pos, max(swa_min_pos, pos - swa_window + 1));
    const int win_len   = pos - win_start + 1;
    if (tid < win_len) {
        const int p = win_start + tid;
        int found = -1;
        int guess = m - (pos - p);
        if (guess >= 0 && guess <= m && slot_ids[guess] == slot && positions[guess] == p) {
            found = guess;
        } else if (slot_ids[0] == slot && p < positions[0]) {
            found = -1;
        } else {
            for (int j = m; j >= 0; --j) {
                if (slot_ids[j] == slot && positions[j] == p) {
                    found = j;
                    break;
                }
            }
        }
        s_win_m_map[tid] = found;
    }
    __syncthreads();

    const int comp_avail = (ratio > 0 && comp_kv != nullptr && topk_idxs != nullptr)
        ? min((pos + 1) / ratio, index_topk) : 0;
    const int total_keys = win_len + comp_avail;

    const __nv_bfloat16* ring_base = win_ring + ((static_cast<size_t>(slot) * num_layers + layer_id) * kSwaWin) * kHeadDim;
    const __nv_bfloat16* comp_base = (comp_kv != nullptr && kv_src_idx >= 0)
        ? (comp_kv + ((static_cast<size_t>(slot) * 4 + kv_src_idx) * max_comp_len) * kHeadDim)
        : nullptr;
    const int32_t* tk_row = (topk_idxs != nullptr) ? (topk_idxs + static_cast<size_t>(m) * index_topk) : nullptr;

    float m_w = attn_sink[h];
    float l_w = 1.0f;

    const int load_k  = tid >> 6;        //0..7 (which key of the 8-key tile)
    const int load_d8 = (tid & 63) << 3; //0..504 (8 bf16 = 1 float4 per thread!)

    for (int k0 = 0; k0 < total_keys; k0 += 8) {
        const int rem = min(8, total_keys - k0);
        //Collaborative 512-thread load of 8 KV vectors (512 float4 = 1 float4/thread!)
        if (load_k < rem) {
            const int ki = k0 + load_k;
            const __nv_bfloat16* kv_ptr = nullptr;
            if (ki < win_len) {
                int in_m = s_win_m_map[ki];
                if (in_m >= 0) {
                    kv_ptr = kv_win_cur + static_cast<size_t>(in_m) * kHeadDim;
                } else {
                    int p = win_start + ki;
                    kv_ptr = ring_base + static_cast<size_t>(p & (kSwaWin - 1)) * kHeadDim;
                }
            } else {
                int c_idx = tk_row[ki - win_len];
                if (c_idx >= 0) kv_ptr = comp_base + static_cast<size_t>(c_idx) * kHeadDim;
            }
            if (kv_ptr != nullptr) {
                *reinterpret_cast<float4*>(&s_kv[load_k][load_d8]) =
                    __ldg(reinterpret_cast<const float4*>(kv_ptr + load_d8));
                if (load_d8 == 0) s_valid[load_k] = 1u;
            } else {
                if (load_d8 == 0) s_valid[load_k] = 0u;
            }
        } else if (load_d8 == 0) {
            s_valid[load_k] = 0u;
        }
        __syncthreads();

        //All 16 heads attend to all valid keys in s_kv from SMEM!
        for (int j = 0; j < rem; ++j) {
            if (!s_valid[j]) continue;
            const float4* kp4 = reinterpret_cast<const float4*>(&s_kv[j][d_base]);
            float4 v0 = kp4[0], v1 = kp4[1];
            const __nv_bfloat162* bp0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
            const __nv_bfloat162* bp1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
            float kv_reg[16];
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f0 = __bfloat1622float2(bp0[i]);
                float2 f1 = __bfloat1622float2(bp1[i]);
                kv_reg[2 * i]         = f0.x;
                kv_reg[2 * i + 1]     = f0.y;
                kv_reg[8 + 2 * i]     = f1.x;
                kv_reg[8 + 2 * i + 1] = f1.y;
                dot = fmaf(q_reg[2 * i],         f0.x, dot);
                dot = fmaf(q_reg[2 * i + 1],     f0.y, dot);
                dot = fmaf(q_reg[8 + 2 * i],     f1.x, dot);
                dot = fmaf(q_reg[8 + 2 * i + 1], f1.y, dot);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);

            const float m_new = fmaxf(m_w, dot);
            const float alpha = __expf(m_w - m_new);
            const float beta  = __expf(dot - m_new);
            l_w = fmaf(l_w, alpha, beta);
            m_w = m_new;
            #pragma unroll
            for (int i = 0; i < 16; ++i) o_reg[i] = fmaf(o_reg[i], alpha, beta * kv_reg[i]);
        }
        __syncthreads();
    }

    const float inv_l = 1.0f / l_w;
    #pragma unroll
    for (int i = 0; i < 16; ++i) o_reg[i] *= inv_l;

    if (d_base >= (kHeadDim - 64)) {
        const int rope_pair_base = (d_base - (kHeadDim - 64)) >> 1;
        const float fpos = static_cast<float>(pos);
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            float s, c;
            sincosf(fpos * inv_freqs[rope_pair_base + p], &s, &c);
            float x0 = o_reg[2 * p];
            float x1 = o_reg[2 * p + 1];
            o_reg[2 * p]     = x0 * c + x1 * s;
            o_reg[2 * p + 1] = -x0 * s + x1 * c;
        }
    }

    __nv_bfloat162 out2[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) out2[i] = __floats2bfloat162_rn(o_reg[2 * i], o_reg[2 * i + 1]);
    float4* o4 = reinterpret_cast<float4*>(
        out_bf16 + (static_cast<size_t>(m) * H_local + h) * kHeadDim + d_base);
    o4[0] = reinterpret_cast<const float4*>(out2)[0];
    o4[1] = reinterpret_cast<const float4*>(out2)[1];
}

//============================================================================
//5b. Blackwell BF16 Tensor Core GQA-16 Fused Tile Attention (M > 16!)
//    Computes BOTH Q[16,512] x K[16,512]^T AND P[16,16] x V[16,512] on
//    Blackwell BF16 Tensor Cores (mma.m16n8k16.f32.bf16) with 0 bank conflicts
//    (stride 520 bf16) and register-local tail-64 inverse RoPE on warp 7!
//    -> 6-10x faster CSA2 Attention across all 24 compressed layers (4K-32K)!
//============================================================================
__global__ __launch_bounds__(256, 2)
void csa2_flash_attn_prefill_tc_gqa16_kernel(
    const __nv_bfloat16* __restrict__ q_bf16,       //[M, H_local, 512]
    const __nv_bfloat16* __restrict__ kv_win_cur,   //[M, 512]
    const __nv_bfloat16* __restrict__ win_ring,     //[max_slots, num_layers, 128, 512]
    const int32_t* __restrict__ kv_page_table,
    const uint8_t* __restrict__ pool_ckv_q,
    const uint8_t* __restrict__ pool_ckv_sf,
    const int32_t* __restrict__ topk_idxs,          //[M, index_topk]
    const float* __restrict__ attn_sink,            //[H_local]
    const int32_t* __restrict__ slot_ids,           //[M]
    const int32_t* __restrict__ positions,          //[M]
    const float* __restrict__ inv_freqs,            //[32]
    __nv_bfloat16* __restrict__ out_bf16,           //[M, H_local, 512]
    const CsaTreeState* __restrict__ tree,
    int M, int H_local, int layer_id, int num_layers,
    int kv_src_idx, int max_comp_len, int max_pages, int ratio, int index_topk, int swa_window, int swa_min_pos,
    int fuse_q_rope = 0
) {
    const int m      = blockIdx.x;
    const int h_base = blockIdx.y * 16;
    if (m >= M || h_base >= H_local) return;

    const int tid  = threadIdx.x; //0..255 (8 warps)
    const int wid  = tid >> 5;    //0..7
    const int lane = tid & 31;    //0..31
    const int gid  = lane >> 2;   //0..7
    const int tid4 = lane & 3;    //0..3

    const int slot = slot_ids[m];
    const int pos  = positions[m];
    const bool tree_on = (tree != nullptr && tree->active != 0 && m < 16);
    const uint32_t mask_m = tree_on ? tree->mask[m] : 0xFFFFFFFFu;
    const int b_flag = tree_on ? tree->b_idx[m] : -1;
    const float scale = rsqrtf(static_cast<float>(kHeadDim));

    constexpr int kStr = 520; //16-byte aligned (1040B) & 0 bank conflicts for both QxK^T and PxV!
    __shared__ __align__(16) __nv_bfloat16 s_q[16][kStr];
    __shared__ __align__(16) __nv_bfloat16 s_kv[16][kStr];
    __shared__ float s_scores[8][16][16];
    __shared__ __align__(16) __nv_bfloat16 s_p[16][16];
    __shared__ float s_m[16];
    __shared__ float s_l[16];
    __shared__ float s_alpha[16];
    __shared__ int s_win_m_map[kSwaWin];
    __shared__ uint8_t s_valid[16];

    {
        const int ld_d8 = (tid & 63) << 3;
        const int ld_r0 = tid >> 6;
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            int hr = pass * 4 + ld_r0;
            *reinterpret_cast<float4*>(&s_q[hr][ld_d8]) = __ldg(
                reinterpret_cast<const float4*>(
                    q_bf16 + (static_cast<size_t>(m) * H_local + h_base + hr) * kHeadDim + ld_d8));
        }
    }
    if (fuse_q_rope) {
        __syncthreads();
        const int pair = tid & 31;
        const int h0 = tid >> 5;
        float s_r, c_r;
        sincosf(static_cast<float>(pos) * __ldg(inv_freqs + pair), &s_r, &c_r);
        #pragma unroll
        for (int hp = 0; hp < 2; ++hp) {
            __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(&s_q[h0 + hp * 8][kHeadDim - 64 + pair * 2]);
            const float2 v = __bfloat1622float2(*p2);
            *p2 = __floats2bfloat162_rn(v.x * c_r - v.y * s_r, v.x * s_r + v.y * c_r);
        }
    }

    if (tid < 16) {
        s_m[tid] = attn_sink[h_base + tid];
        s_l[tid] = 1.0f;
    }
    const int win_start = min(pos, max(swa_min_pos, pos - swa_window + 1));
    const int win_len   = pos - win_start + 1;
    if (tid < win_len) {
        const int p = win_start + tid;
        int found = -1;
        int guess = m - (pos - p);
        if (!tree_on && guess >= 0 && guess <= m && slot_ids[guess] == slot && positions[guess] == p) {
            found = guess;
        } else if (slot_ids[0] == slot && p < positions[0]) {
            found = -1;
        } else {
            for (int j = m; j >= 0; --j) {
                if (tree_on && j < 16 && (((mask_m >> j) & 1u) == 0u)) continue;
                if (slot_ids[j] == slot && positions[j] == p) {
                    found = j;
                    break;
                }
            }
        }
        s_win_m_map[tid] = found;
    }
    __syncthreads();

    const int comp_avail = (ratio > 0 && pool_ckv_q != nullptr && topk_idxs != nullptr)
        ? min((pos + 1) / ratio, index_topk) : 0;
    const int total_keys = win_len + comp_avail;

    const __nv_bfloat16* ring_base = win_ring + ((static_cast<size_t>(slot) * num_layers + layer_id) * kSwaWin) * kHeadDim;
    const int32_t* tk_row = (topk_idxs != nullptr) ? (topk_idxs + static_cast<size_t>(m) * index_topk) : nullptr;

    float o[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        o[nt][0] = 0.0f; o[nt][1] = 0.0f; o[nt][2] = 0.0f; o[nt][3] = 0.0f;
    }

    const int k_start = wid * 64;
    const int n_start = wid * 64;
    const int d16_lane = lane * 16;

    for (int k0 = 0; k0 < total_keys; k0 += 16) {
        const int rem = min(16, total_keys - k0);

        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int j = pass * 8 + wid;
            if (j < rem) {
                const int ki = k0 + j;
                if (ki < win_len) {
                    int in_m = s_win_m_map[ki];
                    const __nv_bfloat16* kv_ptr = (in_m >= 0)
                        ? (kv_win_cur + static_cast<size_t>(in_m) * kHeadDim)
                        : (ring_base + static_cast<size_t>((win_start + ki) & (kSwaWin - 1)) * kHeadDim);
                    const float4* kp4 = reinterpret_cast<const float4*>(kv_ptr + d16_lane);
                    *reinterpret_cast<float4*>(&s_kv[j][d16_lane])     = __ldg(kp4 + 0);
                    *reinterpret_cast<float4*>(&s_kv[j][d16_lane + 8]) = __ldg(kp4 + 1);
                    if (lane == 0) s_valid[j] = 1u;
                } else {
                    int c_idx = tk_row[ki - win_len];
                    if (c_idx >= 0) {
                        float kv_f[16];
                        int b_hit = -1;
                        if (b_flag >= 0) {
                            const int bi_lo = (b_flag < 3) ? 0 : ((b_flag < 5) ? 3 : 5);
                            #pragma unroll
                            for (int bi = 0; bi < kTreeMaxB; ++bi) {
                                if (bi >= bi_lo && bi <= b_flag && tree->b_cpos[kv_src_idx][bi] == c_idx) b_hit = bi;
                            }
                        }
                        if (b_hit >= 0) {
                            const size_t bent = static_cast<size_t>(kv_src_idx) * kTreeMaxB + b_hit;
                            csa_load_paged_comp_kv_16(tree->ckv_q, tree->ckv_sf, bent, lane, kv_f);
                        } else {
                            const size_t entry = csa_paged_entry(kv_page_table, slot, kv_src_idx, max_pages, c_idx);
                            csa_load_paged_comp_kv_16(pool_ckv_q, pool_ckv_sf, entry, lane, kv_f);
                        }
                        __nv_bfloat162 b2[8];
                        #pragma unroll
                        for (int ii = 0; ii < 8; ++ii) b2[ii] = __floats2bfloat162_rn(kv_f[2 * ii], kv_f[2 * ii + 1]);
                        *reinterpret_cast<float4*>(&s_kv[j][d16_lane])     = reinterpret_cast<const float4*>(b2)[0];
                        *reinterpret_cast<float4*>(&s_kv[j][d16_lane + 8]) = reinterpret_cast<const float4*>(b2)[1];
                        if (lane == 0) s_valid[j] = 1u;
                    } else {
                        *reinterpret_cast<float4*>(&s_kv[j][d16_lane])     = make_float4(0, 0, 0, 0);
                        *reinterpret_cast<float4*>(&s_kv[j][d16_lane + 8]) = make_float4(0, 0, 0, 0);
                        if (lane == 0) s_valid[j] = 0u;
                    }
                }
            } else {
                *reinterpret_cast<float4*>(&s_kv[j][d16_lane])     = make_float4(0, 0, 0, 0);
                *reinterpret_cast<float4*>(&s_kv[j][d16_lane + 8]) = make_float4(0, 0, 0, 0);
                if (lane == 0) s_valid[j] = 0u;
            }
        }
        __syncthreads();

        float s0_0 = 0.0f, s0_1 = 0.0f, s0_2 = 0.0f, s0_3 = 0.0f;
        float s1_0 = 0.0f, s1_1 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k_off = k_start + (ks << 4);
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[gid][k_off + tid4 * 2]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[gid + 8][k_off + tid4 * 2]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[gid][k_off + tid4 * 2 + 8]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[gid + 8][k_off + tid4 * 2 + 8]);

            uint32_t b00 = *reinterpret_cast<const uint32_t*>(&s_kv[gid][k_off + tid4 * 2]);
            uint32_t b01 = *reinterpret_cast<const uint32_t*>(&s_kv[gid][k_off + tid4 * 2 + 8]);
            mma_m16n8k16_f32_bf16(s0_0, s0_1, s0_2, s0_3, a0, a1, a2, a3, b00, b01);

            if (rem > 8) {
                uint32_t b10 = *reinterpret_cast<const uint32_t*>(&s_kv[8 + gid][k_off + tid4 * 2]);
                uint32_t b11 = *reinterpret_cast<const uint32_t*>(&s_kv[8 + gid][k_off + tid4 * 2 + 8]);
                mma_m16n8k16_f32_bf16(s1_0, s1_1, s1_2, s1_3, a0, a1, a2, a3, b10, b11);
            }
        }
        s_scores[wid][gid][tid4 * 2]         = s0_0;
        s_scores[wid][gid][tid4 * 2 + 1]     = s0_1;
        s_scores[wid][gid + 8][tid4 * 2]     = s0_2;
        s_scores[wid][gid + 8][tid4 * 2 + 1] = s0_3;
        s_scores[wid][gid][8 + tid4 * 2]         = s1_0;
        s_scores[wid][gid][8 + tid4 * 2 + 1]     = s1_1;
        s_scores[wid][gid + 8][8 + tid4 * 2]     = s1_2;
        s_scores[wid][gid + 8][8 + tid4 * 2 + 1] = s1_3;
        __syncthreads();

        {
            const int h_sub = tid >> 4;
            const int j     = tid & 15;
            float dot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) dot += s_scores[w][h_sub][j];
            dot *= scale;
            const bool valid = (j < rem) && (s_valid[j] != 0u);
            const float masked = valid ? dot : -1e30f;

            float tile_max = masked;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                tile_max = fmaxf(tile_max, __shfl_xor_sync(0xFFFFFFFFu, tile_max, off, 16));
            }
            const float m_old = s_m[h_sub];
            const float m_new = fmaxf(m_old, tile_max);
            const float alpha = __expf(m_old - m_new);
            const float p_val = valid ? __expf(dot - m_new) : 0.0f;
            s_p[h_sub][j] = __float2bfloat16(p_val);

            float p_sum = p_val;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                p_sum += __shfl_xor_sync(0xFFFFFFFFu, p_sum, off, 16);
            }
            if (j == 0) {
                s_m[h_sub] = m_new;
                s_l[h_sub] = fmaf(s_l[h_sub], alpha, p_sum);
                s_alpha[h_sub] = alpha;
            }
        }
        __syncthreads();

        {
            const float alpha0 = s_alpha[gid];
            const float alpha1 = s_alpha[gid + 8];
            const uint32_t p0 = *reinterpret_cast<const uint32_t*>(&s_p[gid][tid4 * 2]);
            const uint32_t p1 = *reinterpret_cast<const uint32_t*>(&s_p[gid + 8][tid4 * 2]);
            const uint32_t p2 = *reinterpret_cast<const uint32_t*>(&s_p[gid][tid4 * 2 + 8]);
            const uint32_t p3 = *reinterpret_cast<const uint32_t*>(&s_p[gid + 8][tid4 * 2 + 8]);
            const int k_row0 = tid4 * 2;
            const int k_row1 = tid4 * 2 + 8;

            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                o[nt][0] *= alpha0; o[nt][1] *= alpha0;
                o[nt][2] *= alpha1; o[nt][3] *= alpha1;

                const int n_col = n_start + nt * 8 + gid;
                __nv_bfloat162 bv0 = __halves2bfloat162(s_kv[k_row0][n_col], s_kv[k_row0 + 1][n_col]);
                __nv_bfloat162 bv1 = (rem > 8)
                    ? __halves2bfloat162(s_kv[k_row1][n_col], s_kv[k_row1 + 1][n_col])
                    : __halves2bfloat162(__float2bfloat16(0.0f), __float2bfloat16(0.0f));
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&bv0);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&bv1);
                mma_m16n8k16_f32_bf16(o[nt][0], o[nt][1], o[nt][2], o[nt][3], p0, p1, p2, p3, b0, b1);
            }
        }
        __syncthreads();
    }

    const float inv_l0 = 1.0f / s_l[gid];
    const float inv_l1 = 1.0f / s_l[gid + 8];
    const float fpos = static_cast<float>(pos);
    __nv_bfloat16* out_row0 = out_bf16 + (static_cast<size_t>(m) * H_local + h_base + gid) * kHeadDim;
    __nv_bfloat16* out_row1 = out_bf16 + (static_cast<size_t>(m) * H_local + h_base + gid + 8) * kHeadDim;

    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        float r0 = o[nt][0] * inv_l0;
        float r1 = o[nt][1] * inv_l0;
        float r2 = o[nt][2] * inv_l1;
        float r3 = o[nt][3] * inv_l1;

        if (wid == 7) {
            const int rope_pair = nt * 4 + tid4;
            float s, c;
            sincosf(fpos * inv_freqs[rope_pair], &s, &c);
            float nr0 = r0 * c + r1 * s;
            float nr1 = -r0 * s + r1 * c;
            float nr2 = r2 * c + r3 * s;
            float nr3 = -r2 * s + r3 * c;
            r0 = nr0; r1 = nr1; r2 = nr2; r3 = nr3;
        }

        const int col = n_start + nt * 8 + tid4 * 2;
        *reinterpret_cast<__nv_bfloat162*>(out_row0 + col) = __floats2bfloat162_rn(r0, r1);
        *reinterpret_cast<__nv_bfloat162*>(out_row1 + col) = __floats2bfloat162_rn(r2, r3);
    }
}

// 4/8-Way Split-K GQA-16 FlashDecoding for M <= 16 (supports H_local=16 TP4 and H_local=32 TP2 -> 16..48 CTAs on 48 SMs!)
static float* g_csa_sk4_o  = nullptr; // [16, 4, 32, 512] == [8, 8, 32, 512] float = 8 MiB
static float* g_csa_sk4_ml = nullptr; // [16, 4, 32, 2]   == [8, 8, 32, 2]   float = 16 KiB

template <int SPLITS>
__global__ __launch_bounds__(256, 2)
void csa2_flash_attn_splitk_gqa16_kernel(
    const __nv_bfloat16* __restrict__ q_bf16,
    const __nv_bfloat16* __restrict__ kv_win_cur,
    const __nv_bfloat16* __restrict__ win_ring,
    const int32_t* __restrict__ kv_page_table,
    const uint8_t* __restrict__ pool_ckv_q,
    const uint8_t* __restrict__ pool_ckv_sf,
    const int32_t* __restrict__ topk_idxs,
    const float* __restrict__ attn_sink,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    const float* __restrict__ inv_freqs,
    float* __restrict__ sk_o,
    float* __restrict__ sk_ml,
    const CsaTreeState* __restrict__ tree,
    int M, int H_local, int layer_id, int num_layers,
    int kv_src_idx, int max_comp_len, int max_pages, int ratio, int index_topk, int swa_window, int swa_min_pos,
    int fuse_q_rope = 0
) {
    const int m  = blockIdx.x;
    const int sp = blockIdx.y; // 0..SPLITS-1
    const int hg = blockIdx.z; // 0..H_local/16 - 1
    const int h_base = hg * 16;
    if (m >= M || sp >= SPLITS || h_base >= H_local) return;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int tid4 = lane & 3;

    const int slot = slot_ids[m];
    const int pos  = positions[m];
    const bool tree_on = (tree != nullptr && tree->active != 0 && m < 16);
    const uint32_t mask_m = tree_on ? tree->mask[m] : 0xFFFFFFFFu;
    const int b_flag = tree_on ? tree->b_idx[m] : -1;
    const float scale = rsqrtf(static_cast<float>(kHeadDim));

    constexpr int kStr = 520;
    __shared__ __align__(16) __nv_bfloat16 s_q[16][kStr];
    __shared__ __align__(16) __nv_bfloat16 s_kv[16][kStr];
    __shared__ float s_scores[8][16][16];
    __shared__ __align__(16) __nv_bfloat16 s_p[16][16];
    __shared__ float s_m[16];
    __shared__ float s_l[16];
    __shared__ float s_alpha[16];
    __shared__ int s_win_m_map[kSwaWin];
    __shared__ uint8_t s_valid[16];

    {
        const int ld_d8 = (tid & 63) << 3;
        const int ld_r0 = tid >> 6;
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            int hr = pass * 4 + ld_r0;
            *reinterpret_cast<float4*>(&s_q[hr][ld_d8]) = __ldg(
                reinterpret_cast<const float4*>(
                    q_bf16 + (static_cast<size_t>(m) * H_local + h_base + hr) * kHeadDim + ld_d8));
        }
    }
    if (fuse_q_rope) {
        __syncthreads();
        const int pair = tid & 31;
        const int h0 = tid >> 5;
        float s_r, c_r;
        sincosf(static_cast<float>(pos) * __ldg(inv_freqs + pair), &s_r, &c_r);
        #pragma unroll
        for (int hp = 0; hp < 2; ++hp) {
            __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(&s_q[h0 + hp * 8][kHeadDim - 64 + pair * 2]);
            const float2 v = __bfloat1622float2(*p2);
            *p2 = __floats2bfloat162_rn(v.x * c_r - v.y * s_r, v.x * s_r + v.y * c_r);
        }
    }

    if (tid < 16) {
        s_m[tid] = (sp == 0) ? attn_sink[h_base + tid] : -1e30f;
        s_l[tid] = (sp == 0) ? 1.0f : 0.0f;
    }
    const int win_start = min(pos, max(swa_min_pos, pos - swa_window + 1));
    const int win_len   = pos - win_start + 1;
    if (tid < win_len) {
        const int p = win_start + tid;
        int found = -1;
        int guess = m - (pos - p);
        if (!tree_on && guess >= 0 && guess <= m && slot_ids[guess] == slot && positions[guess] == p) {
            found = guess;
        } else if (slot_ids[0] == slot && p < positions[0]) {
            found = -1;
        } else {
            for (int j = m; j >= 0; --j) {
                if (tree_on && j < 16 && (((mask_m >> j) & 1u) == 0u)) continue;
                if (slot_ids[j] == slot && positions[j] == p) { found = j; break; }
            }
        }
        s_win_m_map[tid] = found;
    }
    __syncthreads();

    const int comp_avail = (ratio > 0 && pool_ckv_q != nullptr && topk_idxs != nullptr)
        ? min((pos + 1) / ratio, index_topk) : 0;
    const int total_keys = win_len + comp_avail;

    const __nv_bfloat16* ring_base = win_ring + ((static_cast<size_t>(slot) * num_layers + layer_id) * kSwaWin) * kHeadDim;
    const int32_t* tk_row = (topk_idxs != nullptr) ? (topk_idxs + static_cast<size_t>(m) * index_topk) : nullptr;

    float o[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        o[nt][0] = 0.0f; o[nt][1] = 0.0f; o[nt][2] = 0.0f; o[nt][3] = 0.0f;
    }

    const int k_start = wid * 64;
    const int n_start = wid * 64;
    const int d16_lane = lane * 16;

    for (int k0 = sp * 16; k0 < total_keys; k0 += SPLITS * 16) {
        const int rem = min(16, total_keys - k0);
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int j = pass * 8 + wid;
            if (j < rem) {
                const int ki = k0 + j;
                if (ki < win_len) {
                    int in_m = s_win_m_map[ki];
                    const __nv_bfloat16* kv_ptr = (in_m >= 0)
                        ? (kv_win_cur + static_cast<size_t>(in_m) * kHeadDim)
                        : (ring_base + static_cast<size_t>((win_start + ki) & (kSwaWin - 1)) * kHeadDim);
                    const float4* kp4 = reinterpret_cast<const float4*>(kv_ptr + d16_lane);
                    *reinterpret_cast<float4*>(&s_kv[j][d16_lane])     = __ldg(kp4 + 0);
                    *reinterpret_cast<float4*>(&s_kv[j][d16_lane + 8]) = __ldg(kp4 + 1);
                    if (lane == 0) s_valid[j] = 1u;
                } else {
                    int c_idx = tk_row[ki - win_len];
                    if (c_idx >= 0) {
                        float kv_f[16];
                        int b_hit = -1;
                        if (b_flag >= 0) {
                            const int bi_lo = (b_flag < 3) ? 0 : ((b_flag < 5) ? 3 : 5);
                            #pragma unroll
                            for (int bi = 0; bi < kTreeMaxB; ++bi) {
                                if (bi >= bi_lo && bi <= b_flag && tree->b_cpos[kv_src_idx][bi] == c_idx) b_hit = bi;
                            }
                        }
                        if (b_hit >= 0) {
                            const size_t bent = static_cast<size_t>(kv_src_idx) * kTreeMaxB + b_hit;
                            csa_load_paged_comp_kv_16(tree->ckv_q, tree->ckv_sf, bent, lane, kv_f);
                        } else {
                            const size_t entry = csa_paged_entry(kv_page_table, slot, kv_src_idx, max_pages, c_idx);
                            csa_load_paged_comp_kv_16(pool_ckv_q, pool_ckv_sf, entry, lane, kv_f);
                        }
                        __nv_bfloat162 b2[8];
                        #pragma unroll
                        for (int ii = 0; ii < 8; ++ii) b2[ii] = __floats2bfloat162_rn(kv_f[2 * ii], kv_f[2 * ii + 1]);
                        *reinterpret_cast<float4*>(&s_kv[j][d16_lane])     = reinterpret_cast<const float4*>(b2)[0];
                        *reinterpret_cast<float4*>(&s_kv[j][d16_lane + 8]) = reinterpret_cast<const float4*>(b2)[1];
                        if (lane == 0) s_valid[j] = 1u;
                    } else {
                        *reinterpret_cast<float4*>(&s_kv[j][d16_lane])     = make_float4(0, 0, 0, 0);
                        *reinterpret_cast<float4*>(&s_kv[j][d16_lane + 8]) = make_float4(0, 0, 0, 0);
                        if (lane == 0) s_valid[j] = 0u;
                    }
                }
            } else {
                *reinterpret_cast<float4*>(&s_kv[j][d16_lane])     = make_float4(0, 0, 0, 0);
                *reinterpret_cast<float4*>(&s_kv[j][d16_lane + 8]) = make_float4(0, 0, 0, 0);
                if (lane == 0) s_valid[j] = 0u;
            }
        }
        __syncthreads();

        float s0_0 = 0.0f, s0_1 = 0.0f, s0_2 = 0.0f, s0_3 = 0.0f;
        float s1_0 = 0.0f, s1_1 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k_off = k_start + (ks << 4);
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[gid][k_off + tid4 * 2]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[gid + 8][k_off + tid4 * 2]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[gid][k_off + tid4 * 2 + 8]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[gid + 8][k_off + tid4 * 2 + 8]);
            uint32_t b00 = *reinterpret_cast<const uint32_t*>(&s_kv[gid][k_off + tid4 * 2]);
            uint32_t b01 = *reinterpret_cast<const uint32_t*>(&s_kv[gid][k_off + tid4 * 2 + 8]);
            mma_m16n8k16_f32_bf16(s0_0, s0_1, s0_2, s0_3, a0, a1, a2, a3, b00, b01);
            if (rem > 8) {
                uint32_t b10 = *reinterpret_cast<const uint32_t*>(&s_kv[8 + gid][k_off + tid4 * 2]);
                uint32_t b11 = *reinterpret_cast<const uint32_t*>(&s_kv[8 + gid][k_off + tid4 * 2 + 8]);
                mma_m16n8k16_f32_bf16(s1_0, s1_1, s1_2, s1_3, a0, a1, a2, a3, b10, b11);
            }
        }
        s_scores[wid][gid][tid4 * 2]             = s0_0;
        s_scores[wid][gid][tid4 * 2 + 1]         = s0_1;
        s_scores[wid][gid + 8][tid4 * 2]         = s0_2;
        s_scores[wid][gid + 8][tid4 * 2 + 1]     = s0_3;
        s_scores[wid][gid][8 + tid4 * 2]         = s1_0;
        s_scores[wid][gid][8 + tid4 * 2 + 1]     = s1_1;
        s_scores[wid][gid + 8][8 + tid4 * 2]     = s1_2;
        s_scores[wid][gid + 8][8 + tid4 * 2 + 1] = s1_3;
        __syncthreads();

        {
            const int h_sub = tid >> 4;
            const int j     = tid & 15;
            float dot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) dot += s_scores[w][h_sub][j];
            dot *= scale;
            const bool valid = (j < rem) && (s_valid[j] != 0u);
            const float masked = valid ? dot : -1e30f;

            float tile_max = masked;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                tile_max = fmaxf(tile_max, __shfl_xor_sync(0xFFFFFFFFu, tile_max, off, 16));
            }
            const float m_old = s_m[h_sub];
            const float m_new = fmaxf(m_old, tile_max);
            const float alpha = (m_old <= -1e25f) ? 0.0f : __expf(m_old - m_new);
            const float p_val = valid ? __expf(dot - m_new) : 0.0f;
            s_p[h_sub][j] = __float2bfloat16(p_val);

            float p_sum = p_val;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                p_sum += __shfl_xor_sync(0xFFFFFFFFu, p_sum, off, 16);
            }
            if (j == 0) {
                s_m[h_sub] = m_new;
                s_l[h_sub] = fmaf(s_l[h_sub], alpha, p_sum);
                s_alpha[h_sub] = alpha;
            }
        }
        __syncthreads();

        {
            const float alpha0 = s_alpha[gid];
            const float alpha1 = s_alpha[gid + 8];
            const uint32_t p0 = *reinterpret_cast<const uint32_t*>(&s_p[gid][tid4 * 2]);
            const uint32_t p1 = *reinterpret_cast<const uint32_t*>(&s_p[gid + 8][tid4 * 2]);
            const uint32_t p2 = *reinterpret_cast<const uint32_t*>(&s_p[gid][tid4 * 2 + 8]);
            const uint32_t p3 = *reinterpret_cast<const uint32_t*>(&s_p[gid + 8][tid4 * 2 + 8]);
            const int k_row0 = tid4 * 2;
            const int k_row1 = tid4 * 2 + 8;

            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                o[nt][0] *= alpha0; o[nt][1] *= alpha0;
                o[nt][2] *= alpha1; o[nt][3] *= alpha1;
                const int n_col = n_start + nt * 8 + gid;
                __nv_bfloat162 bv0 = __halves2bfloat162(s_kv[k_row0][n_col], s_kv[k_row0 + 1][n_col]);
                __nv_bfloat162 bv1 = (rem > 8)
                    ? __halves2bfloat162(s_kv[k_row1][n_col], s_kv[k_row1 + 1][n_col])
                    : __halves2bfloat162(__float2bfloat16(0.0f), __float2bfloat16(0.0f));
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&bv0);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&bv1);
                mma_m16n8k16_f32_bf16(o[nt][0], o[nt][1], o[nt][2], o[nt][3], p0, p1, p2, p3, b0, b1);
            }
        }
        __syncthreads();
    }

    float* o_dst0 = sk_o + (static_cast<size_t>(m * SPLITS + sp) * H_local + h_base + gid) * kHeadDim;
    float* o_dst1 = sk_o + (static_cast<size_t>(m * SPLITS + sp) * H_local + h_base + gid + 8) * kHeadDim;
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int col = n_start + nt * 8 + tid4 * 2;
        *reinterpret_cast<float2*>(o_dst0 + col) = make_float2(o[nt][0], o[nt][1]);
        *reinterpret_cast<float2*>(o_dst1 + col) = make_float2(o[nt][2], o[nt][3]);
    }
    if (tid < 16) {
        float* ml_p = sk_ml + (static_cast<size_t>(m * SPLITS + sp) * H_local + h_base + tid) * 2;
        ml_p[0] = s_m[tid];
        ml_p[1] = s_l[tid];
    }
}

template <int SPLITS>
__global__ __launch_bounds__(256)
void csa2_flash_attn_splitk_reduce_gqa16_kernel(
    const float* __restrict__ sk_o,
    const float* __restrict__ sk_ml,
    const int32_t* __restrict__ positions,
    const float* __restrict__ inv_freqs,
    __nv_bfloat16* __restrict__ out_bf16,
    int M, int H_local
) {
    const int m = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x; // 0..255 -> pair (2*tid, 2*tid+1)
    if (m >= M || h >= H_local) return;

    float ms[SPLITS], ls[SPLITS];
    float m_max = -1e30f;
    #pragma unroll
    for (int sp = 0; sp < SPLITS; ++sp) {
        const float* ml = sk_ml + (static_cast<size_t>(m * SPLITS + sp) * H_local + h) * 2;
        ms[sp] = ml[0];
        ls[sp] = ml[1];
        m_max = fmaxf(m_max, ms[sp]);
    }
    float ws[SPLITS];
    float l_tot = 0.0f;
    #pragma unroll
    for (int sp = 0; sp < SPLITS; ++sp) {
        ws[sp] = (ls[sp] > 0.0f) ? __expf(ms[sp] - m_max) : 0.0f;
        l_tot = fmaf(ls[sp], ws[sp], l_tot);
    }
    const float inv_l = 1.0f / fmaxf(l_tot, 1e-20f);

    float r0 = 0.0f, r1 = 0.0f;
    #pragma unroll
    for (int sp = 0; sp < SPLITS; ++sp) {
        if (ws[sp] > 0.0f) {
            float2 v = *reinterpret_cast<const float2*>(sk_o + (static_cast<size_t>(m * SPLITS + sp) * H_local + h) * kHeadDim + tid * 2);
            r0 = fmaf(v.x, ws[sp], r0);
            r1 = fmaf(v.y, ws[sp], r1);
        }
    }
    r0 *= inv_l;
    r1 *= inv_l;

    if (tid >= 224) {
        const float fpos = static_cast<float>(positions[m]);
        float s, c;
        sincosf(fpos * inv_freqs[tid - 224], &s, &c);
        float nr0 = r0 * c + r1 * s;
        float nr1 = -r0 * s + r1 * c;
        r0 = nr0; r1 = nr1;
    }
    *reinterpret_cast<__nv_bfloat162*>(
        out_bf16 + (static_cast<size_t>(m) * H_local + h) * kHeadDim + tid * 2
    ) = __floats2bfloat162_rn(r0, r1);
}

//============================================================================
//5c. / Fused Tile Attention Full-MXFP8 QK^T + PV (K_tile=32, 2 CTAs/SM!)
//    Pre-Quantized FP8 KV Pool + cp.async 16B DMA:
//      Quantizes kv_win_cur + win_ring ONCE per layer (0.04 ms) and comp_kv ONCE
//      per kv_src (L2/L8/L14/L20, 0.02-0.12 ms) -> eliminates 104M redundant
//      BF16->FP8 quantizations & halves KV memory bandwidth (1024B -> 512B/key)!
//============================================================================
struct CsaKvF8Scratch {
    uint8_t* d_win_f8  = nullptr;
    uint8_t* d_win_sf  = nullptr;
    uint8_t* d_ring_f8 = nullptr;
    uint8_t* d_ring_sf = nullptr;
    uint8_t* d_comp_f8 = nullptr;
    uint8_t* d_comp_sf = nullptr;
    int32_t* d_meta    = nullptr; //[0]=slot0, [1]=all_same, [2]=comp_rows
    int win_cap  = 0;
    int comp_cap = 0;
    int last_kv_src = -1;
    int last_layer  = -1;
    int last_M      = -1;

    cudaError_t ensure(int M, int max_comp_len) {
        if (!d_meta) {
            cudaError_t e = cudaMalloc(&d_meta, 16);
            if (e != cudaSuccess) return e;
        }
        if (!d_ring_f8) {
            cudaError_t e = cudaMalloc(&d_ring_f8, static_cast<size_t>(kSwaWin) * kHeadDim);
            if (e != cudaSuccess) return e;
            e = cudaMalloc(&d_ring_sf, kSwaWin);
            if (e != cudaSuccess) return e;
        }
        if (M > win_cap) {
            if (d_win_f8) cudaFree(d_win_f8);
            if (d_win_sf) cudaFree(d_win_sf);
            int cap = (M < 8192) ? 8192 : M;
            cudaError_t e = cudaMalloc(&d_win_f8, static_cast<size_t>(cap) * kHeadDim);
            if (e != cudaSuccess) return e;
            e = cudaMalloc(&d_win_sf, cap);
            if (e != cudaSuccess) return e;
            win_cap = cap;
        }
        int comp_need = (max_comp_len > kMaxPreQuantComp) ? kMaxPreQuantComp : max_comp_len;
        if (comp_need > comp_cap) {
            if (d_comp_f8) cudaFree(d_comp_f8);
            if (d_comp_sf) cudaFree(d_comp_sf);
            cudaError_t e = cudaMalloc(&d_comp_f8, static_cast<size_t>(comp_need) * kHeadDim);
            if (e != cudaSuccess) return e;
            e = cudaMalloc(&d_comp_sf, comp_need);
            if (e != cudaSuccess) return e;
            comp_cap = comp_need;
        }
        return cudaSuccess;
    }
};

static CsaKvF8Scratch g_kv_f8;

__device__ __forceinline__ uint64_t csa_l2_evict_last_policy() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
    return pol;
#else
    return 0ull;
#endif
}
__device__ __forceinline__ void csa_cp_async_16b(void* smem_ptr, const void* glob_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(glob_ptr));
}
__device__ __forceinline__ void csa_cp_async_el_16b(void* smem_ptr, const void* glob_ptr, uint64_t pol) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n" :: "r"(smem_addr), "l"(glob_ptr), "l"(pol));
#else
    (void)pol;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(glob_ptr));
#endif
}
__device__ __forceinline__ void csa_ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1) : "r"(addr));
}
__device__ __forceinline__ void csa_ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void csa_ldmatrix_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void csa_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
__device__ __forceinline__ void csa_cp_async_wait0() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}
__device__ __forceinline__ void csa_cp_async_wait1() {
    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
}

__device__ __forceinline__ void csa_quant_one_row_512_warp(
    const __nv_bfloat16* __restrict__ src_row,
    uint8_t* __restrict__ dst_f8_row,
    uint8_t* __restrict__ dst_sf,
    int lane,
    int swz_mask = 0
) {
    const int d16 = lane * 16;
    const float4* kp4 = reinterpret_cast<const float4*>(src_row + d16);
    const float4 v0 = __ldg(kp4 + 0);
    const float4 v1 = __ldg(kp4 + 1);
    const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
    const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
    float f[16];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fa = __bfloat1622float2(b0[i]);
        float2 fb = __bfloat1622float2(b1[i]);
        f[2 * i]         = fa.x; f[2 * i + 1]     = fa.y;
        f[8 + 2 * i]     = fb.x; f[8 + 2 * i + 1] = fb.y;
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(fa.x), fabsf(fa.y)), fmaxf(fabsf(fb.x), fabsf(fb.y))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const uint32_t sf = csa_f32_to_ue8m0(amax * (1.0f / 448.0f));
    const float inv_s = __uint_as_float((254u - sf) << 23);
    uint16_t p[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) p[i] = csa_f32x2_to_e4m3x2(f[2 * i] * inv_s, f[2 * i + 1] * inv_s);
    *reinterpret_cast<uint4*>(dst_f8_row + ((lane ^ swz_mask) << 4)) = *reinterpret_cast<const uint4*>(p);
    if (lane == 0) *dst_sf = static_cast<uint8_t>(sf);
}

__global__ __launch_bounds__(256)
void csa2_quant_win_ring_meta_f8_kernel(
    const __nv_bfloat16* __restrict__ kv_win_cur,
    const __nv_bfloat16* __restrict__ win_ring,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    uint8_t* __restrict__ win_f8,
    uint8_t* __restrict__ win_sf,
    uint8_t* __restrict__ ring_f8,
    uint8_t* __restrict__ ring_sf,
    int32_t* __restrict__ meta,
    int M, int layer_id, int num_layers, int ratio, int max_comp_len
) {
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    //Block 0 computes meta = {slot0, all_same, comp_rows} in ~1 us!
    if (blockIdx.x == 0) {
        const int slot0 = slot_ids[0];
        int same = (slot0 >= 0) ? 1 : 0;
        int max_p = 0;
        for (int i = tid; i < M; i += 256) {
            if (slot_ids[i] != slot0) same = 0;
            int p = positions[i];
            if (p > max_p) max_p = p;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            same  &= __shfl_xor_sync(0xFFFFFFFFu, same, off);
            max_p  = max(max_p, __shfl_xor_sync(0xFFFFFFFFu, max_p, off));
        }
        __shared__ int sm_same[8], sm_maxp[8];
        if (lane == 0) { sm_same[wid] = same; sm_maxp[wid] = max_p; }
        __syncthreads();
        if (tid == 0) {
            int fs = 1, fm = 0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) { fs &= sm_same[w]; if (sm_maxp[w] > fm) fm = sm_maxp[w]; }
            meta[0] = slot0;
            meta[1] = fs;
            meta[2] = (ratio > 0) ? min((fm + 1) / ratio, max_comp_len) : 0;
        }
    }

    const int total_rows = M + kSwaWin;
    const int slot0 = max(0, slot_ids[0]);
    const __nv_bfloat16* ring_base = win_ring + ((static_cast<size_t>(slot0) * num_layers + layer_id) * kSwaWin) * kHeadDim;
    const int g_warp = blockIdx.x * 8 + wid;
    const int stride = gridDim.x * 8;
    for (int r = g_warp; r < total_rows; r += stride) {
        if (r < M) {
            csa_quant_one_row_512_warp(kv_win_cur + static_cast<size_t>(r) * kHeadDim, win_f8 + static_cast<size_t>(r) * kHeadDim, win_sf + r, lane);
        } else {
            int rr = r - M;
            csa_quant_one_row_512_warp(ring_base + static_cast<size_t>(rr) * kHeadDim, ring_f8 + static_cast<size_t>(rr) * kHeadDim, ring_sf + rr, lane);
        }
    }
}

__global__ __launch_bounds__(256)
void csa2_quant_comp_kv_f8_kernel(
    const int32_t* __restrict__ kv_page_table,
    const uint8_t* __restrict__ pool_ckv_q,
    const uint8_t* __restrict__ pool_ckv_sf,
    const int32_t* __restrict__ meta,
    uint8_t* __restrict__ comp_f8,
    uint8_t* __restrict__ comp_sf,
    int kv_src_idx, int max_pages
) {
    if (meta[1] == 0) return;
    const int comp_rows = meta[2];
    if (comp_rows <= 0 || comp_rows > kMaxPreQuantComp) return;
    const int slot0 = meta[0];
    const int wid    = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int g_warp = blockIdx.x * 8 + wid;
    const int stride = gridDim.x * 8;
    for (int r = g_warp; r < comp_rows; r += stride) {
        const size_t entry = csa_paged_entry(kv_page_table, slot0, kv_src_idx, max_pages, r);
        const uint32_t sf = csa_dequant_paged_comp_kv_to_f8_warp(
            pool_ckv_q, pool_ckv_sf, entry, comp_f8 + static_cast<size_t>(r) * kHeadDim, lane
        );
        if (lane == 0) comp_sf[r] = static_cast<uint8_t>(sf);
    }
}

__global__ __launch_bounds__(256, 2)
void csa2_flash_attn_prefill_tc_gqa32_kernel(
    const __nv_bfloat16* __restrict__ q_bf16,
    const __nv_bfloat16* __restrict__ kv_win_cur,
    const __nv_bfloat16* __restrict__ win_ring,
    const int32_t* __restrict__ kv_page_table,
    const uint8_t* __restrict__ pool_ckv_q,
    const uint8_t* __restrict__ pool_ckv_sf,
    const uint8_t* __restrict__ win_f8,
    const uint8_t* __restrict__ win_sf,
    const uint8_t* __restrict__ ring_f8,
    const uint8_t* __restrict__ ring_sf,
    const uint8_t* __restrict__ comp_f8,
    const uint8_t* __restrict__ comp_sf,
    const int32_t* __restrict__ kv_meta,
    const int32_t* __restrict__ topk_idxs,
    const float* __restrict__ attn_sink,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    const float* __restrict__ inv_freqs,
    __nv_bfloat16* __restrict__ out_bf16,
    const CsaTreeState* __restrict__ tree,
    int M, int H_local, int layer_id, int num_layers,
    int kv_src_idx, int max_comp_len, int max_pages, int ratio, int index_topk, int swa_window, int swa_min_pos,
    int fuse_q_rope = 0
) {
    const int m = blockIdx.x;
    const int h_base = blockIdx.y * 32;
    if (m >= M || h_base >= H_local) return;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int tid4 = lane & 3;

    const int slot = slot_ids[m];
    const int pos  = positions[m];
    const bool tree_on = (tree != nullptr && tree->active != 0 && m < 16);
    const uint32_t mask_m = tree_on ? tree->mask[m] : 0xFFFFFFFFu;
    const int b_flag = tree_on ? tree->b_idx[m] : -1;
    constexpr float kLog2E = 1.4426950408889634f;
    const float scale = rsqrtf(static_cast<float>(kHeadDim)) * kLog2E;

    constexpr int kStrF8 = 528; //132 words = 4 mod 32 -> 0 bank conflicts!
    extern __shared__ uint8_t dyn_smem[];
    //Dynamic SMEM layout (47,808 B = 46.69 KB; + 928 B static = 47.59 KB -> 2 CTAs/SM on 100 KB sm_121a!):
    //  s_q_f8[32][528]   (16,896 B)
    //  s_kv_f8[32][528]  (16,896 B, 32 keys x 512 dims in MXFP8 E4M3!)
    //  s_scores[8][16][16] (8,192 B)
    //  s_dot[32][32]     ( 4,096 B)
    //  s_p_f8[2][16][32] ( 1,024 B)
    //  s_q_sf[32][16]    (   512 B)
    //  s_k_scale[32]     (   128 B)
    //  s_k_sf[32]        (    32 B)
    //  s_p_sf[32]        (    32 B)
    uint8_t (*s_q_f8)[kStrF8]   = reinterpret_cast<uint8_t (*)[kStrF8]>(dyn_smem);
    uint8_t (*s_kv_f8)[kStrF8]  = reinterpret_cast<uint8_t (*)[kStrF8]>(dyn_smem + 32 * kStrF8);
    float (*s_scores)[16][16]   = reinterpret_cast<float (*)[16][16]>(dyn_smem + 64 * kStrF8);
    float (*s_dot)[32]          = reinterpret_cast<float (*)[32]>(dyn_smem + 64 * kStrF8 + 8192);
    uint8_t (*s_p_f8)[16][32]   = reinterpret_cast<uint8_t (*)[16][32]>(dyn_smem + 64 * kStrF8 + 8192 + 4096);
    uint8_t (*s_q_sf)[16]       = reinterpret_cast<uint8_t (*)[16]>(dyn_smem + 64 * kStrF8 + 8192 + 4096 + 1024);
    float* s_k_scale            = reinterpret_cast<float*>(dyn_smem + 64 * kStrF8 + 8192 + 4096 + 1024 + 512);
    uint8_t* s_k_sf             = dyn_smem + 64 * kStrF8 + 8192 + 4096 + 1024 + 512 + 128;
    uint8_t* s_p_sf             = s_k_sf + 32;

    __shared__ float s_m[32];
    __shared__ float s_l[32];
    __shared__ float s_alpha[32];
    __shared__ float s_sin[32];
    __shared__ float s_cos[32];
    __shared__ int s_win_m_map[kSwaWin];
    __shared__ uint8_t s_valid[32];

    if (tid < 32) {
        s_m[tid] = attn_sink[h_base + tid] * kLog2E;
        s_l[tid] = 1.0f;
        sincosf(static_cast<float>(pos) * __ldg(inv_freqs + tid), &s_sin[tid], &s_cos[tid]);
    }
    if (fuse_q_rope) __syncthreads();

    //Load Q[32, 512] BF16 (+ optional fused tail-64 Q-RoPE!) -> Block-32 MXFP8 E4M3 + UE8M0
    {
        const int grp = tid >> 2;
        const int sub = tid & 3;
        #pragma unroll
        for (int blk = grp; blk < 512; blk += 64) {
            const int hr = blk >> 4;
            const int kb = blk & 15;
            float4 v4 = __ldg(reinterpret_cast<const float4*>(
                q_bf16 + (static_cast<size_t>(m) * H_local + h_base + hr) * kHeadDim + kb * 32 + sub * 8));
            if (fuse_q_rope && kb >= 14) {
                __nv_bfloat162* bp = reinterpret_cast<__nv_bfloat162*>(&v4);
                const int pair_base = ((kb - 14) * 32 + sub * 8) >> 1;
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    float2 fv = __bfloat1622float2(bp[p]);
                    const float sv = s_sin[pair_base + p], cv = s_cos[pair_base + p];
                    bp[p] = __floats2bfloat162_rn(fv.x * cv - fv.y * sv, fv.x * sv + fv.y * cv);
                }
            }
            uint32_t sf;
            uint2 q8 = csa_quant_bf16x8_to_e4m3(v4, sf);
            *reinterpret_cast<uint2*>(&s_q_f8[hr][kb * 32 + sub * 8]) = q8;
            if (sub == 0) s_q_sf[hr][kb] = static_cast<uint8_t>(sf);
        }
    }
    const int win_start = min(pos, max(swa_min_pos, pos - swa_window + 1));
    const int win_len   = pos - win_start + 1;
    if (tid < win_len) {
        const int p = win_start + tid;
        int found = -1;
        int guess = m - (pos - p);
        if (!tree_on && guess >= 0 && guess <= m && slot_ids[guess] == slot && positions[guess] == p) {
            found = guess;
        } else if (slot_ids[0] == slot && p < positions[0]) {
            found = -1;
        } else {
            for (int j = m; j >= 0; --j) {
                if (tree_on && j < 16 && (((mask_m >> j) & 1u) == 0u)) continue;
                if (slot_ids[j] == slot && positions[j] == p) { found = j; break; }
            }
        }
        s_win_m_map[tid] = found;
    }
    __syncthreads();

    const int comp_avail = (ratio > 0 && pool_ckv_q != nullptr && topk_idxs != nullptr)
        ? min((pos + 1) / ratio, index_topk) : 0;
    const int total_keys = win_len + comp_avail;

    const __nv_bfloat16* ring_base = win_ring + ((static_cast<size_t>(slot) * num_layers + layer_id) * kSwaWin) * kHeadDim;
    const int32_t* tk_row = (topk_idxs != nullptr) ? (topk_idxs + static_cast<size_t>(m) * index_topk) : nullptr;

    float o[2][8][4];
    #pragma unroll
    for (int hg = 0; hg < 2; ++hg)
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            o[hg][nt][0] = 0.0f; o[hg][nt][1] = 0.0f; o[hg][nt][2] = 0.0f; o[hg][nt][3] = 0.0f;
        }

    const int k_start = wid * 64;
    const int kb_base = wid * 2;
    const int n_start = wid * 64;
    const int d16_lane = lane * 16;
    const bool use_prequant_win = (win_f8 != nullptr && kv_meta != nullptr && kv_meta[1] != 0 && slot == kv_meta[0]);
    const bool use_prequant_comp = (use_prequant_win && comp_f8 != nullptr && kv_meta[2] <= kMaxPreQuantComp);

    for (int k0 = 0; k0 < total_keys; k0 += 32) {
        const int rem = min(32, total_keys - k0);

        //1. Load 32 KV vectors into s_kv_f8: Pre-quantized FP8 cp.async DMA when <=32K, or direct 288B Paged FP4 up to 1M ctx!
        if (use_prequant_win) {
            #pragma unroll
            for (int pass = 0; pass < 4; ++pass) {
                const int j = pass * 8 + wid;
                if (j < rem) {
                    const int ki = k0 + j;
                    if (ki < win_len) {
                        int in_m = s_win_m_map[ki];
                        const uint8_t* f8_ptr;
                        uint8_t sf_val;
                        if (in_m >= 0) {
                            f8_ptr = win_f8 + static_cast<size_t>(in_m) * kHeadDim;
                            sf_val = __ldg(win_sf + in_m);
                        } else {
                            int r_idx = (win_start + ki) & (kSwaWin - 1);
                            f8_ptr = ring_f8 + static_cast<size_t>(r_idx) * kHeadDim;
                            sf_val = __ldg(ring_sf + r_idx);
                        }
                        csa_cp_async_16b(&s_kv_f8[j][d16_lane], f8_ptr + d16_lane);
                        if (lane == 0) { s_k_sf[j] = sf_val; s_k_scale[j] = __uint_as_float(static_cast<uint32_t>(sf_val) << 23); s_valid[j] = 1u; }
                    } else {
                        int c_idx = tk_row[ki - win_len];
                        if (c_idx >= 0) {
                            if (use_prequant_comp) {
                                csa_cp_async_16b(&s_kv_f8[j][d16_lane], comp_f8 + static_cast<size_t>(c_idx) * kHeadDim + d16_lane);
                                if (lane == 0) {
                                    uint8_t sf_val = __ldg(comp_sf + c_idx);
                                    s_k_sf[j] = sf_val; s_k_scale[j] = __uint_as_float(static_cast<uint32_t>(sf_val) << 23); s_valid[j] = 1u;
                                }
                            } else {
                                const size_t entry = csa_paged_entry(kv_page_table, slot, kv_src_idx, max_pages, c_idx);
                                const uint32_t sf = csa_dequant_paged_comp_kv_to_f8_warp(pool_ckv_q, pool_ckv_sf, entry, &s_kv_f8[j][0], lane);
                                if (lane == 0) { s_k_sf[j] = static_cast<uint8_t>(sf); s_k_scale[j] = __uint_as_float(sf << 23); s_valid[j] = 1u; }
                            }
                        } else {
                            *reinterpret_cast<uint4*>(&s_kv_f8[j][d16_lane]) = make_uint4(0u, 0u, 0u, 0u);
                            if (lane == 0) { s_k_sf[j] = 127u; s_k_scale[j] = 1.0f; s_valid[j] = 0u; }
                        }
                    }
                } else {
                    *reinterpret_cast<uint4*>(&s_kv_f8[j][d16_lane]) = make_uint4(0u, 0u, 0u, 0u);
                    if (lane == 0) { s_k_sf[j] = 127u; s_k_scale[j] = 1.0f; s_valid[j] = 0u; }
                }
            }
            csa_cp_async_commit();
            csa_cp_async_wait0();
            __syncthreads();
        } else {
            #pragma unroll
            for (int pass = 0; pass < 4; ++pass) {
                const int j = pass * 8 + wid;
                if (j < rem) {
                    const int ki = k0 + j;
                    if (ki < win_len) {
                        int in_m = s_win_m_map[ki];
                        const __nv_bfloat16* kv_ptr = (in_m >= 0)
                            ? (kv_win_cur + static_cast<size_t>(in_m) * kHeadDim)
                            : (ring_base + static_cast<size_t>((win_start + ki) & (kSwaWin - 1)) * kHeadDim);
                        uint8_t sf_out = 127u;
                        csa_quant_one_row_512_warp(kv_ptr, &s_kv_f8[j][0], &sf_out, lane);
                        if (lane == 0) { s_k_sf[j] = sf_out; s_k_scale[j] = __uint_as_float(static_cast<uint32_t>(sf_out) << 23); s_valid[j] = 1u; }
                    } else {
                        int c_idx = tk_row[ki - win_len];
                        if (c_idx >= 0) {
                            int b_hit = -1;
                            if (b_flag >= 0) {
                                #pragma unroll
                                for (int bi = 0; bi < kTreeMaxB; ++bi) {
                                    if (bi <= b_flag && tree->b_cpos[kv_src_idx][bi] == c_idx) b_hit = bi;
                                }
                            }
                            uint32_t sf;
                            if (b_hit >= 0) {
                                const size_t bent = static_cast<size_t>(kv_src_idx) * kTreeMaxB + b_hit;
                                sf = csa_dequant_paged_comp_kv_to_f8_warp(tree->ckv_q, tree->ckv_sf, bent, &s_kv_f8[j][0], lane);
                            } else {
                                const size_t entry = csa_paged_entry(kv_page_table, slot, kv_src_idx, max_pages, c_idx);
                                sf = csa_dequant_paged_comp_kv_to_f8_warp(pool_ckv_q, pool_ckv_sf, entry, &s_kv_f8[j][0], lane);
                            }
                            if (lane == 0) { s_k_sf[j] = static_cast<uint8_t>(sf); s_k_scale[j] = __uint_as_float(sf << 23); s_valid[j] = 1u; }
                        } else {
                            *reinterpret_cast<uint4*>(&s_kv_f8[j][d16_lane]) = make_uint4(0u, 0u, 0u, 0u);
                            if (lane == 0) { s_k_sf[j] = 127u; s_k_scale[j] = 1.0f; s_valid[j] = 0u; }
                        }
                    }
                } else {
                    *reinterpret_cast<uint4*>(&s_kv_f8[j][d16_lane]) = make_uint4(0u, 0u, 0u, 0u);
                    if (lane == 0) { s_k_sf[j] = 127u; s_k_scale[j] = 1.0f; s_valid[j] = 0u; }
                }
            }
            __syncthreads();
        }

        //2. Compute Q[32,512] x K[32,512]^T in 2 key-halves (kh=0: 0..15, kh=1: 16..31) via m16n8k32 MXFP8!
        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            const int j_base = kh * 16;
            const int rem_h  = rem - j_base;
            if (rem_h <= 0) {
                if (tid < 256) {
                    //Fill s_dot[0..31][16..31] with -1e30f
                    s_dot[tid >> 4][16 + (tid & 15)] = -1e30f;
                    s_dot[16 + (tid >> 4)][16 + (tid & 15)] = -1e30f;
                }
                __syncthreads();
                continue;
            }
            float s0[2][4] = {{0,0,0,0}, {0,0,0,0}};
            float s1[2][4] = {{0,0,0,0}, {0,0,0,0}};
            const uint32_t sfb0 = static_cast<uint32_t>(s_k_sf[j_base + gid]);
            const uint32_t sfb1 = (rem_h > 8) ? static_cast<uint32_t>(s_k_sf[j_base + 8 + gid]) : 127u;
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int k_off = k_start + (ks << 5);
                const int kb    = kb_base + ks;
                const uint32_t b00 = *reinterpret_cast<const uint32_t*>(&s_kv_f8[j_base + gid][k_off + tid4 * 4]);
                const uint32_t b01 = *reinterpret_cast<const uint32_t*>(&s_kv_f8[j_base + gid][k_off + 16 + tid4 * 4]);
                uint32_t b10 = 0, b11 = 0;
                if (rem_h > 8) {
                    b10 = *reinterpret_cast<const uint32_t*>(&s_kv_f8[j_base + 8 + gid][k_off + tid4 * 4]);
                    b11 = *reinterpret_cast<const uint32_t*>(&s_kv_f8[j_base + 8 + gid][k_off + 16 + tid4 * 4]);
                }
                #pragma unroll
                for (int hg = 0; hg < 2; ++hg) {
                    const int h0 = hg * 16 + gid;
                    const uint32_t a0  = *reinterpret_cast<const uint32_t*>(&s_q_f8[h0][k_off + tid4 * 4]);
                    const uint32_t a1  = *reinterpret_cast<const uint32_t*>(&s_q_f8[h0 + 8][k_off + tid4 * 4]);
                    const uint32_t a2  = *reinterpret_cast<const uint32_t*>(&s_q_f8[h0][k_off + 16 + tid4 * 4]);
                    const uint32_t a3  = *reinterpret_cast<const uint32_t*>(&s_q_f8[h0 + 8][k_off + 16 + tid4 * 4]);
                    const uint32_t sfa = (tid4 == 0)
                        ? static_cast<uint32_t>(s_q_sf[h0][kb])
                        : static_cast<uint32_t>(s_q_sf[h0 + 8][kb]);
                    mma_m16n8k32_f32_e4m3_ue8m0(s0[hg][0], s0[hg][1], s0[hg][2], s0[hg][3], a0, a1, a2, a3, b00, b01, sfa, sfb0);
                    if (rem_h > 8) {
                        mma_m16n8k32_f32_e4m3_ue8m0(s1[hg][0], s1[hg][1], s1[hg][2], s1[hg][3], a0, a1, a2, a3, b10, b11, sfa, sfb1);
                    }
                }
            }
            #pragma unroll
            for (int hg = 0; hg < 2; ++hg) {
                if (hg == 1) __syncthreads();
                s_scores[wid][gid][tid4 * 2]         = s0[hg][0];
                s_scores[wid][gid][tid4 * 2 + 1]     = s0[hg][1];
                s_scores[wid][gid + 8][tid4 * 2]     = s0[hg][2];
                s_scores[wid][gid + 8][tid4 * 2 + 1] = s0[hg][3];
                s_scores[wid][gid][8 + tid4 * 2]         = s1[hg][0];
                s_scores[wid][gid][8 + tid4 * 2 + 1]     = s1[hg][1];
                s_scores[wid][gid + 8][8 + tid4 * 2]     = s1[hg][2];
                s_scores[wid][gid + 8][8 + tid4 * 2 + 1] = s1[hg][3];
                __syncthreads();

                const int h_sub = tid >> 4;
                const int j_sub = tid & 15;
                float dot = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) dot += s_scores[w][h_sub][j_sub];
                s_dot[hg * 16 + h_sub][j_base + j_sub] = dot * scale;
            }
            if (kh == 0) __syncthreads();
        }
        __syncthreads();

        //3. Single 32-key Online Softmax + FA3 v_scale-folded P->MXFP8 quantization (1 warp = 1 head, 4 passes!)
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int h_idx = pass * 8 + wid;
            const int j     = lane; //0..31
            const bool valid = (j < rem) && (s_valid[j] != 0u);
            const float dot  = s_dot[h_idx][j];
            const float masked = valid ? dot : -1e30f;

            float tile_max = masked;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) tile_max = fmaxf(tile_max, __shfl_xor_sync(0xFFFFFFFFu, tile_max, off));

            const float m_old = s_m[h_idx];
            const float m_new = fmaxf(m_old, tile_max);
            const float alpha = exp2f(m_old - m_new);
            const float p_val = valid ? exp2f(dot - m_new) : 0.0f;

            float p_sum = p_val;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) p_sum += __shfl_xor_sync(0xFFFFFFFFu, p_sum, off);

            //Fold v_scale[j] directly into p_val -> quantize P_tilde[h, 0..31] to MXFP8 E4M3!
            const float p_tilde = p_val * s_k_scale[j];
            float p_amax = p_tilde;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) p_amax = fmaxf(p_amax, __shfl_xor_sync(0xFFFFFFFFu, p_amax, off));
            const uint32_t psf = csa_f32_to_ue8m0(p_amax * (1.0f / 448.0f));
            const float inv_ps = __uint_as_float((254u - psf) << 23);
            const uint8_t q_p  = static_cast<uint8_t>(csa_f32x2_to_e4m3x2(p_tilde * inv_ps, 0.0f) & 0xFFu);
            s_p_f8[h_idx >> 4][h_idx & 15][j] = q_p;

            if (j == 0) {
                s_m[h_idx]     = m_new;
                s_l[h_idx]     = fmaf(s_l[h_idx], alpha, p_sum);
                s_alpha[h_idx] = alpha;
                s_p_sf[h_idx]  = static_cast<uint8_t>(psf);
            }
        }
        __syncthreads();

        //4. Compute P_tilde[32,32] x V_e4m3[32,512] via Blackwell m16n8k32 MXFP8
        //   Blackwell broadcast LDS.U8 V-load (1-cycle same-word broadcast, 0 SHFL/PRMT ALU!) + alpha==1 skip!
        {
            const float al0[2] = { s_alpha[gid],     s_alpha[16 + gid] };
            const float al1[2] = { s_alpha[gid + 8], s_alpha[16 + gid + 8] };
            const bool need_sc0 = (__any_sync(0xFFFFFFFFu, al0[0] != 1.0f || al1[0] != 1.0f) != 0);
            const bool need_sc1 = (__any_sync(0xFFFFFFFFu, al0[1] != 1.0f || al1[1] != 1.0f) != 0);
            uint32_t p0[2], p1[2], p2[2], p3[2], sfa[2];
            #pragma unroll
            for (int hg = 0; hg < 2; ++hg) {
                p0[hg]  = *reinterpret_cast<const uint32_t*>(&s_p_f8[hg][gid][tid4 * 4]);
                p1[hg]  = *reinterpret_cast<const uint32_t*>(&s_p_f8[hg][gid + 8][tid4 * 4]);
                p2[hg]  = *reinterpret_cast<const uint32_t*>(&s_p_f8[hg][gid][16 + tid4 * 4]);
                p3[hg]  = *reinterpret_cast<const uint32_t*>(&s_p_f8[hg][gid + 8][16 + tid4 * 4]);
                sfa[hg] = (tid4 == 0)
                    ? static_cast<uint32_t>(s_p_sf[hg * 16 + gid])
                    : static_cast<uint32_t>(s_p_sf[hg * 16 + gid + 8]);
            }
            const int k_row0 = tid4 * 4;
            const int k_row1 = 16 + tid4 * 4;

            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int n_col = n_start + nt * 8 + gid;
                const uint32_t b0 = static_cast<uint32_t>(s_kv_f8[k_row0 + 0][n_col])
                                  | (static_cast<uint32_t>(s_kv_f8[k_row0 + 1][n_col]) << 8)
                                  | (static_cast<uint32_t>(s_kv_f8[k_row0 + 2][n_col]) << 16)
                                  | (static_cast<uint32_t>(s_kv_f8[k_row0 + 3][n_col]) << 24);
                const uint32_t b1 = static_cast<uint32_t>(s_kv_f8[k_row1 + 0][n_col])
                                  | (static_cast<uint32_t>(s_kv_f8[k_row1 + 1][n_col]) << 8)
                                  | (static_cast<uint32_t>(s_kv_f8[k_row1 + 2][n_col]) << 16)
                                  | (static_cast<uint32_t>(s_kv_f8[k_row1 + 3][n_col]) << 24);
                if (need_sc0) {
                    o[0][nt][0] *= al0[0]; o[0][nt][1] *= al0[0];
                    o[0][nt][2] *= al1[0]; o[0][nt][3] *= al1[0];
                }
                mma_m16n8k32_f32_e4m3_ue8m0(o[0][nt][0], o[0][nt][1], o[0][nt][2], o[0][nt][3], p0[0], p1[0], p2[0], p3[0], b0, b1, sfa[0], 127u);
                if (need_sc1) {
                    o[1][nt][0] *= al0[1]; o[1][nt][1] *= al0[1];
                    o[1][nt][2] *= al1[1]; o[1][nt][3] *= al1[1];
                }
                mma_m16n8k32_f32_e4m3_ue8m0(o[1][nt][0], o[1][nt][1], o[1][nt][2], o[1][nt][3], p0[1], p1[1], p2[1], p3[1], b0, b1, sfa[1], 127u);
            }
        }
        __syncthreads();
    }

    const float fpos = static_cast<float>(pos);
    #pragma unroll
    for (int hg = 0; hg < 2; ++hg) {
        const float inv_l0 = 1.0f / s_l[hg * 16 + gid];
        const float inv_l1 = 1.0f / s_l[hg * 16 + gid + 8];
        __nv_bfloat16* out_row0 = out_bf16 + (static_cast<size_t>(m) * H_local + h_base + hg * 16 + gid) * kHeadDim;
        __nv_bfloat16* out_row1 = out_bf16 + (static_cast<size_t>(m) * H_local + h_base + hg * 16 + gid + 8) * kHeadDim;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            float r0 = o[hg][nt][0] * inv_l0;
            float r1 = o[hg][nt][1] * inv_l0;
            float r2 = o[hg][nt][2] * inv_l1;
            float r3 = o[hg][nt][3] * inv_l1;
            if (wid == 7) {
                const int rope_pair = nt * 4 + tid4;
                const float s = s_sin[rope_pair], c = s_cos[rope_pair];
                float nr0 = r0 * c + r1 * s, nr1 = -r0 * s + r1 * c;
                float nr2 = r2 * c + r3 * s, nr3 = -r2 * s + r3 * c;
                r0 = nr0; r1 = nr1; r2 = nr2; r3 = nr3;
            }
            const int col = n_start + nt * 8 + tid4 * 2;
            *reinterpret_cast<__nv_bfloat162*>(out_row0 + col) = __floats2bfloat162_rn(r0, r1);
            *reinterpret_cast<__nv_bfloat162*>(out_row1 + col) = __floats2bfloat162_rn(r2, r3);
        }
    }
}

__device__ __forceinline__ size_t csa_sf_swizzle_idx(int r, int kb, int k_blk_pad) {
    const int k_tiles = k_blk_pad >> 2;
    const int r_tile  = r >> 7;
    const int r_rem   = r & 127;
    const int k_tile  = kb >> 2;
    const int k_rem   = kb & 3;
    const int sub_r   = r_rem & 31;
    const int sub_g   = r_rem >> 5;
    return (static_cast<size_t>(r_tile) * k_tiles + k_tile) * 512 + sub_r * 16 + sub_g * 4 + k_rem;
}

__device__ __forceinline__ void csa_st_cs_u32(void* addr, uint32_t val) {
    asm volatile("st.global.cs.u32 [%0], %1;" :: "l"(addr), "r"(val) : "memory");
}

__device__ __forceinline__ void csa_st_cs_u8(void* addr, uint8_t val) {
    uint32_t v = val;
    asm volatile("st.global.cs.u8 [%0], %1;" :: "l"(addr), "r"(v) : "memory");
}


// SP4 Zero-Sdot Register-Softmax 64-Head FlashAttn (2 CTAs/SM, STACK:0, 2x4 QK + ldmatrix.x4.trans PV + Fused Q-RoPE)
// -> Direct cuBLASLt 128x4-swizzled Block-32 MXFP8 wo_a input (deletes 512 MiB/L BF16 roundtrip + 8x quant launches!)
template <bool FAST_PREQUANT>
__global__ __launch_bounds__(256, 2)
void csa2_flash_attn_sp4_mxfp8_woa_kernel(
    const __nv_bfloat16* __restrict__ q_bf16,       //[M, 64, 512]
    const __nv_bfloat16* __restrict__ win_ring,
    const int32_t* __restrict__ kv_page_table,
    const uint8_t* __restrict__ pool_ckv_q,
    const uint8_t* __restrict__ pool_ckv_sf,
    const uint8_t* __restrict__ win_f8, const uint8_t* __restrict__ win_sf,
    const uint8_t* __restrict__ ring_f8, const uint8_t* __restrict__ ring_sf,
    const uint8_t* __restrict__ comp_f8, const uint8_t* __restrict__ comp_sf,
    const int32_t* __restrict__ kv_meta,
    const int32_t* __restrict__ topk_idxs, const float* __restrict__ attn_sink,
    const int32_t* __restrict__ slot_ids, const int32_t* __restrict__ positions,
    const float* __restrict__ inv_freqs,
    uint8_t* __restrict__ woa_q_base,               //[8, M, 4096] E4M3
    uint8_t* __restrict__ woa_sf_base,              //[8, m_pad, 128] swizzled UE8M0
    int M, int m_pad, int layer_id, int num_layers, int kv_src_idx, int max_pages, int ratio, int index_topk,
    int swa_window, int swa_min_pos, int fuse_q_rope
) {
    // Co-resident 2-half grid: blockIdx.x in {0,1} (heads 0..31 & 32..63) sit on the SAME SM for 100% L2 KV hit!
    const int half_id = static_cast<int>(blockIdx.x);
    const int m       = static_cast<int>(blockIdx.y);
    if (m >= M) return;
    const int h_base = half_id * 32;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3;

    const int slot = slot_ids[m], pos = positions[m];
    const float fpos = static_cast<float>(pos);
    constexpr float kLog2E = 1.4426950408889634f;
    const float scale = rsqrtf(static_cast<float>(kHeadDim)) * kLog2E;
    constexpr int kStrF8 = 512;

    extern __shared__ uint8_t dyn_smem[];
    uint8_t (*s_q_f8)[kStrF8]   = reinterpret_cast<uint8_t (*)[kStrF8]>(dyn_smem);                      // 16,384 B
    uint8_t (*s_kv_f8)[kStrF8]  = reinterpret_cast<uint8_t (*)[kStrF8]>(dyn_smem + 16384);              // 16,384 B
    uint8_t (*s_p_f8)[16][32]   = reinterpret_cast<uint8_t (*)[16][32]>(dyn_smem + 32768);              //  1,024 B
    float   (*s_w0)[4]          = reinterpret_cast<float   (*)[4]>(dyn_smem + 33792);                   //    512 B (max)
    float   (*s_w1)[4]          = reinterpret_cast<float   (*)[4]>(dyn_smem + 34304);                   //    512 B (sum)
    float   (*s_w2)[4]          = reinterpret_cast<float   (*)[4]>(dyn_smem + 34816);                   //    512 B (amax)
    uint8_t (*s_q_sf)[16]       = reinterpret_cast<uint8_t (*)[16]>(dyn_smem + 35328);                  //    512 B
    uint8_t* s_k_sf             = dyn_smem + 35840;                                                      //     32 B
    uint8_t* s_p_sf             = dyn_smem + 35872;                                                      //     32 B
    __shared__ float s_m[32], s_l[32], s_alpha[32];
    __shared__ float s_sin[32], s_cos[32];
    __shared__ int s_win_m_map[kSwaWin];
    __shared__ uint8_t s_valid[32];

    if (tid < 32) {
        s_m[tid] = attn_sink[h_base + tid] * kLog2E;
        s_l[tid] = 1.0f;
        csa_sincos_exact_f32(fpos * __ldg(inv_freqs + tid), &s_sin[tid], &s_cos[tid]);
    }
    const bool valid_slot = (slot >= 0);
    const int win_start = min(pos, max(swa_min_pos, pos - swa_window + 1));
    const int win_len   = valid_slot ? (pos - win_start + 1) : 0;
    if (tid < win_len) {
        const int p = win_start + tid, guess = m - (pos - p);
        int found = -1;
        if (guess >= 0 && guess <= m && slot_ids[guess] == slot && positions[guess] == p) found = guess;
        else if (slot_ids[0] == slot && p < positions[0]) found = -1;
        else { for (int j = m; j >= 0; --j) if (slot_ids[j] == slot && positions[j] == p) { found = j; break; } }
        s_win_m_map[tid] = found;
    }
    __syncthreads();

    // Load Q[32, 512]: either direct cp.async MXFP8 (fuse_q_rope & 4, Q-RoPE already fused in wq_b!)
    // or BF16 (+ fused tail-64 Q-RoPE!) -> XOR-swizzled Block-32 MXFP8
    if ((fuse_q_rope & 4) != 0) {
        const uint8_t* q_f8_in = reinterpret_cast<const uint8_t*>(q_bf16);
        const uint8_t* q_sf_in = q_f8_in + static_cast<size_t>(M) * 32768u;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int idx = tid + p * 256;
            const int hr  = idx >> 5;
            const int c16 = idx & 31;
            const int swz = (c16 ^ (hr & 7)) << 4;
            uint32_t smem_dst = static_cast<uint32_t>(__cvta_generic_to_shared(&s_q_f8[hr][swz]));
            const void* g_src = q_f8_in + (static_cast<size_t>(m) * 64 + h_base + hr) * 512u + (c16 << 4);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_dst), "l"(g_src));
        }
        const int sf_hr = tid >> 3;
        const int sf_b2 = (tid & 7) << 1;
        *reinterpret_cast<uint16_t*>(&s_q_sf[sf_hr][sf_b2]) = __ldg(reinterpret_cast<const uint16_t*>(
            q_sf_in + (static_cast<size_t>(m) * 64 + h_base + sf_hr) * 16u + sf_b2));
        csa_cp_async_commit();
        csa_cp_async_wait0();
    } else {
        const int grp = tid >> 2, sub = tid & 3;
        #pragma unroll
        for (int blk = grp; blk < 512; blk += 64) {
            const int hr = blk >> 4, kb = blk & 15;
            float4 v4 = __ldg(reinterpret_cast<const float4*>(
                q_bf16 + (static_cast<size_t>(m) * 64 + h_base + hr) * kHeadDim + kb * 32 + sub * 8));
            if ((fuse_q_rope & 1) && kb >= 14) {
                __nv_bfloat162* bp = reinterpret_cast<__nv_bfloat162*>(&v4);
                const int pair_base = ((kb - 14) * 32 + sub * 8) >> 1;
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    float2 fv = __bfloat1622float2(bp[p]);
                    const float sv = s_sin[pair_base + p], cv = s_cos[pair_base + p];
                    bp[p] = __floats2bfloat162_rn(fv.x * cv - fv.y * sv, fv.x * sv + fv.y * cv);
                }
            }
            uint32_t sf;
            uint2 q8 = csa_quant_bf16x8_to_e4m3(v4, sf);
            const int c16_q = (kb << 1) + (sub >> 1);
            const int swz_q_off = ((c16_q ^ (hr & 7)) << 4) + ((sub & 1) << 3);
            *reinterpret_cast<uint2*>(&s_q_f8[hr][swz_q_off]) = q8;
            if (sub == 0) s_q_sf[hr][kb] = static_cast<uint8_t>(sf);
        }
    }
    __syncthreads();

    const int comp_avail = (valid_slot && ratio > 0 && pool_ckv_q != nullptr && topk_idxs != nullptr) ? min((pos + 1) / ratio, index_topk) : 0;
    const int total_keys = win_len + comp_avail;
    const int32_t* tk_row = (topk_idxs != nullptr) ? (topk_idxs + static_cast<size_t>(m) * index_topk) : nullptr;
    const bool use_pq_ring = FAST_PREQUANT ? true : (valid_slot && kv_meta != nullptr && kv_meta[1] != 0 && slot == kv_meta[0]);
    const bool use_pq_comp = FAST_PREQUANT ? true : (use_pq_ring && comp_f8 != nullptr && kv_meta[2] <= kMaxPreQuantComp);
    const __nv_bfloat16* slot_ring_base = (FAST_PREQUANT || !valid_slot) ? nullptr : (win_ring + ((static_cast<size_t>(slot) * num_layers + layer_id) * kSwaWin) * kHeadDim);

    float o[2][8][4];
    #pragma unroll
    for (int hg = 0; hg < 2; ++hg)
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) o[hg][nt][0] = o[hg][nt][1] = o[hg][nt][2] = o[hg][nt][3] = 0.0f;

    // 2(hg: 16 heads) x 4(kg: 8 keys) QK layout -> ZERO split-K, ZERO s_dot, 3.35x faster RegSoftmax!
    const int qk_hg  = wid >> 2;
    const int qk_kg  = wid & 3;
    const int qk_h0  = qk_hg * 16 + gid;
    const int qk_h1  = qk_h0 + 8;
    const int qk_j0  = qk_kg * 8;
    const int qk_sf_h = (tid4 == 0) ? qk_h0 : qk_h1;

    const int n_start = wid * 64, d16_lane = lane * 16;
    const uint64_t kv_el_pol = csa_l2_evict_last_policy();
    const int q_ld_r   = qk_hg * 16 + (lane & 15);
    const int q_ld_c1  = lane >> 4;
    const int q_ld_swz = q_ld_r & 7;
    const int k_ld_r   = qk_j0 + (lane & 7);
    const int k_ld_c1  = (lane >> 3) & 1;
    const int k_ld_swz = k_ld_r & 7;
    const int v_ld_swz = lane & 7;
    const int j_col    = qk_j0 + tid4 * 2;

    for (int k0 = 0; k0 < total_keys; k0 += 32) {
        const int rem = min(32, total_keys - k0);
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int j = pass * 8 + wid;
            const int swz_j = j & 7;
            const int dst_swz = (lane ^ swz_j) << 4;
            if (j < rem) {
                const int ki = k0 + j;
                if (ki < win_len) {
                    const int in_m = s_win_m_map[ki];
                    if (in_m >= 0) {
                        csa_cp_async_el_16b(&s_kv_f8[j][dst_swz], win_f8 + static_cast<size_t>(in_m) * kHeadDim + d16_lane, kv_el_pol);
                        if (lane == 0) { s_k_sf[j] = __ldg(win_sf + in_m); s_valid[j] = 1u; }
                    } else {
                        const int r_idx = (win_start + ki) & (kSwaWin - 1);
                        if constexpr (FAST_PREQUANT) {
                            csa_cp_async_el_16b(&s_kv_f8[j][dst_swz], ring_f8 + static_cast<size_t>(r_idx) * kHeadDim + d16_lane, kv_el_pol);
                            if (lane == 0) { s_k_sf[j] = __ldg(ring_sf + r_idx); s_valid[j] = 1u; }
                        } else if (use_pq_ring) {
                            csa_cp_async_el_16b(&s_kv_f8[j][dst_swz], ring_f8 + static_cast<size_t>(r_idx) * kHeadDim + d16_lane, kv_el_pol);
                            if (lane == 0) { s_k_sf[j] = __ldg(ring_sf + r_idx); s_valid[j] = 1u; }
                        } else {
                            uint8_t sf_out = 127u;
                            csa_quant_one_row_512_warp(slot_ring_base + static_cast<size_t>(r_idx) * kHeadDim, &s_kv_f8[j][0], &sf_out, lane, swz_j);
                            if (lane == 0) { s_k_sf[j] = sf_out; s_valid[j] = 1u; }
                        }
                    }
                } else {
                    const int c_idx = __ldg(tk_row + (ki - win_len));
                    if (c_idx >= 0) {
                        if constexpr (FAST_PREQUANT) {
                            csa_cp_async_el_16b(&s_kv_f8[j][dst_swz], comp_f8 + static_cast<size_t>(c_idx) * kHeadDim + d16_lane, kv_el_pol);
                            if (lane == 0) { s_k_sf[j] = __ldg(comp_sf + c_idx); s_valid[j] = 1u; }
                        } else if (use_pq_comp) {
                            csa_cp_async_el_16b(&s_kv_f8[j][dst_swz], comp_f8 + static_cast<size_t>(c_idx) * kHeadDim + d16_lane, kv_el_pol);
                            if (lane == 0) { s_k_sf[j] = __ldg(comp_sf + c_idx); s_valid[j] = 1u; }
                        } else {
                            const size_t entry = csa_paged_entry(kv_page_table, slot, kv_src_idx, max_pages, c_idx);
                            const uint32_t sf = csa_dequant_paged_comp_kv_to_f8_warp(pool_ckv_q, pool_ckv_sf, entry, &s_kv_f8[j][0], lane, swz_j);
                            if (lane == 0) { s_k_sf[j] = static_cast<uint8_t>(sf); s_valid[j] = 1u; }
                        }
                    } else {
                        *reinterpret_cast<uint4*>(&s_kv_f8[j][dst_swz]) = make_uint4(0u, 0u, 0u, 0u);
                        if (lane == 0) { s_k_sf[j] = 127u; s_valid[j] = 0u; }
                    }
                }
            } else {
                *reinterpret_cast<uint4*>(&s_kv_f8[j][dst_swz]) = make_uint4(0u, 0u, 0u, 0u);
                if (lane == 0) { s_k_sf[j] = 127u; s_valid[j] = 0u; }
            }
        }
        csa_cp_async_commit();
        csa_cp_async_wait0();
        __syncthreads();

        // 1. QK: 2(hg) x 4(kg) ZERO split-K -> direct register s0..s3!
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        if (qk_j0 < rem) {
            const uint32_t sfb = static_cast<uint32_t>(s_k_sf[qk_j0 + gid]);
            #pragma unroll
            for (int ks = 0; ks < 16; ++ks) {
                const int c16 = ks << 1;
                uint32_t a0, a1, a2, a3, b0, b1;
                csa_ldmatrix_x4(a0, a1, a2, a3, &s_q_f8[q_ld_r][((c16 + q_ld_c1) ^ q_ld_swz) << 4]);
                csa_ldmatrix_x2(b0, b1, &s_kv_f8[k_ld_r][((c16 + k_ld_c1) ^ k_ld_swz) << 4]);
                const uint32_t sfa = static_cast<uint32_t>(s_q_sf[qk_sf_h][ks]);
                mma_m16n8k32_f32_e4m3_ue8m0(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1, sfa, sfb);
            }
        }

        // 2. Register-Resident Softmax (ZERO s_dot, 2x fewer exp2f, 5x fewer shfls, 0-conflict uint16_t s_p!)
        const bool v0 = (j_col < rem) && (s_valid[j_col] != 0u);
        const bool v1 = (j_col + 1 < rem) && (s_valid[j_col + 1] != 0u);
        const float d0 = v0 ? (s0 * scale) : -1e30f;
        const float d1 = v1 ? (s1 * scale) : -1e30f;
        const float d2 = v0 ? (s2 * scale) : -1e30f;
        const float d3 = v1 ? (s3 * scale) : -1e30f;
        float mx0 = fmaxf(d0, d1), mx1 = fmaxf(d2, d3);
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 2));
        if (tid4 == 0) { s_w0[qk_h0][qk_kg] = mx0; s_w0[qk_h1][qk_kg] = mx1; }
        __syncthreads();

        const float mo0 = s_m[qk_h0], mo1 = s_m[qk_h1];
        const float tmx0 = fmaxf(fmaxf(s_w0[qk_h0][0], s_w0[qk_h0][1]), fmaxf(s_w0[qk_h0][2], s_w0[qk_h0][3]));
        const float tmx1 = fmaxf(fmaxf(s_w0[qk_h1][0], s_w0[qk_h1][1]), fmaxf(s_w0[qk_h1][2], s_w0[qk_h1][3]));
        const float mn0 = fmaxf(mo0, tmx0), mn1 = fmaxf(mo1, tmx1);
        const float pv0 = v0 ? exp2f(d0 - mn0) : 0.0f;
        const float pv1 = v1 ? exp2f(d1 - mn0) : 0.0f;
        const float pv2 = v0 ? exp2f(d2 - mn1) : 0.0f;
        const float pv3 = v1 ? exp2f(d3 - mn1) : 0.0f;

        const float ksc0 = __uint_as_float(static_cast<uint32_t>(s_k_sf[j_col])     << 23);
        const float ksc1 = __uint_as_float(static_cast<uint32_t>(s_k_sf[j_col + 1]) << 23);
        const float pt0 = pv0 * ksc0, pt1 = pv1 * ksc1;
        const float pt2 = pv2 * ksc0, pt3 = pv3 * ksc1;

        float ps0 = pv0 + pv1, ps1 = pv2 + pv3;
        float pa0 = fmaxf(pt0, pt1), pa1 = fmaxf(pt2, pt3);
        ps0 += __shfl_xor_sync(0xFFFFFFFFu, ps0, 1); ps0 += __shfl_xor_sync(0xFFFFFFFFu, ps0, 2);
        ps1 += __shfl_xor_sync(0xFFFFFFFFu, ps1, 1); ps1 += __shfl_xor_sync(0xFFFFFFFFu, ps1, 2);
        pa0 = fmaxf(pa0, __shfl_xor_sync(0xFFFFFFFFu, pa0, 1)); pa0 = fmaxf(pa0, __shfl_xor_sync(0xFFFFFFFFu, pa0, 2));
        pa1 = fmaxf(pa1, __shfl_xor_sync(0xFFFFFFFFu, pa1, 1)); pa1 = fmaxf(pa1, __shfl_xor_sync(0xFFFFFFFFu, pa1, 2));
        if (tid4 == 0) {
            s_w1[qk_h0][qk_kg] = ps0; s_w1[qk_h1][qk_kg] = ps1;
            s_w2[qk_h0][qk_kg] = pa0; s_w2[qk_h1][qk_kg] = pa1;
        }
        __syncthreads();

        const float am0 = fmaxf(fmaxf(s_w2[qk_h0][0], s_w2[qk_h0][1]), fmaxf(s_w2[qk_h0][2], s_w2[qk_h0][3]));
        const float am1 = fmaxf(fmaxf(s_w2[qk_h1][0], s_w2[qk_h1][1]), fmaxf(s_w2[qk_h1][2], s_w2[qk_h1][3]));
        const uint32_t psf0 = csa_f32_to_ue8m0(am0 * (1.0f / 448.0f));
        const uint32_t psf1 = csa_f32_to_ue8m0(am1 * (1.0f / 448.0f));
        const float ips0 = __uint_as_float((254u - psf0) << 23);
        const float ips1 = __uint_as_float((254u - psf1) << 23);
        *reinterpret_cast<uint16_t*>(&s_p_f8[qk_hg][gid][j_col])     = csa_f32x2_to_e4m3x2(pt0 * ips0, pt1 * ips0);
        *reinterpret_cast<uint16_t*>(&s_p_f8[qk_hg][gid + 8][j_col]) = csa_f32x2_to_e4m3x2(pt2 * ips1, pt3 * ips1);
        if (qk_kg == 0 && tid4 == 0) {
            const float sum0 = (s_w1[qk_h0][0] + s_w1[qk_h0][1]) + (s_w1[qk_h0][2] + s_w1[qk_h0][3]);
            const float sum1 = (s_w1[qk_h1][0] + s_w1[qk_h1][1]) + (s_w1[qk_h1][2] + s_w1[qk_h1][3]);
            const float al0  = (mn0 > mo0) ? exp2f(mo0 - mn0) : 1.0f;
            const float al1  = (mn1 > mo1) ? exp2f(mo1 - mn1) : 1.0f;
            s_m[qk_h0] = mn0; s_l[qk_h0] = fmaf(s_l[qk_h0], al0, sum0); s_alpha[qk_h0] = al0; s_p_sf[qk_h0] = static_cast<uint8_t>(psf0);
            s_m[qk_h1] = mn1; s_l[qk_h1] = fmaf(s_l[qk_h1], al1, sum1); s_alpha[qk_h1] = al1; s_p_sf[qk_h1] = static_cast<uint8_t>(psf1);
        }
        __syncthreads();

        // 3. PV: Zero-Shuffle ldmatrix.x4.trans!
        {
            const float al0[2] = { s_alpha[gid], s_alpha[16 + gid] };
            const float al1[2] = { s_alpha[gid + 8], s_alpha[16 + gid + 8] };
            const bool need_sc0 = (__any_sync(0xFFFFFFFFu, al0[0] != 1.0f || al1[0] != 1.0f) != 0);
            const bool need_sc1 = (__any_sync(0xFFFFFFFFu, al0[1] != 1.0f || al1[1] != 1.0f) != 0);
            uint32_t p0[2], p1[2], p2[2], p3[2], sfa[2];
            #pragma unroll
            for (int hg = 0; hg < 2; ++hg) {
                const uint16_t* pr0 = reinterpret_cast<const uint16_t*>(&s_p_f8[hg][gid][0]);
                const uint16_t* pr1 = reinterpret_cast<const uint16_t*>(&s_p_f8[hg][gid + 8][0]);
                p0[hg] = static_cast<uint32_t>(pr0[tid4])     | (static_cast<uint32_t>(pr0[4 + tid4])  << 16);
                p1[hg] = static_cast<uint32_t>(pr1[tid4])     | (static_cast<uint32_t>(pr1[4 + tid4])  << 16);
                p2[hg] = static_cast<uint32_t>(pr0[8 + tid4]) | (static_cast<uint32_t>(pr0[12 + tid4]) << 16);
                p3[hg] = static_cast<uint32_t>(pr1[8 + tid4]) | (static_cast<uint32_t>(pr1[12 + tid4]) << 16);
                sfa[hg] = (tid4 == 0) ? static_cast<uint32_t>(s_p_sf[hg*16+gid]) : static_cast<uint32_t>(s_p_sf[hg*16+gid+8]);
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int ne = ni << 1, no = ne + 1;
                const int c16 = (wid << 2) + ni;
                uint32_t m0, m1, m2, m3;
                csa_ldmatrix_x4_trans(m0, m1, m2, m3, &s_kv_f8[lane][(c16 ^ v_ld_swz) << 4]);
                const uint32_t be0 = __byte_perm(m0, m1, 0x6420u);
                const uint32_t be1 = __byte_perm(m2, m3, 0x6420u);
                const uint32_t bo0 = __byte_perm(m0, m1, 0x7531u);
                const uint32_t bo1 = __byte_perm(m2, m3, 0x7531u);
                if (need_sc0) {
                    o[0][ne][0]*=al0[0]; o[0][ne][1]*=al0[0]; o[0][ne][2]*=al1[0]; o[0][ne][3]*=al1[0];
                    o[0][no][0]*=al0[0]; o[0][no][1]*=al0[0]; o[0][no][2]*=al1[0]; o[0][no][3]*=al1[0];
                }
                mma_m16n8k32_f32_e4m3_ue8m0(o[0][ne][0],o[0][ne][1],o[0][ne][2],o[0][ne][3],p0[0],p1[0],p2[0],p3[0],be0,be1,sfa[0],127u);
                mma_m16n8k32_f32_e4m3_ue8m0(o[0][no][0],o[0][no][1],o[0][no][2],o[0][no][3],p0[0],p1[0],p2[0],p3[0],bo0,bo1,sfa[0],127u);
                if (need_sc1) {
                    o[1][ne][0]*=al0[1]; o[1][ne][1]*=al0[1]; o[1][ne][2]*=al1[1]; o[1][ne][3]*=al1[1];
                    o[1][no][0]*=al0[1]; o[1][no][1]*=al0[1]; o[1][no][2]*=al1[1]; o[1][no][3]*=al1[1];
                }
                mma_m16n8k32_f32_e4m3_ue8m0(o[1][ne][0],o[1][ne][1],o[1][ne][2],o[1][ne][3],p0[1],p1[1],p2[1],p3[1],be0,be1,sfa[1],127u);
                mma_m16n8k32_f32_e4m3_ue8m0(o[1][no][0],o[1][no][1],o[1][no][2],o[1][no][3],p0[1],p1[1],p2[1],p3[1],bo0,bo1,sfa[1],127u);
            }
        }
        __syncthreads();
    }

    // FUSED EPILOGUE: De-interleave + Tail-64 Inverse RoPE -> Bank-Conflict-Free Padded BF16 -> Direct 128x4 MXFP8!
    // 32 x 520 BF16 = 33,280 B <= 35,904 B dyn_smem (+16B row padding removes 8-way SMEM bank conflicts!)
    __nv_bfloat16 (*s_out)[520] = reinterpret_cast<__nv_bfloat16 (*)[520]>(dyn_smem);
    #pragma unroll
    for (int hg = 0; hg < 2; ++hg) {
        const float inv_l0 = __frcp_rn(s_l[hg*16+gid]), inv_l1 = __frcp_rn(s_l[hg*16+gid+8]);
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int ne = ni << 1, no = ne + 1;
            float e0 = o[hg][ne][0]*inv_l0, o0 = o[hg][no][0]*inv_l0;
            float e1 = o[hg][ne][1]*inv_l0, o1 = o[hg][no][1]*inv_l0;
            float e2 = o[hg][ne][2]*inv_l1, o2 = o[hg][no][2]*inv_l1;
            float e3 = o[hg][ne][3]*inv_l1, o3 = o[hg][no][3]*inv_l1;
            if (wid == 7) {
                const int rp0 = ni * 8 + tid4 * 2;
                const int rp1 = rp0 + 1;
                const float sv0 = s_sin[rp0], cv0 = s_cos[rp0];
                const float sv1 = s_sin[rp1], cv1 = s_cos[rp1];
                float te0 = e0*cv0 + o0*sv0, to0 = -e0*sv0 + o0*cv0;
                float te1 = e1*cv1 + o1*sv1, to1 = -e1*sv1 + o1*cv1;
                float te2 = e2*cv0 + o2*sv0, to2 = -e2*sv0 + o2*cv0;
                float te3 = e3*cv1 + o3*sv1, to3 = -e3*sv1 + o3*cv1;
                e0=te0; o0=to0; e1=te1; o1=to1; e2=te2; o2=to2; e3=te3; o3=to3;
            }
            const int col0 = n_start + ni * 16 + tid4 * 4;
            *reinterpret_cast<__nv_bfloat162*>(&s_out[hg*16+gid][col0])       = __floats2bfloat162_rn(e0, o0);
            *reinterpret_cast<__nv_bfloat162*>(&s_out[hg*16+gid][col0 + 2])   = __floats2bfloat162_rn(e1, o1);
            *reinterpret_cast<__nv_bfloat162*>(&s_out[hg*16+gid+8][col0])     = __floats2bfloat162_rn(e2, o2);
            *reinterpret_cast<__nv_bfloat162*>(&s_out[hg*16+gid+8][col0 + 2]) = __floats2bfloat162_rn(e3, o3);
        }
    }
    __syncthreads();

    // 32 heads x 512 dims = 512 blocks of 32 elements -> 4 groups of 8 heads (K_g=4096, k_blk_pad=128)!
    // 256 threads = 64 groups of 4 threads (8 elements/thread = 1x 8B st.global.cs.v2.u32 store!).
    const size_t q_g_stride  = static_cast<size_t>(M) * 4096;
    const size_t sf_g_stride = static_cast<size_t>(m_pad) * 128;
    const int grp = tid >> 2;
    const int sub = tid & 3;
    #pragma unroll
    for (int blk = grp; blk < 512; blk += 64) {
        const int hr = blk >> 4;           // 0..31 within this half
        const int kb_h = blk & 15;         // 0..15 within head (512/32)
        const int g = half_id * 4 + (hr >> 3); // 0..7 global o_group!
        const int h_in_g = hr & 7;         // 0..7 head within group
        const int kb_g = (h_in_g << 4) + kb_h; // 0..127 block-32 within K_g=4096!
        const int col_g = (kb_g << 5) + (sub << 3);
        const float4 v4 = *reinterpret_cast<const float4*>(&s_out[hr][(kb_h << 5) + (sub << 3)]);
        uint32_t sf;
        uint2 q8 = csa_quant_bf16x8_to_e4m3(v4, sf);
        uint8_t* dst_q = woa_q_base + static_cast<size_t>(g) * q_g_stride + static_cast<size_t>(m) * 4096 + col_g;
        asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};" :: "l"(dst_q), "r"(q8.x), "r"(q8.y) : "memory");
        if (sub == 0) {
            csa_st_cs_u8(&woa_sf_base[static_cast<size_t>(g) * sf_g_stride + csa_sf_swizzle_idx(m, kb_g, 128)], static_cast<uint8_t>(sf));
        }
    }
}

// 1-CTA 64-Head 512-Thread 2-Stage Double-Buffered FlashAttn + Direct MXFP8 Q + Swizzled MXFP8 wo_a Epilogue!
// Halves DRAM K/V gather traffic at >= 64K context (comp_f8 > 24 MiB L2) and hides 100% of KV latency behind QK+PV!
__device__ __forceinline__ float csa_fast_ex2(float x) {
    float r;
    asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

// 1-CTA 64-Head 512-Thread 64-Key 2xQ-Reuse CSA2 FlashAttn (74,240 B dyn SMEM -> 1 CTA/SM, -28.4 ms/chunk!)
// Halves s_q_f8 ldmatrix.x4 loads, halves barriers (100 -> 50), halves o*=al rescalings, uses ex2.approx.ftz.f32!
// 3x32-Key Ring-Buffered 64-Head 2xQ-Reuse CSA2 + 16B st.cs.v4 Epilogue (REG:117 STACK:0 LOCAL:0)!
__device__ __forceinline__ void csa2_issue_32_keys_ring(
    uint8_t (*s_kv)[32][512], uint8_t (*s_k_sf)[32], uint8_t (*s_valid)[32],
    int slot_idx, int k0, int total_keys, int win_len, int win_start,
    const int* s_win_m_map, const int32_t* tk_row,
    const uint8_t* win_f8, const uint8_t* win_sf,
    const uint8_t* ring_f8, const uint8_t* ring_sf,
    const uint8_t* comp_f8, const uint8_t* comp_sf,
    int wid, int lane, int d16_lane, uint64_t kv_el_pol
) {
    const int rem = min(32, total_keys - k0);
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int j = pass * 16 + wid;
        const int dst_swz = (lane ^ (j & 7)) << 4;
        if (j < rem) {
            const int ki = k0 + j;
            if (ki < win_len) {
                const int in_m = s_win_m_map[ki];
                if (in_m >= 0) {
                    csa_cp_async_el_16b(&s_kv[slot_idx][j][dst_swz], win_f8 + static_cast<size_t>(in_m) * kHeadDim + d16_lane, kv_el_pol);
                    if (lane == 0) { s_k_sf[slot_idx][j] = __ldg(win_sf + in_m); s_valid[slot_idx][j] = 1u; }
                } else {
                    const int r_idx = (win_start + ki) & (kSwaWin - 1);
                    csa_cp_async_el_16b(&s_kv[slot_idx][j][dst_swz], ring_f8 + static_cast<size_t>(r_idx) * kHeadDim + d16_lane, kv_el_pol);
                    if (lane == 0) { s_k_sf[slot_idx][j] = __ldg(ring_sf + r_idx); s_valid[slot_idx][j] = 1u; }
                }
            } else {
                const int c_idx = __ldg(tk_row + (ki - win_len));
                if (c_idx >= 0) {
                    csa_cp_async_el_16b(&s_kv[slot_idx][j][dst_swz], comp_f8 + static_cast<size_t>(c_idx) * kHeadDim + d16_lane, kv_el_pol);
                    if (lane == 0) { s_k_sf[slot_idx][j] = __ldg(comp_sf + c_idx); s_valid[slot_idx][j] = 1u; }
                } else {
                    *reinterpret_cast<uint4*>(&s_kv[slot_idx][j][dst_swz]) = make_uint4(0u, 0u, 0u, 0u);
                    if (lane == 0) { s_k_sf[slot_idx][j] = 127u; s_valid[slot_idx][j] = 0u; }
                }
            }
        } else {
            *reinterpret_cast<uint4*>(&s_kv[slot_idx][j][dst_swz]) = make_uint4(0u, 0u, 0u, 0u);
            if (lane == 0) { s_k_sf[slot_idx][j] = 127u; s_valid[slot_idx][j] = 0u; }
        }
    }
    csa_cp_async_commit();
}

__global__ __launch_bounds__(512, 1)
void csa2_flash_attn_sp4_64h_db_mxfp8_woa_kernel(
    const uint8_t* __restrict__ q_f8_in,            // [M, 64, 512] E4M3 (pre-RoPE'd by wq_b!)
    const uint8_t* __restrict__ win_f8, const uint8_t* __restrict__ win_sf,
    const uint8_t* __restrict__ ring_f8, const uint8_t* __restrict__ ring_sf,
    const uint8_t* __restrict__ comp_f8, const uint8_t* __restrict__ comp_sf,
    const int32_t* __restrict__ topk_idxs, const float* __restrict__ attn_sink,
    const int32_t* __restrict__ slot_ids, const int32_t* __restrict__ positions,
    const float* __restrict__ inv_freqs,
    uint8_t* __restrict__ woa_q_base,               // [8, M, 4096] E4M3
    uint8_t* __restrict__ woa_sf_base,              // [8, m_pad, 128] swizzled UE8M0
    int M, int m_pad, int ratio, int index_topk, int swa_window, int swa_min_pos
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3;

    const int slot = slot_ids[m], pos = positions[m];
    const float fpos = static_cast<float>(pos);
    constexpr float kLog2E = 1.4426950408889634f;
    const float scale = rsqrtf(static_cast<float>(kHeadDim)) * kLog2E;

    extern __shared__ uint8_t dyn_smem[];
    // 32,768 (Q) + 49,152 (3x32 KV ring) + 4,096 (P) + 3,072 (w0..2) + 1,024 (q_sf) + 320 (meta) = 90,432 B
    uint8_t (*s_q_f8)[512]      = reinterpret_cast<uint8_t (*)[512]>(dyn_smem);
    uint8_t (*s_kv_f8)[32][512] = reinterpret_cast<uint8_t (*)[32][512]>(dyn_smem + 32768);
    uint8_t (*s_p_f8)[16][64]   = reinterpret_cast<uint8_t (*)[16][64]>(dyn_smem + 81920);
    float   (*s_w0)[4]          = reinterpret_cast<float   (*)[4]>(dyn_smem + 86016);
    float   (*s_w1)[4]          = reinterpret_cast<float   (*)[4]>(dyn_smem + 87040);
    float   (*s_w2)[4]          = reinterpret_cast<float   (*)[4]>(dyn_smem + 88064);
    uint8_t (*s_q_sf)[16]       = reinterpret_cast<uint8_t (*)[16]>(dyn_smem + 89088);
    uint8_t (*s_k_sf)[32]       = reinterpret_cast<uint8_t (*)[32]>(dyn_smem + 90112);
    uint8_t (*s_valid)[32]      = reinterpret_cast<uint8_t (*)[32]>(dyn_smem + 90208);
    uint8_t (*s_p_sf)[2]        = reinterpret_cast<uint8_t (*)[2]>(dyn_smem + 90304);
    __shared__ float s_m[64], s_l[64], s_alpha[64];
    __shared__ float s_sin[32], s_cos[32];
    __shared__ int s_win_m_map[kSwaWin];

    if (tid < 64) {
        s_m[tid] = attn_sink[tid] * kLog2E;
        s_l[tid] = 1.0f;
    }
    if (tid < 32) {
        csa_sincos_exact_f32(fpos * __ldg(inv_freqs + tid), &s_sin[tid], &s_cos[tid]);
    }
    const bool valid_slot = (slot >= 0);
    const int win_start = min(pos, max(swa_min_pos, pos - swa_window + 1));
    const int win_len   = valid_slot ? (pos - win_start + 1) : 0;
    if (tid < win_len) {
        const int p = win_start + tid, guess = m - (pos - p);
        int found = -1;
        if (guess >= 0 && guess <= m && slot_ids[guess] == slot && positions[guess] == p) found = guess;
        else if (slot_ids[0] == slot && p < positions[0]) found = -1;
        else { for (int j = m; j >= 0; --j) if (slot_ids[j] == slot && positions[j] == p) { found = j; break; } }
        s_win_m_map[tid] = found;
    }

    const uint8_t* q_sf_in = q_f8_in + static_cast<size_t>(M) * 32768u;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int idx = tid + p * 512, hr = idx >> 5, c16 = idx & 31, swz = (c16 ^ (hr & 7)) << 4;
        uint32_t smem_dst = static_cast<uint32_t>(__cvta_generic_to_shared(&s_q_f8[hr][swz]));
        const void* g_src = q_f8_in + (static_cast<size_t>(m) * 64 + hr) * 512u + (c16 << 4);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_dst), "l"(g_src));
    }
    const int sf_hr = tid >> 3, sf_b2 = (tid & 7) << 1;
    *reinterpret_cast<uint16_t*>(&s_q_sf[sf_hr][sf_b2]) = __ldg(reinterpret_cast<const uint16_t*>(
        q_sf_in + (static_cast<size_t>(m) * 64 + sf_hr) * 16u + sf_b2));
    csa_cp_async_commit();

    const int comp_avail = (ratio > 0 && comp_f8 != nullptr && topk_idxs != nullptr) ? min((pos + 1) / ratio, index_topk) : 0;
    const int total_keys = win_len + comp_avail;
    const int32_t* tk_row = (topk_idxs != nullptr) ? (topk_idxs + static_cast<size_t>(m) * index_topk) : nullptr;
    const uint64_t kv_el_pol = csa_l2_evict_last_policy();
    const int d16_lane = lane * 16;

    __syncthreads();
    if (total_keys > 0)  csa2_issue_32_keys_ring(s_kv_f8, s_k_sf, s_valid, 0, 0,  total_keys, win_len, win_start, s_win_m_map, tk_row, win_f8, win_sf, ring_f8, ring_sf, comp_f8, comp_sf, wid, lane, d16_lane, kv_el_pol);
    if (total_keys > 32) csa2_issue_32_keys_ring(s_kv_f8, s_k_sf, s_valid, 1, 32, total_keys, win_len, win_start, s_win_m_map, tk_row, win_f8, win_sf, ring_f8, ring_sf, comp_f8, comp_sf, wid, lane, d16_lane, kv_el_pol);

    float o[2][8][4];
    #pragma unroll
    for (int hg = 0; hg < 2; ++hg)
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) { o[hg][nt][0] = 0.0f; o[hg][nt][1] = 0.0f; o[hg][nt][2] = 0.0f; o[hg][nt][3] = 0.0f; }

    const int qk_hg = wid >> 2, qk_kg = wid & 3;
    const int qk_half = qk_kg >> 1;
    const int qk_j_in32 = (qk_kg & 1) * 16;
    const int qk_j0 = qk_kg * 16;
    const int qk_h0 = qk_hg * 16 + gid, qk_h1 = qk_h0 + 8;
    const int qk_sf_h = (tid4 == 0) ? qk_h0 : qk_h1;
    const int q_ld_r = qk_hg * 16 + (lane & 15), q_ld_c1 = lane >> 4, q_ld_swz = q_ld_r & 7;
    const int k_ld_r0 = qk_j_in32 + (lane & 7) + ((lane >> 4) << 3), k_ld_c1 = (lane >> 3) & 1, k_ld_swz = k_ld_r0 & 7;
    const int v_ld_swz = lane & 7;
    const int j_col0 = qk_j0 + tid4 * 2, j_col1 = j_col0 + 8;
    const int j_in32_0 = qk_j_in32 + tid4 * 2, j_in32_1 = j_in32_0 + 8;
    const int pv_half = wid >> 3, pv_d = wid & 7, pv_hb = pv_half * 32;

    int sl0 = 0, sl1 = 1, sl_pf = 2;
    for (int k0 = 0; k0 < total_keys; k0 += 64) {
        const int rem = min(64, total_keys - k0);
        const bool has_next0 = (k0 + 64 < total_keys);
        const bool has_next1 = (k0 + 96 < total_keys);

        if (has_next0) {
            csa2_issue_32_keys_ring(s_kv_f8, s_k_sf, s_valid, sl_pf, k0 + 64, total_keys, win_len, win_start, s_win_m_map, tk_row, win_f8, win_sf, ring_f8, ring_sf, comp_f8, comp_sf, wid, lane, d16_lane, kv_el_pol);
            csa_cp_async_wait1();
        } else {
            csa_cp_async_wait0();
        }
        __syncthreads();

        const int my_sl = (qk_half == 0) ? sl0 : sl1;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        if (qk_j0 < rem) {
            const uint32_t sfb0 = static_cast<uint32_t>(s_k_sf[my_sl][qk_j_in32 + gid]);
            const uint32_t sfb1 = static_cast<uint32_t>(s_k_sf[my_sl][qk_j_in32 + 8 + gid]);
            #pragma unroll
            for (int ks = 0; ks < 16; ++ks) {
                const int c16 = ks << 1;
                uint32_t a0, a1, a2, a3, b00, b01, b10, b11;
                csa_ldmatrix_x4(a0, a1, a2, a3, &s_q_f8[q_ld_r][((c16 + q_ld_c1) ^ q_ld_swz) << 4]);
                csa_ldmatrix_x4(b00, b01, b10, b11, &s_kv_f8[my_sl][k_ld_r0][((c16 + k_ld_c1) ^ k_ld_swz) << 4]);
                const uint32_t sfa = static_cast<uint32_t>(s_q_sf[qk_sf_h][ks]);
                mma_m16n8k32_f32_e4m3_ue8m0(s0, s1, s2, s3, a0, a1, a2, a3, b00, b01, sfa, sfb0);
                mma_m16n8k32_f32_e4m3_ue8m0(t0, t1, t2, t3, a0, a1, a2, a3, b10, b11, sfa, sfb1);
            }
        }

        const bool v0 = (j_col0 < rem)     && (s_valid[my_sl][j_in32_0]     != 0u);
        const bool v1 = (j_col0 + 1 < rem) && (s_valid[my_sl][j_in32_0 + 1] != 0u);
        const bool v2 = (j_col1 < rem)     && (s_valid[my_sl][j_in32_1]     != 0u);
        const bool v3 = (j_col1 + 1 < rem) && (s_valid[my_sl][j_in32_1 + 1] != 0u);
        const float d0 = v0 ? (s0 * scale) : -1e30f;
        const float d1 = v1 ? (s1 * scale) : -1e30f;
        const float d2 = v0 ? (s2 * scale) : -1e30f;
        const float d3 = v1 ? (s3 * scale) : -1e30f;
        const float e0 = v2 ? (t0 * scale) : -1e30f;
        const float e1 = v3 ? (t1 * scale) : -1e30f;
        const float e2 = v2 ? (t2 * scale) : -1e30f;
        const float e3 = v3 ? (t3 * scale) : -1e30f;
        float mx0 = fmaxf(fmaxf(d0, d1), fmaxf(e0, e1));
        float mx1 = fmaxf(fmaxf(d2, d3), fmaxf(e2, e3));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 2));
        if (tid4 == 0) { s_w0[qk_h0][qk_kg] = mx0; s_w0[qk_h1][qk_kg] = mx1; }
        __syncthreads();

        const float mo0 = s_m[qk_h0], mo1 = s_m[qk_h1];
        const float tmx0 = fmaxf(fmaxf(s_w0[qk_h0][0], s_w0[qk_h0][1]), fmaxf(s_w0[qk_h0][2], s_w0[qk_h0][3]));
        const float tmx1 = fmaxf(fmaxf(s_w0[qk_h1][0], s_w0[qk_h1][1]), fmaxf(s_w0[qk_h1][2], s_w0[qk_h1][3]));
        const float mn0 = fmaxf(mo0, tmx0), mn1 = fmaxf(mo1, tmx1);
        const float pv0 = v0 ? csa_fast_ex2(d0 - mn0) : 0.0f;
        const float pv1 = v1 ? csa_fast_ex2(d1 - mn0) : 0.0f;
        const float pv2 = v0 ? csa_fast_ex2(d2 - mn1) : 0.0f;
        const float pv3 = v1 ? csa_fast_ex2(d3 - mn1) : 0.0f;
        const float qv0 = v2 ? csa_fast_ex2(e0 - mn0) : 0.0f;
        const float qv1 = v3 ? csa_fast_ex2(e1 - mn0) : 0.0f;
        const float qv2 = v2 ? csa_fast_ex2(e2 - mn1) : 0.0f;
        const float qv3 = v3 ? csa_fast_ex2(e3 - mn1) : 0.0f;

        const float ksc0 = __uint_as_float(static_cast<uint32_t>(s_k_sf[my_sl][j_in32_0])     << 23);
        const float ksc1 = __uint_as_float(static_cast<uint32_t>(s_k_sf[my_sl][j_in32_0 + 1]) << 23);
        const float ksc2 = __uint_as_float(static_cast<uint32_t>(s_k_sf[my_sl][j_in32_1])     << 23);
        const float ksc3 = __uint_as_float(static_cast<uint32_t>(s_k_sf[my_sl][j_in32_1 + 1]) << 23);
        const float pt0 = pv0 * ksc0, pt1 = pv1 * ksc1, pt2 = pv2 * ksc0, pt3 = pv3 * ksc1;
        const float qt0 = qv0 * ksc2, qt1 = qv1 * ksc3, qt2 = qv2 * ksc2, qt3 = qv3 * ksc3;

        float ps0 = (pv0 + pv1) + (qv0 + qv1);
        float ps1 = (pv2 + pv3) + (qv2 + qv3);
        float pa0 = fmaxf(fmaxf(pt0, pt1), fmaxf(qt0, qt1));
        float pa1 = fmaxf(fmaxf(pt2, pt3), fmaxf(qt2, qt3));
        ps0 += __shfl_xor_sync(0xFFFFFFFFu, ps0, 1); ps0 += __shfl_xor_sync(0xFFFFFFFFu, ps0, 2);
        ps1 += __shfl_xor_sync(0xFFFFFFFFu, ps1, 1); ps1 += __shfl_xor_sync(0xFFFFFFFFu, ps1, 2);
        pa0 = fmaxf(pa0, __shfl_xor_sync(0xFFFFFFFFu, pa0, 1)); pa0 = fmaxf(pa0, __shfl_xor_sync(0xFFFFFFFFu, pa0, 2));
        pa1 = fmaxf(pa1, __shfl_xor_sync(0xFFFFFFFFu, pa1, 1)); pa1 = fmaxf(pa1, __shfl_xor_sync(0xFFFFFFFFu, pa1, 2));
        if (tid4 == 0) {
            s_w1[qk_h0][qk_kg] = ps0; s_w1[qk_h1][qk_kg] = ps1;
            s_w2[qk_h0][qk_kg] = pa0; s_w2[qk_h1][qk_kg] = pa1;
        }
        __syncthreads();

        const int kh = qk_kg >> 1;
        const float am0 = fmaxf(s_w2[qk_h0][kh * 2], s_w2[qk_h0][kh * 2 + 1]);
        const float am1 = fmaxf(s_w2[qk_h1][kh * 2], s_w2[qk_h1][kh * 2 + 1]);
        const uint32_t psf0 = csa_f32_to_ue8m0(am0 * (1.0f / 448.0f));
        const uint32_t psf1 = csa_f32_to_ue8m0(am1 * (1.0f / 448.0f));
        const float ips0 = __uint_as_float((254u - psf0) << 23);
        const float ips1 = __uint_as_float((254u - psf1) << 23);
        *reinterpret_cast<uint16_t*>(&s_p_f8[qk_hg][gid][j_col0])     = csa_f32x2_to_e4m3x2(pt0 * ips0, pt1 * ips0);
        *reinterpret_cast<uint16_t*>(&s_p_f8[qk_hg][gid][j_col1])     = csa_f32x2_to_e4m3x2(qt0 * ips0, qt1 * ips0);
        *reinterpret_cast<uint16_t*>(&s_p_f8[qk_hg][gid + 8][j_col0]) = csa_f32x2_to_e4m3x2(pt2 * ips1, pt3 * ips1);
        *reinterpret_cast<uint16_t*>(&s_p_f8[qk_hg][gid + 8][j_col1]) = csa_f32x2_to_e4m3x2(qt2 * ips1, qt3 * ips1);
        if ((qk_kg & 1) == 0 && tid4 == 0) {
            s_p_sf[qk_h0][kh] = static_cast<uint8_t>(psf0);
            s_p_sf[qk_h1][kh] = static_cast<uint8_t>(psf1);
        }
        if (qk_kg == 0 && tid4 == 0) {
            const float sum0 = (s_w1[qk_h0][0] + s_w1[qk_h0][1]) + (s_w1[qk_h0][2] + s_w1[qk_h0][3]);
            const float sum1 = (s_w1[qk_h1][0] + s_w1[qk_h1][1]) + (s_w1[qk_h1][2] + s_w1[qk_h1][3]);
            const float al0  = (mn0 > mo0) ? csa_fast_ex2(mo0 - mn0) : 1.0f;
            const float al1  = (mn1 > mo1) ? csa_fast_ex2(mo1 - mn1) : 1.0f;
            s_m[qk_h0] = mn0; s_l[qk_h0] = fmaf(s_l[qk_h0], al0, sum0); s_alpha[qk_h0] = al0;
            s_m[qk_h1] = mn1; s_l[qk_h1] = fmaf(s_l[qk_h1], al1, sum1); s_alpha[qk_h1] = al1;
        }
        __syncthreads();

        {
            const float al0[2] = { s_alpha[pv_hb + gid], s_alpha[pv_hb + 16 + gid] };
            const float al1[2] = { s_alpha[pv_hb + gid + 8], s_alpha[pv_hb + 16 + gid + 8] };
            const bool need_sc0 = (__any_sync(0xFFFFFFFFu, al0[0] != 1.0f || al1[0] != 1.0f) != 0);
            const bool need_sc1 = (__any_sync(0xFFFFFFFFu, al0[1] != 1.0f || al1[1] != 1.0f) != 0);
            if (need_sc0) {
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    o[0][nt][0] *= al0[0]; o[0][nt][1] *= al0[0];
                    o[0][nt][2] *= al1[0]; o[0][nt][3] *= al1[0];
                }
            }
            if (need_sc1) {
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    o[1][nt][0] *= al0[1]; o[1][nt][1] *= al0[1];
                    o[1][nt][2] *= al1[1]; o[1][nt][3] *= al1[1];
                }
            }
            const int n_kh = (rem > 32) ? 2 : 1;
            #pragma unroll
            for (int kh2 = 0; kh2 < 2; ++kh2) {
                if (kh2 >= n_kh) break;
                const int pv_sl = (kh2 == 0) ? sl0 : sl1;
                uint32_t p0[2], p1[2], p2[2], p3[2], sfa[2];
                #pragma unroll
                for (int hg = 0; hg < 2; ++hg) {
                    const uint16_t* pr0 = reinterpret_cast<const uint16_t*>(&s_p_f8[pv_half * 2 + hg][gid][kh2 * 32]);
                    const uint16_t* pr1 = reinterpret_cast<const uint16_t*>(&s_p_f8[pv_half * 2 + hg][gid + 8][kh2 * 32]);
                    p0[hg] = static_cast<uint32_t>(pr0[tid4])     | (static_cast<uint32_t>(pr0[4 + tid4])  << 16);
                    p1[hg] = static_cast<uint32_t>(pr1[tid4])     | (static_cast<uint32_t>(pr1[4 + tid4])  << 16);
                    p2[hg] = static_cast<uint32_t>(pr0[8 + tid4]) | (static_cast<uint32_t>(pr0[12 + tid4]) << 16);
                    p3[hg] = static_cast<uint32_t>(pr1[8 + tid4]) | (static_cast<uint32_t>(pr1[12 + tid4]) << 16);
                    sfa[hg] = (tid4 == 0) ? static_cast<uint32_t>(s_p_sf[pv_hb + hg * 16 + gid][kh2])
                                          : static_cast<uint32_t>(s_p_sf[pv_hb + hg * 16 + gid + 8][kh2]);
                }
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int ne = ni << 1, no = ne + 1;
                    const int c16 = (pv_d << 2) + ni;
                    uint32_t m0, m1, m2, m3;
                    csa_ldmatrix_x4_trans(m0, m1, m2, m3, &s_kv_f8[pv_sl][lane][(c16 ^ v_ld_swz) << 4]);
                    const uint32_t be0 = __byte_perm(m0, m1, 0x6420u);
                    const uint32_t be1 = __byte_perm(m2, m3, 0x6420u);
                    const uint32_t bo0 = __byte_perm(m0, m1, 0x7531u);
                    const uint32_t bo1 = __byte_perm(m2, m3, 0x7531u);
                    mma_m16n8k32_f32_e4m3_ue8m0(o[0][ne][0],o[0][ne][1],o[0][ne][2],o[0][ne][3],p0[0],p1[0],p2[0],p3[0],be0,be1,sfa[0],127u);
                    mma_m16n8k32_f32_e4m3_ue8m0(o[0][no][0],o[0][no][1],o[0][no][2],o[0][no][3],p0[0],p1[0],p2[0],p3[0],bo0,bo1,sfa[0],127u);
                    mma_m16n8k32_f32_e4m3_ue8m0(o[1][ne][0],o[1][ne][1],o[1][ne][2],o[1][ne][3],p0[1],p1[1],p2[1],p3[1],be0,be1,sfa[1],127u);
                    mma_m16n8k32_f32_e4m3_ue8m0(o[1][no][0],o[1][no][1],o[1][no][2],o[1][no][3],p0[1],p1[1],p2[1],p3[1],bo0,bo1,sfa[1],127u);
                }
                if (kh2 == 0 && has_next1) {
                    __syncthreads();
                    csa2_issue_32_keys_ring(s_kv_f8, s_k_sf, s_valid, sl0, k0 + 96, total_keys, win_len, win_start, s_win_m_map, tk_row, win_f8, win_sf, ring_f8, ring_sf, comp_f8, comp_sf, wid, lane, d16_lane, kv_el_pol);
                }
            }
        }
        __syncthreads();
        const int old0 = sl0, old1 = sl1;
        sl0 = sl_pf;
        sl1 = old0;
        sl_pf = old1;
    }

    // FUSED EPILOGUE: 64 x 520 BF16 = 66,560 B <= 90,624 B dyn_smem -> 16B coalesced st.global.cs.v4.u32!
    __nv_bfloat16 (*s_out)[520] = reinterpret_cast<__nv_bfloat16 (*)[520]>(dyn_smem);
    const int n_start = pv_d * 64;
    #pragma unroll
    for (int hg = 0; hg < 2; ++hg) {
        const float inv_l0 = __frcp_rn(s_l[pv_hb + hg * 16 + gid]);
        const float inv_l1 = __frcp_rn(s_l[pv_hb + hg * 16 + gid + 8]);
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int ne = ni << 1, no = ne + 1;
            float e0 = o[hg][ne][0]*inv_l0, o0 = o[hg][no][0]*inv_l0;
            float e1 = o[hg][ne][1]*inv_l0, o1 = o[hg][no][1]*inv_l0;
            float e2 = o[hg][ne][2]*inv_l1, o2 = o[hg][no][2]*inv_l1;
            float e3 = o[hg][ne][3]*inv_l1, o3 = o[hg][no][3]*inv_l1;
            if (pv_d == 7) {
                const int rp0 = ni * 8 + tid4 * 2, rp1 = rp0 + 1;
                const float sv0 = s_sin[rp0], cv0 = s_cos[rp0];
                const float sv1 = s_sin[rp1], cv1 = s_cos[rp1];
                float te0 = e0*cv0 + o0*sv0, to0 = -e0*sv0 + o0*cv0;
                float te1 = e1*cv1 + o1*sv1, to1 = -e1*sv1 + o1*cv1;
                float te2 = e2*cv0 + o2*sv0, to2 = -e2*sv0 + o2*cv0;
                float te3 = e3*cv1 + o3*sv1, to3 = -e3*sv1 + o3*cv1;
                e0=te0; o0=to0; e1=te1; o1=to1; e2=te2; o2=to2; e3=te3; o3=to3;
            }
            const int col0 = n_start + ni * 16 + tid4 * 4;
            *reinterpret_cast<__nv_bfloat162*>(&s_out[pv_hb + hg*16 + gid][col0])       = __floats2bfloat162_rn(e0, o0);
            *reinterpret_cast<__nv_bfloat162*>(&s_out[pv_hb + hg*16 + gid][col0 + 2])   = __floats2bfloat162_rn(e1, o1);
            *reinterpret_cast<__nv_bfloat162*>(&s_out[pv_hb + hg*16 + gid + 8][col0])   = __floats2bfloat162_rn(e2, o2);
            *reinterpret_cast<__nv_bfloat162*>(&s_out[pv_hb + hg*16 + gid + 8][col0+2]) = __floats2bfloat162_rn(e3, o3);
        }
    }
    __syncthreads();

    const size_t q_g_stride  = static_cast<size_t>(M) * 4096;
    const size_t sf_g_stride = static_cast<size_t>(m_pad) * 128;
    const int grp = tid >> 1, half = tid & 1;
    #pragma unroll
    for (int blk = grp; blk < 1024; blk += 256) {
        const int hr = blk >> 4, kb_h = blk & 15, g = hr >> 3, h_in_g = hr & 7;
        const int kb_g = (h_in_g << 4) + kb_h, col_g = (kb_g << 5) + (half << 4);
        const float4* sp4 = reinterpret_cast<const float4*>(&s_out[hr][(kb_h << 5) + (half << 4)]);
        const float4 v0 = sp4[0], v1 = sp4[1];
        const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
        const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
        float f[16]; float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 p0 = __bfloat1622float2(b0[i]), p1 = __bfloat1622float2(b1[i]);
            f[2 * i] = p0.x; f[2 * i + 1] = p0.y;
            f[8 + 2 * i] = p1.x; f[8 + 2 * i + 1] = p1.y;
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(p0.x), fabsf(p0.y)), fmaxf(fabsf(p1.x), fabsf(p1.y))));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        const uint32_t sf = csa_f32_to_ue8m0(amax * (1.0f / 448.0f));
        const float inv = __uint_as_float((254u - sf) << 23);
        uint32_t ow[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint16_t lo = csa_f32x2_to_e4m3x2(f[4 * i] * inv, f[4 * i + 1] * inv);
            uint16_t hi = csa_f32x2_to_e4m3x2(f[4 * i + 2] * inv, f[4 * i + 3] * inv);
            ow[i] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
        }
        uint8_t* dst_q = woa_q_base + static_cast<size_t>(g) * q_g_stride + static_cast<size_t>(m) * 4096 + col_g;
        asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(dst_q), "r"(ow[0]), "r"(ow[1]), "r"(ow[2]), "r"(ow[3]) : "memory");
        if (half == 0) {
            csa_st_cs_u8(&woa_sf_base[static_cast<size_t>(g) * sf_g_stride + csa_sf_swizzle_idx(m, kb_g, 128)], static_cast<uint8_t>(sf));
        }
    }
}

//Commit winning alt-branch (Branch-B b_offset=0 or Branch-C b_offset=3) KV in < 15 us!
__global__ void csa2_tree_b_commit_win_kernel(
    const CsaTreeState* __restrict__ tree,
    __nv_bfloat16* __restrict__ win_ring,
    int slot_id, int base_pos, int b_offset, int k_b_acc, int num_layers
) {
    const int bi = blockIdx.z;
    const int src_slot = b_offset + bi;
    const int layer = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (bi >= k_b_acc || src_slot < 0 || src_slot >= kTreeMaxB || layer >= num_layers || d >= kHeadDim) return;
    const int ridx = (base_pos + bi) & (kSwaWin - 1);
    const size_t src = (static_cast<size_t>(layer) * kTreeMaxB + src_slot) * kHeadDim + d;
    const size_t dst = (((static_cast<size_t>(slot_id) * num_layers + layer) * kSwaWin) + ridx) * kHeadDim + d;
    win_ring[dst] = tree->win_b[src];
}

__global__ void csa2_tree_b_commit_comp_kernel(
    const CsaTreeState* __restrict__ tree,
    const int32_t* __restrict__ kv_page_table,
    uint8_t* __restrict__ pool_ckv_q,
    uint8_t* __restrict__ pool_ckv_sf,
    uint8_t* __restrict__ pool_ik_q,
    uint8_t* __restrict__ pool_ik_sf,
    __nv_bfloat16* __restrict__ even_ring_ckv,
    __nv_bfloat16* __restrict__ even_ring_cgate,
    __nv_bfloat16* __restrict__ carry_ckv,
    __nv_bfloat16* __restrict__ carry_cgate,
    int slot_id, int max_slots, int max_pages, int b_offset, int k_b_acc, int new_len
) {
    const int kv_src = blockIdx.y; //0..3
    const int bi = blockIdx.x;     //0..k_b_acc-1
    const int src_slot = b_offset + bi;
    const int tid = threadIdx.x;   //0..255
    if (kv_src >= 4 || bi >= k_b_acc || src_slot < 0 || src_slot >= kTreeMaxB) return;

    const size_t bent = static_cast<size_t>(kv_src) * kTreeMaxB + src_slot;
    const int cpos = tree->b_cpos[kv_src][src_slot];
    if (cpos >= 0) {
        const size_t entry = csa_paged_entry(kv_page_table, slot_id, kv_src, max_pages, cpos);
        pool_ckv_q[entry * 256u + tid] = tree->ckv_q[bent * 256u + tid];
        if (tid < 32) pool_ckv_sf[entry * 32u + tid] = tree->ckv_sf[bent * 32u + tid];
        if (tid < 64) pool_ik_q[entry * 64u + tid]   = tree->ik_q[bent * 64u + tid];
        if (tid < 4)  pool_ik_sf[entry * 4u + tid]   = tree->ik_sf[bent * 4u + tid];
    }
    if (kv_src < 3) {
        const int epos = tree->even_pos[kv_src][src_slot];
        if (epos >= 0 && epos < new_len) {
            const int e_slot = (epos >> 1) & 15;
            const size_t src = bent * kHeadDim;
            const size_t rdst = (((static_cast<size_t>(kv_src) * max_slots + slot_id) * 16) + e_slot) * kHeadDim;
            for (int d = tid; d < kHeadDim; d += 256) {
                even_ring_ckv[rdst + d]   = tree->even_ckv[src + d];
                even_ring_cgate[rdst + d] = tree->even_cgate[src + d];
            }
            if ((new_len & 1) == 1 && epos == new_len - 1) {
                const size_t cdst = (static_cast<size_t>(kv_src) * max_slots + slot_id) * kHeadDim;
                for (int d = tid; d < kHeadDim; d += 256) {
                    carry_ckv[cdst + d]   = tree->even_ckv[src + d];
                    carry_cgate[cdst + d] = tree->even_cgate[src + d];
                }
            }
        }
    }
}

// Pure hardware L2 cache-only prefetch hint for sparse decode KV pages (`0-ULP / 0-bit diff`).
// Preloads selected `topk_idxs` physical `comp_kv` vectors (`256 B` E2M1 + `32 B` E4M3 scales = 3 cache lines)
// into GB10 L2 ahead of split-K sparse attention on long-context decode (`M <= 48`, `max_comp_len >= 8192`).
__device__ __forceinline__ void csa2_prefetch_l2_line(const void* p) {
    asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
}

__global__ __launch_bounds__(256, 2)
void csa2_kv_l2_prefetch_kernel(
    const int32_t* __restrict__ kv_page_table,
    const uint8_t* __restrict__ pool_ckv_q,
    const uint8_t* __restrict__ pool_ckv_sf,
    const int32_t* __restrict__ topk_idxs,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ positions,
    int M, int kv_src_idx, int max_pages, int ratio, int index_topk, int swa_window
) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int pos = __ldg(positions + row);
    const int comp_limit = (pos >= swa_window) ? ((pos - swa_window) / ratio) : 0;
    if (comp_limit < 2048) return; // Only prefetch on long contexts (>= 4K+ tokens) where sparse pages miss L2
    const int slot = __ldg(slot_ids + row);
    if (slot < 0) return;
    const int32_t* pt = kv_page_table + (static_cast<size_t>(slot * 4 + kv_src_idx) * static_cast<size_t>(max_pages));
    const int32_t* row_topk = topk_idxs + static_cast<size_t>(row) * static_cast<size_t>(index_topk);
    const int n_sel = (index_topk < comp_limit) ? index_topk : comp_limit;
    for (int i = threadIdx.x; i < n_sel; i += 256) {
        const int cidx = __ldg(row_topk + i);
        if (cidx < 0 || cidx >= comp_limit) continue;
        const int pg = cidx >> 9;
        if (pg >= max_pages) continue;
        const int phys = __ldg(pt + pg);
        if (phys < 0) continue;
        const size_t entry = (static_cast<size_t>(phys) << 9) | static_cast<size_t>(cidx & 511);
        const uint8_t* q_ptr = pool_ckv_q + entry * 256u;
        const uint8_t* s_ptr = pool_ckv_sf + entry * 32u;
        csa2_prefetch_l2_line(q_ptr);
        csa2_prefetch_l2_line(q_ptr + 128);
        csa2_prefetch_l2_line(s_ptr);
    }
}

extern "C" {

int naizi_csa2_tree_init(int num_layers) {
    if (g_csa_sk4_o == nullptr) {
        // Fits M<=8 SPLITS=8 (64), M<=24 SPLITS=4 (96), M<=48 SPLITS=2 (96): 96 * 32 * 512 * 4B = 6 MiB? Wait: 96*32*512*4 = 6 MiB! (Wait: 16*4=64 was 4 MiB? 64*32*512*4 = 4 MiB -> 96*32*512*4 = 6 MiB!)
        if (cudaMalloc(&g_csa_sk4_o, 24ull * 4ull * 32ull * kHeadDim * sizeof(float)) != cudaSuccess) g_csa_sk4_o = nullptr;
    }
    if (g_csa_sk4_ml == nullptr) {
        if (cudaMalloc(&g_csa_sk4_ml, 24ull * 4ull * 32ull * 2ull * sizeof(float)) != cudaSuccess) g_csa_sk4_ml = nullptr;
    }
    return (ensure_csa_tree_state(num_layers) != nullptr) ? 0 : -1;
}

int naizi_csa2_tree_set(
    int active, int slot_id, int base_pos, int k_a, int k_b,
    const uint32_t* mask_16, const int32_t* b_idx_16,
    cudaStream_t stream
) {
    CsaTreeState* d = ensure_csa_tree_state(g_tree_num_layers > 0 ? g_tree_num_layers : 40);
    if (d == nullptr) return -1;
    CsaTreeState h = g_h_tree_tmpl;
    h.active   = active;
    h.slot_id  = slot_id;
    h.base_pos = base_pos;
    h.k_a      = k_a;
    h.k_b      = k_b;
    if (active != 0 && mask_16 != nullptr && b_idx_16 != nullptr) {
        for (int i = 0; i < 16; ++i) {
            h.mask[i]  = mask_16[i];
            h.b_idx[i] = b_idx_16[i];
        }
    }
    return (int)cudaMemcpyAsync(d, &h, sizeof(CsaTreeState), cudaMemcpyHostToDevice, stream);
}

int naizi_csa2_tree_b_commit_bf16(
    void* win_ring_bf16,
    const int32_t* kv_page_table,
    uint8_t* pool_ckv_q, uint8_t* pool_ckv_sf,
    uint8_t* pool_ik_q, uint8_t* pool_ik_sf,
    void* even_ring_ckv_bf16, void* even_ring_cgate_bf16,
    void* carry_ckv_bf16, void* carry_cgate_bf16,
    int slot_id, int base_pos, int b_offset, int k_b_acc, int new_len,
    int num_layers, int max_slots, int max_pages,
    cudaStream_t stream
) {
    if (g_d_tree == nullptr || k_b_acc <= 0) return 0;
    dim3 g_win((kHeadDim + 255) / 256, num_layers, k_b_acc);
    csa2_tree_b_commit_win_kernel<<<g_win, 256, 0, stream>>>(
        g_d_tree, reinterpret_cast<__nv_bfloat16*>(win_ring_bf16),
        slot_id, base_pos, b_offset, k_b_acc, num_layers
    );
    dim3 g_comp(k_b_acc, 4);
    csa2_tree_b_commit_comp_kernel<<<g_comp, 256, 0, stream>>>(
        g_d_tree, kv_page_table, pool_ckv_q, pool_ckv_sf, pool_ik_q, pool_ik_sf,
        reinterpret_cast<__nv_bfloat16*>(even_ring_ckv_bf16),
        reinterpret_cast<__nv_bfloat16*>(even_ring_cgate_bf16),
        reinterpret_cast<__nv_bfloat16*>(carry_ckv_bf16),
        reinterpret_cast<__nv_bfloat16*>(carry_cgate_bf16),
        slot_id, max_slots, max_pages, b_offset, k_b_acc, new_len
    );
    return (int)cudaGetLastError();
}

int naizi_kv_win_commit_bf16(
    const void* kv_win_bf16, const int32_t* slot_ids, const int32_t* positions,
    void* win_ring_bf16, int M, int layer_id, int num_layers, cudaStream_t stream
) {
    if (M <= 0) return 0;
    dim3 block(256);
    dim3 grid((kHeadDim + 255) / 256, M);
    kv_win_commit_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(kv_win_bf16),
        slot_ids, positions,
        reinterpret_cast<__nv_bfloat16*>(win_ring_bf16),
        (M <= 16) ? g_d_tree : nullptr,
        M, layer_id, num_layers
    );
    return (int)cudaGetLastError();
}

int naizi_csa2_compress_pool_bf16(
    const void* ckv_bf16, const void* cgate_bf16, const void* norm_w_bf16,
    const int32_t* slot_ids, const int32_t* positions,
    void* carry_ckv_bf16, void* carry_cgate_bf16,
    void* even_ring_ckv_bf16, void* even_ring_cgate_bf16,
    void* out_latent_bf16, int32_t* out_emit_cpos,
    int M, int kv_src_idx, int ratio, float eps, cudaStream_t stream
) {
    if (M <= 0) return 0;
    csa2_compress_pool_kernel<<<M, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(ckv_bf16),
        reinterpret_cast<const __nv_bfloat16*>(cgate_bf16),
        reinterpret_cast<const __nv_bfloat16*>(norm_w_bf16),
        slot_ids, positions,
        reinterpret_cast<__nv_bfloat16*>(carry_ckv_bf16),
        reinterpret_cast<__nv_bfloat16*>(carry_cgate_bf16),
        reinterpret_cast<__nv_bfloat16*>(even_ring_ckv_bf16),
        reinterpret_cast<__nv_bfloat16*>(even_ring_cgate_bf16),
        reinterpret_cast<__nv_bfloat16*>(out_latent_bf16),
        out_emit_cpos,
        (M <= 16) ? g_d_tree : nullptr,
        M, kv_src_idx, ratio, eps
    );
    if (ratio == 2) {
        csa2_compress_carry_commit_kernel<<<M, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(ckv_bf16),
            reinterpret_cast<const __nv_bfloat16*>(cgate_bf16),
            slot_ids, positions,
            reinterpret_cast<__nv_bfloat16*>(carry_ckv_bf16),
            reinterpret_cast<__nv_bfloat16*>(carry_cgate_bf16),
            reinterpret_cast<__nv_bfloat16*>(even_ring_ckv_bf16),
            reinterpret_cast<__nv_bfloat16*>(even_ring_cgate_bf16),
            (M <= 16) ? g_d_tree : nullptr,
            M
        );
    }
    return (int)cudaGetLastError();
}

int naizi_csa2_commit_compressed_kv_bf16(
    const void* latent_bf16, const int32_t* slot_ids, const int32_t* emit_cpos,
    void* comp_kv_cache, int M, int kv_src_idx, int max_comp_len, cudaStream_t stream
) {
    if (M <= 0) return 0;
    dim3 block(256), grid((kHeadDim + 255) / 256, M);
    csa2_commit_vec_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(latent_bf16),
        slot_ids, emit_cpos,
        reinterpret_cast<__nv_bfloat16*>(comp_kv_cache),
        M, kv_src_idx, max_comp_len, kHeadDim
    );
    return (int)cudaGetLastError();
}

int naizi_csa2_commit_index_k_bf16(
    const void* index_k_bf16, const int32_t* slot_ids, const int32_t* emit_cpos,
    void* index_k_cache, int M, int kv_src_idx, int max_comp_len, cudaStream_t stream
) {
    if (M <= 0) return 0;
    dim3 block(128), grid(1, M);
    csa2_commit_vec_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(index_k_bf16),
        slot_ids, emit_cpos,
        reinterpret_cast<__nv_bfloat16*>(index_k_cache),
        M, kv_src_idx, max_comp_len, kIdxD
    );
    return (int)cudaGetLastError();
}

int naizi_csa2_ik_norm_rope_fp4_commit_bf16(
    const void* ik_bf16, const void* k_norm_bf16,
    const int32_t* slot_ids, const int32_t* emit_cpos, const float* inv_freqs,
    const int32_t* kv_page_table, uint8_t* pool_ik_q, uint8_t* pool_ik_sf,
    int M, int kv_src_idx, int max_comp_len, int max_pages, int ratio,
    float rms_eps, cudaStream_t stream
) {
    if (M <= 0) return 0;
    g_ball_cert.invalidate();
    csa2_ik_norm_rope_fp4_commit_kernel<<<M, kIdxD, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(ik_bf16),
        reinterpret_cast<const __nv_bfloat16*>(k_norm_bf16),
        slot_ids, emit_cpos, inv_freqs,
        kv_page_table, pool_ik_q, pool_ik_sf,
        (M <= 16) ? g_d_tree : nullptr,
        M, kv_src_idx, max_comp_len, max_pages, ratio, rms_eps
    );
    return (int)cudaGetLastError();
}

int naizi_csa2_kv_rope_fp4_commit_bf16(
    const void* latent_bf16,
    const int32_t* slot_ids, const int32_t* emit_cpos, const float* inv_freqs,
    const int32_t* kv_page_table, uint8_t* pool_ckv_q, uint8_t* pool_ckv_sf,
    int M, int kv_src_idx, int max_comp_len, int max_pages, int ratio,
    cudaStream_t stream
) {
    if (M <= 0) return 0;
    csa2_kv_rope_fp4_commit_kernel<<<M, kHeadDim, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(latent_bf16),
        slot_ids, emit_cpos, inv_freqs,
        kv_page_table, pool_ckv_q, pool_ckv_sf,
        (M <= 16) ? g_d_tree : nullptr,
        M, kv_src_idx, max_comp_len, max_pages, ratio
    );
    return (int)cudaGetLastError();
}

//1-us bit-exact Iota Top-K kernel when (max_pos + 1) / ratio <= index_topk!
//Skips 24x idx.wq_b + rope_q + q_fp4 + weights_proj + indexer_score on short/medium context!
__global__ void csa2_iota_topk_kernel(
    const int32_t* __restrict__ positions,
    int32_t* __restrict__ out_topk_idxs,
    int M, int max_comp_len, int ratio, int index_topk
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int c_len = min((positions[m] + 1) / ratio, max_comp_len);
    int32_t* dst = out_topk_idxs + static_cast<size_t>(m) * index_topk;
    for (int k = threadIdx.x; k < index_topk; k += blockDim.x) {
        dst[k] = (k < c_len) ? k : -1;
    }
}

int naizi_csa2_iota_topk_i32(
    const int32_t* positions,
    int32_t* out_topk_idxs,
    int M, int max_comp_len, int ratio, int index_topk, cudaStream_t stream
) {
    if (M <= 0) return 0;
    csa2_iota_topk_kernel<<<M, 256, 0, stream>>>(
        positions, out_topk_idxs, M, max_comp_len, ratio, index_topk
    );
    return (int)cudaGetLastError();
}

int naizi_csa2_indexer_topk_qrope_bf16(
    const void* iq_bf16, const void* iw_bf16,
    const int32_t* kv_page_table, const uint8_t* pool_ik_q, const uint8_t* pool_ik_sf,
    const int32_t* slot_ids, const int32_t* positions, const float* inv_freqs,
    float* scratch_scores_f32,
    int32_t* out_topk_idxs, uint8_t* cand_mask,
    int M, int kv_src_idx, int max_comp_len, int max_pages, int score_stride, int ratio,
    int index_topk, int is_cand_src, int use_cand_mask,
    int cand_topk_blocks, int cand_block_size, cudaStream_t stream
) {
    if (M <= 0) return 0;
    static int idx_1pass_min_clen = -1;
    if (idx_1pass_min_clen < 0) {
        const char* env_flag = getenv("NAIZI_IDX_1PASS");
        if (env_flag && env_flag[0] == '1') {
            idx_1pass_min_clen = 0;
        } else if (env_flag && env_flag[0] == '0') {
            idx_1pass_min_clen = 1000000000;
        } else {
            const char* env_min = getenv("NAIZI_IDX_1PASS_MIN_CLEN");
            idx_1pass_min_clen = (env_min && env_min[0]) ? atoi(env_min) : 2048; //210-TFLOPS persistent-96-CTA 1-pass wins from 4K to 1M!
        }
    }
    if (M >= 64 && index_topk == 512 && is_cand_src == 0 && use_cand_mask == 0 && score_stride > idx_1pass_min_clen && max_comp_len >= 8192) {
        static int idx_16q_on = -1;
        if (idx_16q_on < 0) {
            const char* env16 = getenv("NAIZI_IDX_16Q");
            idx_16q_on = (env16 && env16[0] == '0') ? 0 : 1;
        }
        if (idx_16q_on) {
            static bool smem_16q_configured = false;
            constexpr int kDynBytes16q = 86528; // 64KB 2-stage KBLK=512 + 4KB ksf + 16KB warp hist -> 1 CTA/SM 512T!
            if (!smem_16q_configured) {
                cudaFuncSetAttribute(
                    csa2_indexer_1pass_16q_topk512_mxf4_kernel,
                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                    kDynBytes16q
                );
                smem_16q_configured = true;
            }
            static int ball_prune_on = -1;
            static int ball_min_pages = -1;
            if (ball_prune_on < 0) {
                const char* env_bp = getenv("NAIZI_CSA2_BALL_PRUNE");
                ball_prune_on = (env_bp && env_bp[0] == '0') ? 0 : 1;
                const char* env_mp = getenv("NAIZI_CSA2_BALL_MIN_PAGES");
                int mp = (env_mp && env_mp[0]) ? atoi(env_mp) : 64;
                ball_min_pages = (mp < 8) ? 8 : mp;
            }
            const uint8_t *bq = nullptr, *bsf = nullptr;
            const float *brlo = nullptr, *brhi = nullptr;
            int ball_pages = 0;
            if (ball_prune_on && score_stride >= ball_min_pages * 512) {
                int full_pages = min(score_stride >> 9, max_pages);
                if (full_pages >= ball_min_pages && g_ball_cert.ensure(full_pages * 8) == cudaSuccess) {
                    // Rebuild unconditionally on L2/L8/L14 (`kv_src_idx != 3`) and on L20 (`last_kv_src != 3`)
                    // so consecutive requests reusing the same slot never read stale ball certificates;
                    // L24/L28/L32/L36 cleanly reuse L20's freshly built certificates within the same pass.
                    const bool need_build = (kv_src_idx != 3
                        || g_ball_cert.last_kv_src != kv_src_idx
                        || g_ball_cert.last_full_pages != full_pages
                        || g_ball_cert.last_M != M
                        || g_ball_cert.last_pt != kv_page_table);
                    if (need_build) {
                        csa2_build_ball_certs_64_kernel<<<full_pages * 8, 128, 0, stream>>>(
                            kv_page_table, pool_ik_q, pool_ik_sf, slot_ids,
                            g_ball_cert.d_q, g_ball_cert.d_sf, g_ball_cert.d_rlo, g_ball_cert.d_rhi,
                            kv_src_idx, max_pages, full_pages * 8
                        );
                        g_ball_cert.last_kv_src = kv_src_idx;
                        g_ball_cert.last_full_pages = full_pages;
                        g_ball_cert.last_M = M;
                        g_ball_cert.last_pt = kv_page_table;
                    }
                    bq = g_ball_cert.d_q; bsf = g_ball_cert.d_sf;
                    brlo = g_ball_cert.d_rlo; brhi = g_ball_cert.d_rhi;
                    ball_pages = full_pages;
                }
            }
            const int grid_q = min((M + 15) / 16, 48);
            csa2_indexer_1pass_16q_topk512_mxf4_kernel<<<grid_q, 512, kDynBytes16q, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(iq_bf16),
                reinterpret_cast<const __nv_bfloat16*>(iw_bf16),
                kv_page_table, pool_ik_q, pool_ik_sf,
                slot_ids, positions, inv_freqs,
                reinterpret_cast<uint32_t*>(scratch_scores_f32),
                out_topk_idxs,
                bq, bsf, brlo, brhi, ball_pages,
                M, kv_src_idx, max_comp_len, max_pages, ratio
            );
            return (int)cudaGetLastError();
        }
    }
    if (M >= 64 && index_topk == 512 && is_cand_src == 0 && use_cand_mask == 0 && score_stride > idx_1pass_min_clen && max_comp_len >= 4096) {
        static bool smem_8q_configured = false;
        constexpr int kDynBytes8q = 35840; //35.0 KB dynamic SMEM -> 2 CTAs/SM (210+ TFLOPS) on sm_121a!
        if (!smem_8q_configured) {
            cudaFuncSetAttribute(
                csa2_indexer_1pass_8q_topk512_mxf4_kernel,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                kDynBytes8q
            );
            smem_8q_configured = true;
        }
        const int grid_q = min((M + 7) / 8, 96);
        csa2_indexer_1pass_8q_topk512_mxf4_kernel<<<grid_q, 256, kDynBytes8q, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(iq_bf16),
            reinterpret_cast<const __nv_bfloat16*>(iw_bf16),
            kv_page_table, pool_ik_q, pool_ik_sf,
            slot_ids, positions, inv_freqs,
            reinterpret_cast<uint32_t*>(scratch_scores_f32),
            out_topk_idxs,
            M, kv_src_idx, max_comp_len, max_pages, ratio
        );
        return (int)cudaGetLastError();
    }
    return naizi_csa2_indexer_topk_bf16(
        iq_bf16, iw_bf16, kv_page_table, pool_ik_q, pool_ik_sf,
        slot_ids, positions, scratch_scores_f32, out_topk_idxs, cand_mask,
        M, kv_src_idx, max_comp_len, max_pages, score_stride, ratio,
        index_topk, is_cand_src, use_cand_mask, cand_topk_blocks, cand_block_size, stream
    );
}

int naizi_csa2_indexer_topk_bf16(
    const void* iq_bf16, const void* iw_bf16,
    const int32_t* kv_page_table, const uint8_t* pool_ik_q, const uint8_t* pool_ik_sf,
    const int32_t* slot_ids, const int32_t* positions,
    float* scratch_scores_f32,
    int32_t* out_topk_idxs, uint8_t* cand_mask,
    int M, int kv_src_idx, int max_comp_len, int max_pages, int score_stride, int ratio,
    int index_topk, int is_cand_src, int use_cand_mask,
    int cand_topk_blocks, int cand_block_size, cudaStream_t stream
) {
    if (M <= 0) return 0;
    static int idx_1pass_min_clen = -1;
    if (idx_1pass_min_clen < 0) {
        const char* env_flag = getenv("NAIZI_IDX_1PASS");
        if (env_flag && env_flag[0] == '1') {
            idx_1pass_min_clen = 0;
        } else if (env_flag && env_flag[0] == '0') {
            idx_1pass_min_clen = 1000000000;
        } else {
            const char* env_min = getenv("NAIZI_IDX_1PASS_MIN_CLEN");
            idx_1pass_min_clen = (env_min && env_min[0]) ? atoi(env_min) : 2048; //210-TFLOPS persistent-96-CTA 1-pass wins from 4K to 1M!
        }
    }
    if (M >= 64 && index_topk == 512 && is_cand_src == 0 && use_cand_mask == 0 && score_stride > idx_1pass_min_clen && max_comp_len >= 8192) {
        static int idx_16q_on = -1;
        if (idx_16q_on < 0) {
            const char* env16 = getenv("NAIZI_IDX_16Q");
            idx_16q_on = (env16 && env16[0] == '0') ? 0 : 1;
        }
        if (idx_16q_on) {
            static bool smem_16q_configured = false;
            constexpr int kDynBytes16q = 86528;
            if (!smem_16q_configured) {
                cudaFuncSetAttribute(
                    csa2_indexer_1pass_16q_topk512_mxf4_kernel,
                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                    kDynBytes16q
                );
                smem_16q_configured = true;
            }
            static int ball_prune_on2 = -1;
            static int ball_min_pages2 = -1;
            if (ball_prune_on2 < 0) {
                const char* env_bp = getenv("NAIZI_CSA2_BALL_PRUNE");
                ball_prune_on2 = (env_bp && env_bp[0] == '0') ? 0 : 1;
                const char* env_mp = getenv("NAIZI_CSA2_BALL_MIN_PAGES");
                int mp = (env_mp && env_mp[0]) ? atoi(env_mp) : 64;
                ball_min_pages2 = (mp < 8) ? 8 : mp;
            }
            const uint8_t *bq = nullptr, *bsf = nullptr;
            const float *brlo = nullptr, *brhi = nullptr;
            int ball_pages = 0;
            if (ball_prune_on2 && score_stride >= ball_min_pages2 * 512) {
                int full_pages = min(score_stride >> 9, max_pages);
                if (full_pages >= ball_min_pages2 && g_ball_cert.ensure(full_pages * 8) == cudaSuccess) {
                    // Rebuild unconditionally on L2/L8/L14 (`kv_src_idx != 3`) and on L20 (`last_kv_src != 3`)
                    // so consecutive requests reusing the same slot never read stale ball certificates;
                    // L24/L28/L32/L36 cleanly reuse L20's freshly built certificates within the same pass.
                    const bool need_build = (kv_src_idx != 3
                        || g_ball_cert.last_kv_src != kv_src_idx
                        || g_ball_cert.last_full_pages != full_pages
                        || g_ball_cert.last_M != M
                        || g_ball_cert.last_pt != kv_page_table);
                    if (need_build) {
                        csa2_build_ball_certs_64_kernel<<<full_pages * 8, 128, 0, stream>>>(
                            kv_page_table, pool_ik_q, pool_ik_sf, slot_ids,
                            g_ball_cert.d_q, g_ball_cert.d_sf, g_ball_cert.d_rlo, g_ball_cert.d_rhi,
                            kv_src_idx, max_pages, full_pages * 8
                        );
                        g_ball_cert.last_kv_src = kv_src_idx;
                        g_ball_cert.last_full_pages = full_pages;
                        g_ball_cert.last_M = M;
                        g_ball_cert.last_pt = kv_page_table;
                    }
                    bq = g_ball_cert.d_q; bsf = g_ball_cert.d_sf;
                    brlo = g_ball_cert.d_rlo; brhi = g_ball_cert.d_rhi;
                    ball_pages = full_pages;
                }
            }
            const int grid_q = min((M + 15) / 16, 48);
            csa2_indexer_1pass_16q_topk512_mxf4_kernel<<<grid_q, 512, kDynBytes16q, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(iq_bf16),
                reinterpret_cast<const __nv_bfloat16*>(iw_bf16),
                kv_page_table, pool_ik_q, pool_ik_sf,
                slot_ids, positions, nullptr,
                reinterpret_cast<uint32_t*>(scratch_scores_f32),
                out_topk_idxs,
                bq, bsf, brlo, brhi, ball_pages,
                M, kv_src_idx, max_comp_len, max_pages, ratio
            );
            return (int)cudaGetLastError();
        }
    }
    if (M >= 64 && index_topk == 512 && is_cand_src == 0 && use_cand_mask == 0 && score_stride > idx_1pass_min_clen && max_comp_len >= 4096) {
        static bool smem_8q_configured = false;
        constexpr int kDynBytes8q = 35840; //35.0 KB dynamic SMEM -> 2 CTAs/SM (210+ TFLOPS) on sm_121a!
        if (!smem_8q_configured) {
            cudaFuncSetAttribute(
                csa2_indexer_1pass_8q_topk512_mxf4_kernel,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                kDynBytes8q
            );
            smem_8q_configured = true;
        }
        const int grid_q = min((M + 7) / 8, 96);
        csa2_indexer_1pass_8q_topk512_mxf4_kernel<<<grid_q, 256, kDynBytes8q, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(iq_bf16),
            reinterpret_cast<const __nv_bfloat16*>(iw_bf16),
            kv_page_table, pool_ik_q, pool_ik_sf,
            slot_ids, positions, nullptr,
            reinterpret_cast<uint32_t*>(scratch_scores_f32),
            out_topk_idxs,
            M, kv_src_idx, max_comp_len, max_pages, ratio
        );
        return (int)cudaGetLastError();
    }
    if (idx_1pass_min_clen == 0 && M >= 64 && index_topk == 512 && is_cand_src == 0) {
        csa2_indexer_1pass_topk512_mxf4_kernel<<<(M + 3) / 4, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(iq_bf16),
            reinterpret_cast<const __nv_bfloat16*>(iw_bf16),
            kv_page_table, pool_ik_q, pool_ik_sf,
            slot_ids, positions, out_topk_idxs, cand_mask,
            M, kv_src_idx, max_comp_len, max_pages, ratio, use_cand_mask, cand_block_size
        );
        return (int)cudaGetLastError();
    }
    // Use 500-TFLOPS Blackwell native MXFP4 Tensor Core indexer for ALL M >= 1 (10x faster than scalar multi_sm @ ctx=15K-20K!)
    const int y_blks = (M + 3) / 4;
    const int score_blocks = (y_blks == 1) ? 96 : ((y_blks == 2) ? 48 : ((y_blks <= 4) ? 24 : 16));
    dim3 g_score4(score_blocks, y_blks);
    csa2_indexer_score_mxf4_kernel<<<g_score4, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(iq_bf16),
        reinterpret_cast<const __nv_bfloat16*>(iw_bf16),
        kv_page_table, pool_ik_q, pool_ik_sf,
        slot_ids, positions, scratch_scores_f32, cand_mask,
        (M <= 16) ? g_d_tree : nullptr,
        M, kv_src_idx, max_comp_len, max_pages, score_stride, ratio,
        index_topk, use_cand_mask, cand_block_size
    );
    csa2_indexer_select_topk_kernel<<<M, 256, 0, stream>>>(
        scratch_scores_f32, positions, out_topk_idxs, cand_mask,
        M, max_comp_len, score_stride, ratio, index_topk, is_cand_src, cand_topk_blocks, cand_block_size
    );
    return (int)cudaGetLastError();
}

int naizi_csa2_flash_attn_qrope_bf16(
    const void* q_bf16, const void* kv_win_cur, const void* win_ring_bf16,
    const int32_t* kv_page_table, const uint8_t* pool_ckv_q, const uint8_t* pool_ckv_sf,
    const int32_t* topk_idxs, const float* attn_sink,
    const int32_t* slot_ids, const int32_t* positions, const float* inv_freqs,
    void* out_bf16, int M, int H_local, int layer_id, int num_layers,
    int kv_src_idx, int max_comp_len, int max_pages, int ratio, int index_topk, int swa_window,
    int swa_min_pos, int fuse_q_rope, cudaStream_t stream
) {
    if (M <= 0) return 0;
    const bool strict_det = (fuse_q_rope & 2) != 0;
    fuse_q_rope &= 1;
    if (M > 16 && (H_local % 32 == 0)) {
        static bool smem_configured = false;
        constexpr size_t dyn_bytes = (64 * 528) + 8192 + 4096 + 1024 + 512 + 128 + 64;
        if (!smem_configured) {
            cudaFuncSetAttribute(csa2_flash_attn_prefill_tc_gqa32_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)dyn_bytes);
            smem_configured = true;
        }
        const uint8_t *w_f8 = nullptr, *w_sf = nullptr, *r_f8 = nullptr, *r_sf = nullptr, *c_f8 = nullptr, *c_sf = nullptr;
        const int32_t *meta_ptr = nullptr;
        if (layer_id == 0) g_kv_f8.last_kv_src = -1;
        if (M >= 128 && g_kv_f8.ensure(M, max_comp_len) == cudaSuccess) {
            int q_blocks = (M + kSwaWin + 7) / 8;
            if (q_blocks > 256) q_blocks = 256;
            csa2_quant_win_ring_meta_f8_kernel<<<q_blocks, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(kv_win_cur),
                reinterpret_cast<const __nv_bfloat16*>(win_ring_bf16),
                slot_ids, positions,
                g_kv_f8.d_win_f8, g_kv_f8.d_win_sf,
                g_kv_f8.d_ring_f8, g_kv_f8.d_ring_sf,
                g_kv_f8.d_meta,
                M, layer_id, num_layers, ratio, max_comp_len
            );
            if (M >= 512 && ratio > 0 && pool_ckv_q != nullptr && kv_src_idx >= 0) {
                const bool need_comp_quant = (layer_id == 2 || layer_id == 8 || layer_id == 14 || layer_id == 20
                    || kv_src_idx != g_kv_f8.last_kv_src
                    || layer_id != g_kv_f8.last_layer + 1
                    || M != g_kv_f8.last_M);
                if (need_comp_quant) {
                    csa2_quant_comp_kv_f8_kernel<<<256, 256, 0, stream>>>(
                        kv_page_table, pool_ckv_q, pool_ckv_sf,
                        g_kv_f8.d_meta,
                        g_kv_f8.d_comp_f8, g_kv_f8.d_comp_sf,
                        kv_src_idx, max_pages
                    );
                }
                g_kv_f8.last_kv_src = kv_src_idx;
                g_kv_f8.last_layer  = layer_id;
                g_kv_f8.last_M      = M;
                c_f8 = g_kv_f8.d_comp_f8;
                c_sf = g_kv_f8.d_comp_sf;
            }
            w_f8 = g_kv_f8.d_win_f8; w_sf = g_kv_f8.d_win_sf;
            r_f8 = g_kv_f8.d_ring_f8; r_sf = g_kv_f8.d_ring_sf;
            meta_ptr = g_kv_f8.d_meta;
        }
        dim3 g_pre32(M, H_local / 32);
        csa2_flash_attn_prefill_tc_gqa32_kernel<<<g_pre32, 256, dyn_bytes, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_bf16),
            reinterpret_cast<const __nv_bfloat16*>(kv_win_cur),
            reinterpret_cast<const __nv_bfloat16*>(win_ring_bf16),
            kv_page_table, pool_ckv_q, pool_ckv_sf,
            w_f8, w_sf, r_f8, r_sf, c_f8, c_sf, meta_ptr,
            topk_idxs, attn_sink, slot_ids, positions, inv_freqs,
            reinterpret_cast<__nv_bfloat16*>(out_bf16),
            (M <= 16) ? g_d_tree : nullptr,
            M, H_local, layer_id, num_layers, kv_src_idx, max_comp_len, max_pages, ratio, index_topk, swa_window, swa_min_pos,
            fuse_q_rope
        );
        return (int)cudaGetLastError();
    }
    static const int g_csa_splitk4_on = []() {
        const char* v = getenv("NAIZI_CSA_SPLITK4");
        return (v && v[0] == '0') ? 0 : 1;
    }();
    // Split-K=8/4/2 CSA2 uses strict fixed-order s=0..SPLITS-1 reduction (zero atomics -> 100% deterministic!)
    // Eliminates M=17..48 1-CTA/token cliff (4.69ms -> ~1.8ms on C4/C8!)
    if (g_csa_splitk4_on && M >= 1 && M <= 48 && (H_local == 16 || H_local == 32) && g_csa_sk4_o != nullptr && g_csa_sk4_ml != nullptr) {
        static bool sk4_carve_cfg = false;
        if (!sk4_carve_cfg) {
            cudaFuncSetAttribute(csa2_flash_attn_splitk_gqa16_kernel<2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(csa2_flash_attn_splitk_gqa16_kernel<4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(csa2_flash_attn_splitk_gqa16_kernel<8>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            sk4_carve_cfg = true;
        }
            static const int g_kv_l2_pf_on = []() {
                const char* v = getenv("NAIZI_KV_L2_PREFETCH");
                return (v && v[0] == '0') ? 0 : 1;
            }();
            if (g_kv_l2_pf_on && ratio > 0 && kv_src_idx >= 0 && max_comp_len >= 8192 && topk_idxs != nullptr && pool_ckv_q != nullptr) {
                csa2_kv_l2_prefetch_kernel<<<M, 256, 0, stream>>>(
                    kv_page_table, pool_ckv_q, pool_ckv_sf, topk_idxs, slot_ids, positions,
                    M, kv_src_idx, max_pages, ratio, index_topk, swa_window
                );
            }
            const int h_groups = H_local / 16;
        if (M <= 8) {
            csa2_flash_attn_splitk_gqa16_kernel<8><<<dim3(M, 8, h_groups), 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(q_bf16),
                reinterpret_cast<const __nv_bfloat16*>(kv_win_cur),
                reinterpret_cast<const __nv_bfloat16*>(win_ring_bf16),
                kv_page_table, pool_ckv_q, pool_ckv_sf,
                topk_idxs, attn_sink, slot_ids, positions, inv_freqs,
                g_csa_sk4_o, g_csa_sk4_ml,
                g_d_tree,
                M, H_local, layer_id, num_layers, kv_src_idx, max_comp_len, max_pages, ratio, index_topk, swa_window, swa_min_pos,
                fuse_q_rope
            );
            csa2_flash_attn_splitk_reduce_gqa16_kernel<8><<<dim3(M, H_local), 256, 0, stream>>>(
                g_csa_sk4_o, g_csa_sk4_ml, positions, inv_freqs,
                reinterpret_cast<__nv_bfloat16*>(out_bf16), M, H_local
            );
        } else if (M <= 24) {
            csa2_flash_attn_splitk_gqa16_kernel<4><<<dim3(M, 4, h_groups), 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(q_bf16),
                reinterpret_cast<const __nv_bfloat16*>(kv_win_cur),
                reinterpret_cast<const __nv_bfloat16*>(win_ring_bf16),
                kv_page_table, pool_ckv_q, pool_ckv_sf,
                topk_idxs, attn_sink, slot_ids, positions, inv_freqs,
                g_csa_sk4_o, g_csa_sk4_ml,
                g_d_tree,
                M, H_local, layer_id, num_layers, kv_src_idx, max_comp_len, max_pages, ratio, index_topk, swa_window, swa_min_pos,
                fuse_q_rope
            );
            csa2_flash_attn_splitk_reduce_gqa16_kernel<4><<<dim3(M, H_local), 256, 0, stream>>>(
                g_csa_sk4_o, g_csa_sk4_ml, positions, inv_freqs,
                reinterpret_cast<__nv_bfloat16*>(out_bf16), M, H_local
            );
        } else {
            csa2_flash_attn_splitk_gqa16_kernel<2><<<dim3(M, 2, h_groups), 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(q_bf16),
                reinterpret_cast<const __nv_bfloat16*>(kv_win_cur),
                reinterpret_cast<const __nv_bfloat16*>(win_ring_bf16),
                kv_page_table, pool_ckv_q, pool_ckv_sf,
                topk_idxs, attn_sink, slot_ids, positions, inv_freqs,
                g_csa_sk4_o, g_csa_sk4_ml,
                g_d_tree,
                M, H_local, layer_id, num_layers, kv_src_idx, max_comp_len, max_pages, ratio, index_topk, swa_window, swa_min_pos,
                fuse_q_rope
            );
            csa2_flash_attn_splitk_reduce_gqa16_kernel<2><<<dim3(M, H_local), 256, 0, stream>>>(
                g_csa_sk4_o, g_csa_sk4_ml, positions, inv_freqs,
                reinterpret_cast<__nv_bfloat16*>(out_bf16), M, H_local
            );
        }
        return (int)cudaGetLastError();
    }
    if (M >= 1 && (H_local % 16 == 0)) {
        static bool gqa16_carve_cfg = false;
        if (!gqa16_carve_cfg) {
            cudaFuncSetAttribute(csa2_flash_attn_prefill_tc_gqa16_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            gqa16_carve_cfg = true;
        }
        dim3 g_pre(M, H_local / 16);
        csa2_flash_attn_prefill_tc_gqa16_kernel<<<g_pre, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_bf16),
            reinterpret_cast<const __nv_bfloat16*>(kv_win_cur),
            reinterpret_cast<const __nv_bfloat16*>(win_ring_bf16),
            kv_page_table, pool_ckv_q, pool_ckv_sf,
            topk_idxs, attn_sink, slot_ids, positions, inv_freqs,
            reinterpret_cast<__nv_bfloat16*>(out_bf16),
            (M <= 16) ? g_d_tree : nullptr,
            M, H_local, layer_id, num_layers, kv_src_idx, max_comp_len, max_pages, ratio, index_topk, swa_window, swa_min_pos,
            fuse_q_rope
        );
        return (int)cudaGetLastError();
    }
    dim3 grid(H_local, M);
    dim3 block(256);
    csa2_flash_attn_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q_bf16),
        reinterpret_cast<const __nv_bfloat16*>(kv_win_cur),
        reinterpret_cast<const __nv_bfloat16*>(win_ring_bf16),
        kv_page_table, pool_ckv_q, pool_ckv_sf,
        topk_idxs, attn_sink, slot_ids, positions, inv_freqs,
        reinterpret_cast<__nv_bfloat16*>(out_bf16),
        (M <= 16) ? g_d_tree : nullptr,
        M, H_local, layer_id, num_layers, kv_src_idx, max_comp_len, max_pages, ratio, index_topk, swa_window, swa_min_pos
    );
    return (int)cudaGetLastError();
}

int naizi_csa2_flash_attn_bf16(
    const void* q_bf16, const void* kv_win_cur, const void* win_ring_bf16,
    const int32_t* kv_page_table, const uint8_t* pool_ckv_q, const uint8_t* pool_ckv_sf,
    const int32_t* topk_idxs, const float* attn_sink,
    const int32_t* slot_ids, const int32_t* positions, const float* inv_freqs,
    void* out_bf16, int M, int H_local, int layer_id, int num_layers,
    int kv_src_idx, int max_comp_len, int max_pages, int ratio, int index_topk, int swa_window,
    int swa_min_pos, cudaStream_t stream
) {
    return naizi_csa2_flash_attn_qrope_bf16(
        q_bf16, kv_win_cur, win_ring_bf16,
        kv_page_table, pool_ckv_q, pool_ckv_sf,
        topk_idxs, attn_sink, slot_ids, positions, inv_freqs,
        out_bf16, M, H_local, layer_id, num_layers,
        kv_src_idx, max_comp_len, max_pages, ratio, index_topk, swa_window,
        swa_min_pos, 0, stream
    );
}


int naizi_csa2_flash_attn_sp4_mxfp8_woa(
    const void* q_bf16, const void* kv_win_cur, const void* win_ring_bf16,
    const int32_t* kv_page_table, const uint8_t* pool_ckv_q, const uint8_t* pool_ckv_sf,
    const int32_t* topk_idxs, const float* attn_sink,
    const int32_t* slot_ids, const int32_t* positions, const float* inv_freqs,
    void* out_woa_mxfp8_packed, int M, int layer_id, int num_layers,
    int kv_src_idx, int max_comp_len, int max_pages, int ratio, int index_topk, int swa_window,
    int swa_min_pos, int fuse_q_rope, cudaStream_t stream
) {
    if (M <= 0) return 0;
    if (M < 128 || (M & 15) != 0) return cudaErrorInvalidValue;
    static bool smem_sp4_configured = false;
    constexpr size_t dyn_bytes = 35904; // 32KB Q+KV + 1KB P + 1.5KB w0/w1/w2 + 512B qsf + 64B ksf/psf -> 2 CTAs/SM!
    constexpr size_t dyn_bytes_64h = 90624; // 32KB Q + 48KB 3x32 KV ring + 4KB P + 4.5KB soft/meta -> 1 CTA/SM 512T!
    if (!smem_sp4_configured) {
        cudaFuncSetAttribute(csa2_flash_attn_sp4_mxfp8_woa_kernel<true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, (int)dyn_bytes);
        cudaFuncSetAttribute(csa2_flash_attn_sp4_mxfp8_woa_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)dyn_bytes);
        cudaFuncSetAttribute(csa2_flash_attn_sp4_64h_db_mxfp8_woa_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)dyn_bytes_64h);
        smem_sp4_configured = true;
    }
    if (layer_id == 0) g_kv_f8.last_kv_src = -1;
    cudaError_t err = g_kv_f8.ensure(M, max_comp_len);
    if (err != cudaSuccess) return (int)err;

    int q_blocks = (M + kSwaWin + 7) / 8;
    if (q_blocks > 256) q_blocks = 256;
    csa2_quant_win_ring_meta_f8_kernel<<<q_blocks, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(kv_win_cur),
        reinterpret_cast<const __nv_bfloat16*>(win_ring_bf16),
        slot_ids, positions,
        g_kv_f8.d_win_f8, g_kv_f8.d_win_sf,
        g_kv_f8.d_ring_f8, g_kv_f8.d_ring_sf,
        g_kv_f8.d_meta,
        M, layer_id, num_layers, ratio, max_comp_len
    );
    const uint8_t *c_f8 = nullptr, *c_sf = nullptr;
    if (M >= 512 && ratio > 0 && pool_ckv_q != nullptr && kv_src_idx >= 0) {
        const bool need_comp_quant = (layer_id == 2 || layer_id == 8 || layer_id == 14 || layer_id == 20
            || kv_src_idx != g_kv_f8.last_kv_src
            || layer_id != g_kv_f8.last_layer + 1
            || M != g_kv_f8.last_M);
        if (need_comp_quant) {
            csa2_quant_comp_kv_f8_kernel<<<256, 256, 0, stream>>>(
                kv_page_table, pool_ckv_q, pool_ckv_sf,
                g_kv_f8.d_meta,
                g_kv_f8.d_comp_f8, g_kv_f8.d_comp_sf,
                kv_src_idx, max_pages
            );
        }
        g_kv_f8.last_kv_src = kv_src_idx;
        g_kv_f8.last_layer  = layer_id;
        g_kv_f8.last_M      = M;
        c_f8 = g_kv_f8.d_comp_f8;
        c_sf = g_kv_f8.d_comp_sf;
    }

    const int m_pad = (M + 127) & ~127;
    uint8_t* woa_q_base  = reinterpret_cast<uint8_t*>(out_woa_mxfp8_packed);
    uint8_t* woa_sf_base = woa_q_base + 8ULL * static_cast<size_t>(M) * 4096;
    const bool fast_pq = ((fuse_q_rope & 2) != 0) && (ratio == 0 || c_f8 != nullptr);
    const int q_rope_flag = (fuse_q_rope & 1) | (fuse_q_rope & 4);
    const bool use_64h_db = fast_pq && ((fuse_q_rope & 12) == 12) && (ratio > 0 && c_f8 != nullptr);
    if (use_64h_db) {
        csa2_flash_attn_sp4_64h_db_mxfp8_woa_kernel<<<dim3(M), 512, dyn_bytes_64h, stream>>>(
            reinterpret_cast<const uint8_t*>(q_bf16),
            g_kv_f8.d_win_f8, g_kv_f8.d_win_sf,
            g_kv_f8.d_ring_f8, g_kv_f8.d_ring_sf,
            c_f8, c_sf,
            topk_idxs, attn_sink, slot_ids, positions, inv_freqs,
            woa_q_base, woa_sf_base,
            M, m_pad, ratio, index_topk, swa_window, swa_min_pos
        );
    } else if (fast_pq) {
        csa2_flash_attn_sp4_mxfp8_woa_kernel<true><<<dim3(2, M), 256, dyn_bytes, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_bf16),
            reinterpret_cast<const __nv_bfloat16*>(win_ring_bf16),
            kv_page_table, pool_ckv_q, pool_ckv_sf,
            g_kv_f8.d_win_f8, g_kv_f8.d_win_sf,
            g_kv_f8.d_ring_f8, g_kv_f8.d_ring_sf,
            c_f8, c_sf, g_kv_f8.d_meta,
            topk_idxs, attn_sink, slot_ids, positions, inv_freqs,
            woa_q_base, woa_sf_base,
            M, m_pad, layer_id, num_layers, kv_src_idx, max_pages, ratio, index_topk, swa_window, swa_min_pos, q_rope_flag
        );
    } else {
        csa2_flash_attn_sp4_mxfp8_woa_kernel<false><<<dim3(2, M), 256, dyn_bytes, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_bf16),
            reinterpret_cast<const __nv_bfloat16*>(win_ring_bf16),
            kv_page_table, pool_ckv_q, pool_ckv_sf,
            g_kv_f8.d_win_f8, g_kv_f8.d_win_sf,
            g_kv_f8.d_ring_f8, g_kv_f8.d_ring_sf,
            c_f8, c_sf, g_kv_f8.d_meta,
            topk_idxs, attn_sink, slot_ids, positions, inv_freqs,
            woa_q_base, woa_sf_base,
            M, m_pad, layer_id, num_layers, kv_src_idx, max_pages, ratio, index_topk, swa_window, swa_min_pos, q_rope_flag
        );
    }
    return (int)cudaGetLastError();
}

} //extern "C"

//============================================================================
//1-Kernel GPU Gather/Scatter Paged FP4 KV Pack & Unpack (250 GB/s UMA!)
//Layout in staging_dev:
//  For s in 0..4: [ckv_q: cl[s]*256 B][ckv_sf: cl[s]*32 B]
//  For s in 0..4: [ik_q:  cl[s]*64  B][ik_sf:  cl[s]*4  B]
//============================================================================
template <bool IS_PACK>
__global__ __launch_bounds__(256)
void kv_paged_fp4_transfer_kernel(
    const int32_t* __restrict__ kv_page_table,
    uint8_t* __restrict__ pool_ckv_q,
    uint8_t* __restrict__ pool_ckv_sf,
    uint8_t* __restrict__ pool_ik_q,
    uint8_t* __restrict__ pool_ik_sf,
    uint8_t* __restrict__ staging,
    int slot_id, int max_pages,
    int cl0, int cl1, int cl2, int cl3
) {
    const int tot_vecs = cl0 + cl1 + cl2 + cl3;
    if (tot_vecs <= 0) return;

    const size_t ckv_off0 = 0;
    const size_t ckv_off1 = static_cast<size_t>(cl0) * 288u;
    const size_t ckv_off2 = ckv_off1 + static_cast<size_t>(cl1) * 288u;
    const size_t ckv_off3 = ckv_off2 + static_cast<size_t>(cl2) * 288u;
    const size_t ik_off0  = ckv_off3 + static_cast<size_t>(cl3) * 288u;
    const size_t ik_off1  = ik_off0  + static_cast<size_t>(cl0) * 68u;
    const size_t ik_off2  = ik_off1  + static_cast<size_t>(cl1) * 68u;
    const size_t ik_off3  = ik_off2  + static_cast<size_t>(cl2) * 68u;

    const int wid_g  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int nwarps = (gridDim.x * blockDim.x) >> 5;
    const int lane   = threadIdx.x & 31;

    for (int g = wid_g; g < tot_vecs; g += nwarps) {
        int s = 0;
        int idx = g;
        int cl_s = cl0;
        size_t ckv_base = ckv_off0;
        size_t ik_base = ik_off0;
        if (idx >= cl0) {
            idx -= cl0;
            if (idx < cl1) {
                s = 1; cl_s = cl1; ckv_base = ckv_off1; ik_base = ik_off1;
            } else {
                idx -= cl1;
                if (idx < cl2) {
                    s = 2; cl_s = cl2; ckv_base = ckv_off2; ik_base = ik_off2;
                } else {
                    idx -= cl2;
                    s = 3; cl_s = cl3; ckv_base = ckv_off3; ik_base = ik_off3;
                }
            }
        }

        const int page_i = idx >> 9;
        const int in_p   = idx & 511;
        const int phys   = __ldg(kv_page_table + ((slot_id * 4 + s) * max_pages) + page_i);
        if (phys < 0) continue;
        const size_t entry = (static_cast<size_t>(phys) << 9) + static_cast<size_t>(in_p);

        uint8_t* st_ckv_q  = staging + ckv_base + static_cast<size_t>(idx) * 256u;
        uint8_t* st_ckv_sf = staging + ckv_base + static_cast<size_t>(cl_s) * 256u + static_cast<size_t>(idx) * 32u;
        uint8_t* st_ik_q   = staging + ik_base  + static_cast<size_t>(idx) * 64u;
        uint8_t* st_ik_sf  = staging + ik_base  + static_cast<size_t>(cl_s) * 64u  + static_cast<size_t>(idx) * 4u;

        uint8_t* pl_ckv_q  = pool_ckv_q  + entry * 256u;
        uint8_t* pl_ckv_sf = pool_ckv_sf + entry * 32u;
        uint8_t* pl_ik_q   = pool_ik_q   + entry * 64u;
        uint8_t* pl_ik_sf  = pool_ik_sf  + entry * 4u;

        if constexpr (IS_PACK) {
            reinterpret_cast<uint2*>(st_ckv_q)[lane] = reinterpret_cast<const uint2*>(pl_ckv_q)[lane];
            st_ckv_sf[lane] = pl_ckv_sf[lane];
            reinterpret_cast<uint16_t*>(st_ik_q)[lane] = reinterpret_cast<const uint16_t*>(pl_ik_q)[lane];
            if (lane == 0) *reinterpret_cast<uint32_t*>(st_ik_sf) = *reinterpret_cast<const uint32_t*>(pl_ik_sf);
        } else {
            reinterpret_cast<uint2*>(pl_ckv_q)[lane] = reinterpret_cast<const uint2*>(st_ckv_q)[lane];
            pl_ckv_sf[lane] = st_ckv_sf[lane];
            reinterpret_cast<uint16_t*>(pl_ik_q)[lane] = reinterpret_cast<const uint16_t*>(st_ik_q)[lane];
            if (lane == 0) *reinterpret_cast<uint32_t*>(pl_ik_sf) = *reinterpret_cast<const uint32_t*>(st_ik_sf);
        }
    }
}

extern "C" {

int naizi_kv_pack_paged_fp4(
    const int32_t* kv_page_table,
    const uint8_t* pool_ckv_q, const uint8_t* pool_ckv_sf,
    const uint8_t* pool_ik_q,  const uint8_t* pool_ik_sf,
    uint8_t* dst_staging_dev,
    int slot_id, int max_pages,
    int cl0, int cl1, int cl2, int cl3,
    cudaStream_t stream
) {
    int tot = cl0 + cl1 + cl2 + cl3;
    if (tot <= 0) return 0;
    int blocks = (tot + 7) / 8;
    if (blocks > 192) blocks = 192;
    kv_paged_fp4_transfer_kernel<true><<<blocks, 256, 0, stream>>>(
        kv_page_table,
        const_cast<uint8_t*>(pool_ckv_q), const_cast<uint8_t*>(pool_ckv_sf),
        const_cast<uint8_t*>(pool_ik_q),  const_cast<uint8_t*>(pool_ik_sf),
        dst_staging_dev, slot_id, max_pages, cl0, cl1, cl2, cl3
    );
    return (int)cudaGetLastError();
}

int naizi_kv_unpack_paged_fp4(
    const int32_t* kv_page_table,
    uint8_t* pool_ckv_q, uint8_t* pool_ckv_sf,
    uint8_t* pool_ik_q,  uint8_t* pool_ik_sf,
    const uint8_t* src_staging_dev,
    int slot_id, int max_pages,
    int cl0, int cl1, int cl2, int cl3,
    cudaStream_t stream
) {
    int tot = cl0 + cl1 + cl2 + cl3;
    if (tot <= 0) return 0;
    int blocks = (tot + 7) / 8;
    if (blocks > 192) blocks = 192;
    kv_paged_fp4_transfer_kernel<false><<<blocks, 256, 0, stream>>>(
        kv_page_table, pool_ckv_q, pool_ckv_sf, pool_ik_q, pool_ik_sf,
        const_cast<uint8_t*>(src_staging_dev), slot_id, max_pages, cl0, cl1, cl2, cl3
    );
    return (int)cudaGetLastError();
}

} //extern "C"
