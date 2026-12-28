#include "naizi_ops.h"
#include "naizi_quant_dequant.cuh"
#include <cuda_bf16.h>
#include <math.h>

using namespace naizi;

static constexpr int kHeadDim  = 512;
static constexpr int kSwaWin   = 128;
static constexpr int kMaxSnap  = 32;

//============================================================================
//1. Capture 4-stream mHC mean tap before layers 37, 38, 39
//   tap[m, tap_idx, d] = bf16(0.25 * sum_{s=0..3} h4[m, s, d])
//============================================================================
__global__ void capture_mhc_mean_tap_kernel(
    const __nv_bfloat16* __restrict__ h4,    //[M, 4, H]
    __nv_bfloat16* __restrict__ batch_taps,  //[M, 3, H]
    int M, int tap_idx, int H
) {
    const int m = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || d >= H) return;
    const size_t base = static_cast<size_t>(m) * 4 * H;
    const float avg = 0.25f * (
        __bfloat162float(h4[base + 0 * H + d]) +
        __bfloat162float(h4[base + 1 * H + d]) +
        __bfloat162float(h4[base + 2 * H + d]) +
        __bfloat162float(h4[base + 3 * H + d])
    );
    batch_taps[(static_cast<size_t>(m) * 3 + tap_idx) * H + d] = __float2bfloat16(avg);
}

//============================================================================
//2. Fused DSpark KV post-processing:
//   RMSNorm(kv, kv_norm) -> RoPE(tail 64, theta=10000) -> Block-32 FP8 QDQ
//   -> scatter into win_kv_pool[slot, pos & 127, 512] (or in-place if null!)
//============================================================================
__global__ void dspark_kv_norm_rope_qdq_scatter_kernel(
    __nv_bfloat16* __restrict__ kv_buf,         //[N, 512]
    const __nv_bfloat16* __restrict__ kv_norm,  //[512]
    const int32_t* __restrict__ positions,      //[N]
    const float* __restrict__ freqs32,          //[32] (theta=10000)
    const int32_t* __restrict__ slot_ids,       //[N] (nullable)
    __nv_bfloat16* __restrict__ win_kv_pool,    //[max_slots, 128, 512] (nullable)
    int N, float eps
) {
    const int row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x; //256 threads

    __nv_bfloat16* xm = kv_buf + static_cast<size_t>(row) * kHeadDim;
    __shared__ __align__(16) __nv_bfloat16 sm_x[kHeadDim];
    __shared__ float sm_sq[8];

    const __nv_bfloat16 b0 = xm[tid];
    const __nv_bfloat16 b1 = xm[tid + 256];
    sm_x[tid]       = b0;
    sm_x[tid + 256] = b1;
    const float v0 = __bfloat162float(b0);
    const float v1 = __bfloat162float(b1);
    float sq = warp_reduce_sum(v0 * v0 + v1 * v1);
    if ((tid & 31) == 0) sm_sq[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += sm_sq[i];
        sm_sq[0] = rsqrtf(tot / static_cast<float>(kHeadDim) + eps);
    }
    __syncthreads();
    const float inv_rms = sm_sq[0];

    sm_x[tid]       = __float2bfloat16(__bfloat162float(kv_norm[tid])       * (v0 * inv_rms));
    sm_x[tid + 256] = __float2bfloat16(__bfloat162float(kv_norm[tid + 256]) * (v1 * inv_rms));
    __syncthreads();

    const int pos = __ldg(positions + row);
    if (tid < 32) {
        constexpr double kInvTwoPi = 0.15915494309189533577;
        constexpr double kTwoPi    = 6.28318530717958647693;
        const double xd = static_cast<double>(pos) * static_cast<double>(__ldg(freqs32 + tid));
        const float r   = static_cast<float>(xd - rint(xd * kInvTwoPi) * kTwoPi);
        float sn, cs;
        __sincosf(r, &sn, &cs);
        __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(sm_x + (kHeadDim - 64)) + tid;
        const float2 fv = __bfloat1622float2(*p2);
        *p2 = __floats2bfloat162_rn(fv.x * cs - fv.y * sn, fv.x * sn + fv.y * cs);
    }
    __syncthreads();

    __nv_bfloat16* dst = xm;
    if (win_kv_pool != nullptr && slot_ids != nullptr) {
        const int slot = __ldg(slot_ids + row);
        if (slot < 0) return;
        const int ridx = pos & (kSwaWin - 1);
        dst = win_kv_pool + (static_cast<size_t>(slot) * kSwaWin + ridx) * kHeadDim;
    }

    const int wid  = tid >> 5;
    const int lane = tid & 31;
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int kb = wid + pass * 8;
        const int d  = kb * 32 + lane;
        const float fv = __bfloat162float(sm_x[d]);
        float amax = fabsf(fv);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        }
        const float sc = (amax > 0.0f) ? fast_round_scale_pow2(amax / 448.0f) : 1.0f;
        const float inv_s = 1.0f / sc;
        dst[d] = __float2bfloat16(quant_dequant_fp8_e4m3_scalar(fv * inv_s) * sc);
    }
}

//============================================================================
//2b. Fused TP2 Half-N Split QKV Unpack + q_norm + kv_norm/RoPE/FP8-QDQ (1 launch!)
//    qkv_lo[M, n_qa_half + n_kv_half] = Rank 0 half; qkv_hi[...] = Rank 1 half
//    blockIdx.x == 0: Q RMSNorm -> qr_out[M, n_qa]
//    blockIdx.x == 1: KV RMSNorm + Tail-64 RoPE + Block-32 FP8 QDQ -> kv_out[M, 512]
//============================================================================
template <typename T>
__device__ __forceinline__ const T* dspark_pdl_acquire_ptr(const T* p) {
    asm volatile("" : "+l"(p) :: "memory");
    return p;
}

__global__ __launch_bounds__(256)
void qkv_half_unpack_norm_rope_kernel(
    const __nv_bfloat16* __restrict__ qkv_lo,
    const __nv_bfloat16* __restrict__ qkv_hi,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ kv_norm_w,
    const int32_t* __restrict__ positions,
    const float* __restrict__ freqs32,
    __nv_bfloat16* __restrict__ qr_out,
    __nv_bfloat16* __restrict__ kv_out,
    int M, int n_qa, float eps
) {
    const int m = blockIdx.y;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int n_qa_half = n_qa >> 1;
    const int n_kv_half = kHeadDim >> 1;
    const int half_stride = n_qa_half + n_kv_half;
    const __nv_bfloat16* lo_row = qkv_lo + static_cast<size_t>(m) * half_stride;
    const __nv_bfloat16* hi_row = qkv_hi + static_cast<size_t>(m) * half_stride;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
    lo_row = dspark_pdl_acquire_ptr(lo_row);
    hi_row = dspark_pdl_acquire_ptr(hi_row);
    __shared__ float sm_sq[8];

    if (blockIdx.x == 0) {
        float sq = 0.0f;
        for (int d = tid; d < n_qa; d += 256) {
            const __nv_bfloat16 bv = (d < n_qa_half) ? lo_row[d] : hi_row[d - n_qa_half];
            const float v = __bfloat162float(bv);
            sq = fmaf(v, v, sq);
        }
        float ws = warp_reduce_sum(sq);
        if ((tid & 31) == 0) sm_sq[tid >> 5] = ws;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            for (int i = 0; i < 8; ++i) tot += sm_sq[i];
            sm_sq[0] = rsqrtf(tot / static_cast<float>(n_qa) + eps);
        }
        __syncthreads();
        const float inv_rms = sm_sq[0];
        __nv_bfloat16* qdst = qr_out + static_cast<size_t>(m) * n_qa;
        for (int d = tid; d < n_qa; d += 256) {
            const __nv_bfloat16 bv = (d < n_qa_half) ? lo_row[d] : hi_row[d - n_qa_half];
            const float v = __bfloat162float(bv) * inv_rms * __bfloat162float(__ldg(q_norm_w + d));
            qdst[d] = __float2bfloat16(v);
        }
    } else {
        __shared__ __align__(16) __nv_bfloat16 sm_x[kHeadDim];
        const __nv_bfloat16 b0 = lo_row[n_qa_half + tid];
        const __nv_bfloat16 b1 = hi_row[n_qa_half + tid];
        sm_x[tid]       = b0;
        sm_x[tid + 256] = b1;
        const float v0 = __bfloat162float(b0);
        const float v1 = __bfloat162float(b1);
        float sq = warp_reduce_sum(v0 * v0 + v1 * v1);
        if ((tid & 31) == 0) sm_sq[tid >> 5] = sq;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            for (int i = 0; i < 8; ++i) tot += sm_sq[i];
            sm_sq[0] = rsqrtf(tot / static_cast<float>(kHeadDim) + eps);
        }
        __syncthreads();
        const float inv_rms = sm_sq[0];
        sm_x[tid]       = __float2bfloat16(__bfloat162float(__ldg(kv_norm_w + tid))       * (v0 * inv_rms));
        sm_x[tid + 256] = __float2bfloat16(__bfloat162float(__ldg(kv_norm_w + tid + 256)) * (v1 * inv_rms));
        __syncthreads();

        const int pos = __ldg(positions + m);
        if (tid < 32) {
            constexpr double kInvTwoPi = 0.15915494309189533577;
            constexpr double kTwoPi    = 6.28318530717958647693;
            const double xd = static_cast<double>(pos) * static_cast<double>(__ldg(freqs32 + tid));
            const float r   = static_cast<float>(xd - rint(xd * kInvTwoPi) * kTwoPi);
            float sn, cs;
            __sincosf(r, &sn, &cs);
            __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(sm_x + (kHeadDim - 64)) + tid;
            const float2 fv = __bfloat1622float2(*p2);
            *p2 = __floats2bfloat162_rn(fv.x * cs - fv.y * sn, fv.x * sn + fv.y * cs);
        }
        __syncthreads();

        __nv_bfloat16* dst = kv_out + static_cast<size_t>(m) * kHeadDim;
        const int wid  = tid >> 5;
        const int lane = tid & 31;
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int kb = wid + pass * 8;
            const int d  = kb * 32 + lane;
            const float fv = __bfloat162float(sm_x[d]);
            float amax = fabsf(fv);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
            }
            const float sc = (amax > 0.0f) ? fast_round_scale_pow2(amax / 448.0f) : 1.0f;
            const float inv_s = 1.0f / sc;
            dst[d] = __float2bfloat16(quant_dequant_fp8_e4m3_scalar(fv * inv_s) * sc);
        }
    }
    __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

//============================================================================
//2c. Fused TP4 Quarter-N Split QKV Unpack + q_norm + kv_norm/RoPE/FP8-QDQ (1 launch!)
//    qkv_4rank: 4 contiguous rank slabs of [M * (n_qa/4) | M * 128] BF16!
//============================================================================

//============================================================================
//3. Bidirectional DSpark Fused Tile Attention + Fused INVERSE RoPE on tail-64 dims
//   1 warp per (m_d = b*blk + j, hd_local) with vectorized uint4 loads/stores
//============================================================================
__global__ void dspark_bidir_flash_attn_kernel(
    const __nv_bfloat16* __restrict__ q_local,     //[B * blk, H_local, 512]
    const __nv_bfloat16* __restrict__ win_kv_pool, //[max_slots, 128, 512]
    const int32_t* __restrict__ slot_ids,          //[B]
    const int32_t* __restrict__ win_start,         //[B]
    const int32_t* __restrict__ win_count,         //[B]
    const __nv_bfloat16* __restrict__ chain1_kv,   //[B * blk, 512] (nullable, CHAIN2!)
    const __nv_bfloat16* __restrict__ draft_kv,    //[B * blk, 512]
    const float* __restrict__ attn_sink,           //[H_local]
    const int32_t* __restrict__ draft_positions,   //[B * blk]
    const float* __restrict__ freqs32,             //[32] (theta=10000)
    __nv_bfloat16* __restrict__ o_local,           //[B * blk, H_local, 512]
    int B, int blk, int H_local
) {
    const int H_local_eff = H_local & 0xFFFF;
    const int c1_cnt_arg  = H_local >> 16;
    const int m_d = blockIdx.y;
    const int hd  = blockIdx.x;
    const int M_d = B * blk;
    if (m_d >= M_d || hd >= H_local_eff) return;

    const int lane = threadIdx.x; //0..31, each lane holds 16 dims (d_base = lane * 16)
    const int b    = m_d / blk;
    const int d_base = lane * 16;

    const float4* q4 = reinterpret_cast<const float4*>(
        q_local + (static_cast<size_t>(m_d) * H_local_eff + hd) * kHeadDim + d_base);
    float4 qa = __ldg(q4);
    float4 qb = __ldg(q4 + 1);
    const __nv_bfloat162* q2a = reinterpret_cast<const __nv_bfloat162*>(&qa);
    const __nv_bfloat162* q2b = reinterpret_cast<const __nv_bfloat162*>(&qb);

    float q_reg[16];
    float o_acc[16];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fa = __bfloat1622float2(q2a[i]);
        float2 fb = __bfloat1622float2(q2b[i]);
        q_reg[2 * i + 0]     = fa.x; q_reg[2 * i + 1]     = fa.y;
        q_reg[8 + 2 * i + 0] = fb.x; q_reg[8 + 2 * i + 1] = fb.y;
    }
    #pragma unroll
    for (int i = 0; i < 16; ++i) o_acc[i] = 0.0f;

    constexpr float kLog2E = 1.4426950408889634f;
    const float scale_log2 = rsqrtf(static_cast<float>(kHeadDim)) * kLog2E;
    float m_max = attn_sink[hd] * kLog2E;
    float l_sum = 1.0f;

    auto attend_vec = [&](const __nv_bfloat16* kv_ptr) {
        const float4* k4 = reinterpret_cast<const float4*>(kv_ptr + d_base);
        float4 ka = __ldg(k4);
        float4 kb = __ldg(k4 + 1);
        const __nv_bfloat162* k2a = reinterpret_cast<const __nv_bfloat162*>(&ka);
        const __nv_bfloat162* k2b = reinterpret_cast<const __nv_bfloat162*>(&kb);
        float kv_reg[16];
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 fa = __bfloat1622float2(k2a[i]);
            float2 fb = __bfloat1622float2(k2b[i]);
            kv_reg[2 * i + 0]     = fa.x; kv_reg[2 * i + 1]     = fa.y;
            kv_reg[8 + 2 * i + 0] = fb.x; kv_reg[8 + 2 * i + 1] = fb.y;
            dot = fmaf(q_reg[2 * i + 0], fa.x, dot);
            dot = fmaf(q_reg[2 * i + 1], fa.y, dot);
            dot = fmaf(q_reg[8 + 2 * i + 0], fb.x, dot);
            dot = fmaf(q_reg[8 + 2 * i + 1], fb.y, dot);
        }
        dot = warp_reduce_sum(dot);
        dot = __shfl_sync(0xFFFFFFFFu, dot, 0);
        const float logit   = dot * scale_log2;
        const float new_max = fmaxf(m_max, logit);
        const float exp_old = exp2f(m_max - new_max);
        const float exp_new = exp2f(logit - new_max);
        l_sum = fmaf(l_sum, exp_old, exp_new);
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            o_acc[i] = fmaf(o_acc[i], exp_old, exp_new * kv_reg[i]);
        }
        m_max = new_max;
    };

    const int slot    = slot_ids[b];
    const int w_start = win_start[b];
    const int w_cnt   = win_count[b];
    const __nv_bfloat16* slot_win = win_kv_pool + static_cast<size_t>(slot) * kSwaWin * kHeadDim;
    for (int t = 0; t < w_cnt; ++t) {
        const int ridx = (w_start + t) & (kSwaWin - 1);
        attend_vec(slot_win + static_cast<size_t>(ridx) * kHeadDim);
    }
    if (chain1_kv != nullptr) {
        const int c1_cnt = (c1_cnt_arg > 0) ? c1_cnt_arg : blk;
        const __nv_bfloat16* c1_base = chain1_kv + static_cast<size_t>(b * blk) * kHeadDim;
        for (int j = 0; j < c1_cnt; ++j) {
            attend_vec(c1_base + static_cast<size_t>(j) * kHeadDim);
        }
    }
    const __nv_bfloat16* draft_base = draft_kv + static_cast<size_t>(b * blk) * kHeadDim;
    for (int j = 0; j < blk; ++j) {
        attend_vec(draft_base + static_cast<size_t>(j) * kHeadDim);
    }

    const float inv_l = 1.0f / l_sum;
    #pragma unroll
    for (int i = 0; i < 16; ++i) o_acc[i] *= inv_l;

    //Fused INVERSE RoPE on tail 64 dims [448..511] (lanes 28..31!)
    if (d_base >= kHeadDim - 64) {
        const int pos = draft_positions[m_d];
        const int pair_base = (d_base - (kHeadDim - 64)) >> 1;
        constexpr double kInvTwoPi = 0.15915494309189533577;
        constexpr double kTwoPi    = 6.28318530717958647693;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const double xd = static_cast<double>(pos) * static_cast<double>(__ldg(freqs32 + pair_base + p));
            const float r   = static_cast<float>(xd - rint(xd * kInvTwoPi) * kTwoPi);
            float sn, cs;
            __sincosf(r, &sn, &cs);
            const float x0 = o_acc[2 * p + 0];
            const float x1 = o_acc[2 * p + 1];
            //Inverse RoPE: conj(cos + i sin) = cos - i sin -> (x0*cs + x1*sn, -x0*sn + x1*cs)
            o_acc[2 * p + 0] = x0 * cs + x1 * sn;
            o_acc[2 * p + 1] = -x0 * sn + x1 * cs;
        }
    }

    __nv_bfloat16* o_dst = o_local + (static_cast<size_t>(m_d) * H_local_eff + hd) * kHeadDim + d_base;
    __nv_bfloat162 out2[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        out2[i] = __floats2bfloat162_rn(o_acc[2 * i + 0], o_acc[2 * i + 1]);
    }
    float4* o4 = reinterpret_cast<float4*>(o_dst);
    o4[0] = reinterpret_cast<const float4*>(out2)[0];
    o4[1] = reinterpret_cast<const float4*>(out2)[1];
}

//============================================================================
//3b. Blackwell BF16 Tensor Core Split-8 Bidirectional MQA-16 DSpark Attention
//    Reads win_kv ONCE across all 16 local heads (16x lower KV DRAM traffic!)
//    + fused FP64-reduced Inverse-RoPE on tail-64 dims, 0-Spill SASS.
//============================================================================
struct DsparkBidirTcScratch {
    float* part_o = nullptr;  // [cap_md, 8, 16, 512]
    float* part_m = nullptr;  // [cap_md, 8, 16]
    float* part_l = nullptr;  // [cap_md, 8, 16]
    int    cap_md = 0;
};
static DsparkBidirTcScratch g_dspark_tc_scratch;

static bool ensure_dspark_tc_scratch(int need_md, cudaStream_t stream) {
    if (need_md <= g_dspark_tc_scratch.cap_md && g_dspark_tc_scratch.part_o != nullptr) {
        return true;
    }
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone) {
        return false;
    }
    const int new_cap = (need_md < 64) ? 64 : ((need_md + 31) & ~31);
    if (g_dspark_tc_scratch.part_o) { cudaFree(g_dspark_tc_scratch.part_o); g_dspark_tc_scratch.part_o = nullptr; }
    if (g_dspark_tc_scratch.part_m) { cudaFree(g_dspark_tc_scratch.part_m); g_dspark_tc_scratch.part_m = nullptr; }
    if (g_dspark_tc_scratch.part_l) { cudaFree(g_dspark_tc_scratch.part_l); g_dspark_tc_scratch.part_l = nullptr; }
    g_dspark_tc_scratch.cap_md = 0;
    const size_t o_bytes = static_cast<size_t>(new_cap) * 8u * 16u * kHeadDim * sizeof(float);
    const size_t m_bytes = static_cast<size_t>(new_cap) * 8u * 16u * sizeof(float);
    if (cudaMalloc(&g_dspark_tc_scratch.part_o, o_bytes) != cudaSuccess) return false;
    if (cudaMalloc(&g_dspark_tc_scratch.part_m, m_bytes) != cudaSuccess) { cudaFree(g_dspark_tc_scratch.part_o); g_dspark_tc_scratch.part_o = nullptr; return false; }
    if (cudaMalloc(&g_dspark_tc_scratch.part_l, m_bytes) != cudaSuccess) { cudaFree(g_dspark_tc_scratch.part_o); cudaFree(g_dspark_tc_scratch.part_m); g_dspark_tc_scratch.part_o = nullptr; g_dspark_tc_scratch.part_m = nullptr; return false; }
    g_dspark_tc_scratch.cap_md = new_cap;
    return true;
}

template <int NSPLITS>
__global__ __launch_bounds__(256, 2)
void dspark_bidir_mqa16_tc_splitk_kernel(
    const __nv_bfloat16* __restrict__ q_local,     // [M_d, 16, 512]
    const __nv_bfloat16* __restrict__ win_kv_pool, // [max_slots, 128, 512]
    const int32_t* __restrict__ slot_ids,          // [B]
    const int32_t* __restrict__ win_start,         // [B]
    const int32_t* __restrict__ win_count,         // [B]
    const __nv_bfloat16* __restrict__ chain1_kv,   // [M_d, 512] (nullable)
    const __nv_bfloat16* __restrict__ draft_kv,    // [M_d, 512]
    float* __restrict__ part_o,                    // [M_d, NSPLITS, 16, 512]
    float* __restrict__ part_m,                    // [M_d, NSPLITS, 16]
    float* __restrict__ part_l,                    // [M_d, NSPLITS, 16]
    int B, int blk, int c1_cnt_arg
) {
    const int m_d = blockIdx.x;
    const int sp  = blockIdx.y;
    const int M_d = B * blk;
    if (m_d >= M_d || sp >= NSPLITS) return;

    const int b = m_d / blk;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tid4 = lane & 3;

    const int slot    = __ldg(slot_ids + b);
    const int w_start = __ldg(win_start + b);
    const int w_cnt   = __ldg(win_count + b);
    const int c1_cnt  = (chain1_kv != nullptr) ? ((c1_cnt_arg > 0) ? c1_cnt_arg : blk) : 0;
    const int t_tot   = w_cnt + c1_cnt + blk;

    const int chunk = (t_tot + NSPLITS - 1) / NSPLITS;
    const int t_beg = sp * chunk;
    const int t_end = (t_beg + chunk < t_tot) ? (t_beg + chunk) : t_tot;

    const size_t ml_base = (static_cast<size_t>(m_d) * NSPLITS + sp) * 16u;
    if (t_beg >= t_end) {
        if (tid < 16) {
            part_m[ml_base + tid] = -1e30f;
            part_l[ml_base + tid] = 0.0f;
        }
        return;
    }

    __shared__ __align__(16) __nv_bfloat16 smQ[16][512];
    __shared__ __align__(16) __nv_bfloat16 smKV[16][512];
    __shared__ float smS_part[8][16][16];
    __shared__ __nv_bfloat16 smP[16][16];
    __shared__ float sm_m[16];
    __shared__ float sm_l[16];
    __shared__ float sm_sc_old[16];

    // Load Q[16, 512] ONCE for all 8 warps (XOR-swizzled on 8-bf16 uint4 blocks)
    const __nv_bfloat16* q_base = q_local + static_cast<size_t>(m_d) * 16u * kHeadDim;
    for (int idx = tid; idx < 16 * 64; idx += 256) {
        const int r = idx >> 6;
        const int c8 = (idx & 63) << 3;
        const int cs = c8 ^ ((r & 3) << 3);
        *reinterpret_cast<uint4*>(&smQ[r][cs]) = __ldg(reinterpret_cast<const uint4*>(q_base + static_cast<size_t>(r) * kHeadDim + c8));
    }
    if (tid < 16) {
        sm_m[tid] = -1e30f;
        sm_l[tid] = 0.0f;
    }
    __syncthreads();

    float acc[8][4];
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        acc[ni][0] = 0.0f; acc[ni][1] = 0.0f; acc[ni][2] = 0.0f; acc[ni][3] = 0.0f;
    }

    constexpr float kLog2E = 1.4426950408889634f;
    const float scale_log2 = rsqrtf(static_cast<float>(kHeadDim)) * kLog2E;
    const __nv_bfloat16* slot_win = win_kv_pool + static_cast<size_t>(slot) * kSwaWin * kHeadDim;
    const __nv_bfloat16* c1_base  = (chain1_kv != nullptr) ? (chain1_kv + static_cast<size_t>(b * blk) * kHeadDim) : nullptr;
    const __nv_bfloat16* dr_base  = draft_kv + static_cast<size_t>(b * blk) * kHeadDim;

    for (int t0 = t_beg; t0 < t_end; t0 += 16) {
        const int nt = (t_end - t0 < 16) ? (t_end - t0) : 16;
        // Cooperative load of up to 16 KV vectors into smKV[16][512]
        for (int idx = tid; idx < 16 * 64; idx += 256) {
            const int j  = idx >> 6;
            const int c8 = (idx & 63) << 3;
            const int cs = c8 ^ ((j & 3) << 3);
            if (j < nt) {
                const int t = t0 + j;
                const __nv_bfloat16* src;
                if (t < w_cnt) {
                    const int ridx = (w_start + t) & (kSwaWin - 1);
                    src = slot_win + static_cast<size_t>(ridx) * kHeadDim;
                } else if (t < w_cnt + c1_cnt) {
                    src = c1_base + static_cast<size_t>(t - w_cnt) * kHeadDim;
                } else {
                    src = dr_base + static_cast<size_t>(t - w_cnt - c1_cnt) * kHeadDim;
                }
                *reinterpret_cast<uint4*>(&smKV[j][cs]) = __ldg(reinterpret_cast<const uint4*>(src + c8));
            } else {
                *reinterpret_cast<uint4*>(&smKV[j][cs]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        // QK Tensor Core phase: warp wid covers k = [wid*64 .. wid*64+63]
        float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const int r0 = group;
        const int r1 = group + 8;
        const int sw0 = (r0 & 3) << 3;
        const int sw1 = (r1 & 3) << 3;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int koff = (wid << 6) + (ks << 4);
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smQ[r0][(koff ^ sw0) + tid4 * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smQ[r1][(koff ^ sw1) + tid4 * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smQ[r0][((koff + 8) ^ sw0) + tid4 * 2]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smQ[r1][((koff + 8) ^ sw1) + tid4 * 2]);

            const int jb0 = group;
            const int swb0 = (jb0 & 3) << 3;
            const uint32_t b00 = *reinterpret_cast<const uint32_t*>(&smKV[jb0][(koff ^ swb0) + tid4 * 2]);
            const uint32_t b01 = *reinterpret_cast<const uint32_t*>(&smKV[jb0][((koff + 8) ^ swb0) + tid4 * 2]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(s0[0]), "+f"(s0[1]), "+f"(s0[2]), "+f"(s0[3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b00), "r"(b01)
            );

            const int jb1 = group + 8;
            const int swb1 = (jb1 & 3) << 3;
            const uint32_t b10 = *reinterpret_cast<const uint32_t*>(&smKV[jb1][(koff ^ swb1) + tid4 * 2]);
            const uint32_t b11 = *reinterpret_cast<const uint32_t*>(&smKV[jb1][((koff + 8) ^ swb1) + tid4 * 2]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(s1[0]), "+f"(s1[1]), "+f"(s1[2]), "+f"(s1[3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b10), "r"(b11)
            );
        }
        smS_part[wid][r0][tid4 * 2 + 0]     = s0[0];
        smS_part[wid][r0][tid4 * 2 + 1]     = s0[1];
        smS_part[wid][r1][tid4 * 2 + 0]     = s0[2];
        smS_part[wid][r1][tid4 * 2 + 1]     = s0[3];
        smS_part[wid][r0][8 + tid4 * 2 + 0] = s1[0];
        smS_part[wid][r0][8 + tid4 * 2 + 1] = s1[1];
        smS_part[wid][r1][8 + tid4 * 2 + 0] = s1[2];
        smS_part[wid][r1][8 + tid4 * 2 + 1] = s1[3];
        __syncthreads();

        // Online Softmax over 16 heads x 16 keys (1 half-warp per head!)
        {
            const int h = tid >> 4;
            const int j = tid & 15;
            float logit = -1e30f;
            if (j < nt) {
                float sum = smS_part[0][h][j] + smS_part[1][h][j] + smS_part[2][h][j] + smS_part[3][h][j]
                          + smS_part[4][h][j] + smS_part[5][h][j] + smS_part[6][h][j] + smS_part[7][h][j];
                logit = sum * scale_log2;
            }
            float tmax = logit;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                tmax = fmaxf(tmax, __shfl_xor_sync(0xFFFFFFFFu, tmax, off));
            }
            const float m_old = sm_m[h];
            const float m_new = fmaxf(m_old, tmax);
            const float e_old = (m_old > -1e29f) ? exp2f(m_old - m_new) : 0.0f;
            const float p = (j < nt) ? exp2f(logit - m_new) : 0.0f;
            float p_sum = p;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                p_sum += __shfl_xor_sync(0xFFFFFFFFu, p_sum, off);
            }
            smP[h][j] = __float2bfloat16(p);
            if (j == 0) {
                sm_sc_old[h] = e_old;
                sm_l[h] = fmaf(sm_l[h], e_old, p_sum);
                sm_m[h] = m_new;
            }
        }
        __syncthreads();

        // PV Tensor Core phase: warp wid owns 64 output dims [wid*64 .. wid*64+63]
        const float sc0 = sm_sc_old[r0];
        const float sc1 = sm_sc_old[r1];
        const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&smP[r0][tid4 * 2]);
        const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&smP[r1][tid4 * 2]);
        const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&smP[r0][8 + tid4 * 2]);
        const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&smP[r1][8 + tid4 * 2]);
        const int kr0 = tid4 * 2;
        const int kr1 = kr0 + 1;
        const int kr2 = kr0 + 8;
        const int kr3 = kr0 + 9;
        const int swk0 = (kr0 & 3) << 3;
        const int swk1 = (kr1 & 3) << 3;
        const int swk2 = (kr2 & 3) << 3;
        const int swk3 = (kr3 & 3) << 3;

        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            acc[ni][0] *= sc0; acc[ni][1] *= sc0;
            acc[ni][2] *= sc1; acc[ni][3] *= sc1;
            const int c = (wid << 6) + (ni << 3) + group;
            const int c_blk = c & ~7;
            const int c_rem = c & 7;
            const __nv_bfloat162 vb0 = __halves2bfloat162(smKV[kr0][(c_blk ^ swk0) + c_rem], smKV[kr1][(c_blk ^ swk1) + c_rem]);
            const __nv_bfloat162 vb1 = __halves2bfloat162(smKV[kr2][(c_blk ^ swk2) + c_rem], smKV[kr3][(c_blk ^ swk3) + c_rem]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&vb0);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&vb1);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(acc[ni][0]), "+f"(acc[ni][1]), "+f"(acc[ni][2]), "+f"(acc[ni][3])
                : "r"(pa0), "r"(pa1), "r"(pa2), "r"(pa3), "r"(b0), "r"(b1)
            );
        }
        __syncthreads();
    }

    // Store partial unnormalized FP32 output & (m, l)
    float* po_base = part_o + (static_cast<size_t>(m_d) * NSPLITS + sp) * 16u * kHeadDim;
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
        const int c = (wid << 6) + (ni << 3) + tid4 * 2;
        po_base[static_cast<size_t>(group) * kHeadDim + c + 0]       = acc[ni][0];
        po_base[static_cast<size_t>(group) * kHeadDim + c + 1]       = acc[ni][1];
        po_base[static_cast<size_t>(group + 8) * kHeadDim + c + 0]   = acc[ni][2];
        po_base[static_cast<size_t>(group + 8) * kHeadDim + c + 1]   = acc[ni][3];
    }
    if (tid < 16) {
        part_m[ml_base + tid] = sm_m[tid];
        part_l[ml_base + tid] = sm_l[tid];
    }
}

template <int NSPLITS>
__global__ __launch_bounds__(256, 4)
void dspark_bidir_mqa16_combine_invrope_kernel(
    const float* __restrict__ part_o,        // [M_d, NSPLITS, 16, 512]
    const float* __restrict__ part_m,        // [M_d, NSPLITS, 16]
    const float* __restrict__ part_l,        // [M_d, NSPLITS, 16]
    const float* __restrict__ attn_sink,     // [16]
    const int32_t* __restrict__ draft_pos,   // [M_d]
    const float* __restrict__ freqs32,       // [32]
    __nv_bfloat16* __restrict__ o_local,     // [M_d, 16, 512]
    int M_d
) {
    const int hd  = blockIdx.x;
    const int m_d = blockIdx.y;
    if (hd >= 16 || m_d >= M_d) return;

    const int tid = threadIdx.x; // 0..255 -> owns dim pair (tid*2, tid*2 + 1)
    constexpr float kLog2E = 1.4426950408889634f;
    float m_max = attn_sink[hd] * kLog2E;

    float pm[NSPLITS];
    float pl[NSPLITS];
    #pragma unroll
    for (int s = 0; s < NSPLITS; ++s) {
        const size_t idx = (static_cast<size_t>(m_d) * NSPLITS + s) * 16u + hd;
        pm[s] = part_m[idx];
        pl[s] = part_l[idx];
        if (pl[s] > 0.0f) m_max = fmaxf(m_max, pm[s]);
    }

    float l_tot = exp2f(attn_sink[hd] * kLog2E - m_max);
    float v0 = 0.0f, v1 = 0.0f;
    const int d = tid * 2;
    #pragma unroll
    for (int s = 0; s < NSPLITS; ++s) {
        if (pl[s] > 0.0f) {
            const float w = exp2f(pm[s] - m_max);
            l_tot = fmaf(pl[s], w, l_tot);
            const float* po = part_o + ((static_cast<size_t>(m_d) * NSPLITS + s) * 16u + hd) * kHeadDim + d;
            const float2 pv = *reinterpret_cast<const float2*>(po);
            v0 = fmaf(pv.x, w, v0);
            v1 = fmaf(pv.y, w, v1);
        }
    }
    const float inv_l = 1.0f / l_tot;
    v0 *= inv_l;
    v1 *= inv_l;

    // Fused exact FP64-reduced Inverse RoPE on tail-64 dims [448..511] (tid 224..255)
    if (tid >= 224) {
        const int pair_idx = tid - 224;
        const int pos = __ldg(draft_pos + m_d);
        constexpr double kInvTwoPi = 0.15915494309189533577;
        constexpr double kTwoPi    = 6.28318530717958647693;
        const double xd = static_cast<double>(pos) * static_cast<double>(__ldg(freqs32 + pair_idx));
        const float r   = static_cast<float>(xd - rint(xd * kInvTwoPi) * kTwoPi);
        float sn, cs;
        __sincosf(r, &sn, &cs);
        const float nx0 = v0 * cs + v1 * sn;
        const float nx1 = -v0 * sn + v1 * cs;
        v0 = nx0;
        v1 = nx1;
    }

    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(o_local + (static_cast<size_t>(m_d) * 16u + hd) * kHeadDim + d);
    *o2 = __floats2bfloat162_rn(v0, v1);
}

//============================================================================
//4. Fused Markov-256 Add + Multi-CTA Local Argmax + 4-GPU Butterfly P2P Argmax
//   100% CUDA Graph captureable -> ZERO CPU sync across all 5 draft tokens!
//============================================================================
struct __align__(8) ValIdPair {
    float   val;
    int32_t id;
};


__global__ void dspark_final_local_argmax_kernel(
    const ValIdPair* __restrict__ part_in, //[B, n_ctas]
    ValIdPair* __restrict__ local_best,    //[B]
    int B, int n_ctas
) {
    const int bi = blockIdx.x;
    if (bi >= B) return;
    const int lane = threadIdx.x; //32 threads
    float   bv  = -1e30f;
    int32_t bid = 0x7FFFFFFF;
    for (int c = lane; c < n_ctas; c += 32) {
        ValIdPair p = part_in[bi * n_ctas + c];
        if (p.val > bv || (p.val == bv && p.id < bid)) {
            bv  = p.val;
            bid = p.id;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float   ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bid, off);
        if (ov > bv || (ov == bv && oi < bid)) {
            bv  = ov;
            bid = oi;
        }
    }
    if (lane == 0) {
        local_best[bi] = ValIdPair{bv, bid};
    }
}

//1-Block 2-Stage NUMA Butterfly P2P Argmax Reduce across 4 GPUs (8*B bytes, ~6 us, CUDA-Graph safe!)

//============================================================================
//5. Fast Multi-Row Local Argmax for M-token Verification Logits [M, V_local]
//============================================================================
__global__ void argmax_rows_part_kernel(
    const float* __restrict__ logits, //[M, V_local]
    ValIdPair* __restrict__ part_out, //[M, n_ctas]
    int M, int V_local, int vocab_off
) {
    const int m = blockIdx.y;
    if (m >= M) return;
    const int tid = threadIdx.x; //256
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int stride = gridDim.x * blockDim.x;
    const int start  = blockIdx.x * blockDim.x + tid;

    const float* row = logits + static_cast<size_t>(m) * V_local;
    float   bv  = -1e30f;
    int32_t bid = 0x7FFFFFFF;
    for (int v = start; v < V_local; v += stride) {
        float val = __ldg(row + v);
        int32_t gid = vocab_off + v;
        if (val > bv || (val == bv && gid < bid)) {
            bv  = val;
            bid = gid;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float   ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bid, off);
        if (ov > bv || (ov == bv && oi < bid)) {
            bv  = ov;
            bid = oi;
        }
    }
    __shared__ float   s_v[8];
    __shared__ int32_t s_id[8];
    if (lane == 0) { s_v[wid] = bv; s_id[wid] = bid; }
    __syncthreads();
    if (tid == 0) {
        float   mv = -1e30f;
        int32_t mi = 0x7FFFFFFF;
        for (int w = 0; w < 8; ++w) {
            if (s_v[w] > mv || (s_v[w] == mv && s_id[w] < mi)) {
                mv = s_v[w]; mi = s_id[w];
            }
        }
        part_out[m * gridDim.x + blockIdx.x] = ValIdPair{mv, mi};
    }
}

//============================================================================
//6. Exact Speculative KV Rollback Kernels (win_ring snapshot/restore + even carry restore)
//============================================================================
__global__ void spec_win_ring_snapshot_kernel(
    const __nv_bfloat16* __restrict__ win_ring, //[max_slots, num_layers, 128, 512]
    __nv_bfloat16* __restrict__ snap_ring,      //[num_layers, kMaxSnap, 512]
    int slot_id, int base_pos, int snap_cnt, int num_layers
) {
    const int j     = blockIdx.z;
    const int layer = blockIdx.y;
    const int d     = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= snap_cnt || j >= kMaxSnap || layer >= num_layers || d >= kHeadDim) return;
    const int ridx = (base_pos + j) & (kSwaWin - 1);
    const size_t src = (((static_cast<size_t>(slot_id) * num_layers + layer) * kSwaWin) + ridx) * kHeadDim + d;
    const size_t dst = ((static_cast<size_t>(layer) * kMaxSnap) + j) * kHeadDim + d;
    snap_ring[dst] = win_ring[src];
}

__global__ void spec_win_ring_restore_kernel(
    const __nv_bfloat16* __restrict__ snap_ring, //[num_layers, kMaxSnap, 512]
    __nv_bfloat16* __restrict__ win_ring,        //[max_slots, num_layers, 128, 512]
    int slot_id, int base_pos, int new_len, int restore_cnt, int num_layers
) {
    const int j     = blockIdx.z;
    const int layer = blockIdx.y;
    const int d     = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= restore_cnt || layer >= num_layers || d >= kHeadDim) return;
    const int pos    = new_len + j;
    const int snap_j = pos - base_pos;
    if (snap_j < 0 || snap_j >= kMaxSnap) return;
    const int ridx   = pos & (kSwaWin - 1);
    const size_t src = ((static_cast<size_t>(layer) * kMaxSnap) + snap_j) * kHeadDim + d;
    const size_t dst = (((static_cast<size_t>(slot_id) * num_layers + layer) * kSwaWin) + ridx) * kHeadDim + d;
    win_ring[dst] = snap_ring[src];
}

__global__ void spec_carry_restore_kernel(
    const __nv_bfloat16* __restrict__ even_ring_ckv,   //[4, max_slots, 4, 512]
    const __nv_bfloat16* __restrict__ even_ring_cgate, //[4, max_slots, 4, 512]
    __nv_bfloat16* __restrict__ carry_ckv,             //[4, max_slots, 512]
    __nv_bfloat16* __restrict__ carry_cgate,           //[4, max_slots, 512]
    int slot_id, int max_slots, int new_len
) {
    if ((new_len & 1) == 0) return;
    const int kv_src = blockIdx.y; //0, 1, 2 (ratio==2 sources)
    const int d      = blockIdx.x * blockDim.x + threadIdx.x;
    if (kv_src >= 3 || d >= kHeadDim) return;
    const int e_slot = ((new_len - 1) >> 1) & 15;
    const size_t src = (((static_cast<size_t>(kv_src) * max_slots + slot_id) * 16) + e_slot) * kHeadDim + d;
    const size_t dst = (static_cast<size_t>(kv_src) * max_slots + slot_id) * kHeadDim + d;
    carry_ckv[dst]   = even_ring_ckv[src];
    carry_cgate[dst] = even_ring_cgate[src];
}

extern "C" {

int naizi_capture_mhc_mean_tap_bf16(
    const void* h4_bf16, void* batch_taps_bf16,
    int M, int tap_idx, int H, cudaStream_t stream
) {
    if (M <= 0) return 0;
    dim3 block(256);
    dim3 grid((H + 255) / 256, M);
    capture_mhc_mean_tap_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(h4_bf16),
        reinterpret_cast<__nv_bfloat16*>(batch_taps_bf16),
        M, tap_idx, H
    );
    return (int)cudaGetLastError();
}



int naizi_qkv_half_unpack_norm_rope_bf16(
    const void* qkv_lo_bf16, const void* qkv_hi_bf16,
    const void* q_norm_bf16, const void* kv_norm_bf16,
    const int32_t* positions, const float* freqs32,
    void* qr_out_bf16, void* kv_out_bf16,
    int M, int n_qa, float eps, cudaStream_t stream
) {
    if (M <= 0) return 0;
    if (n_qa <= 0 || (n_qa & 1) != 0) return (int)cudaErrorInvalidValue;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(2, M);
    cfg.blockDim = dim3(256);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    cudaError_t launch_err = cudaLaunchKernelEx(
        &cfg, qkv_half_unpack_norm_rope_kernel,
        reinterpret_cast<const __nv_bfloat16*>(qkv_lo_bf16),
        reinterpret_cast<const __nv_bfloat16*>(qkv_hi_bf16),
        reinterpret_cast<const __nv_bfloat16*>(q_norm_bf16),
        reinterpret_cast<const __nv_bfloat16*>(kv_norm_bf16),
        positions, freqs32,
        reinterpret_cast<__nv_bfloat16*>(qr_out_bf16),
        reinterpret_cast<__nv_bfloat16*>(kv_out_bf16),
        M, n_qa, eps
    );
    return (int)(launch_err != cudaSuccess ? launch_err : cudaGetLastError());
}

int naizi_dspark_kv_norm_rope_qdq_scatter_bf16(
    void* kv_bf16, const void* kv_norm_bf16,
    const int32_t* positions, const float* freqs32,
    const int32_t* slot_ids, void* win_kv_pool_bf16,
    int N, float eps, cudaStream_t stream
) {
    if (N <= 0) return 0;
    dspark_kv_norm_rope_qdq_scatter_kernel<<<N, 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(kv_bf16),
        reinterpret_cast<const __nv_bfloat16*>(kv_norm_bf16),
        positions, freqs32, slot_ids,
        reinterpret_cast<__nv_bfloat16*>(win_kv_pool_bf16),
        N, eps
    );
    return (int)cudaGetLastError();
}

int naizi_dspark_prealloc_bidir_tc(int max_md, cudaStream_t stream) {
    if (max_md <= 0) return 0;
    return ensure_dspark_tc_scratch(max_md, stream) ? 0 : -1;
}

int naizi_dspark_bidir_flash_attn_bf16(
    const void* q_local_bf16, const void* win_kv_pool_bf16,
    const int32_t* slot_ids, const int32_t* win_start, const int32_t* win_count,
    const void* chain1_kv_bf16,
    const void* draft_kv_bf16, const float* attn_sink,
    const int32_t* draft_positions, const float* freqs32,
    void* o_local_bf16, int B, int blk, int H_local, cudaStream_t stream
) {
    if (B <= 0 || blk <= 0) return 0;
    const int M_d = B * blk;
    const int H_local_eff = H_local & 0xFFFF;
    const int c1_cnt_arg  = H_local >> 16;
    static int use_tc_bidir = -1;
    if (use_tc_bidir < 0) {
        const char* env = getenv("NAIZI_DSPARK_BIDIR_TC");
        use_tc_bidir = (env && env[0] == '0') ? 0 : 1;
    }
    if (use_tc_bidir && H_local_eff == 16 && ensure_dspark_tc_scratch(M_d, stream)) {
        constexpr int kSplits = 4;
        dim3 g_sk(M_d, kSplits);
        dspark_bidir_mqa16_tc_splitk_kernel<kSplits><<<g_sk, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_local_bf16),
            reinterpret_cast<const __nv_bfloat16*>(win_kv_pool_bf16),
            slot_ids, win_start, win_count,
            reinterpret_cast<const __nv_bfloat16*>(chain1_kv_bf16),
            reinterpret_cast<const __nv_bfloat16*>(draft_kv_bf16),
            g_dspark_tc_scratch.part_o,
            g_dspark_tc_scratch.part_m,
            g_dspark_tc_scratch.part_l,
            B, blk, c1_cnt_arg
        );
        dim3 g_cb(16, M_d);
        dspark_bidir_mqa16_combine_invrope_kernel<kSplits><<<g_cb, 256, 0, stream>>>(
            g_dspark_tc_scratch.part_o,
            g_dspark_tc_scratch.part_m,
            g_dspark_tc_scratch.part_l,
            attn_sink, draft_positions, freqs32,
            reinterpret_cast<__nv_bfloat16*>(o_local_bf16),
            M_d
        );
        return (int)cudaGetLastError();
    }
    dim3 grid(H_local_eff, M_d);
    dspark_bidir_flash_attn_kernel<<<grid, 32, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q_local_bf16),
        reinterpret_cast<const __nv_bfloat16*>(win_kv_pool_bf16),
        slot_ids, win_start, win_count,
        reinterpret_cast<const __nv_bfloat16*>(chain1_kv_bf16),
        reinterpret_cast<const __nv_bfloat16*>(draft_kv_bf16),
        attn_sink, draft_positions, freqs32,
        reinterpret_cast<__nv_bfloat16*>(o_local_bf16),
        B, blk, H_local
    );
    return (int)cudaGetLastError();
}


int naizi_argmax_rows_f32(
    const float* logits_f32,
    void* part_scratch,
    void* out_pairs_8b,
    int M, int V_local, int vocab_off, cudaStream_t stream
) {
    if (M <= 0) return 0;
    const int n_ctas = 32;
    ValIdPair* part = reinterpret_cast<ValIdPair*>(part_scratch);
    ValIdPair* out  = reinterpret_cast<ValIdPair*>(out_pairs_8b);
    dim3 grid(n_ctas, M);
    argmax_rows_part_kernel<<<grid, 256, 0, stream>>>(logits_f32, part, M, V_local, vocab_off);
    dspark_final_local_argmax_kernel<<<M, 32, 0, stream>>>(part, out, M, n_ctas);
    return (int)cudaGetLastError();
}

int naizi_spec_win_ring_snapshot_bf16(
    const void* win_ring_bf16, void* snap_ring_bf16,
    int slot_id, int base_pos, int snap_cnt, int num_layers, cudaStream_t stream
) {
    if (snap_cnt <= 0) return 0;
    dim3 grid((kHeadDim + 255) / 256, num_layers, snap_cnt);
    spec_win_ring_snapshot_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(win_ring_bf16),
        reinterpret_cast<__nv_bfloat16*>(snap_ring_bf16),
        slot_id, base_pos, snap_cnt, num_layers
    );
    return (int)cudaGetLastError();
}

int naizi_spec_win_ring_restore_bf16(
    const void* snap_ring_bf16, void* win_ring_bf16,
    int slot_id, int base_pos, int new_len, int restore_cnt, int num_layers, cudaStream_t stream
) {
    if (restore_cnt <= 0) return 0;
    dim3 grid((kHeadDim + 255) / 256, num_layers, restore_cnt);
    spec_win_ring_restore_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(snap_ring_bf16),
        reinterpret_cast<__nv_bfloat16*>(win_ring_bf16),
        slot_id, base_pos, new_len, restore_cnt, num_layers
    );
    return (int)cudaGetLastError();
}

int naizi_spec_carry_restore_bf16(
    const void* even_ring_ckv, const void* even_ring_cgate,
    void* carry_ckv, void* carry_cgate,
    int slot_id, int max_slots, int new_len, cudaStream_t stream
) {
    if ((new_len & 1) == 0) return 0;
    dim3 grid((kHeadDim + 255) / 256, 3);
    spec_carry_restore_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(even_ring_ckv),
        reinterpret_cast<const __nv_bfloat16*>(even_ring_cgate),
        reinterpret_cast<__nv_bfloat16*>(carry_ckv),
        reinterpret_cast<__nv_bfloat16*>(carry_cgate),
        slot_id, max_slots, new_len
    );
    return (int)cudaGetLastError();
}

__global__ void gather_rows_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__ row_ids,
    __nv_bfloat16* __restrict__ dst,
    int count, int row_elems
) {
    const int r = blockIdx.x;
    if (r >= count) return;
    const int src_r = row_ids[r];
    const float4* s4 = reinterpret_cast<const float4*>(src + static_cast<size_t>(src_r) * row_elems);
    float4* d4 = reinterpret_cast<float4*>(dst + static_cast<size_t>(r) * row_elems);
    const int n4 = row_elems >> 3;
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        d4[i] = __ldg(s4 + i);
    }
}

int naizi_gather_rows_bf16(
    const void* src_bf16, const int32_t* row_ids, void* dst_bf16,
    int count, int row_elems, cudaStream_t stream
) {
    if (count <= 0) return 0;
    gather_rows_bf16_kernel<<<count, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(src_bf16),
        row_ids,
        reinterpret_cast<__nv_bfloat16*>(dst_bf16),
        count, row_elems
    );
    return (int)cudaGetLastError();
}

} //extern "C"
