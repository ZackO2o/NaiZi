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
        const float angle = static_cast<float>(pos) * __ldg(freqs32 + tid);
        float sn, cs;
        sincosf(angle, &sn, &cs);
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
    const int tid = threadIdx.x; //256 threads
    const int n_qa_half = n_qa >> 1;
    const int n_kv_half = kHeadDim >> 1; //256
    const int half_stride = n_qa_half + n_kv_half;
    const __nv_bfloat16* lo_row = qkv_lo + static_cast<size_t>(m) * half_stride;
    const __nv_bfloat16* hi_row = qkv_hi + static_cast<size_t>(m) * half_stride;

    __shared__ float sm_sq[8];

    if (blockIdx.x == 0) {
        //Q RMSNorm over [n_qa] (1536 = 6 * 256)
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
        //KV RMSNorm + Tail-64 RoPE + Block-32 FP8 QDQ -> kv_out[m, 512]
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
            const float angle = static_cast<float>(pos) * __ldg(freqs32 + tid);
            float sn, cs;
            sincosf(angle, &sn, &cs);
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;");
#endif
}

//============================================================================
//2c. Fused TP4 Quarter-N Split QKV Unpack + q_norm + kv_norm/RoPE/FP8-QDQ (1 launch!)
//    qkv_4rank: 4 contiguous rank slabs of [M * (n_qa/4) | M * 128] BF16!
//============================================================================
__global__ __launch_bounds__(256)
void qkv_split4_unpack_norm_rope_kernel(
    const __nv_bfloat16* __restrict__ qkv_4rank,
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
    const int n_qa_q = n_qa >> 2;
    const int n_kv_q = kHeadDim >> 2; // 128
    const size_t qa_slab = static_cast<size_t>(M) * n_qa_q;
    const size_t rank_slab = static_cast<size_t>(M) * (n_qa_q + n_kv_q);

    __shared__ float sm_sq[8];

    if (blockIdx.x == 0) {
        float sq = 0.0f;
        for (int d = tid; d < n_qa; d += 256) {
            const int r = d / n_qa_q;
            const int c = d - r * n_qa_q;
            const float v = __bfloat162float(qkv_4rank[r * rank_slab + static_cast<size_t>(m) * n_qa_q + c]);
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
            const int r = d / n_qa_q;
            const int c = d - r * n_qa_q;
            const float v = __bfloat162float(qkv_4rank[r * rank_slab + static_cast<size_t>(m) * n_qa_q + c])
                          * inv_rms * __bfloat162float(__ldg(q_norm_w + d));
            qdst[d] = __float2bfloat16(v);
        }
    } else {
        __shared__ __align__(16) __nv_bfloat16 sm_x[kHeadDim];
        const int r0 = tid >> 7, c0 = tid & 127;
        const int r1 = 2 + r0;
        const __nv_bfloat16 b0 = qkv_4rank[r0 * rank_slab + qa_slab + static_cast<size_t>(m) * n_kv_q + c0];
        const __nv_bfloat16 b1 = qkv_4rank[r1 * rank_slab + qa_slab + static_cast<size_t>(m) * n_kv_q + c0];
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
            const float angle = static_cast<float>(pos) * __ldg(freqs32 + tid);
            float sn, cs;
            sincosf(angle, &sn, &cs);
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;");
#endif
}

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
    const int m_d = blockIdx.y;
    const int hd  = blockIdx.x;
    const int M_d = B * blk;
    if (m_d >= M_d || hd >= H_local) return;

    const int lane = threadIdx.x; //0..31, each lane holds 16 dims (d_base = lane * 16)
    const int b    = m_d / blk;
    const int d_base = lane * 16;

    const float4* q4 = reinterpret_cast<const float4*>(
        q_local + (static_cast<size_t>(m_d) * H_local + hd) * kHeadDim + d_base);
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
        const __nv_bfloat16* c1_base = chain1_kv + static_cast<size_t>(b * blk) * kHeadDim;
        for (int j = 0; j < blk; ++j) {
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
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            const float angle = static_cast<float>(pos) * __ldg(freqs32 + pair_base + p);
            float sn, cs;
            sincosf(angle, &sn, &cs);
            const float x0 = o_acc[2 * p + 0];
            const float x1 = o_acc[2 * p + 1];
            //Inverse RoPE: conj(cos + i sin) = cos - i sin -> (x0*cs + x1*sn, -x0*sn + x1*cs)
            o_acc[2 * p + 0] = x0 * cs + x1 * sn;
            o_acc[2 * p + 1] = -x0 * sn + x1 * cs;
        }
    }

    __nv_bfloat16* o_dst = o_local + (static_cast<size_t>(m_d) * H_local + hd) * kHeadDim + d_base;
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
//4. Fused Markov-256 Add + Multi-CTA Local Argmax + 4-GPU Butterfly P2P Argmax
//   100% CUDA Graph captureable -> ZERO CPU sync across all 5 draft tokens!
//============================================================================
struct __align__(8) ValIdPair {
    float   val;
    int32_t id;
};

__global__ void dspark_markov_part_argmax_kernel(
    const float* __restrict__ base_logits,       //[B * K, V_local]
    const int32_t* __restrict__ prev_toks,       //[B]
    const __nv_bfloat16* __restrict__ mk_embed,  //[V_total, 256]
    const __nv_bfloat16* __restrict__ mk_head,   //[V_local, 256]
    ValIdPair* __restrict__ part_out,            //[B, n_ctas]
    int B, int K, int step_j, int V_local, int vocab_off, int D_mk
) {
    const int bi = blockIdx.y;
    if (bi >= B) return;
    const int tid = threadIdx.x; //256 threads = 8 warps
    const int wid = tid >> 5;
    const int lane = tid & 31;

    //Cache mk_embed[prev_tok] (256 BF16 = 512 B) in SMEM once per block!
    __shared__ __align__(16) __nv_bfloat16 s_emb[256];
    const int ptok = __ldg(prev_toks + bi);
    if (tid < D_mk) {
        s_emb[tid] = (ptok >= 0) ? __ldg(mk_embed + static_cast<size_t>(ptok) * D_mk + tid) : __float2bfloat16(0.0f);
    }
    __syncthreads();

    const float* base_row = base_logits + static_cast<size_t>(bi * K + step_j) * V_local;
    const int total_warps = gridDim.x * 8;
    const int g_warp      = blockIdx.x * 8 + wid;

    //Preload s_emb into 4 x bf162 registers per lane (32 lanes * 8 elems = exact 256!)
    const float4 e4 = *reinterpret_cast<const float4*>(s_emb + lane * 8);
    const __nv_bfloat162* e2 = reinterpret_cast<const __nv_bfloat162*>(&e4);

    float   best_v  = -1e30f;
    int32_t best_id = 0x7FFFFFFF;

    for (int v = g_warp; v < V_local; v += total_warps) {
        const float4 h4 = __ldg(reinterpret_cast<const float4*>(mk_head + static_cast<size_t>(v) * D_mk + lane * 8));
        const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&h4);

        __nv_bfloat162 acc2 = __hmul2(e2[0], h2[0]);
        acc2 = __hfma2(e2[1], h2[1], acc2);
        acc2 = __hfma2(e2[2], h2[2], acc2);
        acc2 = __hfma2(e2[3], h2[3], acc2);
        float2 fv = __bfloat1622float2(acc2);
        float dot = warp_reduce_sum(fv.x + fv.y);
        if (lane == 0) {
            float sc = __ldg(base_row + v) + dot;
            int32_t gid = vocab_off + v;
            if (sc > best_v || (sc == best_v && gid < best_id)) {
                best_v  = sc;
                best_id = gid;
            }
        }
    }

    __shared__ float   s_v[8];
    __shared__ int32_t s_id[8];
    if (lane == 0) {
        s_v[wid]  = best_v;
        s_id[wid] = best_id;
    }
    __syncthreads();

    if (tid == 0) {
        float   bv = -1e30f;
        int32_t bi_id = 0x7FFFFFFF;
        for (int w = 0; w < 8; ++w) {
            if (s_v[w] > bv || (s_v[w] == bv && s_id[w] < bi_id)) {
                bv    = s_v[w];
                bi_id = s_id[w];
            }
        }
        part_out[bi * gridDim.x + blockIdx.x] = ValIdPair{bv, bi_id};
    }
}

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
__global__ void dspark_p2p_argmax_butterfly_kernel(
    int rank,
    const ValIdPair* __restrict__ local_best, //[B]
    void* p1_rx0, void* p1_rx1,
    void* l1_rx0, void* l1_rx1,
    void* p2_rx0, void* p2_rx1,
    void* l2_rx0, void* l2_rx1,
    uint32_t* p1_flag, uint32_t* l1_flag,
    uint32_t* p2_flag, uint32_t* l2_flag,
    uint32_t* d_seq_counter,
    int32_t* __restrict__ next_prev_toks,     //[B] (nullable)
    int32_t* __restrict__ draft_out,          //[B * K]
    int B, int K, int step_j
) {
    const int tid = threadIdx.x;
    __shared__ uint32_t s_seq;
    if (tid == 0) s_seq = (*d_seq_counter) + 1u;
    __syncthreads();
    const uint32_t seq = s_seq;
    const uint32_t buf = seq & 1u;

    ValIdPair* peer1_dst = reinterpret_cast<ValIdPair*>(buf ? p1_rx1 : p1_rx0);
    const volatile ValIdPair* loc1_src = reinterpret_cast<const volatile ValIdPair*>(buf ? l1_rx1 : l1_rx0);
    ValIdPair* peer2_dst = reinterpret_cast<ValIdPair*>(buf ? p2_rx1 : p2_rx0);
    const volatile ValIdPair* loc2_src = reinterpret_cast<const volatile ValIdPair*>(buf ? l2_rx1 : l2_rx0);

    //Stage 1: Intra-NUMA (0<->1, 2<->3)
    if (tid < B) {
        peer1_dst[tid] = local_best[tid];
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        *reinterpret_cast<volatile uint32_t*>(p1_flag) = seq;
        __threadfence_system();
        volatile uint32_t* lf = reinterpret_cast<volatile uint32_t*>(l1_flag);
        while (*lf < seq) {}
        __threadfence_system();
    }
    __syncthreads();

    //Stage 2: Cross-NUMA (0<->2, 1<->3)
    ValIdPair s1_best;
    if (tid < B) {
        ValIdPair a = local_best[tid];
        ValIdPair b;
        b.val = loc1_src[tid].val;
        b.id  = loc1_src[tid].id;
        s1_best = (b.val > a.val || (b.val == a.val && b.id < a.id)) ? b : a;
        peer2_dst[tid] = s1_best;
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        *reinterpret_cast<volatile uint32_t*>(p2_flag) = seq;
        __threadfence_system();
        volatile uint32_t* lf = reinterpret_cast<volatile uint32_t*>(l2_flag);
        while (*lf < seq) {}
        __threadfence_system();
        *d_seq_counter = seq;
    }
    __syncthreads();

    if (tid < B) {
        ValIdPair c;
        c.val = loc2_src[tid].val;
        c.id  = loc2_src[tid].id;
        ValIdPair fin = (c.val > s1_best.val || (c.val == s1_best.val && c.id < s1_best.id)) ? c : s1_best;
        if (next_prev_toks != nullptr) next_prev_toks[tid] = fin.id;
        draft_out[tid * K + step_j] = fin.id;
    }
}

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
    if (j >= snap_cnt || layer >= num_layers || d >= kHeadDim) return;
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
    cudaLaunchKernelEx(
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
    return (int)cudaGetLastError();
}

int naizi_qkv_split4_unpack_norm_rope_bf16(
    const void* qkv_4rank_bf16,
    const void* q_norm_bf16, const void* kv_norm_bf16,
    const int32_t* positions, const float* freqs32,
    void* qr_out_bf16, void* kv_out_bf16,
    int M, int n_qa, float eps, cudaStream_t stream
) {
    if (M <= 0) return 0;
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
    cudaLaunchKernelEx(
        &cfg, qkv_split4_unpack_norm_rope_kernel,
        reinterpret_cast<const __nv_bfloat16*>(qkv_4rank_bf16),
        reinterpret_cast<const __nv_bfloat16*>(q_norm_bf16),
        reinterpret_cast<const __nv_bfloat16*>(kv_norm_bf16),
        positions, freqs32,
        reinterpret_cast<__nv_bfloat16*>(qr_out_bf16),
        reinterpret_cast<__nv_bfloat16*>(kv_out_bf16),
        M, n_qa, eps
    );
    return (int)cudaGetLastError();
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

int naizi_dspark_bidir_flash_attn_bf16(
    const void* q_local_bf16, const void* win_kv_pool_bf16,
    const int32_t* slot_ids, const int32_t* win_start, const int32_t* win_count,
    const void* chain1_kv_bf16,
    const void* draft_kv_bf16, const float* attn_sink,
    const int32_t* draft_positions, const float* freqs32,
    void* o_local_bf16, int B, int blk, int H_local, cudaStream_t stream
) {
    if (B <= 0 || blk <= 0) return 0;
    dim3 grid(H_local, B * blk);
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

int naizi_dspark_markov_step_p2p_argmax(
    int rank,
    const float* base_logits_f32,
    int32_t* prev_toks,
    const void* mk_embed_bf16,
    const void* mk_head_bf16,
    void* part_scratch,
    void* local_best_scratch,
    void** s1_bufs_0, void** s1_bufs_1,
    void** s2_bufs_0, void** s2_bufs_1,
    uint32_t** f1_ptrs, uint32_t** f2_ptrs,
    uint32_t* d_seq_counter,
    int32_t* draft_out,
    int B, int K, int step_j, int V_local, int vocab_off, int D_mk,
    cudaStream_t stream
) {
    const int n_ctas = 64;
    ValIdPair* part = reinterpret_cast<ValIdPair*>(part_scratch);
    ValIdPair* loc  = reinterpret_cast<ValIdPair*>(local_best_scratch);
    dim3 grid(n_ctas, B);
    dspark_markov_part_argmax_kernel<<<grid, 256, 0, stream>>>(
        base_logits_f32, prev_toks,
        reinterpret_cast<const __nv_bfloat16*>(mk_embed_bf16),
        reinterpret_cast<const __nv_bfloat16*>(mk_head_bf16),
        part, B, K, step_j, V_local, vocab_off, D_mk
    );
    dspark_final_local_argmax_kernel<<<B, 32, 0, stream>>>(part, loc, B, n_ctas);

    const int peer1 = rank ^ 1;
    const int peer2 = rank ^ 2;
    dspark_p2p_argmax_butterfly_kernel<<<1, 32, 0, stream>>>(
        rank, loc,
        s1_bufs_0[peer1], s1_bufs_1[peer1],
        s1_bufs_0[rank],  s1_bufs_1[rank],
        s2_bufs_0[peer2], s2_bufs_1[peer2],
        s2_bufs_0[rank],  s2_bufs_1[rank],
        f1_ptrs[peer1], f1_ptrs[rank],
        f2_ptrs[peer2], f2_ptrs[rank],
        d_seq_counter,
        (step_j + 1 < K) ? prev_toks : nullptr,
        draft_out, B, K, step_j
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
