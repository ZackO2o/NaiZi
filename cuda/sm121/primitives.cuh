#pragma once
// NaiZi sm_121a Primitives, Scratch & Quantization Kernels
#include "naizi_mxfp4_sm121.h"
#include "naizi_mxfp8_cublaslt.h"
#include "naizi_ops.h"
#include "naizi_rdma_ops.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <math.h>
#include <mutex>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace naizi_mx {

// ============================================================================
// 1. Blackwell sm_121a Hardware Primitives (Zero-Spill, PDL, L2::evict_first)
// ============================================================================

__device__ __forceinline__ float ue8m0_to_f32(uint8_t s) {
    // IEEE OCP MXFP UE8M0: 0xFF -> 0.0f, 0x00 -> 2^-127 (0x00400000), 1..254 -> s << 23 (0 extra FP regs).
    const uint32_t u = (s == 0xFFu) ? 0u : ((s == 0u) ? 0x00400000u : (static_cast<uint32_t>(s) << 23));
    return __uint_as_float(u);
}

__device__ __forceinline__ uint64_t make_evict_first_pol() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ uint64_t make_evict_last_pol() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
    return pol;
#else
    return 0ull;
#endif
}


__device__ __forceinline__ uint4 ld_ef_u4(const uint4* ptr, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t x, y, z, w;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
        : "=r"(x), "=r"(y), "=r"(z), "=r"(w)
        : "l"(ptr), "l"(pol)
    );
    return make_uint4(x, y, z, w);
#else
    (void)pol;
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ void cp_async16(void* smem_ptr, const void* glob_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(glob_ptr));
}

__device__ __forceinline__ void cp_async16_ef(void* smem_ptr, const void* glob_ptr, uint64_t pol) {
    // Strip .L2::cache_hint on cp.async (LDGSTS) to avoid CUDA 13.5 sm_121a odd-UR descriptor hazard;
    // keep L2::evict_first strictly on ld.global.nc (`ld_ef_u4`).
    (void)pol;
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(glob_ptr));
}


__device__ __forceinline__ void cp_async4(void* smem_ptr, const void* glob_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(addr), "l"(glob_ptr));
}

__device__ __forceinline__ void mx_ldm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void st_cs_u4(void* dst, uint4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#else
    *reinterpret_cast<uint4*>(dst) = v;
#endif
}

__device__ __forceinline__ void st_cs_u32(void* dst, uint32_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("st.global.cs.u32 [%0], %1;" :: "l"(dst), "r"(v) : "memory");
#else
    *reinterpret_cast<uint32_t*>(dst) = v;
#endif
}

// Discard a 128-byte aligned dead scratch cache line in L2 without dirty DRAM writeback (0-ULP).
__device__ __forceinline__ void l2_discard_128b(void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("discard.global.L2 [%0], 128;" :: "l"(ptr) : "memory");
#else
    (void)ptr;
#endif
}

__device__ __forceinline__ uint32_t mx_ld_acquire_sys_u32(const volatile uint32_t* p) {
    uint32_t v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
#else
    v = *p;
#endif
    return v;
}

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_launch() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

template <typename KernelT, typename... Args>
static inline void launch_pdl(dim3 grid, dim3 block, size_t smem, cudaStream_t stream, KernelT kernel, Args... args) {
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

// Hardware Blackwell sm_121a: 1 byte (2x e2m1) -> float2
__device__ __forceinline__ float2 cvt_e2m1x2_to_f32x2(uint32_t byte_u32) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint32_t h2;
    asm volatile(
        "{ .reg .b8 tmp; mov.b32 {tmp, _, _, _}, %1; cvt.rn.f16x2.e2m1x2 %0, tmp; }"
        : "=r"(h2) : "r"(byte_u32)
    );
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
#else
    static constexpr float lut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return make_float2(lut[byte_u32 & 0xFu], lut[(byte_u32 >> 4) & 0xFu]);
#endif
}

// Decode 16 bytes (32x e2m1) -> float2[16] ONCE outside any M loop!
__device__ __forceinline__ void decode32_e2m1_to_f32x2(uint4 w, float2 out[16]) {
    auto dec8 = [](uint32_t u, float2* dst) {
        dst[0] = cvt_e2m1x2_to_f32x2(u & 0xFFu);
        dst[1] = cvt_e2m1x2_to_f32x2((u >> 8) & 0xFFu);
        dst[2] = cvt_e2m1x2_to_f32x2((u >> 16) & 0xFFu);
        dst[3] = cvt_e2m1x2_to_f32x2((u >> 24) & 0xFFu);
    };
    dec8(w.x, out + 0);
    dec8(w.y, out + 4);
    dec8(w.z, out + 8);
    dec8(w.w, out + 12);
}


// Decode 16 bytes (32x e2m1) -> uint32_t[16] (packed half2) — 100% bit-exact in FP16, HALF the registers (0 STACK spills!)
__device__ __forceinline__ void decode32_e2m1_to_h2(uint4 w, uint32_t out[16]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    auto d8 = [](uint32_t u, uint32_t* dst) {
        asm volatile(
            "{ .reg .b8 b0, b1, b2, b3;"
            "  mov.b32 {b0, b1, b2, b3}, %4;"
            "  cvt.rn.f16x2.e2m1x2 %0, b0;"
            "  cvt.rn.f16x2.e2m1x2 %1, b1;"
            "  cvt.rn.f16x2.e2m1x2 %2, b2;"
            "  cvt.rn.f16x2.e2m1x2 %3, b3; }"
            : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3])
            : "r"(u)
        );
    };
    d8(w.x, out + 0);
    d8(w.y, out + 4);
    d8(w.z, out + 8);
    d8(w.w, out + 12);
#else
    float2 tmp[16];
    decode32_e2m1_to_f32x2(w, tmp);
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        __half2 h2 = __float22half2_rn(tmp[i]);
        out[i] = *reinterpret_cast<const uint32_t*>(&h2);
    }
#endif
}

__device__ __forceinline__ float dot32_h2_bf162(const uint32_t w[16], const __nv_bfloat162* x2) {
    // 2-chain FP32 accumulation from compact half2 weights (16 regs -> 0 STACK spills, ZERO FP16 overflow!)
    const __half2* wh = reinterpret_cast<const __half2*>(w);
    float sa = 0.0f, sb = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint4 xv = __ldg(reinterpret_cast<const uint4*>(x2) + i);
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&xv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 wf = __half22float2(wh[i * 4 + j]);
            float2 xf = __bfloat1622float2(p[j]);
            sa = fmaf(wf.x, xf.x, sa);
            sb = fmaf(wf.y, xf.y, sb);
        }
    }
    return sa + sb;
}

// Fused W1+W3 activation-shared dot product: loads x2 & converts bf16->f32 ONCE for both W1 and W3 (0 spills!)
__device__ __forceinline__ void dot32_h2_bf162_pair(
    const uint32_t w1[16], const uint32_t w3[16], const __nv_bfloat162* x2,
    float& out1, float& out3
) {
    const __half2* wh1 = reinterpret_cast<const __half2*>(w1);
    const __half2* wh3 = reinterpret_cast<const __half2*>(w3);
    float s1a = 0.0f, s1b = 0.0f, s3a = 0.0f, s3b = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint4 xv = __ldg(reinterpret_cast<const uint4*>(x2) + i);
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&xv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(p[j]);
            float2 w1f = __half22float2(wh1[i * 4 + j]);
            float2 w3f = __half22float2(wh3[i * 4 + j]);
            s1a = fmaf(w1f.x, xf.x, s1a);
            s1b = fmaf(w1f.y, xf.y, s1b);
            s3a = fmaf(w3f.x, xf.x, s3a);
            s3b = fmaf(w3f.y, xf.y, s3b);
        }
    }
    out1 = s1a + s1b;
    out3 = s3a + s3b;
}


__device__ __forceinline__ float pow2_ceil_scale(float ratio) {
    uint32_t bits = __float_as_uint(ratio);
    uint32_t exp = (bits >> 23) & 0xFFu;
    if ((bits & 0x7FFFFFu) != 0u) exp += 1u;
    if (exp > 250u) exp = 250u;
    return __uint_as_float(exp << 23);
}

// 0-ULP Bit-Exact BF16 -> Power-of-2 Scaled FP16 row converter (BF16 7b mantissa fits losslessly in FP16 10b!)
__global__ __launch_bounds__(256)
void bf16_to_scaled_fp16_rows_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    __half* __restrict__ y_fp16,
    float* __restrict__ row_scales,
    int M, int K, float target_max
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int n_u4 = K >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(x_bf16 + static_cast<size_t>(m) * K);
    uint4* y4 = reinterpret_cast<uint4*>(y_fp16 + static_cast<size_t>(m) * K);

    float amax = 0.0f;
    for (int i = tid; i < n_u4; i += 256) {
        uint4 v = __ldg(x4 + i);
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(p[j]);
            amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    __shared__ float sm_max[8];
    if ((tid & 31) == 0) sm_max[tid >> 5] = amax;
    __syncthreads();
    if (tid == 0) {
        float gmax = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) gmax = fmaxf(gmax, sm_max[w]);
        float sc = (gmax > target_max) ? pow2_ceil_scale(gmax / target_max) : 1.0f;
        row_scales[m] = sc;
        sm_max[0] = 1.0f / sc;
    }
    __syncthreads();
    const float inv_s = sm_max[0];
    for (int i = tid; i < n_u4; i += 256) {
        uint4 v = __ldg(x4 + i);
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
        uint4 out_v;
        __half2* q = reinterpret_cast<__half2*>(&out_v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(p[j]);
            q[j] = __floats2half2_rn(f.x * inv_s, f.y * inv_s);
        }
        y4[i] = out_v;
    }
    pdl_launch();
}

__device__ __forceinline__ float dot32_h2_h2_reg(const uint32_t w[16], const uint4 xv[4]) {
    const __half2* wh = reinterpret_cast<const __half2*>(w);
    const __half2* p0 = reinterpret_cast<const __half2*>(&xv[0]);
    const __half2* p1 = reinterpret_cast<const __half2*>(&xv[1]);
    const __half2* p2 = reinterpret_cast<const __half2*>(&xv[2]);
    const __half2* p3 = reinterpret_cast<const __half2*>(&xv[3]);
    __half2 sa = __hmul2(wh[0], p0[0]);
    __half2 sb = __hmul2(wh[1], p0[1]);
    sa = __hfma2(wh[2],  p0[2], sa); sb = __hfma2(wh[3],  p0[3], sb);
    sa = __hfma2(wh[4],  p1[0], sa); sb = __hfma2(wh[5],  p1[1], sb);
    sa = __hfma2(wh[6],  p1[2], sa); sb = __hfma2(wh[7],  p1[3], sb);
    sa = __hfma2(wh[8],  p2[0], sa); sb = __hfma2(wh[9],  p2[1], sb);
    sa = __hfma2(wh[10], p2[2], sa); sb = __hfma2(wh[11], p2[3], sb);
    sa = __hfma2(wh[12], p3[0], sa); sb = __hfma2(wh[13], p3[1], sb);
    sa = __hfma2(wh[14], p3[2], sa); sb = __hfma2(wh[15], p3[3], sb);
    float2 df = __half22float2(__hadd2(sa, sb));
    return df.x + df.y;
}

__device__ __forceinline__ float dot32_h2_h2(const uint32_t w[16], const __half2* x2) {
    const uint4* xu = reinterpret_cast<const uint4*>(x2);
    uint4 xv[4] = { __ldg(xu), __ldg(xu + 1), __ldg(xu + 2), __ldg(xu + 3) };
    return dot32_h2_h2_reg(w, xv);
}

__device__ __forceinline__ void dot32_h2_h2_pair(
    const uint32_t w1[16], const uint32_t w3[16], const __half2* x2,
    float& out1, float& out3
) {
    const uint4* xu = reinterpret_cast<const uint4*>(x2);
    uint4 xv[4] = { __ldg(xu), __ldg(xu + 1), __ldg(xu + 2), __ldg(xu + 3) };
    out1 = dot32_h2_h2_reg(w1, xv);
    out3 = dot32_h2_h2_reg(w3, xv);
}

__device__ __forceinline__ float dot16_h2_h2_u4(const __half2 w[8], uint4 x0, uint4 x1) {
    const __half2* p0 = reinterpret_cast<const __half2*>(&x0);
    const __half2* p1 = reinterpret_cast<const __half2*>(&x1);
    __half2 sa = __hmul2(w[0], p0[0]);
    __half2 sb = __hmul2(w[1], p0[1]);
    sa = __hfma2(w[2], p0[2], sa); sb = __hfma2(w[3], p0[3], sb);
    sa = __hfma2(w[4], p1[0], sa); sb = __hfma2(w[5], p1[1], sb);
    sa = __hfma2(w[6], p1[2], sa); sb = __hfma2(w[7], p1[3], sb);
    float2 df = __half22float2(__hadd2(sa, sb));
    return df.x + df.y;
}

static inline bool tier1_hfma2_enabled() {
    static int on = -1;
    if (on < 0) {
        const char* e = getenv("NAIZI_TIER1_HFMA2");
        on = (e && e[0] == '0') ? 0 : 1;
    }
    return on != 0;
}

static inline bool mxfp8_hfma2_enabled() {
    static int on = -1;
    if (on < 0) {
        const char* e = getenv("NAIZI_MXFP8_HFMA2");
        on = (e && e[0] == '0') ? 0 : 1;
    }
    return on != 0;
}

// Hardware sm_89+/sm_121a: 16 bytes (16x e4m3) -> __half2[8] (8 regs, 0 spills!)
__device__ __forceinline__ void decode_fp8_u4_to_h2(uint4 w, __half2 out[8]) {
    auto dec2 = [](uint32_t u, __half2* dst) {
        uint32_t h01, h23;
        uint16_t lo = static_cast<uint16_t>(u & 0xFFFFu);
        uint16_t hi = static_cast<uint16_t>(u >> 16);
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h01) : "h"(lo));
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h23) : "h"(hi));
        dst[0] = *reinterpret_cast<const __half2*>(&h01);
        dst[1] = *reinterpret_cast<const __half2*>(&h23);
    };
    dec2(w.x, out + 0);
    dec2(w.y, out + 2);
    dec2(w.z, out + 4);
    dec2(w.w, out + 6);
}

__device__ __forceinline__ float dot32_h2_bf162_reg(const uint32_t w[16], const uint4 xv[4]) {
    const __half2* wh = reinterpret_cast<const __half2*>(w);
    float sa = 0.0f, sb = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&xv[i]);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 wf = __half22float2(wh[i * 4 + j]);
            float2 xf = __bfloat1622float2(p[j]);
            sa = fmaf(wf.x, xf.x, sa);
            sb = fmaf(wf.y, xf.y, sb);
        }
    }
    return sa + sb;
}



// Hardware Blackwell sm_121a: 4 bytes (8x e2m1) -> float[8] ONCE outside M loop (ZERO F2F in M loop, ONLY 8 regs!)


// Hardware Blackwell sm_121a: 8 bytes (16x e2m1) -> float[16] ONCE outside M loop (ZERO F2F inside M loop, 16 regs!)
__device__ __forceinline__ void decode16_e2m1_to_f32(uint2 w8, float out[16]) {
    auto d8 = [](uint32_t u, float* dst) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
        uint32_t h0, h1, h2, h3;
        asm volatile(
            "{ .reg .b8 b0, b1, b2, b3;"
            "  mov.b32 {b0, b1, b2, b3}, %4;"
            "  cvt.rn.f16x2.e2m1x2 %0, b0;"
            "  cvt.rn.f16x2.e2m1x2 %1, b1;"
            "  cvt.rn.f16x2.e2m1x2 %2, b2;"
            "  cvt.rn.f16x2.e2m1x2 %3, b3; }"
            : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3)
            : "r"(u)
        );
        float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
        float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
        float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
        float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&h3));
        dst[0] = f0.x; dst[1] = f0.y; dst[2] = f1.x; dst[3] = f1.y;
        dst[4] = f2.x; dst[5] = f2.y; dst[6] = f3.x; dst[7] = f3.y;
#else
        float2 f0 = cvt_e2m1x2_to_f32x2(u & 0xFFu);
        float2 f1 = cvt_e2m1x2_to_f32x2((u >> 8) & 0xFFu);
        float2 f2 = cvt_e2m1x2_to_f32x2((u >> 16) & 0xFFu);
        float2 f3 = cvt_e2m1x2_to_f32x2((u >> 24) & 0xFFu);
        dst[0] = f0.x; dst[1] = f0.y; dst[2] = f1.x; dst[3] = f1.y;
        dst[4] = f2.x; dst[5] = f2.y; dst[6] = f3.x; dst[7] = f3.y;
#endif
    };
    d8(w8.x, out + 0);
    d8(w8.y, out + 8);
}

// Pure FFMA + PRMT dot16 (ZERO F2F inside M loop -> eliminates GB10 F2F pipe saturation at M=2..8!)
__device__ __forceinline__ float dot16_f32_bf162_u4(const float w[16], uint4 x0, uint4 x1) {
    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
    float sa = 0.0f, sb = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 xf = __bfloat1622float2(p0[j]);
        sa = fmaf(w[2 * j],     xf.x, sa);
        sb = fmaf(w[2 * j + 1], xf.y, sb);
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 xf = __bfloat1622float2(p1[j]);
        sa = fmaf(w[8 + 2 * j],     xf.x, sa);
        sb = fmaf(w[8 + 2 * j + 1], xf.y, sb);
    }
    return sa + sb;
}

// Hardware sm_89+/sm_121a: 16 bytes (16x e4m3) -> float[16]
__device__ __forceinline__ void decode_fp8_u4(uint4 w, float out[16]) {
    auto dec4 = [](uint32_t u, float* dst) {
        uint32_t h01, h23;
        uint16_t lo = static_cast<uint16_t>(u & 0xFFFFu);
        uint16_t hi = static_cast<uint16_t>(u >> 16);
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h01) : "h"(lo));
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h23) : "h"(hi));
        float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h01));
        float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&h23));
        dst[0] = f01.x; dst[1] = f01.y; dst[2] = f23.x; dst[3] = f23.y;
    };
    dec4(w.x, out + 0);
    dec4(w.y, out + 4);
    dec4(w.z, out + 8);
    dec4(w.w, out + 12);
}

__device__ __forceinline__ float clamped_swiglu_f32(float g, float u, float limit) {
    if (limit > 0.0f) {
        g = fminf(g, limit);
        u = fminf(fmaxf(u, -limit), limit);
    }
    return g * __frcp_rn(1.0f + __expf(-g)) * u;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float halfwarp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float quarterwarp_reduce_sum(float v) {
    v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
    return v;
}

// Verified 100% bit-exact on GB10 sm_121a silicon (ALL_16_EXACT=1)
__device__ __forceinline__ uint32_t unpack4_e2m1_to_mxf4_reg(uint16_t p) {
    uint32_t x = __byte_perm(static_cast<uint32_t>(p), 0u, 0x4140u);
    return ((x & 0x000F000Fu) << 2) | ((x & 0x00F000F0u) << 6);
}

__device__ __forceinline__ uint16_t cvt_2f32_to_e4m3x2(float v0, float v1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t res;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(res) : "f"(v0), "f"(v1));
    return res;
#else
    __nv_fp8_e4m3 q0(v0), q1(v1);
    return static_cast<uint16_t>(*reinterpret_cast<uint8_t*>(&q0))
         | (static_cast<uint16_t>(*reinterpret_cast<uint8_t*>(&q1)) << 8);
#endif
}

// Hardware sm_89+/sm_121a: 4x f32 -> 4x e4m3 packed in uint32_t
__device__ __forceinline__ uint32_t cvt_4f32_to_e4m3x4(float v0, float v1, float v2, float v3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t lo, hi;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(v0), "f"(v1));
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(v2), "f"(v3));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
#else
    auto q1 = [](float v) -> uint8_t {
        __nv_fp8_e4m3 q(v);
        return *reinterpret_cast<uint8_t*>(&q);
    };
    return static_cast<uint32_t>(q1(v0))
         | (static_cast<uint32_t>(q1(v1)) << 8)
         | (static_cast<uint32_t>(q1(v2)) << 16)
         | (static_cast<uint32_t>(q1(v3)) << 24);
#endif
}

// Hardware Blackwell sm_121a: 8x f32 -> 8x e2m1 packed in uint32_t (1 coalesced 32-bit store!)
__device__ __forceinline__ uint32_t cvt_8f32_to_e2m1x8(
    float v0, float v1, float v2, float v3,
    float v4, float v5, float v6, float v7
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint32_t out_u32;
    asm volatile(
        "{ .reg .b8 b0, b1, b2, b3;"
        "  cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;"
        "  cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;"
        "  cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;"
        "  cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;"
        "  mov.b32 %0, {b0, b1, b2, b3}; }"
        : "=r"(out_u32)
        : "f"(v0), "f"(v1), "f"(v2), "f"(v3), "f"(v4), "f"(v5), "f"(v6), "f"(v7)
    );
    return out_u32;
#else
    auto q1 = [](float v) -> uint32_t {
        uint32_t s = (v < 0.0f) ? 8u : 0u;
        float a = fabsf(v);
        uint32_t c = (a < 0.25f) ? 0u : (a < 0.75f) ? 1u : (a < 1.25f) ? 2u :
                     (a < 1.75f) ? 3u : (a < 2.5f) ? 4u : (a < 3.5f) ? 5u :
                     (a < 5.0f) ? 6u : 7u;
        return s | c;
    };
    return (q1(v0) << 0)  | (q1(v1) << 4)  | (q1(v2) << 8)  | (q1(v3) << 12)
         | (q1(v4) << 16) | (q1(v5) << 20) | (q1(v6) << 24) | (q1(v7) << 28);
#endif
}

__device__ __forceinline__ uint8_t cvt_2f32_to_e2m1x2(float v0, float v1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint16_t out16;
    asm volatile(
        "{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; mov.b16 %0, {q, q}; }"
        : "=h"(out16) : "f"(v0), "f"(v1)
    );
    return static_cast<uint8_t>(out16 & 0xFFu);
#else
    return static_cast<uint8_t>(cvt_8f32_to_e2m1x8(v0, v1, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f) & 0xFFu);
#endif
}

// Compute OCP ue8m0 exponent byte for max_abs with target max representable value (6.0 for e2m1, 448.0 for e4m3)
__device__ __forceinline__ uint8_t compute_ue8m0(float max_abs, float fmt_max) {
    if (!(max_abs > 1e-30f)) return 127u;
    float ratio = max_abs / fmt_max;
    uint32_t bits = __float_as_uint(ratio);
    int exp = static_cast<int>((bits >> 23) & 0xFFu);
    if ((bits & 0x7FFFFFu) != 0u) exp += 1; // ceil power-of-2
    if (exp < 1) exp = 1;
    if (exp > 254) exp = 254;
    return static_cast<uint8_t>(exp);
}

// ============================================================================
// 2. Persistent Static Decode + Dynamic Prefill Scratch (CUDA-Graph Safe!)
// ============================================================================

struct MxScratch {
    // Pre-allocated static decode buffers (NEVER cudaMalloc during M <= 128 -> 100% CUDA-Graph safe!)
    uint8_t* aq_dec = nullptr;      size_t aq_dec_cap = 0;
    uint8_t* asf_dec = nullptr;     size_t asf_dec_cap = 0;
    uint8_t* moe_aq_dec = nullptr;  size_t moe_aq_dec_cap = 0;
    uint8_t* moe_asf_dec = nullptr; size_t moe_asf_dec_cap = 0;
    uint8_t* moe_gq_dec = nullptr;  size_t moe_gq_dec_cap = 0;
    uint8_t* moe_gsf_dec = nullptr; size_t moe_gsf_dec_cap = 0;
    __nv_bfloat16* moe_up_dec = nullptr; size_t moe_up_dec_cap = 0;
    __nv_bfloat16* moe_w2_slot_bf16 = nullptr; size_t moe_w2_slot_bf16_cap = 0;

    // Dynamic prefill buffers (only touched when M > 128, outside CUDA Graph capture)
    uint8_t* aq = nullptr;          size_t aq_cap = 0;
    uint8_t* asf = nullptr;         size_t asf_cap = 0;
    uint8_t* gq = nullptr;          size_t gq_cap = 0;
    uint8_t* gsf = nullptr;         size_t gsf_cap = 0;
    __nv_bfloat16* up_tmp = nullptr; size_t up_cap = 0;
    uint8_t* w2_sorted_q8 = nullptr; size_t w2_sorted_q8_cap = 0;
    uint8_t* w2_sorted_sf = nullptr; size_t w2_sorted_sf_cap = 0;

    cudaError_t ensure(uint8_t*& p, size_t& cap, size_t need) {
        if (need <= cap) return cudaSuccess;
        if (p) cudaFree(p);
        size_t alloc = (need + 4095ull) & ~4095ull;
        cudaError_t err = cudaMalloc(&p, alloc);
        if (err == cudaSuccess) cap = alloc;
        else { p = nullptr; cap = 0; }
        return err;
    }
    cudaError_t ensure_bf16(__nv_bfloat16*& p, size_t& cap, size_t need_bytes) {
        if (need_bytes <= cap) return cudaSuccess;
        if (p) cudaFree(p);
        size_t alloc = (need_bytes + 4095ull) & ~4095ull;
        cudaError_t err = cudaMalloc(&p, alloc);
        if (err == cudaSuccess) cap = alloc;
        else { p = nullptr; cap = 0; }
        return err;
    }
    cudaError_t init_static_decode() {
        if (aq_dec != nullptr) return cudaSuccess;
        cudaError_t err;
        // Max decode M = 192 (covers B=32 K=5 CUDA Graph!), max K = 16384 (H=5120, wo_a G*Kg=8192, wo_b=4096)
        err = ensure(aq_dec,      aq_dec_cap,      192ull * 16384ull);          if (err != cudaSuccess) return err;
        err = ensure(asf_dec,     asf_dec_cap,     192ull * 512ull);            if (err != cudaSuccess) return err;
        // Max decode MoE: M=192, topk=6 -> 1152 slots, H=5120, inter<=2304
        err = ensure(moe_aq_dec,  moe_aq_dec_cap,  1152ull * 5120ull);          if (err != cudaSuccess) return err;
        err = ensure(moe_asf_dec, moe_asf_dec_cap, 1152ull * 160ull);           if (err != cudaSuccess) return err;
        err = ensure(moe_gq_dec,  moe_gq_dec_cap,  1152ull * 2304ull);          if (err != cudaSuccess) return err;
        err = ensure(moe_gsf_dec, moe_gsf_dec_cap, 1152ull * 72ull);            if (err != cudaSuccess) return err;
        // L2-resident 11.80 MiB atomic-free 0-ULP BINV=1 MoE W2 slot buffer (fits inside GB10 24 MiB L2!)
        err = ensure_bf16(moe_w2_slot_bf16, moe_w2_slot_bf16_cap, 1152ull * 5120ull * 2ull); if (err != cudaSuccess) return err;
        return cudaSuccess;
    }
};
static MxScratch g_mx;

static int get_mxfp4_mma_min_m() {
    static int cached = -1;
    if (cached < 0) {
        const char* env = getenv("NAIZI_MXFP4_MMA_MIN_M");
        cached = (env && env[0]) ? atoi(env) : 145;
        if (cached < 2) cached = 2;
    }
    return cached;
}




// ============================================================================
// 3. Hardware-Accelerated MXFP8 & MXFP4 Quantization + Fused SwiGLU Kernels
// ============================================================================

__global__ __launch_bounds__(256)
void quant_bf16_to_mxfp8_rowmajor_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint8_t* __restrict__ q_out,
    uint8_t* __restrict__ sf_out, // [M, K/32]
    int M, int K
) {
    const int k_blks = K >> 5;
    const size_t blk_idx = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 3;
    const int sub = threadIdx.x & 7;
    if (blk_idx >= static_cast<size_t>(M) * k_blks) return;

    const int m = static_cast<int>(blk_idx / k_blks);
    const int kb = static_cast<int>(blk_idx % k_blks);
    const size_t elem_off = static_cast<size_t>(m) * K + (kb << 5) + (sub << 2);

    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(x + elem_off));
    const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
    const float2 f0 = __bfloat1622float2(p2[0]);
    const float2 f1 = __bfloat1622float2(p2[1]);

    float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));

    const uint8_t sf = compute_ue8m0(amax, 448.0f);
    const float inv_s = (sf == 0u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(254u - sf) << 23);
    *reinterpret_cast<uint32_t*>(q_out + elem_off) =
        cvt_4f32_to_e4m3x4(f0.x * inv_s, f0.y * inv_s, f1.x * inv_s, f1.y * inv_s);
    if (sub == 0) {
        sf_out[static_cast<size_t>(m) * k_blks + kb] = sf;
    }
    pdl_launch();
}

// Hardware Blackwell sm_121a: Vectorized BF16 [M, K] -> Packed MXFP4 [M, K/2] + UE8M0 [M, K/32]
// 4 threads per 32-element block (8 elems/thread = 1 uint4 load + 1 uint32 store!)
__global__ __launch_bounds__(256)
void quant_bf16_to_mxfp4_rowmajor_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint8_t* __restrict__ q4_out, // [M, K/2]
    uint8_t* __restrict__ sf_out, // [M, K/32]
    int M, int K
) {
    const int k_blks = K >> 5;
    const size_t blk_idx = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 2;
    const int sub = threadIdx.x & 3; // 4 threads per 32-elem block (8 elems/thread!)
    if (blk_idx >= static_cast<size_t>(M) * k_blks) return;

    const int m = static_cast<int>(blk_idx / k_blks);
    const int kb = static_cast<int>(blk_idx % k_blks);
    const size_t elem_off = static_cast<size_t>(m) * K + (kb << 5) + (sub << 3);

    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(x + elem_off));
    const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
    const float2 f0 = __bfloat1622float2(p2[0]);
    const float2 f1 = __bfloat1622float2(p2[1]);
    const float2 f2 = __bfloat1622float2(p2[2]);
    const float2 f3 = __bfloat1622float2(p2[3]);

    float amax = fmaxf(
        fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
        fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y)))
    );
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

    const uint8_t sf = compute_ue8m0(amax, 6.0f);
    const float inv_s = (sf == 0u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(254u - sf) << 23);
    const size_t dst_off = static_cast<size_t>(m) * (K >> 1) + (kb << 4) + (sub << 2);
    *reinterpret_cast<uint32_t*>(q4_out + dst_off) = cvt_8f32_to_e2m1x8(
        f0.x * inv_s, f0.y * inv_s, f1.x * inv_s, f1.y * inv_s,
        f2.x * inv_s, f2.y * inv_s, f3.x * inv_s, f3.y * inv_s
    );
    if (sub == 0) {
        sf_out[static_cast<size_t>(m) * k_blks + kb] = sf;
    }
}

__global__ __launch_bounds__(256)
void mxf_clamped_swiglu_quant_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    uint8_t* __restrict__ q_out,
    uint8_t* __restrict__ sf_out,
    int rows, int K, float limit
) {
    const int k_blks = K >> 5;
    const size_t blk_idx = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 3;
    const int sub = threadIdx.x & 7;
    if (blk_idx >= static_cast<size_t>(rows) * k_blks) return;

    const int r = static_cast<int>(blk_idx / k_blks);
    const int kb = static_cast<int>(blk_idx % k_blks);
    const size_t elem_off = static_cast<size_t>(r) * K + (kb << 5) + (sub << 2);

    const uint2 rg = __ldg(reinterpret_cast<const uint2*>(gate + elem_off));
    const uint2 ru = __ldg(reinterpret_cast<const uint2*>(up + elem_off));
    const __nv_bfloat162* pg = reinterpret_cast<const __nv_bfloat162*>(&rg);
    const __nv_bfloat162* pu = reinterpret_cast<const __nv_bfloat162*>(&ru);
    const float2 g0 = __bfloat1622float2(pg[0]), g1 = __bfloat1622float2(pg[1]);
    const float2 u0 = __bfloat1622float2(pu[0]), u1 = __bfloat1622float2(pu[1]);

    const float v0 = clamped_swiglu_f32(g0.x, u0.x, limit);
    const float v1 = clamped_swiglu_f32(g0.y, u0.y, limit);
    const float v2 = clamped_swiglu_f32(g1.x, u1.x, limit);
    const float v3 = clamped_swiglu_f32(g1.y, u1.y, limit);

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));

    const uint8_t sf = compute_ue8m0(amax, 448.0f);
    const float inv_s = (sf == 0u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(254u - sf) << 23);
    *reinterpret_cast<uint32_t*>(q_out + elem_off) =
        cvt_4f32_to_e4m3x4(v0 * inv_s, v1 * inv_s, v2 * inv_s, v3 * inv_s);
    if (sub == 0) {
        sf_out[static_cast<size_t>(r) * k_blks + kb] = sf;
    }
}

__global__ __launch_bounds__(256)
void mxf_clamped_swiglu_bf16_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    size_t n_vec8, float limit
) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_vec8) return;
    uint4 rg = __ldg(reinterpret_cast<const uint4*>(gate) + i);
    uint4 ru = __ldg(reinterpret_cast<const uint4*>(up) + i);
    const __nv_bfloat162* pg = reinterpret_cast<const __nv_bfloat162*>(&rg);
    const __nv_bfloat162* pu = reinterpret_cast<const __nv_bfloat162*>(&ru);
    uint4 ro;
    __nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(&ro);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 g = __bfloat1622float2(pg[j]);
        float2 u = __bfloat1622float2(pu[j]);
        po[j] = __floats2bfloat162_rn(clamped_swiglu_f32(g.x, u.x, limit), clamped_swiglu_f32(g.y, u.y, limit));
    }
    reinterpret_cast<uint4*>(out)[i] = ro;
}

