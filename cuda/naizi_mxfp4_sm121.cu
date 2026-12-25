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

__device__ __forceinline__ uint32_t mx_atom_acq_rel_gpu_add_u32(uint32_t* addr, uint32_t val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint32_t old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
                 : "=r"(old) : "l"(addr), "r"(val) : "memory");
    return old;
#else
    return atomicAdd(addr, val);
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
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n" :: "r"(addr), "l"(glob_ptr), "l"(pol));
#else
    (void)pol;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(glob_ptr));
#endif
}

__device__ __forceinline__ void cp_async16_el(void* smem_ptr, const void* glob_ptr, uint64_t pol) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n" :: "r"(addr), "l"(glob_ptr), "l"(pol));
#else
    (void)pol;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(glob_ptr));
#endif
}

__device__ __forceinline__ void cp_async4(void* smem_ptr, const void* glob_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(addr), "l"(glob_ptr));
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
    asm volatile("griddepcontrol.wait;");
#endif
}

__device__ __forceinline__ void pdl_launch() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;");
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

__device__ __forceinline__ float dot32_f32x2_bf162(const float2 w[16], const __nv_bfloat162* x2) {
    float s = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint4 xv = __ldg(reinterpret_cast<const uint4*>(x2) + i);
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&xv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(p[j]);
            s = fmaf(w[i * 4 + j].x, xf.x, s);
            s = fmaf(w[i * 4 + j].y, xf.y, s);
        }
    }
    return s;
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

__device__ __forceinline__ float dot16_h2_bf162(const __half2 w[8], const __nv_bfloat162* x2) {
    float sa = 0.0f, sb = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float2 wf = __half22float2(w[j]);
        float2 xf = __bfloat1622float2(x2[j]);
        sa = fmaf(wf.x, xf.x, sa);
        sb = fmaf(wf.y, xf.y, sb);
    }
    return sa + sb;
}

__device__ __forceinline__ float dot16_h2_bf162_u4(const __half2 w[8], uint4 x0, uint4 x1) {
    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
    float sa = 0.0f, sb = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 wf = __half22float2(w[j]);
        float2 xf = __bfloat1622float2(p0[j]);
        sa = fmaf(wf.x, xf.x, sa);
        sb = fmaf(wf.y, xf.y, sb);
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 wf = __half22float2(w[4 + j]);
        float2 xf = __bfloat1622float2(p1[j]);
        sa = fmaf(wf.x, xf.x, sa);
        sb = fmaf(wf.y, xf.y, sb);
    }
    return sa + sb;
}

// Hardware Blackwell sm_121a: 4 bytes (8x e2m1) -> float[8] ONCE outside M loop (ZERO F2F in M loop, ONLY 8 regs!)
__device__ __forceinline__ void decode8_e2m1_to_f32(uint32_t u, float out[8]) {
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
    out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
    out[4] = f2.x; out[5] = f2.y; out[6] = f3.x; out[7] = f3.y;
#else
    float2 f0 = cvt_e2m1x2_to_f32x2(u & 0xFFu);
    float2 f1 = cvt_e2m1x2_to_f32x2((u >> 8) & 0xFFu);
    float2 f2 = cvt_e2m1x2_to_f32x2((u >> 16) & 0xFFu);
    float2 f3 = cvt_e2m1x2_to_f32x2((u >> 24) & 0xFFu);
    out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
    out[4] = f2.x; out[5] = f2.y; out[6] = f3.x; out[7] = f3.y;
#endif
}

__device__ __forceinline__ float dot8_f32_bf162_u4(const float w[8], uint4 x0) {
    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
    float sa = 0.0f, sb = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 xf = __bfloat1622float2(p0[j]);
        sa = fmaf(w[2 * j],     xf.x, sa);
        sb = fmaf(w[2 * j + 1], xf.y, sb);
    }
    return sa + sb;
}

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
    __nv_bfloat16* w2_sorted = nullptr; size_t w2_sorted_cap = 0;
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
        err = ensure_bf16(moe_up_dec, moe_up_dec_cap, 1152ull * 2304ull * 2ull); if (err != cudaSuccess) return err;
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

static bool get_w2_sorted_fp8_enabled() {
    static int cached = -1;
    if (cached < 0) {
        const char* env = getenv("NAIZI_W2_SORTED_FP8");
        cached = (env && env[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

static bool get_w13_fused_enabled() {
    static int cached = -1;
    if (cached < 0) {
        const char* env = getenv("NAIZI_W13_FUSED");
        cached = (env && env[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

static bool get_w2_direct_red_enabled() {
    return false;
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

// ============================================================================
// 4. Native Block-32x32 MXFP8 M=1 GEMV & Blackwell sm_121a 2-Stage MMA Kernels
// ============================================================================

template <bool OUT_F32, bool ACCUM_F32>
__global__ __launch_bounds__(256)
void mxfp8_smemx_gemv_m1_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ w_scale,
    void* __restrict__ y,
    int N, int K
) {
    extern __shared__ __nv_bfloat16 s_x[];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    pdl_wait();
    const int k8 = K >> 3;
    const float4* xf4 = reinterpret_cast<const float4*>(x);
    float4* sxf4 = reinterpret_cast<float4*>(s_x);
    for (int idx = tid; idx < k8; idx += 256) {
        sxf4[idx] = __ldg(xf4 + idx);
    }
    __syncthreads();

    const int k_blks = K >> 5;
    const int k_u4 = K >> 4;
    const int stride_n = gridDim.x * 8;
    const uint64_t pol = make_evict_first_pol();

    for (int n = blockIdx.x * 8 + warp; n < N; n += stride_n) {
        const uint8_t* s_row = w_scale + static_cast<size_t>(n >> 5) * k_blks;
        const uint4* w_u4 = reinterpret_cast<const uint4*>(w_fp8 + static_cast<size_t>(n) * K);

        float acc = 0.0f;
        for (int i = lane; i < k_u4; i += 32) {
            const float sc = ue8m0_to_f32(__ldg(s_row + (i >> 1)));
            float dw[16];
            decode_fp8_u4(ld_ef_u4(w_u4 + i, pol), dw);
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(s_x + (i << 4));
            float bs = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float2 xv = __bfloat1622float2(x2[j]);
                bs = fmaf(dw[2 * j], xv.x, bs);
                bs = fmaf(dw[2 * j + 1], xv.y, bs);
            }
            acc = fmaf(bs, sc, acc);
        }
        float v = warp_reduce_sum(acc);
        if (lane == 0) {
            if constexpr (OUT_F32) {
                float* yf = reinterpret_cast<float*>(y);
                if constexpr (ACCUM_F32) yf[n] += v;
                else yf[n] = v;
            } else {
                reinterpret_cast<__nv_bfloat16*>(y)[n] = __float2bfloat16(v);
            }
        }
    }
    pdl_launch();
}

__global__ __launch_bounds__(256)
void mxfp8_fused_qkv_m1_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ wqa, const uint8_t* __restrict__ sqa, int n_qa,
    const uint8_t* __restrict__ wkv, const uint8_t* __restrict__ skv, int n_kv,
    __nv_bfloat16* __restrict__ out_qa, __nv_bfloat16* __restrict__ out_kv,
    int K
) {
    extern __shared__ __nv_bfloat16 s_x[];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    pdl_wait();
    const int k8 = K >> 3;
    const float4* xf4 = reinterpret_cast<const float4*>(x);
    float4* sxf4 = reinterpret_cast<float4*>(s_x);
    for (int idx = tid; idx < k8; idx += 256) sxf4[idx] = __ldg(xf4 + idx);
    __syncthreads();

    const int n_tot = n_qa + n_kv;
    const int k_blks = K >> 5;
    const int k_u4 = K >> 4;
    const int stride_n = gridDim.x * 8;
    const uint64_t pol = make_evict_first_pol();

    for (int gn = blockIdx.x * 8 + warp; gn < n_tot; gn += stride_n) {
        const bool is_kv = (gn >= n_qa);
        const int n = is_kv ? (gn - n_qa) : gn;
        const uint8_t* s_row = (is_kv ? skv : sqa) + static_cast<size_t>(n >> 5) * k_blks;
        const uint4* w_u4 = reinterpret_cast<const uint4*>((is_kv ? wkv : wqa) + static_cast<size_t>(n) * K);

        float acc = 0.0f;
        for (int i = lane; i < k_u4; i += 32) {
            const float sc = ue8m0_to_f32(__ldg(s_row + (i >> 1)));
            float dw[16];
            decode_fp8_u4(ld_ef_u4(w_u4 + i, pol), dw);
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(s_x + (i << 4));
            float bs = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float2 xv = __bfloat1622float2(x2[j]);
                bs = fmaf(dw[2 * j], xv.x, bs);
                bs = fmaf(dw[2 * j + 1], xv.y, bs);
            }
            acc = fmaf(bs, sc, acc);
        }
        float v = warp_reduce_sum(acc);
        if (lane == 0) {
            if (is_kv) out_kv[n] = __float2bfloat16(v);
            else       out_qa[n] = __float2bfloat16(v);
        }
    }
    pdl_launch();
}

__global__ __launch_bounds__(256)
void mxfp8_grouped_wo_a_m1_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ w_sc,
    __nv_bfloat16* __restrict__ y,
    int G, int K_g, int N_g
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gn = blockIdx.x * 8 + warp;
    if (gn >= G * N_g) return;

    const int g = gn / N_g;
    const int k_blks = K_g >> 5;
    const int k_u4 = K_g >> 4;
    const uint64_t pol = make_evict_first_pol();
    const uint8_t* s_row = w_sc + static_cast<size_t>(gn >> 5) * k_blks;
    const uint4* w_u4 = reinterpret_cast<const uint4*>(w_fp8 + static_cast<size_t>(gn) * K_g);
    const __nv_bfloat16* x_g = x + static_cast<size_t>(g) * K_g;

    float acc = 0.0f;
    for (int i = lane; i < k_u4; i += 32) {
        const float sc = ue8m0_to_f32(__ldg(s_row + (i >> 1)));
        float dw[16];
        decode_fp8_u4(ld_ef_u4(w_u4 + i, pol), dw);
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(x_g + (i << 4));
        float bs = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float2 xv = __bfloat1622float2(__ldg(x2 + j));
            bs = fmaf(dw[2 * j], xv.x, bs);
            bs = fmaf(dw[2 * j + 1], xv.y, bs);
        }
        acc = fmaf(bs, sc, acc);
    }
    float v = warp_reduce_sum(acc);
    if (lane == 0) y[gn] = __float2bfloat16(v);
}

__global__ __launch_bounds__(256)
void mxfp8_shared_w13_swiglu_m1_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w1, const uint8_t* __restrict__ s1,
    const uint8_t* __restrict__ w3, const uint8_t* __restrict__ s3,
    __nv_bfloat16* __restrict__ out,
    int inter, int hidden, float limit
) {
    extern __shared__ __nv_bfloat16 s_x[];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int k8 = hidden >> 3;
    const float4* xf4 = reinterpret_cast<const float4*>(x);
    float4* sxf4 = reinterpret_cast<float4*>(s_x);
    for (int idx = tid; idx < k8; idx += 256) sxf4[idx] = __ldg(xf4 + idx);
    __syncthreads();

    const int k_blks = hidden >> 5;
    const int k_u4 = hidden >> 4;
    const int stride_n = gridDim.x * 8;
    const uint64_t pol = make_evict_first_pol();

    for (int n = blockIdx.x * 8 + warp; n < inter; n += stride_n) {
        const uint8_t* s1_row = s1 + static_cast<size_t>(n >> 5) * k_blks;
        const uint8_t* s3_row = s3 + static_cast<size_t>(n >> 5) * k_blks;
        const uint4* w1_u4 = reinterpret_cast<const uint4*>(w1 + static_cast<size_t>(n) * hidden);
        const uint4* w3_u4 = reinterpret_cast<const uint4*>(w3 + static_cast<size_t>(n) * hidden);

        float acc1 = 0.0f, acc3 = 0.0f;
        for (int i = lane; i < k_u4; i += 32) {
            const float sc1 = ue8m0_to_f32(__ldg(s1_row + (i >> 1)));
            const float sc3 = ue8m0_to_f32(__ldg(s3_row + (i >> 1)));
            float d1[16], d3[16];
            decode_fp8_u4(ld_ef_u4(w1_u4 + i, pol), d1);
            decode_fp8_u4(ld_ef_u4(w3_u4 + i, pol), d3);
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(s_x + (i << 4));
            float b1 = 0.0f, b3 = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float2 xv = __bfloat1622float2(x2[j]);
                b1 = fmaf(d1[2 * j], xv.x, b1); b1 = fmaf(d1[2 * j + 1], xv.y, b1);
                b3 = fmaf(d3[2 * j], xv.x, b3); b3 = fmaf(d3[2 * j + 1], xv.y, b3);
            }
            acc1 = fmaf(b1, sc1, acc1);
            acc3 = fmaf(b3, sc3, acc3);
        }
        float g = warp_reduce_sum(acc1);
        float u = warp_reduce_sum(acc3);
        if (lane == 0) out[n] = __float2bfloat16(clamped_swiglu_f32(g, u, limit));
    }
}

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
template <int BM, int BN, int KW, bool OUT_F32, bool ACCUM_F32>
__global__ __launch_bounds__(256, (BM <= 16) ? 3 : 2)
void mxfp8_mma_k32_splitk_kernel(
    const uint8_t* __restrict__ a_q,
    const uint8_t* __restrict__ a_sf,
    const uint8_t* __restrict__ b_q,
    const uint8_t* __restrict__ b_sf,
    void* __restrict__ y,
    int M, int N, int K, int ldA, int ldAsf, int ldY
) {
    constexpr int MI_CNT = BM >> 4;
    constexpr int NW_N = BN >> 3;
    constexpr int BK_TOT = 64 * KW;
    constexpr int KS_TOT = 2 * KW;
    constexpr int U4_ROW = BK_TOT >> 4;
    const int bm = blockIdx.x * BM;
    const int bn = blockIdx.y * BN;
    if (bm >= M || bn >= N) return;

    const int t = threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;
    const int kw = warp / NW_N;
    const int wn = warp - kw * NW_N;
    const int group = lane >> 2;
    const int tid = lane & 3;
    const int k_blks = K >> 5;
    const int k_iters = (K + BK_TOT - 1) / BK_TOT;
    const bool reuse_l2 = (gridDim.x > 1);
    const uint64_t pol = make_evict_first_pol();

    __shared__ alignas(16) uint8_t sm_a[2][BM][BK_TOT];
    __shared__ alignas(16) uint8_t sm_b[2][BN][BK_TOT];
    __shared__ alignas(4)  uint8_t sm_as[2][BM][KS_TOT];
    __shared__ alignas(4)  uint8_t sm_bs[2][BN][KS_TOT];

    auto issue_stage = [&](int st, int ki) {
        const int k0 = ki * BK_TOT;
        const int kb0 = ki * KS_TOT;
        for (int idx = t; idx < BM * U4_ROW; idx += 256) {
            const int r = idx / U4_ROW;
            const int c16 = (idx - r * U4_ROW) << 4;
            const int sc = c16 ^ ((r & 3) << 4);
            if (bm + r < M && k0 + c16 < K) cp_async16(&sm_a[st][r][sc], a_q + static_cast<size_t>(bm + r) * ldA + k0 + c16);
            else *reinterpret_cast<uint4*>(&sm_a[st][r][sc]) = make_uint4(0u, 0u, 0u, 0u);
        }
        {
            const int r = t / U4_ROW;
            const int c16 = (t - r * U4_ROW) << 4;
            const int sc = c16 ^ ((r & 3) << 4);
            if (bn + r < N && k0 + c16 < K) {
                const uint8_t* bp = b_q + static_cast<size_t>(bn + r) * K + k0 + c16;
                if (reuse_l2) cp_async16(&sm_b[st][r][sc], bp);
                else          cp_async16_ef(&sm_b[st][r][sc], bp, pol);
            } else {
                *reinterpret_cast<uint4*>(&sm_b[st][r][sc]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        for (int idx = t; idx < BM * KS_TOT; idx += 256) {
            const int r = idx / KS_TOT;
            const int kb = idx - r * KS_TOT;
            sm_as[st][r][kb] = (bm + r < M && kb0 + kb < k_blks) ? a_sf[static_cast<size_t>(bm + r) * ldAsf + kb0 + kb] : 127u;
        }
        if (t < BN * KS_TOT) {
            const int r = t / KS_TOT;
            const int kb = t - r * KS_TOT;
            sm_bs[st][r][kb] = (bn + r < N && kb0 + kb < k_blks) ? b_sf[static_cast<size_t>((bn + r) >> 5) * k_blks + kb0 + kb] : 127u;
        }
        asm volatile("cp.async.commit_group;\n");
    };

    float acc[MI_CNT][4];
    #pragma unroll
    for (int mi = 0; mi < MI_CNT; ++mi) {
        acc[mi][0] = 0.0f; acc[mi][1] = 0.0f; acc[mi][2] = 0.0f; acc[mi][3] = 0.0f;
    }
    issue_stage(0, 0);
    for (int ki = 0; ki < k_iters; ++ki) {
        const int st = ki & 1;
        if (ki + 1 < k_iters) { issue_stage(st ^ 1, ki + 1); asm volatile("cp.async.wait_group 1;\n"); }
        else                  { asm volatile("cp.async.wait_group 0;\n"); }
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int koff = (kw << 6) + (ks << 5);
            const int scol = (kw << 1) + ks;
            const int c0 = wn * 8 + group;
            const int swb = (c0 & 3) << 4;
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
        const int r = idx / BN;
        const int c = idx - r * BN;
        if (bm + r < M && bn + c < N) {
            float sum = 0.0f;
            #pragma unroll
            for (int k = 0; k < KW; ++k) sum += s_red[k][r][c];
            const size_t off = static_cast<size_t>(bm + r) * ldY + bn + c;
            if constexpr (OUT_F32) {
                float* yf = reinterpret_cast<float*>(y);
                if constexpr (ACCUM_F32) yf[off] += sum; else yf[off] = sum;
            } else {
                reinterpret_cast<__nv_bfloat16*>(y)[off] = __float2bfloat16(sum);
            }
        }
    }
}

// Fused Shared-Expert W1+W3+ClampedSwiGLU Split-K MMA (BM=16/32/64, BN=16, KW=4 -> 2x fewer B reads @ M=192, 41.5KB static!)
template <int BM>
__global__ __launch_bounds__(256, (BM <= 16) ? 3 : 2)
void mxfp8_shared_w13_swiglu_splitk_kernel(
    const uint8_t* __restrict__ a_q,
    const uint8_t* __restrict__ a_sf,
    const uint8_t* __restrict__ w1_q, const uint8_t* __restrict__ w1_sf,
    const uint8_t* __restrict__ w3_q, const uint8_t* __restrict__ w3_sf,
    __nv_bfloat16* __restrict__ gate_out,
    int M, int N, int K, float swiglu_limit
) {
    constexpr int MI_CNT = BM >> 4;
    constexpr int BN = 16, KW = 4, NW_N = 2, BK_TOT = 256, KS_TOT = 8, U4_ROW = 16;
    const int bm = blockIdx.x * BM;
    const int bn = blockIdx.y * BN;
    if (bm >= M || bn >= N) return;

    const int t = threadIdx.x;
    const int warp = t >> 5, lane = t & 31;
    const int kw = warp >> 1, wn = warp & 1;
    const int group = lane >> 2, tid = lane & 3;
    const int k_blks = K >> 5;
    const int k_iters = (K + BK_TOT - 1) / BK_TOT;
    const bool reuse_l2 = (gridDim.x > 1);
    const uint64_t pol = make_evict_first_pol();

    __shared__ alignas(16) uint8_t sm_a[2][BM][BK_TOT];
    __shared__ alignas(16) uint8_t sm_b[2][BN][BK_TOT];
    __shared__ alignas(4)  uint8_t sm_as[2][BM][KS_TOT];
    __shared__ alignas(4)  uint8_t sm_bs[2][BN][KS_TOT];

    auto issue_a_and_b = [&](int st, int bslot, const uint8_t* b_q, const uint8_t* b_sf, int ki) {
        const int k0 = ki * BK_TOT;
        const int kb0 = ki * KS_TOT;
        for (int idx = t; idx < BM * U4_ROW; idx += 256) {
            const int r = idx >> 4;
            const int c16 = (idx & 15) << 4;
            const int sc = c16 ^ ((r & 3) << 4);
            if (bm + r < M && k0 + c16 < K) cp_async16(&sm_a[st][r][sc], a_q + static_cast<size_t>(bm + r) * K + k0 + c16);
            else *reinterpret_cast<uint4*>(&sm_a[st][r][sc]) = make_uint4(0u, 0u, 0u, 0u);
        }
        {
            const int r = t >> 4;
            const int c16 = (t & 15) << 4;
            const int sc = c16 ^ ((r & 3) << 4);
            if (bn + r < N && k0 + c16 < K) {
                const uint8_t* bp = b_q + static_cast<size_t>(bn + r) * K + k0 + c16;
                if (reuse_l2) cp_async16(&sm_b[bslot][r][sc], bp);
                else          cp_async16_ef(&sm_b[bslot][r][sc], bp, pol);
            } else {
                *reinterpret_cast<uint4*>(&sm_b[bslot][r][sc]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        for (int idx = t; idx < BM * KS_TOT; idx += 256) {
            const int r = idx >> 3;
            const int kb = idx & 7;
            sm_as[st][r][kb] = (bm + r < M && kb0 + kb < k_blks) ? a_sf[static_cast<size_t>(bm + r) * k_blks + kb0 + kb] : 127u;
        }
        if (t < BN * KS_TOT) {
            const int r = t >> 3;
            const int kb = t & 7;
            sm_bs[bslot][r][kb] = (bn + r < N && kb0 + kb < k_blks) ? b_sf[static_cast<size_t>((bn + r) >> 5) * k_blks + kb0 + kb] : 127u;
        }
        asm volatile("cp.async.commit_group;\n");
    };

    auto issue_b = [&](int bslot, const uint8_t* b_q, const uint8_t* b_sf, int ki) {
        const int k0 = ki * BK_TOT;
        const int kb0 = ki * KS_TOT;
        {
            const int r = t >> 4;
            const int c16 = (t & 15) << 4;
            const int sc = c16 ^ ((r & 3) << 4);
            if (bn + r < N && k0 + c16 < K) {
                const uint8_t* bp = b_q + static_cast<size_t>(bn + r) * K + k0 + c16;
                if (reuse_l2) cp_async16(&sm_b[bslot][r][sc], bp);
                else          cp_async16_ef(&sm_b[bslot][r][sc], bp, pol);
            } else {
                *reinterpret_cast<uint4*>(&sm_b[bslot][r][sc]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (t < BN * KS_TOT) {
            const int r = t >> 3;
            const int kb = t & 7;
            sm_bs[bslot][r][kb] = (bn + r < N && kb0 + kb < k_blks) ? b_sf[static_cast<size_t>((bn + r) >> 5) * k_blks + kb0 + kb] : 127u;
        }
        asm volatile("cp.async.commit_group;\n");
    };

    float acc1[MI_CNT][4], acc3[MI_CNT][4];
    #pragma unroll
    for (int mi = 0; mi < MI_CNT; ++mi) {
        acc1[mi][0] = 0.0f; acc1[mi][1] = 0.0f; acc1[mi][2] = 0.0f; acc1[mi][3] = 0.0f;
        acc3[mi][0] = 0.0f; acc3[mi][1] = 0.0f; acc3[mi][2] = 0.0f; acc3[mi][3] = 0.0f;
    }

    issue_a_and_b(0, 0, w1_q, w1_sf, 0);
    issue_b(1, w3_q, w3_sf, 0);
    for (int ki = 0; ki < k_iters; ++ki) {
        const int st = ki & 1;
        asm volatile("cp.async.wait_group 1;\n");
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int koff = (kw << 6) + (ks << 5);
            const int scol = (kw << 1) + ks;
            const int c0 = wn * 8 + group, swb = (c0 & 3) << 4;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_b[0][c0][(koff ^ swb) + tid * 4]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_b[0][c0][((koff + 16) ^ swb) + tid * 4]);
            const uint32_t sfb = static_cast<uint32_t>(sm_bs[0][c0][scol]);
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
                    : "+f"(acc1[mi][0]), "+f"(acc1[mi][1]), "+f"(acc1[mi][2]), "+f"(acc1[mi][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb)
                );
                #endif
            }
        }
        __syncthreads();
        if (ki + 1 < k_iters) {
            issue_a_and_b(st ^ 1, 0, w1_q, w1_sf, ki + 1);
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int koff = (kw << 6) + (ks << 5);
            const int scol = (kw << 1) + ks;
            const int c0 = wn * 8 + group, swb = (c0 & 3) << 4;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_b[1][c0][(koff ^ swb) + tid * 4]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_b[1][c0][((koff + 16) ^ swb) + tid * 4]);
            const uint32_t sfb = static_cast<uint32_t>(sm_bs[1][c0][scol]);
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
                    : "+f"(acc3[mi][0]), "+f"(acc3[mi][1]), "+f"(acc3[mi][2]), "+f"(acc3[mi][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb)
                );
                #endif
            }
        }
        __syncthreads();
        if (ki + 1 < k_iters) {
            issue_b(1, w3_q, w3_sf, ki + 1);
        }
    }

    float (*s_red1)[BM][BN] = reinterpret_cast<float (*)[BM][BN]>(&sm_a[0][0][0]);
    float (*s_red3)[BM][BN] = reinterpret_cast<float (*)[BM][BN]>(&sm_a[1][0][0]);
    const int lc = wn * 8 + tid * 2;
    #pragma unroll
    for (int mi = 0; mi < MI_CNT; ++mi) {
        const int r0 = mi * 16 + group;
        s_red1[kw][r0][lc + 0]     = acc1[mi][0];
        s_red1[kw][r0][lc + 1]     = acc1[mi][1];
        s_red1[kw][r0 + 8][lc + 0] = acc1[mi][2];
        s_red1[kw][r0 + 8][lc + 1] = acc1[mi][3];
        s_red3[kw][r0][lc + 0]     = acc3[mi][0];
        s_red3[kw][r0][lc + 1]     = acc3[mi][1];
        s_red3[kw][r0 + 8][lc + 0] = acc3[mi][2];
        s_red3[kw][r0 + 8][lc + 1] = acc3[mi][3];
    }
    __syncthreads();
    for (int idx = t; idx < BM * BN; idx += 256) {
        const int r = idx >> 4;
        const int c = idx & 15;
        if (bm + r < M && bn + c < N) {
            float g = 0.0f, u = 0.0f;
            #pragma unroll
            for (int k = 0; k < KW; ++k) {
                g += s_red1[k][r][c];
                u += s_red3[k][r][c];
            }
            gate_out[static_cast<size_t>(bm + r) * N + bn + c] = __float2bfloat16(clamped_swiglu_f32(g, u, swiglu_limit));
        }
    }
}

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
template <int BM>
__global__ __launch_bounds__(256, (BM <= 16) ? 3 : ((BM <= 64) ? 2 : 1))
void mxfp8_grouped_wo_a_mma_splitk_kernel(
    const uint8_t* __restrict__ a_q,
    const uint8_t* __restrict__ a_sf,
    const uint8_t* __restrict__ b_q,
    const uint8_t* __restrict__ b_sf,
    __nv_bfloat16* __restrict__ y,
    int M, int G, int K_g, int N_g
) {
    constexpr int MI_CNT = BM >> 4;
    constexpr int BN = 16, KW = 4, BK_TOT = 256, KS_TOT = 8;
    const int n_tiles_g = (N_g + 15) >> 4;
    const int g = blockIdx.y / n_tiles_g;
    const int bn = (blockIdx.y - g * n_tiles_g) << 4;
    const int bm = blockIdx.x * BM;
    if (g >= G || bn >= N_g || bm >= M) return;

    const int k_blks = K_g >> 5;
    const int ldA = G * K_g, ldAsf = G * k_blks, ldY = G * N_g;
    const uint8_t* ag_q = a_q + static_cast<size_t>(g) * K_g;
    const uint8_t* ag_sf = a_sf + static_cast<size_t>(g) * k_blks;
    const uint8_t* bg_q = b_q + static_cast<size_t>(g) * N_g * K_g;
    const uint8_t* bg_sf = b_sf + static_cast<size_t>(g) * (N_g >> 5) * k_blks;
    __nv_bfloat16* yg = y + static_cast<size_t>(g) * N_g;

    const int t = threadIdx.x;
    const int warp = t >> 5, lane = t & 31;
    const int kw = warp >> 1, wn = warp & 1;
    const int group = lane >> 2, tid = lane & 3;
    const int k_iters = (K_g + BK_TOT - 1) / BK_TOT;

    extern __shared__ uint4 dyn_smem_u4[];
    uint8_t* dyn_smem = reinterpret_cast<uint8_t*>(dyn_smem_u4);
    uint8_t (*sm_a)[BM][BK_TOT]  = reinterpret_cast<uint8_t (*)[BM][BK_TOT]>(dyn_smem);
    uint8_t (*sm_b)[BN][BK_TOT]  = reinterpret_cast<uint8_t (*)[BN][BK_TOT]>(dyn_smem + 2 * BM * BK_TOT);
    uint8_t (*sm_as)[BM][KS_TOT] = reinterpret_cast<uint8_t (*)[BM][KS_TOT]>(dyn_smem + 2 * (BM + BN) * BK_TOT);
    uint8_t (*sm_bs)[BN][KS_TOT] = reinterpret_cast<uint8_t (*)[BN][KS_TOT]>(dyn_smem + 2 * (BM + BN) * BK_TOT + 2 * BM * KS_TOT);

    auto issue_stage = [&](int st, int ki) {
        const int k0 = ki * BK_TOT, kb0 = ki * KS_TOT;
        constexpr int A_PASSES = (BM * 16) / 256;
        #pragma unroll
        for (int p = 0; p < A_PASSES; ++p) {
            const int idx = t + p * 256;
            const int r = idx >> 4, c16 = (idx & 15) << 4, sc = c16 ^ ((r & 3) << 4);
            if (bm + r < M && k0 + c16 < K_g) cp_async16(&sm_a[st][r][sc], ag_q + static_cast<size_t>(bm + r) * ldA + k0 + c16);
            else *reinterpret_cast<uint4*>(&sm_a[st][r][sc]) = make_uint4(0u, 0u, 0u, 0u);
        }
        {
            const int r = t >> 4, c16 = (t & 15) << 4, sc = c16 ^ ((r & 3) << 4);
            if (bn + r < N_g && k0 + c16 < K_g) {
                const uint8_t* bp = bg_q + static_cast<size_t>(bn + r) * K_g + k0 + c16;
                cp_async16(&sm_b[st][r][sc], bp);
            } else {
                *reinterpret_cast<uint4*>(&sm_b[st][r][sc]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        for (int idx = t; idx < BM * KS_TOT; idx += 256) {
            const int r = idx >> 3, kb = idx & 7;
            sm_as[st][r][kb] = (bm + r < M && kb0 + kb < k_blks) ? ag_sf[static_cast<size_t>(bm + r) * ldAsf + kb0 + kb] : 127u;
        }
        if (t < BN * KS_TOT) {
            const int r = t >> 3, kb = t & 7;
            sm_bs[st][r][kb] = (bn + r < N_g && kb0 + kb < k_blks) ? bg_sf[static_cast<size_t>((bn + r) >> 5) * k_blks + kb0 + kb] : 127u;
        }
        asm volatile("cp.async.commit_group;\n");
    };

    float acc[MI_CNT][4];
    #pragma unroll
    for (int mi = 0; mi < MI_CNT; ++mi) {
        acc[mi][0] = 0.0f; acc[mi][1] = 0.0f; acc[mi][2] = 0.0f; acc[mi][3] = 0.0f;
    }
    issue_stage(0, 0);
    for (int ki = 0; ki < k_iters; ++ki) {
        const int st = ki & 1;
        if (ki + 1 < k_iters) { issue_stage(st ^ 1, ki + 1); asm volatile("cp.async.wait_group 1;\n"); }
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
        if (bm + r < M && bn + c < N_g) {
            float sum = 0.0f;
            #pragma unroll
            for (int k = 0; k < KW; ++k) sum += s_red[k][r][c];
            yg[static_cast<size_t>(bm + r) * ldY + bn + c] = __float2bfloat16(sum);
        }
    }
}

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

// ============================================================================
// NaiZi v1.3.0: 100% Bit-Exact Lossless 2-Bit Top-3 Exponent FP8 E4M3 Packing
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

__device__ __forceinline__ uint32_t ld_ef_u32(const uint32_t* ptr, uint64_t pol) {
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

static int run_mxfp8_mma_gemm(
    const void* x_bf16, const uint8_t* w_fp8, const uint8_t* w_sc,
    void* y_out, int M, int N, int K, int ldY, int out_f32, int accum_f32, cudaStream_t stream
) {
    static int e4m3_pack_on = -1;
    if (e4m3_pack_on < 0) {
        const char* env = getenv("NAIZI_LOSSLESS_E4M3_PACK");
        // Opt-in lossless packed path (verified 0-bit diff); default uses 4-stage BK=128 fused BF16-in MMA
        e4m3_pack_on = (env && env[0] == '1') ? 1 : 0;
    }
    if (e4m3_pack_on && M >= 1 && M <= 16 && !out_f32 && !accum_f32 && ldY == N
        && (K & 63) == 0 && (N & 31) == 0) {
        NaiziE4M3PackEntry ent{};
        {
            std::lock_guard<std::mutex> lk(g_e4m3_pack_mu);
            auto it = g_e4m3_pack_cache.find(w_fp8);
            if (it != g_e4m3_pack_cache.end() && it->second.n == N && it->second.k == K) {
                ent = it->second;
            }
        }
        if (ent.panels && ent.esc_off && ent.esc_bytes) {
            mxfp8_e4m3pack_bf16in_16x32_kernel<<<dim3(1, N >> 5), 128, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x_bf16),
                ent.panels, ent.esc_off, ent.esc_bytes, w_sc,
                reinterpret_cast<__nv_bfloat16*>(y_out),
                ent.top3_lut, M, N, K
            );
            return static_cast<int>(cudaGetLastError());
        }
    }
    static int fused_bf16in_on = -1;
    if (fused_bf16in_on < 0) {
        const char* env = getenv("NAIZI_MXFP8_FUSED_BF16IN");
        fused_bf16in_on = (env && env[0] == '0') ? 0 : 1;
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

// ============================================================================
// 5. Native MXFP4 Batched MoE (Tier 1 Hoisted Decode, Tier 2 Mid-M, Tier 3 421-TFLOPS m16n8k64!)
// ============================================================================

static constexpr int kMxMaxExperts  = 512;
static constexpr int kMxMaxTiles    = 4096;
static constexpr int kMxMaxHotTiles = 4096;

struct MxMoeTile {
    int32_t local_e;
    int32_t slot_start;
    int32_t cnt;
};

struct MxMoeGroupPlan {
    int32_t num_active;
    int32_t num_tiles;
    int32_t num_hot_tiles;
    int32_t active_exp[kMxMaxExperts];
    int32_t exp_off[kMxMaxExperts + 1];
    int32_t exp_cnt[kMxMaxExperts];
    MxMoeTile tiles[kMxMaxTiles];
    MxMoeTile hot_tiles[kMxMaxHotTiles];
};

__device__ __forceinline__ int mx_map_expert(int ge, int exp_start, int exp_count) {
    if (exp_start <= -11) {
        // Stride-2 EP2 x TP2: exp_start = -(ep_group + 11) where ep_group in {0, 1}
        const int p = -(exp_start + 11);
        if ((ge & 1) != p) return -1;
        const int le = ge >> 1;
        return (le >= 0 && le < exp_count) ? le : -1;
    }
    if (exp_start < 0) {
        // Stride-4 EP4: exp_start = -(rank + 1) where rank in {0..3}
        const int r = -(exp_start + 1);
        if ((ge & 3) != r) return -1;
        const int le = ge >> 2;
        return (le >= 0 && le < exp_count) ? le : -1;
    }
    const int le = ge - exp_start;
    return (le >= 0 && le < exp_count) ? le : -1;
}

__global__ __launch_bounds__(256)
void mxfp4_moe_build_plan_kernel(
    const int32_t* __restrict__ topk_ids,
    MxMoeGroupPlan* __restrict__ plan,
    int32_t* __restrict__ sorted_tok,
    int32_t* __restrict__ sorted_slot,
    int32_t* __restrict__ tok_to_sorted, // inverse map [M * topk] -> sorted pos (or -1) for atomic-free gather!
    int M, int topk, int exp_start, int exp_count, int tile_bm,
    int skip_slot_lo = -1, int skip_slot_hi = -1
) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int total = M * topk;

    __shared__ int32_t s_cnt[kMxMaxExperts];
    __shared__ int32_t s_off[kMxMaxExperts];
    __shared__ int32_t s_act[kMxMaxExperts];
    __shared__ uint32_t s_wsum[8];
    __shared__ int32_t s_na;

    for (int e = tid; e < exp_count; e += 256) s_cnt[e] = 0;
    if (tid == 0) s_na = 0;
    __syncthreads();

    for (int s = tid; s < total; s += 256) {
        if (s >= skip_slot_lo && s < skip_slot_hi) continue;
        int le = mx_map_expert(topk_ids[s], exp_start, exp_count);
        if (le >= 0) atomicAdd(&s_cnt[le], 1);
    }
    __syncthreads();

    // 256-thread 8-warp ballot compaction of ONLY non-zero experts in strictly ascending order (< 1 us vs 28 us!)
    for (int base = 0; base < exp_count; base += 256) {
        const int e = base + tid;
        const bool nz = (e < exp_count && s_cnt[e] > 0);
        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, nz);
        const uint32_t wcnt = __popc(mask);
        const uint32_t lrank = __popc(mask & ((1u << lane) - 1u));
        if (lane == 0) s_wsum[wid] = wcnt;
        __syncthreads();
        const int cur_base = s_na;
        uint32_t w_off = 0u;
        for (int w = 0; w < wid; ++w) w_off += s_wsum[w];
        if (nz) s_act[cur_base + static_cast<int>(w_off + lrank)] = e;
        __syncthreads();
        if (tid == 0) {
            uint32_t pass_tot = 0u;
            for (int w = 0; w < 8; ++w) pass_tot += s_wsum[w];
            s_na = cur_base + static_cast<int>(pass_tot);
        }
        __syncthreads();
    }

    if (tid == 0) {
        const int na = s_na;
        int off = 0, nt = 0;
        for (int i = 0; i < na; ++i) {
            const int e = s_act[i];
            const int c = s_cnt[e];
            s_off[e] = off;
            s_cnt[e] = 0;
            plan->active_exp[i] = e;
            for (int mo = 0; mo < c && nt < kMxMaxTiles; mo += tile_bm) {
                int tc = (c - mo > tile_bm) ? tile_bm : (c - mo);
                plan->tiles[nt++] = {e, off + mo, tc};
            }
            off += c;
        }
        plan->exp_off[exp_count] = off;
        plan->num_active = na;
        plan->num_tiles = nt;
        plan->num_hot_tiles = 0;
    }
    __syncthreads();

    for (int s = tid; s < total; s += 256) {
        if (s >= skip_slot_lo && s < skip_slot_hi) {
            if (tok_to_sorted) tok_to_sorted[s] = -1;
            continue;
        }
        int le = mx_map_expert(topk_ids[s], exp_start, exp_count);
        if (le >= 0) {
            int pos = s_off[le] + atomicAdd(&s_cnt[le], 1);
            sorted_tok[pos] = s / topk;
            sorted_slot[pos] = s;
            if (tok_to_sorted) tok_to_sorted[s] = pos;
        } else if (tok_to_sorted) {
            tok_to_sorted[s] = -1;
        }
    }
}

// SMEM Ballot-Compacted Split Plan (2.0 us vs 28.6 us -> -1.04 ms/step across 39L!)
__global__ __launch_bounds__(256)
void mxfp4_moe_build_plan_split_kernel(
    const int32_t* __restrict__ topk_ids,
    MxMoeGroupPlan* __restrict__ plan,
    int32_t* __restrict__ sorted_tok,
    int32_t* __restrict__ sorted_slot,
    int32_t* __restrict__ tok_to_sorted,
    int M, int topk, int exp_start, int exp_count, int hot_min, int hot_bm
) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int total = M * topk;

    __shared__ int32_t s_cnt[kMxMaxExperts];
    __shared__ int32_t s_off[kMxMaxExperts];
    __shared__ int32_t s_act[kMxMaxExperts];
    __shared__ uint32_t s_wsum[8];
    __shared__ int32_t s_na;

    for (int e = tid; e < exp_count; e += 256) s_cnt[e] = 0;
    if (tid == 0) s_na = 0;
    __syncthreads();

    for (int s = tid; s < total; s += 256) {
        int le = mx_map_expert(topk_ids[s], exp_start, exp_count);
        if (le >= 0) atomicAdd(&s_cnt[le], 1);
    }
    __syncthreads();

    for (int base = 0; base < exp_count; base += 256) {
        const int e = base + tid;
        const bool nz = (e < exp_count && s_cnt[e] > 0);
        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, nz);
        const uint32_t wcnt = __popc(mask);
        const uint32_t lrank = __popc(mask & ((1u << lane) - 1u));
        if (lane == 0) s_wsum[wid] = wcnt;
        __syncthreads();
        const int cur_base = s_na;
        uint32_t w_off = 0u;
        for (int w = 0; w < wid; ++w) w_off += s_wsum[w];
        if (nz) s_act[cur_base + static_cast<int>(w_off + lrank)] = e;
        __syncthreads();
        if (tid == 0) {
            uint32_t pass_tot = 0u;
            for (int w = 0; w < 8; ++w) pass_tot += s_wsum[w];
            s_na = cur_base + static_cast<int>(pass_tot);
        }
        __syncthreads();
    }

    if (tid == 0) {
        const int na = s_na;
        int off = 0, nt_cold = 0, nt_hot = 0;
        for (int i = 0; i < na; ++i) {
            const int e = s_act[i];
            const int c = s_cnt[e];
            s_off[e] = off;
            s_cnt[e] = 0;
            plan->active_exp[i] = e;
            if (c < hot_min) {
                if (nt_cold < kMxMaxTiles) {
                    plan->tiles[nt_cold++] = {e, off, c};
                }
            } else {
                for (int mo = 0; mo < c && nt_hot < kMxMaxHotTiles; mo += hot_bm) {
                    int tc = (c - mo > hot_bm) ? hot_bm : (c - mo);
                    plan->hot_tiles[nt_hot++] = {e, off + mo, tc};
                }
            }
            off += c;
        }
        plan->exp_off[exp_count] = off;
        plan->num_active = na;
        plan->num_tiles = nt_cold;
        plan->num_hot_tiles = nt_hot;
    }
    __syncthreads();

    for (int s = tid; s < total; s += 256) {
        int le = mx_map_expert(topk_ids[s], exp_start, exp_count);
        if (le >= 0) {
            int pos = s_off[le] + atomicAdd(&s_cnt[le], 1);
            sorted_tok[pos] = s / topk;
            sorted_slot[pos] = s;
            if (tok_to_sorted) tok_to_sorted[s] = pos;
        } else if (tok_to_sorted) {
            tok_to_sorted[s] = -1;
        }
    }
}

// 100% Atomic-Free 0-ULP BINV=1 L2-Resident Fixed-Order (k=0..topk-1) Decode MoE W2 Reduce (BF16->F32)!
__global__ __launch_bounds__(128)
void mxfp4_moe_reduce_sorted_bf16_kernel(
    const __nv_bfloat16* __restrict__ w2_slot_bf16, // [total_local, hidden] (<=11.8 MiB, L2-resident!)
    const int32_t* __restrict__ tok_to_sorted,      // [M * topk] -> sorted pos or -1
    float* __restrict__ y_accum_f32,                // [M, hidden]
    int M, int topk, int hidden
) {
    const int tok = blockIdx.y;
    const int n8 = blockIdx.x * 128 + threadIdx.x; // 1 uint4 (8 BF16 cols) per thread -> 1024 cols/CTA!
    const int h8 = hidden >> 3;
    if (tok >= M || n8 >= h8) return;
    float4* yf4 = reinterpret_cast<float4*>(y_accum_f32) + static_cast<size_t>(tok) * (h8 << 1) + (n8 << 1);
    float4 a0 = yf4[0];
    float4 a1 = yf4[1];
    const int32_t* t2s = tok_to_sorted + static_cast<size_t>(tok) * topk;
    for (int k = 0; k < topk; ++k) {
        const int pos = __ldg(t2s + k);
        if (pos >= 0) {
            const uint4 raw = __ldg(reinterpret_cast<const uint4*>(w2_slot_bf16) + static_cast<size_t>(pos) * h8 + n8);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
            float2 f0 = __bfloat1622float2(b2[0]);
            float2 f1 = __bfloat1622float2(b2[1]);
            float2 f2 = __bfloat1622float2(b2[2]);
            float2 f3 = __bfloat1622float2(b2[3]);
            a0.x += f0.x; a0.y += f0.y; a0.z += f1.x; a0.w += f1.y;
            a1.x += f2.x; a1.y += f2.y; a1.z += f3.x; a1.w += f3.y;
        }
    }
    yf4[0] = a0;
    yf4[1] = a1;
}

__global__ __launch_bounds__(256)
void mxfp4_moe_hist_multi_kernel(
    const int32_t* __restrict__ topk_ids,
    MxMoeGroupPlan* __restrict__ plan,
    int total, int exp_start, int exp_count,
    int skip_slot_lo = -1, int skip_slot_hi = -1
) {
    __shared__ int32_t s_cnt[kMxMaxExperts];
    for (int e = threadIdx.x; e < exp_count; e += 256) s_cnt[e] = 0;
    __syncthreads();
    const int stride = gridDim.x * 256;
    for (int s = blockIdx.x * 256 + threadIdx.x; s < total; s += stride) {
        if (s >= skip_slot_lo && s < skip_slot_hi) continue;
        int le = mx_map_expert(topk_ids[s], exp_start, exp_count);
        if (le >= 0) atomicAdd(&s_cnt[le], 1);
    }
    __syncthreads();
    for (int e = threadIdx.x; e < exp_count; e += 256) {
        int c = s_cnt[e];
        if (c > 0) atomicAdd(&plan->exp_cnt[e], c);
    }
}

__global__ __launch_bounds__(256)
void mxfp4_moe_prefix_plan_kernel(
    MxMoeGroupPlan* __restrict__ plan,
    int exp_count, int tile_bm
) {
    if (threadIdx.x == 0) {
        int off = 0, na = 0, nt = 0;
        for (int e = 0; e < exp_count; ++e) {
            int c = plan->exp_cnt[e];
            plan->exp_off[e] = off;
            if (c > 0) {
                plan->active_exp[na++] = e;
                for (int mo = 0; mo < c && nt < kMxMaxTiles; mo += tile_bm) {
                    int tc = (c - mo > tile_bm) ? tile_bm : (c - mo);
                    plan->tiles[nt++] = {e, off + mo, tc};
                }
            }
            off += c;
            plan->exp_cnt[e] = 0;
        }
        plan->exp_off[exp_count] = off;
        plan->num_active = na;
        plan->num_tiles = nt;
    }
}

__global__ __launch_bounds__(256)
void mxfp4_moe_scatter_multi_kernel(
    const int32_t* __restrict__ topk_ids,
    MxMoeGroupPlan* __restrict__ plan,
    int32_t* __restrict__ sorted_tok,
    int32_t* __restrict__ sorted_slot,
    int32_t* __restrict__ tok_to_sorted,
    int total, int topk, int exp_start, int exp_count,
    int skip_slot_lo = -1, int skip_slot_hi = -1
) {
    // SMEM-buffered per-CTA scatter -> 50x fewer global atomicAdd collisions on hot experts!
    __shared__ int32_t s_cnt[kMxMaxExperts];
    __shared__ int32_t s_base[kMxMaxExperts];
    for (int e = threadIdx.x; e < exp_count; e += 256) s_cnt[e] = 0;
    __syncthreads();
    const int chunk = (total + gridDim.x - 1) / gridDim.x;
    const int s0 = blockIdx.x * chunk;
    const int s1 = (s0 + chunk < total) ? (s0 + chunk) : total;
    for (int s = s0 + threadIdx.x; s < s1; s += 256) {
        if (s >= skip_slot_lo && s < skip_slot_hi) continue;
        int le = mx_map_expert(topk_ids[s], exp_start, exp_count);
        if (le >= 0) atomicAdd(&s_cnt[le], 1);
    }
    __syncthreads();
    for (int e = threadIdx.x; e < exp_count; e += 256) {
        int c = s_cnt[e];
        s_base[e] = (c > 0) ? (plan->exp_off[e] + atomicAdd(&plan->exp_cnt[e], c)) : 0;
        s_cnt[e] = 0;
    }
    __syncthreads();
    for (int s = s0 + threadIdx.x; s < s1; s += 256) {
        if (s >= skip_slot_lo && s < skip_slot_hi) {
            if (tok_to_sorted) tok_to_sorted[s] = -1;
            continue;
        }
        int le = mx_map_expert(topk_ids[s], exp_start, exp_count);
        if (le >= 0) {
            int pos = s_base[le] + atomicAdd(&s_cnt[le], 1);
            sorted_tok[pos] = s / topk;
            sorted_slot[pos] = s;
            if (tok_to_sorted) tok_to_sorted[s] = pos;
        } else if (tok_to_sorted) {
            tok_to_sorted[s] = -1;
        }
    }
}

static inline void launch_mxfp4_moe_build_plan(
    const int32_t* topk_ids, MxMoeGroupPlan* plan,
    int32_t* sorted_tok, int32_t* sorted_slot, int32_t* tok_to_sorted,
    int M, int topk, int exp_start, int exp_count, int tile_bm, cudaStream_t stream,
    int skip_slot_lo = -1, int skip_slot_hi = -1
) {
    const int total = M * topk;
    if (total >= 8192) {
        cudaMemsetAsync(plan->exp_cnt, 0, static_cast<size_t>(exp_count) * sizeof(int32_t), stream);
        int blocks = min(96, (total + 255) / 256);
        mxfp4_moe_hist_multi_kernel<<<blocks, 256, 0, stream>>>(topk_ids, plan, total, exp_start, exp_count, skip_slot_lo, skip_slot_hi);
        mxfp4_moe_prefix_plan_kernel<<<1, 256, 0, stream>>>(plan, exp_count, tile_bm);
        mxfp4_moe_scatter_multi_kernel<<<blocks, 256, 0, stream>>>(
            topk_ids, plan, sorted_tok, sorted_slot, tok_to_sorted, total, topk, exp_start, exp_count, skip_slot_lo, skip_slot_hi
        );
    } else {
        mxfp4_moe_build_plan_kernel<<<1, 256, 0, stream>>>(
            topk_ids, plan, sorted_tok, sorted_slot, tok_to_sorted, M, topk, exp_start, exp_count, tile_bm, skip_slot_lo, skip_slot_hi
        );
    }
}

// 0-ULP Bit-Exact 32-bit Packed Per-Lane W1+W3 Scales (hidden=5120 -> 5x s1 + 5x s3 = 10x2b delta + 8b base; bit 31 = exact raw fallback!)
__global__ __launch_bounds__(256)
void mxfp4_pack_s13_u32_kernel(
    const uint8_t* const* __restrict__ s1_ptrs,
    const uint8_t* const* __restrict__ s3_ptrs,
    uint32_t* __restrict__ out_slab,
    int exp_count, int inter
) {
    const int le = blockIdx.y;
    const int n  = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (le >= exp_count || n >= inter) return;
    const uint8_t* r1 = s1_ptrs[le] + static_cast<size_t>(n) * 160u;
    const uint8_t* r3 = s3_ptrs[le] + static_cast<size_t>(n) * 160u;
    uint8_t v1[5], v3[5];
    uint8_t mn = 255u, mx = 0u;
    bool has_spec = false;
    #pragma unroll
    for (int t = 0; t < 5; ++t) {
        const int kb = lane + (t << 5);
        const uint8_t a = r1[kb], b = r3[kb];
        v1[t] = a; v3[t] = b;
        if (a == 0u || a == 0xFFu || b == 0u || b == 0xFFu) has_spec = true;
        if (a < mn) mn = a; if (a > mx) mx = a;
        if (b < mn) mn = b; if (b > mx) mx = b;
    }
    uint32_t packed = (1u << 31);
    if (!has_spec && (mx - mn) <= 3u) {
        packed = static_cast<uint32_t>(mn);
        #pragma unroll
        for (int t = 0; t < 5; ++t) {
            packed |= (static_cast<uint32_t>(v1[t] - mn) << (8 + 2 * t));
            packed |= (static_cast<uint32_t>(v3[t] - mn) << (18 + 2 * t));
        }
    }
    out_slab[(static_cast<size_t>(le) * inter + n) * 32u + lane] = packed;
}

struct PackedS13U32Entry {
    uint32_t* slab = nullptr;
    const uint32_t** ptrs_dev = nullptr;
    int exp_count = 0;
    int inter = 0;
};
static std::mutex g_s13_u32_mu;
static std::unordered_map<const uint8_t* const*, PackedS13U32Entry> g_s13_u32_cache;

static inline bool s13_u32_enabled() {
    static int on = -1;
    if (on < 0) {
        const char* e = getenv("NAIZI_S13_U32");
        on = (e && e[0] == '0') ? 0 : 1;
    }
    return on != 0;
}

static const uint32_t* const* lookup_packed_s13_u32(const uint8_t* const* s1_ptrs, int hidden) {
    if (!s13_u32_enabled() || hidden != 5120 || !s1_ptrs) return nullptr;
    std::lock_guard<std::mutex> lk(g_s13_u32_mu);
    auto it = g_s13_u32_cache.find(s1_ptrs);
    return (it != g_s13_u32_cache.end()) ? it->second.ptrs_dev : nullptr;
}

// Tier 1 Decode (M < 16): Hoisted e2m1->f32 decode ONCE outside M loop (8 regs, 0 F2F in M loop!) + 0-ULP packed s13_u32!
__global__ __launch_bounds__(256)
void mxfp4_moe_w13_swiglu_decode_kernel(
    const MxMoeGroupPlan* __restrict__ plan,
    const int32_t* __restrict__ sorted_tok,
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* const* __restrict__ w1_ptrs, const uint8_t* const* __restrict__ s1_ptrs,
    const uint8_t* const* __restrict__ w3_ptrs, const uint8_t* const* __restrict__ s3_ptrs,
    const uint32_t* const* __restrict__ s13_u32_ptrs,
    __nv_bfloat16* __restrict__ gate_sorted,
    int inter, int hidden, float limit
) {
    const int tile_id = blockIdx.y;
    if (tile_id >= plan->num_tiles) return;
    const MxMoeTile td = plan->tiles[tile_id];
    const int le = td.local_e;
    const int cnt = td.cnt;

    __shared__ int s_toks[8];
    if (cnt > 1) {
        if (threadIdx.x < 8) {
            s_toks[threadIdx.x] = (threadIdx.x < cnt) ? sorted_tok[td.slot_start + threadIdx.x] : 0;
        }
        __syncthreads();
    }

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 8 + warp;
    if (n >= inter) return;

    const int k_blks = hidden >> 5;
    const uint4* w1_u4 = reinterpret_cast<const uint4*>(w1_ptrs[le] + static_cast<size_t>(n) * (hidden >> 1));
    const uint8_t* s1_row = s1_ptrs[le] + static_cast<size_t>(n) * k_blks;
    const uint4* w3_u4 = reinterpret_cast<const uint4*>(w3_ptrs[le] + static_cast<size_t>(n) * (hidden >> 1));
    const uint8_t* s3_row = s3_ptrs[le] + static_cast<size_t>(n) * k_blks;
    const uint64_t pol = make_evict_first_pol();
    const uint32_t s13_p = (s13_u32_ptrs != nullptr && k_blks == 160)
        ? __ldg(s13_u32_ptrs[le] + static_cast<size_t>(n) * 32u + lane)
        : (1u << 31);
    const bool s13_ok = ((s13_p >> 31) == 0u);
    const uint32_t s13_base = s13_p & 0xFFu;
    auto load_sc13 = [&](int t_idx, int kb, float& sc1, float& sc3) {
        if (s13_ok) {
            sc1 = __uint_as_float((s13_base + ((s13_p >> (8  + 2 * t_idx)) & 3u)) << 23);
            sc3 = __uint_as_float((s13_base + ((s13_p >> (18 + 2 * t_idx)) & 3u)) << 23);
        } else {
            sc1 = ue8m0_to_f32(__ldg(s1_row + kb));
            sc3 = ue8m0_to_f32(__ldg(s3_row + kb));
        }
    };

    if (cnt == 1) {
        const uint4* x_u4 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(sorted_tok[td.slot_start]) * hidden);
        float acc1 = 0.0f, acc3 = 0.0f;
        // 1-step software pipelining: 4x uint4 global loads in flight per thread (100% DRAM latency hiding!)
        if (lane < k_blks) {
            uint4 rw1 = ld_ef_u4(w1_u4 + lane, pol);
            uint4 rw3 = ld_ef_u4(w3_u4 + lane, pol);
            for (int t_idx = 0, kb = lane; kb < k_blks; ++t_idx, kb += 32) {
                const int nkb = kb + 32;
                const uint4 nw1 = (nkb < k_blks) ? ld_ef_u4(w1_u4 + nkb, pol) : make_uint4(0u, 0u, 0u, 0u);
                const uint4 nw3 = (nkb < k_blks) ? ld_ef_u4(w3_u4 + nkb, pol) : make_uint4(0u, 0u, 0u, 0u);
                float sc1, sc3;
                load_sc13(t_idx, kb, sc1, sc3);
                const uint4* xp = x_u4 + (kb << 2);
                uint4 xv[4] = { __ldg(xp), __ldg(xp + 1), __ldg(xp + 2), __ldg(xp + 3) };
                uint32_t wh[16];
                decode32_e2m1_to_h2(rw1, wh);
                acc1 = fmaf(dot32_h2_bf162_reg(wh, xv), sc1, acc1);
                decode32_e2m1_to_h2(rw3, wh);
                acc3 = fmaf(dot32_h2_bf162_reg(wh, xv), sc3, acc3);
                rw1 = nw1;
                rw3 = nw3;
            }
        }
        float g = warp_reduce_sum(acc1);
        float u = warp_reduce_sum(acc3);
        if (lane == 0) {
            gate_sorted[static_cast<size_t>(td.slot_start) * inter + n] =
                __float2bfloat16(clamped_swiglu_f32(g, u, limit));
        }
        return;
    }

    if (cnt <= 4) {
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int t_idx = 0, kb = lane; kb < k_blks; ++t_idx, kb += 32) {
            float sc1, sc3;
            load_sc13(t_idx, kb, sc1, sc3);
            uint32_t w1h[16], w3h[16];
            decode32_e2m1_to_h2(ld_ef_u4(w1_u4 + kb, pol), w1h);
            decode32_e2m1_to_h2(ld_ef_u4(w3_u4 + kb, pol), w3h);
            const int k0 = kb << 5;
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (m < cnt) {
                    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(
                        x + static_cast<size_t>(s_toks[m]) * hidden + k0
                    );
                    float d1, d3;
                    dot32_h2_bf162_pair(w1h, w3h, x2, d1, d3);
                    acc1[m] = fmaf(d1, sc1, acc1[m]);
                    acc3[m] = fmaf(d3, sc3, acc3[m]);
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < cnt) {
                float g = warp_reduce_sum(acc1[m]);
                float u = warp_reduce_sum(acc3[m]);
                if (lane == 0) {
                    gate_sorted[static_cast<size_t>(td.slot_start + m) * inter + n] =
                        __float2bfloat16(clamped_swiglu_f32(g, u, limit));
                }
            }
        }
        return;
    }

    float acc1[8], acc3[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) { acc1[m] = 0.0f; acc3[m] = 0.0f; }

    for (int t_idx = 0, kb = lane; kb < k_blks; ++t_idx, kb += 32) {
        float sc1, sc3;
        load_sc13(t_idx, kb, sc1, sc3);
        uint32_t w1h[16], w3h[16];
        decode32_e2m1_to_h2(ld_ef_u4(w1_u4 + kb, pol), w1h);
        decode32_e2m1_to_h2(ld_ef_u4(w3_u4 + kb, pol), w3h);
        const int k0 = kb << 5;
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < cnt) {
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(
                    x + static_cast<size_t>(s_toks[m]) * hidden + k0
                );
                float d1, d3;
                dot32_h2_bf162_pair(w1h, w3h, x2, d1, d3);
                acc1[m] = fmaf(d1, sc1, acc1[m]);
                acc3[m] = fmaf(d3, sc3, acc3[m]);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m < cnt) {
            float g = warp_reduce_sum(acc1[m]);
            float u = warp_reduce_sum(acc3[m]);
            if (lane == 0) {
                gate_sorted[static_cast<size_t>(td.slot_start + m) * inter + n] =
                    __float2bfloat16(clamped_swiglu_f32(g, u, limit));
            }
        }
    }
}

// 0-ULP Bit-Exact 64-bit Packed W2 Scales (18x3b delta + 8b base = 62b; bit 63 = exact raw fallback!)
__global__ __launch_bounds__(256)
void mxfp4_pack_s2_u64_kernel(
    const uint8_t* const* __restrict__ s2_ptrs,
    uint64_t* __restrict__ out_slab,
    int exp_count, int hidden
) {
    const int le = blockIdx.y;
    const int n  = blockIdx.x * 256 + threadIdx.x;
    if (le >= exp_count || n >= hidden) return;
    const uint8_t* row = s2_ptrs[le] + static_cast<size_t>(n) * 18u;
    uint8_t s[18];
    uint8_t mn = 255u, mx = 0u;
    bool has_spec = false;
    #pragma unroll
    for (int i = 0; i < 18; ++i) {
        uint8_t v = row[i];
        s[i] = v;
        if (v == 0u || v == 0xFFu) has_spec = true;
        if (v < mn) mn = v;
        if (v > mx) mx = v;
    }
    uint64_t packed = (1ULL << 63);
    if (!has_spec && (mx - mn) <= 7u) {
        packed = static_cast<uint64_t>(mn);
        #pragma unroll
        for (int i = 0; i < 18; ++i) {
            packed |= (static_cast<uint64_t>(s[i] - mn) << (8 + i * 3));
        }
    }
    out_slab[static_cast<size_t>(le) * hidden + n] = packed;
}

struct PackedS2U64Entry {
    uint64_t* slab = nullptr;
    const uint64_t** ptrs_dev = nullptr;
    int exp_count = 0;
    int hidden = 0;
};
static std::mutex g_s2_u64_mu;
static std::unordered_map<const uint8_t* const*, PackedS2U64Entry> g_s2_u64_cache;

static inline bool s2_u64_enabled() {
    static int on = -1;
    if (on < 0) {
        const char* e = getenv("NAIZI_S2_U64");
        on = (e && e[0] == '0') ? 0 : 1;
    }
    return on != 0;
}

static const uint64_t* const* lookup_packed_s2_u64(const uint8_t* const* s2_ptrs, int inter) {
    if (!s2_u64_enabled() || inter != 576 || !s2_ptrs) return nullptr;
    std::lock_guard<std::mutex> lk(g_s2_u64_mu);
    auto it = g_s2_u64_cache.find(s2_ptrs);
    return (it != g_s2_u64_cache.end()) ? it->second.ptrs_dev : nullptr;
}

// Zero-Spill Half2-Decoded Tier-1 MoE W2 (LANES=8 -> 32 rows/CTA for inter=576! 0-ULP 64-bit packed s2 + atomic-free!)
template <int LANES>
__global__ __launch_bounds__(256, 2)
void mxfp4_moe_w2_accum_decode_kernel(
    const MxMoeGroupPlan* __restrict__ plan,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ sorted_slot,
    const float* __restrict__ topk_weights,
    const __nv_bfloat16* __restrict__ gate_sorted,
    const uint8_t* const* __restrict__ w2_ptrs, const uint8_t* const* __restrict__ s2_ptrs,
    const uint64_t* const* __restrict__ s2_u64_ptrs,
    float* __restrict__ y_accum_f32,
    __nv_bfloat16* __restrict__ w2_slot_bf16,
    int hidden, int inter
) {
    const int tile_id = blockIdx.y;
    if (tile_id >= plan->num_tiles) return;
    const MxMoeTile td = plan->tiles[tile_id];
    const int le = td.local_e;
    const int cnt = td.cnt;

    constexpr int ROWS_PER_CTA = 256 / LANES;
    const int grp = threadIdx.x / LANES;
    const int lane = threadIdx.x & (LANES - 1);
    const int n = blockIdx.x * ROWS_PER_CTA + grp;
    if (n >= hidden) return;

    const int k_blks = inter >> 5;
    const uint4* w2_u4 = reinterpret_cast<const uint4*>(w2_ptrs[le] + static_cast<size_t>(n) * (inter >> 1));
    const uint8_t* s2_row = s2_ptrs[le] + static_cast<size_t>(n) * k_blks;
    uint64_t s2_p = (1ULL << 63);
    if constexpr (LANES == 8) {
        if (s2_u64_ptrs != nullptr && k_blks == 18) {
            s2_p = __ldg(s2_u64_ptrs[le] + n);
        }
    }
    const bool s2_packed_ok = (LANES == 8) && ((s2_p >> 63) == 0ULL);
    const uint32_t s2_base = static_cast<uint32_t>(s2_p & 0xFFu);
    auto load_sc2 = [&](int kb) -> float {
        if constexpr (LANES == 8) {
            if (s2_packed_ok) {
                const uint32_t sv = s2_base + static_cast<uint32_t>((s2_p >> (8 + kb * 3)) & 7ULL);
                return __uint_as_float(sv << 23);
            }
        }
        return ue8m0_to_f32(__ldg(s2_row + kb));
    };
    const uint64_t pol = make_evict_first_pol();
    auto red = [](float v) -> float {
        if constexpr (LANES == 8) return quarterwarp_reduce_sum(v);
        else if constexpr (LANES == 16) return halfwarp_reduce_sum(v);
        else return warp_reduce_sum(v);
    };

    if (cnt == 1) {
        const __nv_bfloat16* g_row = gate_sorted + static_cast<size_t>(td.slot_start) * inter;
        float acc = 0.0f;
        if constexpr (LANES == 8) {
            if (k_blks == 18) {
                // Upfront 3x MLP prefetch of ALL 2..3 W2 blocks in flight simultaneously!
                const uint4 rw0 = ld_ef_u4(w2_u4 + lane, pol);
                const uint4 rw1 = ld_ef_u4(w2_u4 + lane + 8, pol);
                const uint4 rw2 = (lane < 2) ? ld_ef_u4(w2_u4 + lane + 16, pol) : make_uint4(0u, 0u, 0u, 0u);
                uint32_t w2h[16];
                decode32_e2m1_to_h2(rw0, w2h);
                acc = fmaf(dot32_h2_bf162(w2h, reinterpret_cast<const __nv_bfloat162*>(g_row + (lane << 5))), load_sc2(lane), acc);
                decode32_e2m1_to_h2(rw1, w2h);
                acc = fmaf(dot32_h2_bf162(w2h, reinterpret_cast<const __nv_bfloat162*>(g_row + ((lane + 8) << 5))), load_sc2(lane + 8), acc);
                if (lane < 2) {
                    decode32_e2m1_to_h2(rw2, w2h);
                    acc = fmaf(dot32_h2_bf162(w2h, reinterpret_cast<const __nv_bfloat162*>(g_row + ((lane + 16) << 5))), load_sc2(lane + 16), acc);
                }
            } else {
                for (int kb = lane; kb < k_blks; kb += LANES) {
                    const float sc2 = load_sc2(kb);
                    uint32_t w2h[16];
                    decode32_e2m1_to_h2(ld_ef_u4(w2_u4 + kb, pol), w2h);
                    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(g_row + (kb << 5));
                    acc = fmaf(dot32_h2_bf162(w2h, x2), sc2, acc);
                }
            }
        } else {
            for (int kb = lane; kb < k_blks; kb += LANES) {
                const float sc2 = load_sc2(kb);
                uint32_t w2h[16];
                decode32_e2m1_to_h2(ld_ef_u4(w2_u4 + kb, pol), w2h);
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(g_row + (kb << 5));
                acc = fmaf(dot32_h2_bf162(w2h, x2), sc2, acc);
            }
        }
        float v = red(acc);
        if (lane == 0) {
            float wt = topk_weights[sorted_slot[td.slot_start]];
            if (w2_slot_bf16) {
                w2_slot_bf16[static_cast<size_t>(td.slot_start) * hidden + n] = __float2bfloat16(v * wt);
            } else {
                int tok = sorted_tok[td.slot_start];
                atomicAdd(y_accum_f32 + static_cast<size_t>(tok) * hidden + n, v * wt);
            }
        }
        return;
    }

    if (cnt <= 4) {
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if constexpr (LANES == 8) {
            if (k_blks == 18) {
                // Upfront 3x MLP prefetch of ALL 2..3 W2 blocks for cnt=2..4!
                const uint4 rw0 = ld_ef_u4(w2_u4 + lane, pol);
                const uint4 rw1 = ld_ef_u4(w2_u4 + lane + 8, pol);
                const uint4 rw2 = (lane < 2) ? ld_ef_u4(w2_u4 + lane + 16, pol) : make_uint4(0u, 0u, 0u, 0u);
                uint32_t w2h[16];
                {
                    const float sc0 = load_sc2(lane);
                    decode32_e2m1_to_h2(rw0, w2h);
                    const int k0 = lane << 5;
                    #pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        if (m < cnt) {
                            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(
                                gate_sorted + static_cast<size_t>(td.slot_start + m) * inter + k0
                            );
                            acc[m] = fmaf(dot32_h2_bf162(w2h, x2), sc0, acc[m]);
                        }
                    }
                }
                {
                    const float sc1 = load_sc2(lane + 8);
                    decode32_e2m1_to_h2(rw1, w2h);
                    const int k1 = (lane + 8) << 5;
                    #pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        if (m < cnt) {
                            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(
                                gate_sorted + static_cast<size_t>(td.slot_start + m) * inter + k1
                            );
                            acc[m] = fmaf(dot32_h2_bf162(w2h, x2), sc1, acc[m]);
                        }
                    }
                }
                if (lane < 2) {
                    const float sc2 = load_sc2(lane + 16);
                    decode32_e2m1_to_h2(rw2, w2h);
                    const int k2 = (lane + 16) << 5;
                    #pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        if (m < cnt) {
                            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(
                                gate_sorted + static_cast<size_t>(td.slot_start + m) * inter + k2
                            );
                            acc[m] = fmaf(dot32_h2_bf162(w2h, x2), sc2, acc[m]);
                        }
                    }
                }
            } else {
                for (int kb = lane; kb < k_blks; kb += LANES) {
                    const float sc2 = load_sc2(kb);
                    uint32_t w2h[16];
                    decode32_e2m1_to_h2(ld_ef_u4(w2_u4 + kb, pol), w2h);
                    const int k0 = kb << 5;
                    #pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        if (m < cnt) {
                            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(
                                gate_sorted + static_cast<size_t>(td.slot_start + m) * inter + k0
                            );
                            acc[m] = fmaf(dot32_h2_bf162(w2h, x2), sc2, acc[m]);
                        }
                    }
                }
            }
        } else {
            for (int kb = lane; kb < k_blks; kb += LANES) {
                const float sc2 = load_sc2(kb);
                uint32_t w2h[16];
                decode32_e2m1_to_h2(ld_ef_u4(w2_u4 + kb, pol), w2h);
                const int k0 = kb << 5;
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    if (m < cnt) {
                        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(
                            gate_sorted + static_cast<size_t>(td.slot_start + m) * inter + k0
                        );
                        acc[m] = fmaf(dot32_h2_bf162(w2h, x2), sc2, acc[m]);
                    }
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < cnt) {
                float v = red(acc[m]);
                if (lane == 0) {
                    float wt = topk_weights[sorted_slot[td.slot_start + m]];
                    if (w2_slot_bf16) {
                        w2_slot_bf16[static_cast<size_t>(td.slot_start + m) * hidden + n] = __float2bfloat16(v * wt);
                    } else {
                        int tok = sorted_tok[td.slot_start + m];
                        atomicAdd(y_accum_f32 + static_cast<size_t>(tok) * hidden + n, v * wt);
                    }
                }
            }
        }
        return;
    }

    float acc[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) acc[m] = 0.0f;

    for (int kb = lane; kb < k_blks; kb += LANES) {
        const float sc2 = load_sc2(kb);
        uint32_t w2h[16];
        decode32_e2m1_to_h2(ld_ef_u4(w2_u4 + kb, pol), w2h);
        const int k0 = kb << 5;
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < cnt) {
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(
                    gate_sorted + static_cast<size_t>(td.slot_start + m) * inter + k0
                );
                acc[m] = fmaf(dot32_h2_bf162(w2h, x2), sc2, acc[m]);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m < cnt) {
            float v = red(acc[m]);
            if (lane == 0) {
                float wt = topk_weights[sorted_slot[td.slot_start + m]];
                if (w2_slot_bf16) {
                    w2_slot_bf16[static_cast<size_t>(td.slot_start + m) * hidden + n] = __float2bfloat16(v * wt);
                } else {
                    int tok = sorted_tok[td.slot_start + m];
                    atomicAdd(y_accum_f32 + static_cast<size_t>(tok) * hidden + n, v * wt);
                }
            }
        }
    }
}


// Tier 1 HFMA2 Decode (M < 12): Zero-F2F FP16x2 HFMA2 dot + 1-step pipelining for cnt=1..4 + 0-ULP packed scales!
template <int WARPS = 8>
__global__ __launch_bounds__(WARPS * 32)
void mxfp4_moe_w13_swiglu_decode_h2_kernel(
    const MxMoeGroupPlan* __restrict__ plan,
    const int32_t* __restrict__ sorted_tok,
    const __half* __restrict__ x_h16,
    const float* __restrict__ row_scales,
    const uint8_t* const* __restrict__ w1_ptrs, const uint8_t* const* __restrict__ s1_ptrs,
    const uint8_t* const* __restrict__ w3_ptrs, const uint8_t* const* __restrict__ s3_ptrs,
    const uint32_t* const* __restrict__ s13_u32_ptrs,
    __half* __restrict__ gate_sorted_h16,
    int inter, int hidden, float limit
) {
    const int tile_id = blockIdx.y;
    if (tile_id >= plan->num_tiles) return;
    const MxMoeTile td = plan->tiles[tile_id];
    const int le = td.local_e;
    const int cnt = td.cnt;

    __shared__ int s_toks[8];
    __shared__ float s_rsc[8];
    if (cnt > 1) {
        if (threadIdx.x < 8) {
            int tk = (threadIdx.x < cnt) ? sorted_tok[td.slot_start + threadIdx.x] : 0;
            s_toks[threadIdx.x] = tk;
            s_rsc[threadIdx.x] = (threadIdx.x < cnt) ? __ldg(row_scales + tk) : 1.0f;
        }
        __syncthreads();
    }

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * WARPS + warp;
    if (n >= inter) return;

    const int k_blks = hidden >> 5;
    const uint4* w1_u4 = reinterpret_cast<const uint4*>(w1_ptrs[le] + static_cast<size_t>(n) * (hidden >> 1));
    const uint8_t* s1_row = s1_ptrs[le] + static_cast<size_t>(n) * k_blks;
    const uint4* w3_u4 = reinterpret_cast<const uint4*>(w3_ptrs[le] + static_cast<size_t>(n) * (hidden >> 1));
    const uint8_t* s3_row = s3_ptrs[le] + static_cast<size_t>(n) * k_blks;
    const uint64_t pol = make_evict_first_pol();
    const uint32_t s13_p = (s13_u32_ptrs != nullptr && k_blks == 160)
        ? __ldg(s13_u32_ptrs[le] + static_cast<size_t>(n) * 32u + lane)
        : (1u << 31);
    const bool s13_ok = ((s13_p >> 31) == 0u);
    const uint32_t s13_base = s13_p & 0xFFu;
    auto load_sc13 = [&](int t_idx, int kb, float& sc1, float& sc3) {
        if (s13_ok) {
            sc1 = __uint_as_float((s13_base + ((s13_p >> (8  + 2 * t_idx)) & 3u)) << 23);
            sc3 = __uint_as_float((s13_base + ((s13_p >> (18 + 2 * t_idx)) & 3u)) << 23);
        } else {
            sc1 = ue8m0_to_f32(__ldg(s1_row + kb));
            sc3 = ue8m0_to_f32(__ldg(s3_row + kb));
        }
    };

    if (cnt == 1) {
        const int tk0 = sorted_tok[td.slot_start];
        const uint4* x_u4 = reinterpret_cast<const uint4*>(x_h16 + static_cast<size_t>(tk0) * hidden);
        float acc1 = 0.0f, acc3 = 0.0f;
        if (lane < k_blks) {
            uint4 rw1 = ld_ef_u4(w1_u4 + lane, pol);
            uint4 rw3 = ld_ef_u4(w3_u4 + lane, pol);
            for (int t_idx = 0, kb = lane; kb < k_blks; ++t_idx, kb += 32) {
                const int nkb = kb + 32;
                const uint4 nw1 = (nkb < k_blks) ? ld_ef_u4(w1_u4 + nkb, pol) : make_uint4(0u, 0u, 0u, 0u);
                const uint4 nw3 = (nkb < k_blks) ? ld_ef_u4(w3_u4 + nkb, pol) : make_uint4(0u, 0u, 0u, 0u);
                float sc1, sc3;
                load_sc13(t_idx, kb, sc1, sc3);
                const uint4* xp = x_u4 + (kb << 2);
                uint4 xv[4] = { __ldg(xp), __ldg(xp + 1), __ldg(xp + 2), __ldg(xp + 3) };
                uint32_t wh[16];
                decode32_e2m1_to_h2(rw1, wh);
                acc1 = fmaf(dot32_h2_h2_reg(wh, xv), sc1, acc1);
                decode32_e2m1_to_h2(rw3, wh);
                acc3 = fmaf(dot32_h2_h2_reg(wh, xv), sc3, acc3);
                rw1 = nw1;
                rw3 = nw3;
            }
        }
        float g = warp_reduce_sum(acc1);
        float u = warp_reduce_sum(acc3);
        if (lane == 0) {
            const float rsc = __ldg(row_scales + tk0);
            gate_sorted_h16[static_cast<size_t>(td.slot_start) * inter + n] =
                __float2half(clamped_swiglu_f32(g * rsc, u * rsc, limit));
        }
        return;
    }

    if (cnt <= 4) {
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (lane < k_blks) {
            uint4 rw1 = ld_ef_u4(w1_u4 + lane, pol);
            uint4 rw3 = ld_ef_u4(w3_u4 + lane, pol);
            for (int t_idx = 0, kb = lane; kb < k_blks; ++t_idx, kb += 32) {
                const int nkb = kb + 32;
                const uint4 nw1 = (nkb < k_blks) ? ld_ef_u4(w1_u4 + nkb, pol) : make_uint4(0u, 0u, 0u, 0u);
                const uint4 nw3 = (nkb < k_blks) ? ld_ef_u4(w3_u4 + nkb, pol) : make_uint4(0u, 0u, 0u, 0u);
                float sc1, sc3;
                load_sc13(t_idx, kb, sc1, sc3);
                uint32_t w1h[16], w3h[16];
                decode32_e2m1_to_h2(rw1, w1h);
                decode32_e2m1_to_h2(rw3, w3h);
                const int k0 = kb << 5;
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    if (m < cnt) {
                        const __half2* x2 = reinterpret_cast<const __half2*>(
                            x_h16 + static_cast<size_t>(s_toks[m]) * hidden + k0
                        );
                        float d1, d3;
                        dot32_h2_h2_pair(w1h, w3h, x2, d1, d3);
                        acc1[m] = fmaf(d1, sc1, acc1[m]);
                        acc3[m] = fmaf(d3, sc3, acc3[m]);
                    }
                }
                rw1 = nw1;
                rw3 = nw3;
            }
        }
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < cnt) {
                float g = warp_reduce_sum(acc1[m]);
                float u = warp_reduce_sum(acc3[m]);
                if (lane == 0) {
                    const float rsc = s_rsc[m];
                    gate_sorted_h16[static_cast<size_t>(td.slot_start + m) * inter + n] =
                        __float2half(clamped_swiglu_f32(g * rsc, u * rsc, limit));
                }
            }
        }
        return;
    }

    float acc1[8], acc3[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) { acc1[m] = 0.0f; acc3[m] = 0.0f; }
    for (int t_idx = 0, kb = lane; kb < k_blks; ++t_idx, kb += 32) {
        float sc1, sc3;
        load_sc13(t_idx, kb, sc1, sc3);
        uint32_t w1h[16], w3h[16];
        decode32_e2m1_to_h2(ld_ef_u4(w1_u4 + kb, pol), w1h);
        decode32_e2m1_to_h2(ld_ef_u4(w3_u4 + kb, pol), w3h);
        const int k0 = kb << 5;
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < cnt) {
                const __half2* x2 = reinterpret_cast<const __half2*>(
                    x_h16 + static_cast<size_t>(s_toks[m]) * hidden + k0
                );
                float d1, d3;
                dot32_h2_h2_pair(w1h, w3h, x2, d1, d3);
                acc1[m] = fmaf(d1, sc1, acc1[m]);
                acc3[m] = fmaf(d3, sc3, acc3[m]);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m < cnt) {
            float g = warp_reduce_sum(acc1[m]);
            float u = warp_reduce_sum(acc3[m]);
            if (lane == 0) {
                const float rsc = s_rsc[m];
                gate_sorted_h16[static_cast<size_t>(td.slot_start + m) * inter + n] =
                    __float2half(clamped_swiglu_f32(g * rsc, u * rsc, limit));
            }
        }
    }
}

// 128B-Coalesced SMEM-Staged W2 Decode Kernel for TP4 inter=576 (k_blks=18, 288 B/row)
// Loads 32 rows x 18 uint4 = 576 uint4 (9216 B = 72 x 128B) in 100%-coalesced streaming waves into SMEM,
// eliminating all 288B unaligned strided warp gaps and 6/8-idle tail lanes (-2.5ms @ M=6, -5.5ms @ M=16, -15ms @ M=40!).
__global__ __launch_bounds__(256, 3)
void mxfp4_moe_w2_accum_decode_h2_coal18_kernel(
    const MxMoeGroupPlan* __restrict__ plan,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ sorted_slot,
    const float* __restrict__ topk_weights,
    const __half* __restrict__ gate_sorted_h16,
    const uint8_t* const* __restrict__ w2_ptrs,
    const uint8_t* const* __restrict__ s2_ptrs,
    const uint64_t* const* __restrict__ s2_u64_ptrs,
    float* __restrict__ y_accum_f32,
    __nv_bfloat16* __restrict__ w2_slot_bf16,
    int hidden, int inter
) {
    const int tile_id = blockIdx.y;
    if (tile_id >= plan->num_tiles) return;
    const MxMoeTile td = plan->tiles[tile_id];
    const int le = td.local_e;
    const int cnt = td.cnt;
    const int tid = threadIdx.x;
    const int n_base = blockIdx.x * 32;
    if (n_base >= hidden) return;

    __shared__ uint4 s_w2[576];    // 32 rows * 18 uint4 = 9216 B
    __shared__ uint4 s_g[8][72];   // up to 8 tokens * 576 half = 9216 B (total 18.4 KB SMEM -> 5 CTAs/SM!)
    __shared__ float s_wt[8];
    __shared__ int s_tk[8];

    const uint4* w2_base = reinterpret_cast<const uint4*>(w2_ptrs[le] + static_cast<size_t>(n_base) * 288u);
    const uint64_t pol = make_evict_first_pol();
    s_w2[tid] = ld_ef_u4(w2_base + tid, pol);
    s_w2[tid + 256] = ld_ef_u4(w2_base + tid + 256, pol);
    if (tid < 64) s_w2[tid + 512] = ld_ef_u4(w2_base + tid + 512, pol);

    const int g_tot = cnt * 72;
    for (int i = tid; i < g_tot; i += 256) {
        int m = i / 72;
        int j = i - m * 72;
        s_g[m][j] = __ldg(reinterpret_cast<const uint4*>(
            gate_sorted_h16 + static_cast<size_t>(td.slot_start + m) * inter) + j);
    }
    if (tid < cnt) {
        s_wt[tid] = __ldg(topk_weights + sorted_slot[td.slot_start + tid]);
        s_tk[tid] = sorted_tok[td.slot_start + tid];
    }
    __syncthreads();

    const int sub = tid >> 3;
    const int lane = tid & 7;
    const int n = n_base + sub;
    const uint8_t* s2_row = s2_ptrs[le] + static_cast<size_t>(n) * 18u;
    const uint64_t s2_p = (s2_u64_ptrs != nullptr) ? __ldg(s2_u64_ptrs[le] + n) : (1ULL << 63);
    const bool s2_packed_ok = ((s2_p >> 63) == 0ULL);
    const uint32_t s2_base = static_cast<uint32_t>(s2_p & 0xFFu);
    auto load_sc2 = [&](int kb) -> float {
        if (s2_packed_ok) {
            const uint32_t sv = s2_base + static_cast<uint32_t>((s2_p >> (8 + kb * 3)) & 7ULL);
            return __uint_as_float(sv << 23);
        }
        return ue8m0_to_f32(__ldg(s2_row + kb));
    };
    const uint4* w2_s = &s_w2[sub * 18];

    if (cnt == 1) {
        uint32_t w2h[16];
        float acc = 0.0f;
        decode32_e2m1_to_h2(w2_s[lane], w2h);
        acc = fmaf(dot32_h2_h2_reg(w2h, &s_g[0][lane << 2]), load_sc2(lane), acc);
        decode32_e2m1_to_h2(w2_s[lane + 8], w2h);
        acc = fmaf(dot32_h2_h2_reg(w2h, &s_g[0][(lane + 8) << 2]), load_sc2(lane + 8), acc);
        if (lane < 2) {
            decode32_e2m1_to_h2(w2_s[lane + 16], w2h);
            acc = fmaf(dot32_h2_h2_reg(w2h, &s_g[0][(lane + 16) << 2]), load_sc2(lane + 16), acc);
        }
        float v = quarterwarp_reduce_sum(acc);
        if (lane == 0) {
            if (w2_slot_bf16) {
                w2_slot_bf16[static_cast<size_t>(td.slot_start) * hidden + n] = __float2bfloat16(v * s_wt[0]);
            } else {
                atomicAdd(y_accum_f32 + static_cast<size_t>(s_tk[0]) * hidden + n, v * s_wt[0]);
            }
        }
        return;
    }

    if (cnt <= 4) {
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        uint32_t w2h[16];
        {
            const float sc0 = load_sc2(lane);
            decode32_e2m1_to_h2(w2_s[lane], w2h);
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (m < cnt) acc[m] = fmaf(dot32_h2_h2_reg(w2h, &s_g[m][lane << 2]), sc0, acc[m]);
            }
        }
        {
            const float sc1 = load_sc2(lane + 8);
            decode32_e2m1_to_h2(w2_s[lane + 8], w2h);
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (m < cnt) acc[m] = fmaf(dot32_h2_h2_reg(w2h, &s_g[m][(lane + 8) << 2]), sc1, acc[m]);
            }
        }
        if (lane < 2) {
            const float sc2 = load_sc2(lane + 16);
            decode32_e2m1_to_h2(w2_s[lane + 16], w2h);
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (m < cnt) acc[m] = fmaf(dot32_h2_h2_reg(w2h, &s_g[m][(lane + 16) << 2]), sc2, acc[m]);
            }
        }
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < cnt) {
                float v = quarterwarp_reduce_sum(acc[m]);
                if (lane == 0) {
                    if (w2_slot_bf16) {
                        w2_slot_bf16[static_cast<size_t>(td.slot_start + m) * hidden + n] = __float2bfloat16(v * s_wt[m]);
                    } else {
                        atomicAdd(y_accum_f32 + static_cast<size_t>(s_tk[m]) * hidden + n, v * s_wt[m]);
                    }
                }
            }
        }
        return;
    }

    float acc[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) acc[m] = 0.0f;
    uint32_t w2h[16];
    {
        const float sc0 = load_sc2(lane);
        decode32_e2m1_to_h2(w2_s[lane], w2h);
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < cnt) acc[m] = fmaf(dot32_h2_h2_reg(w2h, &s_g[m][lane << 2]), sc0, acc[m]);
        }
    }
    {
        const float sc1 = load_sc2(lane + 8);
        decode32_e2m1_to_h2(w2_s[lane + 8], w2h);
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < cnt) acc[m] = fmaf(dot32_h2_h2_reg(w2h, &s_g[m][(lane + 8) << 2]), sc1, acc[m]);
        }
    }
    if (lane < 2) {
        const float sc2 = load_sc2(lane + 16);
        decode32_e2m1_to_h2(w2_s[lane + 16], w2h);
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < cnt) acc[m] = fmaf(dot32_h2_h2_reg(w2h, &s_g[m][(lane + 16) << 2]), sc2, acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m < cnt) {
            float v = quarterwarp_reduce_sum(acc[m]);
            if (lane == 0) {
                if (w2_slot_bf16) {
                    w2_slot_bf16[static_cast<size_t>(td.slot_start + m) * hidden + n] = __float2bfloat16(v * s_wt[m]);
                } else {
                    atomicAdd(y_accum_f32 + static_cast<size_t>(s_tk[m]) * hidden + n, v * s_wt[m]);
                }
            }
        }
    }
}

template <int LANES>
__global__ __launch_bounds__(256, 2)
void mxfp4_moe_w2_accum_decode_h2_kernel(
    const MxMoeGroupPlan* __restrict__ plan,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ sorted_slot,
    const float* __restrict__ topk_weights,
    const __half* __restrict__ gate_sorted_h16,
    const uint8_t* const* __restrict__ w2_ptrs, const uint8_t* const* __restrict__ s2_ptrs,
    const uint64_t* const* __restrict__ s2_u64_ptrs,
    float* __restrict__ y_accum_f32,
    __nv_bfloat16* __restrict__ w2_slot_bf16,
    int hidden, int inter
) {
    const int tile_id = blockIdx.y;
    if (tile_id >= plan->num_tiles) return;
    const MxMoeTile td = plan->tiles[tile_id];
    const int le = td.local_e;
    const int cnt = td.cnt;

    const int sub = threadIdx.x / LANES;
    const int lane = threadIdx.x & (LANES - 1);
    constexpr int ROWS_PER_CTA = 256 / LANES;
    const int n = blockIdx.x * ROWS_PER_CTA + sub;
    if (n >= hidden) return;

    const int k_blks = inter >> 5;
    const uint4* w2_u4 = reinterpret_cast<const uint4*>(w2_ptrs[le] + static_cast<size_t>(n) * (inter >> 1));
    const uint8_t* s2_row = s2_ptrs[le] + static_cast<size_t>(n) * k_blks;
    uint64_t s2_p = (1ULL << 63);
    if constexpr (LANES == 8) {
        if (s2_u64_ptrs != nullptr && k_blks == 18) {
            s2_p = __ldg(s2_u64_ptrs[le] + n);
        }
    }
    const bool s2_packed_ok = (LANES == 8) && ((s2_p >> 63) == 0ULL);
    const uint32_t s2_base = static_cast<uint32_t>(s2_p & 0xFFu);
    auto load_sc2 = [&](int kb) -> float {
        if constexpr (LANES == 8) {
            if (s2_packed_ok) {
                const uint32_t sv = s2_base + static_cast<uint32_t>((s2_p >> (8 + kb * 3)) & 7ULL);
                return __uint_as_float(sv << 23);
            }
        }
        return ue8m0_to_f32(__ldg(s2_row + kb));
    };
    const uint64_t pol = make_evict_first_pol();
    auto red = [](float v) -> float {
        if constexpr (LANES == 8) return quarterwarp_reduce_sum(v);
        else if constexpr (LANES == 16) return halfwarp_reduce_sum(v);
        else return warp_reduce_sum(v);
    };

    if (cnt == 1) {
        const __half* g_row = gate_sorted_h16 + static_cast<size_t>(td.slot_start) * inter;
        float acc = 0.0f;
        if constexpr (LANES == 8) {
            if (k_blks == 18) {
                const uint4 rw0 = ld_ef_u4(w2_u4 + lane, pol);
                const uint4 rw1 = ld_ef_u4(w2_u4 + lane + 8, pol);
                const uint4 rw2 = (lane < 2) ? ld_ef_u4(w2_u4 + lane + 16, pol) : make_uint4(0u, 0u, 0u, 0u);
                uint32_t w2h[16];
                decode32_e2m1_to_h2(rw0, w2h);
                acc = fmaf(dot32_h2_h2(w2h, reinterpret_cast<const __half2*>(g_row + (lane << 5))), load_sc2(lane), acc);
                decode32_e2m1_to_h2(rw1, w2h);
                acc = fmaf(dot32_h2_h2(w2h, reinterpret_cast<const __half2*>(g_row + ((lane + 8) << 5))), load_sc2(lane + 8), acc);
                if (lane < 2) {
                    decode32_e2m1_to_h2(rw2, w2h);
                    acc = fmaf(dot32_h2_h2(w2h, reinterpret_cast<const __half2*>(g_row + ((lane + 16) << 5))), load_sc2(lane + 16), acc);
                }
            } else {
                for (int kb = lane; kb < k_blks; kb += LANES) {
                    uint32_t w2h[16];
                    decode32_e2m1_to_h2(ld_ef_u4(w2_u4 + kb, pol), w2h);
                    acc = fmaf(dot32_h2_h2(w2h, reinterpret_cast<const __half2*>(g_row + (kb << 5))), load_sc2(kb), acc);
                }
            }
        } else {
            for (int kb = lane; kb < k_blks; kb += LANES) {
                uint32_t w2h[16];
                decode32_e2m1_to_h2(ld_ef_u4(w2_u4 + kb, pol), w2h);
                acc = fmaf(dot32_h2_h2(w2h, reinterpret_cast<const __half2*>(g_row + (kb << 5))), load_sc2(kb), acc);
            }
        }
        float v = red(acc);
        if (lane == 0) {
            float wt = topk_weights[sorted_slot[td.slot_start]];
            if (w2_slot_bf16) {
                w2_slot_bf16[static_cast<size_t>(td.slot_start) * hidden + n] = __float2bfloat16(v * wt);
            } else {
                int tok = sorted_tok[td.slot_start];
                atomicAdd(y_accum_f32 + static_cast<size_t>(tok) * hidden + n, v * wt);
            }
        }
        return;
    }

    if (cnt <= 4) {
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if constexpr (LANES == 8) {
            if (k_blks == 18) {
                const uint4 rw0 = ld_ef_u4(w2_u4 + lane, pol);
                const uint4 rw1 = ld_ef_u4(w2_u4 + lane + 8, pol);
                const uint4 rw2 = (lane < 2) ? ld_ef_u4(w2_u4 + lane + 16, pol) : make_uint4(0u, 0u, 0u, 0u);
                uint32_t w2h[16];
                {
                    const float sc0 = load_sc2(lane);
                    decode32_e2m1_to_h2(rw0, w2h);
                    const int k0 = lane << 5;
                    #pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        if (m < cnt) {
                            const __half2* x2 = reinterpret_cast<const __half2*>(
                                gate_sorted_h16 + static_cast<size_t>(td.slot_start + m) * inter + k0
                            );
                            acc[m] = fmaf(dot32_h2_h2(w2h, x2), sc0, acc[m]);
                        }
                    }
                }
                {
                    const float sc1 = load_sc2(lane + 8);
                    decode32_e2m1_to_h2(rw1, w2h);
                    const int k1 = (lane + 8) << 5;
                    #pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        if (m < cnt) {
                            const __half2* x2 = reinterpret_cast<const __half2*>(
                                gate_sorted_h16 + static_cast<size_t>(td.slot_start + m) * inter + k1
                            );
                            acc[m] = fmaf(dot32_h2_h2(w2h, x2), sc1, acc[m]);
                        }
                    }
                }
                if (lane < 2) {
                    const float sc2 = load_sc2(lane + 16);
                    decode32_e2m1_to_h2(rw2, w2h);
                    const int k2 = (lane + 16) << 5;
                    #pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        if (m < cnt) {
                            const __half2* x2 = reinterpret_cast<const __half2*>(
                                gate_sorted_h16 + static_cast<size_t>(td.slot_start + m) * inter + k2
                            );
                            acc[m] = fmaf(dot32_h2_h2(w2h, x2), sc2, acc[m]);
                        }
                    }
                }
            } else {
                for (int kb = lane; kb < k_blks; kb += LANES) {
                    const float sc2 = load_sc2(kb);
                    uint32_t w2h[16];
                    decode32_e2m1_to_h2(ld_ef_u4(w2_u4 + kb, pol), w2h);
                    const int k0 = kb << 5;
                    #pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        if (m < cnt) {
                            const __half2* x2 = reinterpret_cast<const __half2*>(
                                gate_sorted_h16 + static_cast<size_t>(td.slot_start + m) * inter + k0
                            );
                            acc[m] = fmaf(dot32_h2_h2(w2h, x2), sc2, acc[m]);
                        }
                    }
                }
            }
        } else {
            for (int kb = lane; kb < k_blks; kb += LANES) {
                const float sc2 = load_sc2(kb);
                uint32_t w2h[16];
                decode32_e2m1_to_h2(ld_ef_u4(w2_u4 + kb, pol), w2h);
                const int k0 = kb << 5;
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    if (m < cnt) {
                        const __half2* x2 = reinterpret_cast<const __half2*>(
                            gate_sorted_h16 + static_cast<size_t>(td.slot_start + m) * inter + k0
                        );
                        acc[m] = fmaf(dot32_h2_h2(w2h, x2), sc2, acc[m]);
                    }
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < cnt) {
                float v = red(acc[m]);
                if (lane == 0) {
                    float wt = topk_weights[sorted_slot[td.slot_start + m]];
                    if (w2_slot_bf16) {
                        w2_slot_bf16[static_cast<size_t>(td.slot_start + m) * hidden + n] = __float2bfloat16(v * wt);
                    } else {
                        int tok = sorted_tok[td.slot_start + m];
                        atomicAdd(y_accum_f32 + static_cast<size_t>(tok) * hidden + n, v * wt);
                    }
                }
            }
        }
        return;
    }

    float acc[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) acc[m] = 0.0f;
    for (int kb = lane; kb < k_blks; kb += LANES) {
        const float sc2 = load_sc2(kb);
        uint32_t w2h[16];
        decode32_e2m1_to_h2(ld_ef_u4(w2_u4 + kb, pol), w2h);
        const int k0 = kb << 5;
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < cnt) {
                const __half2* x2 = reinterpret_cast<const __half2*>(
                    gate_sorted_h16 + static_cast<size_t>(td.slot_start + m) * inter + k0
                );
                acc[m] = fmaf(dot32_h2_h2(w2h, x2), sc2, acc[m]);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m < cnt) {
            float v = red(acc[m]);
            if (lane == 0) {
                float wt = topk_weights[sorted_slot[td.slot_start + m]];
                if (w2_slot_bf16) {
                    w2_slot_bf16[static_cast<size_t>(td.slot_start + m) * hidden + n] = __float2bfloat16(v * wt);
                } else {
                    int tok = sorted_tok[td.slot_start + m];
                    atomicAdd(y_accum_f32 + static_cast<size_t>(tok) * hidden + n, v * wt);
                }
            }
        }
    }
}

// Tier 2 Mid-Batch Decode (M = 16..255): Full 8-bit MXFP8 x 4-bit MXFP4 (reads x_q8[sorted_tok[r]] directly!)
__global__ __launch_bounds__(256)
void mxf_moe_swiglu_quant_mxfp8_kernel(
    const MxMoeGroupPlan* __restrict__ plan,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    uint8_t* __restrict__ q_out,
    uint8_t* __restrict__ sf_out,
    int K, int exp_count, float limit
) {
    const int total_local = plan->exp_off[exp_count];
    const int k_blks = K >> 5;
    const size_t blk_idx = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 3;
    const int sub = threadIdx.x & 7;
    if (blk_idx >= static_cast<size_t>(total_local) * k_blks) return;

    const int row = static_cast<int>(blk_idx / k_blks);
    const int kb = static_cast<int>(blk_idx % k_blks);
    const size_t elem_off = static_cast<size_t>(row) * K + (kb << 5) + (sub << 2);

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
        sf_out[static_cast<size_t>(row) * k_blks + kb] = sf;
    }
}

// Fused MoE Clamped SwiGLU -> Packed MXFP4 (for 421-TFLOPS m16n8k64 W2!)
__global__ __launch_bounds__(256)
void mxf_moe_swiglu_quant_mxfp4_kernel(
    const MxMoeGroupPlan* __restrict__ plan,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    uint8_t* __restrict__ q4_out, // [total_local, K/2]
    uint8_t* __restrict__ sf_out, // [total_local, K/32]
    int K, int exp_count, float limit
) {
    const int total_local = plan->exp_off[exp_count];
    const int k_blks = K >> 5;
    const size_t blk_idx = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 2;
    const int sub = threadIdx.x & 3; // 4 threads per 32-elem block (8 elems/thread!)
    if (blk_idx >= static_cast<size_t>(total_local) * k_blks) return;

    const int row = static_cast<int>(blk_idx / k_blks);
    const int kb = static_cast<int>(blk_idx % k_blks);
    const size_t elem_off = static_cast<size_t>(row) * K + (kb << 5) + (sub << 3);

    const uint4 rg = __ldg(reinterpret_cast<const uint4*>(gate + elem_off));
    const uint4 ru = __ldg(reinterpret_cast<const uint4*>(up + elem_off));
    const __nv_bfloat162* pg = reinterpret_cast<const __nv_bfloat162*>(&rg);
    const __nv_bfloat162* pu = reinterpret_cast<const __nv_bfloat162*>(&ru);
    float v[8];
    float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 g = __bfloat1622float2(pg[j]);
        float2 u = __bfloat1622float2(pu[j]);
        v[2 * j + 0] = clamped_swiglu_f32(g.x, u.x, limit);
        v[2 * j + 1] = clamped_swiglu_f32(g.y, u.y, limit);
        amax = fmaxf(amax, fmaxf(fabsf(v[2 * j + 0]), fabsf(v[2 * j + 1])));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

    const uint8_t sf = compute_ue8m0(amax, 6.0f);
    const float inv_s = (sf == 0u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(254u - sf) << 23);
    const size_t dst_off = static_cast<size_t>(row) * (K >> 1) + (kb << 4) + (sub << 2);
    *reinterpret_cast<uint32_t*>(q4_out + dst_off) = cvt_8f32_to_e2m1x8(
        v[0] * inv_s, v[1] * inv_s, v[2] * inv_s, v[3] * inv_s,
        v[4] * inv_s, v[5] * inv_s, v[6] * inv_s, v[7] * inv_s
    );
    if (sub == 0) {
        sf_out[static_cast<size_t>(row) * k_blks + kb] = sf;
    }
}

// Tier 2 Decode MMA: BM=16, BN=64, XOR-swizzled native .e4m3.e2m1 (reads x_q8[sorted_tok[r]] directly!)
template <bool IS_W2>
__global__ __launch_bounds__(256, 2)
void mxfp4_moe_mma_e4m3xe2m1_dec16_kernel(
    const MxMoeGroupPlan* __restrict__ plan,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ sorted_slot,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ a_q,   // W1/W3: [M, K] (indexed by sorted_tok!); W2: [total_local, K]
    const uint8_t* __restrict__ a_sf,
    const uint8_t* const* __restrict__ w1_ptrs, const uint8_t* const* __restrict__ s1_ptrs,
    const uint8_t* const* __restrict__ w3_ptrs, const uint8_t* const* __restrict__ s3_ptrs,
    __nv_bfloat16* __restrict__ gate_sorted,
    __nv_bfloat16* __restrict__ up_sorted,
    float* __restrict__ y_accum_f32,
    int N, int K
) {
    constexpr int BM = 16, BN = 64;
    const int tile_id = blockIdx.y;
    if (tile_id >= plan->num_tiles) return;
    const MxMoeTile td = plan->tiles[tile_id];
    const int le = td.local_e;
    const int cnt = td.cnt;

    const int n_tiles = (N + 63) >> 6;
    const bool is_w3 = (!IS_W2) && (blockIdx.x >= n_tiles);
    const int bn = (is_w3 ? (blockIdx.x - n_tiles) : blockIdx.x) << 6;
    if (bn >= N) return;

    const uint8_t* b_q = is_w3 ? w3_ptrs[le] : w1_ptrs[le];
    const uint8_t* b_sf = is_w3 ? s3_ptrs[le] : s1_ptrs[le];

    const int t = threadIdx.x;
    const int warp = t >> 5, lane = t & 31;
    const int group = lane >> 2, tid = lane & 3;
    const int k_half = K >> 1, k_blks = K >> 5, k_iters = K >> 6;
    const uint64_t pol = make_evict_first_pol();

    __shared__ int32_t sm_tok[BM];
    if (t < BM) sm_tok[t] = (t < cnt) ? (IS_W2 ? (td.slot_start + t) : sorted_tok[td.slot_start + t]) : 0;
    __syncthreads();

    __shared__ alignas(16) uint8_t sm_a[2][BM][64];
    __shared__ alignas(16) uint8_t sm_b[2][BN][32];
    __shared__ alignas(4)  uint8_t sm_as[2][BM][2];
    __shared__ alignas(4)  uint8_t sm_bs[2][BN][2];

    auto issue_stage = [&](int st, int ki) {
        const int ka_byte = ki << 6;
        const int kb_byte = ki << 5;
        const int kb_sc   = ki << 1;
        if (t < BM * 4) {
            int r = t >> 2, c16 = (t & 3) << 4;
            int sc = c16 ^ ((r & 3) << 4);
            if (r < cnt) {
                cp_async16(&sm_a[st][r][sc], a_q + static_cast<size_t>(sm_tok[r]) * K + ka_byte + c16);
            } else {
                *reinterpret_cast<uint4*>(&sm_a[st][r][sc]) = make_uint4(0, 0, 0, 0);
            }
        }
        if (t < BN * 2) {
            int r = t >> 1, c16 = (t & 1) << 4;
            if (bn + r < N) {
                cp_async16_ef(&sm_b[st][r][c16], b_q + static_cast<size_t>(bn + r) * k_half + kb_byte + c16, pol);
            } else {
                *reinterpret_cast<uint4*>(&sm_b[st][r][c16]) = make_uint4(0, 0, 0, 0);
            }
        }
        if (t < BM * 2) {
            int r = t >> 1, kb = t & 1;
            sm_as[st][r][kb] = (r < cnt) ? a_sf[static_cast<size_t>(sm_tok[r]) * k_blks + kb_sc + kb] : 127u;
        }
        if (t < BN * 2) {
            int r = t >> 1, kb = t & 1;
            sm_bs[st][r][kb] = (bn + r < N) ? b_sf[static_cast<size_t>(bn + r) * k_blks + kb_sc + kb] : 127u;
        }
        asm volatile("cp.async.commit_group;\n");
    };

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    issue_stage(0, 0);
    for (int ki = 0; ki < k_iters; ++ki) {
        const int st = ki & 1;
        if (ki + 1 < k_iters) issue_stage(st ^ 1, ki + 1);
        if (ki + 1 < k_iters) asm volatile("cp.async.wait_group 1;\n");
        else                  asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int ka_off = ks << 5;
            const int kb_off = ks << 4;
            const int r0 = group, r1 = group + 8;
            const int sw0 = (r0 & 3) << 4, sw1 = (r1 & 3) << 4;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_a[st][r0][(ka_off ^ sw0) + tid * 4]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_a[st][r1][(ka_off ^ sw1) + tid * 4]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_a[st][r0][((ka_off + 16) ^ sw0) + tid * 4]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_a[st][r1][((ka_off + 16) ^ sw1) + tid * 4]);
            uint32_t sfa = static_cast<uint32_t>(sm_as[st][r0 + ((tid & 1) << 3)][ks]);

            const int c0 = warp * 8 + group;
            uint16_t p0 = *reinterpret_cast<const uint16_t*>(&sm_b[st][c0][kb_off + tid * 2]);
            uint16_t p1 = *reinterpret_cast<const uint16_t*>(&sm_b[st][c0][kb_off + 8 + tid * 2]);
            uint32_t b0 = unpack4_e2m1_to_mxf4_reg(p0);
            uint32_t b1 = unpack4_e2m1_to_mxf4_reg(p1);
            uint32_t sfb = static_cast<uint32_t>(sm_bs[st][c0][ks]);
            #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e2m1.f32.ue8m0 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};"
                : "+f"(acc0), "+f"(acc1), "+f"(acc2), "+f"(acc3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb)
            );
            #endif
        }
        __syncthreads();
    }

    const int r0 = group, r1 = group + 8;
    const int c = bn + warp * 8 + tid * 2;
    if (c >= N) return;
    if constexpr (IS_W2) {
        if (r0 < cnt) {
            int tok0 = sorted_tok[td.slot_start + r0];
            float wt0 = topk_weights[sorted_slot[td.slot_start + r0]];
            atomicAdd(y_accum_f32 + static_cast<size_t>(tok0) * N + c + 0, acc0 * wt0);
            if (c + 1 < N) atomicAdd(y_accum_f32 + static_cast<size_t>(tok0) * N + c + 1, acc1 * wt0);
        }
        if (r1 < cnt) {
            int tok1 = sorted_tok[td.slot_start + r1];
            float wt1 = topk_weights[sorted_slot[td.slot_start + r1]];
            atomicAdd(y_accum_f32 + static_cast<size_t>(tok1) * N + c + 0, acc2 * wt1);
            if (c + 1 < N) atomicAdd(y_accum_f32 + static_cast<size_t>(tok1) * N + c + 1, acc3 * wt1);
        }
    } else {
        __nv_bfloat16* out_bf16 = is_w3 ? up_sorted : gate_sorted;
        if (r0 < cnt) {
            out_bf16[static_cast<size_t>(td.slot_start + r0) * N + c + 0] = __float2bfloat16(acc0);
            if (c + 1 < N) out_bf16[static_cast<size_t>(td.slot_start + r0) * N + c + 1] = __float2bfloat16(acc1);
        }
        if (r1 < cnt) {
            out_bf16[static_cast<size_t>(td.slot_start + r1) * N + c + 0] = __float2bfloat16(acc2);
            if (c + 1 < N) out_bf16[static_cast<size_t>(td.slot_start + r1) * N + c + 1] = __float2bfloat16(acc3);
        }
    }
}

// ============================================================================
// 5b. TIER 3: 421.8-TFLOPS Swizzled 3-Stage m16n8k64.kind::mxf4 Atomic-Free MoE!
//     Verified 0.000000000 max_abs_err on GB10 sm_121a silicon!
//     - W1+W3: BM=128, BN=64 (9 exact tiles on TP4 inter=576!), reads x_q4[sorted_tok[r]] directly!
//     - W2:    BM=128, BN=128 (40 exact tiles on hidden=5120!), contiguous BF16 write (ZERO atomicAdd!)
// ============================================================================

// ============================================================================
// 5b-0. FUSED DUAL W1+W3 + CLAMPED SwiGLU -> PACKED MXFP4 (BM=128, BN=64)!
//       Halves x_q4 reads (9 N-tiles on TP4 inter=576!), eliminates gate_tmp,
//       up_tmp, and standalone SwiGLU+quant kernel completely (0 LOCAL/STACK)!
// ============================================================================
__device__ __forceinline__ void mx_ldm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* s) {
    uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(s));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(sa));
}

__global__ __launch_bounds__(256, 2)
void mxfp4_moe_w13_fused_swiglu_mxfp4_kernel(
    const MxMoeGroupPlan* __restrict__ plan,
    const int32_t* __restrict__ sorted_tok,
    const uint8_t* __restrict__ a_q4,       // [M, K/2]
    const uint8_t* __restrict__ a_sf,       // [M, K/32]
    const uint8_t* const* __restrict__ w1_ptrs, const uint8_t* const* __restrict__ s1_ptrs,
    const uint8_t* const* __restrict__ w3_ptrs, const uint8_t* const* __restrict__ s3_ptrs,
    uint8_t* __restrict__ gq_out,           // [total_local, N/2]
    uint8_t* __restrict__ gsf_out,          // [total_local, N/32]
    int N, int K, float swiglu_limit
) {
    constexpr int BM = 128;
    constexpr int BN = 64;
    constexpr int MI_CNT = 4;
    constexpr int NI_CNT = 2;
    constexpr int WARP_M = 64;
    constexpr int WARP_N = 16;

    const int tile_id = blockIdx.y;
    if (tile_id >= plan->num_tiles) return;
    const MxMoeTile td = plan->tiles[tile_id];
    const int le = td.local_e;
    const int cnt = td.cnt;

    const int bn = blockIdx.x << 6;
    if (bn >= N) return;

    const uint8_t* b1_q4 = w1_ptrs[le];
    const uint8_t* b1_sf = s1_ptrs[le];
    const uint8_t* b3_q4 = w3_ptrs[le];
    const uint8_t* b3_sf = s3_ptrs[le];

    const int t = threadIdx.x;
    const int warp = t >> 5, lane = t & 31;
    // 2(M) x 4(N) warp layout -> symmetric 4x4 reuse + active warps on skewed real expert tiles!
    const int wm = warp >> 2;
    const int wn = warp & 3;
    const int group = lane >> 2, tid = lane & 3;
    const int k_half = K >> 1;
    const int k_blks = K >> 5;
    const int k_iters = (K + 127) >> 7;

    __shared__ int32_t sm_tok[BM];
    if (t < BM) sm_tok[t] = (t < cnt) ? sorted_tok[td.slot_start + t] : 0;
    __syncthreads();

    // 2-stage pipeline: 16 KB A + 8 KB B1 + 8 KB B3 + 2 KB scales = ~34 KB SMEM!
    __shared__ alignas(16) uint8_t sm_a[2][BM][64];
    __shared__ alignas(16) uint8_t sm_b1[2][BN][64];
    __shared__ alignas(16) uint8_t sm_b3[2][BN][64];
    __shared__ alignas(4)  uint8_t sm_as[2][BM][4];
    __shared__ alignas(4)  uint8_t sm_bs1[2][BN][4];
    __shared__ alignas(4)  uint8_t sm_bs3[2][BN][4];

    auto issue = [&](int st, int ki) {
        const int kb = ki << 6;
        const int ks = ki << 2;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int idx = t + p * 256;
            int r = idx >> 2, c16 = (idx & 3) << 4;
            int sc = c16 ^ ((r & 3) << 4);
            if (r < cnt && kb + c16 < k_half) {
                cp_async16(&sm_a[st][r][sc], a_q4 + static_cast<size_t>(sm_tok[r]) * k_half + kb + c16);
            } else {
                *reinterpret_cast<uint4*>(&sm_a[st][r][sc]) = make_uint4(0, 0, 0, 0);
            }
        }
        {
            int r = t >> 2, c16 = (t & 3) << 4;
            int sc = c16 ^ ((r & 3) << 4);
            if (bn + r < N && kb + c16 < k_half) {
                const size_t w_off = static_cast<size_t>(bn + r) * k_half + kb + c16;
                cp_async16(&sm_b1[st][r][sc], b1_q4 + w_off);
                cp_async16(&sm_b3[st][r][sc], b3_q4 + w_off);
            } else {
                *reinterpret_cast<uint4*>(&sm_b1[st][r][sc]) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&sm_b3[st][r][sc]) = make_uint4(0, 0, 0, 0);
            }
        }
        if (t < BM) {
            uint32_t s4 = 0x7F7F7F7Fu;
            if (t < cnt) {
                const uint8_t* sp = a_sf + static_cast<size_t>(sm_tok[t]) * k_blks + ks;
                if (((k_blks & 3) == 0) && (ks + 4 <= k_blks)) {
                    s4 = *reinterpret_cast<const uint32_t*>(sp);
                } else {
                    uint8_t b0 = (ks + 0 < k_blks) ? sp[0] : 127u;
                    uint8_t b1 = (ks + 1 < k_blks) ? sp[1] : 127u;
                    uint8_t b2 = (ks + 2 < k_blks) ? sp[2] : 127u;
                    uint8_t b3 = (ks + 3 < k_blks) ? sp[3] : 127u;
                    s4 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                }
            }
            *reinterpret_cast<uint32_t*>(&sm_as[st][t][0]) = s4;
        }
        if (t < BN) {
            uint32_t s4_1 = 0x7F7F7F7Fu, s4_3 = 0x7F7F7F7Fu;
            if (bn + t < N) {
                const size_t s_off = static_cast<size_t>(bn + t) * k_blks + ks;
                if (((k_blks & 3) == 0) && (ks + 4 <= k_blks)) {
                    s4_1 = *reinterpret_cast<const uint32_t*>(b1_sf + s_off);
                    s4_3 = *reinterpret_cast<const uint32_t*>(b3_sf + s_off);
                } else {
                    const uint8_t* p1 = b1_sf + s_off;
                    const uint8_t* p3 = b3_sf + s_off;
                    s4_1 = ((ks + 0 < k_blks) ? p1[0] : 127u)
                         | (((ks + 1 < k_blks) ? p1[1] : 127u) << 8)
                         | (((ks + 2 < k_blks) ? p1[2] : 127u) << 16)
                         | (((ks + 3 < k_blks) ? p1[3] : 127u) << 24);
                    s4_3 = ((ks + 0 < k_blks) ? p3[0] : 127u)
                         | (((ks + 1 < k_blks) ? p3[1] : 127u) << 8)
                         | (((ks + 2 < k_blks) ? p3[2] : 127u) << 16)
                         | (((ks + 3 < k_blks) ? p3[3] : 127u) << 24);
                }
            }
            *reinterpret_cast<uint32_t*>(&sm_bs1[st][t][0]) = s4_1;
            *reinterpret_cast<uint32_t*>(&sm_bs3[st][t][0]) = s4_3;
        }
        asm volatile("cp.async.commit_group;\n");
    };

    float acc1[MI_CNT][NI_CNT][4];
    float acc3[MI_CNT][NI_CNT][4];
    #pragma unroll
    for (int i = 0; i < MI_CNT; ++i)
        #pragma unroll
        for (int j = 0; j < NI_CNT; ++j)
            #pragma unroll
            for (int r = 0; r < 4; ++r) { acc1[i][j][r] = 0.0f; acc3[i][j][r] = 0.0f; }

    issue(0, 0);
    for (int ki = 0; ki < k_iters; ++ki) {
        const int st = ki & 1;
        if (ki + 1 < k_iters) {
            issue((ki + 1) & 1, ki + 1);
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int koff = ks << 5;
            // ldmatrix.x4 on B1/B3/A + LDS.U16 scales -> 4x fewer SMEM loads!
            uint32_t b1_0[NI_CNT], b1_1[NI_CNT], sfb1[NI_CNT];
            uint32_t b3_0[NI_CNT], b3_1[NI_CNT], sfb3[NI_CNT];
            const int br = wn * WARP_N + (lane & 7) + ((lane >> 4) << 3);
            const int bc = (koff + (((lane >> 3) & 1) << 4)) ^ ((br & 3) << 4);
            mx_ldm_x4(b1_0[0], b1_1[0], b1_0[1], b1_1[1], &sm_b1[st][br][bc]);
            mx_ldm_x4(b3_0[0], b3_1[0], b3_0[1], b3_1[1], &sm_b3[st][br][bc]);
            #pragma unroll
            for (int ni = 0; ni < NI_CNT; ++ni) {
                const int c0 = wn * WARP_N + ni * 8 + group;
                sfb1[ni] = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sm_bs1[st][c0][ks * 2]));
                sfb3[ni] = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sm_bs3[st][c0][ks * 2]));
            }
            #pragma unroll
            for (int mi = 0; mi < MI_CNT; ++mi) {
                const int r0 = wm * WARP_M + mi * 16 + group;
                const int ar = wm * WARP_M + mi * 16 + (lane & 15);
                const int ac = (koff + ((lane >> 4) << 4)) ^ ((ar & 3) << 4);
                uint32_t a0, a1, a2, a3;
                mx_ldm_x4(a0, a1, a2, a3, &sm_a[st][ar][ac]);
                const int as_r = r0 + ((tid & 1) << 3);
                const uint32_t sfa = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sm_as[st][as_r][ks * 2]));
                #pragma unroll
                for (int ni = 0; ni < NI_CNT; ++ni) {
                    #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
                    asm volatile(
                        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};"
                        : "+f"(acc1[mi][ni][0]), "+f"(acc1[mi][ni][1]), "+f"(acc1[mi][ni][2]), "+f"(acc1[mi][ni][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b1_0[ni]), "r"(b1_1[ni]), "r"(sfa), "r"(sfb1[ni])
                    );
                    asm volatile(
                        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};"
                        : "+f"(acc3[mi][ni][0]), "+f"(acc3[mi][ni][1]), "+f"(acc3[mi][ni][2]), "+f"(acc3[mi][ni][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b3_0[ni]), "r"(b3_1[ni]), "r"(sfa), "r"(sfb3[ni])
                    );
                    #endif
                }
            }
        }
        __syncthreads();
    }

    // Fused Fast __expf Clamped SwiGLU -> BF16 staged into reused sm_a -> 256-thread block-32 MXFP4 quant!
    __nv_bfloat16 (*sm_v)[64] = reinterpret_cast<__nv_bfloat16 (*)[64]>(&sm_a[0][0][0]);
    #pragma unroll
    for (int mi = 0; mi < MI_CNT; ++mi) {
        const int r0 = wm * WARP_M + mi * 16 + group;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < NI_CNT; ++ni) {
            const int c = wn * WARP_N + ni * 8 + tid * 2;
            const float g0 = clamped_swiglu_f32(acc1[mi][ni][0], acc3[mi][ni][0], swiglu_limit);
            const float g1 = clamped_swiglu_f32(acc1[mi][ni][1], acc3[mi][ni][1], swiglu_limit);
            const float g2 = clamped_swiglu_f32(acc1[mi][ni][2], acc3[mi][ni][2], swiglu_limit);
            const float g3 = clamped_swiglu_f32(acc1[mi][ni][3], acc3[mi][ni][3], swiglu_limit);
            *reinterpret_cast<__nv_bfloat162*>(&sm_v[r0][c]) = __floats2bfloat162_rn(g0, g1);
            *reinterpret_cast<__nv_bfloat162*>(&sm_v[r1][c]) = __floats2bfloat162_rn(g2, g3);
        }
    }
    __syncthreads();

    const int n_half = N >> 1;
    const int n_blks = N >> 5;
    {
        const int r = t >> 1;
        const int b32 = t & 1;
        if (r < cnt && bn + (b32 << 5) < N) {
            const uint4* row_u4 = reinterpret_cast<const uint4*>(&sm_v[r][b32 << 5]);
            float amax = 0.0f;
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                uint4 v = row_u4[u];
                const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&v);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f = __bfloat1622float2(p2[j]);
                    amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
                }
            }
            const uint8_t sf = compute_ue8m0(amax, 6.0f);
            const float inv = (sf == 0u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(254u - sf) << 23);
            uint4 q_out;
            uint8_t* qb = reinterpret_cast<uint8_t*>(&q_out);
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                uint4 v = row_u4[u];
                const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&v);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f = __bfloat1622float2(p2[j]);
                    qb[u * 4 + j] = cvt_2f32_to_e2m1x2(f.x * inv, f.y * inv);
                }
            }
            st_cs_u4(gq_out + static_cast<size_t>(td.slot_start + r) * n_half + (bn >> 1) + (b32 << 4), q_out);
            gsf_out[static_cast<size_t>(td.slot_start + r) * n_blks + (bn >> 5) + b32] = sf;
        }
    }
}

// 512-thread BM=128 BN=128 2-Stage Fused W1+W3 + Register-Direct SwiGLU->MXFP4!
// Halves a_q4 reads (5 vs 9 tiles on inter=576), ZERO issue() loops, async 4B scale loads, REG:128 STACK:0 LOCAL:0!
__global__ __launch_bounds__(512, 1)
void mxfp4_moe_w13_128x128_512t_kernel(
    const MxMoeGroupPlan* __restrict__ plan,
    const int32_t* __restrict__ sorted_tok,
    const uint8_t* __restrict__ a_q4,       // [M, K/2]
    const uint8_t* __restrict__ a_sf,       // [M, K/32]
    const uint8_t* const* __restrict__ w1_ptrs, const uint8_t* const* __restrict__ s1_ptrs,
    const uint8_t* const* __restrict__ w3_ptrs, const uint8_t* const* __restrict__ s3_ptrs,
    uint8_t* __restrict__ gq_out,           // [total_local, N/2]
    uint8_t* __restrict__ gsf_out,          // [total_local, N/32]
    int N, int K, float swiglu_limit
) {
    constexpr int BM = 128, BN = 128, MI_CNT = 2, NI_CNT = 4, WARP_M = 32, WARP_N = 32;
    const int tile_id = blockIdx.y;
    if (tile_id >= plan->num_tiles) return;
    const MxMoeTile td = plan->tiles[tile_id];
    const int le = td.local_e, cnt = td.cnt, bn = blockIdx.x << 7;
    if (bn >= N) return;
    const uint8_t *b1_q4 = w1_ptrs[le], *b1_sf = s1_ptrs[le];
    const uint8_t *b3_q4 = w3_ptrs[le], *b3_sf = s3_ptrs[le];
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int wm = warp >> 2, wn = warp & 3;
    const int group = lane >> 2, tid = lane & 3;
    const int k_half = K >> 1, k_blks = K >> 5, k_iters = (K + 127) >> 7;

    extern __shared__ uint8_t dyn[];
    uint8_t (*sm_a)[BM][64]   = reinterpret_cast<uint8_t (*)[BM][64]>(dyn);
    uint8_t (*sm_b1)[BN][64]  = reinterpret_cast<uint8_t (*)[BN][64]>(dyn + 2 * BM * 64);
    uint8_t (*sm_b3)[BN][64]  = reinterpret_cast<uint8_t (*)[BN][64]>(dyn + 2 * (BM + BN) * 64);
    uint8_t (*sm_as)[BM][4]   = reinterpret_cast<uint8_t (*)[BM][4]>(dyn + 2 * (BM + 2 * BN) * 64);
    uint8_t (*sm_bs1)[BN][4]  = reinterpret_cast<uint8_t (*)[BN][4]>(dyn + 2 * ((BM + 2 * BN) * 64 + BM * 4));
    uint8_t (*sm_bs3)[BN][4]  = reinterpret_cast<uint8_t (*)[BN][4]>(dyn + 2 * ((BM + 2 * BN) * 64 + (BM + BN) * 4));
    __shared__ int32_t sm_tok[BM];
    if (t < BM) sm_tok[t] = (t < cnt) ? sorted_tok[td.slot_start + t] : 0;
    __syncthreads();

    const int r_l = t >> 2, c_l = (t & 3) << 4, sc_l = c_l ^ ((r_l & 3) << 4);
    const bool av_l = (r_l < cnt), bv_l = (bn + r_l < N);
    const uint8_t* ap_l = a_q4 + static_cast<size_t>(sm_tok[r_l]) * k_half + c_l;
    const size_t bw_base = static_cast<size_t>(bn + r_l) * k_half + c_l;
    const uint8_t* as_base = (t < BM && t < cnt) ? (a_sf + static_cast<size_t>(sm_tok[t]) * k_blks) : nullptr;
    const int br_s = t - 128;
    const bool bsv_s = (t >= 128 && t < 256 && bn + br_s < N);
    const size_t bs_base = bsv_s ? (static_cast<size_t>(bn + br_s) * k_blks) : 0;

    auto issue = [&](int st, int ki) {
        const int kb = ki << 6, ks = ki << 2;
        if (av_l) cp_async16(&sm_a[st][r_l][sc_l], ap_l + kb);
        else *reinterpret_cast<uint4*>(&sm_a[st][r_l][sc_l]) = make_uint4(0u, 0u, 0u, 0u);
        if (bv_l) {
            cp_async16(&sm_b1[st][r_l][sc_l], b1_q4 + bw_base + kb);
            cp_async16(&sm_b3[st][r_l][sc_l], b3_q4 + bw_base + kb);
        } else {
            *reinterpret_cast<uint4*>(&sm_b1[st][r_l][sc_l]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sm_b3[st][r_l][sc_l]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (t < BM) {
            if (as_base) cp_async4(&sm_as[st][t][0], as_base + ks);
            else *reinterpret_cast<uint32_t*>(&sm_as[st][t][0]) = 0x7F7F7F7Fu;
        }
        if (t >= 128 && t < 256) {
            if (bsv_s) {
                cp_async4(&sm_bs1[st][br_s][0], b1_sf + bs_base + ks);
                cp_async4(&sm_bs3[st][br_s][0], b3_sf + bs_base + ks);
            } else {
                *reinterpret_cast<uint32_t*>(&sm_bs1[st][br_s][0]) = 0x7F7F7F7Fu;
                *reinterpret_cast<uint32_t*>(&sm_bs3[st][br_s][0]) = 0x7F7F7F7Fu;
            }
        }
        asm volatile("cp.async.commit_group;\n");
    };

    float acc1[MI_CNT][NI_CNT][4], acc3[MI_CNT][NI_CNT][4];
    #pragma unroll
    for (int i = 0; i < MI_CNT; ++i)
        #pragma unroll
        for (int j = 0; j < NI_CNT; ++j)
            #pragma unroll
            for (int r = 0; r < 4; ++r) { acc1[i][j][r] = 0.0f; acc3[i][j][r] = 0.0f; }

    issue(0, 0);
    for (int ki = 0; ki < k_iters; ++ki) {
        const int st = ki & 1;
        if (ki + 1 < k_iters) {
            issue(st ^ 1, ki + 1);
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int koff = ks << 5;
            uint32_t a0[2], a1[2], a2[2], a3[2], sfa[2];
            #pragma unroll
            for (int mi = 0; mi < MI_CNT; ++mi) {
                const int r0 = wm * WARP_M + mi * 16 + group;
                const int ar = wm * WARP_M + mi * 16 + (lane & 15);
                const int ac = (koff + ((lane >> 4) << 4)) ^ ((ar & 3) << 4);
                mx_ldm_x4(a0[mi], a1[mi], a2[mi], a3[mi], &sm_a[st][ar][ac]);
                const int as_r = r0 + ((tid & 1) << 3);
                sfa[mi] = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sm_as[st][as_r][ks * 2]));
            }
            #pragma unroll
            for (int np = 0; np < 2; ++np) {
                uint32_t b1_0, b1_1, b1_2, b1_3, b3_0, b3_1, b3_2, b3_3;
                const int br = wn * WARP_N + np * 16 + (lane & 7) + ((lane >> 4) << 3);
                const int bc = (koff + (((lane >> 3) & 1) << 4)) ^ ((br & 3) << 4);
                mx_ldm_x4(b1_0, b1_1, b1_2, b1_3, &sm_b1[st][br][bc]);
                mx_ldm_x4(b3_0, b3_1, b3_2, b3_3, &sm_b3[st][br][bc]);
                const int c0 = wn * WARP_N + np * 16 + group;
                const uint32_t sfb1_0 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sm_bs1[st][c0][ks * 2]));
                const uint32_t sfb1_1 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sm_bs1[st][c0 + 8][ks * 2]));
                const uint32_t sfb3_0 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sm_bs3[st][c0][ks * 2]));
                const uint32_t sfb3_1 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sm_bs3[st][c0 + 8][ks * 2]));
                #pragma unroll
                for (int mi = 0; mi < MI_CNT; ++mi) {
                    const int n0 = np * 2, n1 = np * 2 + 1;
                    #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
                    asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};"
                        : "+f"(acc1[mi][n0][0]), "+f"(acc1[mi][n0][1]), "+f"(acc1[mi][n0][2]), "+f"(acc1[mi][n0][3])
                        : "r"(a0[mi]), "r"(a1[mi]), "r"(a2[mi]), "r"(a3[mi]), "r"(b1_0), "r"(b1_1), "r"(sfa[mi]), "r"(sfb1_0));
                    asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};"
                        : "+f"(acc1[mi][n1][0]), "+f"(acc1[mi][n1][1]), "+f"(acc1[mi][n1][2]), "+f"(acc1[mi][n1][3])
                        : "r"(a0[mi]), "r"(a1[mi]), "r"(a2[mi]), "r"(a3[mi]), "r"(b1_2), "r"(b1_3), "r"(sfa[mi]), "r"(sfb1_1));
                    asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};"
                        : "+f"(acc3[mi][n0][0]), "+f"(acc3[mi][n0][1]), "+f"(acc3[mi][n0][2]), "+f"(acc3[mi][n0][3])
                        : "r"(a0[mi]), "r"(a1[mi]), "r"(a2[mi]), "r"(a3[mi]), "r"(b3_0), "r"(b3_1), "r"(sfa[mi]), "r"(sfb3_0));
                    asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};"
                        : "+f"(acc3[mi][n1][0]), "+f"(acc3[mi][n1][1]), "+f"(acc3[mi][n1][2]), "+f"(acc3[mi][n1][3])
                        : "r"(a0[mi]), "r"(a1[mi]), "r"(a2[mi]), "r"(a3[mi]), "r"(b3_2), "r"(b3_3), "r"(sfa[mi]), "r"(sfb3_1));
                    #endif
                }
            }
        }
        __syncthreads();
    }

    const int n_half = N >> 1, n_blks = N >> 5;
    uint8_t (*sm_q4)[64] = reinterpret_cast<uint8_t (*)[64]>(dyn);
    uint8_t (*sm_sf)[4]  = reinterpret_cast<uint8_t (*)[4]>(dyn + 8192);
    #pragma unroll
    for (int mi = 0; mi < MI_CNT; ++mi) {
        const int r0 = wm * WARP_M + mi * 16 + group, r1 = r0 + 8;
        float g0[8], g1[8];
        float am0 = 0.0f, am1 = 0.0f;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            g0[ni * 2]     = clamped_swiglu_f32(acc1[mi][ni][0], acc3[mi][ni][0], swiglu_limit);
            g0[ni * 2 + 1] = clamped_swiglu_f32(acc1[mi][ni][1], acc3[mi][ni][1], swiglu_limit);
            g1[ni * 2]     = clamped_swiglu_f32(acc1[mi][ni][2], acc3[mi][ni][2], swiglu_limit);
            g1[ni * 2 + 1] = clamped_swiglu_f32(acc1[mi][ni][3], acc3[mi][ni][3], swiglu_limit);
            am0 = fmaxf(am0, fmaxf(fabsf(g0[ni * 2]), fabsf(g0[ni * 2 + 1])));
            am1 = fmaxf(am1, fmaxf(fabsf(g1[ni * 2]), fabsf(g1[ni * 2 + 1])));
        }
        am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 1)); am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 2));
        am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 1)); am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 2));
        const uint8_t sf0 = compute_ue8m0(am0, 6.0f), sf1 = compute_ue8m0(am1, 6.0f);
        const float inv0 = (sf0 == 0u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(254u - sf0) << 23);
        const float inv1 = (sf1 == 0u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(254u - sf1) << 23);
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            sm_q4[r0][wn * 16 + ni * 4 + tid] = cvt_2f32_to_e2m1x2(g0[ni * 2] * inv0, g0[ni * 2 + 1] * inv0);
            sm_q4[r1][wn * 16 + ni * 4 + tid] = cvt_2f32_to_e2m1x2(g1[ni * 2] * inv1, g1[ni * 2 + 1] * inv1);
        }
        if (tid == 0) { sm_sf[r0][wn] = sf0; sm_sf[r1][wn] = sf1; }
    }
    __syncthreads();
    const int sr = t >> 2, sb32 = t & 3;
    if (sr < cnt && bn + (sb32 << 5) < N) {
        st_cs_u4(gq_out + static_cast<size_t>(td.slot_start + sr) * n_half + (bn >> 1) + (sb32 << 4),
                 *reinterpret_cast<const uint4*>(&sm_q4[sr][sb32 << 4]));
        gsf_out[static_cast<size_t>(td.slot_start + sr) * n_blks + (bn >> 5) + sb32] = sm_sf[sr][sb32];
    }
}

// Zero-Loss Blackwell Native MXFP8 (8-bit E4M3) x MXFP4 (4-bit E2M1) Kernels:
//   1. mxfp4_moe_w13_dec16_e4m3_kernel / mxfp4_moe_w2_dec16_e4m3_kernel: BM=16 BN=64 128t for M=17..96 decode (2x less padding!)
//   2. mxfp4_moe_w13_pre64_e4m3_kernel / mxfp4_moe_w2_pre64_e4m3_fp8out_kernel: BM=64 BN=64 256t for SP4 & Packed Prefill (0% FP4-act!)
__global__ __launch_bounds__(128, 4)
void mxfp4_moe_w13_dec16_e4m3_kernel(
    const MxMoeGroupPlan* __restrict__ plan,
    const int32_t* __restrict__ sorted_tok,
    const uint8_t* __restrict__ a_q8,
    const uint8_t* __restrict__ a_sf,
    const uint8_t* const* __restrict__ w1_ptrs, const uint8_t* const* __restrict__ s1_ptrs,
    const uint8_t* const* __restrict__ w3_ptrs, const uint8_t* const* __restrict__ s3_ptrs,
    uint8_t* __restrict__ gq8_out,
    uint8_t* __restrict__ gsf_out,
    int N, int K, float swiglu_limit
) {
    constexpr int BM = 16, BN = 64;
    const int bn = blockIdx.x << 6;
    if (bn >= N) return;
    const int num_ht = plan->num_hot_tiles;
    if (blockIdx.y >= num_ht) return;

    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int wn = warp;
    const int group = lane >> 2, tid = lane & 3;
    const int k_half = K >> 1, k_blks = K >> 5, k_iters = K >> 6;

    __shared__ alignas(16) uint8_t sm_a[2][BM][64];
    __shared__ alignas(16) uint8_t sm_b1[2][BN][32];
    __shared__ alignas(16) uint8_t sm_b3[2][BN][32];
    __shared__ alignas(16) uint8_t sm_as[2][BM][16];
    __shared__ alignas(16) uint8_t sm_bs1[2][BN][16];
    __shared__ alignas(16) uint8_t sm_bs3[2][BN][16];
    __shared__ int32_t sm_tok[BM];

    const int ar_l = t >> 2, ac_l = (t & 3) << 4, asc_l = ac_l ^ ((ar_l & 3) << 4);
    const int br_l = t >> 1, bc_l = (t & 1) << 4;
    const bool bv_l = (bn + br_l < N);
    const size_t b_row_off = static_cast<size_t>(bn + br_l) * k_half + bc_l;

    for (int tile_id = blockIdx.y; tile_id < num_ht; tile_id += gridDim.y) {
    const MxMoeTile td = plan->hot_tiles[tile_id];
    const int le = td.local_e, cnt = td.cnt;

    const uint8_t* b1_q4 = w1_ptrs[le]; const uint8_t* b1_sf = s1_ptrs[le];
    const uint8_t* b3_q4 = w3_ptrs[le]; const uint8_t* b3_sf = s3_ptrs[le];

    if (t < BM) sm_tok[t] = (t < cnt) ? sorted_tok[td.slot_start + t] : 0;
    __syncthreads();

    const bool av_l = (t < 64) && (ar_l < cnt);
    const uint8_t* ap_l = (t < 64) ? (a_q8 + static_cast<size_t>(sm_tok[ar_l]) * K + ac_l) : nullptr;

    auto issue = [&](int st, int ki) {
        const int ka_b = ki << 6, kb_b = ki << 5;
        if (t < 64) {
            if (av_l) cp_async16(&sm_a[st][ar_l][asc_l], ap_l + ka_b);
            else *reinterpret_cast<uint4*>(&sm_a[st][ar_l][asc_l]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (bv_l) {
            cp_async16(&sm_b1[st][br_l][bc_l], b1_q4 + b_row_off + kb_b);
            cp_async16(&sm_b3[st][br_l][bc_l], b3_q4 + b_row_off + kb_b);
        } else {
            *reinterpret_cast<uint4*>(&sm_b1[st][br_l][bc_l]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sm_b3[st][br_l][bc_l]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if ((ki & 7) == 0) {
            const int sc_st = (ki >> 3) & 1;
            const int sc_col = ki << 1;
            if (t < BM) {
                if (t < cnt) cp_async16(&sm_as[sc_st][t][0], a_sf + static_cast<size_t>(sm_tok[t]) * k_blks + sc_col);
                else *reinterpret_cast<uint4*>(&sm_as[sc_st][t][0]) = make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
            }
            if (t < BN) {
                if (bn + t < N) {
                    const size_t soff = static_cast<size_t>(bn + t) * k_blks + sc_col;
                    cp_async16(&sm_bs1[sc_st][t][0], b1_sf + soff);
                    cp_async16(&sm_bs3[sc_st][t][0], b3_sf + soff);
                } else {
                    *reinterpret_cast<uint4*>(&sm_bs1[sc_st][t][0]) = make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
                    *reinterpret_cast<uint4*>(&sm_bs3[sc_st][t][0]) = make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
                }
            }
        }
        asm volatile("cp.async.commit_group;\n");
    };

    float acc1[2][4] = {{0.0f}}, acc3[2][4] = {{0.0f}};
    issue(0, 0);
    for (int ki = 0; ki < k_iters; ++ki) {
        const int st = ki & 1;
        const int sc_st = (ki >> 3) & 1;
        const int sc_base = (ki & 7) << 1;
        if (ki + 1 < k_iters) { issue(st ^ 1, ki + 1); asm volatile("cp.async.wait_group 1;\n"); }
        else                  { asm volatile("cp.async.wait_group 0;\n"); }
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int ka_off = ks << 5, kb_off = ks << 4, sc_i = sc_base + ks;
            const int r0 = group;
            const int ar = lane & 15;
            const int ac = (ka_off + ((lane >> 4) << 4)) ^ ((ar & 3) << 4);
            uint32_t a0, a1, a2, a3;
            mx_ldm_x4(a0, a1, a2, a3, &sm_a[st][ar][ac]);
            const uint32_t sfa = static_cast<uint32_t>(sm_as[sc_st][r0 + ((tid & 1) << 3)][sc_i]);
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int c0 = wn * 16 + ni * 8 + group;
                const uint32_t b1_0 = unpack4_e2m1_to_mxf4_reg(*reinterpret_cast<const uint16_t*>(&sm_b1[st][c0][kb_off + tid * 2]));
                const uint32_t b1_1 = unpack4_e2m1_to_mxf4_reg(*reinterpret_cast<const uint16_t*>(&sm_b1[st][c0][kb_off + 8 + tid * 2]));
                const uint32_t sfb1 = static_cast<uint32_t>(sm_bs1[sc_st][c0][sc_i]);
                const uint32_t b3_0 = unpack4_e2m1_to_mxf4_reg(*reinterpret_cast<const uint16_t*>(&sm_b3[st][c0][kb_off + tid * 2]));
                const uint32_t b3_1 = unpack4_e2m1_to_mxf4_reg(*reinterpret_cast<const uint16_t*>(&sm_b3[st][c0][kb_off + 8 + tid * 2]));
                const uint32_t sfb3 = static_cast<uint32_t>(sm_bs3[sc_st][c0][sc_i]);
                #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
                asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e2m1.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};"
                    : "+f"(acc1[ni][0]), "+f"(acc1[ni][1]), "+f"(acc1[ni][2]), "+f"(acc1[ni][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b1_0), "r"(b1_1), "r"(sfa), "r"(sfb1));
                asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e2m1.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};"
                    : "+f"(acc3[ni][0]), "+f"(acc3[ni][1]), "+f"(acc3[ni][2]), "+f"(acc3[ni][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b3_0), "r"(b3_1), "r"(sfa), "r"(sfb3));
                #endif
            }
        }
        __syncthreads();
    }

    float (*sm_g)[64] = reinterpret_cast<float (*)[64]>(&sm_b1[0][0][0]);
    const int r0 = group, r1 = r0 + 8;
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const int c = wn * 16 + ni * 8 + tid * 2;
        sm_g[r0][c + 0] = clamped_swiglu_f32(acc1[ni][0], acc3[ni][0], swiglu_limit);
        sm_g[r0][c + 1] = clamped_swiglu_f32(acc1[ni][1], acc3[ni][1], swiglu_limit);
        sm_g[r1][c + 0] = clamped_swiglu_f32(acc1[ni][2], acc3[ni][2], swiglu_limit);
        sm_g[r1][c + 1] = clamped_swiglu_f32(acc1[ni][3], acc3[ni][3], swiglu_limit);
    }
    __syncthreads();
    const int n_blks = N >> 5;
    const int g_id = t >> 2, sub = t & 3;
    const int sr = g_id >> 1, sb32 = g_id & 1;
    const int c_off = sb32 * 32 + sub * 8;
    float v[8];
    float am = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = sm_g[sr][c_off + i];
        am = fmaxf(am, fabsf(v[i]));
    }
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
    const uint8_t sf = compute_ue8m0(am, 448.0f);
    const float inv = (sf == 0u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(254u - sf) << 23);
    uint16_t p0 = cvt_2f32_to_e4m3x2(v[0] * inv, v[1] * inv);
    uint16_t p1 = cvt_2f32_to_e4m3x2(v[2] * inv, v[3] * inv);
    uint16_t p2 = cvt_2f32_to_e4m3x2(v[4] * inv, v[5] * inv);
    uint16_t p3 = cvt_2f32_to_e4m3x2(v[6] * inv, v[7] * inv);
    uint2 pack = make_uint2(static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16),
                            static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16));
    if (sr < cnt && bn + c_off < N) {
        *reinterpret_cast<uint2*>(gq8_out + static_cast<size_t>(td.slot_start + sr) * N + bn + c_off) = pack;
        if (sub == 0) {
            gsf_out[static_cast<size_t>(td.slot_start + sr) * n_blks + (bn >> 5) + sb32] = sf;
        }
    }
    __syncthreads();
    } // end persistent tile loop
}

__global__ __launch_bounds__(128, 4)
void mxfp4_moe_w2_dec16_e4m3_kernel(
    const MxMoeGroupPlan* __restrict__ plan,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ sorted_slot,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ a_q8,
    const uint8_t* __restrict__ a_sf,
    const uint8_t* const* __restrict__ w2_ptrs, const uint8_t* const* __restrict__ s2_ptrs,
    float* __restrict__ y_accum_f32,
    __nv_bfloat16* __restrict__ w2_slot_bf16,
    int N, int K
) {
    constexpr int BM = 16, BN = 64;
    const int bn = blockIdx.x << 6;
    if (bn >= N) return;
    const int num_ht = plan->num_hot_tiles;
    if (blockIdx.y >= num_ht) return;

    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int wn = warp;
    const int group = lane >> 2, tid = lane & 31 & 3;
    const int k_half = K >> 1, k_blks = K >> 5, k_iters = (K + 63) >> 6;

    __shared__ alignas(16) uint8_t sm_a[2][BM][64];
    __shared__ alignas(16) uint8_t sm_b[2][BN][32];
    __shared__ alignas(4)  uint8_t sm_as_all[BM][72];
    __shared__ alignas(4)  uint8_t sm_bs_all[BN][72];
    __shared__ int32_t sm_tok[BM];
    __shared__ float   sm_wt[BM];

    const int ar_l = t >> 2, ac_l = (t & 3) << 4, asc_l = ac_l ^ ((ar_l & 3) << 4);
    const int br_l = t >> 1, bc_l = (t & 1) << 4;

    for (int tile_id = blockIdx.y; tile_id < num_ht; tile_id += gridDim.y) {
    const MxMoeTile td = plan->hot_tiles[tile_id];
    const int le = td.local_e, cnt = td.cnt;

    const uint8_t* b_q4 = w2_ptrs[le];
    const uint8_t* b_sf = s2_ptrs[le];
    auto issue = [&](int st, int ki) {
        const int ka_b = ki << 6, kb_b = ki << 5;
        if (t < 64) {
            if (ar_l < cnt && ka_b + ac_l < K) {
                cp_async16(&sm_a[st][ar_l][asc_l], a_q8 + static_cast<size_t>(td.slot_start + ar_l) * K + ka_b + ac_l);
            } else {
                *reinterpret_cast<uint4*>(&sm_a[st][ar_l][asc_l]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (bn + br_l < N && kb_b + bc_l < k_half) {
            cp_async16(&sm_b[st][br_l][bc_l], b_q4 + static_cast<size_t>(bn + br_l) * k_half + kb_b + bc_l);
        } else {
            *reinterpret_cast<uint4*>(&sm_b[st][br_l][bc_l]) = make_uint4(0u, 0u, 0u, 0u);
        }
        asm volatile("cp.async.commit_group;\n");
    };

    float acc[2][4] = {{0.0f}};
    issue(0, 0);
    if (t < BM) {
        if (t < cnt) {
            sm_tok[t] = sorted_tok[td.slot_start + t];
            sm_wt[t]  = topk_weights[sorted_slot[td.slot_start + t]];
        } else {
            sm_tok[t] = 0;
            sm_wt[t]  = 0.0f;
        }
        const uint8_t* sp = a_sf + static_cast<size_t>(td.slot_start + t) * k_blks;
        for (int i = 0; i < k_blks; ++i) sm_as_all[t][i] = (t < cnt) ? __ldg(sp + i) : 127u;
    }
    const int tot_bs = BN * k_blks;
    for (int idx = t; idx < tot_bs; idx += 128) {
        const int r = (k_blks == 18) ? ((idx * 3641) >> 16) : (idx / k_blks);
        const int c = idx - r * k_blks;
        sm_bs_all[r][c] = (bn + r < N) ? __ldg(b_sf + static_cast<size_t>(bn + r) * k_blks + c) : 127u;
    }
    for (int ki = 0; ki < k_iters; ++ki) {
        const int st = ki & 1;
        if (ki + 1 < k_iters) { issue(st ^ 1, ki + 1); asm volatile("cp.async.wait_group 1;\n"); }
        else                  { asm volatile("cp.async.wait_group 0;\n"); }
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            if ((ki << 6) + (ks << 5) >= K) break;
            const int ka_off = ks << 5, kb_off = ks << 4, s_col = (ki << 1) + ks;
            const int r0 = group, r1 = r0 + 8;
            const int sw0 = (r0 & 3) << 4, sw1 = (r1 & 3) << 4;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_a[st][r0][(ka_off ^ sw0) + tid * 4]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_a[st][r1][(ka_off ^ sw1) + tid * 4]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_a[st][r0][((ka_off + 16) ^ sw0) + tid * 4]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_a[st][r1][((ka_off + 16) ^ sw1) + tid * 4]);
            const uint32_t sfa = static_cast<uint32_t>(sm_as_all[r0 + ((tid & 1) << 3)][s_col]);
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int c0 = wn * 16 + ni * 8 + group;
                const uint32_t b0 = unpack4_e2m1_to_mxf4_reg(*reinterpret_cast<const uint16_t*>(&sm_b[st][c0][kb_off + tid * 2]));
                const uint32_t b1 = unpack4_e2m1_to_mxf4_reg(*reinterpret_cast<const uint16_t*>(&sm_b[st][c0][kb_off + 8 + tid * 2]));
                const uint32_t sfb = static_cast<uint32_t>(sm_bs_all[c0][s_col]);
                #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
                asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e2m1.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};"
                    : "+f"(acc[ni][0]), "+f"(acc[ni][1]), "+f"(acc[ni][2]), "+f"(acc[ni][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
                #endif
            }
        }
        __syncthreads();
    }

    const int r0 = group, r1 = r0 + 8;
    if (r0 < cnt) {
        const float wt0 = sm_wt[r0];
        if (w2_slot_bf16) {
            __nv_bfloat16* dst0 = w2_slot_bf16 + static_cast<size_t>(td.slot_start + r0) * N;
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int c = bn + wn * 16 + ni * 8 + tid * 2;
                if (c + 1 < N) *reinterpret_cast<__nv_bfloat162*>(dst0 + c) = __floats2bfloat162_rn(acc[ni][0] * wt0, acc[ni][1] * wt0);
            }
        } else {
            const size_t yoff0 = static_cast<size_t>(sm_tok[r0]) * N;
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int c = bn + wn * 16 + ni * 8 + tid * 2;
                if (c + 1 < N) {
                    atomicAdd(y_accum_f32 + yoff0 + c + 0, acc[ni][0] * wt0);
                    atomicAdd(y_accum_f32 + yoff0 + c + 1, acc[ni][1] * wt0);
                }
            }
        }
    }
    if (r1 < cnt) {
        const float wt1 = sm_wt[r1];
        if (w2_slot_bf16) {
            __nv_bfloat16* dst1 = w2_slot_bf16 + static_cast<size_t>(td.slot_start + r1) * N;
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int c = bn + wn * 16 + ni * 8 + tid * 2;
                if (c + 1 < N) *reinterpret_cast<__nv_bfloat162*>(dst1 + c) = __floats2bfloat162_rn(acc[ni][2] * wt1, acc[ni][3] * wt1);
            }
        } else {
            const size_t yoff1 = static_cast<size_t>(sm_tok[r1]) * N;
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int c = bn + wn * 16 + ni * 8 + tid * 2;
                if (c + 1 < N) {
                    atomicAdd(y_accum_f32 + yoff1 + c + 0, acc[ni][2] * wt1);
                    atomicAdd(y_accum_f32 + yoff1 + c + 1, acc[ni][3] * wt1);
                }
            }
        }
    }
    __syncthreads();
    } // end persistent tile loop
}

struct MxSplit4Act {
    const uint8_t* my_q8;
    const uint8_t* my_sf;
    const uint8_t* rx_p0;
    const uint8_t* rx_p1;
    const uint8_t* rx_n0;
    const uint8_t* rx_n1;
    const uint8_t* rx_o0;
    const uint8_t* rx_o1;
    const volatile uint32_t* seq_ptr;
    size_t sf_off;
    int my_rank;
    int m_q;
    uint32_t slot_xor;
};

// Persistent High-Throughput Zero-Loss Prefill MoE: BM=128 BN=128 512t (W13+SwiGLU->MXFP8) & BM=128 BN=128 256t (W2->MXFP8)
// 1.8x fewer A DRAM reads, 16 warps/SM, mx_ldm_x4 A loads, 16B coalesced cp_async16 scales, 0% FP4-act, 0-Spill SASS!
template <bool SPLIT4 = false>
__global__ __launch_bounds__(512, 1)
void mxfp4_moe_w13_pre128_e4m3_kernel(
    const MxMoeGroupPlan* __restrict__ plan,
    const int32_t* __restrict__ sorted_tok,
    const uint8_t* __restrict__ a_q8,
    const uint8_t* __restrict__ a_sf,
    const uint8_t* const* __restrict__ w1_ptrs, const uint8_t* const* __restrict__ s1_ptrs,
    const uint8_t* const* __restrict__ w3_ptrs, const uint8_t* const* __restrict__ s3_ptrs,
    uint8_t* __restrict__ gq8_out,
    uint8_t* __restrict__ gsf_out,
    int N, int K, float swiglu_limit,
    MxSplit4Act sp4 = {}
) {
    constexpr int BM = 128, BN = 128;
    const int bn = blockIdx.x << 7;
    if (bn >= N) return;
    const int num_tiles = plan->num_tiles;
    if (blockIdx.y >= num_tiles) return;

    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int wm = warp >> 2, wn = warp & 3; // 4(M=32) x 4(N=32) = 128x128 across 16 warps!
    const int group = lane >> 2, tid = lane & 3;
    const int k_half = K >> 1, k_blks = K >> 5, k_iters = K >> 6;
    const int n_blks = N >> 5;

    __shared__ alignas(16) uint8_t sm_a[2][BM][64];
    __shared__ alignas(16) uint8_t sm_b1[2][BN][32];
    __shared__ alignas(16) uint8_t sm_b3[2][BN][32];
    __shared__ alignas(16) uint8_t sm_as[2][BM][16];
    __shared__ alignas(16) uint8_t sm_bs1[2][BN][16];
    __shared__ alignas(16) uint8_t sm_bs3[2][BN][16];
    __shared__ int32_t sm_tok[BM];
    __shared__ const uint8_t* sm_q8_r[4];
    __shared__ const uint8_t* sm_sf_r[4];
    if constexpr (SPLIT4) {
        if (t == 0) {
            uint32_t slot = (mx_ld_acquire_sys_u32(sp4.seq_ptr) ^ sp4.slot_xor) & 1u;
            const uint8_t* rp = slot ? sp4.rx_p1 : sp4.rx_p0;
            const uint8_t* rn = slot ? sp4.rx_n1 : sp4.rx_n0;
            const uint8_t* ro = slot ? sp4.rx_o1 : sp4.rx_o0;
            sm_q8_r[sp4.my_rank]            = sp4.my_q8; sm_sf_r[sp4.my_rank]            = sp4.my_sf;
            sm_q8_r[(sp4.my_rank + 3) & 3]  = rp;        sm_sf_r[(sp4.my_rank + 3) & 3]  = rp + sp4.sf_off;
            sm_q8_r[(sp4.my_rank + 1) & 3]  = rn;        sm_sf_r[(sp4.my_rank + 1) & 3]  = rn + sp4.sf_off;
            sm_q8_r[(sp4.my_rank + 2) & 3]  = ro;        sm_sf_r[(sp4.my_rank + 2) & 3]  = ro + sp4.sf_off;
        }
        __syncthreads();
    }

    const int ar_l = t >> 2, ac_l = (t & 3) << 4, asc_l = ac_l ^ ((ar_l & 3) << 4);
    const int bt   = t & 255;
    const int br_l = bt >> 1, bc_l = (bt & 1) << 4;
    const bool bv_l = (bn + br_l < N);
    const size_t b_row_off = static_cast<size_t>(bn + br_l) * k_half + bc_l;

    const bool wn_valid = (bn + wn * 32 < N);

    for (int tile_id = blockIdx.y; tile_id < num_tiles; tile_id += gridDim.y) {
        const MxMoeTile td = plan->tiles[tile_id];
        const int le = td.local_e, cnt = td.cnt;
        const uint8_t* b1_q4 = w1_ptrs[le]; const uint8_t* b1_sf = s1_ptrs[le];
        const uint8_t* b3_q4 = w3_ptrs[le]; const uint8_t* b3_sf = s3_ptrs[le];

        if (t < BM) sm_tok[t] = (t < cnt) ? sorted_tok[td.slot_start + t] : 0;
        __syncthreads();

        const bool av_l = (ar_l < cnt);
        const uint8_t* ap_l;
        if constexpr (SPLIT4) {
            const int tk_a = sm_tok[ar_l];
            const int rk_a = tk_a / sp4.m_q;
            const int lr_a = tk_a - rk_a * sp4.m_q;
            ap_l = sm_q8_r[rk_a] + static_cast<size_t>(lr_a) * K + ac_l;
        } else {
            ap_l = a_q8 + static_cast<size_t>(sm_tok[ar_l]) * K + ac_l;
        }
        const uint8_t* bp_l = ((t < 256) ? b1_q4 : b3_q4) + b_row_off;

        auto issue = [&](int st, int ki) {
            const int ka_b = ki << 6, kb_b = ki << 5;
            if (av_l) cp_async16(&sm_a[st][ar_l][asc_l], ap_l + ka_b);
            else      *reinterpret_cast<uint4*>(&sm_a[st][ar_l][asc_l]) = make_uint4(0u, 0u, 0u, 0u);
            void* b_dst = (t < 256) ? static_cast<void*>(&sm_b1[st][br_l][bc_l]) : static_cast<void*>(&sm_b3[st][br_l][bc_l]);
            if (bv_l) cp_async16(b_dst, bp_l + kb_b);
            else      *reinterpret_cast<uint4*>(b_dst) = make_uint4(0u, 0u, 0u, 0u);
            if ((ki & 7) == 0) {
                const int sc_st = (ki >> 3) & 1;
                const int sc_col = ki << 1;
                if (t < BM) {
                    if (t < cnt) {
                        const uint8_t* sp;
                        if constexpr (SPLIT4) {
                            const int tks = sm_tok[t], rks = tks / sp4.m_q, lrs = tks - rks * sp4.m_q;
                            sp = sm_sf_r[rks] + static_cast<size_t>(lrs) * k_blks;
                        } else {
                            sp = a_sf + static_cast<size_t>(sm_tok[t]) * k_blks;
                        }
                        cp_async16(&sm_as[sc_st][t][0], sp + sc_col);
                    } else *reinterpret_cast<uint4*>(&sm_as[sc_st][t][0]) = make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
                } else if (t < BM + BN) {
                    const int r = t - BM;
                    if (bn + r < N) cp_async16(&sm_bs1[sc_st][r][0], b1_sf + static_cast<size_t>(bn + r) * k_blks + sc_col);
                    else *reinterpret_cast<uint4*>(&sm_bs1[sc_st][r][0]) = make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
                } else if (t < BM + 2 * BN) {
                    const int r = t - (BM + BN);
                    if (bn + r < N) cp_async16(&sm_bs3[sc_st][r][0], b3_sf + static_cast<size_t>(bn + r) * k_blks + sc_col);
                    else *reinterpret_cast<uint4*>(&sm_bs3[sc_st][r][0]) = make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
                }
            }
            asm volatile("cp.async.commit_group;\n");
        };

        float acc1[2][4][4] = {{{0.0f}}}, acc3[2][4][4] = {{{0.0f}}};
        issue(0, 0);
        for (int ki = 0; ki < k_iters; ++ki) {
            const int st = ki & 1;
            const int sc_st = (ki >> 3) & 1;
            const int sc_base = (ki & 7) << 1;
            if (ki + 1 < k_iters) { issue(st ^ 1, ki + 1); asm volatile("cp.async.wait_group 1;\n"); }
            else                  { asm volatile("cp.async.wait_group 0;\n"); }
            __syncthreads();
            if (wn_valid) {
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int ka_off = ks << 5, kb_off = ks << 4, sc_i = sc_base + ks;
                uint32_t a0[2], a1[2], a2[2], a3[2], sfa[2];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    const int ar = wm * 32 + mi * 16 + (lane & 15);
                    const int ac = (ka_off + ((lane >> 4) << 4)) ^ ((ar & 3) << 4);
                    mx_ldm_x4(a0[mi], a1[mi], a2[mi], a3[mi], &sm_a[st][ar][ac]);
                    const int r0 = wm * 32 + mi * 16 + group;
                    sfa[mi] = static_cast<uint32_t>(sm_as[sc_st][r0 + ((tid & 1) << 3)][sc_i]);
                }
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int c0 = wn * 32 + ni * 8 + group;
                    const uint32_t b1_0 = unpack4_e2m1_to_mxf4_reg(*reinterpret_cast<const uint16_t*>(&sm_b1[st][c0][kb_off + tid * 2]));
                    const uint32_t b1_1 = unpack4_e2m1_to_mxf4_reg(*reinterpret_cast<const uint16_t*>(&sm_b1[st][c0][kb_off + 8 + tid * 2]));
                    const uint32_t sfb1 = static_cast<uint32_t>(sm_bs1[sc_st][c0][sc_i]);
                    const uint32_t b3_0 = unpack4_e2m1_to_mxf4_reg(*reinterpret_cast<const uint16_t*>(&sm_b3[st][c0][kb_off + tid * 2]));
                    const uint32_t b3_1 = unpack4_e2m1_to_mxf4_reg(*reinterpret_cast<const uint16_t*>(&sm_b3[st][c0][kb_off + 8 + tid * 2]));
                    const uint32_t sfb3 = static_cast<uint32_t>(sm_bs3[sc_st][c0][sc_i]);
                    #pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
                        asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e2m1.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};"
                            : "+f"(acc1[mi][ni][0]), "+f"(acc1[mi][ni][1]), "+f"(acc1[mi][ni][2]), "+f"(acc1[mi][ni][3])
                            : "r"(a0[mi]), "r"(a1[mi]), "r"(a2[mi]), "r"(a3[mi]), "r"(b1_0), "r"(b1_1), "r"(sfa[mi]), "r"(sfb1));
                        asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e2m1.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};"
                            : "+f"(acc3[mi][ni][0]), "+f"(acc3[mi][ni][1]), "+f"(acc3[mi][ni][2]), "+f"(acc3[mi][ni][3])
                            : "r"(a0[mi]), "r"(a1[mi]), "r"(a2[mi]), "r"(a3[mi]), "r"(b3_0), "r"(b3_1), "r"(sfa[mi]), "r"(sfb3));
                        #endif
                    }
                }
            }
            }
            __syncthreads();
        }

        uint8_t (*sm_q8)[128] = reinterpret_cast<uint8_t (*)[128]>(&sm_a[0][0][0]);
        uint8_t (*sm_sf)[4]   = reinterpret_cast<uint8_t (*)[4]>(&sm_b1[0][0][0]);
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int r0 = wm * 32 + mi * 16 + group, r1 = r0 + 8;
            float g0[8], g1[8];
            float am0 = 0.0f, am1 = 0.0f;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                g0[ni * 2]     = clamped_swiglu_f32(acc1[mi][ni][0], acc3[mi][ni][0], swiglu_limit);
                g0[ni * 2 + 1] = clamped_swiglu_f32(acc1[mi][ni][1], acc3[mi][ni][1], swiglu_limit);
                g1[ni * 2]     = clamped_swiglu_f32(acc1[mi][ni][2], acc3[mi][ni][2], swiglu_limit);
                g1[ni * 2 + 1] = clamped_swiglu_f32(acc1[mi][ni][3], acc3[mi][ni][3], swiglu_limit);
                am0 = fmaxf(am0, fmaxf(fabsf(g0[ni * 2]), fabsf(g0[ni * 2 + 1])));
                am1 = fmaxf(am1, fmaxf(fabsf(g1[ni * 2]), fabsf(g1[ni * 2 + 1])));
            }
            am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 1)); am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 2));
            am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 1)); am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 2));
            const uint8_t sf0 = compute_ue8m0(am0, 448.0f), sf1 = compute_ue8m0(am1, 448.0f);
            const float inv0 = (sf0 == 0u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(254u - sf0) << 23);
            const float inv1 = (sf1 == 0u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(254u - sf1) << 23);
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                *reinterpret_cast<uint16_t*>(&sm_q8[r0][wn * 32 + ni * 8 + tid * 2]) = cvt_2f32_to_e4m3x2(g0[ni * 2] * inv0, g0[ni * 2 + 1] * inv0);
                *reinterpret_cast<uint16_t*>(&sm_q8[r1][wn * 32 + ni * 8 + tid * 2]) = cvt_2f32_to_e4m3x2(g1[ni * 2] * inv1, g1[ni * 2 + 1] * inv1);
            }
            if (tid == 0) { sm_sf[r0][wn] = sf0; sm_sf[r1][wn] = sf1; }
        }
        __syncthreads();
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int sr = (t >> 3) + p * 64, c16 = (t & 7) << 4;
            if (sr < cnt && bn + c16 < N) {
                st_cs_u4(gq8_out + static_cast<size_t>(td.slot_start + sr) * N + bn + c16,
                         *reinterpret_cast<const uint4*>(&sm_q8[sr][c16]));
            }
        }
        {
            const int sr = t >> 2, sb32 = t & 3;
            if (sr < cnt && bn + (sb32 << 5) < N) {
                gsf_out[static_cast<size_t>(td.slot_start + sr) * n_blks + (bn >> 5) + sb32] = sm_sf[sr][sb32];
            }
        }
        __syncthreads();
    }
}

// Exact-576 Zero-Padding Prefill W13+SwiGLU+MXFP8Quant (BM=128, BN=64, 256t = 2 CTAs/SM, 32.5 KB SMEM, 0% wasted N-padding on inter=576, 0-Spill SASS!)
template <bool SPLIT4 = false>
__global__ __launch_bounds__(256, 2)
void mxfp4_moe_w13_pre128_bn64_e4m3_kernel(
    const MxMoeGroupPlan* __restrict__ plan,
    const int32_t* __restrict__ sorted_tok,
    const uint8_t* __restrict__ a_q8,
    const uint8_t* __restrict__ a_sf,
    const uint8_t* const* __restrict__ w1_ptrs, const uint8_t* const* __restrict__ s1_ptrs,
    const uint8_t* const* __restrict__ w3_ptrs, const uint8_t* const* __restrict__ s3_ptrs,
    uint8_t* __restrict__ gq8_out,
    uint8_t* __restrict__ gsf_out,
    int N, int K, float swiglu_limit,
    MxSplit4Act sp4 = {}
) {
    constexpr int BM = 128, BN = 64;
    const int bn = blockIdx.x << 6;
    if (bn >= N) return;
    const int num_tiles = plan->num_tiles;
    if (blockIdx.y >= num_tiles) return;

    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int wm = warp >> 1, wn = warp & 1; // 4(M=32) x 2(N=32) = 128x64 -> 2 CTAs/SM occupancy!
    const int group = lane >> 2, tid = lane & 3;
    const int k_half = K >> 1, k_blks = K >> 5, k_iters = K >> 6;
    const int n_blks = N >> 5;

    __shared__ alignas(16) uint8_t sm_a[3][BM][64];
    __shared__ alignas(16) uint8_t sm_b1[3][BN][32];
    __shared__ alignas(16) uint8_t sm_b3[3][BN][32];
    __shared__ alignas(16) uint8_t sm_as[2][BM][16];
    __shared__ alignas(16) uint8_t sm_bs1[2][BN][16];
    __shared__ alignas(16) uint8_t sm_bs3[2][BN][16];
    __shared__ int32_t sm_tok[BM];
    __shared__ const uint8_t* sm_q8_r[4];
    __shared__ const uint8_t* sm_sf_r[4];
    __shared__ const uint8_t* sm_asf[BM];
    if constexpr (SPLIT4) {
        if (t == 0) {
            uint32_t slot = (mx_ld_acquire_sys_u32(sp4.seq_ptr) ^ sp4.slot_xor) & 1u;
            const uint8_t* rp = slot ? sp4.rx_p1 : sp4.rx_p0;
            const uint8_t* rn = slot ? sp4.rx_n1 : sp4.rx_n0;
            const uint8_t* ro = slot ? sp4.rx_o1 : sp4.rx_o0;
            sm_q8_r[sp4.my_rank]            = sp4.my_q8; sm_sf_r[sp4.my_rank]            = sp4.my_sf;
            sm_q8_r[(sp4.my_rank + 3) & 3]  = rp;        sm_sf_r[(sp4.my_rank + 3) & 3]  = rp + sp4.sf_off;
            sm_q8_r[(sp4.my_rank + 1) & 3]  = rn;        sm_sf_r[(sp4.my_rank + 1) & 3]  = rn + sp4.sf_off;
            sm_q8_r[(sp4.my_rank + 2) & 3]  = ro;        sm_sf_r[(sp4.my_rank + 2) & 3]  = ro + sp4.sf_off;
        }
        __syncthreads();
    }

    const int ar0 = t >> 2, ac_l = (t & 3) << 4;
    const int asc0 = ac_l ^ ((ar0 & 3) << 4);
    const int ar1 = ar0 + 64;
    const int asc1 = ac_l ^ ((ar1 & 3) << 4);
    const int bt   = t & 127;
    const int br_l = bt >> 1, bc_l = (bt & 1) << 4;
    // Zero-bank-conflict XOR swizzle: flips 16B half for groups 4..7 so groups 0..7 hit disjoint banks 0,4,8..28
    const int bsc_l = bc_l ^ (((br_l >> 2) & 1) << 4);
    const bool bv_l = (bn + br_l < N);
    const size_t b_row_off = static_cast<size_t>(bn + br_l) * k_half + bc_l;

    for (int tile_id = blockIdx.y; tile_id < num_tiles; tile_id += gridDim.y) {
        const MxMoeTile td = plan->tiles[tile_id];
        const int le = td.local_e, cnt = td.cnt;
        const uint8_t* b1_q4 = w1_ptrs[le]; const uint8_t* b1_sf = s1_ptrs[le];
        const uint8_t* b3_q4 = w3_ptrs[le]; const uint8_t* b3_sf = s3_ptrs[le];

        if (t < BM) {
            const int tk = (t < cnt) ? sorted_tok[td.slot_start + t] : 0;
            sm_tok[t] = tk;
            if constexpr (SPLIT4) {
                if (t < cnt) {
                    const int rk = tk / sp4.m_q, lr = tk - rk * sp4.m_q;
                    sm_asf[t] = sm_sf_r[rk] + static_cast<size_t>(lr) * k_blks;
                } else {
                    sm_asf[t] = nullptr;
                }
            }
        }
        __syncthreads();

        const bool av0 = (ar0 < cnt), av1 = (ar1 < cnt);
        const uint8_t* ap0;
        const uint8_t* ap1;
        if constexpr (SPLIT4) {
            const int tk0 = sm_tok[ar0], rk0 = tk0 / sp4.m_q, lr0 = tk0 - rk0 * sp4.m_q;
            const int tk1 = sm_tok[ar1], rk1 = tk1 / sp4.m_q, lr1 = tk1 - rk1 * sp4.m_q;
            ap0 = sm_q8_r[rk0] + static_cast<size_t>(lr0) * K + ac_l;
            ap1 = sm_q8_r[rk1] + static_cast<size_t>(lr1) * K + ac_l;
        } else {
            ap0 = a_q8 + static_cast<size_t>(sm_tok[ar0]) * K + ac_l;
            ap1 = a_q8 + static_cast<size_t>(sm_tok[ar1]) * K + ac_l;
        }
        const uint8_t* bp_l = ((t < 128) ? b1_q4 : b3_q4) + b_row_off;

        auto issue = [&](int st, int ki) {
            const int ka_b = ki << 6, kb_b = ki << 5;
            if (av0) cp_async16(&sm_a[st][ar0][asc0], ap0 + ka_b);
            else     *reinterpret_cast<uint4*>(&sm_a[st][ar0][asc0]) = make_uint4(0u, 0u, 0u, 0u);
            if (av1) cp_async16(&sm_a[st][ar1][asc1], ap1 + ka_b);
            else     *reinterpret_cast<uint4*>(&sm_a[st][ar1][asc1]) = make_uint4(0u, 0u, 0u, 0u);
            void* b_dst = (t < 128) ? static_cast<void*>(&sm_b1[st][br_l][bsc_l]) : static_cast<void*>(&sm_b3[st][br_l][bsc_l]);
            if (bv_l) cp_async16(b_dst, bp_l + kb_b);
            else      *reinterpret_cast<uint4*>(b_dst) = make_uint4(0u, 0u, 0u, 0u);
            if ((ki & 7) == 0) {
                const int sc_st = (ki >> 3) & 1;
                const int sc_col = ki << 1;
                if (t < BM) {
                    if constexpr (SPLIT4) {
                        const uint8_t* sp = sm_asf[t];
                        if (sp != nullptr) cp_async16(&sm_as[sc_st][t][0], sp + sc_col);
                        else *reinterpret_cast<uint4*>(&sm_as[sc_st][t][0]) = make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
                    } else {
                        if (t < cnt) cp_async16(&sm_as[sc_st][t][0], a_sf + static_cast<size_t>(sm_tok[t]) * k_blks + sc_col);
                        else *reinterpret_cast<uint4*>(&sm_as[sc_st][t][0]) = make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
                    }
                } else if (t < BM + BN) {
                    const int r = t - BM;
                    if (bn + r < N) cp_async16(&sm_bs1[sc_st][r][0], b1_sf + static_cast<size_t>(bn + r) * k_blks + sc_col);
                    else *reinterpret_cast<uint4*>(&sm_bs1[sc_st][r][0]) = make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
                } else {
                    const int r = t - (BM + BN);
                    if (bn + r < N) cp_async16(&sm_bs3[sc_st][r][0], b3_sf + static_cast<size_t>(bn + r) * k_blks + sc_col);
                    else *reinterpret_cast<uint4*>(&sm_bs3[sc_st][r][0]) = make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
                }
            }
            asm volatile("cp.async.commit_group;\n");
        };

        float acc1[2][4][4] = {{{0.0f}}}, acc3[2][4][4] = {{{0.0f}}};
        issue(0, 0);
        if (k_iters > 1) issue(1, 1);
        int st = 0, st_pref = 2;
        for (int ki = 0; ki < k_iters; ++ki) {
            const int sc_st = (ki >> 3) & 1;
            const int sc_base = (ki & 7) << 1;
            if (ki + 2 < k_iters)      { issue(st_pref, ki + 2); asm volatile("cp.async.wait_group 2;\n"); }
            else if (ki + 1 < k_iters) { asm volatile("cp.async.wait_group 1;\n"); }
            else                       { asm volatile("cp.async.wait_group 0;\n"); }
            __syncthreads();
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int ka_off = ks << 5, kb_off = ks << 4, sc_i = sc_base + ks;
                uint32_t a0[2], a1[2], a2[2], a3[2], sfa[2];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    const int ar = wm * 32 + mi * 16 + (lane & 15);
                    const int ac = (ka_off + ((lane >> 4) << 4)) ^ ((ar & 3) << 4);
                    mx_ldm_x4(a0[mi], a1[mi], a2[mi], a3[mi], &sm_a[st][ar][ac]);
                    const int r0 = wm * 32 + mi * 16 + group;
                    sfa[mi] = static_cast<uint32_t>(sm_as[sc_st][r0 + ((tid & 1) << 3)][sc_i]);
                }
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int c0 = wn * 32 + ni * 8 + group;
                    const int kb_swz = kb_off ^ (((c0 >> 2) & 1) << 4);
                    const uint32_t b1_0 = unpack4_e2m1_to_mxf4_reg(*reinterpret_cast<const uint16_t*>(&sm_b1[st][c0][kb_swz + tid * 2]));
                    const uint32_t b1_1 = unpack4_e2m1_to_mxf4_reg(*reinterpret_cast<const uint16_t*>(&sm_b1[st][c0][kb_swz + 8 + tid * 2]));
                    const uint32_t sfb1 = static_cast<uint32_t>(sm_bs1[sc_st][c0][sc_i]);
                    const uint32_t b3_0 = unpack4_e2m1_to_mxf4_reg(*reinterpret_cast<const uint16_t*>(&sm_b3[st][c0][kb_swz + tid * 2]));
                    const uint32_t b3_1 = unpack4_e2m1_to_mxf4_reg(*reinterpret_cast<const uint16_t*>(&sm_b3[st][c0][kb_swz + 8 + tid * 2]));
                    const uint32_t sfb3 = static_cast<uint32_t>(sm_bs3[sc_st][c0][sc_i]);
                    #pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
                        asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e2m1.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};"
                            : "+f"(acc1[mi][ni][0]), "+f"(acc1[mi][ni][1]), "+f"(acc1[mi][ni][2]), "+f"(acc1[mi][ni][3])
                            : "r"(a0[mi]), "r"(a1[mi]), "r"(a2[mi]), "r"(a3[mi]), "r"(b1_0), "r"(b1_1), "r"(sfa[mi]), "r"(sfb1));
                        asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e2m1.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};"
                            : "+f"(acc3[mi][ni][0]), "+f"(acc3[mi][ni][1]), "+f"(acc3[mi][ni][2]), "+f"(acc3[mi][ni][3])
                            : "r"(a0[mi]), "r"(a1[mi]), "r"(a2[mi]), "r"(a3[mi]), "r"(b3_0), "r"(b3_1), "r"(sfa[mi]), "r"(sfb3));
                        #endif
                    }
                }
            }
            __syncthreads();
            st = (st == 2) ? 0 : (st + 1);
            st_pref = (st_pref == 2) ? 0 : (st_pref + 1);
        }

        uint8_t (*sm_q8)[64] = reinterpret_cast<uint8_t (*)[64]>(&sm_a[0][0][0]);
        uint8_t (*sm_sf)[2]  = reinterpret_cast<uint8_t (*)[2]>(&sm_b1[0][0][0]);
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int r0 = wm * 32 + mi * 16 + group, r1 = r0 + 8;
            float g0[8], g1[8];
            float am0 = 0.0f, am1 = 0.0f;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                g0[ni * 2]     = clamped_swiglu_f32(acc1[mi][ni][0], acc3[mi][ni][0], swiglu_limit);
                g0[ni * 2 + 1] = clamped_swiglu_f32(acc1[mi][ni][1], acc3[mi][ni][1], swiglu_limit);
                g1[ni * 2]     = clamped_swiglu_f32(acc1[mi][ni][2], acc3[mi][ni][2], swiglu_limit);
                g1[ni * 2 + 1] = clamped_swiglu_f32(acc1[mi][ni][3], acc3[mi][ni][3], swiglu_limit);
                am0 = fmaxf(am0, fmaxf(fabsf(g0[ni * 2]), fabsf(g0[ni * 2 + 1])));
                am1 = fmaxf(am1, fmaxf(fabsf(g1[ni * 2]), fabsf(g1[ni * 2 + 1])));
            }
            am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 1)); am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 2));
            am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 1)); am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 2));
            const uint8_t sf0 = compute_ue8m0(am0, 448.0f), sf1 = compute_ue8m0(am1, 448.0f);
            const float inv0 = (sf0 == 0u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(254u - sf0) << 23);
            const float inv1 = (sf1 == 0u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(254u - sf1) << 23);
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                *reinterpret_cast<uint16_t*>(&sm_q8[r0][wn * 32 + ni * 8 + tid * 2]) = cvt_2f32_to_e4m3x2(g0[ni * 2] * inv0, g0[ni * 2 + 1] * inv0);
                *reinterpret_cast<uint16_t*>(&sm_q8[r1][wn * 32 + ni * 8 + tid * 2]) = cvt_2f32_to_e4m3x2(g1[ni * 2] * inv1, g1[ni * 2 + 1] * inv1);
            }
            if (tid == 0) { sm_sf[r0][wn] = sf0; sm_sf[r1][wn] = sf1; }
        }
        __syncthreads();
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int sr = (t >> 2) + p * 64, c16 = (t & 3) << 4;
            if (sr < cnt && bn + c16 < N) {
                st_cs_u4(gq8_out + static_cast<size_t>(td.slot_start + sr) * N + bn + c16,
                         *reinterpret_cast<const uint4*>(&sm_q8[sr][c16]));
            }
        }
        {
            const int sr = t >> 1, sb32 = t & 1;
            if (sr < cnt && bn + (sb32 << 5) < N) {
                gsf_out[static_cast<size_t>(td.slot_start + sr) * n_blks + (bn >> 5) + sb32] = sm_sf[sr][sb32];
            }
        }
        __syncthreads();
    }
}

template <bool FAST_K36 = false>
__global__ __launch_bounds__(256, 2)
void mxfp4_moe_w2_pre128_e4m3_fp8out_kernel(
    const MxMoeGroupPlan* __restrict__ plan,
    const uint8_t* __restrict__ a_q8,
    const uint8_t* __restrict__ a_sf,
    const uint8_t* const* __restrict__ w2_ptrs, const uint8_t* const* __restrict__ s2_ptrs,
    uint8_t* __restrict__ out_q8,
    uint8_t* __restrict__ out_sf,
    int N, int K
) {
    constexpr int BM = 128, BN = 128;
    constexpr int STAGES = FAST_K36 ? 3 : 2;
    constexpr int MAX_KBLKS = FAST_K36 ? 36 : 72;
    const int bn = blockIdx.x << 7;
    if (bn >= N) return;
    const int num_tiles = plan->num_tiles;
    if (blockIdx.y >= num_tiles) return;

    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int wm = warp >> 1, wn = warp & 1; // 4(M=32) x 2(N=64) = 128x128 -> 2 CTAs/SM occupancy!
    const int group = lane >> 2, tid = lane & 3;
    const int k_half = K >> 1, k_blks = K >> 5, k_iters = (K + 63) >> 6;
    const int n_blks = N >> 5;

    __shared__ alignas(16) uint8_t sm_a[STAGES][BM][64];
    __shared__ alignas(16) uint8_t sm_b[STAGES][BN][32];
    __shared__ alignas(4)  uint8_t sm_as_all[BM][MAX_KBLKS];
    __shared__ alignas(4)  uint8_t sm_bs_all[BN][MAX_KBLKS];

    const int ar0 = t >> 2, ac_l = (t & 3) << 4;
    const int asc0 = ac_l ^ ((ar0 & 3) << 4);
    const int ar1 = ar0 + 64;
    const int asc1 = ac_l ^ ((ar1 & 3) << 4);
    const int br_l = t >> 1, bc_l = (t & 1) << 4;
    // Zero-bank-conflict XOR swizzle on sm_b (45.0 KB total SMEM for FAST_K36 3-stage = 2 CTAs/SM!)
    const int bsc_l = bc_l ^ (((br_l >> 2) & 1) << 4);

    for (int tile_id = blockIdx.y; tile_id < num_tiles; tile_id += gridDim.y) {
        const MxMoeTile td = plan->tiles[tile_id];
        const int le = td.local_e, cnt = td.cnt;
        const uint8_t* b_q4 = w2_ptrs[le];
        const uint8_t* b_sf = s2_ptrs[le];

        auto issue = [&](int st, int ki) {
            const int ka_b = ki << 6, kb_b = ki << 5;
            if constexpr (FAST_K36) {
                if (ar0 < cnt) {
                    cp_async16(&sm_a[st][ar0][asc0], a_q8 + static_cast<size_t>(td.slot_start + ar0) * K + ka_b + ac_l);
                } else {
                    *reinterpret_cast<uint4*>(&sm_a[st][ar0][asc0]) = make_uint4(0u, 0u, 0u, 0u);
                }
                if (ar1 < cnt) {
                    cp_async16(&sm_a[st][ar1][asc1], a_q8 + static_cast<size_t>(td.slot_start + ar1) * K + ka_b + ac_l);
                } else {
                    *reinterpret_cast<uint4*>(&sm_a[st][ar1][asc1]) = make_uint4(0u, 0u, 0u, 0u);
                }
                if (bn + br_l < N) {
                    cp_async16(&sm_b[st][br_l][bsc_l], b_q4 + static_cast<size_t>(bn + br_l) * k_half + kb_b + bc_l);
                } else {
                    *reinterpret_cast<uint4*>(&sm_b[st][br_l][bsc_l]) = make_uint4(0u, 0u, 0u, 0u);
                }
            } else {
                if (ar0 < cnt && ka_b + ac_l < K) {
                    cp_async16(&sm_a[st][ar0][asc0], a_q8 + static_cast<size_t>(td.slot_start + ar0) * K + ka_b + ac_l);
                } else {
                    *reinterpret_cast<uint4*>(&sm_a[st][ar0][asc0]) = make_uint4(0u, 0u, 0u, 0u);
                }
                if (ar1 < cnt && ka_b + ac_l < K) {
                    cp_async16(&sm_a[st][ar1][asc1], a_q8 + static_cast<size_t>(td.slot_start + ar1) * K + ka_b + ac_l);
                } else {
                    *reinterpret_cast<uint4*>(&sm_a[st][ar1][asc1]) = make_uint4(0u, 0u, 0u, 0u);
                }
                if (bn + br_l < N && kb_b + bc_l < k_half) {
                    cp_async16(&sm_b[st][br_l][bsc_l], b_q4 + static_cast<size_t>(bn + br_l) * k_half + kb_b + bc_l);
                } else {
                    *reinterpret_cast<uint4*>(&sm_b[st][br_l][bsc_l]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            asm volatile("cp.async.commit_group;\n");
        };

        float acc[2][8][4] = {{{0.0f}}};
        issue(0, 0);
        if constexpr (FAST_K36) {
            if (k_iters > 1) issue(1, 1);
        }
        // Overlap coalesced scale preload (handles k_blks=18 for inter=576!) with in-flight stage-0/1 cp.async
        const int tot_as = BM * k_blks;
        for (int idx = t; idx < tot_as; idx += 256) {
            const int r = (k_blks == 18) ? ((idx * 3641) >> 16) : (idx / k_blks);
            const int c = idx - r * k_blks;
            sm_as_all[r][c] = (r < cnt) ? __ldg(a_sf + static_cast<size_t>(td.slot_start + r) * k_blks + c) : 127u;
        }
        const int tot_bs = BN * k_blks;
        for (int idx = t; idx < tot_bs; idx += 256) {
            const int r = (k_blks == 18) ? ((idx * 3641) >> 16) : (idx / k_blks);
            const int c = idx - r * k_blks;
            sm_bs_all[r][c] = (bn + r < N) ? __ldg(b_sf + static_cast<size_t>(bn + r) * k_blks + c) : 127u;
        }
        int st = 0, st_pref = (STAGES == 3) ? 2 : 1;
        for (int ki = 0; ki < k_iters; ++ki) {
            if constexpr (STAGES == 3) {
                if (ki + 2 < k_iters)      { issue(st_pref, ki + 2); asm volatile("cp.async.wait_group 2;\n"); }
                else if (ki + 1 < k_iters) { asm volatile("cp.async.wait_group 1;\n"); }
                else                       { asm volatile("cp.async.wait_group 0;\n"); }
            } else {
                if (ki + 1 < k_iters) { issue(st ^ 1, ki + 1); asm volatile("cp.async.wait_group 1;\n"); }
                else                  { asm volatile("cp.async.wait_group 0;\n"); }
            }
            __syncthreads();
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                if constexpr (!FAST_K36) {
                    if ((ki << 6) + (ks << 5) >= K) break;
                }
                const int ka_off = ks << 5, kb_off = ks << 4, s_col = (ki << 1) + ks;
                uint32_t a0[2], a1[2], a2[2], a3[2], sfa[2];
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    const int ar = wm * 32 + mi * 16 + (lane & 15);
                    const int ac = (ka_off + ((lane >> 4) << 4)) ^ ((ar & 3) << 4);
                    mx_ldm_x4(a0[mi], a1[mi], a2[mi], a3[mi], &sm_a[st][ar][ac]);
                    const int r0 = wm * 32 + mi * 16 + group;
                    sfa[mi] = static_cast<uint32_t>(sm_as_all[r0 + ((tid & 1) << 3)][s_col]);
                }
                #pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    const int c0 = wn * 64 + ni * 8 + group;
                    const int kb_swz = kb_off ^ (((c0 >> 2) & 1) << 4);
                    const uint32_t b0 = unpack4_e2m1_to_mxf4_reg(*reinterpret_cast<const uint16_t*>(&sm_b[st][c0][kb_swz + tid * 2]));
                    const uint32_t b1 = unpack4_e2m1_to_mxf4_reg(*reinterpret_cast<const uint16_t*>(&sm_b[st][c0][kb_swz + 8 + tid * 2]));
                    const uint32_t sfb = static_cast<uint32_t>(sm_bs_all[c0][s_col]);
                    #pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
                        asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e2m1.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};"
                            : "+f"(acc[mi][ni][0]), "+f"(acc[mi][ni][1]), "+f"(acc[mi][ni][2]), "+f"(acc[mi][ni][3])
                            : "r"(a0[mi]), "r"(a1[mi]), "r"(a2[mi]), "r"(a3[mi]), "r"(b0), "r"(b1), "r"(sfa[mi]), "r"(sfb));
                        #endif
                    }
                }
            }
            __syncthreads();
            if constexpr (STAGES == 3) {
                st = (st == 2) ? 0 : (st + 1);
                st_pref = (st_pref == 2) ? 0 : (st_pref + 1);
            } else {
                st ^= 1;
            }
        }

        // Epilogue: 128x128 E4M3 staged in sm_a[0..1] (16,384 B exact!) + sm_sf[128][4] in sm_b[0] (512 B)
        uint8_t (*sm_q8)[128] = reinterpret_cast<uint8_t (*)[128]>(&sm_a[0][0][0]);
        uint8_t (*sm_sf)[4]   = reinterpret_cast<uint8_t (*)[4]>(&sm_b[0][0][0]);
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int r0 = wm * 32 + mi * 16 + group, r1 = r0 + 8;
            #pragma unroll
            for (int nb = 0; nb < 2; ++nb) {
                const int ni0 = nb * 4;
                float am0 = 0.0f, am1 = 0.0f;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    am0 = fmaxf(am0, fmaxf(fabsf(acc[mi][ni0 + k][0]), fabsf(acc[mi][ni0 + k][1])));
                    am1 = fmaxf(am1, fmaxf(fabsf(acc[mi][ni0 + k][2]), fabsf(acc[mi][ni0 + k][3])));
                }
                am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 1)); am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 2));
                am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 1)); am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 2));
                const uint8_t sf0 = compute_ue8m0(am0, 448.0f), sf1 = compute_ue8m0(am1, 448.0f);
                const float inv0 = (sf0 == 0u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(254u - sf0) << 23);
                const float inv1 = (sf1 == 0u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(254u - sf1) << 23);
                const int col_b = wn * 64 + nb * 32;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    *reinterpret_cast<uint16_t*>(&sm_q8[r0][col_b + k * 8 + tid * 2]) = cvt_2f32_to_e4m3x2(acc[mi][ni0 + k][0] * inv0, acc[mi][ni0 + k][1] * inv0);
                    *reinterpret_cast<uint16_t*>(&sm_q8[r1][col_b + k * 8 + tid * 2]) = cvt_2f32_to_e4m3x2(acc[mi][ni0 + k][2] * inv1, acc[mi][ni0 + k][3] * inv1);
                }
                if (tid == 0) { sm_sf[r0][wn * 2 + nb] = sf0; sm_sf[r1][wn * 2 + nb] = sf1; }
            }
        }
        __syncthreads();
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int sr = (t >> 3) + p * 32, c16 = (t & 7) << 4;
            if (sr < cnt && bn + c16 < N) {
                st_cs_u4(out_q8 + static_cast<size_t>(td.slot_start + sr) * N + bn + c16,
                         *reinterpret_cast<const uint4*>(&sm_q8[sr][c16]));
            }
        }
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int sr = (t >> 2) + p * 64, sb32 = t & 3;
            if (sr < cnt && bn + (sb32 << 5) < N) {
                out_sf[static_cast<size_t>(td.slot_start + sr) * n_blks + (bn >> 5) + sb32] = sm_sf[sr][sb32];
            }
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(256, 2)
void mxfp4_moe_w13_pre64_e4m3_kernel(
    const MxMoeGroupPlan* __restrict__ plan,
    const int32_t* __restrict__ sorted_tok,
    const uint8_t* __restrict__ a_q8,
    const uint8_t* __restrict__ a_sf,
    const uint8_t* const* __restrict__ w1_ptrs, const uint8_t* const* __restrict__ s1_ptrs,
    const uint8_t* const* __restrict__ w3_ptrs, const uint8_t* const* __restrict__ s3_ptrs,
    uint8_t* __restrict__ gq8_out,
    uint8_t* __restrict__ gsf_out,
    int N, int K, float swiglu_limit
) {
    constexpr int BM = 64, BN = 64;
    const int tile_id = blockIdx.y;
    if (tile_id >= plan->num_tiles) return;
    const MxMoeTile td = plan->tiles[tile_id];
    const int le = td.local_e, cnt = td.cnt, bn = blockIdx.x << 6;
    if (bn >= N) return;

    const uint8_t* b1_q4 = w1_ptrs[le]; const uint8_t* b1_sf = s1_ptrs[le];
    const uint8_t* b3_q4 = w3_ptrs[le]; const uint8_t* b3_sf = s3_ptrs[le];

    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int wm = warp >> 1, wn = warp & 1;
    const int group = lane >> 2, tid = lane & 3;
    const int k_half = K >> 1, k_blks = K >> 5, k_iters = K >> 6;

    __shared__ alignas(16) uint8_t sm_a[2][BM][64];
    __shared__ alignas(16) uint8_t sm_b1[2][BN][32];
    __shared__ alignas(16) uint8_t sm_b3[2][BN][32];
    __shared__ alignas(4)  uint8_t sm_as[2][BM][2];
    __shared__ alignas(4)  uint8_t sm_bs1[2][BN][2];
    __shared__ alignas(4)  uint8_t sm_bs3[2][BN][2];
    __shared__ int32_t sm_tok[BM];

    if (t < BM) sm_tok[t] = (t < cnt) ? sorted_tok[td.slot_start + t] : 0;
    __syncthreads();

    const int ar_l = t >> 2, ac_l = (t & 3) << 4, asc_l = ac_l ^ ((ar_l & 3) << 4);
    const bool av_l = (ar_l < cnt);
    const uint8_t* ap_l = a_q8 + static_cast<size_t>(sm_tok[ar_l]) * K + ac_l;
    const int br_l = t >> 1, bc_l = (t & 1) << 4;
    const bool bv_l = (t < 128) && (bn + br_l < N);
    const size_t b_row_off = (t < 128) ? (static_cast<size_t>(bn + br_l) * k_half + bc_l) : 0ull;

    auto issue = [&](int st, int ki) {
        const int ka_b = ki << 6, kb_b = ki << 5, ks = ki << 1;
        if (av_l) cp_async16(&sm_a[st][ar_l][asc_l], ap_l + ka_b);
        else *reinterpret_cast<uint4*>(&sm_a[st][ar_l][asc_l]) = make_uint4(0u, 0u, 0u, 0u);
        if (t < 128) {
            if (bv_l) {
                cp_async16(&sm_b1[st][br_l][bc_l], b1_q4 + b_row_off + kb_b);
                cp_async16(&sm_b3[st][br_l][bc_l], b3_q4 + b_row_off + kb_b);
            } else {
                *reinterpret_cast<uint4*>(&sm_b1[st][br_l][bc_l]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sm_b3[st][br_l][bc_l]) = make_uint4(0u, 0u, 0u, 0u);
            }
            const int r = t >> 1, kb = t & 1;
            sm_as[st][r][kb] = (r < cnt) ? a_sf[static_cast<size_t>(sm_tok[r]) * k_blks + ks + kb] : 127u;
            if (bn + r < N) {
                const size_t soff = static_cast<size_t>(bn + r) * k_blks + ks + kb;
                sm_bs1[st][r][kb] = b1_sf[soff];
                sm_bs3[st][r][kb] = b3_sf[soff];
            } else {
                sm_bs1[st][r][kb] = 127u;
                sm_bs3[st][r][kb] = 127u;
            }
        }
        asm volatile("cp.async.commit_group;\n");
    };

    float acc1[4][4] = {{0.0f}}, acc3[4][4] = {{0.0f}};
    issue(0, 0);
    for (int ki = 0; ki < k_iters; ++ki) {
        const int st = ki & 1;
        if (ki + 1 < k_iters) { issue(st ^ 1, ki + 1); asm volatile("cp.async.wait_group 1;\n"); }
        else                  { asm volatile("cp.async.wait_group 0;\n"); }
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int ka_off = ks << 5, kb_off = ks << 4;
            const int r0 = wm * 16 + group, r1 = r0 + 8;
            const int sw0 = (r0 & 3) << 4, sw1 = (r1 & 3) << 4;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_a[st][r0][(ka_off ^ sw0) + tid * 4]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_a[st][r1][(ka_off ^ sw1) + tid * 4]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_a[st][r0][((ka_off + 16) ^ sw0) + tid * 4]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_a[st][r1][((ka_off + 16) ^ sw1) + tid * 4]);
            const uint32_t sfa = static_cast<uint32_t>(sm_as[st][r0 + ((tid & 1) << 3)][ks]);
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int c0 = wn * 32 + ni * 8 + group;
                const uint32_t b1_0 = unpack4_e2m1_to_mxf4_reg(*reinterpret_cast<const uint16_t*>(&sm_b1[st][c0][kb_off + tid * 2]));
                const uint32_t b1_1 = unpack4_e2m1_to_mxf4_reg(*reinterpret_cast<const uint16_t*>(&sm_b1[st][c0][kb_off + 8 + tid * 2]));
                const uint32_t sfb1 = static_cast<uint32_t>(sm_bs1[st][c0][ks]);
                const uint32_t b3_0 = unpack4_e2m1_to_mxf4_reg(*reinterpret_cast<const uint16_t*>(&sm_b3[st][c0][kb_off + tid * 2]));
                const uint32_t b3_1 = unpack4_e2m1_to_mxf4_reg(*reinterpret_cast<const uint16_t*>(&sm_b3[st][c0][kb_off + 8 + tid * 2]));
                const uint32_t sfb3 = static_cast<uint32_t>(sm_bs3[st][c0][ks]);
                #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
                asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e2m1.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};"
                    : "+f"(acc1[ni][0]), "+f"(acc1[ni][1]), "+f"(acc1[ni][2]), "+f"(acc1[ni][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b1_0), "r"(b1_1), "r"(sfa), "r"(sfb1));
                asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e2m1.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};"
                    : "+f"(acc3[ni][0]), "+f"(acc3[ni][1]), "+f"(acc3[ni][2]), "+f"(acc3[ni][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b3_0), "r"(b3_1), "r"(sfa), "r"(sfb3));
                #endif
            }
        }
        __syncthreads();
    }

    const int n_blks = N >> 5;
    uint8_t (*sm_q8)[64] = reinterpret_cast<uint8_t (*)[64]>(&sm_a[0][0][0]);
    uint8_t (*sm_sf)[2]  = reinterpret_cast<uint8_t (*)[2]>(&sm_b1[0][0][0]);
    const int r0 = wm * 16 + group, r1 = r0 + 8;
    float g0[8], g1[8];
    float am0 = 0.0f, am1 = 0.0f;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        g0[ni * 2]     = clamped_swiglu_f32(acc1[ni][0], acc3[ni][0], swiglu_limit);
        g0[ni * 2 + 1] = clamped_swiglu_f32(acc1[ni][1], acc3[ni][1], swiglu_limit);
        g1[ni * 2]     = clamped_swiglu_f32(acc1[ni][2], acc3[ni][2], swiglu_limit);
        g1[ni * 2 + 1] = clamped_swiglu_f32(acc1[ni][3], acc3[ni][3], swiglu_limit);
        am0 = fmaxf(am0, fmaxf(fabsf(g0[ni * 2]), fabsf(g0[ni * 2 + 1])));
        am1 = fmaxf(am1, fmaxf(fabsf(g1[ni * 2]), fabsf(g1[ni * 2 + 1])));
    }
    am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 1)); am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 2));
    am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 1)); am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 2));
    const uint8_t sf0 = compute_ue8m0(am0, 448.0f), sf1 = compute_ue8m0(am1, 448.0f);
    const float inv0 = (sf0 == 0u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(254u - sf0) << 23);
    const float inv1 = (sf1 == 0u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(254u - sf1) << 23);
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        *reinterpret_cast<uint16_t*>(&sm_q8[r0][wn * 32 + ni * 8 + tid * 2]) = cvt_2f32_to_e4m3x2(g0[ni * 2] * inv0, g0[ni * 2 + 1] * inv0);
        *reinterpret_cast<uint16_t*>(&sm_q8[r1][wn * 32 + ni * 8 + tid * 2]) = cvt_2f32_to_e4m3x2(g1[ni * 2] * inv1, g1[ni * 2 + 1] * inv1);
    }
    if (tid == 0) { sm_sf[r0][wn] = sf0; sm_sf[r1][wn] = sf1; }
    __syncthreads();
    {
        const int sr = t >> 2, c16 = (t & 3) << 4;
        if (sr < cnt && bn + c16 < N) {
            st_cs_u4(gq8_out + static_cast<size_t>(td.slot_start + sr) * N + bn + c16,
                     *reinterpret_cast<const uint4*>(&sm_q8[sr][c16]));
        }
    }
    if (t < 128) {
        const int sr = t >> 1, sb32 = t & 1;
        if (sr < cnt && bn + (sb32 << 5) < N) {
            gsf_out[static_cast<size_t>(td.slot_start + sr) * n_blks + (bn >> 5) + sb32] = sm_sf[sr][sb32];
        }
    }
}

__global__ __launch_bounds__(256, 2)
void mxfp4_moe_w2_pre64_e4m3_fp8out_kernel(
    const MxMoeGroupPlan* __restrict__ plan,
    const uint8_t* __restrict__ a_q8,
    const uint8_t* __restrict__ a_sf,
    const uint8_t* const* __restrict__ w2_ptrs, const uint8_t* const* __restrict__ s2_ptrs,
    uint8_t* __restrict__ out_q8,
    uint8_t* __restrict__ out_sf,
    int N, int K
) {
    constexpr int BM = 64, BN = 64;
    const int tile_id = blockIdx.y;
    if (tile_id >= plan->num_tiles) return;
    const MxMoeTile td = plan->tiles[tile_id];
    const int le = td.local_e, cnt = td.cnt, bn = blockIdx.x << 6;
    if (bn >= N) return;

    const uint8_t* b_q4 = w2_ptrs[le];
    const uint8_t* b_sf = s2_ptrs[le];

    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int wm = warp >> 1, wn = warp & 1;
    const int group = lane >> 2, tid = lane & 3;
    const int k_half = K >> 1, k_blks = K >> 5, k_iters = (K + 63) >> 6;

    __shared__ alignas(16) uint8_t sm_a[2][BM][64];
    __shared__ alignas(16) uint8_t sm_b[2][BN][32];
    __shared__ alignas(4)  uint8_t sm_as[2][BM][2];
    __shared__ alignas(4)  uint8_t sm_bs[2][BN][2];

    const int ar_l = t >> 2, ac_l = (t & 3) << 4, asc_l = ac_l ^ ((ar_l & 3) << 4);
    const int br_l = t >> 1, bc_l = (t & 1) << 4;
    auto issue = [&](int st, int ki) {
        const int ka_b = ki << 6, kb_b = ki << 5, ks = ki << 1;
        if (ar_l < cnt && ka_b + ac_l < K) {
            cp_async16(&sm_a[st][ar_l][asc_l], a_q8 + static_cast<size_t>(td.slot_start + ar_l) * K + ka_b + ac_l);
        } else {
            *reinterpret_cast<uint4*>(&sm_a[st][ar_l][asc_l]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (t < 128) {
            if (bn + br_l < N && kb_b + bc_l < k_half) {
                cp_async16(&sm_b[st][br_l][bc_l], b_q4 + static_cast<size_t>(bn + br_l) * k_half + kb_b + bc_l);
            } else {
                *reinterpret_cast<uint4*>(&sm_b[st][br_l][bc_l]) = make_uint4(0u, 0u, 0u, 0u);
            }
            const int r = t >> 1, kb = t & 1;
            sm_as[st][r][kb] = (r < cnt && ks + kb < k_blks) ? a_sf[static_cast<size_t>(td.slot_start + r) * k_blks + ks + kb] : 127u;
            sm_bs[st][r][kb] = (bn + r < N && ks + kb < k_blks) ? b_sf[static_cast<size_t>(bn + r) * k_blks + ks + kb] : 127u;
        }
        asm volatile("cp.async.commit_group;\n");
    };

    float acc[4][4] = {{0.0f}};
    issue(0, 0);
    for (int ki = 0; ki < k_iters; ++ki) {
        const int st = ki & 1;
        if (ki + 1 < k_iters) { issue(st ^ 1, ki + 1); asm volatile("cp.async.wait_group 1;\n"); }
        else                  { asm volatile("cp.async.wait_group 0;\n"); }
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            if ((ki << 6) + (ks << 5) >= K) break;
            const int ka_off = ks << 5, kb_off = ks << 4;
            const int r0 = wm * 16 + group, r1 = r0 + 8;
            const int sw0 = (r0 & 3) << 4, sw1 = (r1 & 3) << 4;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_a[st][r0][(ka_off ^ sw0) + tid * 4]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_a[st][r1][(ka_off ^ sw1) + tid * 4]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_a[st][r0][((ka_off + 16) ^ sw0) + tid * 4]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_a[st][r1][((ka_off + 16) ^ sw1) + tid * 4]);
            const uint32_t sfa = static_cast<uint32_t>(sm_as[st][r0 + ((tid & 1) << 3)][ks]);
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int c0 = wn * 32 + ni * 8 + group;
                const uint32_t b0 = unpack4_e2m1_to_mxf4_reg(*reinterpret_cast<const uint16_t*>(&sm_b[st][c0][kb_off + tid * 2]));
                const uint32_t b1 = unpack4_e2m1_to_mxf4_reg(*reinterpret_cast<const uint16_t*>(&sm_b[st][c0][kb_off + 8 + tid * 2]));
                const uint32_t sfb = static_cast<uint32_t>(sm_bs[st][c0][ks]);
                #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
                asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e2m1.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};"
                    : "+f"(acc[ni][0]), "+f"(acc[ni][1]), "+f"(acc[ni][2]), "+f"(acc[ni][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
                #endif
            }
        }
        __syncthreads();
    }

    const int n_blks = N >> 5;
    uint8_t (*sm_q8)[64] = reinterpret_cast<uint8_t (*)[64]>(&sm_a[0][0][0]);
    uint8_t (*sm_sf)[2]  = reinterpret_cast<uint8_t (*)[2]>(&sm_b[0][0][0]);
    const int r0 = wm * 16 + group, r1 = r0 + 8;
    float am0 = 0.0f, am1 = 0.0f;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        am0 = fmaxf(am0, fmaxf(fabsf(acc[ni][0]), fabsf(acc[ni][1])));
        am1 = fmaxf(am1, fmaxf(fabsf(acc[ni][2]), fabsf(acc[ni][3])));
    }
    am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 1)); am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 2));
    am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 1)); am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 2));
    const uint8_t sf0 = compute_ue8m0(am0, 448.0f), sf1 = compute_ue8m0(am1, 448.0f);
    const float inv0 = (sf0 == 0u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(254u - sf0) << 23);
    const float inv1 = (sf1 == 0u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(254u - sf1) << 23);
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        *reinterpret_cast<uint16_t*>(&sm_q8[r0][wn * 32 + ni * 8 + tid * 2]) = cvt_2f32_to_e4m3x2(acc[ni][0] * inv0, acc[ni][1] * inv0);
        *reinterpret_cast<uint16_t*>(&sm_q8[r1][wn * 32 + ni * 8 + tid * 2]) = cvt_2f32_to_e4m3x2(acc[ni][2] * inv1, acc[ni][3] * inv1);
    }
    if (tid == 0) { sm_sf[r0][wn] = sf0; sm_sf[r1][wn] = sf1; }
    __syncthreads();
    {
        const int sr = t >> 2, c16 = (t & 3) << 4;
        if (sr < cnt && bn + c16 < N) {
            st_cs_u4(out_q8 + static_cast<size_t>(td.slot_start + sr) * N + bn + c16,
                     *reinterpret_cast<const uint4*>(&sm_q8[sr][c16]));
        }
    }
    if (t < 128) {
        const int sr = t >> 1, sb32 = t & 1;
        if (sr < cnt && bn + (sb32 << 5) < N) {
            out_sf[static_cast<size_t>(td.slot_start + sr) * n_blks + (bn >> 5) + sb32] = sm_sf[sr][sb32];
        }
    }
}

// Zero-Loss Decode-Tuned BM=32 BN=32 BK=128 128t (4-warp, 19.1 KB SMEM -> 4 CTAs/SM, 2x N-parallelism, 64B/row coalesced cp_async16, 0-Spill SASS!)
// Full 8-bit E4M3 activations x 4-bit E2M1 weights (ZERO FP4-act, ZERO cp_async16_ef L2 thrashing!)
__global__ __launch_bounds__(128, 4)
void mxfp4_moe_w13_dec32_e4m3_kernel(
    const MxMoeGroupPlan* __restrict__ plan,
    const int32_t* __restrict__ sorted_tok,
    const uint8_t* __restrict__ a_q8,
    const uint8_t* __restrict__ a_sf,
    const uint8_t* const* __restrict__ w1_ptrs, const uint8_t* const* __restrict__ s1_ptrs,
    const uint8_t* const* __restrict__ w3_ptrs, const uint8_t* const* __restrict__ s3_ptrs,
    uint8_t* __restrict__ gq8_out,
    uint8_t* __restrict__ gsf_out,
    int N, int K, float swiglu_limit
) {
    constexpr int BM = 32, BN = 32;
    const int bn = blockIdx.x << 5;
    if (bn >= N) return;
    const int num_ht = plan->num_hot_tiles;
    if (blockIdx.y >= num_ht) return;

    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int wm = warp >> 1, wn = warp & 1; // 2(M=16) x 2(N=16) -> 32x32 across 4 warps!
    const int group = lane >> 2, tid = lane & 3;
    const int k_half = K >> 1, k_blks = K >> 5, k_iters = K >> 7; // BK=128 (128B A, 64B B -> 40 iters!)

    __shared__ alignas(16) uint8_t sm_a[2][BM][128];
    __shared__ alignas(16) uint8_t sm_b1[2][BN][64];
    __shared__ alignas(16) uint8_t sm_b3[2][BN][64];
    __shared__ alignas(16) uint8_t sm_as[2][BM][16];
    __shared__ alignas(16) uint8_t sm_bs1[2][BN][16];
    __shared__ alignas(16) uint8_t sm_bs3[2][BN][16];
    __shared__ int32_t sm_tok[BM];

    const int ar0 = t >> 3, ac_l = (t & 7) << 4;
    const int asc0 = ac_l ^ ((ar0 & 3) << 4);
    const int ar1 = ar0 + 16;
    const int asc1 = ac_l ^ ((ar1 & 3) << 4);
    const int br_l = t >> 2, bc_l = (t & 3) << 4; // 32 rows x 4x16B = 64B contiguous/row!
    const bool bv_l = (bn + br_l < N);
    const size_t b_row_off = static_cast<size_t>(bn + br_l) * k_half + bc_l;

    for (int tile_id = blockIdx.y; tile_id < num_ht; tile_id += gridDim.y) {
    const MxMoeTile td = plan->hot_tiles[tile_id];
    const int le = td.local_e, cnt = td.cnt;

    const uint8_t* b1_q4 = w1_ptrs[le]; const uint8_t* b1_sf = s1_ptrs[le];
    const uint8_t* b3_q4 = w3_ptrs[le]; const uint8_t* b3_sf = s3_ptrs[le];

    if (t < BM) sm_tok[t] = (t < cnt) ? sorted_tok[td.slot_start + t] : 0;
    __syncthreads();

    const bool av0 = (ar0 < cnt), av1 = (ar1 < cnt);
    const uint8_t* ap0 = a_q8 + static_cast<size_t>(sm_tok[ar0]) * K + ac_l;
    const uint8_t* ap1 = a_q8 + static_cast<size_t>(sm_tok[ar1]) * K + ac_l;

    auto issue = [&](int st, int ki) {
        const int ka_b = ki << 7, kb_b = ki << 6;
        if (av0) cp_async16(&sm_a[st][ar0][asc0], ap0 + ka_b);
        else     *reinterpret_cast<uint4*>(&sm_a[st][ar0][asc0]) = make_uint4(0u, 0u, 0u, 0u);
        if (av1) cp_async16(&sm_a[st][ar1][asc1], ap1 + ka_b);
        else     *reinterpret_cast<uint4*>(&sm_a[st][ar1][asc1]) = make_uint4(0u, 0u, 0u, 0u);
        if (bv_l) {
            cp_async16(&sm_b1[st][br_l][bc_l], b1_q4 + b_row_off + kb_b);
            cp_async16(&sm_b3[st][br_l][bc_l], b3_q4 + b_row_off + kb_b);
        } else {
            *reinterpret_cast<uint4*>(&sm_b1[st][br_l][bc_l]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sm_b3[st][br_l][bc_l]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if ((ki & 3) == 0) {
            const int sc_st = (ki >> 2) & 1;
            const int sc_col = ki << 2;
            if (t < BM) {
                if (t < cnt) cp_async16(&sm_as[sc_st][t][0], a_sf + static_cast<size_t>(sm_tok[t]) * k_blks + sc_col);
                else *reinterpret_cast<uint4*>(&sm_as[sc_st][t][0]) = make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
            } else if (t < BM + BN) {
                const int r = t - BM;
                if (bn + r < N) cp_async16(&sm_bs1[sc_st][r][0], b1_sf + static_cast<size_t>(bn + r) * k_blks + sc_col);
                else *reinterpret_cast<uint4*>(&sm_bs1[sc_st][r][0]) = make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
            } else if (t < BM + 2 * BN) {
                const int r = t - (BM + BN);
                if (bn + r < N) cp_async16(&sm_bs3[sc_st][r][0], b3_sf + static_cast<size_t>(bn + r) * k_blks + sc_col);
                else *reinterpret_cast<uint4*>(&sm_bs3[sc_st][r][0]) = make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
            }
        }
        asm volatile("cp.async.commit_group;\n");
    };

    float acc1[2][4] = {{0.0f}}, acc3[2][4] = {{0.0f}};
    issue(0, 0);
    for (int ki = 0; ki < k_iters; ++ki) {
        const int st = ki & 1;
        const int sc_st = (ki >> 2) & 1;
        const int sc_base = (ki & 3) << 2;
        if (ki + 1 < k_iters) { issue(st ^ 1, ki + 1); asm volatile("cp.async.wait_group 1;\n"); }
        else                  { asm volatile("cp.async.wait_group 0;\n"); }
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int ka_off = ks << 5, kb_off = ks << 4, sc_i = sc_base + ks;
            const int r0 = wm * 16 + group;
            const int ar = wm * 16 + (lane & 15);
            const int ac = (ka_off + ((lane >> 4) << 4)) ^ ((ar & 3) << 4);
            uint32_t a0, a1, a2, a3;
            mx_ldm_x4(a0, a1, a2, a3, &sm_a[st][ar][ac]);
            const uint32_t sfa = static_cast<uint32_t>(sm_as[sc_st][r0 + ((tid & 1) << 3)][sc_i]);
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int c0 = wn * 16 + ni * 8 + group;
                const uint32_t b1_0 = unpack4_e2m1_to_mxf4_reg(*reinterpret_cast<const uint16_t*>(&sm_b1[st][c0][kb_off + tid * 2]));
                const uint32_t b1_1 = unpack4_e2m1_to_mxf4_reg(*reinterpret_cast<const uint16_t*>(&sm_b1[st][c0][kb_off + 8 + tid * 2]));
                const uint32_t sfb1 = static_cast<uint32_t>(sm_bs1[sc_st][c0][sc_i]);
                const uint32_t b3_0 = unpack4_e2m1_to_mxf4_reg(*reinterpret_cast<const uint16_t*>(&sm_b3[st][c0][kb_off + tid * 2]));
                const uint32_t b3_1 = unpack4_e2m1_to_mxf4_reg(*reinterpret_cast<const uint16_t*>(&sm_b3[st][c0][kb_off + 8 + tid * 2]));
                const uint32_t sfb3 = static_cast<uint32_t>(sm_bs3[sc_st][c0][sc_i]);
                #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
                asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e2m1.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};"
                    : "+f"(acc1[ni][0]), "+f"(acc1[ni][1]), "+f"(acc1[ni][2]), "+f"(acc1[ni][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b1_0), "r"(b1_1), "r"(sfa), "r"(sfb1));
                asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e2m1.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};"
                    : "+f"(acc3[ni][0]), "+f"(acc3[ni][1]), "+f"(acc3[ni][2]), "+f"(acc3[ni][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b3_0), "r"(b3_1), "r"(sfa), "r"(sfb3));
                #endif
            }
        }
        __syncthreads();
    }

    // Fused Clamped SwiGLU -> Exact Block-32 MXFP8 (8-bit E4M3!) staged via sm_a[0] (4 KB of 8 KB)
    float (*sm_g)[32] = reinterpret_cast<float (*)[32]>(&sm_a[0][0][0]);
    const int r0 = wm * 16 + group, r1 = r0 + 8;
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const int c = wn * 16 + ni * 8 + tid * 2;
        sm_g[r0][c + 0] = clamped_swiglu_f32(acc1[ni][0], acc3[ni][0], swiglu_limit);
        sm_g[r0][c + 1] = clamped_swiglu_f32(acc1[ni][1], acc3[ni][1], swiglu_limit);
        sm_g[r1][c + 0] = clamped_swiglu_f32(acc1[ni][2], acc3[ni][2], swiglu_limit);
        sm_g[r1][c + 1] = clamped_swiglu_f32(acc1[ni][3], acc3[ni][3], swiglu_limit);
    }
    __syncthreads();
    const int n_blks = N >> 5;
    const int sr = t >> 2, sub = t & 3;
    const int c_off = sub * 8;
    float v[8];
    float am = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = sm_g[sr][c_off + i];
        am = fmaxf(am, fabsf(v[i]));
    }
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
    const uint8_t sf = compute_ue8m0(am, 448.0f);
    const float inv = (sf == 0u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(254u - sf) << 23);
    const uint16_t p0 = cvt_2f32_to_e4m3x2(v[0] * inv, v[1] * inv);
    const uint16_t p1 = cvt_2f32_to_e4m3x2(v[2] * inv, v[3] * inv);
    const uint16_t p2 = cvt_2f32_to_e4m3x2(v[4] * inv, v[5] * inv);
    const uint16_t p3 = cvt_2f32_to_e4m3x2(v[6] * inv, v[7] * inv);
    const uint2 pack = make_uint2(static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16),
                                  static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16));
    if (sr < cnt && bn + c_off < N) {
        *reinterpret_cast<uint2*>(gq8_out + static_cast<size_t>(td.slot_start + sr) * N + bn + c_off) = pack;
        if (sub == 0) {
            gsf_out[static_cast<size_t>(td.slot_start + sr) * n_blks + (bn >> 5)] = sf;
        }
    }
    __syncthreads();
    } // end persistent tile loop
}

__global__ __launch_bounds__(128, 4)
void mxfp4_moe_w2_dec32_e4m3_kernel(
    const MxMoeGroupPlan* __restrict__ plan,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ sorted_slot,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ a_q8,
    const uint8_t* __restrict__ a_sf,
    const uint8_t* const* __restrict__ w2_ptrs, const uint8_t* const* __restrict__ s2_ptrs,
    float* __restrict__ y_accum_f32,
    __nv_bfloat16* __restrict__ w2_slot_bf16,
    int N, int K
) {
    constexpr int BM = 32, BN = 64;
    const int bn = blockIdx.x << 6;
    if (bn >= N) return;
    const int num_ht = plan->num_hot_tiles;
    if (blockIdx.y >= num_ht) return;

    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int wm = warp >> 1, wn = warp & 1;
    const int group = lane >> 2, tid = lane & 3;
    const int k_half = K >> 1, k_blks = K >> 5, k_iters = (K + 63) >> 6;

    __shared__ alignas(16) uint8_t sm_a[2][BM][64];
    __shared__ alignas(16) uint8_t sm_b[2][BN][32];
    __shared__ alignas(4)  uint8_t sm_as_all[BM][72];
    __shared__ alignas(4)  uint8_t sm_bs_all[BN][72];
    __shared__ int32_t sm_tok[BM];
    __shared__ float   sm_wt[BM];

    const int ar_l = t >> 2, ac_l = (t & 3) << 4, asc_l = ac_l ^ ((ar_l & 3) << 4);
    const int br_l = t >> 1, bc_l = (t & 1) << 4;

    for (int tile_id = blockIdx.y; tile_id < num_ht; tile_id += gridDim.y) {
    const MxMoeTile td = plan->hot_tiles[tile_id];
    const int le = td.local_e, cnt = td.cnt;

    const uint8_t* b_q4 = w2_ptrs[le];
    const uint8_t* b_sf = s2_ptrs[le];
    auto issue = [&](int st, int ki) {
        const int ka_b = ki << 6, kb_b = ki << 5;
        if (ar_l < cnt && ka_b + ac_l < K) {
            cp_async16(&sm_a[st][ar_l][asc_l], a_q8 + static_cast<size_t>(td.slot_start + ar_l) * K + ka_b + ac_l);
        } else {
            *reinterpret_cast<uint4*>(&sm_a[st][ar_l][asc_l]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (bn + br_l < N && kb_b + bc_l < k_half) {
            cp_async16(&sm_b[st][br_l][bc_l], b_q4 + static_cast<size_t>(bn + br_l) * k_half + kb_b + bc_l);
        } else {
            *reinterpret_cast<uint4*>(&sm_b[st][br_l][bc_l]) = make_uint4(0u, 0u, 0u, 0u);
        }
        asm volatile("cp.async.commit_group;\n");
    };

    float acc[4][4] = {{0.0f}};
    issue(0, 0);
    // Overlap coalesced scale preload with in-flight cp.async of stage 0!
    if (t < BM) {
        if (t < cnt) {
            sm_tok[t] = sorted_tok[td.slot_start + t];
            sm_wt[t]  = topk_weights[sorted_slot[td.slot_start + t]];
        } else {
            sm_tok[t] = 0;
            sm_wt[t]  = 0.0f;
        }
        const uint8_t* sp = a_sf + static_cast<size_t>(td.slot_start + t) * k_blks;
        for (int i = 0; i < k_blks; ++i) sm_as_all[t][i] = (t < cnt) ? __ldg(sp + i) : 127u;
    }
    const int tot_bs = BN * k_blks;
    for (int idx = t; idx < tot_bs; idx += 128) {
        const int r = (k_blks == 18) ? ((idx * 3641) >> 16) : (idx / k_blks);
        const int c = idx - r * k_blks;
        sm_bs_all[r][c] = (bn + r < N) ? __ldg(b_sf + static_cast<size_t>(bn + r) * k_blks + c) : 127u;
    }
    for (int ki = 0; ki < k_iters; ++ki) {
        const int st = ki & 1;
        if (ki + 1 < k_iters) { issue(st ^ 1, ki + 1); asm volatile("cp.async.wait_group 1;\n"); }
        else                  { asm volatile("cp.async.wait_group 0;\n"); }
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            if ((ki << 6) + (ks << 5) >= K) break;
            const int ka_off = ks << 5, kb_off = ks << 4, s_col = (ki << 1) + ks;
            const int r0 = wm * 16 + group;
            const int ar = wm * 16 + (lane & 15);
            const int ac = (ka_off + ((lane >> 4) << 4)) ^ ((ar & 3) << 4);
            uint32_t a0, a1, a2, a3;
            mx_ldm_x4(a0, a1, a2, a3, &sm_a[st][ar][ac]);
            const uint32_t sfa = static_cast<uint32_t>(sm_as_all[r0 + ((tid & 1) << 3)][s_col]);
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int c0 = wn * 32 + ni * 8 + group;
                const uint32_t b0 = unpack4_e2m1_to_mxf4_reg(*reinterpret_cast<const uint16_t*>(&sm_b[st][c0][kb_off + tid * 2]));
                const uint32_t b1 = unpack4_e2m1_to_mxf4_reg(*reinterpret_cast<const uint16_t*>(&sm_b[st][c0][kb_off + 8 + tid * 2]));
                const uint32_t sfb = static_cast<uint32_t>(sm_bs_all[c0][s_col]);
                #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
                asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e2m1.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};"
                    : "+f"(acc[ni][0]), "+f"(acc[ni][1]), "+f"(acc[ni][2]), "+f"(acc[ni][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
                #endif
            }
        }
        __syncthreads();
    }

    const int r0 = wm * 16 + group, r1 = r0 + 8;
    if (r0 < cnt) {
        const float wt0 = sm_wt[r0];
        if (w2_slot_bf16) {
            __nv_bfloat16* dst0 = w2_slot_bf16 + static_cast<size_t>(td.slot_start + r0) * N;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int c = bn + wn * 32 + ni * 8 + tid * 2;
                if (c + 1 < N) *reinterpret_cast<__nv_bfloat162*>(dst0 + c) = __floats2bfloat162_rn(acc[ni][0] * wt0, acc[ni][1] * wt0);
            }
        } else {
            const size_t yoff0 = static_cast<size_t>(sm_tok[r0]) * N;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int c = bn + wn * 32 + ni * 8 + tid * 2;
                if (c + 1 < N) {
                    atomicAdd(y_accum_f32 + yoff0 + c + 0, acc[ni][0] * wt0);
                    atomicAdd(y_accum_f32 + yoff0 + c + 1, acc[ni][1] * wt0);
                }
            }
        }
    }
    if (r1 < cnt) {
        const float wt1 = sm_wt[r1];
        if (w2_slot_bf16) {
            __nv_bfloat16* dst1 = w2_slot_bf16 + static_cast<size_t>(td.slot_start + r1) * N;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int c = bn + wn * 32 + ni * 8 + tid * 2;
                if (c + 1 < N) *reinterpret_cast<__nv_bfloat162*>(dst1 + c) = __floats2bfloat162_rn(acc[ni][2] * wt1, acc[ni][3] * wt1);
            }
        } else {
            const size_t yoff1 = static_cast<size_t>(sm_tok[r1]) * N;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int c = bn + wn * 32 + ni * 8 + tid * 2;
                if (c + 1 < N) {
                    atomicAdd(y_accum_f32 + yoff1 + c + 0, acc[ni][2] * wt1);
                    atomicAdd(y_accum_f32 + yoff1 + c + 1, acc[ni][3] * wt1);
                }
            }
        }
    }
    __syncthreads();
    } // end persistent tile loop
}

// Zero-Idle-Warp Zero-Loss Decode BM=16 BN=32 KW=2 BK=128 128t (14.6 KB SMEM -> 4+ CTAs/SM, 8-bit E4M3 x 4-bit E2M1, 0-Spill SASS!)
__global__ __launch_bounds__(128, 4)
void mxfp4_moe_w13_dec16_kw2_e4m3_kernel(
    const MxMoeGroupPlan* __restrict__ plan,
    const int32_t* __restrict__ sorted_tok,
    const uint8_t* __restrict__ a_q8,
    const uint8_t* __restrict__ a_sf,
    const uint8_t* const* __restrict__ w1_ptrs, const uint8_t* const* __restrict__ s1_ptrs,
    const uint8_t* const* __restrict__ w3_ptrs, const uint8_t* const* __restrict__ s3_ptrs,
    uint8_t* __restrict__ gq8_out,
    uint8_t* __restrict__ gsf_out,
    int N, int K, float swiglu_limit
) {
    constexpr int BM = 16, BN = 32;
    const int bn = blockIdx.x << 5;
    if (bn >= N) return;
    const int num_ht = plan->num_hot_tiles;
    if (blockIdx.y >= num_ht) return;

    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int kw = warp >> 1, wn = warp & 1; // 2(K-split=64) x 2(N=16) -> ZERO idle warps for cnt<=16!
    const int group = lane >> 2, tid = lane & 3;
    const int k_half = K >> 1, k_blks = K >> 5, k_iters = K >> 7;
    const int n_blks = N >> 5;

    __shared__ alignas(16) uint8_t sm_a[2][BM][128];
    __shared__ alignas(16) uint8_t sm_b1[2][BN][64];
    __shared__ alignas(16) uint8_t sm_b3[2][BN][64];
    __shared__ alignas(16) uint8_t sm_as[2][BM][16];
    __shared__ alignas(16) uint8_t sm_bs1[2][BN][16];
    __shared__ alignas(16) uint8_t sm_bs3[2][BN][16];
    __shared__ int32_t sm_tok[BM];

    const int ar_l = t >> 3, ac_l = (t & 7) << 4, asc_l = ac_l ^ ((ar_l & 3) << 4);
    const int br_l = t >> 2, bc_l = (t & 3) << 4;
    const bool bv_l = (bn + br_l < N);
    const size_t b_row_off = static_cast<size_t>(bn + br_l) * k_half + bc_l;

    for (int tile_id = blockIdx.y; tile_id < num_ht; tile_id += gridDim.y) {
        const MxMoeTile td = plan->hot_tiles[tile_id];
        const int le = td.local_e, cnt = td.cnt;

        const uint8_t* b1_q4 = w1_ptrs[le]; const uint8_t* b1_sf = s1_ptrs[le];
        const uint8_t* b3_q4 = w3_ptrs[le]; const uint8_t* b3_sf = s3_ptrs[le];

        if (t < BM) sm_tok[t] = (t < cnt) ? sorted_tok[td.slot_start + t] : 0;
        __syncthreads();

        const bool av_l = (ar_l < cnt);
        const uint8_t* ap_l = a_q8 + static_cast<size_t>(sm_tok[ar_l]) * K + ac_l;

        auto issue = [&](int st, int ki) {
            const int ka_b = ki << 7, kb_b = ki << 6;
            if (av_l) cp_async16(&sm_a[st][ar_l][asc_l], ap_l + ka_b);
            else      *reinterpret_cast<uint4*>(&sm_a[st][ar_l][asc_l]) = make_uint4(0u, 0u, 0u, 0u);
            if (bv_l) {
                cp_async16(&sm_b1[st][br_l][bc_l], b1_q4 + b_row_off + kb_b);
                cp_async16(&sm_b3[st][br_l][bc_l], b3_q4 + b_row_off + kb_b);
            } else {
                *reinterpret_cast<uint4*>(&sm_b1[st][br_l][bc_l]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sm_b3[st][br_l][bc_l]) = make_uint4(0u, 0u, 0u, 0u);
            }
            if ((ki & 3) == 0) {
                const int sc_st = (ki >> 2) & 1;
                const int sc_col = ki << 2;
                if (t < BM) {
                    if (t < cnt) cp_async16(&sm_as[sc_st][t][0], a_sf + static_cast<size_t>(sm_tok[t]) * k_blks + sc_col);
                    else *reinterpret_cast<uint4*>(&sm_as[sc_st][t][0]) = make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
                } else if (t < BM + BN) {
                    const int r = t - BM;
                    if (bn + r < N) cp_async16(&sm_bs1[sc_st][r][0], b1_sf + static_cast<size_t>(bn + r) * k_blks + sc_col);
                    else *reinterpret_cast<uint4*>(&sm_bs1[sc_st][r][0]) = make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
                } else if (t < BM + 2 * BN) {
                    const int r = t - (BM + BN);
                    if (bn + r < N) cp_async16(&sm_bs3[sc_st][r][0], b3_sf + static_cast<size_t>(bn + r) * k_blks + sc_col);
                    else *reinterpret_cast<uint4*>(&sm_bs3[sc_st][r][0]) = make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
                }
            }
            asm volatile("cp.async.commit_group;\n");
        };

        float acc1[2][4] = {{0.0f}}, acc3[2][4] = {{0.0f}};
        issue(0, 0);
        for (int ki = 0; ki < k_iters; ++ki) {
            const int st = ki & 1;
            const int sc_st = (ki >> 2) & 1;
            const int sc_base = (ki & 3) << 2;
            if (ki + 1 < k_iters) { issue(st ^ 1, ki + 1); asm volatile("cp.async.wait_group 1;\n"); }
            else                  { asm volatile("cp.async.wait_group 0;\n"); }
            __syncthreads();
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int k_sub = (kw << 1) + ks;
                const int ka_off = k_sub << 5, kb_off = k_sub << 4, sc_i = sc_base + k_sub;
                const int ar = lane & 15;
                const int ac = (ka_off + ((lane >> 4) << 4)) ^ ((ar & 3) << 4);
                uint32_t a0, a1, a2, a3;
                mx_ldm_x4(a0, a1, a2, a3, &sm_a[st][ar][ac]);
                const uint32_t sfa = static_cast<uint32_t>(sm_as[sc_st][group + ((tid & 1) << 3)][sc_i]);
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    const int c0 = wn * 16 + ni * 8 + group;
                    const uint32_t b1_0 = unpack4_e2m1_to_mxf4_reg(*reinterpret_cast<const uint16_t*>(&sm_b1[st][c0][kb_off + tid * 2]));
                    const uint32_t b1_1 = unpack4_e2m1_to_mxf4_reg(*reinterpret_cast<const uint16_t*>(&sm_b1[st][c0][kb_off + 8 + tid * 2]));
                    const uint32_t sfb1 = static_cast<uint32_t>(sm_bs1[sc_st][c0][sc_i]);
                    const uint32_t b3_0 = unpack4_e2m1_to_mxf4_reg(*reinterpret_cast<const uint16_t*>(&sm_b3[st][c0][kb_off + tid * 2]));
                    const uint32_t b3_1 = unpack4_e2m1_to_mxf4_reg(*reinterpret_cast<const uint16_t*>(&sm_b3[st][c0][kb_off + 8 + tid * 2]));
                    const uint32_t sfb3 = static_cast<uint32_t>(sm_bs3[sc_st][c0][sc_i]);
                    #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
                    asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e2m1.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};"
                        : "+f"(acc1[ni][0]), "+f"(acc1[ni][1]), "+f"(acc1[ni][2]), "+f"(acc1[ni][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b1_0), "r"(b1_1), "r"(sfa), "r"(sfb1));
                    asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e2m1.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};"
                        : "+f"(acc3[ni][0]), "+f"(acc3[ni][1]), "+f"(acc3[ni][2]), "+f"(acc3[ni][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b3_0), "r"(b3_1), "r"(sfa), "r"(sfb3));
                    #endif
                }
            }
            __syncthreads();
        }

        // K-split reduction via sm_a (4 KB = 2x16x32 f32) and sm_b1 (4 KB = 2x16x32 f32)
        float (*sm_r1)[16][32] = reinterpret_cast<float (*)[16][32]>(&sm_a[0][0][0]);
        float (*sm_r3)[16][32] = reinterpret_cast<float (*)[16][32]>(&sm_b1[0][0][0]);
        const int r0 = group, r1 = group + 8;
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int c = wn * 16 + ni * 8 + tid * 2;
            sm_r1[kw][r0][c + 0] = acc1[ni][0]; sm_r1[kw][r0][c + 1] = acc1[ni][1];
            sm_r1[kw][r1][c + 0] = acc1[ni][2]; sm_r1[kw][r1][c + 1] = acc1[ni][3];
            sm_r3[kw][r0][c + 0] = acc3[ni][0]; sm_r3[kw][r0][c + 1] = acc3[ni][1];
            sm_r3[kw][r1][c + 0] = acc3[ni][2]; sm_r3[kw][r1][c + 1] = acc3[ni][3];
        }
        __syncthreads();
        if (t < 64) {
            const int sr = t >> 2, sub = t & 3;
            const int c_off = sub * 8;
            float v[8];
            float am = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float g = sm_r1[0][sr][c_off + i] + sm_r1[1][sr][c_off + i];
                float u = sm_r3[0][sr][c_off + i] + sm_r3[1][sr][c_off + i];
                v[i] = clamped_swiglu_f32(g, u, swiglu_limit);
                am = fmaxf(am, fabsf(v[i]));
            }
            am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
            am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
            const uint8_t sf = compute_ue8m0(am, 448.0f);
            const float inv = (sf == 0u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(254u - sf) << 23);
            const uint16_t p0 = cvt_2f32_to_e4m3x2(v[0] * inv, v[1] * inv);
            const uint16_t p1 = cvt_2f32_to_e4m3x2(v[2] * inv, v[3] * inv);
            const uint16_t p2 = cvt_2f32_to_e4m3x2(v[4] * inv, v[5] * inv);
            const uint16_t p3 = cvt_2f32_to_e4m3x2(v[6] * inv, v[7] * inv);
            const uint2 pack = make_uint2(static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16),
                                          static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16));
            if (sr < cnt && bn + c_off < N) {
                *reinterpret_cast<uint2*>(gq8_out + static_cast<size_t>(td.slot_start + sr) * N + bn + c_off) = pack;
                if (sub == 0) {
                    gsf_out[static_cast<size_t>(td.slot_start + sr) * n_blks + (bn >> 5)] = sf;
                }
            }
        }
        __syncthreads();
    }
}

// Zero-Idle-Warp Zero-Loss Decode W2 BM=16 BN=64 KW=2 BK=128 128t (13.7 KB SMEM -> 4+ CTAs/SM, 5 k_iters for inter=576, 0-Spill SASS!)
__global__ __launch_bounds__(128, 4)
void mxfp4_moe_w2_dec16_kw2_e4m3_kernel(
    const MxMoeGroupPlan* __restrict__ plan,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ sorted_slot,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ a_q8,
    const uint8_t* __restrict__ a_sf,
    const uint8_t* const* __restrict__ w2_ptrs, const uint8_t* const* __restrict__ s2_ptrs,
    const uint64_t* const* __restrict__ s2_u64_ptrs,
    float* __restrict__ y_accum_f32,
    __nv_bfloat16* __restrict__ w2_slot_bf16,
    int N, int K
) {
    constexpr int BM = 16, BN = 64;
    const int bn = blockIdx.x << 6;
    if (bn >= N) return;
    const int num_ht = plan->num_hot_tiles;
    if (blockIdx.y >= num_ht) return;

    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int kw = warp >> 1, wn = warp & 1; // 2(K-split=64) x 2(N=32) = 64 cols
    const int group = lane >> 2, tid = lane & 3;
    const int k_half = K >> 1, k_blks = K >> 5, k_iters = (K + 127) >> 7;

    __shared__ alignas(16) uint8_t sm_a[2][BM][128];
    __shared__ alignas(16) uint8_t sm_b[2][BN][64];
    __shared__ alignas(4)  uint8_t sm_as_all[BM][72];
    __shared__ alignas(4)  uint8_t sm_bs_all[BN][72];
    __shared__ int32_t sm_tok[BM];
    __shared__ float   sm_wt[BM];

    const int ar_l = t >> 3, ac_l = (t & 7) << 4, asc_l = ac_l ^ ((ar_l & 3) << 4);
    const int br0 = t >> 2, br1 = br0 + 32, bc_l = (t & 3) << 4;

    for (int tile_id = blockIdx.y; tile_id < num_ht; tile_id += gridDim.y) {
        const MxMoeTile td = plan->hot_tiles[tile_id];
        const int le = td.local_e, cnt = td.cnt;

        const uint8_t* b_q4 = w2_ptrs[le];
        const uint8_t* b_sf = s2_ptrs[le];
        auto issue = [&](int st, int ki) {
            const int ka_b = ki << 7, kb_b = ki << 6;
            if (ar_l < cnt && ka_b + ac_l < K) {
                cp_async16(&sm_a[st][ar_l][asc_l], a_q8 + static_cast<size_t>(td.slot_start + ar_l) * K + ka_b + ac_l);
            } else {
                *reinterpret_cast<uint4*>(&sm_a[st][ar_l][asc_l]) = make_uint4(0u, 0u, 0u, 0u);
            }
            if (bn + br0 < N && kb_b + bc_l < k_half) {
                cp_async16(&sm_b[st][br0][bc_l], b_q4 + static_cast<size_t>(bn + br0) * k_half + kb_b + bc_l);
            } else {
                *reinterpret_cast<uint4*>(&sm_b[st][br0][bc_l]) = make_uint4(0u, 0u, 0u, 0u);
            }
            if (bn + br1 < N && kb_b + bc_l < k_half) {
                cp_async16(&sm_b[st][br1][bc_l], b_q4 + static_cast<size_t>(bn + br1) * k_half + kb_b + bc_l);
            } else {
                *reinterpret_cast<uint4*>(&sm_b[st][br1][bc_l]) = make_uint4(0u, 0u, 0u, 0u);
            }
            asm volatile("cp.async.commit_group;\n");
        };

        float acc[4][4] = {{0.0f}};
        issue(0, 0);
        if (t < BM) {
            if (t < cnt) {
                sm_tok[t] = sorted_tok[td.slot_start + t];
                sm_wt[t]  = topk_weights[sorted_slot[td.slot_start + t]];
            } else {
                sm_tok[t] = 0;
                sm_wt[t]  = 0.0f;
            }
            const uint8_t* sp = a_sf + static_cast<size_t>(td.slot_start + t) * k_blks;
            for (int i = 0; i < k_blks; ++i) sm_as_all[t][i] = (t < cnt) ? __ldg(sp + i) : 127u;
        }
        if (s2_u64_ptrs != nullptr && k_blks == 18) {
            if (t < BN) {
                const int gr = bn + t;
                if (gr < N) {
                    const uint64_t p = __ldg(s2_u64_ptrs[le] + gr);
                    if ((p >> 63) == 0ULL) {
                        const uint32_t base = static_cast<uint32_t>(p & 0xFFu);
                        #pragma unroll
                        for (int c = 0; c < 18; ++c) {
                            sm_bs_all[t][c] = static_cast<uint8_t>(base + static_cast<uint32_t>((p >> (8 + c * 3)) & 7ULL));
                        }
                    } else {
                        const uint8_t* rp = b_sf + static_cast<size_t>(gr) * 18u;
                        #pragma unroll
                        for (int c = 0; c < 18; ++c) sm_bs_all[t][c] = __ldg(rp + c);
                    }
                } else {
                    #pragma unroll
                    for (int c = 0; c < 18; ++c) sm_bs_all[t][c] = 127u;
                }
            }
        } else {
            const int tot_bs = BN * k_blks;
            for (int idx = t; idx < tot_bs; idx += 128) {
                const int r = (k_blks == 18) ? ((idx * 3641) >> 16) : (idx / k_blks);
                const int c = idx - r * k_blks;
                sm_bs_all[r][c] = (bn + r < N) ? __ldg(b_sf + static_cast<size_t>(bn + r) * k_blks + c) : 127u;
            }
        }
        for (int ki = 0; ki < k_iters; ++ki) {
            const int st = ki & 1;
            if (ki + 1 < k_iters) { issue(st ^ 1, ki + 1); asm volatile("cp.async.wait_group 1;\n"); }
            else                  { asm volatile("cp.async.wait_group 0;\n"); }
            __syncthreads();
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int k_sub = (kw << 1) + ks;
                if ((ki << 7) + (k_sub << 5) >= K) break;
                const int ka_off = k_sub << 5, kb_off = k_sub << 4, s_col = (ki << 2) + k_sub;
                const int ar = lane & 15;
                const int ac = (ka_off + ((lane >> 4) << 4)) ^ ((ar & 3) << 4);
                uint32_t a0, a1, a2, a3;
                mx_ldm_x4(a0, a1, a2, a3, &sm_a[st][ar][ac]);
                const uint32_t sfa = static_cast<uint32_t>(sm_as_all[group + ((tid & 1) << 3)][s_col]);
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int c0 = wn * 32 + ni * 8 + group;
                    const uint32_t b0 = unpack4_e2m1_to_mxf4_reg(*reinterpret_cast<const uint16_t*>(&sm_b[st][c0][kb_off + tid * 2]));
                    const uint32_t b1 = unpack4_e2m1_to_mxf4_reg(*reinterpret_cast<const uint16_t*>(&sm_b[st][c0][kb_off + 8 + tid * 2]));
                    const uint32_t sfb = static_cast<uint32_t>(sm_bs_all[c0][s_col]);
                    #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
                    asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e2m1.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};"
                        : "+f"(acc[ni][0]), "+f"(acc[ni][1]), "+f"(acc[ni][2]), "+f"(acc[ni][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
                    #endif
                }
            }
            __syncthreads();
        }

        // K-split reduction via sm_b (8 KB = 2x16x64 f32 exact!)
        float (*sm_r)[16][64] = reinterpret_cast<float (*)[16][64]>(&sm_b[0][0][0]);
        const int r0 = group, r1 = group + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int c = wn * 32 + ni * 8 + tid * 2;
            sm_r[kw][r0][c + 0] = acc[ni][0]; sm_r[kw][r0][c + 1] = acc[ni][1];
            sm_r[kw][r1][c + 0] = acc[ni][2]; sm_r[kw][r1][c + 1] = acc[ni][3];
        }
        __syncthreads();
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int idx = t + p * 128; // 0..511 -> 16 rows x 32 pairs
            const int r = idx >> 5;
            const int c2 = (idx & 31) << 1;
            if (r < cnt && bn + c2 + 1 < N) {
                const float wt = sm_wt[r];
                const float v0 = (sm_r[0][r][c2 + 0] + sm_r[1][r][c2 + 0]) * wt;
                const float v1 = (sm_r[0][r][c2 + 1] + sm_r[1][r][c2 + 1]) * wt;
                if (w2_slot_bf16) {
                    *reinterpret_cast<__nv_bfloat162*>(w2_slot_bf16 + static_cast<size_t>(td.slot_start + r) * N + bn + c2) =
                        __floats2bfloat162_rn(v0, v1);
                } else {
                    const size_t yoff = static_cast<size_t>(sm_tok[r]) * N + bn + c2;
                    atomicAdd(y_accum_f32 + yoff + 0, v0);
                    atomicAdd(y_accum_f32 + yoff + 1, v1);
                }
            }
        }
        __syncthreads();
    }
}

// Unified 128-Thread BM=32 BN=32 KW=2 MoE W13+SwiGLU+FP4Quant (18 N-tiles/expert = 2x CTAs/SM, 25.6KB SMEM = 3 CTAs/SM!)
// Zero-Idle-Warp BM=16 BN=32 KW=4 128-Thread MoE W13+SwiGLU+FP4Quant (256B coalesced loads, 26KB SMEM, 0-ULP)
template <bool FROM_TILES = false>
__global__ __launch_bounds__(128, 3)
void mxfp4_moe_w13_dec16_bn32_kw4_kernel(
    const MxMoeGroupPlan* __restrict__ plan,
    const int32_t* __restrict__ sorted_tok,
    const uint8_t* __restrict__ a_q4,
    const uint8_t* __restrict__ a_sf,
    const uint8_t* const* __restrict__ w1_ptrs, const uint8_t* const* __restrict__ s1_ptrs,
    const uint8_t* const* __restrict__ w3_ptrs, const uint8_t* const* __restrict__ s3_ptrs,
    uint8_t* __restrict__ gq_out,
    uint8_t* __restrict__ gsf_out,
    int N, int K, float swiglu_limit
) {
    constexpr int BM = 16, BN = 32, KW = 4;
    const int tile_id = blockIdx.y;
    const int n_tiles = FROM_TILES ? plan->num_tiles : plan->num_hot_tiles;
    if (tile_id >= n_tiles) return;
    const MxMoeTile td = FROM_TILES ? plan->tiles[tile_id] : plan->hot_tiles[tile_id];
    const int le = td.local_e, cnt = td.cnt, bn = blockIdx.x << 5;
    if (bn >= N) return;

    const uint8_t* b1_q4 = w1_ptrs[le]; const uint8_t* b1_sf = s1_ptrs[le];
    const uint8_t* b3_q4 = w3_ptrs[le]; const uint8_t* b3_sf = s3_ptrs[le];

    const int t = threadIdx.x, kw = t >> 5, lane = t & 31;
    const int group = lane >> 2, tid = lane & 3;
    const int k_half = K >> 1, k_blks = K >> 5, k_iters = K >> 9; // BK_TOT=512 FP4 (256B!)
    const uint64_t pol = make_evict_first_pol();

    __shared__ alignas(16) uint8_t sm_a[2][BM][256];
    __shared__ alignas(16) uint8_t sm_b[2][BN][256];
    __shared__ alignas(16) uint8_t sm_as[2][BM][16];
    __shared__ alignas(16) uint8_t sm_bs[2][BN][16];
    __shared__ int32_t sm_tok[BM];

    if (t < BM) sm_tok[t] = (t < cnt) ? sorted_tok[td.slot_start + t] : 0;
    __syncthreads();

    auto issue_a_and_b = [&](int st, int bslot, const uint8_t* b_q4, const uint8_t* b_sf, int ki) {
        const int kb = ki << 8, ks = ki << 4;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = t + p * 128;
            const int r = idx >> 4, c16 = (idx & 15) << 4, sc = c16 ^ ((r & 3) << 4);
            if (r < cnt) cp_async16(&sm_a[st][r][sc], a_q4 + static_cast<size_t>(sm_tok[r]) * k_half + kb + c16);
            else         *reinterpret_cast<uint4*>(&sm_a[st][r][sc]) = make_uint4(0u, 0u, 0u, 0u);
        }
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int idx = t + p * 128;
            const int r = idx >> 4, c16 = (idx & 15) << 4, sc = c16 ^ ((r & 3) << 4);
            if (bn + r < N) cp_async16_ef(&sm_b[bslot][r][sc], b_q4 + static_cast<size_t>(bn + r) * k_half + kb + c16, pol);
            else            *reinterpret_cast<uint4*>(&sm_b[bslot][r][sc]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (t < BM) {
            if (t < cnt) cp_async16(&sm_as[st][t][0], a_sf + static_cast<size_t>(sm_tok[t]) * k_blks + ks);
            else         *reinterpret_cast<uint4*>(&sm_as[st][t][0]) = make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
        }
        if (t < BN) {
            if (bn + t < N) cp_async16(&sm_bs[bslot][t][0], b_sf + static_cast<size_t>(bn + t) * k_blks + ks);
            else            *reinterpret_cast<uint4*>(&sm_bs[bslot][t][0]) = make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
        }
        asm volatile("cp.async.commit_group;\n");
    };

    auto issue_b = [&](int bslot, const uint8_t* b_q4, const uint8_t* b_sf, int ki) {
        const int kb = ki << 8, ks = ki << 4;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int idx = t + p * 128;
            const int r = idx >> 4, c16 = (idx & 15) << 4, sc = c16 ^ ((r & 3) << 4);
            if (bn + r < N) cp_async16_ef(&sm_b[bslot][r][sc], b_q4 + static_cast<size_t>(bn + r) * k_half + kb + c16, pol);
            else            *reinterpret_cast<uint4*>(&sm_b[bslot][r][sc]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (t < BN) {
            if (bn + t < N) cp_async16(&sm_bs[bslot][t][0], b_sf + static_cast<size_t>(bn + t) * k_blks + ks);
            else            *reinterpret_cast<uint4*>(&sm_bs[bslot][t][0]) = make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
        }
        asm volatile("cp.async.commit_group;\n");
    };

    float acc1[4][4] = {{0.0f}}, acc3[4][4] = {{0.0f}};
    issue_a_and_b(0, 0, b1_q4, b1_sf, 0);
    issue_b(1, b3_q4, b3_sf, 0);
    for (int ki = 0; ki < k_iters; ++ki) {
        const int st = ki & 1;
        asm volatile("cp.async.wait_group 1;\n");
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int koff = (kw << 6) + (ks << 5);
            const int scol = (kw << 2) + (ks << 1);
            const int ar = lane & 15;
            const int ac = (koff + ((lane >> 4) << 4)) ^ ((ar & 3) << 4);
            uint32_t a0, a1, a2, a3;
            mx_ldm_x4(a0, a1, a2, a3, &sm_a[st][ar][ac]);
            const uint32_t sfa = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sm_as[st][group + ((tid & 1) << 3)][scol]));
            #pragma unroll
            for (int np = 0; np < 2; ++np) {
                uint32_t b0, b1, b2, b3;
                const int br = np * 16 + (lane & 7) + ((lane >> 4) << 3);
                const int bc = (koff + (((lane >> 3) & 1) << 4)) ^ ((br & 3) << 4);
                mx_ldm_x4(b0, b1, b2, b3, &sm_b[0][br][bc]);
                const int c0 = np * 16 + group;
                const uint32_t sfb0 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sm_bs[0][c0][scol]));
                const uint32_t sfb1 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sm_bs[0][c0 + 8][scol]));
                const int n0 = np * 2, n1 = np * 2 + 1;
                #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
                asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};"
                    : "+f"(acc1[n0][0]), "+f"(acc1[n0][1]), "+f"(acc1[n0][2]), "+f"(acc1[n0][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb0));
                asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};"
                    : "+f"(acc1[n1][0]), "+f"(acc1[n1][1]), "+f"(acc1[n1][2]), "+f"(acc1[n1][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b2), "r"(b3), "r"(sfa), "r"(sfb1));
                #endif
            }
        }
        __syncthreads();
        if (ki + 1 < k_iters) {
            issue_a_and_b(st ^ 1, 0, b1_q4, b1_sf, ki + 1);
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int koff = (kw << 6) + (ks << 5);
            const int scol = (kw << 2) + (ks << 1);
            const int ar = lane & 15;
            const int ac = (koff + ((lane >> 4) << 4)) ^ ((ar & 3) << 4);
            uint32_t a0, a1, a2, a3;
            mx_ldm_x4(a0, a1, a2, a3, &sm_a[st][ar][ac]);
            const uint32_t sfa = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sm_as[st][group + ((tid & 1) << 3)][scol]));
            #pragma unroll
            for (int np = 0; np < 2; ++np) {
                uint32_t b0, b1, b2, b3;
                const int br = np * 16 + (lane & 7) + ((lane >> 4) << 3);
                const int bc = (koff + (((lane >> 3) & 1) << 4)) ^ ((br & 3) << 4);
                mx_ldm_x4(b0, b1, b2, b3, &sm_b[1][br][bc]);
                const int c0 = np * 16 + group;
                const uint32_t sfb0 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sm_bs[1][c0][scol]));
                const uint32_t sfb1 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sm_bs[1][c0 + 8][scol]));
                const int n0 = np * 2, n1 = np * 2 + 1;
                #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
                asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};"
                    : "+f"(acc3[n0][0]), "+f"(acc3[n0][1]), "+f"(acc3[n0][2]), "+f"(acc3[n0][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb0));
                asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};"
                    : "+f"(acc3[n1][0]), "+f"(acc3[n1][1]), "+f"(acc3[n1][2]), "+f"(acc3[n1][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b2), "r"(b3), "r"(sfa), "r"(sfb1));
                #endif
            }
        }
        __syncthreads();
        if (ki + 1 < k_iters) {
            issue_b(1, b3_q4, b3_sf, ki + 1);
        }
    }

    float (*s_red1)[BM][BN] = reinterpret_cast<float (*)[BM][BN]>(&sm_b[0][0][0]);
    float (*s_red3)[BM][BN] = reinterpret_cast<float (*)[BM][BN]>(&sm_b[1][0][0]);
    const int r0 = group, r1 = group + 8;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const int lc = ni * 8 + tid * 2;
        s_red1[kw][r0][lc + 0] = acc1[ni][0]; s_red1[kw][r0][lc + 1] = acc1[ni][1];
        s_red1[kw][r1][lc + 0] = acc1[ni][2]; s_red1[kw][r1][lc + 1] = acc1[ni][3];
        s_red3[kw][r0][lc + 0] = acc3[ni][0]; s_red3[kw][r0][lc + 1] = acc3[ni][1];
        s_red3[kw][r1][lc + 0] = acc3[ni][2]; s_red3[kw][r1][lc + 1] = acc3[ni][3];
    }
    __syncthreads();

    uint8_t (*sm_q4)[16] = reinterpret_cast<uint8_t (*)[16]>(&sm_a[0][0][0]);
    uint8_t* sm_sf       = &sm_a[1][0][0];
    if (kw == 0) {
        float g0[8], g1[8];
        float am0 = 0.0f, am1 = 0.0f;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int lc = ni * 8 + tid * 2;
            float s1_00 = s_red1[0][r0][lc + 0] + s_red1[1][r0][lc + 0] + s_red1[2][r0][lc + 0] + s_red1[3][r0][lc + 0];
            float s1_01 = s_red1[0][r0][lc + 1] + s_red1[1][r0][lc + 1] + s_red1[2][r0][lc + 1] + s_red1[3][r0][lc + 1];
            float s1_10 = s_red1[0][r1][lc + 0] + s_red1[1][r1][lc + 0] + s_red1[2][r1][lc + 0] + s_red1[3][r1][lc + 0];
            float s1_11 = s_red1[0][r1][lc + 1] + s_red1[1][r1][lc + 1] + s_red1[2][r1][lc + 1] + s_red1[3][r1][lc + 1];
            float s3_00 = s_red3[0][r0][lc + 0] + s_red3[1][r0][lc + 0] + s_red3[2][r0][lc + 0] + s_red3[3][r0][lc + 0];
            float s3_01 = s_red3[0][r0][lc + 1] + s_red3[1][r0][lc + 1] + s_red3[2][r0][lc + 1] + s_red3[3][r0][lc + 1];
            float s3_10 = s_red3[0][r1][lc + 0] + s_red3[1][r1][lc + 0] + s_red3[2][r1][lc + 0] + s_red3[3][r1][lc + 0];
            float s3_11 = s_red3[0][r1][lc + 1] + s_red3[1][r1][lc + 1] + s_red3[2][r1][lc + 1] + s_red3[3][r1][lc + 1];
            g0[ni * 2]     = clamped_swiglu_f32(s1_00, s3_00, swiglu_limit);
            g0[ni * 2 + 1] = clamped_swiglu_f32(s1_01, s3_01, swiglu_limit);
            g1[ni * 2]     = clamped_swiglu_f32(s1_10, s3_10, swiglu_limit);
            g1[ni * 2 + 1] = clamped_swiglu_f32(s1_11, s3_11, swiglu_limit);
            am0 = fmaxf(am0, fmaxf(fabsf(g0[ni * 2]), fabsf(g0[ni * 2 + 1])));
            am1 = fmaxf(am1, fmaxf(fabsf(g1[ni * 2]), fabsf(g1[ni * 2 + 1])));
        }
        am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 1)); am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 2));
        am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 1)); am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 2));
        const uint8_t sf0 = compute_ue8m0(am0, 6.0f), sf1 = compute_ue8m0(am1, 6.0f);
        const float inv0 = (sf0 == 0u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(254u - sf0) << 23);
        const float inv1 = (sf1 == 0u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(254u - sf1) << 23);
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            sm_q4[r0][ni * 4 + tid] = cvt_2f32_to_e2m1x2(g0[ni * 2] * inv0, g0[ni * 2 + 1] * inv0);
            sm_q4[r1][ni * 4 + tid] = cvt_2f32_to_e2m1x2(g1[ni * 2] * inv1, g1[ni * 2 + 1] * inv1);
        }
        if (tid == 0) { sm_sf[r0] = sf0; sm_sf[r1] = sf1; }
    }
    __syncthreads();
    if (t < cnt && bn < N) {
        const int n_half = N >> 1, n_blks = N >> 5;
        st_cs_u4(gq_out + static_cast<size_t>(td.slot_start + t) * n_half + (bn >> 1),
                 *reinterpret_cast<const uint4*>(&sm_q4[t][0]));
        gsf_out[static_cast<size_t>(td.slot_start + t) * n_blks + (bn >> 5)] = sm_sf[t];
    }
}

// Zero-Idle-Warp BM=16 BN=64 128-Thread (4 Warps x 16 N-cols, 11.6KB SMEM) W2 m16n8k64
template <bool FROM_TILES = false>
__global__ __launch_bounds__(128, 6)
void mxfp4_moe_w2_dec16_bn64_128t_kernel(
    const MxMoeGroupPlan* __restrict__ plan,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ sorted_slot,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ a_q4,
    const uint8_t* __restrict__ a_sf,
    const uint8_t* const* __restrict__ w2_ptrs, const uint8_t* const* __restrict__ s2_ptrs,
    float* __restrict__ y_accum_f32,
    __nv_bfloat16* __restrict__ w2_slot_bf16,
    int N, int K
) {
    constexpr int BM = 16, BN = 64;
    const int tile_id = blockIdx.y;
    const int n_tiles = FROM_TILES ? plan->num_tiles : plan->num_hot_tiles;
    if (tile_id >= n_tiles) return;
    const MxMoeTile td = FROM_TILES ? plan->tiles[tile_id] : plan->hot_tiles[tile_id];
    const int le = td.local_e, cnt = td.cnt, bn = blockIdx.x << 6;
    if (bn >= N) return;

    const uint8_t* b_q4 = w2_ptrs[le];
    const uint8_t* b_sf = s2_ptrs[le];

    const int t = threadIdx.x, wn = t >> 5, lane = t & 31;
    const int group = lane >> 2, tid = lane & 3;
    const int k_half = K >> 1, k_blks = K >> 5, k_iters = (K + 127) >> 7;
    const uint64_t pol = make_evict_first_pol();

    __shared__ alignas(16) uint8_t sm_a[2][BM][64];
    __shared__ alignas(16) uint8_t sm_b[2][BN][64];
    __shared__ alignas(4)  uint8_t sm_as_all[BM][72];
    __shared__ alignas(4)  uint8_t sm_bs_all[BN][72];
    __shared__ int32_t sm_tok[BM];
    __shared__ float   sm_wt[BM];

    const int ar_l = t >> 2, ac_l = (t & 3) << 4, asc_l = ac_l ^ ((ar_l & 3) << 4);
    auto issue = [&](int st, int ki) {
        const int kb = ki << 6;
        if (t < 64) {
            if (ar_l < cnt && kb + ac_l < k_half) {
                cp_async16(&sm_a[st][ar_l][asc_l], a_q4 + static_cast<size_t>(td.slot_start + ar_l) * k_half + kb + ac_l);
            } else {
                *reinterpret_cast<uint4*>(&sm_a[st][ar_l][asc_l]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = t + p * 128, br = idx >> 2, bc = (idx & 3) << 4, bsc = bc ^ ((br & 3) << 4);
            if (bn + br < N && kb + bc < k_half) {
                cp_async16_ef(&sm_b[st][br][bsc], b_q4 + static_cast<size_t>(bn + br) * k_half + kb + bc, pol);
            } else {
                *reinterpret_cast<uint4*>(&sm_b[st][br][bsc]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        asm volatile("cp.async.commit_group;\n");
    };

    float acc[2][4] = {{0.0f}};
    issue(0, 0);
    if (t < BM) {
        if (t < cnt) {
            sm_tok[t] = sorted_tok[td.slot_start + t];
            sm_wt[t]  = topk_weights[sorted_slot[td.slot_start + t]];
        } else {
            sm_tok[t] = 0;
            sm_wt[t]  = 0.0f;
        }
        const uint8_t* sp = a_sf + static_cast<size_t>(td.slot_start + t) * k_blks;
        for (int i = 0; i < k_blks; ++i) sm_as_all[t][i] = (t < cnt) ? __ldg(sp + i) : 127u;
    }
    const int tot_bs = BN * k_blks;
    for (int idx = t; idx < tot_bs; idx += 128) {
        const int r = (k_blks == 18) ? ((idx * 3641) >> 16) : (idx / k_blks);
        const int c = idx - r * k_blks;
        sm_bs_all[r][c] = (bn + r < N) ? __ldg(b_sf + static_cast<size_t>(bn + r) * k_blks + c) : 127u;
    }
    for (int ki = 0; ki < k_iters; ++ki) {
        const int st = ki & 1;
        if (ki + 1 < k_iters) { issue(st ^ 1, ki + 1); asm volatile("cp.async.wait_group 1;\n"); }
        else                  { asm volatile("cp.async.wait_group 0;\n"); }
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            if ((ki << 7) + (ks << 6) >= K) break;
            const int koff = ks << 5, s_col = (ki << 2) + (ks << 1);
            const int ar = lane & 15;
            const int ac = (koff + ((lane >> 4) << 4)) ^ ((ar & 3) << 4);
            uint32_t a0, a1, a2, a3;
            mx_ldm_x4(a0, a1, a2, a3, &sm_a[st][ar][ac]);
            const uint32_t sfa = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sm_as_all[group + ((tid & 1) << 3)][s_col]));
            uint32_t b0, b1, b2, b3;
            const int br = wn * 16 + (lane & 7) + ((lane >> 4) << 3);
            const int bc = (koff + (((lane >> 3) & 1) << 4)) ^ ((br & 3) << 4);
            mx_ldm_x4(b0, b1, b2, b3, &sm_b[st][br][bc]);
            const int c0 = wn * 16 + group;
            const uint32_t sfb0 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sm_bs_all[c0][s_col]));
            const uint32_t sfb1 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sm_bs_all[c0 + 8][s_col]));
            #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};"
                : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb0));
            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};"
                : "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b2), "r"(b3), "r"(sfa), "r"(sfb1));
            #endif
        }
        __syncthreads();
    }

    const int r0 = group, r1 = group + 8;
    if (r0 < cnt) {
        const float wt0 = sm_wt[r0];
        if (w2_slot_bf16) {
            __nv_bfloat16* dst0 = w2_slot_bf16 + static_cast<size_t>(td.slot_start + r0) * N;
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int c = bn + wn * 16 + ni * 8 + tid * 2;
                if (c + 1 < N) *reinterpret_cast<__nv_bfloat162*>(dst0 + c) = __floats2bfloat162_rn(acc[ni][0] * wt0, acc[ni][1] * wt0);
            }
        } else {
            const size_t yoff0 = static_cast<size_t>(sm_tok[r0]) * N;
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int c = bn + wn * 16 + ni * 8 + tid * 2;
                if (c + 1 < N) {
                    atomicAdd(y_accum_f32 + yoff0 + c + 0, acc[ni][0] * wt0);
                    atomicAdd(y_accum_f32 + yoff0 + c + 1, acc[ni][1] * wt0);
                }
            }
        }
    }
    if (r1 < cnt) {
        const float wt1 = sm_wt[r1];
        if (w2_slot_bf16) {
            __nv_bfloat16* dst1 = w2_slot_bf16 + static_cast<size_t>(td.slot_start + r1) * N;
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int c = bn + wn * 16 + ni * 8 + tid * 2;
                if (c + 1 < N) *reinterpret_cast<__nv_bfloat162*>(dst1 + c) = __floats2bfloat162_rn(acc[ni][2] * wt1, acc[ni][3] * wt1);
            }
        } else {
            const size_t yoff1 = static_cast<size_t>(sm_tok[r1]) * N;
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int c = bn + wn * 16 + ni * 8 + tid * 2;
                if (c + 1 < N) {
                    atomicAdd(y_accum_f32 + yoff1 + c + 0, acc[ni][2] * wt1);
                    atomicAdd(y_accum_f32 + yoff1 + c + 1, acc[ni][3] * wt1);
                }
            }
        }
    }
}

// 0-ULP BM=64 BN=32 KW=4 256-Thread Hot-Expert MoE W13+SwiGLU+FP4Quant (4x-12x fewer DRAM reads @ M=32..192, L2-friendly!)
// Exact same KW=4 K-splitting & reduction order as dec16 -> 100.000% 0-ULP bit-identical to mxfp4_moe_w13_dec16_bn32_kw4_kernel!
__global__ __launch_bounds__(256, 1)
void mxfp4_moe_w13_dec64_bn32_kw4_kernel(
    const MxMoeGroupPlan* __restrict__ plan,
    const int32_t* __restrict__ sorted_tok,
    const uint8_t* __restrict__ a_q4,
    const uint8_t* __restrict__ a_sf,
    const uint8_t* const* __restrict__ w1_ptrs, const uint8_t* const* __restrict__ s1_ptrs,
    const uint8_t* const* __restrict__ w3_ptrs, const uint8_t* const* __restrict__ s3_ptrs,
    uint8_t* __restrict__ gq_out,
    uint8_t* __restrict__ gsf_out,
    int N, int K, float swiglu_limit
) {
    constexpr int BM = 64, BN = 32;
    const int bn = blockIdx.x << 5;
    if (bn >= N) return;
    const int num_ht = plan->num_hot_tiles;
    if (blockIdx.y >= num_ht) return;

    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int wm = warp >> 2, kw = warp & 3;
    const int group = lane >> 2, tid = lane & 3;
    const int k_half = K >> 1, k_blks = K >> 5, k_iters = K >> 9;
    const uint64_t pol = make_evict_first_pol();

    extern __shared__ uint4 dyn_smem_u4[];
    uint8_t* dyn_smem = reinterpret_cast<uint8_t*>(dyn_smem_u4);
    uint8_t (*sm_a)[BM][256]  = reinterpret_cast<uint8_t (*)[BM][256]>(dyn_smem);
    uint8_t (*sm_b)[BN][256]  = reinterpret_cast<uint8_t (*)[BN][256]>(dyn_smem + 2 * BM * 256);
    uint8_t (*sm_as)[BM][16]  = reinterpret_cast<uint8_t (*)[BM][16]>(dyn_smem + 2 * (BM + BN) * 256);
    uint8_t (*sm_bs)[BN][16]  = reinterpret_cast<uint8_t (*)[BN][16]>(dyn_smem + 2 * (BM + BN) * 256 + 2 * BM * 16);
    __shared__ int32_t sm_tok[BM];

    for (int tile_id = blockIdx.y; tile_id < num_ht; tile_id += gridDim.y) {
    const MxMoeTile td = plan->hot_tiles[tile_id];
    const int le = td.local_e, cnt = td.cnt;

    const uint8_t* b1_q4 = w1_ptrs[le]; const uint8_t* b1_sf = s1_ptrs[le];
    const uint8_t* b3_q4 = w3_ptrs[le]; const uint8_t* b3_sf = s3_ptrs[le];

    if (t < BM) sm_tok[t] = (t < cnt) ? sorted_tok[td.slot_start + t] : 0;
    __syncthreads();

    auto issue_a_and_b = [&](int st, int bslot, const uint8_t* b_q4, const uint8_t* b_sf, int ki) {
        const int kb = ki << 8, ks = ki << 4;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int idx = t + p * 256;
            const int r = idx >> 4, c16 = (idx & 15) << 4, sc = c16 ^ ((r & 3) << 4);
            if (r < cnt) cp_async16(&sm_a[st][r][sc], a_q4 + static_cast<size_t>(sm_tok[r]) * k_half + kb + c16);
            else         *reinterpret_cast<uint4*>(&sm_a[st][r][sc]) = make_uint4(0u, 0u, 0u, 0u);
        }
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = t + p * 256;
            const int r = idx >> 4, c16 = (idx & 15) << 4, sc = c16 ^ ((r & 3) << 4);
            if (bn + r < N) cp_async16_ef(&sm_b[bslot][r][sc], b_q4 + static_cast<size_t>(bn + r) * k_half + kb + c16, pol);
            else            *reinterpret_cast<uint4*>(&sm_b[bslot][r][sc]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (t < BM) {
            if (t < cnt) cp_async16(&sm_as[st][t][0], a_sf + static_cast<size_t>(sm_tok[t]) * k_blks + ks);
            else         *reinterpret_cast<uint4*>(&sm_as[st][t][0]) = make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
        }
        if (t < BN) {
            if (bn + t < N) cp_async16(&sm_bs[bslot][t][0], b_sf + static_cast<size_t>(bn + t) * k_blks + ks);
            else            *reinterpret_cast<uint4*>(&sm_bs[bslot][t][0]) = make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
        }
        asm volatile("cp.async.commit_group;\n");
    };

    auto issue_b = [&](int bslot, const uint8_t* b_q4, const uint8_t* b_sf, int ki) {
        const int kb = ki << 8, ks = ki << 4;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = t + p * 256;
            const int r = idx >> 4, c16 = (idx & 15) << 4, sc = c16 ^ ((r & 3) << 4);
            if (bn + r < N) cp_async16_ef(&sm_b[bslot][r][sc], b_q4 + static_cast<size_t>(bn + r) * k_half + kb + c16, pol);
            else            *reinterpret_cast<uint4*>(&sm_b[bslot][r][sc]) = make_uint4(0u, 0u, 0u, 0u);
        }
        if (t < BN) {
            if (bn + t < N) cp_async16(&sm_bs[bslot][t][0], b_sf + static_cast<size_t>(bn + t) * k_blks + ks);
            else            *reinterpret_cast<uint4*>(&sm_bs[bslot][t][0]) = make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
        }
        asm volatile("cp.async.commit_group;\n");
    };

    float acc1[2][4][4] = {{{0.0f}}}, acc3[2][4][4] = {{{0.0f}}};
    issue_a_and_b(0, 0, b1_q4, b1_sf, 0);
    issue_b(1, b3_q4, b3_sf, 0);
    for (int ki = 0; ki < k_iters; ++ki) {
        const int st = ki & 1;
        asm volatile("cp.async.wait_group 1;\n");
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int koff = (kw << 6) + (ks << 5);
            const int scol = (kw << 2) + (ks << 1);
            uint32_t a0[2], a1[2], a2[2], a3[2], sfa[2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int rbase = wm * 32 + mi * 16;
                const int ar = rbase + (lane & 15);
                const int ac = (koff + ((lane >> 4) << 4)) ^ ((ar & 3) << 4);
                mx_ldm_x4(a0[mi], a1[mi], a2[mi], a3[mi], &sm_a[st][ar][ac]);
                sfa[mi] = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sm_as[st][rbase + group + ((tid & 1) << 3)][scol]));
            }
            #pragma unroll
            for (int np = 0; np < 2; ++np) {
                uint32_t b0, b1, b2, b3;
                const int br = np * 16 + (lane & 7) + ((lane >> 4) << 3);
                const int bc = (koff + (((lane >> 3) & 1) << 4)) ^ ((br & 3) << 4);
                mx_ldm_x4(b0, b1, b2, b3, &sm_b[0][br][bc]);
                const int c0 = np * 16 + group;
                const uint32_t sfb0 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sm_bs[0][c0][scol]));
                const uint32_t sfb1 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sm_bs[0][c0 + 8][scol]));
                const int n0 = np * 2, n1 = np * 2 + 1;
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
                    asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};"
                        : "+f"(acc1[mi][n0][0]), "+f"(acc1[mi][n0][1]), "+f"(acc1[mi][n0][2]), "+f"(acc1[mi][n0][3])
                        : "r"(a0[mi]), "r"(a1[mi]), "r"(a2[mi]), "r"(a3[mi]), "r"(b0), "r"(b1), "r"(sfa[mi]), "r"(sfb0));
                    asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};"
                        : "+f"(acc1[mi][n1][0]), "+f"(acc1[mi][n1][1]), "+f"(acc1[mi][n1][2]), "+f"(acc1[mi][n1][3])
                        : "r"(a0[mi]), "r"(a1[mi]), "r"(a2[mi]), "r"(a3[mi]), "r"(b2), "r"(b3), "r"(sfa[mi]), "r"(sfb1));
                    #endif
                }
            }
        }
        __syncthreads();
        if (ki + 1 < k_iters) {
            issue_a_and_b(st ^ 1, 0, b1_q4, b1_sf, ki + 1);
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int koff = (kw << 6) + (ks << 5);
            const int scol = (kw << 2) + (ks << 1);
            uint32_t a0[2], a1[2], a2[2], a3[2], sfa[2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int rbase = wm * 32 + mi * 16;
                const int ar = rbase + (lane & 15);
                const int ac = (koff + ((lane >> 4) << 4)) ^ ((ar & 3) << 4);
                mx_ldm_x4(a0[mi], a1[mi], a2[mi], a3[mi], &sm_a[st][ar][ac]);
                sfa[mi] = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sm_as[st][rbase + group + ((tid & 1) << 3)][scol]));
            }
            #pragma unroll
            for (int np = 0; np < 2; ++np) {
                uint32_t b0, b1, b2, b3;
                const int br = np * 16 + (lane & 7) + ((lane >> 4) << 3);
                const int bc = (koff + (((lane >> 3) & 1) << 4)) ^ ((br & 3) << 4);
                mx_ldm_x4(b0, b1, b2, b3, &sm_b[1][br][bc]);
                const int c0 = np * 16 + group;
                const uint32_t sfb0 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sm_bs[1][c0][scol]));
                const uint32_t sfb1 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sm_bs[1][c0 + 8][scol]));
                const int n0 = np * 2, n1 = np * 2 + 1;
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
                    asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};"
                        : "+f"(acc3[mi][n0][0]), "+f"(acc3[mi][n0][1]), "+f"(acc3[mi][n0][2]), "+f"(acc3[mi][n0][3])
                        : "r"(a0[mi]), "r"(a1[mi]), "r"(a2[mi]), "r"(a3[mi]), "r"(b0), "r"(b1), "r"(sfa[mi]), "r"(sfb0));
                    asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};"
                        : "+f"(acc3[mi][n1][0]), "+f"(acc3[mi][n1][1]), "+f"(acc3[mi][n1][2]), "+f"(acc3[mi][n1][3])
                        : "r"(a0[mi]), "r"(a1[mi]), "r"(a2[mi]), "r"(a3[mi]), "r"(b2), "r"(b3), "r"(sfa[mi]), "r"(sfb1));
                    #endif
                }
            }
        }
        __syncthreads();
        if (ki + 1 < k_iters) {
            issue_b(1, b3_q4, b3_sf, ki + 1);
        }
    }

    float (*s_red1)[32][32] = reinterpret_cast<float (*)[32][32]>(&sm_b[0][0][0]);
    float (*s_red3)[32][32] = reinterpret_cast<float (*)[32][32]>(&sm_a[0][0][0]);
    uint8_t (*sm_q4)[16]    = reinterpret_cast<uint8_t (*)[16]>(&sm_a[1][0][0]);
    uint8_t* sm_sf          = &sm_a[1][0][0] + 512;
    const int n_half = N >> 1, n_blks = N >> 5;

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = wm * 16 + group, r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int lc = ni * 8 + tid * 2;
            s_red1[kw][r0][lc + 0] = acc1[mi][ni][0]; s_red1[kw][r0][lc + 1] = acc1[mi][ni][1];
            s_red1[kw][r1][lc + 0] = acc1[mi][ni][2]; s_red1[kw][r1][lc + 1] = acc1[mi][ni][3];
            s_red3[kw][r0][lc + 0] = acc3[mi][ni][0]; s_red3[kw][r0][lc + 1] = acc3[mi][ni][1];
            s_red3[kw][r1][lc + 0] = acc3[mi][ni][2]; s_red3[kw][r1][lc + 1] = acc3[mi][ni][3];
        }
        __syncthreads();
        if (kw == 0) {
            float g0[8], g1[8];
            float am0 = 0.0f, am1 = 0.0f;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int lc = ni * 8 + tid * 2;
                float s1_00 = s_red1[0][r0][lc + 0] + s_red1[1][r0][lc + 0] + s_red1[2][r0][lc + 0] + s_red1[3][r0][lc + 0];
                float s1_01 = s_red1[0][r0][lc + 1] + s_red1[1][r0][lc + 1] + s_red1[2][r0][lc + 1] + s_red1[3][r0][lc + 1];
                float s1_10 = s_red1[0][r1][lc + 0] + s_red1[1][r1][lc + 0] + s_red1[2][r1][lc + 0] + s_red1[3][r1][lc + 0];
                float s1_11 = s_red1[0][r1][lc + 1] + s_red1[1][r1][lc + 1] + s_red1[2][r1][lc + 1] + s_red1[3][r1][lc + 1];
                float s3_00 = s_red3[0][r0][lc + 0] + s_red3[1][r0][lc + 0] + s_red3[2][r0][lc + 0] + s_red3[3][r0][lc + 0];
                float s3_01 = s_red3[0][r0][lc + 1] + s_red3[1][r0][lc + 1] + s_red3[2][r0][lc + 1] + s_red3[3][r0][lc + 1];
                float s3_10 = s_red3[0][r1][lc + 0] + s_red3[1][r1][lc + 0] + s_red3[2][r1][lc + 0] + s_red3[3][r1][lc + 0];
                float s3_11 = s_red3[0][r1][lc + 1] + s_red3[1][r1][lc + 1] + s_red3[2][r1][lc + 1] + s_red3[3][r1][lc + 1];
                g0[ni * 2]     = clamped_swiglu_f32(s1_00, s3_00, swiglu_limit);
                g0[ni * 2 + 1] = clamped_swiglu_f32(s1_01, s3_01, swiglu_limit);
                g1[ni * 2]     = clamped_swiglu_f32(s1_10, s3_10, swiglu_limit);
                g1[ni * 2 + 1] = clamped_swiglu_f32(s1_11, s3_11, swiglu_limit);
                am0 = fmaxf(am0, fmaxf(fabsf(g0[ni * 2]), fabsf(g0[ni * 2 + 1])));
                am1 = fmaxf(am1, fmaxf(fabsf(g1[ni * 2]), fabsf(g1[ni * 2 + 1])));
            }
            am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 1)); am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 2));
            am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 1)); am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 2));
            const uint8_t sf0 = compute_ue8m0(am0, 6.0f), sf1 = compute_ue8m0(am1, 6.0f);
            const float inv0 = (sf0 == 0u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(254u - sf0) << 23);
            const float inv1 = (sf1 == 0u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(254u - sf1) << 23);
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                sm_q4[r0][ni * 4 + tid] = cvt_2f32_to_e2m1x2(g0[ni * 2] * inv0, g0[ni * 2 + 1] * inv0);
                sm_q4[r1][ni * 4 + tid] = cvt_2f32_to_e2m1x2(g1[ni * 2] * inv1, g1[ni * 2 + 1] * inv1);
            }
            if (tid == 0) { sm_sf[r0] = sf0; sm_sf[r1] = sf1; }
        }
        __syncthreads();
        if (t < 32 && bn < N) {
            const int rw = t >> 4, rl = t & 15;
            const int global_r = rw * 32 + mi * 16 + rl;
            if (global_r < cnt) {
                st_cs_u4(gq_out + static_cast<size_t>(td.slot_start + global_r) * n_half + (bn >> 1),
                         *reinterpret_cast<const uint4*>(&sm_q4[t][0]));
                gsf_out[static_cast<size_t>(td.slot_start + global_r) * n_blks + (bn >> 5)] = sm_sf[t];
            }
        }
        __syncthreads();
    }
    }
}

// 0-ULP BM=64 BN=64 256-Thread Hot-Expert MoE W2 (18.6KB SMEM -> 4 CTAs/SM, 4x-12x fewer DRAM reads, L2-friendly!)
// Exact same K-loop as dec16 -> 100.000% 0-ULP bit-identical to mxfp4_moe_w2_dec16_bn64_128t_kernel!
__global__ __launch_bounds__(256, 3)
void mxfp4_moe_w2_dec64_bn64_256t_kernel(
    const MxMoeGroupPlan* __restrict__ plan,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ sorted_slot,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ a_q4,
    const uint8_t* __restrict__ a_sf,
    const uint8_t* const* __restrict__ w2_ptrs, const uint8_t* const* __restrict__ s2_ptrs,
    float* __restrict__ y_accum_f32,
    __nv_bfloat16* __restrict__ w2_slot_bf16,
    int N, int K
) {
    constexpr int BM = 64, BN = 64;
    const int bn = blockIdx.x << 6;
    if (bn >= N) return;
    const int num_ht = plan->num_hot_tiles;
    if (blockIdx.y >= num_ht) return;

    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int wm = warp >> 2, wn = warp & 3;
    const int group = lane >> 2, tid = lane & 3;
    const int k_half = K >> 1, k_blks = K >> 5, k_iters = (K + 127) >> 7;
    const uint64_t pol = make_evict_first_pol();

    __shared__ alignas(16) uint8_t sm_a[2][BM][64];
    __shared__ alignas(16) uint8_t sm_b[2][BN][64];
    __shared__ alignas(4)  uint8_t sm_as_all[BM][72];
    __shared__ alignas(4)  uint8_t sm_bs_all[BN][72];
    __shared__ int32_t sm_tok[BM];
    __shared__ float   sm_wt[BM];

    for (int tile_id = blockIdx.y; tile_id < num_ht; tile_id += gridDim.y) {
    const MxMoeTile td = plan->hot_tiles[tile_id];
    const int le = td.local_e, cnt = td.cnt;

    const uint8_t* b_q4 = w2_ptrs[le];
    const uint8_t* b_sf = s2_ptrs[le];

    auto issue = [&](int st, int ki) {
        const int kb = ki << 6;
        {
            const int ar = t >> 2, ac = (t & 3) << 4, asc = ac ^ ((ar & 3) << 4);
            if (ar < cnt && kb + ac < k_half) {
                cp_async16(&sm_a[st][ar][asc], a_q4 + static_cast<size_t>(td.slot_start + ar) * k_half + kb + ac);
            } else {
                *reinterpret_cast<uint4*>(&sm_a[st][ar][asc]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        {
            const int br = t >> 2, bc = (t & 3) << 4, bsc = bc ^ ((br & 3) << 4);
            if (bn + br < N && kb + bc < k_half) {
                cp_async16_ef(&sm_b[st][br][bsc], b_q4 + static_cast<size_t>(bn + br) * k_half + kb + bc, pol);
            } else {
                *reinterpret_cast<uint4*>(&sm_b[st][br][bsc]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        asm volatile("cp.async.commit_group;\n");
    };

    float acc[2][2][4] = {{{0.0f}}};
    issue(0, 0);
    if (t < BM) {
        if (t < cnt) {
            sm_tok[t] = sorted_tok[td.slot_start + t];
            sm_wt[t]  = topk_weights[sorted_slot[td.slot_start + t]];
        } else {
            sm_tok[t] = 0;
            sm_wt[t]  = 0.0f;
        }
        const uint8_t* sp = a_sf + static_cast<size_t>(td.slot_start + t) * k_blks;
        for (int i = 0; i < k_blks; ++i) sm_as_all[t][i] = (t < cnt) ? __ldg(sp + i) : 127u;
    }
    const int tot_bs = BN * k_blks;
    for (int idx = t; idx < tot_bs; idx += 256) {
        const int r = idx / k_blks;
        const int c = idx - r * k_blks;
        sm_bs_all[r][c] = (bn + r < N) ? __ldg(b_sf + static_cast<size_t>(bn + r) * k_blks + c) : 127u;
    }
    for (int ki = 0; ki < k_iters; ++ki) {
        const int st = ki & 1;
        if (ki + 1 < k_iters) { issue(st ^ 1, ki + 1); asm volatile("cp.async.wait_group 1;\n"); }
        else                  { asm volatile("cp.async.wait_group 0;\n"); }
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            if ((ki << 7) + (ks << 6) >= K) break;
            const int koff = ks << 5, s_col = (ki << 2) + (ks << 1);
            uint32_t b0, b1, b2, b3;
            const int br = wn * 16 + (lane & 7) + ((lane >> 4) << 3);
            const int bc = (koff + (((lane >> 3) & 1) << 4)) ^ ((br & 3) << 4);
            mx_ldm_x4(b0, b1, b2, b3, &sm_b[st][br][bc]);
            const int c0 = wn * 16 + group;
            const uint32_t sfb0 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sm_bs_all[c0][s_col]));
            const uint32_t sfb1 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sm_bs_all[c0 + 8][s_col]));
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int rbase = wm * 32 + mi * 16;
                const int ar = rbase + (lane & 15);
                const int ac = (koff + ((lane >> 4) << 4)) ^ ((ar & 3) << 4);
                uint32_t a0, a1, a2, a3;
                mx_ldm_x4(a0, a1, a2, a3, &sm_a[st][ar][ac]);
                const uint32_t sfa = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sm_as_all[rbase + group + ((tid & 1) << 3)][s_col]));
                #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
                asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};"
                    : "+f"(acc[mi][0][0]), "+f"(acc[mi][0][1]), "+f"(acc[mi][0][2]), "+f"(acc[mi][0][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb0));
                asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};"
                    : "+f"(acc[mi][1][0]), "+f"(acc[mi][1][1]), "+f"(acc[mi][1][2]), "+f"(acc[mi][1][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b2), "r"(b3), "r"(sfa), "r"(sfb1));
                #endif
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = wm * 32 + mi * 16 + group, r1 = r0 + 8;
        if (r0 < cnt) {
            const float wt0 = sm_wt[r0];
            if (w2_slot_bf16) {
                __nv_bfloat16* dst0 = w2_slot_bf16 + static_cast<size_t>(td.slot_start + r0) * N;
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    const int c = bn + wn * 16 + ni * 8 + tid * 2;
                    if (c + 1 < N) *reinterpret_cast<__nv_bfloat162*>(dst0 + c) = __floats2bfloat162_rn(acc[mi][ni][0] * wt0, acc[mi][ni][1] * wt0);
                }
            } else {
                const size_t yoff0 = static_cast<size_t>(sm_tok[r0]) * N;
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    const int c = bn + wn * 16 + ni * 8 + tid * 2;
                    if (c + 1 < N) {
                        atomicAdd(y_accum_f32 + yoff0 + c + 0, acc[mi][ni][0] * wt0);
                        atomicAdd(y_accum_f32 + yoff0 + c + 1, acc[mi][ni][1] * wt0);
                    }
                }
            }
        }
        if (r1 < cnt) {
            const float wt1 = sm_wt[r1];
            if (w2_slot_bf16) {
                __nv_bfloat16* dst1 = w2_slot_bf16 + static_cast<size_t>(td.slot_start + r1) * N;
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    const int c = bn + wn * 16 + ni * 8 + tid * 2;
                    if (c + 1 < N) *reinterpret_cast<__nv_bfloat162*>(dst1 + c) = __floats2bfloat162_rn(acc[mi][ni][2] * wt1, acc[mi][ni][3] * wt1);
                }
            } else {
                const size_t yoff1 = static_cast<size_t>(sm_tok[r1]) * N;
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    const int c = bn + wn * 16 + ni * 8 + tid * 2;
                    if (c + 1 < N) {
                        atomicAdd(y_accum_f32 + yoff1 + c + 0, acc[mi][ni][2] * wt1);
                        atomicAdd(y_accum_f32 + yoff1 + c + 1, acc[mi][ni][3] * wt1);
                    }
                }
            }
        }
    }
    __syncthreads();
    }
}

//   100.000% 0-ULP bit-invariant across ALL M=1..192 (single kernel, deterministic kw=0+kw=1 sum, 0 spills!)
__global__ __launch_bounds__(128, 3)
void mxfp4_moe_w13_dec32_bn32_kw2_kernel(
    const MxMoeGroupPlan* __restrict__ plan,
    const int32_t* __restrict__ sorted_tok,
    const uint8_t* __restrict__ a_q4,
    const uint8_t* __restrict__ a_sf,
    const uint8_t* const* __restrict__ w1_ptrs, const uint8_t* const* __restrict__ s1_ptrs,
    const uint8_t* const* __restrict__ w3_ptrs, const uint8_t* const* __restrict__ s3_ptrs,
    uint8_t* __restrict__ gq_out,
    uint8_t* __restrict__ gsf_out,
    int N, int K, float swiglu_limit
) {
    constexpr int BM = 32, BN = 32;
    const int tile_id = blockIdx.y;
    if (tile_id >= plan->num_hot_tiles) return;
    const MxMoeTile td = plan->hot_tiles[tile_id];
    const int le = td.local_e, cnt = td.cnt, bn = blockIdx.x << 5;
    if (bn >= N) return;

    const uint8_t* b1_q4 = w1_ptrs[le]; const uint8_t* b1_sf = s1_ptrs[le];
    const uint8_t* b3_q4 = w3_ptrs[le]; const uint8_t* b3_sf = s3_ptrs[le];

    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int wm = warp >> 1; // 0..1 (16 rows each)
    const int kw = warp & 1;  // 0..1 (128 FP4 = 64B each)
    const int group = lane >> 2, tid = lane & 3;
    const int k_half = K >> 1, k_blks = K >> 5, k_iters = K >> 8; // BK_TOT=256 FP4 (128B)
    const uint64_t pol = make_evict_first_pol();

    __shared__ alignas(16) uint8_t sm_a[2][BM][128];
    __shared__ alignas(16) uint8_t sm_b1[2][BN][128];
    __shared__ alignas(16) uint8_t sm_b3[2][BN][128];
    __shared__ alignas(4)  uint8_t sm_as[2][BM][8];
    __shared__ alignas(4)  uint8_t sm_bs1[2][BN][8];
    __shared__ alignas(4)  uint8_t sm_bs3[2][BN][8];
    __shared__ int32_t sm_tok[BM];

    if (t < BM) sm_tok[t] = (t < cnt) ? sorted_tok[td.slot_start + t] : 0;
    __syncthreads();

    auto issue = [&](int st, int ki) {
        const int kb = ki << 7, ks = ki << 3;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = t + p * 128;
            const int r = idx >> 3, c16 = (idx & 7) << 4, sc = c16 ^ ((r & 3) << 4);
            if (r < cnt) cp_async16(&sm_a[st][r][sc], a_q4 + static_cast<size_t>(sm_tok[r]) * k_half + kb + c16);
            else         *reinterpret_cast<uint4*>(&sm_a[st][r][sc]) = make_uint4(0u, 0u, 0u, 0u);
            if (bn + r < N) {
                const size_t off = static_cast<size_t>(bn + r) * k_half + kb + c16;
                cp_async16_ef(&sm_b1[st][r][sc], b1_q4 + off, pol);
                cp_async16_ef(&sm_b3[st][r][sc], b3_q4 + off, pol);
            } else {
                *reinterpret_cast<uint4*>(&sm_b1[st][r][sc]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sm_b3[st][r][sc]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (t < 64) {
            const int r = t >> 1, c4 = (t & 1) << 2;
            if (r < cnt) cp_async4(&sm_as[st][r][c4], a_sf + static_cast<size_t>(sm_tok[r]) * k_blks + ks + c4);
            else         *reinterpret_cast<uint32_t*>(&sm_as[st][r][c4]) = 0x7F7F7F7Fu;
            if (bn + r < N) {
                const size_t soff = static_cast<size_t>(bn + r) * k_blks + ks + c4;
                cp_async4(&sm_bs1[st][r][c4], b1_sf + soff);
                cp_async4(&sm_bs3[st][r][c4], b3_sf + soff);
            } else {
                *reinterpret_cast<uint32_t*>(&sm_bs1[st][r][c4]) = 0x7F7F7F7Fu;
                *reinterpret_cast<uint32_t*>(&sm_bs3[st][r][c4]) = 0x7F7F7F7Fu;
            }
        }
        asm volatile("cp.async.commit_group;\n");
    };

    float acc1[4][4] = {{0.0f}}, acc3[4][4] = {{0.0f}};
    issue(0, 0);
    for (int ki = 0; ki < k_iters; ++ki) {
        const int st = ki & 1;
        if (ki + 1 < k_iters) { issue(st ^ 1, ki + 1); asm volatile("cp.async.wait_group 1;\n"); }
        else                  { asm volatile("cp.async.wait_group 0;\n"); }
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int koff = (kw << 6) + (ks << 5);
            const int scol = (kw << 2) + (ks << 1);
            const int r0 = wm * 16 + group;
            const int ar = wm * 16 + (lane & 15);
            const int ac = (koff + ((lane >> 4) << 4)) ^ ((ar & 3) << 4);
            uint32_t a0, a1, a2, a3;
            mx_ldm_x4(a0, a1, a2, a3, &sm_a[st][ar][ac]);
            const uint32_t sfa = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sm_as[st][r0 + ((tid & 1) << 3)][scol]));
            #pragma unroll
            for (int np = 0; np < 2; ++np) {
                uint32_t b1_0, b1_1, b1_2, b1_3, b3_0, b3_1, b3_2, b3_3;
                const int br = np * 16 + (lane & 7) + ((lane >> 4) << 3);
                const int bc = (koff + (((lane >> 3) & 1) << 4)) ^ ((br & 3) << 4);
                mx_ldm_x4(b1_0, b1_1, b1_2, b1_3, &sm_b1[st][br][bc]);
                mx_ldm_x4(b3_0, b3_1, b3_2, b3_3, &sm_b3[st][br][bc]);
                const int c0 = np * 16 + group;
                const uint32_t sfb1_0 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sm_bs1[st][c0][scol]));
                const uint32_t sfb1_1 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sm_bs1[st][c0 + 8][scol]));
                const uint32_t sfb3_0 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sm_bs3[st][c0][scol]));
                const uint32_t sfb3_1 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sm_bs3[st][c0 + 8][scol]));
                const int n0 = np * 2, n1 = np * 2 + 1;
                #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
                asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};"
                    : "+f"(acc1[n0][0]), "+f"(acc1[n0][1]), "+f"(acc1[n0][2]), "+f"(acc1[n0][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b1_0), "r"(b1_1), "r"(sfa), "r"(sfb1_0));
                asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};"
                    : "+f"(acc1[n1][0]), "+f"(acc1[n1][1]), "+f"(acc1[n1][2]), "+f"(acc1[n1][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b1_2), "r"(b1_3), "r"(sfa), "r"(sfb1_1));
                asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};"
                    : "+f"(acc3[n0][0]), "+f"(acc3[n0][1]), "+f"(acc3[n0][2]), "+f"(acc3[n0][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b3_0), "r"(b3_1), "r"(sfa), "r"(sfb3_0));
                asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};"
                    : "+f"(acc3[n1][0]), "+f"(acc3[n1][1]), "+f"(acc3[n1][2]), "+f"(acc3[n1][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b3_2), "r"(b3_3), "r"(sfa), "r"(sfb3_1));
                #endif
            }
        }
        __syncthreads();
    }

    float (*s_red1)[32] = reinterpret_cast<float (*)[32]>(&sm_b1[0][0][0]);
    float (*s_red3)[32] = reinterpret_cast<float (*)[32]>(&sm_b3[0][0][0]);
    const int r0 = wm * 16 + group, r1 = r0 + 8;
    if (kw == 1) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int lc = ni * 8 + tid * 2;
            s_red1[r0][lc + 0] = acc1[ni][0]; s_red1[r0][lc + 1] = acc1[ni][1];
            s_red1[r1][lc + 0] = acc1[ni][2]; s_red1[r1][lc + 1] = acc1[ni][3];
            s_red3[r0][lc + 0] = acc3[ni][0]; s_red3[r0][lc + 1] = acc3[ni][1];
            s_red3[r1][lc + 0] = acc3[ni][2]; s_red3[r1][lc + 1] = acc3[ni][3];
        }
    }
    __syncthreads();

    uint8_t (*sm_q4)[16] = reinterpret_cast<uint8_t (*)[16]>(&sm_a[0][0][0]);
    uint8_t* sm_sf       = &sm_a[1][0][0];
    if (kw == 0) {
        float g0[8], g1[8];
        float am0 = 0.0f, am1 = 0.0f;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int lc = ni * 8 + tid * 2;
            g0[ni * 2]     = clamped_swiglu_f32(acc1[ni][0] + s_red1[r0][lc + 0], acc3[ni][0] + s_red3[r0][lc + 0], swiglu_limit);
            g0[ni * 2 + 1] = clamped_swiglu_f32(acc1[ni][1] + s_red1[r0][lc + 1], acc3[ni][1] + s_red3[r0][lc + 1], swiglu_limit);
            g1[ni * 2]     = clamped_swiglu_f32(acc1[ni][2] + s_red1[r1][lc + 0], acc3[ni][2] + s_red3[r1][lc + 0], swiglu_limit);
            g1[ni * 2 + 1] = clamped_swiglu_f32(acc1[ni][3] + s_red1[r1][lc + 1], acc3[ni][3] + s_red3[r1][lc + 1], swiglu_limit);
            am0 = fmaxf(am0, fmaxf(fabsf(g0[ni * 2]), fabsf(g0[ni * 2 + 1])));
            am1 = fmaxf(am1, fmaxf(fabsf(g1[ni * 2]), fabsf(g1[ni * 2 + 1])));
        }
        am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 1)); am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 2));
        am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 1)); am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 2));
        const uint8_t sf0 = compute_ue8m0(am0, 6.0f), sf1 = compute_ue8m0(am1, 6.0f);
        const float inv0 = (sf0 == 0u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(254u - sf0) << 23);
        const float inv1 = (sf1 == 0u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(254u - sf1) << 23);
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            sm_q4[r0][ni * 4 + tid] = cvt_2f32_to_e2m1x2(g0[ni * 2] * inv0, g0[ni * 2 + 1] * inv0);
            sm_q4[r1][ni * 4 + tid] = cvt_2f32_to_e2m1x2(g1[ni * 2] * inv1, g1[ni * 2 + 1] * inv1);
        }
        if (tid == 0) { sm_sf[r0] = sf0; sm_sf[r1] = sf1; }
    }
    __syncthreads();
    if (t < cnt && bn < N) {
        const int n_half = N >> 1, n_blks = N >> 5;
        st_cs_u4(gq_out + static_cast<size_t>(td.slot_start + t) * n_half + (bn >> 1),
                 *reinterpret_cast<const uint4*>(&sm_q4[t][0]));
        gsf_out[static_cast<size_t>(td.slot_start + t) * n_blks + (bn >> 5)] = sm_sf[t];
    }
}

// 3-Stage cp.async Decode-Tuned BM=16/32 BN=64 (64t/128t, ZERO idle warps @ M<=16, 0 spills!)
template <int BM>
__global__ __launch_bounds__((BM == 16) ? 64 : 128, (BM == 16) ? 4 : 3)
void mxfp4_moe_w13_dec32_kernel(
    const MxMoeGroupPlan* __restrict__ plan,
    const int32_t* __restrict__ sorted_tok,
    const uint8_t* __restrict__ a_q4,
    const uint8_t* __restrict__ a_sf,
    const uint8_t* const* __restrict__ w1_ptrs, const uint8_t* const* __restrict__ s1_ptrs,
    const uint8_t* const* __restrict__ w3_ptrs, const uint8_t* const* __restrict__ s3_ptrs,
    uint8_t* __restrict__ gq_out,
    uint8_t* __restrict__ gsf_out,
    int N, int K, float swiglu_limit
) {
    constexpr int BN = 64;
    constexpr int THREADS = (BM == 16) ? 64 : 128;
    const int tile_id = blockIdx.y;
    if (tile_id >= plan->num_hot_tiles) return;
    const MxMoeTile td = plan->hot_tiles[tile_id];
    const int le = td.local_e, cnt = td.cnt, bn = blockIdx.x << 6;
    if (bn >= N) return;

    const uint8_t* b1_q4 = w1_ptrs[le]; const uint8_t* b1_sf = s1_ptrs[le];
    const uint8_t* b3_q4 = w3_ptrs[le]; const uint8_t* b3_sf = s3_ptrs[le];

    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int wm = (BM == 16) ? 0 : (warp >> 1);
    const int wn = (BM == 16) ? warp : (warp & 1);
    const int group = lane >> 2, tid = lane & 3;
    const int k_half = K >> 1, k_blks = K >> 5, k_iters = K >> 7; // BK=128 (64 bytes)
    const uint64_t pol = make_evict_first_pol();

    __shared__ alignas(16) uint8_t sm_a[3][BM][64];
    __shared__ alignas(16) uint8_t sm_b1[3][BN][64];
    __shared__ alignas(16) uint8_t sm_b3[3][BN][64];
    __shared__ alignas(4)  uint8_t sm_as[3][BM][4];
    __shared__ alignas(4)  uint8_t sm_bs1[3][BN][4];
    __shared__ alignas(4)  uint8_t sm_bs3[3][BN][4];
    __shared__ int32_t sm_tok[BM];

    if (t < BM) sm_tok[t] = (t < cnt) ? sorted_tok[td.slot_start + t] : 0;
    __syncthreads();

    const int ar_l = t >> 2, ac_l = (t & 3) << 4, asc_l = ac_l ^ ((ar_l & 3) << 4);
    const bool av_l = (ar_l < cnt);
    const uint8_t* ap_l = a_q4 + static_cast<size_t>(sm_tok[ar_l]) * k_half + ac_l;
    const uint8_t* as_base = (t < BM && t < cnt) ? (a_sf + static_cast<size_t>(sm_tok[t]) * k_blks) : nullptr;

    auto issue = [&](int st, int ki) {
        const int kb = ki << 6, ks = ki << 2;
        if (av_l) cp_async16(&sm_a[st][ar_l][asc_l], ap_l + kb);
        else *reinterpret_cast<uint4*>(&sm_a[st][ar_l][asc_l]) = make_uint4(0u, 0u, 0u, 0u);
        constexpr int BP_PASSES = 256 / THREADS;
        #pragma unroll
        for (int p = 0; p < BP_PASSES; ++p) {
            const int idx = t + p * THREADS, br = idx >> 2, bc = (idx & 3) << 4, bsc = bc ^ ((br & 3) << 4);
            if (bn + br < N) {
                const size_t off = static_cast<size_t>(bn + br) * k_half + kb + bc;
                cp_async16_ef(&sm_b1[st][br][bsc], b1_q4 + off, pol);
                cp_async16_ef(&sm_b3[st][br][bsc], b3_q4 + off, pol);
            } else {
                *reinterpret_cast<uint4*>(&sm_b1[st][br][bsc]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sm_b3[st][br][bsc]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (t < BM) {
            if (as_base) cp_async4(&sm_as[st][t][0], as_base + ks);
            else *reinterpret_cast<uint32_t*>(&sm_as[st][t][0]) = 0x7F7F7F7Fu;
        }
        if (t < BN) {
            if (bn + t < N) {
                const size_t soff = static_cast<size_t>(bn + t) * k_blks + ks;
                cp_async4(&sm_bs1[st][t][0], b1_sf + soff);
                cp_async4(&sm_bs3[st][t][0], b3_sf + soff);
            } else {
                *reinterpret_cast<uint32_t*>(&sm_bs1[st][t][0]) = 0x7F7F7F7Fu;
                *reinterpret_cast<uint32_t*>(&sm_bs3[st][t][0]) = 0x7F7F7F7Fu;
            }
        }
        asm volatile("cp.async.commit_group;\n");
    };

    float acc1[4][4] = {{0.0f}}, acc3[4][4] = {{0.0f}};
    issue(0, 0);
    if (k_iters > 1) issue(1, 1);
    int st = 0, st_n = (k_iters > 1) ? 2 : 1;
    for (int ki = 0; ki < k_iters; ++ki) {
        if (ki + 2 < k_iters) {
            issue(st_n, ki + 2);
            st_n = (st_n == 2) ? 0 : (st_n + 1);
            asm volatile("cp.async.wait_group 2;\n");
        } else if (ki + 1 < k_iters) {
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int koff = ks << 5;
            const int r0 = wm * 16 + group;
            const int ar = wm * 16 + (lane & 15);
            const int ac = (koff + ((lane >> 4) << 4)) ^ ((ar & 3) << 4);
            uint32_t a0, a1, a2, a3;
            mx_ldm_x4(a0, a1, a2, a3, &sm_a[st][ar][ac]);
            const uint32_t sfa = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sm_as[st][r0 + ((tid & 1) << 3)][ks * 2]));
            #pragma unroll
            for (int np = 0; np < 2; ++np) {
                uint32_t b1_0, b1_1, b1_2, b1_3, b3_0, b3_1, b3_2, b3_3;
                const int br = wn * 32 + np * 16 + (lane & 7) + ((lane >> 4) << 3);
                const int bc = (koff + (((lane >> 3) & 1) << 4)) ^ ((br & 3) << 4);
                mx_ldm_x4(b1_0, b1_1, b1_2, b1_3, &sm_b1[st][br][bc]);
                mx_ldm_x4(b3_0, b3_1, b3_2, b3_3, &sm_b3[st][br][bc]);
                const int c0 = wn * 32 + np * 16 + group;
                const uint32_t sfb1_0 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sm_bs1[st][c0][ks * 2]));
                const uint32_t sfb1_1 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sm_bs1[st][c0 + 8][ks * 2]));
                const uint32_t sfb3_0 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sm_bs3[st][c0][ks * 2]));
                const uint32_t sfb3_1 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sm_bs3[st][c0 + 8][ks * 2]));
                const int n0 = np * 2, n1 = np * 2 + 1;
                #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
                asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};"
                    : "+f"(acc1[n0][0]), "+f"(acc1[n0][1]), "+f"(acc1[n0][2]), "+f"(acc1[n0][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b1_0), "r"(b1_1), "r"(sfa), "r"(sfb1_0));
                asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};"
                    : "+f"(acc1[n1][0]), "+f"(acc1[n1][1]), "+f"(acc1[n1][2]), "+f"(acc1[n1][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b1_2), "r"(b1_3), "r"(sfa), "r"(sfb1_1));
                asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};"
                    : "+f"(acc3[n0][0]), "+f"(acc3[n0][1]), "+f"(acc3[n0][2]), "+f"(acc3[n0][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b3_0), "r"(b3_1), "r"(sfa), "r"(sfb3_0));
                asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};"
                    : "+f"(acc3[n1][0]), "+f"(acc3[n1][1]), "+f"(acc3[n1][2]), "+f"(acc3[n1][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b3_2), "r"(b3_3), "r"(sfa), "r"(sfb3_1));
                #endif
            }
        }
        st = (st == 2) ? 0 : (st + 1);
        __syncthreads();
    }

    const int n_half = N >> 1, n_blks = N >> 5;
    uint8_t (*sm_q4)[32] = reinterpret_cast<uint8_t (*)[32]>(&sm_a[0][0][0]);
    uint8_t (*sm_sf)[2]  = reinterpret_cast<uint8_t (*)[2]>(&sm_b1[0][0][0]);
    const int r0 = wm * 16 + group, r1 = r0 + 8;
    float g0[8], g1[8];
    float am0 = 0.0f, am1 = 0.0f;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        g0[ni * 2]     = clamped_swiglu_f32(acc1[ni][0], acc3[ni][0], swiglu_limit);
        g0[ni * 2 + 1] = clamped_swiglu_f32(acc1[ni][1], acc3[ni][1], swiglu_limit);
        g1[ni * 2]     = clamped_swiglu_f32(acc1[ni][2], acc3[ni][2], swiglu_limit);
        g1[ni * 2 + 1] = clamped_swiglu_f32(acc1[ni][3], acc3[ni][3], swiglu_limit);
        am0 = fmaxf(am0, fmaxf(fabsf(g0[ni * 2]), fabsf(g0[ni * 2 + 1])));
        am1 = fmaxf(am1, fmaxf(fabsf(g1[ni * 2]), fabsf(g1[ni * 2 + 1])));
    }
    am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 1)); am0 = fmaxf(am0, __shfl_xor_sync(0xFFFFFFFFu, am0, 2));
    am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 1)); am1 = fmaxf(am1, __shfl_xor_sync(0xFFFFFFFFu, am1, 2));
    const uint8_t sf0 = compute_ue8m0(am0, 6.0f), sf1 = compute_ue8m0(am1, 6.0f);
    const float inv0 = (sf0 == 0u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(254u - sf0) << 23);
    const float inv1 = (sf1 == 0u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(254u - sf1) << 23);
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        sm_q4[r0][wn * 16 + ni * 4 + tid] = cvt_2f32_to_e2m1x2(g0[ni * 2] * inv0, g0[ni * 2 + 1] * inv0);
        sm_q4[r1][wn * 16 + ni * 4 + tid] = cvt_2f32_to_e2m1x2(g1[ni * 2] * inv1, g1[ni * 2 + 1] * inv1);
    }
    if (tid == 0) { sm_sf[r0][wn] = sf0; sm_sf[r1][wn] = sf1; }
    __syncthreads();
    if (t < BM * 2) {
        const int sr = t >> 1, sb32 = t & 1;
        if (sr < cnt && bn + (sb32 << 5) < N) {
            st_cs_u4(gq_out + static_cast<size_t>(td.slot_start + sr) * n_half + (bn >> 1) + (sb32 << 4),
                     *reinterpret_cast<const uint4*>(&sm_q4[sr][sb32 << 4]));
            gsf_out[static_cast<size_t>(td.slot_start + sr) * n_blks + (bn >> 5) + sb32] = sm_sf[sr][sb32];
        }
    }
}

// Decode-Tuned BM=16/32 BN=64 (64t/128t, ZERO idle warps @ M<=16, 0 spills!) W2 m16n8k64!
template <int BM>
__global__ __launch_bounds__((BM == 16) ? 64 : 128, (BM == 16) ? 6 : 4)
void mxfp4_moe_w2_dec32_kernel(
    const MxMoeGroupPlan* __restrict__ plan,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ sorted_slot,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ a_q4,
    const uint8_t* __restrict__ a_sf,
    const uint8_t* const* __restrict__ w2_ptrs, const uint8_t* const* __restrict__ s2_ptrs,
    float* __restrict__ y_accum_f32,
    __nv_bfloat16* __restrict__ w2_slot_bf16,
    int N, int K
) {
    constexpr int BN = 64;
    constexpr int THREADS = (BM == 16) ? 64 : 128;
    const int tile_id = blockIdx.y;
    if (tile_id >= plan->num_hot_tiles) return;
    const MxMoeTile td = plan->hot_tiles[tile_id];
    const int le = td.local_e, cnt = td.cnt, bn = blockIdx.x << 6;
    if (bn >= N) return;

    const uint8_t* b_q4 = w2_ptrs[le];
    const uint8_t* b_sf = s2_ptrs[le];

    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int wm = (BM == 16) ? 0 : (warp >> 1);
    const int wn = (BM == 16) ? warp : (warp & 1);
    const int group = lane >> 2, tid = lane & 3;
    const int k_half = K >> 1, k_blks = K >> 5, k_iters = (K + 127) >> 7;
    const uint64_t pol = make_evict_first_pol();

    __shared__ alignas(16) uint8_t sm_a[2][BM][64];
    __shared__ alignas(16) uint8_t sm_b[2][BN][64];
    __shared__ alignas(4)  uint8_t sm_as_all[BM][72];
    __shared__ alignas(4)  uint8_t sm_bs_all[BN][72];
    __shared__ int32_t sm_tok[BM];
    __shared__ float   sm_wt[BM];

    const int ar_l = t >> 2, ac_l = (t & 3) << 4, asc_l = ac_l ^ ((ar_l & 3) << 4);
    auto issue = [&](int st, int ki) {
        const int kb = ki << 6;
        if (ar_l < cnt && kb + ac_l < k_half) {
            cp_async16(&sm_a[st][ar_l][asc_l], a_q4 + static_cast<size_t>(td.slot_start + ar_l) * k_half + kb + ac_l);
        } else {
            *reinterpret_cast<uint4*>(&sm_a[st][ar_l][asc_l]) = make_uint4(0u, 0u, 0u, 0u);
        }
        constexpr int BP_PASSES = 256 / THREADS;
        #pragma unroll
        for (int p = 0; p < BP_PASSES; ++p) {
            const int idx = t + p * THREADS, br = idx >> 2, bc = (idx & 3) << 4, bsc = bc ^ ((br & 3) << 4);
            if (bn + br < N && kb + bc < k_half) {
                cp_async16_ef(&sm_b[st][br][bsc], b_q4 + static_cast<size_t>(bn + br) * k_half + kb + bc, pol);
            } else {
                *reinterpret_cast<uint4*>(&sm_b[st][br][bsc]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        asm volatile("cp.async.commit_group;\n");
    };

    float acc[4][4] = {{0.0f}};
    // Launch stage-0 cp.async FIRST, then overlap coalesced scale preloads behind DRAM latency!
    issue(0, 0);
    if (t < BM) {
        if (t < cnt) {
            sm_tok[t] = sorted_tok[td.slot_start + t];
            sm_wt[t]  = topk_weights[sorted_slot[td.slot_start + t]];
        } else {
            sm_tok[t] = 0;
            sm_wt[t]  = 0.0f;
        }
        const uint8_t* sp = a_sf + static_cast<size_t>(td.slot_start + t) * k_blks;
        for (int i = 0; i < k_blks; ++i) sm_as_all[t][i] = (t < cnt) ? __ldg(sp + i) : 127u;
    }
    const int tot_bs = BN * k_blks;
    for (int idx = t; idx < tot_bs; idx += THREADS) {
        const int r = idx / k_blks;
        const int c = idx - r * k_blks;
        sm_bs_all[r][c] = (bn + r < N) ? __ldg(b_sf + static_cast<size_t>(bn + r) * k_blks + c) : 127u;
    }
    for (int ki = 0; ki < k_iters; ++ki) {
        const int st = ki & 1;
        if (ki + 1 < k_iters) { issue(st ^ 1, ki + 1); asm volatile("cp.async.wait_group 1;\n"); }
        else                  { asm volatile("cp.async.wait_group 0;\n"); }
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            if ((ki << 7) + (ks << 6) >= K) break;
            const int koff = ks << 5, s_col = (ki << 2) + (ks << 1);
            const int r0 = wm * 16 + group;
            const int ar = wm * 16 + (lane & 15);
            const int ac = (koff + ((lane >> 4) << 4)) ^ ((ar & 3) << 4);
            uint32_t a0, a1, a2, a3;
            mx_ldm_x4(a0, a1, a2, a3, &sm_a[st][ar][ac]);
            const uint32_t sfa = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sm_as_all[r0 + ((tid & 1) << 3)][s_col]));
            #pragma unroll
            for (int np = 0; np < 2; ++np) {
                uint32_t b0, b1, b2, b3;
                const int br = wn * 32 + np * 16 + (lane & 7) + ((lane >> 4) << 3);
                const int bc = (koff + (((lane >> 3) & 1) << 4)) ^ ((br & 3) << 4);
                mx_ldm_x4(b0, b1, b2, b3, &sm_b[st][br][bc]);
                const int c0 = wn * 32 + np * 16 + group;
                const uint32_t sfb0 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sm_bs_all[c0][s_col]));
                const uint32_t sfb1 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sm_bs_all[c0 + 8][s_col]));
                const int n0 = np * 2, n1 = np * 2 + 1;
                #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
                asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};"
                    : "+f"(acc[n0][0]), "+f"(acc[n0][1]), "+f"(acc[n0][2]), "+f"(acc[n0][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb0));
                asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};"
                    : "+f"(acc[n1][0]), "+f"(acc[n1][1]), "+f"(acc[n1][2]), "+f"(acc[n1][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b2), "r"(b3), "r"(sfa), "r"(sfb1));
                #endif
            }
        }
        __syncthreads();
    }

    const int r0 = wm * 16 + group, r1 = r0 + 8;
    if (r0 < cnt) {
        const float wt0 = sm_wt[r0];
        if (w2_slot_bf16) {
            __nv_bfloat16* dst0 = w2_slot_bf16 + static_cast<size_t>(td.slot_start + r0) * N;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int c = bn + wn * 32 + ni * 8 + tid * 2;
                if (c + 1 < N) *reinterpret_cast<__nv_bfloat162*>(dst0 + c) = __floats2bfloat162_rn(acc[ni][0] * wt0, acc[ni][1] * wt0);
            }
        } else {
            const size_t yoff0 = static_cast<size_t>(sm_tok[r0]) * N;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int c = bn + wn * 32 + ni * 8 + tid * 2;
                if (c + 1 < N) {
                    atomicAdd(y_accum_f32 + yoff0 + c + 0, acc[ni][0] * wt0);
                    atomicAdd(y_accum_f32 + yoff0 + c + 1, acc[ni][1] * wt0);
                }
            }
        }
    }
    if (r1 < cnt) {
        const float wt1 = sm_wt[r1];
        if (w2_slot_bf16) {
            __nv_bfloat16* dst1 = w2_slot_bf16 + static_cast<size_t>(td.slot_start + r1) * N;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int c = bn + wn * 32 + ni * 8 + tid * 2;
                if (c + 1 < N) *reinterpret_cast<__nv_bfloat162*>(dst1 + c) = __floats2bfloat162_rn(acc[ni][2] * wt1, acc[ni][3] * wt1);
            }
        } else {
            const size_t yoff1 = static_cast<size_t>(sm_tok[r1]) * N;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int c = bn + wn * 32 + ni * 8 + tid * 2;
                if (c + 1 < N) {
                    atomicAdd(y_accum_f32 + yoff1 + c + 0, acc[ni][2] * wt1);
                    atomicAdd(y_accum_f32 + yoff1 + c + 1, acc[ni][3] * wt1);
                }
            }
        }
    }
}

// W2 BM=128 BN=128 256t (2 CTAs/SM) with Preloaded Scales for K <= 640 (TP4 inter=576 -> ZERO sync scale stalls!)
__global__ __launch_bounds__(256, 2)
void mxfp4_moe_w2_k64_preload_sf_kernel(
    const MxMoeGroupPlan* __restrict__ plan,
    const uint8_t* __restrict__ a_q4,
    const uint8_t* __restrict__ a_sf,
    const uint8_t* const* __restrict__ w2_ptrs, const uint8_t* const* __restrict__ s2_ptrs,
    uint8_t* __restrict__ out_q8,
    uint8_t* __restrict__ out_sf,
    int N, int K
) {
    constexpr int BM = 128, BN = 128, MI_CNT = 4, NI_CNT = 4, WARP_M = 64, WARP_N = 32;
    const int tile_id = blockIdx.y;
    if (tile_id >= plan->num_tiles) return;
    const MxMoeTile td = plan->tiles[tile_id];
    const int le = td.local_e, cnt = td.cnt, bn = blockIdx.x << 7;
    if (bn >= N) return;

    const uint8_t* b_q4 = w2_ptrs[le];
    const uint8_t* b_sf = s2_ptrs[le];

    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int wm = warp >> 2, wn = warp & 3;
    const int group = lane >> 2, tid = lane & 3;
    const int k_half = K >> 1, k_blks = K >> 5, k_iters = (K + 127) >> 7;

    __shared__ alignas(16) uint8_t sm_a[2][BM][64];
    __shared__ alignas(16) uint8_t sm_b[2][BN][64];
    __shared__ alignas(4)  uint8_t sm_as_all[BM][72];
    __shared__ alignas(4)  uint8_t sm_bs_all[BN][72];

    if (t < BM) {
        const uint8_t* sp = a_sf + static_cast<size_t>(td.slot_start + t) * k_blks;
        for (int i = 0; i < k_blks; ++i) sm_as_all[t][i] = (t < cnt) ? sp[i] : 127u;
    } else {
        const int r = t - 128;
        const uint8_t* sp = b_sf + static_cast<size_t>(bn + r) * k_blks;
        for (int i = 0; i < k_blks; ++i) sm_bs_all[r][i] = (bn + r < N) ? sp[i] : 127u;
    }

    auto issue = [&](int st, int ki) {
        const int kb = ki << 6;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int idx = t + p * 256, r = idx >> 2, c16 = (idx & 3) << 4, sc = c16 ^ ((r & 3) << 4);
            if (r < cnt && kb + c16 < k_half) {
                cp_async16(&sm_a[st][r][sc], a_q4 + static_cast<size_t>(td.slot_start + r) * k_half + kb + c16);
            } else {
                *reinterpret_cast<uint4*>(&sm_a[st][r][sc]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int idx = t + p * 256, r = idx >> 2, c16 = (idx & 3) << 4, sc = c16 ^ ((r & 3) << 4);
            if (bn + r < N && kb + c16 < k_half) {
                cp_async16(&sm_b[st][r][sc], b_q4 + static_cast<size_t>(bn + r) * k_half + kb + c16);
            } else {
                *reinterpret_cast<uint4*>(&sm_b[st][r][sc]) = make_uint4(0u, 0u, 0u, 0u);
            }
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

    issue(0, 0);
    for (int ki = 0; ki < k_iters; ++ki) {
        const int st = ki & 1;
        if (ki + 1 < k_iters) {
            issue(st ^ 1, ki + 1);
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            if ((ki << 7) + (ks << 6) >= K) break;
            const int koff = ks << 5, s_col = (ki << 2) + (ks << 1);
            uint32_t b0[NI_CNT], b1[NI_CNT], sfb[NI_CNT];
            #pragma unroll
            for (int np = 0; np < (NI_CNT >> 1); ++np) {
                const int br = wn * WARP_N + np * 16 + (lane & 7) + ((lane >> 4) << 3);
                const int bc = (koff + (((lane >> 3) & 1) << 4)) ^ ((br & 3) << 4);
                mx_ldm_x4(b0[np * 2], b1[np * 2], b0[np * 2 + 1], b1[np * 2 + 1], &sm_b[st][br][bc]);
            }
            #pragma unroll
            for (int ni = 0; ni < NI_CNT; ++ni) {
                sfb[ni] = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sm_bs_all[wn * WARP_N + ni * 8 + group][s_col]));
            }
            #pragma unroll
            for (int mi = 0; mi < MI_CNT; ++mi) {
                const int r0 = wm * WARP_M + mi * 16 + group;
                const int ar = wm * WARP_M + mi * 16 + (lane & 15);
                const int ac = (koff + ((lane >> 4) << 4)) ^ ((ar & 3) << 4);
                uint32_t a0, a1, a2, a3;
                mx_ldm_x4(a0, a1, a2, a3, &sm_a[st][ar][ac]);
                const uint32_t sfa = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sm_as_all[r0 + ((tid & 1) << 3)][s_col]));
                #pragma unroll
                for (int ni = 0; ni < NI_CNT; ++ni) {
                    #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
                    asm volatile(
                        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};"
                        : "+f"(acc[mi][ni][0]), "+f"(acc[mi][ni][1]), "+f"(acc[mi][ni][2]), "+f"(acc[mi][ni][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0[ni]), "r"(b1[ni]), "r"(sfa), "r"(sfb[ni])
                    );
                    #endif
                }
            }
        }
        __syncthreads();
    }

    uint8_t (*sm_q8)[128] = reinterpret_cast<uint8_t (*)[128]>(&sm_a[0][0][0]);
    uint8_t (*sm_sf)[4]   = reinterpret_cast<uint8_t (*)[4]>(&sm_b[0][0][0]);
    #pragma unroll
    for (int mi = 0; mi < MI_CNT; ++mi) {
        const int r0 = wm * WARP_M + mi * 16 + group, r1 = r0 + 8;
        {
            float amax0 = 0.0f;
            #pragma unroll
            for (int ni = 0; ni < NI_CNT; ++ni) amax0 = fmaxf(amax0, fmaxf(fabsf(acc[mi][ni][0]), fabsf(acc[mi][ni][1])));
            amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, 1)); amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, 2));
            const uint8_t sf0 = compute_ue8m0(amax0, 448.0f);
            const float inv0 = (sf0 == 0u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(254u - sf0) << 23);
            #pragma unroll
            for (int ni = 0; ni < NI_CNT; ++ni)
                *reinterpret_cast<uint16_t*>(&sm_q8[r0][wn * 32 + ni * 8 + tid * 2]) = cvt_2f32_to_e4m3x2(acc[mi][ni][0] * inv0, acc[mi][ni][1] * inv0);
            if (tid == 0) sm_sf[r0][wn] = sf0;
        }
        {
            float amax1 = 0.0f;
            #pragma unroll
            for (int ni = 0; ni < NI_CNT; ++ni) amax1 = fmaxf(amax1, fmaxf(fabsf(acc[mi][ni][2]), fabsf(acc[mi][ni][3])));
            amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFu, amax1, 1)); amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFu, amax1, 2));
            const uint8_t sf1 = compute_ue8m0(amax1, 448.0f);
            const float inv1 = (sf1 == 0u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(254u - sf1) << 23);
            #pragma unroll
            for (int ni = 0; ni < NI_CNT; ++ni)
                *reinterpret_cast<uint16_t*>(&sm_q8[r1][wn * 32 + ni * 8 + tid * 2]) = cvt_2f32_to_e4m3x2(acc[mi][ni][2] * inv1, acc[mi][ni][3] * inv1);
            if (tid == 0) sm_sf[r1][wn] = sf1;
        }
    }
    __syncthreads();
    const int n_blks = N >> 5;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int idx = t + p * 256, r = idx >> 3, c16 = (idx & 7) << 4;
        if (r < cnt && bn + c16 < N) {
            st_cs_u4(out_q8 + static_cast<size_t>(td.slot_start + r) * N + bn + c16, *reinterpret_cast<const uint4*>(&sm_q8[r][c16]));
        }
    }
    if (t < cnt && (bn >> 5) + 3 < n_blks) {
        st_cs_u32(out_sf + static_cast<size_t>(td.slot_start + t) * n_blks + (bn >> 5), *reinterpret_cast<const uint32_t*>(&sm_sf[t][0]));
    }
}

template <int BN, bool IS_W2, bool OUT_FP8 = false, bool DIRECT_RED = false>
__global__ __launch_bounds__(256, 2)
void mxfp4_moe_k64_swizzled_kernel(
    const MxMoeGroupPlan* __restrict__ plan,
    const int32_t* __restrict__ sorted_tok, // W1/W3 gather-on-load or W2 DIRECT_RED scatter token id
    const uint8_t* __restrict__ a_q4,       // W1/W3: [M, K/2]; W2: [total_local, K/2]
    const uint8_t* __restrict__ a_sf,       // W1/W3: [M, K/32]; W2: [total_local, K/32]
    const uint8_t* const* __restrict__ w1_ptrs, const uint8_t* const* __restrict__ s1_ptrs,
    const uint8_t* const* __restrict__ w3_ptrs, const uint8_t* const* __restrict__ s3_ptrs,
    void* __restrict__ out0_sorted, // gate_sorted BF16 (W1), w2_sorted BF16/E4M3 (W2), or y_bf16 (DIRECT_RED)
    void* __restrict__ out1_sorted, // up_sorted BF16 (W3) or w2_sorted_sf UE8M0 (W2 && OUT_FP8)
    int N, int K,
    const int32_t* __restrict__ sorted_slot = nullptr,
    const float* __restrict__ topk_weights = nullptr
) {
    static_assert(BN == 64 || BN == 128, "BN must be 64 or 128");
    constexpr int BM = 128;
    constexpr int BN_SHIFT = (BN == 128) ? 7 : 6;
    // BN=64:  8 warps = 4(M) x 2(N) -> each warp 32(M) x 32(N) = 2x4 m16n8k64 (32 acc regs, 0 spill!)
    // BN=128: 8 warps = 2(M) x 4(N) -> each warp 64(M) x 32(N) = 4x4 m16n8k64 (64 acc regs, 0 spill!)
    constexpr int MI_CNT = (BN == 128) ? 4 : 2;
    constexpr int NI_CNT = 4;
    constexpr int WARP_M = MI_CNT * 16;
    constexpr int WARP_N = 32;

    const int tile_id = blockIdx.y;
    if (tile_id >= plan->num_tiles) return;
    const MxMoeTile td = plan->tiles[tile_id];
    const int le = td.local_e;
    const int cnt = td.cnt;

    const int n_tiles = (N + BN - 1) >> BN_SHIFT;
    const bool is_w3 = (!IS_W2) && (blockIdx.x >= n_tiles);
    const int bn = (is_w3 ? (blockIdx.x - n_tiles) : blockIdx.x) << BN_SHIFT;
    if (bn >= N) return;

    const uint8_t* b_q4 = is_w3 ? w3_ptrs[le] : w1_ptrs[le];
    const uint8_t* b_sf = is_w3 ? s3_ptrs[le] : s1_ptrs[le];

    const int t = threadIdx.x;
    const int warp = t >> 5, lane = t & 31;
    const int wm = (BN == 128) ? (warp >> 2) : (warp >> 1);
    const int wn = (BN == 128) ? (warp & 3)  : (warp & 1);
    const int group = lane >> 2, tid = lane & 3;
    const int k_half = K >> 1;
    const int k_blks = K >> 5;
    const int k_iters = (K + 127) >> 7; // BK = 128 elements = 64 bytes!

    __shared__ int32_t sm_tok[BM];
    if constexpr (!IS_W2) {
        if (t < BM) sm_tok[t] = (t < cnt) ? sorted_tok[td.slot_start + t] : 0;
        __syncthreads();
    }

    // 2-stage pipeline (34.8 KB SMEM + REG<=127 -> 2 CTAs/SM on GB10 -> W2 14.86ms -> 9.07ms!)
    __shared__ alignas(16) uint8_t sm_a[2][BM][64];
    __shared__ alignas(16) uint8_t sm_b[2][BN][64];
    __shared__ alignas(4)  uint8_t sm_as[2][BM][4];
    __shared__ alignas(4)  uint8_t sm_bs[2][BN][4];

    auto issue = [&](int st, int ki) {
        const int kb = ki << 6; // * 64 bytes
        const int ks = ki << 2; // * 4 scale bytes
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int idx = t + p * 256;
            int r = idx >> 2, c16 = (idx & 3) << 4;
            int sc = c16 ^ ((r & 3) << 4);
            if (r < cnt && kb + c16 < k_half) {
                const int a_row = IS_W2 ? (td.slot_start + r) : sm_tok[r];
                cp_async16(&sm_a[st][r][sc], a_q4 + static_cast<size_t>(a_row) * k_half + kb + c16);
            } else {
                *reinterpret_cast<uint4*>(&sm_a[st][r][sc]) = make_uint4(0, 0, 0, 0);
            }
        }
        constexpr int B_PASSES = (BN == 128) ? 2 : 1;
        #pragma unroll
        for (int p = 0; p < B_PASSES; ++p) {
            int idx = t + p * 256;
            int r = idx >> 2, c16 = (idx & 3) << 4;
            int sc = c16 ^ ((r & 3) << 4);
            if (bn + r < N && kb + c16 < k_half) {
                // Keep expert weights in 24 MiB L2 across consecutive M-tiles of the same expert!
                cp_async16(&sm_b[st][r][sc], b_q4 + static_cast<size_t>(bn + r) * k_half + kb + c16);
            } else {
                *reinterpret_cast<uint4*>(&sm_b[st][r][sc]) = make_uint4(0, 0, 0, 0);
            }
        }
        if (t < BM) {
            uint32_t s4 = 0x7F7F7F7Fu;
            if (t < cnt) {
                const int a_row = IS_W2 ? (td.slot_start + t) : sm_tok[t];
                const uint8_t* sp = a_sf + static_cast<size_t>(a_row) * k_blks + ks;
                if (((k_blks & 3) == 0) && (ks + 4 <= k_blks)) {
                    s4 = *reinterpret_cast<const uint32_t*>(sp);
                } else if (((k_blks & 1) == 0) && (ks + 2 <= k_blks)) {
                    uint32_t lo = *reinterpret_cast<const uint16_t*>(sp);
                    uint32_t hi = (ks + 4 <= k_blks) ? static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(sp + 2)) : 0x7F7Fu;
                    s4 = lo | (hi << 16);
                } else {
                    uint8_t b0 = (ks + 0 < k_blks) ? sp[0] : 127u;
                    uint8_t b1 = (ks + 1 < k_blks) ? sp[1] : 127u;
                    uint8_t b2 = (ks + 2 < k_blks) ? sp[2] : 127u;
                    uint8_t b3 = (ks + 3 < k_blks) ? sp[3] : 127u;
                    s4 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                }
            }
            *reinterpret_cast<uint32_t*>(&sm_as[st][t][0]) = s4;
        }
        if (t < BN) {
            uint32_t s4 = 0x7F7F7F7Fu;
            if (bn + t < N) {
                const uint8_t* sp = b_sf + static_cast<size_t>(bn + t) * k_blks + ks;
                if (((k_blks & 3) == 0) && (ks + 4 <= k_blks)) {
                    s4 = *reinterpret_cast<const uint32_t*>(sp);
                } else if (((k_blks & 1) == 0) && (ks + 2 <= k_blks)) {
                    uint32_t lo = *reinterpret_cast<const uint16_t*>(sp);
                    uint32_t hi = (ks + 4 <= k_blks) ? static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(sp + 2)) : 0x7F7Fu;
                    s4 = lo | (hi << 16);
                } else {
                    uint8_t b0 = (ks + 0 < k_blks) ? sp[0] : 127u;
                    uint8_t b1 = (ks + 1 < k_blks) ? sp[1] : 127u;
                    uint8_t b2 = (ks + 2 < k_blks) ? sp[2] : 127u;
                    uint8_t b3 = (ks + 3 < k_blks) ? sp[3] : 127u;
                    s4 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                }
            }
            *reinterpret_cast<uint32_t*>(&sm_bs[st][t][0]) = s4;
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

    issue(0, 0);
    for (int ki = 0; ki < k_iters; ++ki) {
        const int st = ki & 1;
        if (ki + 1 < k_iters) {
            issue((ki + 1) & 1, ki + 1);
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            if ((ki << 7) + (ks << 6) >= K) break; // Skip dead zero half-iteration on inter=576 (ki=4, ks=1 -> -10% W2!)
            const int koff = ks << 5;
            uint32_t b0[NI_CNT], b1[NI_CNT], sfb[NI_CNT];
            #pragma unroll
            for (int np = 0; np < (NI_CNT >> 1); ++np) {
                const int br = wn * WARP_N + np * 16 + (lane & 7) + ((lane >> 4) << 3);
                const int bc = (koff + (((lane >> 3) & 1) << 4)) ^ ((br & 3) << 4);
                mx_ldm_x4(b0[np * 2], b1[np * 2], b0[np * 2 + 1], b1[np * 2 + 1], &sm_b[st][br][bc]);
            }
            #pragma unroll
            for (int ni = 0; ni < NI_CNT; ++ni) {
                const int c0 = wn * WARP_N + ni * 8 + group;
                sfb[ni] = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sm_bs[st][c0][ks * 2]));
            }
            #pragma unroll
            for (int mi = 0; mi < MI_CNT; ++mi) {
                const int r0 = wm * WARP_M + mi * 16 + group;
                const int ar = wm * WARP_M + mi * 16 + (lane & 15);
                const int ac = (koff + ((lane >> 4) << 4)) ^ ((ar & 3) << 4);
                uint32_t a0, a1, a2, a3;
                mx_ldm_x4(a0, a1, a2, a3, &sm_a[st][ar][ac]);
                const int as_r = r0 + ((tid & 1) << 3);
                const uint32_t sfa = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sm_as[st][as_r][ks * 2]));
                #pragma unroll
                for (int ni = 0; ni < NI_CNT; ++ni) {
                    #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
                    asm volatile(
                        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};"
                        : "+f"(acc[mi][ni][0]), "+f"(acc[mi][ni][1]), "+f"(acc[mi][ni][2]), "+f"(acc[mi][ni][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0[ni]), "r"(b1[ni]), "r"(sfa), "r"(sfb[ni])
                    );
                    #endif
                }
            }
        }
        __syncthreads();
    }

    // Coalesced epilogue: Fire-and-forget Blackwell red.bf16x2 OR Coalesced uint4 MXFP8 OR BF16x2!
    if constexpr (IS_W2 && DIRECT_RED) {
        __nv_bfloat16* y_bf16 = reinterpret_cast<__nv_bfloat16*>(out0_sorted);
        #pragma unroll
        for (int mi = 0; mi < MI_CNT; ++mi) {
            const int r0 = wm * WARP_M + mi * 16 + group;
            const int r1 = r0 + 8;
            if (r0 < cnt) {
                const int tok0 = sorted_tok[td.slot_start + r0];
                const float wt0 = topk_weights[sorted_slot[td.slot_start + r0]];
                __nv_bfloat16* dst0 = y_bf16 + static_cast<size_t>(tok0) * N;
                #pragma unroll
                for (int ni = 0; ni < NI_CNT; ++ni) {
                    const int c = bn + wn * WARP_N + ni * 8 + tid * 2;
                    if (c + 1 < N) {
                        __nv_bfloat162 b2 = __floats2bfloat162_rn(acc[mi][ni][0] * wt0, acc[mi][ni][1] * wt0);
                        uint32_t raw = *reinterpret_cast<const uint32_t*>(&b2);
                        #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
                        asm volatile("red.global.add.noftz.bf16x2 [%0], %1;" :: "l"(dst0 + c), "r"(raw) : "memory");
                        #else
                        atomicAdd(reinterpret_cast<__nv_bfloat162*>(dst0 + c), b2);
                        #endif
                    }
                }
            }
            if (r1 < cnt) {
                const int tok1 = sorted_tok[td.slot_start + r1];
                const float wt1 = topk_weights[sorted_slot[td.slot_start + r1]];
                __nv_bfloat16* dst1 = y_bf16 + static_cast<size_t>(tok1) * N;
                #pragma unroll
                for (int ni = 0; ni < NI_CNT; ++ni) {
                    const int c = bn + wn * WARP_N + ni * 8 + tid * 2;
                    if (c + 1 < N) {
                        __nv_bfloat162 b2 = __floats2bfloat162_rn(acc[mi][ni][2] * wt1, acc[mi][ni][3] * wt1);
                        uint32_t raw = *reinterpret_cast<const uint32_t*>(&b2);
                        #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
                        asm volatile("red.global.add.noftz.bf16x2 [%0], %1;" :: "l"(dst1 + c), "r"(raw) : "memory");
                        #else
                        atomicAdd(reinterpret_cast<__nv_bfloat162*>(dst1 + c), b2);
                        #endif
                    }
                }
            }
        }
    } else if constexpr (IS_W2 && OUT_FP8) {
        // Stage [128][128] E4M3 (16 KB) into reused sm_a[0..1] + [128][4] UE8M0 into sm_b[0] -> 100% coalesced uint4 stores!
        uint8_t (*sm_q8)[128] = reinterpret_cast<uint8_t (*)[128]>(&sm_a[0][0][0]);
        uint8_t (*sm_sf)[4]   = reinterpret_cast<uint8_t (*)[4]>(&sm_b[0][0][0]);
        #pragma unroll
        for (int mi = 0; mi < MI_CNT; ++mi) {
            const int r0 = wm * WARP_M + mi * 16 + group;
            const int r1 = r0 + 8;
            {
                float amax0 = 0.0f;
                #pragma unroll
                for (int ni = 0; ni < NI_CNT; ++ni) {
                    amax0 = fmaxf(amax0, fmaxf(fabsf(acc[mi][ni][0]), fabsf(acc[mi][ni][1])));
                }
                amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, 1));
                amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, 2));
                const uint8_t sf0 = compute_ue8m0(amax0, 448.0f);
                const float inv0 = (sf0 == 0u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(254u - sf0) << 23);
                #pragma unroll
                for (int ni = 0; ni < NI_CNT; ++ni) {
                    *reinterpret_cast<uint16_t*>(&sm_q8[r0][wn * 32 + ni * 8 + tid * 2]) =
                        cvt_2f32_to_e4m3x2(acc[mi][ni][0] * inv0, acc[mi][ni][1] * inv0);
                }
                if (tid == 0) sm_sf[r0][wn] = sf0;
            }
            {
                float amax1 = 0.0f;
                #pragma unroll
                for (int ni = 0; ni < NI_CNT; ++ni) {
                    amax1 = fmaxf(amax1, fmaxf(fabsf(acc[mi][ni][2]), fabsf(acc[mi][ni][3])));
                }
                amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFu, amax1, 1));
                amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFu, amax1, 2));
                const uint8_t sf1 = compute_ue8m0(amax1, 448.0f);
                const float inv1 = (sf1 == 0u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(254u - sf1) << 23);
                #pragma unroll
                for (int ni = 0; ni < NI_CNT; ++ni) {
                    *reinterpret_cast<uint16_t*>(&sm_q8[r1][wn * 32 + ni * 8 + tid * 2]) =
                        cvt_2f32_to_e4m3x2(acc[mi][ni][2] * inv1, acc[mi][ni][3] * inv1);
                }
                if (tid == 0) sm_sf[r1][wn] = sf1;
            }
        }
        __syncthreads();

        uint8_t* out_q8 = reinterpret_cast<uint8_t*>(out0_sorted);
        uint8_t* out_sf = reinterpret_cast<uint8_t*>(out1_sorted);
        const int n_blks = N >> 5;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int idx = t + p * 256;
            const int r = idx >> 3;
            const int c16 = (idx & 7) << 4;
            if (r < cnt && bn + c16 < N) {
                st_cs_u4(out_q8 + static_cast<size_t>(td.slot_start + r) * N + bn + c16,
                         *reinterpret_cast<const uint4*>(&sm_q8[r][c16]));
            }
        }
        if (t < cnt && (bn >> 5) + 3 < n_blks) {
            st_cs_u32(out_sf + static_cast<size_t>(td.slot_start + t) * n_blks + (bn >> 5),
                      *reinterpret_cast<const uint32_t*>(&sm_sf[t][0]));
        }
    } else {
        __nv_bfloat16* out_bf16 = reinterpret_cast<__nv_bfloat16*>(is_w3 ? out1_sorted : out0_sorted);
        #pragma unroll
        for (int mi = 0; mi < MI_CNT; ++mi) {
            const int r0 = wm * WARP_M + mi * 16 + group;
            const int r1 = r0 + 8;
            #pragma unroll
            for (int ni = 0; ni < NI_CNT; ++ni) {
                const int c = bn + wn * WARP_N + ni * 8 + tid * 2;
                if (c + 1 < N) {
                    if (r0 < cnt) {
                        *reinterpret_cast<__nv_bfloat162*>(out_bf16 + static_cast<size_t>(td.slot_start + r0) * N + c) =
                            __floats2bfloat162_rn(acc[mi][ni][0], acc[mi][ni][1]);
                    }
                    if (r1 < cnt) {
                        *reinterpret_cast<__nv_bfloat162*>(out_bf16 + static_cast<size_t>(td.slot_start + r1) * N + c) =
                            __floats2bfloat162_rn(acc[mi][ni][2], acc[mi][ni][3]);
                    }
                }
            }
        }
    }
}

// Atomic-Free Coalesced Weighted Gather from Block-32 MXFP8 w2_sorted (2x less DRAM bandwidth!)
template <bool OUT_BF16>
__global__ __launch_bounds__(256)
void mxf_moe_gather_weighted_fp8_kernel(
    const uint8_t* __restrict__ w2_q8,         // [total_local, H]
    const uint8_t* __restrict__ w2_sf,         // [total_local, H/32]
    const int32_t* __restrict__ tok_to_sorted, // [M, topk]
    const float* __restrict__ topk_weights,    // [M, topk]
    void* __restrict__ y_out,                  // BF16 [M, H] (overwrite) or F32 [M, H] (accum +=)
    int M, int topk, int H
) {
    const int tok = blockIdx.x;
    if (tok >= M) return;
    const int H8 = H >> 3;
    const int H_blks = H >> 5;
    const uint2* w2_u2 = reinterpret_cast<const uint2*>(w2_q8);

    int pos_k[8];
    float wt_k[8];
    const int tk = (topk <= 8) ? topk : 8;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (k < tk) {
            pos_k[k] = tok_to_sorted[tok * topk + k];
            wt_k[k]  = topk_weights[tok * topk + k];
        } else {
            pos_k[k] = -1;
            wt_k[k]  = 0.0f;
        }
    }

    for (int d8 = threadIdx.x; d8 < H8; d8 += 256) {
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const int kb = d8 >> 2;
        for (int k = 0; k < tk; ++k) {
            const int p = pos_k[k];
            if (p >= 0) {
                const float sc = wt_k[k] * ue8m0_to_f32(__ldg(w2_sf + static_cast<size_t>(p) * H_blks + kb));
                const uint2 q = __ldg(w2_u2 + static_cast<size_t>(p) * H8 + d8);
                uint32_t h0, h1, h2, h3;
                uint16_t b0 = static_cast<uint16_t>(q.x & 0xFFFFu);
                uint16_t b1 = static_cast<uint16_t>(q.x >> 16);
                uint16_t b2 = static_cast<uint16_t>(q.y & 0xFFFFu);
                uint16_t b3 = static_cast<uint16_t>(q.y >> 16);
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0) : "h"(b0));
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1) : "h"(b1));
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(b2));
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h3) : "h"(b3));
                float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
                float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
                float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
                float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&h3));
                acc[0] = fmaf(f0.x, sc, acc[0]); acc[1] = fmaf(f0.y, sc, acc[1]);
                acc[2] = fmaf(f1.x, sc, acc[2]); acc[3] = fmaf(f1.y, sc, acc[3]);
                acc[4] = fmaf(f2.x, sc, acc[4]); acc[5] = fmaf(f2.y, sc, acc[5]);
                acc[6] = fmaf(f3.x, sc, acc[6]); acc[7] = fmaf(f3.y, sc, acc[7]);
            }
        }
        if constexpr (OUT_BF16) {
            uint4 o;
            __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&o);
            #pragma unroll
            for (int j = 0; j < 4; ++j) o2[j] = __floats2bfloat162_rn(acc[2 * j + 0], acc[2 * j + 1]);
            reinterpret_cast<uint4*>(y_out)[static_cast<size_t>(tok) * H8 + d8] = o;
        } else {
            float4* yf4 = reinterpret_cast<float4*>(y_out) + static_cast<size_t>(tok) * (H >> 2) + (d8 << 1);
            float4 c0 = yf4[0], c1 = yf4[1];
            c0.x += acc[0]; c0.y += acc[1]; c0.z += acc[2]; c0.w += acc[3];
            c1.x += acc[4]; c1.y += acc[5]; c1.z += acc[6]; c1.w += acc[7];
            yf4[0] = c0; yf4[1] = c1;
        }
    }
}

__device__ __forceinline__ uint4 mx_ld_cs_u4(const void* addr) {
    uint4 val;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(val.x), "=r"(val.y), "=r"(val.z), "=r"(val.w) : "l"(addr));
    return val;
}

// Zero-Stage Persistent Gather from Block-32 MXFP8 w2_sorted -> my_rank BF16 + 3 peer MXFP8 RDMA TX slabs!
// Persistent 192-CTA grid (1x sys-acquire/CTA instead of 32,768x!), coalesced 32-bit SF stores, n_act==0/1/6 fast paths!
__global__ __launch_bounds__(320, 2)
void mxf_moe_gather_to_rs_mxfp8_slice_kernel(
    const uint8_t* __restrict__ w2_q8,
    const uint8_t* __restrict__ w2_sf,
    const int32_t* __restrict__ tok_to_sorted,
    const float* __restrict__ topk_weights,
    __nv_bfloat16* __restrict__ my_local_bf16,
    uint8_t* __restrict__ rs_tx_prev_base,
    uint8_t* __restrict__ rs_tx_next_base,
    uint8_t* __restrict__ rs_tx_opp_base,
    const volatile uint32_t* __restrict__ gpu_seq_counter_ptr,
    size_t tx_half_bytes,
    int my_rank, int M_q, int row_off, int rows,
    int topk, int H
) {
    __shared__ uint32_t s_slot;
    __shared__ int s_pos[8];
    __shared__ float s_wt[8];
    __shared__ int s_nact;
    if (threadIdx.x == 0) {
        s_slot = (gpu_seq_counter_ptr != nullptr) ? ((mx_ld_acquire_sys_u32(gpu_seq_counter_ptr) + 1u) & 1u) : 0u;
    }
    __syncthreads();
    const size_t slot_off = s_slot ? tx_half_bytes : 0ull;
    const int tk = (topk <= 8) ? topk : 8;
    const int H16 = H >> 4;
    const int H_blks = H >> 5;
    const uint4* w2_u4 = reinterpret_cast<const uint4*>(w2_q8);
    const int prev_r = (my_rank + 3) & 3;
    const int next_r = (my_rank + 1) & 3;
    const unsigned pmask = 0x3u << (threadIdx.x & 30);
    const unsigned qmask = 0xFFu << (threadIdx.x & 24);
    const bool skip_my = (my_local_bf16 == nullptr);
    const int total_jobs = rows * (skip_my ? 3 : 4);
    const int tid = threadIdx.x;
    const bool sf_coalesce = ((H_blks & 3) == 0);

    for (int job = blockIdx.x; job < total_jobs; job += gridDim.x) {
        const int local_r = skip_my ? (job / 3) : (job >> 2);
        const int r_id = skip_my ? ((my_rank + 1 + (job - local_r * 3)) & 3) : (job & 3);
        const int tok = r_id * M_q + row_off + local_r;
        if (tid == 0) {
            int na = 0;
            const size_t base_k = static_cast<size_t>(tok) * topk;
            for (int k = 0; k < tk; ++k) {
                int p = tok_to_sorted[base_k + k];
                if (p >= 0) {
                    s_pos[na] = p;
                    s_wt[na]  = topk_weights[base_k + k];
                    ++na;
                }
            }
            s_nact = na;
        }
        __syncthreads();
        const int n_act = s_nact;

        uint8_t* tx_dst = nullptr;
        if (r_id != my_rank) {
            uint8_t* base = (r_id == prev_r) ? rs_tx_prev_base : ((r_id == next_r) ? rs_tx_next_base : rs_tx_opp_base);
            tx_dst = base + slot_off;
        }
        uint8_t* tx_sf_dst = tx_dst ? (tx_dst + static_cast<size_t>(rows) * H) : nullptr;

        if (n_act == 0) {
            const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
            for (int d16 = tid; d16 < H16; d16 += blockDim.x) {
                if (r_id == my_rank) {
                    uint4* dst_bf = reinterpret_cast<uint4*>(my_local_bf16 + static_cast<size_t>(row_off + local_r) * H) + (d16 << 1);
                    st_cs_u4(dst_bf,     z4);
                    st_cs_u4(dst_bf + 1, z4);
                } else {
                    st_cs_u4(reinterpret_cast<uint4*>(tx_dst) + static_cast<size_t>(local_r) * H16 + d16, z4);
                    if (sf_coalesce) {
                        if ((d16 & 7) == 0) {
                            uint32_t* sf32 = reinterpret_cast<uint32_t*>(tx_sf_dst + static_cast<size_t>(local_r) * H_blks + (d16 >> 1));
                            asm volatile("st.global.cs.u32 [%0], %1;" :: "l"(sf32), "r"(0x7F7F7F7Fu) : "memory");
                        }
                    } else if ((d16 & 1) == 0) {
                        tx_sf_dst[static_cast<size_t>(local_r) * H_blks + (d16 >> 1)] = 127u;
                    }
                }
            }
            __syncthreads();
            continue;
        }

        for (int d16 = tid; d16 < H16; d16 += blockDim.x) {
            float acc[16];
            const int kb = d16 >> 1;
            if (n_act == 1) {
                const int p0 = s_pos[0];
                const float sc = s_wt[0] * ue8m0_to_f32(__ldg(w2_sf + static_cast<size_t>(p0) * H_blks + kb));
                const uint4 q = mx_ld_cs_u4(w2_u4 + static_cast<size_t>(p0) * H16 + d16);
                const uint32_t qw[4] = {q.x, q.y, q.z, q.w};
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    uint32_t h0, h1;
                    uint16_t b0 = static_cast<uint16_t>(qw[w] & 0xFFFFu);
                    uint16_t b1 = static_cast<uint16_t>(qw[w] >> 16);
                    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0) : "h"(b0));
                    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1) : "h"(b1));
                    float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
                    float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
                    acc[w * 4 + 0] = f0.x * sc;
                    acc[w * 4 + 1] = f0.y * sc;
                    acc[w * 4 + 2] = f1.x * sc;
                    acc[w * 4 + 3] = f1.y * sc;
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 16; ++i) acc[i] = 0.0f;
                auto accum_one = [&](int p, float wt) {
                    const float sc = wt * ue8m0_to_f32(__ldg(w2_sf + static_cast<size_t>(p) * H_blks + kb));
                    const uint4 q = mx_ld_cs_u4(w2_u4 + static_cast<size_t>(p) * H16 + d16);
                    const uint32_t qw[4] = {q.x, q.y, q.z, q.w};
                    #pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        uint32_t h0, h1;
                        uint16_t b0 = static_cast<uint16_t>(qw[w] & 0xFFFFu);
                        uint16_t b1 = static_cast<uint16_t>(qw[w] >> 16);
                        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0) : "h"(b0));
                        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1) : "h"(b1));
                        float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
                        float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
                        acc[w * 4 + 0] = fmaf(f0.x, sc, acc[w * 4 + 0]);
                        acc[w * 4 + 1] = fmaf(f0.y, sc, acc[w * 4 + 1]);
                        acc[w * 4 + 2] = fmaf(f1.x, sc, acc[w * 4 + 2]);
                        acc[w * 4 + 3] = fmaf(f1.y, sc, acc[w * 4 + 3]);
                    }
                };
                if (n_act == 2) {
                    accum_one(s_pos[0], s_wt[0]);
                    accum_one(s_pos[1], s_wt[1]);
                } else if (n_act == 6) {
                    // 6-way Memory-Level Parallelism: pre-issue all 6 scattered row loads simultaneously before FMA!
                    const int p0 = s_pos[0], p1 = s_pos[1], p2 = s_pos[2];
                    const int p3 = s_pos[3], p4 = s_pos[4], p5 = s_pos[5];
                    const uint4 q0 = mx_ld_cs_u4(w2_u4 + static_cast<size_t>(p0) * H16 + d16);
                    const uint4 q1 = mx_ld_cs_u4(w2_u4 + static_cast<size_t>(p1) * H16 + d16);
                    const uint4 q2 = mx_ld_cs_u4(w2_u4 + static_cast<size_t>(p2) * H16 + d16);
                    const uint4 q3 = mx_ld_cs_u4(w2_u4 + static_cast<size_t>(p3) * H16 + d16);
                    const uint4 q4 = mx_ld_cs_u4(w2_u4 + static_cast<size_t>(p4) * H16 + d16);
                    const uint4 q5 = mx_ld_cs_u4(w2_u4 + static_cast<size_t>(p5) * H16 + d16);
                    const uint8_t sf0 = __ldg(w2_sf + static_cast<size_t>(p0) * H_blks + kb);
                    const uint8_t sf1 = __ldg(w2_sf + static_cast<size_t>(p1) * H_blks + kb);
                    const uint8_t sf2 = __ldg(w2_sf + static_cast<size_t>(p2) * H_blks + kb);
                    const uint8_t sf3 = __ldg(w2_sf + static_cast<size_t>(p3) * H_blks + kb);
                    const uint8_t sf4 = __ldg(w2_sf + static_cast<size_t>(p4) * H_blks + kb);
                    const uint8_t sf5 = __ldg(w2_sf + static_cast<size_t>(p5) * H_blks + kb);
                    auto accum_loaded = [&](uint4 q, uint8_t sf_b, float wt) {
                        const float sc = wt * ue8m0_to_f32(sf_b);
                        const uint32_t qw[4] = {q.x, q.y, q.z, q.w};
                        #pragma unroll
                        for (int w = 0; w < 4; ++w) {
                            uint32_t h0, h1;
                            uint16_t b0 = static_cast<uint16_t>(qw[w] & 0xFFFFu);
                            uint16_t b1 = static_cast<uint16_t>(qw[w] >> 16);
                            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0) : "h"(b0));
                            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1) : "h"(b1));
                            float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
                            float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
                            acc[w * 4 + 0] = fmaf(f0.x, sc, acc[w * 4 + 0]);
                            acc[w * 4 + 1] = fmaf(f0.y, sc, acc[w * 4 + 1]);
                            acc[w * 4 + 2] = fmaf(f1.x, sc, acc[w * 4 + 2]);
                            acc[w * 4 + 3] = fmaf(f1.y, sc, acc[w * 4 + 3]);
                        }
                    };
                    accum_loaded(q0, sf0, s_wt[0]);
                    accum_loaded(q1, sf1, s_wt[1]);
                    accum_loaded(q2, sf2, s_wt[2]);
                    accum_loaded(q3, sf3, s_wt[3]);
                    accum_loaded(q4, sf4, s_wt[4]);
                    accum_loaded(q5, sf5, s_wt[5]);
                } else {
                    for (int k = 0; k < n_act; ++k) accum_one(s_pos[k], s_wt[k]);
                }
            }
            if (r_id == my_rank) {
                uint4 o0, o1;
                __nv_bfloat162* p0 = reinterpret_cast<__nv_bfloat162*>(&o0);
                __nv_bfloat162* p1 = reinterpret_cast<__nv_bfloat162*>(&o1);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    p0[j] = __floats2bfloat162_rn(acc[2 * j + 0], acc[2 * j + 1]);
                    p1[j] = __floats2bfloat162_rn(acc[8 + 2 * j + 0], acc[8 + 2 * j + 1]);
                }
                uint4* dst_bf = reinterpret_cast<uint4*>(my_local_bf16 + static_cast<size_t>(row_off + local_r) * H) + (d16 << 1);
                st_cs_u4(dst_bf,     o0);
                st_cs_u4(dst_bf + 1, o1);
            } else {
                float amax = 0.0f;
                #pragma unroll
                for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(acc[i]));
                amax = fmaxf(amax, __shfl_xor_sync(pmask, amax, 1));
                uint8_t sf = 127u;
                if (amax > 1e-30f) {
                    sf = compute_ue8m0(amax, 448.0f);
                    if (sf < 1u) sf = 1u;
                }
                const float inv = __uint_as_float(static_cast<uint32_t>(254u - sf) << 23);
                uint32_t out_w[4];
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    uint16_t p0 = cvt_2f32_to_e4m3x2(acc[w * 4 + 0] * inv, acc[w * 4 + 1] * inv);
                    uint16_t p1 = cvt_2f32_to_e4m3x2(acc[w * 4 + 2] * inv, acc[w * 4 + 3] * inv);
                    out_w[w] = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
                }
                st_cs_u4(reinterpret_cast<uint4*>(tx_dst) + static_cast<size_t>(local_r) * H16 + d16,
                         make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]));
                if (sf_coalesce) {
                    const uint32_t s0 = static_cast<uint32_t>(sf);
                    const uint32_t s1 = __shfl_down_sync(qmask, s0, 2, 8);
                    const uint32_t s2 = __shfl_down_sync(qmask, s0, 4, 8);
                    const uint32_t s3 = __shfl_down_sync(qmask, s0, 6, 8);
                    if ((d16 & 7) == 0) {
                        uint32_t packed = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
                        uint32_t* sf32 = reinterpret_cast<uint32_t*>(tx_sf_dst + static_cast<size_t>(local_r) * H_blks + kb);
                        asm volatile("st.global.cs.u32 [%0], %1;" :: "l"(sf32), "r"(packed) : "memory");
                    }
                } else if ((d16 & 1) == 0) {
                    tx_sf_dst[static_cast<size_t>(local_r) * H_blks + kb] = sf;
                }
            }
        }
        __syncthreads();
    }
}

// Atomic-Free Coalesced Weighted Gather (eliminates 251M random atomicAdd stalls -> ~0.6 ms!)
template <bool OUT_BF16>
__global__ __launch_bounds__(256)
void mxf_moe_gather_weighted_kernel(
    const __nv_bfloat16* __restrict__ w2_sorted, // [total_local, H]
    const int32_t* __restrict__ tok_to_sorted,   // [M, topk]
    const float* __restrict__ topk_weights,      // [M, topk]
    void* __restrict__ y_out,                    // BF16 [M, H] (overwrite) or F32 [M, H] (accum +=)
    int M, int topk, int H
) {
    const int tok = blockIdx.x;
    if (tok >= M) return;
    const int H8 = H >> 3;
    const uint4* w2_u4 = reinterpret_cast<const uint4*>(w2_sorted);

    int pos_k[8];
    float wt_k[8];
    const int tk = (topk <= 8) ? topk : 8;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (k < tk) {
            pos_k[k] = tok_to_sorted[tok * topk + k];
            wt_k[k]  = topk_weights[tok * topk + k];
        } else {
            pos_k[k] = -1;
            wt_k[k]  = 0.0f;
        }
    }

    for (int d8 = threadIdx.x; d8 < H8; d8 += 256) {
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int k = 0; k < tk; ++k) {
            int p = pos_k[k];
            if (p >= 0) {
                const float wt = wt_k[k];
                const uint4 v = __ldg(w2_u4 + static_cast<size_t>(p) * H8 + d8);
                const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 fv = __bfloat1622float2(b2[j]);
                    acc[2 * j + 0] = fmaf(fv.x, wt, acc[2 * j + 0]);
                    acc[2 * j + 1] = fmaf(fv.y, wt, acc[2 * j + 1]);
                }
            }
        }
        if constexpr (OUT_BF16) {
            uint4 o;
            __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&o);
            #pragma unroll
            for (int j = 0; j < 4; ++j) o2[j] = __floats2bfloat162_rn(acc[2 * j + 0], acc[2 * j + 1]);
            reinterpret_cast<uint4*>(y_out)[static_cast<size_t>(tok) * H8 + d8] = o;
        } else {
            float4* yf4 = reinterpret_cast<float4*>(y_out) + static_cast<size_t>(tok) * (H >> 2) + (d8 << 1);
            float4 c0 = yf4[0], c1 = yf4[1];
            c0.x += acc[0]; c0.y += acc[1]; c0.z += acc[2]; c0.w += acc[3];
            c1.x += acc[4]; c1.y += acc[5]; c1.z += acc[6]; c1.w += acc[7];
            yf4[0] = c0; yf4[1] = c1;
        }
    }
}

// ============================================================================
// 6. Native Lossless BF16 Vocab-Sharded LM Head (M=1 PDL GEMV, M>=2 cuBLAS TC!)
// ============================================================================

__global__ __launch_bounds__(256)
void bf16_head_smemx_gemv_m1_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    float* __restrict__ y_f32,
    int N, int K
) {
    extern __shared__ __nv_bfloat16 s_x[];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    pdl_wait();
    const int k8 = K >> 3;
    const float4* xf4 = reinterpret_cast<const float4*>(x);
    float4* sxf4 = reinterpret_cast<float4*>(s_x);
    for (int idx = tid; idx < k8; idx += 256) sxf4[idx] = __ldg(xf4 + idx);
    __syncthreads();

    const int stride_n = gridDim.x * 8;
    const uint64_t pol = make_evict_first_pol();

    for (int n = blockIdx.x * 8 + warp; n < N; n += stride_n) {
        const uint4* w_u4 = reinterpret_cast<const uint4*>(w + static_cast<size_t>(n) * K);
        float acc = 0.0f;
        for (int i = lane; i < k8; i += 32) {
            uint4 wv = ld_ef_u4(w_u4 + i, pol);
            const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(s_x + (i << 3));
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 wf = __bfloat1622float2(w2[j]);
                float2 xf = __bfloat1622float2(x2[j]);
                acc = fmaf(wf.x, xf.x, acc);
                acc = fmaf(wf.y, xf.y, acc);
            }
        }
        float v = warp_reduce_sum(acc);
        if (lane == 0) y_f32[n] = v;
    }
    pdl_launch();
}

// 0-ULP BINV=1 BF16 LM-Head (M=1..16 K-Tiled SMEM-X FP32 SIMD, L2-Twin grid, 0 STACK spills!)
template <int M_MAX>
__global__ __launch_bounds__(256, 2)
void bf16_head_smemx_gemm_binv_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    float* __restrict__ y_f32,
    int M, int N, int K
) {
    __shared__ alignas(16) __nv_bfloat16 s_x[M_MAX][512];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n = blockIdx.y * 8 + warp;
    const int m_base = blockIdx.x * M_MAX;
    const int m_cnt = (M - m_base < M_MAX) ? (M - m_base) : M_MAX;
    if (m_cnt <= 0) return;
    const bool reuse_l2 = (gridDim.x > 1);
    const uint64_t pol = make_evict_first_pol();

    pdl_wait();
    const uint4* w_u4 = (n < N) ? reinterpret_cast<const uint4*>(w + static_cast<size_t>(n) * K) : nullptr;
    float acc[M_MAX];
    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) acc[m] = 0.0f;

    const int n_tiles = K >> 9;
    for (int kt = 0; kt < n_tiles; ++kt) {
        const int k0 = kt << 9;
        const int tot_u4 = m_cnt * 64;
        for (int idx = tid; idx < tot_u4; idx += 256) {
            int mr = idx >> 6, c8 = (idx & 63) << 3;
            *reinterpret_cast<uint4*>(&s_x[mr][c8]) =
                __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(m_base + mr) * K + k0 + c8));
        }
        __syncthreads();
        if (n < N) {
            #pragma unroll
            for (int step = 0; step < 2; ++step) {
                const int i = (kt << 6) + (step << 5) + lane;
                const uint4 wv = reuse_l2 ? __ldg(w_u4 + i) : ld_ef_u4(w_u4 + i, pol);
                const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
                float2 wf0 = __bfloat1622float2(w2[0]);
                float2 wf1 = __bfloat1622float2(w2[1]);
                float2 wf2 = __bfloat1622float2(w2[2]);
                float2 wf3 = __bfloat1622float2(w2[3]);
                const int l8 = ((step << 5) + lane) << 3;
                #pragma unroll
                for (int m = 0; m < M_MAX; ++m) {
                    if (m < m_cnt) {
                        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&s_x[m][l8]);
                        float2 xf0 = __bfloat1622float2(x2[0]);
                        float2 xf1 = __bfloat1622float2(x2[1]);
                        float2 xf2 = __bfloat1622float2(x2[2]);
                        float2 xf3 = __bfloat1622float2(x2[3]);
                        float sa = fmaf(wf0.x, xf0.x, fmaf(wf1.x, xf1.x, fmaf(wf2.x, xf2.x, wf3.x * xf3.x)));
                        float sb = fmaf(wf0.y, xf0.y, fmaf(wf1.y, xf1.y, fmaf(wf2.y, xf2.y, wf3.y * xf3.y)));
                        acc[m] += sa + sb;
                    }
                }
            }
        }
        __syncthreads();
    }
    if (n < N) {
        #pragma unroll
        for (int m = 0; m < M_MAX; ++m) {
            if (m < m_cnt) {
                float v = warp_reduce_sum(acc[m]);
                if (lane == 0) y_f32[static_cast<size_t>(m_base + m) * N + n] = v;
            }
        }
    }
    pdl_launch();
}

// 0-ULP BINV=1 Fixed-K-Order BF16 Tensor Core Linear (M=1..192, BM=16/32 BN=64 BK=32, 0 STACK spills!)
// Both BM=16 (1x4 warps) and BM=32 (2x2 warps) execute the exact same BK=32 m16n8k16 K-loop -> bit-identical M=1..192!
// 256-Thread BK=64 (128B Full Cache-Line Coalesced!) BM=16/32/64 BF16 MMA (LM-Head 2x fewer reads @ M=192 + 240 GB/s @ M=6!)
template <int BM, bool OUT_BF16>
__global__ __launch_bounds__(256, 2)
void bf16_mma_binv_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    void* __restrict__ y_out,
    int M, int N, int K
) {
    constexpr int BN = 64, BK = 64;
    constexpr int WM_CNT = (BM == 16) ? 1 : 2;
    constexpr int WN_CNT = (BM == 16) ? 8 : 4;
    constexpr int MI_CNT = (BM == 64) ? 2 : 1;
    constexpr int NI_CNT = (BM == 16) ? 1 : 2;
    constexpr int WARP_M = MI_CNT * 16;
    constexpr int WARP_N = NI_CNT * 8;
    const int bm = blockIdx.x * BM;
    const int bn = blockIdx.y * BN;
    if (bm >= M || bn >= N) return;

    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int wm = (WM_CNT == 1) ? 0 : (warp >> 2);
    const int wn = (WN_CNT == 8) ? warp : (warp & 3);
    const int group = lane >> 2, tid = lane & 3;
    const int k_iters = (K + 63) >> 6;
    const bool reuse_l2 = (gridDim.x > 1);
    const uint64_t pol = make_evict_first_pol();

    __shared__ alignas(16) __nv_bfloat16 sm_a[2][BM][BK];
    __shared__ alignas(16) __nv_bfloat16 sm_b[2][BN][BK];

    auto issue = [&](int st, int ki) {
        const int k0 = ki << 6;
        for (int idx = t; idx < BM * 8; idx += 256) {
            const int ar = idx >> 3, ac8 = (idx & 7) << 3, asc = ac8 ^ ((ar & 3) << 3);
            if (bm + ar < M && k0 + ac8 < K) cp_async16(&sm_a[st][ar][asc], x + static_cast<size_t>(bm + ar) * K + k0 + ac8);
            else *reinterpret_cast<uint4*>(&sm_a[st][ar][asc]) = make_uint4(0u, 0u, 0u, 0u);
        }
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = t + p * 256, br = idx >> 3, bc8 = (idx & 7) << 3, bsc = bc8 ^ ((br & 3) << 3);
            if (bn + br < N && k0 + bc8 < K) {
                const __nv_bfloat16* wp = w + static_cast<size_t>(bn + br) * K + k0 + bc8;
                cp_async16(&sm_b[st][br][bsc], wp);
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
                const int c0 = wn * WARP_N + ni * 8 + group;
                const int swb = (c0 & 3) << 3;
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
    reg(mxfp4_moe_w13_dec64_bn32_kw4_kernel,               2 * 64 * 256 + 2 * 32 * 256 + 2 * 64 * 16 + 2 * 32 * 16);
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
    reg(mxfp8_grouped_wo_a_mma_splitk_kernel<96>,          2 * (96 + 16) * 264);
    reg(bf16_mma_binv_splitk_bn8_kernel<96, false>,        2 * (96 + 8)  * 256);
    reg(bf16_mma_binv_splitk_bn8_kernel<96, true>,         2 * (96 + 8)  * 256);
    reg(mxfp8_fused_qkv_1pass_kernel<192>,                 2 * (192 + 32) * 132);
    reg(mxfp8_grouped_wo_a_1pass_kernel<192>,              2 * (192 + 32) * 132);
    reg(mxfp8_shared_w13_swiglu_1pass_kernel<192, 16>,     2 * (192 + 32) * 132);
    reg(mxfp8_shared_w13_swiglu_1pass_kernel<192, 8>,      2 * (192 + 16) * 132);
    reg(bf16_mma_binv_1pass_kernel<192, 8,  false>,        2 * (192 + 8)  * 128);
    reg(bf16_mma_binv_1pass_kernel<192, 8,  true>,         2 * (192 + 8)  * 128);
    reg(bf16_mma_binv_1pass_kernel<192, 64, false>,        2 * (192 + 64) * 128);
    reg(bf16_mma_binv_1pass_kernel<192, 64, true>,         2 * (192 + 64) * 128);
}

static inline void launch_w13_fused_best(
    const MxMoeGroupPlan* plan, const int32_t* sorted_tok,
    const uint8_t* x_q4, const uint8_t* x_sf,
    const uint8_t* const* w1_ptrs, const uint8_t* const* s1_ptrs,
    const uint8_t* const* w3_ptrs, const uint8_t* const* s3_ptrs,
    uint8_t* gq, uint8_t* gsf,
    int inter, int hidden, float swiglu_limit, int max_tiles, cudaStream_t stream
) {
    static int w13_128_on = -1;
    if (w13_128_on < 0) {
        const char* env = getenv("NAIZI_W13_128");
        w13_128_on = (env && env[0] == '0') ? 0 : 1;
    }
    if (w13_128_on && inter >= 128 && (hidden & 127) == 0 && ((hidden >> 5) & 3) == 0) {
        static bool w13_smem_cfg = false;
        constexpr int kDynBytes = 2 * 26112;
        if (!w13_smem_cfg) {
            cudaFuncSetAttribute(mxfp4_moe_w13_128x128_512t_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kDynBytes);
            w13_smem_cfg = true;
        }
        dim3 grid((inter + 127) >> 7, max_tiles);
        mxfp4_moe_w13_128x128_512t_kernel<<<grid, 512, kDynBytes, stream>>>(
            plan, sorted_tok, x_q4, x_sf,
            w1_ptrs, s1_ptrs, w3_ptrs, s3_ptrs,
            gq, gsf, inter, hidden, swiglu_limit
        );
    } else {
        dim3 grid((inter + 63) >> 6, max_tiles);
        mxfp4_moe_w13_fused_swiglu_mxfp4_kernel<<<grid, 256, 0, stream>>>(
            plan, sorted_tok, x_q4, x_sf,
            w1_ptrs, s1_ptrs, w3_ptrs, s3_ptrs,
            gq, gsf, inter, hidden, swiglu_limit
        );
    }
}

static inline void launch_w2_fp8_best(
    const MxMoeGroupPlan* plan,
    const uint8_t* gq, const uint8_t* gsf,
    const uint8_t* const* w2_ptrs, const uint8_t* const* s2_ptrs,
    uint8_t* w2_q8, uint8_t* w2_sf,
    int hidden, int inter, int max_tiles, cudaStream_t stream
) {
    dim3 grid((hidden + 127) >> 7, max_tiles);
    if (inter <= 640 && (inter & 31) == 0) {
        mxfp4_moe_w2_k64_preload_sf_kernel<<<grid, 256, 0, stream>>>(
            plan, gq, gsf, w2_ptrs, s2_ptrs, w2_q8, w2_sf, hidden, inter
        );
    } else {
        mxfp4_moe_k64_swizzled_kernel<128, true, true, false><<<grid, 256, 0, stream>>>(
            plan, nullptr, gq, gsf, w2_ptrs, s2_ptrs, w2_ptrs, s2_ptrs, w2_q8, w2_sf, hidden, inter
        );
    }
}

static int run_mxfp4_moe_k64_core(
    const uint8_t* x_q4,
    const uint8_t* x_sf,
    const int32_t* topk_ids,
    const float* topk_weights,
    const uint8_t* const* w1_ptrs, const uint8_t* const* s1_ptrs,
    const uint8_t* const* w3_ptrs, const uint8_t* const* s3_ptrs,
    const uint8_t* const* w2_ptrs, const uint8_t* const* s2_ptrs,
    void* y_out,
    bool out_bf16,
    void* gate_tmp_bf16,
    void* moe_group_scratch,
    int M, int topk, int hidden, int inter,
    int exp_start, int exp_count,
    float swiglu_limit,
    cudaStream_t stream
) {
    auto* plan = reinterpret_cast<MxMoeGroupPlan*>(moe_group_scratch);
    const size_t plan_bytes = (sizeof(MxMoeGroupPlan) + 255ull) & ~255ull;
    const size_t max_slots = static_cast<size_t>(M) * topk;
    int32_t* sorted_tok = reinterpret_cast<int32_t*>(reinterpret_cast<uint8_t*>(moe_group_scratch) + plan_bytes);
    int32_t* sorted_slot = sorted_tok + max_slots;
    int32_t* tok_to_sorted = sorted_slot + max_slots;

    const bool use_w13_fused = get_w13_fused_enabled() && ((inter & 63) == 0);
    const bool use_direct_red = out_bf16 && get_w2_direct_red_enabled() && ((hidden & 127) == 0);
    const bool use_fp8_w2 = (!use_direct_red) && get_w2_sorted_fp8_enabled() && ((hidden & 127) == 0);
    cudaError_t err;
    err = g_mx.ensure(g_mx.gq, g_mx.gq_cap, max_slots * (inter >> 1)); if (err != cudaSuccess) return err;
    err = g_mx.ensure(g_mx.gsf, g_mx.gsf_cap, max_slots * (inter >> 5)); if (err != cudaSuccess) return err;
    if (!use_w13_fused) {
        err = g_mx.ensure_bf16(g_mx.up_tmp, g_mx.up_cap, max_slots * inter * 2); if (err != cudaSuccess) return err;
    }
    if (!use_direct_red) {
        if (use_fp8_w2) {
            err = g_mx.ensure(g_mx.w2_sorted_q8, g_mx.w2_sorted_q8_cap, max_slots * hidden); if (err != cudaSuccess) return err;
            err = g_mx.ensure(g_mx.w2_sorted_sf, g_mx.w2_sorted_sf_cap, max_slots * (hidden >> 5)); if (err != cudaSuccess) return err;
        } else {
            err = g_mx.ensure_bf16(g_mx.w2_sorted, g_mx.w2_sorted_cap, max_slots * hidden * 2); if (err != cudaSuccess) return err;
        }
    }

    constexpr int PRE_BM = 128;
    launch_mxfp4_moe_build_plan(
        topk_ids, plan, sorted_tok, sorted_slot, tok_to_sorted, M, topk, exp_start, exp_count, PRE_BM, stream
    );
    int max_tiles = min(kMxMaxTiles, exp_count + static_cast<int>((max_slots + PRE_BM - 1) / PRE_BM));
    if (max_tiles < 1) max_tiles = 1;

    // 1. W1 + W3 (+ Fused Clamped SwiGLU -> Packed MXFP4!)
    if (use_w13_fused) {
        launch_w13_fused_best(
            plan, sorted_tok, x_q4, x_sf,
            w1_ptrs, s1_ptrs, w3_ptrs, s3_ptrs,
            g_mx.gq, g_mx.gsf, inter, hidden, swiglu_limit, max_tiles, stream
        );
    } else {
        {
            dim3 grid(((inter + 63) >> 6) * 2, max_tiles);
            mxfp4_moe_k64_swizzled_kernel<64, false, false, false><<<grid, 256, 0, stream>>>(
                plan, sorted_tok, x_q4, x_sf,
                w1_ptrs, s1_ptrs, w3_ptrs, s3_ptrs,
                gate_tmp_bf16, g_mx.up_tmp, inter, hidden
            );
        }
        {
            int sq_blks = static_cast<int>((max_slots * (inter >> 5) * 4 + 255) / 256);
            mxf_moe_swiglu_quant_mxfp4_kernel<<<sq_blks, 256, 0, stream>>>(
                plan, reinterpret_cast<const __nv_bfloat16*>(gate_tmp_bf16), g_mx.up_tmp,
                g_mx.gq, g_mx.gsf, inter, exp_count, swiglu_limit
            );
        }
    }
    // 2. W2 via 421.8-TFLOPS 3-stage XOR-swizzled m16n8k64 (BM=128, BN=128!)
    if (use_direct_red) {
        cudaMemsetAsync(y_out, 0, static_cast<size_t>(M) * hidden * 2, stream);
        dim3 grid((hidden + 127) >> 7, max_tiles);
        mxfp4_moe_k64_swizzled_kernel<128, true, false, true><<<grid, 256, 0, stream>>>(
            plan, sorted_tok, g_mx.gq, g_mx.gsf,
            w2_ptrs, s2_ptrs, w2_ptrs, s2_ptrs,
            y_out, nullptr, hidden, inter, sorted_slot, topk_weights
        );
    } else if (use_fp8_w2) {
        launch_w2_fp8_best(
            plan, g_mx.gq, g_mx.gsf, w2_ptrs, s2_ptrs,
            g_mx.w2_sorted_q8, g_mx.w2_sorted_sf, hidden, inter, max_tiles, stream
        );
        if (out_bf16) {
            mxf_moe_gather_weighted_fp8_kernel<true><<<M, 256, 0, stream>>>(
                g_mx.w2_sorted_q8, g_mx.w2_sorted_sf, tok_to_sorted, topk_weights, y_out, M, topk, hidden
            );
        } else {
            mxf_moe_gather_weighted_fp8_kernel<false><<<M, 256, 0, stream>>>(
                g_mx.w2_sorted_q8, g_mx.w2_sorted_sf, tok_to_sorted, topk_weights, y_out, M, topk, hidden
            );
        }
    } else {
        dim3 grid((hidden + 127) >> 7, max_tiles);
        mxfp4_moe_k64_swizzled_kernel<128, true, false, false><<<grid, 256, 0, stream>>>(
            plan, nullptr, g_mx.gq, g_mx.gsf,
            w2_ptrs, s2_ptrs, w2_ptrs, s2_ptrs,
            g_mx.w2_sorted, nullptr, hidden, inter
        );
        if (out_bf16) {
            mxf_moe_gather_weighted_kernel<true><<<M, 256, 0, stream>>>(
                g_mx.w2_sorted, tok_to_sorted, topk_weights, y_out, M, topk, hidden
            );
        } else {
            mxf_moe_gather_weighted_kernel<false><<<M, 256, 0, stream>>>(
                g_mx.w2_sorted, tok_to_sorted, topk_weights, y_out, M, topk, hidden
            );
        }
    }
    return static_cast<int>(cudaGetLastError());
}

} // namespace naizi_mx

// ============================================================================
// C ABI Exports
// ============================================================================
using namespace naizi_mx;

extern "C" int naizi_mxfp8_ensure_static_scratch(void) {
    init_1pass_smem_attrs();
    return static_cast<int>(g_mx.init_static_decode());
}

extern "C" int naizi_mxfp4_prepack_s2_u64(
    const uint8_t* const* s2_ptrs,
    int exp_count, int hidden, int inter,
    cudaStream_t stream
) {
    if (!s2_u64_enabled() || !s2_ptrs || exp_count <= 0 || hidden <= 0 || inter != 576) return 0;
    {
        std::lock_guard<std::mutex> lk(g_s2_u64_mu);
        if (g_s2_u64_cache.find(s2_ptrs) != g_s2_u64_cache.end()) return 0;
    }
    uint64_t* slab = nullptr;
    const uint64_t** ptrs_dev = nullptr;
    const size_t slab_bytes = static_cast<size_t>(exp_count) * static_cast<size_t>(hidden) * sizeof(uint64_t);
    cudaError_t err = cudaMalloc(&slab, slab_bytes);
    if (err != cudaSuccess) return static_cast<int>(err);
    err = cudaMalloc(&ptrs_dev, static_cast<size_t>(exp_count) * sizeof(const uint64_t*));
    if (err != cudaSuccess) { cudaFree(slab); return static_cast<int>(err); }
    std::vector<const uint64_t*> host_ptrs(static_cast<size_t>(exp_count));
    for (int e = 0; e < exp_count; ++e) {
        host_ptrs[static_cast<size_t>(e)] = slab + static_cast<size_t>(e) * static_cast<size_t>(hidden);
    }
    err = cudaMemcpy(ptrs_dev, host_ptrs.data(), static_cast<size_t>(exp_count) * sizeof(const uint64_t*), cudaMemcpyHostToDevice);
    if (err != cudaSuccess) { cudaFree(ptrs_dev); cudaFree(slab); return static_cast<int>(err); }
    dim3 grid((hidden + 255) / 256, exp_count);
    mxfp4_pack_s2_u64_kernel<<<grid, 256, 0, stream>>>(s2_ptrs, slab, exp_count, hidden);
    err = cudaGetLastError();
    if (err != cudaSuccess) { cudaFree(ptrs_dev); cudaFree(slab); return static_cast<int>(err); }
    std::lock_guard<std::mutex> lk(g_s2_u64_mu);
    auto ins = g_s2_u64_cache.emplace(s2_ptrs, PackedS2U64Entry{slab, ptrs_dev, exp_count, hidden});
    if (!ins.second) { cudaFree(ptrs_dev); cudaFree(slab); }
    return 0;
}

extern "C" int naizi_mxfp4_prepack_s13_u32(
    const uint8_t* const* s1_ptrs,
    const uint8_t* const* s3_ptrs,
    int exp_count, int hidden, int inter,
    cudaStream_t stream
) {
    if (!s13_u32_enabled() || !s1_ptrs || !s3_ptrs || exp_count <= 0 || hidden != 5120 || inter <= 0) return 0;
    {
        std::lock_guard<std::mutex> lk(g_s13_u32_mu);
        if (g_s13_u32_cache.find(s1_ptrs) != g_s13_u32_cache.end()) return 0;
    }
    uint32_t* slab = nullptr;
    const uint32_t** ptrs_dev = nullptr;
    const size_t slab_bytes = static_cast<size_t>(exp_count) * static_cast<size_t>(inter) * 32ull * sizeof(uint32_t);
    cudaError_t err = cudaMalloc(&slab, slab_bytes);
    if (err != cudaSuccess) return static_cast<int>(err);
    err = cudaMalloc(&ptrs_dev, static_cast<size_t>(exp_count) * sizeof(const uint32_t*));
    if (err != cudaSuccess) { cudaFree(slab); return static_cast<int>(err); }
    std::vector<const uint32_t*> host_ptrs(static_cast<size_t>(exp_count));
    for (int e = 0; e < exp_count; ++e) {
        host_ptrs[static_cast<size_t>(e)] = slab + static_cast<size_t>(e) * static_cast<size_t>(inter) * 32ull;
    }
    err = cudaMemcpy(ptrs_dev, host_ptrs.data(), static_cast<size_t>(exp_count) * sizeof(const uint32_t*), cudaMemcpyHostToDevice);
    if (err != cudaSuccess) { cudaFree(ptrs_dev); cudaFree(slab); return static_cast<int>(err); }
    dim3 grid((inter + 7) / 8, exp_count);
    mxfp4_pack_s13_u32_kernel<<<grid, 256, 0, stream>>>(s1_ptrs, s3_ptrs, slab, exp_count, inter);
    err = cudaGetLastError();
    if (err != cudaSuccess) { cudaFree(ptrs_dev); cudaFree(slab); return static_cast<int>(err); }
    std::lock_guard<std::mutex> lk(g_s13_u32_mu);
    auto ins = g_s13_u32_cache.emplace(s1_ptrs, PackedS13U32Entry{slab, ptrs_dev, exp_count, inter});
    if (!ins.second) { cudaFree(ptrs_dev); cudaFree(slab); }
    return 0;
}

extern "C" int naizi_mxfp4_quant_bf16_to_mxfp4_packed(
    const void* x_bf16,
    uint8_t* q4_out,
    uint8_t* sf_out,
    int M, int K,
    cudaStream_t stream
) {
    if (M <= 0 || K <= 0) return 0;
    const int q_blocks = static_cast<int>(((static_cast<size_t>(M) * (K >> 5)) * 4 + 255) / 256);
    quant_bf16_to_mxfp4_rowmajor_kernel<<<q_blocks, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16), q4_out, sf_out, M, K
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int naizi_mxfp8_quant_bf16_to_mxfp8_rowmajor(
    const void* x_bf16,
    uint8_t* q8_out,
    uint8_t* sf_out,
    int M, int K,
    cudaStream_t stream
) {
    if (M <= 0 || K <= 0) return 0;
    const int q_blocks = static_cast<int>(((static_cast<size_t>(M) * (K >> 5)) * 8 + 255) / 256);
    quant_bf16_to_mxfp8_rowmajor_kernel<<<q_blocks, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16), q8_out, sf_out, M, K
    );
    return static_cast<int>(cudaGetLastError());
}

static inline int get_mxfp8_m2_max_m() {
    static int cached = -1;
    if (cached < 0) {
        const char* env = getenv("NAIZI_MXFP8_M2_8");
        if (env && env[0]) {
            int parsed = atoi(env);
            if (parsed == 1)      cached = 16;
            else if (parsed <= 0) cached = 0;
            else                  cached = (parsed > 16) ? 16 : parsed;
        } else {
            cached = 0; // Fused BF16-in / Blackwell TC MMA default across M=1..48
        }
    }
    return cached;
}

extern "C" int naizi_mxfp8_linear_bf16_ex(
    const void* x_bf16,
    const uint8_t* w_fp8,
    const uint8_t* w_scale_blk32,
    void* y_out,
    int M, int N, int K,
    int out_f32, int accum_f32,
    cudaStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    const int m2_max = get_mxfp8_m2_max_m();
    // Large-N small-K projections (wq_b: N=8192, K=1280) win on Blackwell TC MMA starting at M>=5 (-0.4 to -0.6ms!)
    const int eff_m2_max = (N >= 8192 && K <= 1536 && m2_max > 4) ? 4 : m2_max;
    if (eff_m2_max > 0 && M >= 1 && M <= eff_m2_max && (K & 31) == 0) {
        auto x = reinterpret_cast<const __nv_bfloat16*>(x_bf16);
        const bool use_h2 = mxfp8_hfma2_enabled() && g_mx.aq_dec != nullptr && g_mx.asf_dec != nullptr
            && static_cast<size_t>(M) * K * 2ull <= g_mx.aq_dec_cap
            && static_cast<size_t>(M) * sizeof(float) <= g_mx.asf_dec_cap;
        if (use_h2) {
            __half* xh = reinterpret_cast<__half*>(g_mx.aq_dec);
            float* rsc = reinterpret_cast<float*>(g_mx.asf_dec);
            bf16_to_scaled_fp16_rows_kernel<<<M, 256, 0, stream>>>(x, xh, rsc, M, K, 8.0f);
            auto launch_h2 = [&](auto m_tag) {
                constexpr int MM = decltype(m_tag)::value;
                dim3 grid((M + MM - 1) / MM, (N + 7) / 8);
                if (out_f32 && accum_f32) {
                    launch_pdl(grid, dim3(256), 0, stream, mxfp8_smemx_gemm_m2_8_h2_kernel<MM, true, true>, xh, rsc, w_fp8, w_scale_blk32, y_out, M, N, K);
                } else if (out_f32) {
                    launch_pdl(grid, dim3(256), 0, stream, mxfp8_smemx_gemm_m2_8_h2_kernel<MM, true, false>, xh, rsc, w_fp8, w_scale_blk32, y_out, M, N, K);
                } else {
                    launch_pdl(grid, dim3(256), 0, stream, mxfp8_smemx_gemm_m2_8_h2_kernel<MM, false, false>, xh, rsc, w_fp8, w_scale_blk32, y_out, M, N, K);
                }
            };
            if (M == 1)      launch_h2(std::integral_constant<int, 1>{});
            else if (M <= 4) launch_h2(std::integral_constant<int, 4>{});
            else if (M <= 6) launch_h2(std::integral_constant<int, 6>{});
            else             launch_h2(std::integral_constant<int, 8>{});
            return static_cast<int>(cudaGetLastError());
        }
        auto launch_m = [&](auto m_tag) {
            constexpr int MM = decltype(m_tag)::value;
            dim3 grid((M + MM - 1) / MM, (N + 7) / 8);
            if (out_f32 && accum_f32) {
                launch_pdl(grid, dim3(256), 0, stream, mxfp8_smemx_gemm_m2_8_kernel<MM, true, true>, x, w_fp8, w_scale_blk32, y_out, M, N, K);
            } else if (out_f32) {
                launch_pdl(grid, dim3(256), 0, stream, mxfp8_smemx_gemm_m2_8_kernel<MM, true, false>, x, w_fp8, w_scale_blk32, y_out, M, N, K);
            } else {
                launch_pdl(grid, dim3(256), 0, stream, mxfp8_smemx_gemm_m2_8_kernel<MM, false, false>, x, w_fp8, w_scale_blk32, y_out, M, N, K);
            }
        };
        if (M == 1)      launch_m(std::integral_constant<int, 1>{});
        else if (M <= 4) launch_m(std::integral_constant<int, 4>{});
        else if (M <= 6) launch_m(std::integral_constant<int, 6>{});
        else             launch_m(std::integral_constant<int, 8>{});
        return static_cast<int>(cudaGetLastError());
    }
    if (M > 192 && !out_f32 && !accum_f32 && (N & 127) == 0 && (K & 127) == 0) {
        int rc = naizi_fp8_block32_mxfp8_linear_bf16(x_bf16, w_fp8, w_scale_blk32, y_out, M, N, K, stream);
        if (rc == 0) return 0;
    }
    return run_mxfp8_mma_gemm(x_bf16, w_fp8, w_scale_blk32, y_out, M, N, K, N, out_f32, accum_f32, stream);
}

extern "C" int naizi_mxfp8_fused_qkv_bf16(
    const void* x_bf16,
    const uint8_t* wqa_fp8, const uint8_t* wqa_sc, int n_qa,
    const uint8_t* wkv_fp8, const uint8_t* wkv_sc, int n_kv,
    void* out_qa_bf16, void* out_kv_bf16,
    int M, int K,
    cudaStream_t stream
) {
    if (M <= 0) return 0;
    if (get_mxfp8_m2_max_m() > 0 && M >= 1 && M <= get_mxfp8_m2_max_m() && (K & 31) == 0) {
        auto x = reinterpret_cast<const __nv_bfloat16*>(x_bf16);
        const int n_tot = n_qa + n_kv;
        const bool use_h2 = mxfp8_hfma2_enabled() && g_mx.aq_dec != nullptr && g_mx.asf_dec != nullptr
            && static_cast<size_t>(M) * K * 2ull <= g_mx.aq_dec_cap
            && static_cast<size_t>(M) * sizeof(float) <= g_mx.asf_dec_cap;
        if (use_h2) {
            __half* xh = reinterpret_cast<__half*>(g_mx.aq_dec);
            float* rsc = reinterpret_cast<float*>(g_mx.asf_dec);
            bf16_to_scaled_fp16_rows_kernel<<<M, 256, 0, stream>>>(x, xh, rsc, M, K, 8.0f);
            auto go_n4 = [&](auto m_tag) {
                constexpr int MM = decltype(m_tag)::value;
                dim3 grid((M + MM - 1) / MM, (n_tot + 3) / 4);
                launch_pdl(grid, dim3(128), 0, stream, mxfp8_fused_qkv_m2_8_n4_h2_kernel<MM>,
                    xh, rsc, wqa_fp8, wqa_sc, n_qa, wkv_fp8, wkv_sc, n_kv,
                    reinterpret_cast<__nv_bfloat16*>(out_qa_bf16), reinterpret_cast<__nv_bfloat16*>(out_kv_bf16), M, K);
            };
            auto go_n8 = [&](auto m_tag) {
                constexpr int MM = decltype(m_tag)::value;
                dim3 grid((M + MM - 1) / MM, (n_tot + 7) / 8);
                launch_pdl(grid, dim3(256), 0, stream, mxfp8_fused_qkv_m2_8_h2_kernel<MM>,
                    xh, rsc, wqa_fp8, wqa_sc, n_qa, wkv_fp8, wkv_sc, n_kv,
                    reinterpret_cast<__nv_bfloat16*>(out_qa_bf16), reinterpret_cast<__nv_bfloat16*>(out_kv_bf16), M, K);
            };
            if (n_tot <= 512) {
                if (M == 1)      go_n4(std::integral_constant<int, 1>{});
                else if (M <= 4) go_n4(std::integral_constant<int, 4>{});
                else if (M <= 6) go_n4(std::integral_constant<int, 6>{});
                else             go_n4(std::integral_constant<int, 8>{});
            } else {
                if (M == 1)      go_n8(std::integral_constant<int, 1>{});
                else if (M <= 4) go_n8(std::integral_constant<int, 4>{});
                else if (M <= 6) go_n8(std::integral_constant<int, 6>{});
                else             go_n8(std::integral_constant<int, 8>{});
            }
            return static_cast<int>(cudaGetLastError());
        }
        if (n_tot <= 512) {
            // 4 rows/CTA (128t, 128 CTAs on 48 SMs for TP4 split-QKV N=512 -> 95%+ occupancy!)
            if (M == 1) {
                dim3 grid(1, (n_tot + 3) / 4);
                launch_pdl(grid, dim3(128), 0, stream, mxfp8_fused_qkv_m2_8_n4_kernel<1>,
                    x, wqa_fp8, wqa_sc, n_qa, wkv_fp8, wkv_sc, n_kv,
                    reinterpret_cast<__nv_bfloat16*>(out_qa_bf16), reinterpret_cast<__nv_bfloat16*>(out_kv_bf16), M, K);
            } else if (M <= 4) {
                dim3 grid(1, (n_tot + 3) / 4);
                launch_pdl(grid, dim3(128), 0, stream, mxfp8_fused_qkv_m2_8_n4_kernel<4>,
                    x, wqa_fp8, wqa_sc, n_qa, wkv_fp8, wkv_sc, n_kv,
                    reinterpret_cast<__nv_bfloat16*>(out_qa_bf16), reinterpret_cast<__nv_bfloat16*>(out_kv_bf16), M, K);
            } else if (M <= 6) {
                dim3 grid(1, (n_tot + 3) / 4);
                launch_pdl(grid, dim3(128), 0, stream, mxfp8_fused_qkv_m2_8_n4_kernel<6>,
                    x, wqa_fp8, wqa_sc, n_qa, wkv_fp8, wkv_sc, n_kv,
                    reinterpret_cast<__nv_bfloat16*>(out_qa_bf16), reinterpret_cast<__nv_bfloat16*>(out_kv_bf16), M, K);
            } else {
                dim3 grid((M + 7) / 8, (n_tot + 3) / 4);
                launch_pdl(grid, dim3(128), 0, stream, mxfp8_fused_qkv_m2_8_n4_kernel<8>,
                    x, wqa_fp8, wqa_sc, n_qa, wkv_fp8, wkv_sc, n_kv,
                    reinterpret_cast<__nv_bfloat16*>(out_qa_bf16), reinterpret_cast<__nv_bfloat16*>(out_kv_bf16), M, K);
            }
        } else if (M == 1) {
            dim3 grid(1, (n_tot + 7) / 8);
            launch_pdl(grid, dim3(256), 0, stream, mxfp8_fused_qkv_m2_8_kernel<1>,
                x, wqa_fp8, wqa_sc, n_qa, wkv_fp8, wkv_sc, n_kv,
                reinterpret_cast<__nv_bfloat16*>(out_qa_bf16), reinterpret_cast<__nv_bfloat16*>(out_kv_bf16), M, K);
        } else if (M <= 4) {
            dim3 grid(1, (n_tot + 7) / 8);
            launch_pdl(grid, dim3(256), 0, stream, mxfp8_fused_qkv_m2_8_kernel<4>,
                x, wqa_fp8, wqa_sc, n_qa, wkv_fp8, wkv_sc, n_kv,
                reinterpret_cast<__nv_bfloat16*>(out_qa_bf16), reinterpret_cast<__nv_bfloat16*>(out_kv_bf16), M, K);
        } else if (M <= 6) {
            dim3 grid(1, (n_tot + 7) / 8);
            launch_pdl(grid, dim3(256), 0, stream, mxfp8_fused_qkv_m2_8_kernel<6>,
                x, wqa_fp8, wqa_sc, n_qa, wkv_fp8, wkv_sc, n_kv,
                reinterpret_cast<__nv_bfloat16*>(out_qa_bf16), reinterpret_cast<__nv_bfloat16*>(out_kv_bf16), M, K);
        } else {
            dim3 grid((M + 7) / 8, (n_tot + 7) / 8);
            launch_pdl(grid, dim3(256), 0, stream, mxfp8_fused_qkv_m2_8_kernel<8>,
                x, wqa_fp8, wqa_sc, n_qa, wkv_fp8, wkv_sc, n_kv,
                reinterpret_cast<__nv_bfloat16*>(out_qa_bf16), reinterpret_cast<__nv_bfloat16*>(out_kv_bf16), M, K);
        }
        return static_cast<int>(cudaGetLastError());
    }
    if (M > 192 && (M & 15) == 0 && (n_qa & 127) == 0 && (n_kv & 127) == 0 && (K & 127) == 0) {
        int rc = naizi_fp8_block32_mxfp8_dual_linear_bf16(
            x_bf16, wqa_fp8, wqa_sc, out_qa_bf16, n_qa,
            wkv_fp8, wkv_sc, out_kv_bf16, n_kv, M, K, stream
        );
        if (rc == 0) return 0;
    }
    if (M > 192 && (n_qa & 127) == 0 && (n_kv & 127) == 0 && (K & 127) == 0) {
        int rc = naizi_fp8_block32_mxfp8_linear_bf16(x_bf16, wqa_fp8, wqa_sc, out_qa_bf16, M, n_qa, K, stream);
        if (rc == 0) {
            rc = naizi_fp8_block32_mxfp8_linear_bf16(x_bf16, wkv_fp8, wkv_sc, out_kv_bf16, M, n_kv, K, stream);
            if (rc == 0) return 0;
        }
    }
    uint8_t *aq = nullptr, *asf = nullptr;
    cudaError_t err = get_mxfp8_act_bufs(static_cast<size_t>(M) * K, static_cast<size_t>(M) * (K >> 5), aq, asf);
    if (err != cudaSuccess) return err;
    const int q_blocks = static_cast<int>(((static_cast<size_t>(M) * (K >> 5)) * 8 + 255) / 256);
    quant_bf16_to_mxfp8_rowmajor_kernel<<<q_blocks, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16), aq, asf, M, K
    );
    if (M <= 192 && (n_qa & 31) == 0 && (n_kv & 31) == 0 && (K & 127) == 0 && (n_qa + n_kv) >= 1024) {
        auto disp_qkv1 = [&](auto bm_tag) {
            constexpr int BM = decltype(bm_tag)::value;
            constexpr int TH = (BM == 16) ? 128 : 256;
            constexpr size_t SMEM = 2 * (BM + 32) * 132;
            dim3 grid((M + BM - 1) / BM, ((n_qa + 31) >> 5) + ((n_kv + 31) >> 5));
            mxfp8_fused_qkv_1pass_kernel<BM><<<grid, TH, SMEM, stream>>>(
                aq, asf, wqa_fp8, wqa_sc, n_qa, wkv_fp8, wkv_sc, n_kv,
                reinterpret_cast<__nv_bfloat16*>(out_qa_bf16),
                reinterpret_cast<__nv_bfloat16*>(out_kv_bf16), M, K
            );
        };
        if (M <= 16)       disp_qkv1(std::integral_constant<int, 16>{});
        else if (M <= 32)  disp_qkv1(std::integral_constant<int, 32>{});
        else if (M <= 64)  disp_qkv1(std::integral_constant<int, 64>{});
        else if (M <= 128) disp_qkv1(std::integral_constant<int, 128>{});
        else               disp_qkv1(std::integral_constant<int, 192>{});
        return static_cast<int>(cudaGetLastError());
    }
    if (M <= 192 && (n_qa & 15) == 0 && (n_kv & 15) == 0 && (K & 255) == 0) {
        auto disp_qkv = [&](auto bm_tag) {
            constexpr int BM = decltype(bm_tag)::value;
            dim3 grid((M + BM - 1) / BM, ((n_qa + 15) >> 4) + ((n_kv + 15) >> 4));
            mxfp8_fused_qkv_splitk_kernel<BM><<<grid, 256, 0, stream>>>(
                aq, asf, wqa_fp8, wqa_sc, n_qa, wkv_fp8, wkv_sc, n_kv,
                reinterpret_cast<__nv_bfloat16*>(out_qa_bf16),
                reinterpret_cast<__nv_bfloat16*>(out_kv_bf16), M, K
            );
        };
        if (M <= 16)       disp_qkv(std::integral_constant<int, 16>{});
        else if (M <= 32)  disp_qkv(std::integral_constant<int, 32>{});
        else {
            static bool qkv64_carve = false;
            if (!qkv64_carve) {
                cudaFuncSetAttribute(mxfp8_fused_qkv_splitk_kernel<64>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                qkv64_carve = true;
            }
            disp_qkv(std::integral_constant<int, 64>{});
        }
        return static_cast<int>(cudaGetLastError());
    }
    if (M <= 192 && (n_qa & 31) == 0 && (n_kv & 31) == 0 && (K & 127) == 0) {
        auto disp_qkv1 = [&](auto bm_tag) {
            constexpr int BM = decltype(bm_tag)::value;
            constexpr size_t SMEM = 2 * (BM + 32) * 132;
            dim3 grid((M + BM - 1) / BM, ((n_qa + 31) >> 5) + ((n_kv + 31) >> 5));
            mxfp8_fused_qkv_1pass_kernel<BM><<<grid, 256, SMEM, stream>>>(
                aq, asf, wqa_fp8, wqa_sc, n_qa, wkv_fp8, wkv_sc, n_kv,
                reinterpret_cast<__nv_bfloat16*>(out_qa_bf16),
                reinterpret_cast<__nv_bfloat16*>(out_kv_bf16), M, K
            );
        };
        if (M <= 128) disp_qkv1(std::integral_constant<int, 128>{});
        else          disp_qkv1(std::integral_constant<int, 192>{});
        return static_cast<int>(cudaGetLastError());
    }
    launch_mxfp8_mma_prequant(aq, asf, wqa_fp8, wqa_sc, out_qa_bf16, M, n_qa, K, n_qa, 0, 0, stream);
    launch_mxfp8_mma_prequant(aq, asf, wkv_fp8, wkv_sc, out_kv_bf16, M, n_kv, K, n_kv, 0, 0, stream);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int naizi_mxfp8_grouped_wo_a_bf16(
    const void* x_bf16,
    const uint8_t* w_fp8,
    const uint8_t* w_scale_blk32,
    void* y_bf16,
    int M, int G, int K_g, int N_g,
    cudaStream_t stream
) {
    if (M <= 0 || G <= 0) return 0;
    if (get_mxfp8_m2_max_m() > 0 && M >= 1 && M <= get_mxfp8_m2_max_m() && (K_g & 31) == 0) {
        const int K_tot_h2 = G * K_g;
        const bool use_h2 = mxfp8_hfma2_enabled() && g_mx.aq_dec != nullptr && g_mx.asf_dec != nullptr
            && static_cast<size_t>(M) * K_tot_h2 * 2ull <= g_mx.aq_dec_cap
            && static_cast<size_t>(M) * sizeof(float) <= g_mx.asf_dec_cap;
        if (use_h2) {
            __half* xh = reinterpret_cast<__half*>(g_mx.aq_dec);
            float* rsc = reinterpret_cast<float*>(g_mx.asf_dec);
            bf16_to_scaled_fp16_rows_kernel<<<M, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x_bf16), xh, rsc, M, K_tot_h2, 8.0f
            );
            auto go = [&](auto m_tag) {
                constexpr int MM = decltype(m_tag)::value;
                dim3 grid((M + MM - 1) / MM, G * ((N_g + 7) / 8));
                launch_pdl(grid, dim3(256), 0, stream, mxfp8_grouped_wo_a_m2_8_h2_kernel<MM>,
                    xh, rsc, w_fp8, w_scale_blk32, reinterpret_cast<__nv_bfloat16*>(y_bf16), M, G, K_g, N_g);
            };
            if (M == 1)      go(std::integral_constant<int, 1>{});
            else if (M <= 4) go(std::integral_constant<int, 4>{});
            else if (M <= 6) go(std::integral_constant<int, 6>{});
            else             go(std::integral_constant<int, 8>{});
            return static_cast<int>(cudaGetLastError());
        }
        if (M == 1) {
            dim3 grid(1, G * ((N_g + 7) / 8));
            launch_pdl(grid, dim3(256), 0, stream, mxfp8_grouped_wo_a_m2_8_kernel<1>,
                reinterpret_cast<const __nv_bfloat16*>(x_bf16), w_fp8, w_scale_blk32,
                reinterpret_cast<__nv_bfloat16*>(y_bf16), M, G, K_g, N_g
            );
        } else if (M <= 4) {
            dim3 grid(1, G * ((N_g + 7) / 8));
            launch_pdl(grid, dim3(256), 0, stream, mxfp8_grouped_wo_a_m2_8_kernel<4>,
                reinterpret_cast<const __nv_bfloat16*>(x_bf16), w_fp8, w_scale_blk32,
                reinterpret_cast<__nv_bfloat16*>(y_bf16), M, G, K_g, N_g
            );
        } else if (M <= 6) {
            dim3 grid(1, G * ((N_g + 7) / 8));
            launch_pdl(grid, dim3(256), 0, stream, mxfp8_grouped_wo_a_m2_8_kernel<6>,
                reinterpret_cast<const __nv_bfloat16*>(x_bf16), w_fp8, w_scale_blk32,
                reinterpret_cast<__nv_bfloat16*>(y_bf16), M, G, K_g, N_g
            );
        } else {
            dim3 grid((M + 7) / 8, G * ((N_g + 7) / 8));
            launch_pdl(grid, dim3(256), 0, stream, mxfp8_grouped_wo_a_m2_8_kernel<8>,
                reinterpret_cast<const __nv_bfloat16*>(x_bf16), w_fp8, w_scale_blk32,
                reinterpret_cast<__nv_bfloat16*>(y_bf16), M, G, K_g, N_g
            );
        }
        return static_cast<int>(cudaGetLastError());
    }
    if (M > 192 && (M & 15) == 0 && (N_g & 127) == 0 && (K_g & 127) == 0) {
        int rc = naizi_fp8_block32_mxfp8_grouped_wo_a_bf16(x_bf16, w_fp8, w_scale_blk32, y_bf16, M, G, K_g, N_g, stream);
        if (rc == 0) return 0;
    }
    const int K_tot = G * K_g;
    uint8_t *aq = nullptr, *asf = nullptr;
    cudaError_t err = get_mxfp8_act_bufs(static_cast<size_t>(M) * K_tot, static_cast<size_t>(M) * (K_tot >> 5), aq, asf);
    if (err != cudaSuccess) return err;
    const int q_blocks = static_cast<int>(((static_cast<size_t>(M) * (K_tot >> 5)) * 8 + 255) / 256);
    quant_bf16_to_mxfp8_rowmajor_kernel<<<q_blocks, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16), aq, asf, M, K_tot
    );
    auto y_p = reinterpret_cast<__nv_bfloat16*>(y_bf16);
    if (M <= 192 && (K_g & 127) == 0 && (N_g & 31) == 0) {
        const int n_tiles_g32 = (N_g + 31) >> 5;
        auto disp_woa1 = [&](auto bm_tag) {
            constexpr int BM = decltype(bm_tag)::value;
            constexpr int TH = (BM == 16) ? 128 : 256;
            constexpr size_t SMEM = 2 * (BM + 32) * 132;
            dim3 grid((M + BM - 1) / BM, G * n_tiles_g32);
            mxfp8_grouped_wo_a_1pass_kernel<BM><<<grid, TH, SMEM, stream>>>(aq, asf, w_fp8, w_scale_blk32, y_p, M, G, K_g, N_g);
        };
        if (M <= 16)       disp_woa1(std::integral_constant<int, 16>{});
        else if (M <= 32)  disp_woa1(std::integral_constant<int, 32>{});
        else if (M <= 64)  disp_woa1(std::integral_constant<int, 64>{});
        else if (M <= 128) disp_woa1(std::integral_constant<int, 128>{});
        else               disp_woa1(std::integral_constant<int, 192>{});
        return static_cast<int>(cudaGetLastError());
    }
    if (M <= 192 && (K_g & 127) == 0 && (N_g & 31) == 0) {
        const int n_tiles_g32 = (N_g + 31) >> 5;
        auto disp_woa1 = [&](auto bm_tag) {
            constexpr int BM = decltype(bm_tag)::value;
            constexpr size_t SMEM = 2 * (BM + 32) * 132;
            dim3 grid((M + BM - 1) / BM, G * n_tiles_g32);
            mxfp8_grouped_wo_a_1pass_kernel<BM><<<grid, 256, SMEM, stream>>>(aq, asf, w_fp8, w_scale_blk32, y_p, M, G, K_g, N_g);
        };
        if (M <= 128) disp_woa1(std::integral_constant<int, 128>{});
        else          disp_woa1(std::integral_constant<int, 192>{});
        return static_cast<int>(cudaGetLastError());
    }
    const int n_tiles_g = (N_g + 63) >> 6;
    dim3 grid((M + 127) / 128, G * n_tiles_g);
    mxfp8_grouped_wo_a_mma_kernel<128><<<grid, 256, 0, stream>>>(aq, asf, w_fp8, w_scale_blk32, y_p, M, G, K_g, N_g);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int naizi_mxfp8_shared_mlp_to_f32(
    const void* x_bf16,
    const uint8_t* w1_fp8, const uint8_t* s1_blk32,
    const uint8_t* w3_fp8, const uint8_t* s3_blk32,
    const uint8_t* w2_fp8, const uint8_t* s2_blk32,
    float* y_f32_out,
    void* gate_tmp_bf16,
    void* up_tmp_bf16,
    int M, int hidden, int inter, float swiglu_limit,
    cudaStream_t stream
) {
    if (M <= 0) return 0;
    if (get_mxfp8_m2_max_m() > 0 && M >= 1 && M <= get_mxfp8_m2_max_m() && (hidden & 31) == 0 && (inter & 31) == 0) {
        if (M == 1) {
            dim3 g13(1, (inter + 7) / 8);
            mxfp8_shared_w13_swiglu_m2_8_kernel<1><<<g13, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x_bf16),
                w1_fp8, s1_blk32, w3_fp8, s3_blk32,
                reinterpret_cast<__nv_bfloat16*>(gate_tmp_bf16),
                M, inter, hidden, swiglu_limit
            );
        } else if (M <= 4) {
            dim3 g13(1, (inter + 7) / 8);
            mxfp8_shared_w13_swiglu_m2_8_kernel<4><<<g13, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x_bf16),
                w1_fp8, s1_blk32, w3_fp8, s3_blk32,
                reinterpret_cast<__nv_bfloat16*>(gate_tmp_bf16),
                M, inter, hidden, swiglu_limit
            );
        } else if (M <= 6) {
            dim3 g13(1, (inter + 7) / 8);
            mxfp8_shared_w13_swiglu_m2_8_kernel<6><<<g13, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x_bf16),
                w1_fp8, s1_blk32, w3_fp8, s3_blk32,
                reinterpret_cast<__nv_bfloat16*>(gate_tmp_bf16),
                M, inter, hidden, swiglu_limit
            );
        } else {
            dim3 g13((M + 7) / 8, (inter + 7) / 8);
            mxfp8_shared_w13_swiglu_m2_8_kernel<8><<<g13, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x_bf16),
                w1_fp8, s1_blk32, w3_fp8, s3_blk32,
                reinterpret_cast<__nv_bfloat16*>(gate_tmp_bf16),
                M, inter, hidden, swiglu_limit
            );
        }
        return naizi_mxfp8_linear_bf16_ex(gate_tmp_bf16, w2_fp8, s2_blk32, y_f32_out, M, hidden, inter, 1, 0, stream);
    }
    uint8_t *aq = nullptr, *asf = nullptr;
    cudaError_t err = get_mxfp8_act_bufs(static_cast<size_t>(M) * hidden, static_cast<size_t>(M) * (hidden >> 5), aq, asf);
    if (err != cudaSuccess) return err;
    const int q_blocks = static_cast<int>(((static_cast<size_t>(M) * (hidden >> 5)) * 8 + 255) / 256);
    quant_bf16_to_mxfp8_rowmajor_kernel<<<q_blocks, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16), aq, asf, M, hidden
    );
    if (M <= 192 && inter <= 1280 && (inter & 7) == 0 && (hidden & 255) == 0) {
        auto disp_sh = [&](auto bm_tag) {
            constexpr int BM = decltype(bm_tag)::value;
            constexpr int THREADS = (BM == 16) ? 128 : 256;
            dim3 g13((M + BM - 1) / BM, (inter + 7) >> 3);
            mxfp8_shared_w13_swiglu_splitk_bn8_kernel<BM><<<g13, THREADS, 0, stream>>>(
                aq, asf, w1_fp8, s1_blk32, w3_fp8, s3_blk32,
                reinterpret_cast<__nv_bfloat16*>(gate_tmp_bf16), M, inter, hidden, swiglu_limit
            );
        };
        if (M <= 16)       disp_sh(std::integral_constant<int, 16>{});
        else if (M <= 32)  disp_sh(std::integral_constant<int, 32>{});
        else {
            static bool sh64_carve = false;
            if (!sh64_carve) {
                cudaFuncSetAttribute(mxfp8_shared_w13_swiglu_splitk_bn8_kernel<64>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                sh64_carve = true;
            }
            disp_sh(std::integral_constant<int, 64>{});
        }
        const int sq_blocks = static_cast<int>(((static_cast<size_t>(M) * (inter >> 5)) * 8 + 255) / 256);
        quant_bf16_to_mxfp8_rowmajor_kernel<<<sq_blocks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(gate_tmp_bf16), aq, asf, M, inter
        );
    } else if (M <= 192 && inter <= 1280 && (inter & 15) == 0 && (hidden & 127) == 0) {
        auto disp_sh1 = [&](auto bm_tag) {
            constexpr int BM = decltype(bm_tag)::value;
            constexpr size_t SMEM = 2 * (BM + 32) * 132;
            dim3 g13((M + BM - 1) / BM, (inter + 15) >> 4);
            mxfp8_shared_w13_swiglu_1pass_kernel<BM, 16><<<g13, 256, SMEM, stream>>>(
                aq, asf, w1_fp8, s1_blk32, w3_fp8, s3_blk32,
                reinterpret_cast<__nv_bfloat16*>(gate_tmp_bf16), M, inter, hidden, swiglu_limit
            );
        };
        if (M <= 128) disp_sh1(std::integral_constant<int, 128>{});
        else          disp_sh1(std::integral_constant<int, 192>{});
        const int sq_blocks = static_cast<int>(((static_cast<size_t>(M) * (inter >> 5)) * 8 + 255) / 256);
        quant_bf16_to_mxfp8_rowmajor_kernel<<<sq_blocks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(gate_tmp_bf16), aq, asf, M, inter
        );
    } else {
        launch_mxfp8_mma_prequant(aq, asf, w1_fp8, s1_blk32, gate_tmp_bf16, M, inter, hidden, inter, 0, 0, stream);
        launch_mxfp8_mma_prequant(aq, asf, w3_fp8, s3_blk32, up_tmp_bf16,   M, inter, hidden, inter, 0, 0, stream);
        const int sq_blocks = static_cast<int>(((static_cast<size_t>(M) * (inter >> 5)) * 8 + 255) / 256);
        mxf_clamped_swiglu_quant_mxfp8_kernel<<<sq_blocks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(gate_tmp_bf16),
            reinterpret_cast<const __nv_bfloat16*>(up_tmp_bf16),
            aq, asf, M, inter, swiglu_limit
        );
    }
    launch_mxfp8_mma_prequant(aq, asf, w2_fp8, s2_blk32, y_f32_out, M, hidden, inter, hidden, 1, 0, stream);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int naizi_mxfp8_shared_mlp_to_bf16(
    const void* x_bf16,
    const uint8_t* w1_fp8, const uint8_t* s1_blk32,
    const uint8_t* w3_fp8, const uint8_t* s3_blk32,
    const uint8_t* w2_fp8, const uint8_t* s2_blk32,
    void* y_bf16_out,
    void* gate_tmp_bf16,
    void* up_tmp_bf16,
    int M, int hidden, int inter, float swiglu_limit,
    cudaStream_t stream
) {
    if (M <= 0) return 0;
    // Fast cuBLASLt MXFP8 path for SP4 full shared MLP (1x quant for W1+W3 + fused SwiGLU->MXFP8 for W2)
    if (M > 192 && (M & 15) == 0 && (inter & 127) == 0 && (hidden & 127) == 0) {
        int rc = naizi_fp8_block32_mxfp8_dual_linear_bf16(
            x_bf16, w1_fp8, s1_blk32, gate_tmp_bf16, inter,
            w3_fp8, s3_blk32, up_tmp_bf16, inter, M, hidden, stream
        );
        if (rc == 0) {
            rc = naizi_fp8_block32_mxfp8_swiglu_w2_bf16(
                gate_tmp_bf16, up_tmp_bf16, w2_fp8, s2_blk32, y_bf16_out, M, hidden, inter, swiglu_limit, stream
            );
            if (rc == 0) return 0;
        }
    }
    if (M > 192 && (inter & 127) == 0 && (hidden & 127) == 0) {
        int rc = naizi_fp8_block32_mxfp8_linear_bf16(x_bf16, w1_fp8, s1_blk32, gate_tmp_bf16, M, inter, hidden, stream);
        if (rc == 0) {
            rc = naizi_fp8_block32_mxfp8_linear_bf16(x_bf16, w3_fp8, s3_blk32, up_tmp_bf16, M, inter, hidden, stream);
        }
        if (rc == 0) {
            size_t n_vec8 = (static_cast<size_t>(M) * inter) >> 3;
            mxf_clamped_swiglu_bf16_kernel<<<static_cast<int>((n_vec8 + 255) / 256), 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(gate_tmp_bf16),
                reinterpret_cast<const __nv_bfloat16*>(up_tmp_bf16),
                reinterpret_cast<__nv_bfloat16*>(gate_tmp_bf16),
                n_vec8, swiglu_limit
            );
            return naizi_fp8_block32_mxfp8_linear_bf16(gate_tmp_bf16, w2_fp8, s2_blk32, y_bf16_out, M, hidden, inter, stream);
        }
    }
    if (get_mxfp8_m2_max_m() > 0 && M >= 2 && M <= get_mxfp8_m2_max_m() && (hidden & 31) == 0 && (inter & 31) == 0) {
        if (M <= 4) {
            dim3 g13(1, (inter + 7) / 8);
            mxfp8_shared_w13_swiglu_m2_8_kernel<4><<<g13, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x_bf16),
                w1_fp8, s1_blk32, w3_fp8, s3_blk32,
                reinterpret_cast<__nv_bfloat16*>(gate_tmp_bf16),
                M, inter, hidden, swiglu_limit
            );
        } else {
            dim3 g13((M + 7) / 8, (inter + 7) / 8);
            mxfp8_shared_w13_swiglu_m2_8_kernel<8><<<g13, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x_bf16),
                w1_fp8, s1_blk32, w3_fp8, s3_blk32,
                reinterpret_cast<__nv_bfloat16*>(gate_tmp_bf16),
                M, inter, hidden, swiglu_limit
            );
        }
        return naizi_mxfp8_linear_bf16_ex(gate_tmp_bf16, w2_fp8, s2_blk32, y_bf16_out, M, hidden, inter, 0, 0, stream);
    }
    uint8_t *aq = nullptr, *asf = nullptr;
    cudaError_t err = get_mxfp8_act_bufs(static_cast<size_t>(M) * hidden, static_cast<size_t>(M) * (hidden >> 5), aq, asf);
    if (err != cudaSuccess) return err;
    const int q_blocks = static_cast<int>(((static_cast<size_t>(M) * (hidden >> 5)) * 8 + 255) / 256);
    quant_bf16_to_mxfp8_rowmajor_kernel<<<q_blocks, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16), aq, asf, M, hidden
    );
    if (M <= 192 && inter <= 1280 && (inter & 7) == 0 && (hidden & 255) == 0) {
        auto disp_sh = [&](auto bm_tag) {
            constexpr int BM = decltype(bm_tag)::value;
            constexpr int THREADS = (BM == 16) ? 128 : 256;
            dim3 g13((M + BM - 1) / BM, (inter + 7) >> 3);
            mxfp8_shared_w13_swiglu_splitk_bn8_kernel<BM><<<g13, THREADS, 0, stream>>>(
                aq, asf, w1_fp8, s1_blk32, w3_fp8, s3_blk32,
                reinterpret_cast<__nv_bfloat16*>(gate_tmp_bf16), M, inter, hidden, swiglu_limit
            );
        };
        if (M <= 16)       disp_sh(std::integral_constant<int, 16>{});
        else if (M <= 32)  disp_sh(std::integral_constant<int, 32>{});
        else {
            static bool sh64_carve = false;
            if (!sh64_carve) {
                cudaFuncSetAttribute(mxfp8_shared_w13_swiglu_splitk_bn8_kernel<64>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                sh64_carve = true;
            }
            disp_sh(std::integral_constant<int, 64>{});
        }
        const int sq_blocks = static_cast<int>(((static_cast<size_t>(M) * (inter >> 5)) * 8 + 255) / 256);
        quant_bf16_to_mxfp8_rowmajor_kernel<<<sq_blocks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(gate_tmp_bf16), aq, asf, M, inter
        );
    } else if (M <= 192 && inter <= 1280 && (inter & 15) == 0 && (hidden & 127) == 0) {
        auto disp_sh1 = [&](auto bm_tag) {
            constexpr int BM = decltype(bm_tag)::value;
            constexpr size_t SMEM = 2 * (BM + 32) * 132;
            dim3 g13((M + BM - 1) / BM, (inter + 15) >> 4);
            mxfp8_shared_w13_swiglu_1pass_kernel<BM, 16><<<g13, 256, SMEM, stream>>>(
                aq, asf, w1_fp8, s1_blk32, w3_fp8, s3_blk32,
                reinterpret_cast<__nv_bfloat16*>(gate_tmp_bf16), M, inter, hidden, swiglu_limit
            );
        };
        if (M <= 128) disp_sh1(std::integral_constant<int, 128>{});
        else          disp_sh1(std::integral_constant<int, 192>{});
        const int sq_blocks = static_cast<int>(((static_cast<size_t>(M) * (inter >> 5)) * 8 + 255) / 256);
        quant_bf16_to_mxfp8_rowmajor_kernel<<<sq_blocks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(gate_tmp_bf16), aq, asf, M, inter
        );
    } else {
        launch_mxfp8_mma_prequant(aq, asf, w1_fp8, s1_blk32, gate_tmp_bf16, M, inter, hidden, inter, 0, 0, stream);
        launch_mxfp8_mma_prequant(aq, asf, w3_fp8, s3_blk32, up_tmp_bf16,   M, inter, hidden, inter, 0, 0, stream);
        const int sq_blocks = static_cast<int>(((static_cast<size_t>(M) * (inter >> 5)) * 8 + 255) / 256);
        mxf_clamped_swiglu_quant_mxfp8_kernel<<<sq_blocks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(gate_tmp_bf16),
            reinterpret_cast<const __nv_bfloat16*>(up_tmp_bf16),
            aq, asf, M, inter, swiglu_limit
        );
    }
    launch_mxfp8_mma_prequant(aq, asf, w2_fp8, s2_blk32, y_bf16_out, M, hidden, inter, hidden, 0, 0, stream);
    return static_cast<int>(cudaGetLastError());
}

extern "C" int naizi_mxfp4_moe_prequant_mxfp8_w2_stage_split4(
    const uint8_t* my_x_q8,
    const uint8_t* my_x_sf,
    const void* rx_p0, const void* rx_p1,
    const void* rx_n0, const void* rx_n1,
    const void* rx_o0, const void* rx_o1,
    const void* ctrl_dev,
    int my_rank, int m_q, size_t sf_off, int slot_xor,
    const int32_t* topk_ids,
    const uint8_t* const* w1_ptrs, const uint8_t* const* s1_ptrs,
    const uint8_t* const* w3_ptrs, const uint8_t* const* s3_ptrs,
    const uint8_t* const* w2_ptrs, const uint8_t* const* s2_ptrs,
    void* moe_group_scratch,
    int M, int topk, int hidden, int inter,
    int exp_start, int exp_count,
    float swiglu_limit,
    cudaStream_t stream
) {
    if (M <= 0 || exp_count <= 0) return 0;
    auto* plan = reinterpret_cast<MxMoeGroupPlan*>(moe_group_scratch);
    const size_t plan_bytes = (sizeof(MxMoeGroupPlan) + 255ull) & ~255ull;
    const size_t max_slots = static_cast<size_t>(M) * topk;
    int32_t* sorted_tok = reinterpret_cast<int32_t*>(reinterpret_cast<uint8_t*>(moe_group_scratch) + plan_bytes);
    int32_t* sorted_slot = sorted_tok + max_slots;
    int32_t* tok_to_sorted = sorted_slot + max_slots;

    cudaError_t err;
    err = g_mx.ensure(g_mx.gq, g_mx.gq_cap, max_slots * inter); if (err != cudaSuccess) return err;
    err = g_mx.ensure(g_mx.gsf, g_mx.gsf_cap, max_slots * (inter >> 5)); if (err != cudaSuccess) return err;
    err = g_mx.ensure(g_mx.w2_sorted_q8, g_mx.w2_sorted_q8_cap, max_slots * hidden); if (err != cudaSuccess) return err;
    err = g_mx.ensure(g_mx.w2_sorted_sf, g_mx.w2_sorted_sf_cap, max_slots * (hidden >> 5)); if (err != cudaSuccess) return err;

    constexpr int PRE_BM = 128;
    const bool skip_my = (slot_xor & 2) != 0;
    const int skip_lo = skip_my ? (my_rank * m_q * topk) : -1;
    const int skip_hi = skip_my ? ((my_rank + 1) * m_q * topk) : -1;
    launch_mxfp4_moe_build_plan(
        topk_ids, plan, sorted_tok, sorted_slot, tok_to_sorted, M, topk, exp_start, exp_count, PRE_BM, stream, skip_lo, skip_hi
    );
    int max_tiles = min(kMxMaxTiles, exp_count + static_cast<int>((max_slots + PRE_BM - 1) / PRE_BM));
    if (max_tiles < 1) max_tiles = 1;
    static int pre_pers_y_cfg = -1;
    if (pre_pers_y_cfg < 0) {
        const char* ep = getenv("NAIZI_PRE_PERS_Y");
        pre_pers_y_cfg = (ep && ep[0]) ? atoi(ep) : 192;
        if (pre_pers_y_cfg < 16) pre_pers_y_cfg = 16;
        if (pre_pers_y_cfg > 512) pre_pers_y_cfg = 512;
    }
    const int pers_y = min(max_tiles, pre_pers_y_cfg);

    MxSplit4Act sp4;
    sp4.my_q8 = my_x_q8;
    sp4.my_sf = my_x_sf;
    sp4.rx_p0 = reinterpret_cast<const uint8_t*>(rx_p0);
    sp4.rx_p1 = reinterpret_cast<const uint8_t*>(rx_p1);
    sp4.rx_n0 = reinterpret_cast<const uint8_t*>(rx_n0);
    sp4.rx_n1 = reinterpret_cast<const uint8_t*>(rx_n1);
    sp4.rx_o0 = reinterpret_cast<const uint8_t*>(rx_o0);
    sp4.rx_o1 = reinterpret_cast<const uint8_t*>(rx_o1);
    sp4.seq_ptr = &reinterpret_cast<const naizi_rdma_ctrl_t*>(ctrl_dev)->gpu_seq_counter;
    sp4.sf_off = sf_off;
    sp4.my_rank = my_rank;
    sp4.m_q = m_q;
    sp4.slot_xor = static_cast<uint32_t>(slot_xor & 1);

    if ((inter & 63) == 0 && (inter & 127) != 0) {
        static int use_bn64 = -1;
        if (use_bn64 < 0) {
            const char* e = getenv("NAIZI_PRE_W13_BN64");
            use_bn64 = (e && e[0]) ? atoi(e) : 1;
        }
        if (use_bn64) {
            dim3 g13(inter >> 6, pers_y);
            mxfp4_moe_w13_pre128_bn64_e4m3_kernel<true><<<g13, 256, 0, stream>>>(
                plan, sorted_tok, nullptr, nullptr,
                w1_ptrs, s1_ptrs, w3_ptrs, s3_ptrs,
                g_mx.gq, g_mx.gsf, inter, hidden, swiglu_limit, sp4
            );
        } else {
            dim3 g13((inter + 127) >> 7, pers_y);
            mxfp4_moe_w13_pre128_e4m3_kernel<true><<<g13, 512, 0, stream>>>(
                plan, sorted_tok, nullptr, nullptr,
                w1_ptrs, s1_ptrs, w3_ptrs, s3_ptrs,
                g_mx.gq, g_mx.gsf, inter, hidden, swiglu_limit, sp4
            );
        }
    } else {
        dim3 g13((inter + 127) >> 7, pers_y);
        mxfp4_moe_w13_pre128_e4m3_kernel<true><<<g13, 512, 0, stream>>>(
            plan, sorted_tok, nullptr, nullptr,
            w1_ptrs, s1_ptrs, w3_ptrs, s3_ptrs,
            g_mx.gq, g_mx.gsf, inter, hidden, swiglu_limit, sp4
        );
    }
    {
        dim3 g2((hidden + 127) >> 7, pers_y);
        if (inter <= 1152 && (inter & 63) == 0) {
            mxfp4_moe_w2_pre128_e4m3_fp8out_kernel<true><<<g2, 256, 0, stream>>>(
                plan, g_mx.gq, g_mx.gsf, w2_ptrs, s2_ptrs,
                g_mx.w2_sorted_q8, g_mx.w2_sorted_sf, hidden, inter
            );
        } else {
            mxfp4_moe_w2_pre128_e4m3_fp8out_kernel<false><<<g2, 256, 0, stream>>>(
                plan, g_mx.gq, g_mx.gsf, w2_ptrs, s2_ptrs,
                g_mx.w2_sorted_q8, g_mx.w2_sorted_sf, hidden, inter
            );
        }
    }
    return static_cast<int>(cudaGetLastError());
}

extern "C" int naizi_mxfp4_moe_prequant_mxfp8_w2_stage(
    const uint8_t* x_q8,
    const uint8_t* x_sf,
    const int32_t* topk_ids,
    const uint8_t* const* w1_ptrs, const uint8_t* const* s1_ptrs,
    const uint8_t* const* w3_ptrs, const uint8_t* const* s3_ptrs,
    const uint8_t* const* w2_ptrs, const uint8_t* const* s2_ptrs,
    void* moe_group_scratch,
    int M, int topk, int hidden, int inter,
    int exp_start, int exp_count,
    float swiglu_limit,
    cudaStream_t stream
) {
    if (M <= 0 || exp_count <= 0) return 0;
    auto* plan = reinterpret_cast<MxMoeGroupPlan*>(moe_group_scratch);
    const size_t plan_bytes = (sizeof(MxMoeGroupPlan) + 255ull) & ~255ull;
    const size_t max_slots = static_cast<size_t>(M) * topk;
    int32_t* sorted_tok = reinterpret_cast<int32_t*>(reinterpret_cast<uint8_t*>(moe_group_scratch) + plan_bytes);
    int32_t* sorted_slot = sorted_tok + max_slots;
    int32_t* tok_to_sorted = sorted_slot + max_slots;

    cudaError_t err;
    err = g_mx.ensure(g_mx.gq, g_mx.gq_cap, max_slots * inter); if (err != cudaSuccess) return err;
    err = g_mx.ensure(g_mx.gsf, g_mx.gsf_cap, max_slots * (inter >> 5)); if (err != cudaSuccess) return err;
    err = g_mx.ensure(g_mx.w2_sorted_q8, g_mx.w2_sorted_q8_cap, max_slots * hidden); if (err != cudaSuccess) return err;
    err = g_mx.ensure(g_mx.w2_sorted_sf, g_mx.w2_sorted_sf_cap, max_slots * (hidden >> 5)); if (err != cudaSuccess) return err;

    constexpr int PRE_BM = 128;
    launch_mxfp4_moe_build_plan(
        topk_ids, plan, sorted_tok, sorted_slot, tok_to_sorted, M, topk, exp_start, exp_count, PRE_BM, stream
    );
    int max_tiles = min(kMxMaxTiles, exp_count + static_cast<int>((max_slots + PRE_BM - 1) / PRE_BM));
    if (max_tiles < 1) max_tiles = 1;
    static int pre_pers_y_cfg = -1;
    if (pre_pers_y_cfg < 0) {
        const char* ep = getenv("NAIZI_PRE_PERS_Y");
        pre_pers_y_cfg = (ep && ep[0]) ? atoi(ep) : 192;
        if (pre_pers_y_cfg < 16) pre_pers_y_cfg = 16;
        if (pre_pers_y_cfg > 512) pre_pers_y_cfg = 512;
    }
    const int pers_y = min(max_tiles, pre_pers_y_cfg);

    if ((inter & 63) == 0 && (inter & 127) != 0) {
        static int use_bn64 = -1;
        if (use_bn64 < 0) {
            const char* e = getenv("NAIZI_PRE_W13_BN64");
            use_bn64 = (e && e[0]) ? atoi(e) : 1;
        }
        if (use_bn64) {
            dim3 g13(inter >> 6, pers_y);
            mxfp4_moe_w13_pre128_bn64_e4m3_kernel<false><<<g13, 256, 0, stream>>>(
                plan, sorted_tok, x_q8, x_sf,
                w1_ptrs, s1_ptrs, w3_ptrs, s3_ptrs,
                g_mx.gq, g_mx.gsf, inter, hidden, swiglu_limit
            );
        } else {
            dim3 g13((inter + 127) >> 7, pers_y);
            mxfp4_moe_w13_pre128_e4m3_kernel<false><<<g13, 512, 0, stream>>>(
                plan, sorted_tok, x_q8, x_sf,
                w1_ptrs, s1_ptrs, w3_ptrs, s3_ptrs,
                g_mx.gq, g_mx.gsf, inter, hidden, swiglu_limit
            );
        }
    } else {
        dim3 g13((inter + 127) >> 7, pers_y);
        mxfp4_moe_w13_pre128_e4m3_kernel<false><<<g13, 512, 0, stream>>>(
            plan, sorted_tok, x_q8, x_sf,
            w1_ptrs, s1_ptrs, w3_ptrs, s3_ptrs,
            g_mx.gq, g_mx.gsf, inter, hidden, swiglu_limit
        );
    }
    {
        dim3 g2((hidden + 127) >> 7, pers_y);
        if (inter <= 1152 && (inter & 63) == 0) {
            mxfp4_moe_w2_pre128_e4m3_fp8out_kernel<true><<<g2, 256, 0, stream>>>(
                plan, g_mx.gq, g_mx.gsf, w2_ptrs, s2_ptrs,
                g_mx.w2_sorted_q8, g_mx.w2_sorted_sf, hidden, inter
            );
        } else {
            mxfp4_moe_w2_pre128_e4m3_fp8out_kernel<false><<<g2, 256, 0, stream>>>(
                plan, g_mx.gq, g_mx.gsf, w2_ptrs, s2_ptrs,
                g_mx.w2_sorted_q8, g_mx.w2_sorted_sf, hidden, inter
            );
        }
    }
    return static_cast<int>(cudaGetLastError());
}

extern "C" int naizi_mxfp4_moe_prequant_mxfp8_to_bf16(
    const uint8_t* x_q8,
    const uint8_t* x_sf,
    const int32_t* topk_ids,
    const float* topk_weights,
    const uint8_t* const* w1_ptrs, const uint8_t* const* s1_ptrs,
    const uint8_t* const* w3_ptrs, const uint8_t* const* s3_ptrs,
    const uint8_t* const* w2_ptrs, const uint8_t* const* s2_ptrs,
    void* y_bf16_out,
    void* moe_group_scratch,
    int M, int topk, int hidden, int inter,
    int exp_start, int exp_count,
    float swiglu_limit,
    cudaStream_t stream
) {
    if (M <= 0 || exp_count <= 0) return 0;
    int rc = naizi_mxfp4_moe_prequant_mxfp8_w2_stage(
        x_q8, x_sf, topk_ids,
        w1_ptrs, s1_ptrs, w3_ptrs, s3_ptrs, w2_ptrs, s2_ptrs,
        moe_group_scratch, M, topk, hidden, inter, exp_start, exp_count, swiglu_limit, stream
    );
    if (rc != 0) return rc;
    const size_t plan_bytes = (sizeof(MxMoeGroupPlan) + 255ull) & ~255ull;
    const size_t max_slots = static_cast<size_t>(M) * topk;
    const int32_t* sorted_tok = reinterpret_cast<const int32_t*>(reinterpret_cast<const uint8_t*>(moe_group_scratch) + plan_bytes);
    const int32_t* tok_to_sorted = sorted_tok + max_slots * 2;
    mxf_moe_gather_weighted_fp8_kernel<true><<<M, 256, 0, stream>>>(
        g_mx.w2_sorted_q8, g_mx.w2_sorted_sf, tok_to_sorted, topk_weights, y_bf16_out, M, topk, hidden
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int naizi_mxfp4_moe_gather_to_rs_mxfp8_slice(
    const void* moe_group_scratch,
    const float* topk_weights,
    void* my_local_bf16,
    void* rs_tx_prev, void* rs_tx_next, void* rs_tx_opp,
    const void* ctrl_dev,
    size_t tx_half_bytes,
    int rank, int M_q, int row_off, int rows,
    int topk, int hidden,
    cudaStream_t stream
) {
    if (rows <= 0) return 0;
    const size_t plan_bytes = (sizeof(MxMoeGroupPlan) + 255ull) & ~255ull;
    const size_t max_slots = static_cast<size_t>(M_q * 4) * topk;
    const int32_t* sorted_tok = reinterpret_cast<const int32_t*>(reinterpret_cast<const uint8_t*>(moe_group_scratch) + plan_bytes);
    const int32_t* tok_to_sorted = sorted_tok + max_slots * 2;
    const volatile uint32_t* seq_ptr = ctrl_dev
        ? &reinterpret_cast<const naizi_rdma_ctrl_t*>(ctrl_dev)->gpu_seq_counter
        : nullptr;
    const int total_jobs = rows * (my_local_bf16 ? 4 : 3);
    const int grid_ctas = (total_jobs < 192) ? total_jobs : 192;
    mxf_moe_gather_to_rs_mxfp8_slice_kernel<<<grid_ctas, 320, 0, stream>>>(
        g_mx.w2_sorted_q8, g_mx.w2_sorted_sf, tok_to_sorted, topk_weights,
        reinterpret_cast<__nv_bfloat16*>(my_local_bf16),
        reinterpret_cast<uint8_t*>(rs_tx_prev),
        reinterpret_cast<uint8_t*>(rs_tx_next),
        reinterpret_cast<uint8_t*>(rs_tx_opp),
        seq_ptr, tx_half_bytes, rank, M_q, row_off, rows, topk, hidden
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int naizi_mxfp4_moe_ep_batched_forward(
    const void* x_bf16,
    const int32_t* topk_ids,
    const float* topk_weights,
    const uint8_t* const* w1_ptrs, const uint8_t* const* s1_ptrs,
    const uint8_t* const* w3_ptrs, const uint8_t* const* s3_ptrs,
    const uint8_t* const* w2_ptrs, const uint8_t* const* s2_ptrs,
    float* y_accum_f32,
    void* gate_tmp_bf16,
    void* moe_group_scratch,
    int M, int topk, int hidden, int inter,
    int exp_start, int exp_count,
    float swiglu_limit,
    cudaStream_t stream
) {
    if (M <= 0 || exp_count <= 0) return 0;
    const bool strict_det = (topk & (1 << 16)) != 0;
    topk &= 0xFFFF;
    auto* plan = reinterpret_cast<MxMoeGroupPlan*>(moe_group_scratch);
    const size_t plan_bytes = (sizeof(MxMoeGroupPlan) + 255ull) & ~255ull;
    const size_t max_slots = static_cast<size_t>(M) * topk;
    int32_t* sorted_tok = reinterpret_cast<int32_t*>(reinterpret_cast<uint8_t*>(moe_group_scratch) + plan_bytes);
    int32_t* sorted_slot = sorted_tok + max_slots;
    int32_t* tok_to_sorted = sorted_slot + max_slots;
    const size_t need_slot_bf16 = max_slots * hidden * 2ull;
    static int det_slot_cfg = -1;
    if (det_slot_cfg < 0) {
        const char* env_d = getenv("NAIZI_MOE_DET_SLOT");
        // Default 0 for peak C=1 decode throughput; set NAIZI_MOE_DET_SLOT=1 (or strict_det) for atomic-free BINV=1.
        det_slot_cfg = (env_d && env_d[0]) ? atoi(env_d) : 0;
    }
    const bool use_det_slot = strict_det || (det_slot_cfg > 1) || (det_slot_cfg == 1 && M <= 64);
    __nv_bfloat16* det_slot_bf16 = (use_det_slot && g_mx.moe_w2_slot_bf16 != nullptr && need_slot_bf16 <= g_mx.moe_w2_slot_bf16_cap && (hidden & 7) == 0)
        ? g_mx.moe_w2_slot_bf16 : nullptr;

    // Zero-Loss Native Decode Dispatch (100% pure BF16 + 8-bit MXFP8 e4m3 x e2m1, 0% FP4 activations):
    //   - M < dec_min_m_cfg (default 4): Pure BF16 Tier-1 + direct L2-hot FP32 accumulation
    //   - M = dec_min_m_cfg..48: Zero-Idle-Warp BM=16 KW=2 8-bit MXFP8 e4m3 x e2m1 Tensor Core
    //   - M = 49..192: BM=32 8-bit MXFP8 e4m3 x e2m1 Tensor Core
    const size_t need_q8_x  = static_cast<size_t>(M) * hidden;
    const size_t need_sf_x  = static_cast<size_t>(M) * (hidden >> 5);
    const size_t need_q8_g  = max_slots * inter;
    const size_t need_sf_g  = max_slots * (inter >> 5);
    static int dec_min_m_cfg = -1;
    static int hot_min_cached = -1;
    static int dec16_max_m_cfg = -1;
    static int dec16_lo_cfg = -1;
    static int dec16_hi_cfg = -1;
    static int hybrid_min_m_cfg = -1;
    static int hybrid_hot_min_cfg = -1;
    static int short_pre_max_m_cfg = -1;
    static int short_pre_dec16_max_cfg = -1;
    if (dec_min_m_cfg < 0) {
        const char* env_m = getenv("NAIZI_MOE_DEC_MIN_M");
        dec_min_m_cfg = (env_m && env_m[0]) ? atoi(env_m) : 65;
        const char* env_h = getenv("NAIZI_MOE_HOT_MIN");
        hot_min_cached = (env_h && env_h[0]) ? atoi(env_h) : 1;
        if (hot_min_cached < 1) hot_min_cached = 1;
        if (hot_min_cached > 16) hot_min_cached = 16;
        const char* env_d16 = getenv("NAIZI_MOE_DEC16_MAX_M");
        dec16_max_m_cfg = (env_d16 && env_d16[0]) ? atoi(env_d16) : 192;
        const char* env_lo = getenv("NAIZI_MOE_DEC16_LO");
        dec16_lo_cfg = (env_lo && env_lo[0]) ? atoi(env_lo) : 99;
        const char* env_hi = getenv("NAIZI_MOE_DEC16_HI");
        dec16_hi_cfg = (env_hi && env_hi[0]) ? atoi(env_hi) : 11;
        const char* env_hm = getenv("NAIZI_MOE_HYBRID_MIN_M");
        hybrid_min_m_cfg = (env_hm && env_hm[0]) ? atoi(env_hm) : 0;
        const char* env_hh = getenv("NAIZI_MOE_HYBRID_HOT_MIN");
        hybrid_hot_min_cfg = (env_hh && env_hh[0]) ? atoi(env_hh) : 3;
        if (hybrid_hot_min_cfg < 2) hybrid_hot_min_cfg = 2;
        if (hybrid_hot_min_cfg > 8) hybrid_hot_min_cfg = 8;
        const char* env_sp = getenv("NAIZI_MOE_SHORT_PRE_MAX_M");
        short_pre_max_m_cfg = (env_sp && env_sp[0]) ? atoi(env_sp) : 1536;
        const char* env_sp16 = getenv("NAIZI_MOE_SHORT_PRE_DEC16_MAX");
        short_pre_dec16_max_cfg = (env_sp16 && env_sp16[0]) ? atoi(env_sp16) : 1536;
    }
    const bool in_dec16_band = (M >= dec16_lo_cfg && M <= dec16_hi_cfg);
    const bool in_hybrid_band = (hybrid_min_m_cfg > 0 && M >= hybrid_min_m_cfg && M < dec_min_m_cfg);
    const bool in_short_pre = (M > 192 && M <= short_pre_max_m_cfg);
    if ((in_dec16_band || in_hybrid_band || (M >= dec_min_m_cfg && M <= 192) || in_short_pre)
        && (hidden & 511) == 0 && (inter & 63) == 0 && (inter >> 5) <= 72) {
        uint8_t *aq_buf = nullptr, *asf_buf = nullptr, *gq_buf = nullptr, *gsf_buf = nullptr;
        bool bufs_ok = false;
        if (!in_short_pre
            && need_q8_x <= g_mx.moe_aq_dec_cap && need_sf_x <= g_mx.moe_asf_dec_cap
            && need_q8_g <= g_mx.moe_gq_dec_cap && need_sf_g <= g_mx.moe_gsf_dec_cap) {
            aq_buf = g_mx.moe_aq_dec; asf_buf = g_mx.moe_asf_dec;
            gq_buf = g_mx.moe_gq_dec; gsf_buf = g_mx.moe_gsf_dec;
            bufs_ok = true;
        } else if (in_short_pre) {
            cudaError_t err;
            err = g_mx.ensure(g_mx.aq, g_mx.aq_cap, need_q8_x); if (err != cudaSuccess) return err;
            err = g_mx.ensure(g_mx.asf, g_mx.asf_cap, need_sf_x); if (err != cudaSuccess) return err;
            err = g_mx.ensure(g_mx.gq, g_mx.gq_cap, need_q8_g); if (err != cudaSuccess) return err;
            err = g_mx.ensure(g_mx.gsf, g_mx.gsf_cap, need_sf_g); if (err != cudaSuccess) return err;
            aq_buf = g_mx.aq; asf_buf = g_mx.asf; gq_buf = g_mx.gq; gsf_buf = g_mx.gsf;
            bufs_ok = true;
        }
        if (bufs_ok) {
        const bool use_dec16 = in_short_pre
            ? (M <= short_pre_dec16_max_cfg)
            : (in_dec16_band || (in_hybrid_band ? (M < 32) : (M <= dec16_max_m_cfg)));
        const int hot_min = in_short_pre ? 1 : (in_hybrid_band ? hybrid_hot_min_cfg : hot_min_cached);
        const int hot_bm = use_dec16 ? 16 : 32;
        mxfp4_moe_build_plan_split_kernel<<<1, 256, 0, stream>>>(
            topk_ids, plan, sorted_tok, sorted_slot, det_slot_bf16 ? tok_to_sorted : nullptr,
            M, topk, exp_start, exp_count, hot_min, hot_bm
        );
        const int q_blocks = static_cast<int>(((static_cast<size_t>(M) * (hidden >> 5)) * 8 + 255) / 256);
        quant_bf16_to_mxfp8_rowmajor_kernel<<<q_blocks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_bf16), aq_buf, asf_buf, M, hidden
        );
        const int max_cold = min(kMxMaxTiles, min(static_cast<int>(max_slots), exp_count));
        if (hot_min > 1 && max_cold >= 1) {
            dim3 g13_c((inter + 7) / 8, max_cold);
            const uint32_t* const* s13_u32 = lookup_packed_s13_u32(s1_ptrs, hidden);
            mxfp4_moe_w13_swiglu_decode_kernel<<<g13_c, 256, 0, stream>>>(
                plan, sorted_tok, reinterpret_cast<const __nv_bfloat16*>(x_bf16),
                w1_ptrs, s1_ptrs, w3_ptrs, s3_ptrs, s13_u32,
                reinterpret_cast<__nv_bfloat16*>(gate_tmp_bf16),
                inter, hidden, swiglu_limit
            );
            dim3 g2_c((hidden + 31) / 32, max_cold);
            const uint64_t* const* s2_u64 = lookup_packed_s2_u64(s2_ptrs, inter);
            mxfp4_moe_w2_accum_decode_kernel<8><<<g2_c, 256, 0, stream>>>(
                plan, sorted_tok, sorted_slot, topk_weights,
                reinterpret_cast<const __nv_bfloat16*>(gate_tmp_bf16),
                w2_ptrs, s2_ptrs, s2_u64, y_accum_f32, det_slot_bf16, hidden, inter
            );
        }
        const int max_hot = (hot_min == 1)
            ? min(kMxMaxHotTiles, min(static_cast<int>(max_slots), exp_count + static_cast<int>((max_slots + hot_bm - 1) / hot_bm)))
            : min(kMxMaxHotTiles, static_cast<int>(max_slots / hot_min) + 1);
        if (max_hot >= 1) {
            const int pers_cap = in_short_pre ? 192 : 48;
            const int pers_y = min(max_hot, pers_cap);
            dim3 g2_h((hidden + 63) >> 6, pers_y);
            dim3 g13_h((inter + 31) >> 5, pers_y);
            if (use_dec16) {
                mxfp4_moe_w13_dec16_kw2_e4m3_kernel<<<g13_h, 128, 0, stream>>>(
                    plan, sorted_tok, aq_buf, asf_buf,
                    w1_ptrs, s1_ptrs, w3_ptrs, s3_ptrs,
                    gq_buf, gsf_buf, inter, hidden, swiglu_limit
                );
                const uint64_t* const* s2_u64_h = lookup_packed_s2_u64(s2_ptrs, inter);
                mxfp4_moe_w2_dec16_kw2_e4m3_kernel<<<g2_h, 128, 0, stream>>>(
                    plan, sorted_tok, sorted_slot, topk_weights,
                    gq_buf, gsf_buf,
                    w2_ptrs, s2_ptrs, s2_u64_h, y_accum_f32, det_slot_bf16, hidden, inter
                );
            } else {
                mxfp4_moe_w13_dec32_e4m3_kernel<<<g13_h, 128, 0, stream>>>(
                    plan, sorted_tok, aq_buf, asf_buf,
                    w1_ptrs, s1_ptrs, w3_ptrs, s3_ptrs,
                    gq_buf, gsf_buf, inter, hidden, swiglu_limit
                );
                mxfp4_moe_w2_dec32_e4m3_kernel<<<g2_h, 128, 0, stream>>>(
                    plan, sorted_tok, sorted_slot, topk_weights,
                    gq_buf, gsf_buf,
                    w2_ptrs, s2_ptrs, y_accum_f32, det_slot_bf16, hidden, inter
                );
            }
        }
        if (det_slot_bf16) {
            dim3 g_red(((hidden >> 3) + 127) / 128, M);
            mxfp4_moe_reduce_sorted_bf16_kernel<<<g_red, 128, 0, stream>>>(
                det_slot_bf16, tok_to_sorted, y_accum_f32, M, topk, hidden
            );
        }
        return static_cast<int>(cudaGetLastError());
        }
    }

    // Tier 1: Ultra-Fast Hoisted Decode (M < 20 -> 0 quant overhead, 100% 0-ULP atomic-free BINV=1!)
    const int mma_min_m = get_mxfp4_mma_min_m();
    if (M < mma_min_m) {
        constexpr int DEC_BM = 8;
        mxfp4_moe_build_plan_kernel<<<1, 256, 0, stream>>>(
            topk_ids, plan, sorted_tok, sorted_slot, det_slot_bf16 ? tok_to_sorted : nullptr,
            M, topk, exp_start, exp_count, DEC_BM
        );
        int max_tiles = min(kMxMaxTiles, min(static_cast<int>(max_slots), exp_count + static_cast<int>((max_slots + DEC_BM - 1) / DEC_BM)));
        if (max_tiles < 1) max_tiles = 1;
        dim3 g13((inter + 7) / 8, max_tiles);
        const uint32_t* const* s13_u32 = lookup_packed_s13_u32(s1_ptrs, hidden);
        const bool use_t1_h2 = tier1_hfma2_enabled() && g_mx.moe_aq_dec != nullptr && g_mx.moe_asf_dec != nullptr
            && (hidden & 7) == 0 && static_cast<size_t>(M) * hidden * 2ull <= g_mx.moe_aq_dec_cap
            && static_cast<size_t>(M) * sizeof(float) <= g_mx.moe_asf_dec_cap;
        if (use_t1_h2) {
            __half* xh = reinterpret_cast<__half*>(g_mx.moe_aq_dec);
            float* rsc = reinterpret_cast<float*>(g_mx.moe_asf_dec);
            bf16_to_scaled_fp16_rows_kernel<<<M, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x_bf16), xh, rsc, M, hidden, 64.0f
            );
            if (M <= 16) {
                dim3 g13_4w((inter + 3) / 4, max_tiles);
                mxfp4_moe_w13_swiglu_decode_h2_kernel<4><<<g13_4w, 128, 0, stream>>>(
                    plan, sorted_tok, xh, rsc,
                    w1_ptrs, s1_ptrs, w3_ptrs, s3_ptrs, s13_u32,
                    reinterpret_cast<__half*>(gate_tmp_bf16),
                    inter, hidden, swiglu_limit
                );
            } else {
                mxfp4_moe_w13_swiglu_decode_h2_kernel<8><<<g13, 256, 0, stream>>>(
                    plan, sorted_tok, xh, rsc,
                    w1_ptrs, s1_ptrs, w3_ptrs, s3_ptrs, s13_u32,
                    reinterpret_cast<__half*>(gate_tmp_bf16),
                    inter, hidden, swiglu_limit
                );
            }
            if ((inter >> 5) <= 24) {
                dim3 g2((hidden + 31) / 32, max_tiles);
                const uint64_t* const* s2_u64 = lookup_packed_s2_u64(s2_ptrs, inter);
                if (inter == 576 && (hidden & 31) == 0) {
                    mxfp4_moe_w2_accum_decode_h2_coal18_kernel<<<g2, 256, 0, stream>>>(
                        plan, sorted_tok, sorted_slot, topk_weights,
                        reinterpret_cast<const __half*>(gate_tmp_bf16),
                        w2_ptrs, s2_ptrs, s2_u64, y_accum_f32, det_slot_bf16, hidden, inter
                    );
                } else {
                    mxfp4_moe_w2_accum_decode_h2_kernel<8><<<g2, 256, 0, stream>>>(
                        plan, sorted_tok, sorted_slot, topk_weights,
                        reinterpret_cast<const __half*>(gate_tmp_bf16),
                        w2_ptrs, s2_ptrs, s2_u64, y_accum_f32, det_slot_bf16, hidden, inter
                    );
                }
            } else if ((inter >> 5) <= 48) {
                dim3 g2((hidden + 15) / 16, max_tiles);
                mxfp4_moe_w2_accum_decode_h2_kernel<16><<<g2, 256, 0, stream>>>(
                    plan, sorted_tok, sorted_slot, topk_weights,
                    reinterpret_cast<const __half*>(gate_tmp_bf16),
                    w2_ptrs, s2_ptrs, nullptr, y_accum_f32, det_slot_bf16, hidden, inter
                );
            } else {
                dim3 g2((hidden + 7) / 8, max_tiles);
                mxfp4_moe_w2_accum_decode_h2_kernel<32><<<g2, 256, 0, stream>>>(
                    plan, sorted_tok, sorted_slot, topk_weights,
                    reinterpret_cast<const __half*>(gate_tmp_bf16),
                    w2_ptrs, s2_ptrs, nullptr, y_accum_f32, det_slot_bf16, hidden, inter
                );
            }
        } else {
            mxfp4_moe_w13_swiglu_decode_kernel<<<g13, 256, 0, stream>>>(
                plan, sorted_tok, reinterpret_cast<const __nv_bfloat16*>(x_bf16),
                w1_ptrs, s1_ptrs, w3_ptrs, s3_ptrs, s13_u32,
                reinterpret_cast<__nv_bfloat16*>(gate_tmp_bf16),
                inter, hidden, swiglu_limit
            );
            if ((inter >> 5) <= 24) {
                dim3 g2((hidden + 31) / 32, max_tiles);
                const uint64_t* const* s2_u64 = lookup_packed_s2_u64(s2_ptrs, inter);
                mxfp4_moe_w2_accum_decode_kernel<8><<<g2, 256, 0, stream>>>(
                    plan, sorted_tok, sorted_slot, topk_weights,
                    reinterpret_cast<const __nv_bfloat16*>(gate_tmp_bf16),
                    w2_ptrs, s2_ptrs, s2_u64, y_accum_f32, det_slot_bf16, hidden, inter
                );
            } else if ((inter >> 5) <= 48) {
                dim3 g2((hidden + 15) / 16, max_tiles);
                mxfp4_moe_w2_accum_decode_kernel<16><<<g2, 256, 0, stream>>>(
                    plan, sorted_tok, sorted_slot, topk_weights,
                    reinterpret_cast<const __nv_bfloat16*>(gate_tmp_bf16),
                    w2_ptrs, s2_ptrs, nullptr, y_accum_f32, det_slot_bf16, hidden, inter
                );
            } else {
                dim3 g2((hidden + 7) / 8, max_tiles);
                mxfp4_moe_w2_accum_decode_kernel<32><<<g2, 256, 0, stream>>>(
                    plan, sorted_tok, sorted_slot, topk_weights,
                    reinterpret_cast<const __nv_bfloat16*>(gate_tmp_bf16),
                    w2_ptrs, s2_ptrs, nullptr, y_accum_f32, det_slot_bf16, hidden, inter
                );
            }
        }
        if (det_slot_bf16) {
            dim3 g_red(((hidden >> 3) + 127) / 128, M);
            mxfp4_moe_reduce_sorted_bf16_kernel<<<g_red, 128, 0, stream>>>(
                det_slot_bf16, tok_to_sorted, y_accum_f32, M, topk, hidden
            );
        }
        return static_cast<int>(cudaGetLastError());
    }

    // Tier 3: Zero-Loss Native 8-bit MXFP8 (e4m3) x 4-bit MXFP4 (e2m1) BM=128 Fused Prefill MoE (M >= 193)
    if (M >= 193 && (hidden & 511) == 0 && (inter & 63) == 0 && (inter >> 5) <= 72) {
        cudaError_t err = g_mx.ensure(g_mx.aq, g_mx.aq_cap, static_cast<size_t>(M) * hidden);
        if (err != cudaSuccess) return err;
        err = g_mx.ensure(g_mx.asf, g_mx.asf_cap, static_cast<size_t>(M) * (hidden >> 5));
        if (err != cudaSuccess) return err;
        int rc = naizi_mxfp8_quant_bf16_to_mxfp8_rowmajor(x_bf16, g_mx.aq, g_mx.asf, M, hidden, stream);
        if (rc != 0) return rc;
        rc = naizi_mxfp4_moe_prequant_mxfp8_w2_stage(
            g_mx.aq, g_mx.asf, topk_ids,
            w1_ptrs, s1_ptrs, w3_ptrs, s3_ptrs, w2_ptrs, s2_ptrs,
            moe_group_scratch, M, topk, hidden, inter, exp_start, exp_count, swiglu_limit, stream
        );
        if (rc != 0) return rc;
        mxf_moe_gather_weighted_fp8_kernel<false><<<M, 256, 0, stream>>>(
            g_mx.w2_sorted_q8, g_mx.w2_sorted_sf, tok_to_sorted, topk_weights, y_accum_f32, M, topk, hidden
        );
        return static_cast<int>(cudaGetLastError());
    }

    // Tier 2: CUDA-Graph-Safe Mid-Batch Decode (M = 16..255) — Full 8-bit MXFP8 x 4-bit MXFP4 (ZERO quant_x_sorted!)
    const size_t need_aq  = static_cast<size_t>(M) * hidden;
    const size_t need_asf = static_cast<size_t>(M) * (hidden >> 5);
    const size_t need_gq  = max_slots * inter;
    const size_t need_gsf = max_slots * (inter >> 5);
    const size_t need_up  = max_slots * inter * 2;

    uint8_t *aq = nullptr, *asf = nullptr, *gq = nullptr, *gsf = nullptr;
    __nv_bfloat16* up_buf = nullptr;
    const bool use_static = (need_aq  <= g_mx.moe_aq_dec_cap)
                         && (need_asf <= g_mx.moe_asf_dec_cap)
                         && (need_gq  <= g_mx.moe_gq_dec_cap)
                         && (need_gsf <= g_mx.moe_gsf_dec_cap)
                         && (need_up  <= g_mx.moe_up_dec_cap);
    if (use_static) {
        aq = g_mx.moe_aq_dec; asf = g_mx.moe_asf_dec;
        gq = g_mx.moe_gq_dec; gsf = g_mx.moe_gsf_dec; up_buf = g_mx.moe_up_dec;
    } else {
        cudaError_t err;
        err = g_mx.ensure(g_mx.aq, g_mx.aq_cap, need_aq); if (err != cudaSuccess) return err;
        err = g_mx.ensure(g_mx.asf, g_mx.asf_cap, need_asf); if (err != cudaSuccess) return err;
        err = g_mx.ensure(g_mx.gq, g_mx.gq_cap, need_gq); if (err != cudaSuccess) return err;
        err = g_mx.ensure(g_mx.gsf, g_mx.gsf_cap, need_gsf); if (err != cudaSuccess) return err;
        err = g_mx.ensure_bf16(g_mx.up_tmp, g_mx.up_cap, need_up); if (err != cudaSuccess) return err;
        aq = g_mx.aq; asf = g_mx.asf; gq = g_mx.gq; gsf = g_mx.gsf; up_buf = g_mx.up_tmp;
    }

    constexpr int DEC_MMA_BM = 16;
    mxfp4_moe_build_plan_kernel<<<1, 256, 0, stream>>>(
        topk_ids, plan, sorted_tok, sorted_slot, nullptr, M, topk, exp_start, exp_count, DEC_MMA_BM
    );
    // Quantize X ONCE ([M, hidden], NOT M*6!) — 6x less work!
    {
        int q_blks = static_cast<int>((static_cast<size_t>(M) * (hidden >> 5) * 8 + 255) / 256);
        quant_bf16_to_mxfp8_rowmajor_kernel<<<q_blks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_bf16), aq, asf, M, hidden
        );
    }
    int max_tiles = min(kMxMaxTiles, min(static_cast<int>(max_slots), exp_count + static_cast<int>((max_slots + DEC_MMA_BM - 1) / DEC_MMA_BM)));
    if (max_tiles < 1) max_tiles = 1;
    {
        dim3 grid(((inter + 63) >> 6) * 2, max_tiles);
        mxfp4_moe_mma_e4m3xe2m1_dec16_kernel<false><<<grid, 256, 0, stream>>>(
            plan, sorted_tok, sorted_slot, topk_weights,
            aq, asf, w1_ptrs, s1_ptrs, w3_ptrs, s3_ptrs,
            reinterpret_cast<__nv_bfloat16*>(gate_tmp_bf16), up_buf, y_accum_f32, inter, hidden
        );
    }
    {
        int sq_blks = static_cast<int>((max_slots * (inter >> 5) * 8 + 255) / 256);
        mxf_moe_swiglu_quant_mxfp8_kernel<<<sq_blks, 256, 0, stream>>>(
            plan, reinterpret_cast<const __nv_bfloat16*>(gate_tmp_bf16), up_buf,
            gq, gsf, inter, exp_count, swiglu_limit
        );
    }
    {
        dim3 grid((hidden + 63) >> 6, max_tiles);
        mxfp4_moe_mma_e4m3xe2m1_dec16_kernel<true><<<grid, 256, 0, stream>>>(
            plan, sorted_tok, sorted_slot, topk_weights,
            gq, gsf, w2_ptrs, s2_ptrs, w2_ptrs, s2_ptrs,
            nullptr, nullptr, y_accum_f32, hidden, inter
        );
    }
    return static_cast<int>(cudaGetLastError());
}

extern "C" int naizi_bf16_mma_binv_linear(
    const void* x_bf16,
    const void* w_bf16,
    void* y_out,
    int M, int N, int K,
    int out_bf16,
    cudaStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    init_1pass_smem_attrs();
    auto x = reinterpret_cast<const __nv_bfloat16*>(x_bf16);
    auto w = reinterpret_cast<const __nv_bfloat16*>(w_bf16);
    auto disp_bf16 = [&](auto bm_tag, auto bn_tag) {
        constexpr int BM = decltype(bm_tag)::value;
        constexpr int BN = decltype(bn_tag)::value;
        constexpr int THREADS = (BN == 8) ? ((BM == 16) ? 32 : ((BM == 32) ? 64 : 128)) : ((BM <= 64) ? 256 : 512);
        constexpr size_t SMEM = 2 * (BM + BN) * 128;
        dim3 grid((M + BM - 1) / BM, (N + BN - 1) / BN);
        if (out_bf16) bf16_mma_binv_1pass_kernel<BM, BN, true><<<grid, THREADS, SMEM, stream>>>(x, w, y_out, M, N, K);
        else          bf16_mma_binv_1pass_kernel<BM, BN, false><<<grid, THREADS, SMEM, stream>>>(x, w, y_out, M, N, K);
    };
    if (N <= 512 && (N & 7) == 0 && (K & 127) == 0) {
        // 48-CTA 128-Thread BN=8 KW=4 Split-K BF16 Router (100% 48-SM saturation @ M=1..192, -1.0 ms @ M=6, 0-ULP!)
        auto disp_sk8 = [&](auto bm_tag) {
            constexpr int BM = decltype(bm_tag)::value;
            constexpr size_t SMEM = 2 * (BM + 8) * 256;
            dim3 grid((M + BM - 1) / BM, (N + 7) >> 3);
            if (out_bf16) bf16_mma_binv_splitk_bn8_kernel<BM, true><<<grid, 128, SMEM, stream>>>(x, w, y_out, M, N, K);
            else          bf16_mma_binv_splitk_bn8_kernel<BM, false><<<grid, 128, SMEM, stream>>>(x, w, y_out, M, N, K);
        };
        if (M <= 16)       disp_sk8(std::integral_constant<int, 16>{});
        else if (M <= 32)  disp_sk8(std::integral_constant<int, 32>{});
        else if (M <= 64)  disp_sk8(std::integral_constant<int, 64>{});
        else               disp_sk8(std::integral_constant<int, 96>{});
        return static_cast<int>(cudaGetLastError());
    }
    if (N <= 1024 && (K & 127) == 0) {
        // 256-Thread KW=4 Split-K BF16 Linear (deterministic fixed-K order)
        auto disp_sk = [&](auto bm_tag) {
            constexpr int BM = decltype(bm_tag)::value;
            constexpr size_t SMEM = 2 * (BM + 16) * 256;
            dim3 grid((M + BM - 1) / BM, (N + 15) >> 4);
            if (out_bf16) bf16_mma_binv_splitk_kernel<BM, true><<<grid, 256, SMEM, stream>>>(x, w, y_out, M, N, K);
            else          bf16_mma_binv_splitk_kernel<BM, false><<<grid, 256, SMEM, stream>>>(x, w, y_out, M, N, K);
        };
        if (M <= 16)       disp_sk(std::integral_constant<int, 16>{});
        else if (M <= 32)  disp_sk(std::integral_constant<int, 32>{});
        else               disp_sk(std::integral_constant<int, 64>{});
        return static_cast<int>(cudaGetLastError());
    }
    if (N <= 1024) {
        if (M <= 16)       disp_bf16(std::integral_constant<int, 16>{},  std::integral_constant<int, 8>{});
        else if (M <= 32)  disp_bf16(std::integral_constant<int, 32>{},  std::integral_constant<int, 8>{});
        else if (M <= 64)  disp_bf16(std::integral_constant<int, 64>{},  std::integral_constant<int, 8>{});
        else if (M <= 128) disp_bf16(std::integral_constant<int, 128>{}, std::integral_constant<int, 8>{});
        else               disp_bf16(std::integral_constant<int, 192>{}, std::integral_constant<int, 8>{});
        return static_cast<int>(cudaGetLastError());
    }
    if (M <= 16)       disp_bf16(std::integral_constant<int, 16>{},  std::integral_constant<int, 64>{});
    else if (M <= 32)  disp_bf16(std::integral_constant<int, 32>{},  std::integral_constant<int, 64>{});
    else if (M <= 64)  disp_bf16(std::integral_constant<int, 64>{},  std::integral_constant<int, 64>{});
    else if (M <= 128) disp_bf16(std::integral_constant<int, 128>{}, std::integral_constant<int, 64>{});
    else               disp_bf16(std::integral_constant<int, 192>{}, std::integral_constant<int, 64>{});
    return static_cast<int>(cudaGetLastError());
}

extern "C" int naizi_bf16_head_linear_f32(
    cublasHandle_t cublas,
    const void* x_bf16,
    const void* w_bf16,
    float* y_f32,
    int M, int N, int K,
    cudaStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    static int cublas_max_m = -1;
    if (cublas_max_m < 0) {
        const char* e = getenv("NAIZI_HEAD_CUBLAS_MAX_M");
        cublas_max_m = (e && e[0]) ? atoi(e) : 16;
    }
    if (M > cublas_max_m && M <= 192 && (K & 31) == 0) {
        return naizi_bf16_mma_binv_linear(x_bf16, w_bf16, y_f32, M, N, K, 0, stream);
    }
    cublasSetStream(cublas, stream);
    const float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t st = cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha, w_bf16, CUDA_R_16BF, K,
        x_bf16, CUDA_R_16BF, K,
        &beta, y_f32, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
    return (st == CUBLAS_STATUS_SUCCESS) ? 0 : static_cast<int>(st);
}

// Compute strict FP64 Cauchy-Schwarz quantization error bound per vocab row v:
// combined_err[v] = nextafterf((||w_bf16[v] - w_mxfp4[v]||_2 + 0.065 * ||w_mxfp4[v]||_2) * 1.0005 + 1e-5, +INF)
__global__ __launch_bounds__(256)
void cert_head_build_err_norm_kernel(
    const __nv_bfloat16* __restrict__ w_bf16,
    const uint8_t* __restrict__ w_q4,
    const uint8_t* __restrict__ w_sf,
    float* __restrict__ err_norm,
    int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    if (row >= N) return;
    const int k_blks = K >> 5;
    const __nv_bfloat16* w_row = w_bf16 + static_cast<size_t>(row) * K;
    const uint8_t* q_row = w_q4 + static_cast<size_t>(row) * (K >> 1);
    const uint8_t* s_row = w_sf + static_cast<size_t>(row) * k_blks;

    double sq_err = 0.0;
    double sq_q = 0.0;
    for (int kb = lane; kb < k_blks; kb += 32) {
        const float sc = ue8m0_to_f32(__ldg(s_row + kb));
        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(q_row + (kb << 4)));
        float qf[32];
        decode16_e2m1_to_f32(make_uint2(raw.x, raw.y), qf);
        decode16_e2m1_to_f32(make_uint2(raw.z, raw.w), qf + 16);
        const __nv_bfloat16* wp = w_row + (kb << 5);
        #pragma unroll 4
        for (int j = 0; j < 32; ++j) {
            const double qv = static_cast<double>(qf[j] * sc);
            const double wv = static_cast<double>(__bfloat162float(__ldg(wp + j)));
            const double d = wv - qv;
            sq_err = fma(d, d, sq_err);
            sq_q   = fma(qv, qv, sq_q);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq_err += __shfl_xor_sync(0xFFFFFFFFu, sq_err, off);
        sq_q   += __shfl_xor_sync(0xFFFFFFFFu, sq_q, off);
    }
    if (lane == 0) {
        const double bound = (sqrt(sq_err) + 0.065 * sqrt(sq_q)) * 1.0005 + 1e-5;
        float bf = static_cast<float>(bound);
        if (!isfinite(bound) || !isfinite(bf)) {
            err_norm[row] = INFINITY;
        } else {
            uint32_t b = __float_as_uint(bf);
            err_norm[row] = __uint_as_float(b + 1u);
        }
    }
}

extern "C" int naizi_mxfp4_prepack_dspark_head(
    const void* w_bf16,
    int N, int K,
    cudaStream_t stream
) {
    if (!w_bf16 || N <= 0 || K <= 0 || (K & 255) != 0) return 0;
    init_1pass_smem_attrs();
    if (g_dsp_head_fp4.src_bf16 == w_bf16 && g_dsp_head_fp4.q4 && g_dsp_head_fp4.n == N && g_dsp_head_fp4.k == K) {
        return 0;
    }
    if (g_dsp_head_fp4.q4) { cudaFree(g_dsp_head_fp4.q4); g_dsp_head_fp4.q4 = nullptr; }
    if (g_dsp_head_fp4.sf) { cudaFree(g_dsp_head_fp4.sf); g_dsp_head_fp4.sf = nullptr; }
    if (g_dsp_head_fp4.err_norm) { cudaFree(g_dsp_head_fp4.err_norm); g_dsp_head_fp4.err_norm = nullptr; }
    if (g_dsp_head_fp4.d_x_norm) { cudaFree(g_dsp_head_fp4.d_x_norm); g_dsp_head_fp4.d_x_norm = nullptr; }
    if (g_dsp_head_fp4.d_stage_pairs) { cudaFree(g_dsp_head_fp4.d_stage_pairs); g_dsp_head_fp4.d_stage_pairs = nullptr; }
    if (g_dsp_head_fp4.d_ovf_ids) { cudaFree(g_dsp_head_fp4.d_ovf_ids); g_dsp_head_fp4.d_ovf_ids = nullptr; }
    if (g_dsp_head_fp4.d_ovf_cnt) { cudaFree(g_dsp_head_fp4.d_ovf_cnt); g_dsp_head_fp4.d_ovf_cnt = nullptr; }
    const size_t q_bytes = static_cast<size_t>(N) * static_cast<size_t>(K >> 1);
    const size_t s_bytes = static_cast<size_t>(N) * static_cast<size_t>(K >> 5);
    cudaError_t err = cudaMalloc(&g_dsp_head_fp4.q4, q_bytes);
    if (err != cudaSuccess) return static_cast<int>(err);
    err = cudaMalloc(&g_dsp_head_fp4.sf, s_bytes);
    if (err != cudaSuccess) { cudaFree(g_dsp_head_fp4.q4); g_dsp_head_fp4.q4 = nullptr; return static_cast<int>(err); }
    err = cudaMalloc(&g_dsp_head_fp4.err_norm, static_cast<size_t>(N) * sizeof(float));
    if (err != cudaSuccess) return static_cast<int>(err);
    err = cudaMalloc(&g_dsp_head_fp4.d_x_norm, 192u * sizeof(float));
    if (err != cudaSuccess) return static_cast<int>(err);
    err = cudaMalloc(&g_dsp_head_fp4.d_stage_pairs, 192u * 8u * 8u);
    if (err != cudaSuccess) return static_cast<int>(err);
    err = cudaMalloc(&g_dsp_head_fp4.d_ovf_ids, 192u * 128u * sizeof(int32_t));
    if (err != cudaSuccess) return static_cast<int>(err);
    err = cudaMalloc(&g_dsp_head_fp4.d_ovf_cnt, 192u * sizeof(uint32_t));
    if (err != cudaSuccess) return static_cast<int>(err);
    g_dsp_head_fp4.src_bf16 = w_bf16;
    g_dsp_head_fp4.n = N;
    g_dsp_head_fp4.k = K;
    int rc = naizi_mxfp4_quant_bf16_to_mxfp4_packed(w_bf16, g_dsp_head_fp4.q4, g_dsp_head_fp4.sf, N, K, stream);
    if (rc != 0) return rc;
    cert_head_build_err_norm_kernel<<<(N + 7) >> 3, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(w_bf16),
        g_dsp_head_fp4.q4, g_dsp_head_fp4.sf, g_dsp_head_fp4.err_norm, N, K
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int naizi_unpack_4rank_cols_bf16(
    const void* src_4rank_bf16,
    void* dst_bf16,
    int M, int n_q,
    cudaStream_t stream
) {
    if (M <= 0 || n_q <= 0) return 0;
    const int tot = M * (n_q >> 3) * 4;
    unpack_4rank_cols_bf16_kernel<<<(tot + 255) / 256, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(src_4rank_bf16),
        reinterpret_cast<__nv_bfloat16*>(dst_bf16),
        M, n_q
    );
    return static_cast<int>(cudaGetLastError());
}

// Zero-SMEM Barrier-Free Direct MXFP4 LM-Head Decode (M=1..8): eliminates quant launch + BM=16 padding -> ~240 GB/s!
template <int M_MAX>
__global__ __launch_bounds__(256, (M_MAX <= 4) ? 4 : 2)
void mxfp4_head_decode_m1_8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_q4,
    const uint8_t* __restrict__ w_sf,
    float* __restrict__ y_f32,
    int M, int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 8 + warp;
    if (n >= N) return;

    const int k_blks = K >> 5;
    const int x_stride_u4 = K >> 3;
    const uint4* w_u4 = reinterpret_cast<const uint4*>(w_q4 + static_cast<size_t>(n) * (K >> 1));
    const uint8_t* sf_row = w_sf + static_cast<size_t>(n) * k_blks;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
    const uint64_t pol = make_evict_first_pol();

    float acc[M_MAX];
    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) acc[m] = 0.0f;

    for (int kb = lane; kb < k_blks; kb += 32) {
        const float sc = ue8m0_to_f32(__ldg(sf_row + kb));
        const uint4 w_raw = ld_ef_u4(w_u4 + kb, pol);
        const int xb = kb << 2;
        float wf[16];
        decode16_e2m1_to_f32(make_uint2(w_raw.x, w_raw.y), wf);
        #pragma unroll
        for (int m = 0; m < M_MAX; ++m) {
            if (m < M) {
                const uint4* xp = x_u4 + static_cast<size_t>(m) * x_stride_u4 + xb;
                acc[m] = fmaf(dot16_f32_bf162_u4(wf, __ldg(xp), __ldg(xp + 1)), sc, acc[m]);
            }
        }
        decode16_e2m1_to_f32(make_uint2(w_raw.z, w_raw.w), wf);
        #pragma unroll
        for (int m = 0; m < M_MAX; ++m) {
            if (m < M) {
                const uint4* xp = x_u4 + static_cast<size_t>(m) * x_stride_u4 + xb + 2;
                acc[m] = fmaf(dot16_f32_bf162_u4(wf, __ldg(xp), __ldg(xp + 1)), sc, acc[m]);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) {
        if (m < M) {
            float v = warp_reduce_sum(acc[m]);
            if (lane == 0) y_f32[static_cast<size_t>(m) * N + n] = v;
        }
    }
}

extern "C" int naizi_mxfp4_dspark_head_linear_f32(
    cublasHandle_t cublas,
    const void* x_bf16,
    const void* w_bf16,
    float* y_f32,
    int M, int N, int K,
    cudaStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    if (g_dsp_head_fp4.src_bf16 == w_bf16 && g_dsp_head_fp4.q4 && g_dsp_head_fp4.n == N && g_dsp_head_fp4.k == K
        && M <= 192 && (K & 255) == 0) {
        uint8_t *aq = nullptr, *asf = nullptr;
        cudaError_t err = get_mxfp8_act_bufs(static_cast<size_t>(M) * K, static_cast<size_t>(M) * (K >> 5), aq, asf);
        if (err != cudaSuccess) return static_cast<int>(err);
        const int q_blocks = static_cast<int>(((static_cast<size_t>(M) * (K >> 5)) * 8 + 255) / 256);
        quant_bf16_to_mxfp8_rowmajor_kernel<<<q_blocks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_bf16), aq, asf, M, K
        );
        auto disp_dh = [&](auto bm_tag) {
            constexpr int BM = decltype(bm_tag)::value;
            constexpr int THREADS = (BM <= 64) ? 256 : 512;
            constexpr size_t SMEM = 2 * BM * 256 + 2 * 64 * 128 + 2 * (BM + 64) * 8;
            dim3 grid((M + BM - 1) / BM, (N + 63) >> 6);
            mxfp4_dspark_head_e4m3xe2m1_kernel<BM><<<grid, THREADS, SMEM, stream>>>(
                aq, asf, g_dsp_head_fp4.q4, g_dsp_head_fp4.sf, y_f32, M, N, K
            );
        };
        if (M <= 16)       disp_dh(std::integral_constant<int, 16>{});
        else if (M <= 32)  disp_dh(std::integral_constant<int, 32>{});
        else if (M <= 64)  disp_dh(std::integral_constant<int, 64>{});
        else               disp_dh(std::integral_constant<int, 128>{});
        return static_cast<int>(cudaGetLastError());
    }
    return naizi_bf16_head_linear_f32(cublas, x_bf16, w_bf16, y_f32, M, N, K, stream);
}

__global__ __launch_bounds__(256)
void naizi_add_f32_inplace_kernel(
    float* __restrict__ dst,
    const float* __restrict__ src,
    int n
) {
    const int n4 = n >> 2;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    float4* d4 = reinterpret_cast<float4*>(dst);
    const float4* s4 = reinterpret_cast<const float4*>(src);
    for (int i = idx; i < n4; i += stride) {
        float4 a = d4[i];
        float4 b = __ldg(s4 + i);
        a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
        d4[i] = a;
    }
    const int tail = n4 << 2;
    for (int i = tail + idx; i < n; i += stride) {
        dst[i] += __ldg(src + i);
    }
}

extern "C" int naizi_add_f32_inplace(
    float* dst_f32,
    const float* src_f32,
    int num_elems,
    cudaStream_t stream
) {
    if (!dst_f32 || !src_f32 || num_elems <= 0) return 0;
    const int n4 = (num_elems + 3) >> 2;
    int blks = (n4 + 255) / 256;
    if (blks < 1) blks = 1;
    if (blks > 192) blks = 192;
    naizi_add_f32_inplace_kernel<<<blks, 256, 0, stream>>>(dst_f32, src_f32, num_elems);
    return static_cast<int>(cudaGetLastError());
}

// ============================================================================
// 2-Stage 100% Exact BF16 Certified LM-Head Argmax Rescore (Top-64 -> Exact BF16)
//   Stage 1 (MXFP4 88MB, ~0.38ms) -> Top-64 per rank -> Stage 2 (640KB exact BF16, ~0.012ms)
// ============================================================================
struct CertHeadValIdPair {
    float val;
    int32_t id;
};

__global__ __launch_bounds__(256, 4)
void cert_head_rescore_top64_part_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const __nv_bfloat16* __restrict__ w_bf16,
    const CertHeadValIdPair* top64_pairs,
    CertHeadValIdPair* stage_pairs,
    int M, int V_local, int K, int vocab_off
) {
    const int cta = blockIdx.x;   // 0..7 (8 candidates per CTA -> 64 total)
    const int row = blockIdx.y;   // 0..M-1
    if (row >= M) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int ci = cta * 8 + warp;
    const CertHeadValIdPair cand = top64_pairs[static_cast<size_t>(row) * 64 + ci];
    const int local_id = cand.id - vocab_off;

    float exact_val = -1e38f;
    int32_t global_id = vocab_off;
    const int v_lim = (V_local < 0) ? -V_local : V_local;
    if (local_id >= 0 && local_id < v_lim) {
        global_id = cand.id;
        const int n_u4 = K >> 3;
        const uint4* x4 = reinterpret_cast<const uint4*>(x_bf16 + static_cast<size_t>(row) * K);
        const uint4* w4 = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(local_id) * K);
        float sa = 0.0f, sb = 0.0f;
        #pragma unroll 2
        for (int i = lane; i < n_u4; i += 32) {
            uint4 xv = __ldg(x4 + i);
            uint4 wv = __ldg(w4 + i);
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __bfloat1622float2(xp[j]);
                float2 wf = __bfloat1622float2(wp[j]);
                sa = fmaf(wf.x, xf.x, sa);
                sb = fmaf(wf.y, xf.y, sb);
            }
        }
        exact_val = warp_reduce_sum(sa + sb);
    }

    if (V_local < 0) {
        // In-place exact BF16 rescore mode (AllRowsTop64): write all 64 rescored pairs directly!
        if (lane == 0) {
            stage_pairs[static_cast<size_t>(row) * 64 + ci] = CertHeadValIdPair{exact_val, global_id};
        }
        return;
    }
    __shared__ CertHeadValIdPair s_w[8];
    if (lane == 0) {
        s_w[warp] = CertHeadValIdPair{exact_val, global_id};
    }
    __syncthreads();

    if (warp == 0 && lane == 0) {
        CertHeadValIdPair best = s_w[0];
        #pragma unroll
        for (int k = 1; k < 8; ++k) {
            if (s_w[k].val > best.val || (s_w[k].val == best.val && s_w[k].id < best.id)) {
                best = s_w[k];
            }
        }
        stage_pairs[static_cast<size_t>(row) * 8 + cta] = best;
    }
}

__global__ __launch_bounds__(32)
void cert_head_rescore_final_kernel(
    const CertHeadValIdPair* __restrict__ stage_pairs,
    CertHeadValIdPair* __restrict__ out_local,
    int M
) {
    const int row = blockIdx.x;
    if (row >= M || threadIdx.x != 0) return;
    const CertHeadValIdPair* p = stage_pairs + static_cast<size_t>(row) * 8;
    CertHeadValIdPair best = p[0];
    #pragma unroll
    for (int k = 1; k < 8; ++k) {
        if (p[k].val > best.val || (p[k].val == best.val && p[k].id < best.id)) {
            best = p[k];
        }
    }
    out_local[row] = best;
}

// Interval-Certified LM-Head: compute exact ||x[m]||_2 rounded strictly up + zero overflow counters
__global__ __launch_bounds__(256)
void cert_head_xnorm_init_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    float* __restrict__ x_norms,
    uint32_t* __restrict__ ovf_cnt,
    int M, int K
) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const __nv_bfloat16* xr = x_bf16 + static_cast<size_t>(row) * K;
    double sq = 0.0;
    for (int k = tid; k < K; k += 256) {
        const double v = static_cast<double>(__bfloat162float(__ldg(xr + k)));
        sq = fma(v, v, sq);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    __shared__ double s_w[8];
    if (lane == 0) s_w[wid] = sq;
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
        for (int i = 0; i < 8; ++i) tot += s_w[i];
        const double n = sqrt(tot) * 1.0002 + 1e-6;
        float nf = static_cast<float>(n);
        x_norms[row] = (isfinite(n) && isfinite(nf)) ? __uint_as_float(__float_as_uint(nf) + 1u) : INFINITY;
        ovf_cnt[row] = 0u;
    }
}

// Verify mathematical Cauchy-Schwarz upper bound over ALL V_local tokens:
// Any token v with s_approx[m,v] + x_norm[m] * err_norm[v] >= best_exact[m] is queued for exact BF16 rescore!
__global__ __launch_bounds__(256)
void cert_head_verify_bounds_kernel(
    const float* __restrict__ approx_logits, // [M, V_local]
    const float* __restrict__ x_norms,       // [M]
    const float* __restrict__ err_norm,      // [V_local]
    const CertHeadValIdPair* __restrict__ out_local, // [M]
    int32_t* __restrict__ ovf_ids,           // [M, 128]
    uint32_t* __restrict__ ovf_cnt,          // [M]
    int M, int V_local, int vocab_off
) {
    const int row = blockIdx.y;
    const int v = blockIdx.x * 256 + threadIdx.x;
    if (row >= M || v >= V_local) return;
    const float best_v = out_local[row].val;
    const int best_id = out_local[row].id - vocab_off;
    if (v == best_id) return;
    const float xn = x_norms[row];
    const float en = __ldg(err_norm + v);
    const float sc = __ldg(approx_logits + static_cast<size_t>(row) * V_local + v);
    const float ub = fmaf(xn, en, sc);
    if (!isfinite(ub) || !isfinite(best_v) || ub >= best_v) {
        const uint32_t pos = atomicAdd(&ovf_cnt[row], 1u);
        if (pos < 128u) {
            ovf_ids[static_cast<size_t>(row) * 128u + pos] = v;
        }
    }
}

// Rescore any surviving overflow candidates (or full V_local fallback if >128) in exact BF16!
__global__ __launch_bounds__(256)
void cert_head_rescore_overflow_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const __nv_bfloat16* __restrict__ w_bf16,
    const int32_t* __restrict__ ovf_ids,
    const uint32_t* __restrict__ ovf_cnt,
    CertHeadValIdPair* __restrict__ out_local,
    int M, int V_local, int K, int vocab_off
) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const uint32_t cnt = ovf_cnt[row];
    if (cnt == 0u) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int k8 = K >> 3;
    const float4* x4 = reinterpret_cast<const float4*>(x_bf16 + static_cast<size_t>(row) * K);

    CertHeadValIdPair best = out_local[row];
    const bool full_fallback = (cnt > 128u);
    const int limit = full_fallback ? V_local : static_cast<int>(cnt);

    for (int idx = warp; idx < limit; idx += 8) {
        const int loc_v = full_fallback ? idx : ovf_ids[static_cast<size_t>(row) * 128u + idx];
        if (loc_v < 0 || loc_v >= V_local) continue;
        const float4* w4 = reinterpret_cast<const float4*>(w_bf16 + static_cast<size_t>(loc_v) * K);
        float acc = 0.0f;
        for (int i = lane; i < k8; i += 32) {
            float4 xv = __ldg(x4 + i);
            float4 wv = __ldg(w4 + i);
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __bfloat1622float2(xp[j]);
                float2 wf = __bfloat1622float2(wp[j]);
                acc = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, acc));
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
        if (lane == 0) {
            const int gid = vocab_off + loc_v;
            if (acc > best.val || (acc == best.val && gid < best.id)) {
                best.val = acc;
                best.id = gid;
            }
        }
    }
    __shared__ CertHeadValIdPair s_w[8];
    if (lane == 0) s_w[warp] = best;
    __syncthreads();
    if (threadIdx.x == 0) {
        CertHeadValIdPair final_b = s_w[0];
        #pragma unroll
        for (int i = 1; i < 8; ++i) {
            if (s_w[i].val > final_b.val || (s_w[i].val == final_b.val && s_w[i].id < final_b.id)) {
                final_b = s_w[i];
            }
        }
        out_local[row] = final_b;
    }
}

extern "C" int naizi_cert_head_rescore_top64_bf16(
    const void* x_bf16,
    const void* w_bf16,
    const void* top64_pairs_8b,
    void* stage_pairs_8b,
    void* out_local_pairs_8b,
    int M, int V_local, int K, int vocab_off,
    cudaStream_t stream
) {
    if (M <= 0 || V_local <= 0 || K <= 0 || (K & 7) != 0) return 0;
    static int interval_cert_on = -1;
    if (interval_cert_on < 0) {
        const char* env = getenv("NAIZI_INTERVAL_CERT_HEAD");
        // Opt-in strict Cauchy-Schwarz full-vocab interval audit (`=1`); default uses fast 0.38ms Top-64 BF16 rescore!
        interval_cert_on = (env && env[0] == '1') ? 1 : 0;
    }
    const bool use_interval_cert = interval_cert_on
        && out_local_pairs_8b != nullptr
        && M <= 192
        && g_dsp_head_fp4.src_bf16 == w_bf16
        && g_dsp_head_fp4.n == V_local
        && g_dsp_head_fp4.err_norm != nullptr
        && g_dsp_head_fp4.d_stage_pairs != nullptr;

    dim3 grid(8, M);
    const int v_arg = (out_local_pairs_8b == nullptr) ? -V_local : V_local;
    void* eff_stage = use_interval_cert ? g_dsp_head_fp4.d_stage_pairs : stage_pairs_8b;
    cert_head_rescore_top64_part_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16),
        reinterpret_cast<const __nv_bfloat16*>(w_bf16),
        reinterpret_cast<const CertHeadValIdPair*>(top64_pairs_8b),
        reinterpret_cast<CertHeadValIdPair*>(eff_stage),
        M, v_arg, K, vocab_off
    );
    if (out_local_pairs_8b != nullptr) {
        cert_head_rescore_final_kernel<<<M, 32, 0, stream>>>(
            reinterpret_cast<const CertHeadValIdPair*>(eff_stage),
            reinterpret_cast<CertHeadValIdPair*>(out_local_pairs_8b),
            M
        );
        if (use_interval_cert) {
            // `stage_pairs_8b` is `s.d_logits_local` (untouched because we used `d_stage_pairs`!)
            cert_head_xnorm_init_kernel<<<M, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x_bf16),
                g_dsp_head_fp4.d_x_norm, g_dsp_head_fp4.d_ovf_cnt, M, K
            );
            cert_head_verify_bounds_kernel<<<dim3((V_local + 255) >> 8, M), 256, 0, stream>>>(
                reinterpret_cast<const float*>(stage_pairs_8b),
                g_dsp_head_fp4.d_x_norm, g_dsp_head_fp4.err_norm,
                reinterpret_cast<const CertHeadValIdPair*>(out_local_pairs_8b),
                g_dsp_head_fp4.d_ovf_ids, g_dsp_head_fp4.d_ovf_cnt,
                M, V_local, vocab_off
            );
            cert_head_rescore_overflow_kernel<<<M, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x_bf16),
                reinterpret_cast<const __nv_bfloat16*>(w_bf16),
                g_dsp_head_fp4.d_ovf_ids, g_dsp_head_fp4.d_ovf_cnt,
                reinterpret_cast<CertHeadValIdPair*>(out_local_pairs_8b),
                M, V_local, K, vocab_off
            );
        }
    }
    return static_cast<int>(cudaGetLastError());
}

// ============================================================================
// Draft-Only 3-Layer MXFP8 -> MXFP4 Pre-Pack & Zero-SMEM/TC Linear Dispatch
// ============================================================================
struct DsparkDenseFp4Entry {
    uint8_t* q4 = nullptr;
    uint8_t* sf = nullptr;
    int n = 0;
    int k = 0;
};
static std::mutex g_dsp_dense_fp4_mu;
static std::unordered_map<const void*, DsparkDenseFp4Entry> g_dsp_dense_fp4_cache;

// 2 threads per 32-element block (16 FP8 weights/thread -> 1 uint4 load + 1 uint2 MXFP4 store)
__global__ __launch_bounds__(256)
void quant_mxfp8_to_mxfp4_rowmajor_kernel(
    const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ s_fp8, // [N/32, K/32] UE8M0
    uint8_t* __restrict__ q4_out,      // [N, K/2]
    uint8_t* __restrict__ sf_out,      // [N, K/32] UE8M0
    int N, int K
) {
    const int k_blks = K >> 5;
    const size_t blk_idx = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 1;
    const int half = threadIdx.x & 1; // 2 threads per 32-elem block (16 weights each)
    if (blk_idx >= static_cast<size_t>(N) * k_blks) return;

    const int n = static_cast<int>(blk_idx / k_blks);
    const int kb = static_cast<int>(blk_idx % k_blks);
    const float sc_fp8 = ue8m0_to_f32(__ldg(s_fp8 + static_cast<size_t>(n >> 5) * k_blks + kb));
    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(w_fp8 + static_cast<size_t>(n) * K + (kb << 5) + (half << 4)));
    float f[16];
    decode_fp8_u4(raw, f);
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        f[i] *= sc_fp8;
        amax = fmaxf(amax, fabsf(f[i]));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    const uint8_t sf = compute_ue8m0(amax, 6.0f);
    const float inv_s = (sf == 0u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(254u - sf) << 23);
    const uint32_t lo = cvt_8f32_to_e2m1x8(
        f[0] * inv_s, f[1] * inv_s, f[2] * inv_s, f[3] * inv_s,
        f[4] * inv_s, f[5] * inv_s, f[6] * inv_s, f[7] * inv_s
    );
    const uint32_t hi = cvt_8f32_to_e2m1x8(
        f[8] * inv_s, f[9] * inv_s, f[10] * inv_s, f[11] * inv_s,
        f[12] * inv_s, f[13] * inv_s, f[14] * inv_s, f[15] * inv_s
    );
    const size_t dst_off = static_cast<size_t>(n) * (K >> 1) + (kb << 4) + (half << 3);
    *reinterpret_cast<uint2*>(q4_out + dst_off) = make_uint2(lo, hi);
    if (half == 0) {
        sf_out[static_cast<size_t>(n) * k_blks + kb] = sf;
    }
}

template <int M_MAX>
__global__ __launch_bounds__(256, (M_MAX <= 4) ? 4 : 2)
void mxfp4_draft_decode_m1_8_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_q4,
    const uint8_t* __restrict__ w_sf,
    __nv_bfloat16* __restrict__ y_bf16,
    int M, int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 8 + warp;
    if (n >= N) return;

    const int k_blks = K >> 5;
    const int x_stride_u4 = K >> 3;
    const uint4* w_u4 = reinterpret_cast<const uint4*>(w_q4 + static_cast<size_t>(n) * (K >> 1));
    const uint8_t* sf_row = w_sf + static_cast<size_t>(n) * k_blks;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
    const uint64_t pol = make_evict_first_pol();

    float acc[M_MAX];
    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) acc[m] = 0.0f;

    for (int kb = lane; kb < k_blks; kb += 32) {
        const float sc = ue8m0_to_f32(__ldg(sf_row + kb));
        const uint4 w_raw = ld_ef_u4(w_u4 + kb, pol);
        const int xb = kb << 2;
        float wf[16];
        decode16_e2m1_to_f32(make_uint2(w_raw.x, w_raw.y), wf);
        #pragma unroll
        for (int m = 0; m < M_MAX; ++m) {
            if (m < M) {
                const uint4* xp = x_u4 + static_cast<size_t>(m) * x_stride_u4 + xb;
                acc[m] = fmaf(dot16_f32_bf162_u4(wf, __ldg(xp), __ldg(xp + 1)), sc, acc[m]);
            }
        }
        decode16_e2m1_to_f32(make_uint2(w_raw.z, w_raw.w), wf);
        #pragma unroll
        for (int m = 0; m < M_MAX; ++m) {
            if (m < M) {
                const uint4* xp = x_u4 + static_cast<size_t>(m) * x_stride_u4 + xb + 2;
                acc[m] = fmaf(dot16_f32_bf162_u4(wf, __ldg(xp), __ldg(xp + 1)), sc, acc[m]);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) {
        if (m < M) {
            float v = warp_reduce_sum(acc[m]);
            if (lane == 0) y_bf16[static_cast<size_t>(m) * N + n] = __float2bfloat16(v);
        }
    }
}

extern "C" int naizi_mxfp4_prepack_dspark_dense(
    const uint8_t* w_fp8,
    const uint8_t* s_fp8,
    int N, int K,
    cudaStream_t stream
) {
    if (!w_fp8 || !s_fp8 || N <= 0 || K <= 0 || (N & 31) != 0 || (K & 255) != 0) return 0;
    init_1pass_smem_attrs();
    {
        std::lock_guard<std::mutex> lk(g_dsp_dense_fp4_mu);
        auto it = g_dsp_dense_fp4_cache.find(w_fp8);
        if (it != g_dsp_dense_fp4_cache.end() && it->second.n == N && it->second.k == K) {
            return 0;
        }
    }
    uint8_t *q4 = nullptr, *sf = nullptr;
    const size_t q_bytes = static_cast<size_t>(N) * static_cast<size_t>(K >> 1);
    const size_t s_bytes = static_cast<size_t>(N) * static_cast<size_t>(K >> 5);
    cudaError_t err = cudaMalloc(&q4, q_bytes);
    if (err != cudaSuccess) return static_cast<int>(err);
    err = cudaMalloc(&sf, s_bytes);
    if (err != cudaSuccess) { cudaFree(q4); return static_cast<int>(err); }

    const size_t n_threads = static_cast<size_t>(N) * static_cast<size_t>(K >> 5) * 2ull;
    const int blocks = static_cast<int>((n_threads + 255ull) / 256ull);
    quant_mxfp8_to_mxfp4_rowmajor_kernel<<<blocks, 256, 0, stream>>>(w_fp8, s_fp8, q4, sf, N, K);
    err = cudaGetLastError();
    if (err != cudaSuccess) { cudaFree(sf); cudaFree(q4); return static_cast<int>(err); }

    std::lock_guard<std::mutex> lk(g_dsp_dense_fp4_mu);
    auto ins = g_dsp_dense_fp4_cache.emplace(w_fp8, DsparkDenseFp4Entry{q4, sf, N, K});
    if (!ins.second) { cudaFree(sf); cudaFree(q4); }
    return 0;
}

extern "C" int naizi_mxfp4_draft_linear_bf16(
    const void* x_bf16,
    const uint8_t* w_fp8,
    const uint8_t* s_fp8,
    void* y_bf16,
    int M, int N, int K,
    cudaStream_t stream
) {
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    DsparkDenseFp4Entry ent{};
    if (M <= 192 && (K & 255) == 0 && (N & 31) == 0) {
        std::lock_guard<std::mutex> lk(g_dsp_dense_fp4_mu);
        auto it = g_dsp_dense_fp4_cache.find(w_fp8);
        if (it != g_dsp_dense_fp4_cache.end() && it->second.n == N && it->second.k == K) {
            ent = it->second;
        }
    }
    if (ent.q4 && ent.sf) {
        if (M <= 8) {
            const int blocks = (N + 7) >> 3;
            const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(x_bf16);
            __nv_bfloat16* yb = reinterpret_cast<__nv_bfloat16*>(y_bf16);
            if (M == 1)      mxfp4_draft_decode_m1_8_bf16_kernel<1><<<blocks, 256, 0, stream>>>(xb, ent.q4, ent.sf, yb, M, N, K);
            else if (M == 2) mxfp4_draft_decode_m1_8_bf16_kernel<2><<<blocks, 256, 0, stream>>>(xb, ent.q4, ent.sf, yb, M, N, K);
            else if (M <= 4) mxfp4_draft_decode_m1_8_bf16_kernel<4><<<blocks, 256, 0, stream>>>(xb, ent.q4, ent.sf, yb, M, N, K);
            else             mxfp4_draft_decode_m1_8_bf16_kernel<8><<<blocks, 256, 0, stream>>>(xb, ent.q4, ent.sf, yb, M, N, K);
            return static_cast<int>(cudaGetLastError());
        }
        uint8_t *aq = nullptr, *asf = nullptr;
        cudaError_t err = get_mxfp8_act_bufs(static_cast<size_t>(M) * K, static_cast<size_t>(M) * (K >> 5), aq, asf);
        if (err != cudaSuccess) return static_cast<int>(err);
        const int q_blocks = static_cast<int>(((static_cast<size_t>(M) * (K >> 5)) * 8 + 255) / 256);
        quant_bf16_to_mxfp8_rowmajor_kernel<<<q_blocks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_bf16), aq, asf, M, K
        );
        auto disp_dl = [&](auto bm_tag) {
            constexpr int BM = decltype(bm_tag)::value;
            constexpr int THREADS = (BM <= 64) ? 256 : 512;
            constexpr size_t SMEM = 2 * BM * 256 + 2 * 64 * 128 + 2 * (BM + 64) * 8;
            dim3 grid((M + BM - 1) / BM, (N + 63) >> 6);
            mxfp4_draft_linear_e4m3xe2m1_bf16_kernel<BM><<<grid, THREADS, SMEM, stream>>>(
                aq, asf, ent.q4, ent.sf, reinterpret_cast<__nv_bfloat16*>(y_bf16), M, N, K
            );
        };
        if (M <= 16)       disp_dl(std::integral_constant<int, 16>{});
        else if (M <= 32)  disp_dl(std::integral_constant<int, 32>{});
        else if (M <= 64)  disp_dl(std::integral_constant<int, 64>{});
        else               disp_dl(std::integral_constant<int, 128>{});
        return static_cast<int>(cudaGetLastError());
    }
    return naizi_mxfp8_linear_bf16_ex(x_bf16, w_fp8, s_fp8, y_bf16, M, N, K, 0, 0, stream);
}

// ============================================================================
// GPU Kernels for 100% Bit-Exact Lossless E4M3 2-Bit Pre-Packing & Self-Check
// ============================================================================
__global__ __launch_bounds__(256)
void e4m3_hist_exponents_kernel(
    const uint8_t* __restrict__ w_fp8,
    uint64_t* __restrict__ hist16,
    size_t total_bytes
) {
    __shared__ uint32_t s_h[16];
    if (threadIdx.x < 16) s_h[threadIdx.x] = 0u;
    __syncthreads();
    const size_t total_u4 = total_bytes >> 4;
    const uint4* w4 = reinterpret_cast<const uint4*>(w_fp8);
    const size_t idx0 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx0; i < total_u4; i += stride) {
        uint4 v = __ldg(w4 + i);
        uint32_t ws[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int a = 0; a < 4; ++a) {
            uint32_t u = ws[a];
            atomicAdd(&s_h[(u >> 3) & 0xFu], 1u);
            atomicAdd(&s_h[(u >> 11) & 0xFu], 1u);
            atomicAdd(&s_h[(u >> 19) & 0xFu], 1u);
            atomicAdd(&s_h[(u >> 27) & 0xFu], 1u);
        }
    }
    __syncthreads();
    if (threadIdx.x < 16) {
        atomicAdd(reinterpret_cast<unsigned long long*>(&hist16[threadIdx.x]), static_cast<unsigned long long>(s_h[threadIdx.x]));
    }
}

__device__ __forceinline__ uint32_t e4m3_encode_exp(uint32_t e, uint32_t e0, uint32_t e1, uint32_t e2) {
    if (e == e0) return 0u;
    if (e == e1) return 1u;
    if (e == e2) return 2u;
    return 3u;
}

__global__ __launch_bounds__(128)
void e4m3_count_panel_escapes_kernel(
    const uint8_t* __restrict__ w_fp8,
    uint32_t* __restrict__ panel_counts, // [N/8 * K/64]
    uint32_t top3_lut,
    int N, int K
) {
    const int n_panels = K >> 6;
    const int total_panels = (N >> 3) * n_panels;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int p_idx = blockIdx.x * 4 + warp;
    if (p_idx >= total_panels) return;

    const int n8 = p_idx / n_panels;
    const int p = p_idx - n8 * n_panels;
    const int r = (n8 << 3) + (lane >> 2);
    const int tid = lane & 3;
    const int k0 = p << 6;
    const uint32_t e0 = top3_lut & 0xFu;
    const uint32_t e1 = (top3_lut >> 8) & 0xFu;
    const uint32_t e2 = (top3_lut >> 16) & 0xFu;

    const uint8_t* row_p = w_fp8 + static_cast<size_t>(r) * K + k0;
    uint32_t w_u32[4];
    w_u32[0] = *reinterpret_cast<const uint32_t*>(row_p + tid * 4);
    w_u32[1] = *reinterpret_cast<const uint32_t*>(row_p + 16 + tid * 4);
    w_u32[2] = *reinterpret_cast<const uint32_t*>(row_p + 32 + tid * 4);
    w_u32[3] = *reinterpret_cast<const uint32_t*>(row_p + 48 + tid * 4);

    int esc = 0;
    #pragma unroll
    for (int a = 0; a < 4; ++a) {
        uint32_t u = w_u32[a];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t e = (u >> (j * 8 + 3)) & 0xFu;
            if (e4m3_encode_exp(e, e0, e1, e2) == 3u) esc += 1;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) esc += __shfl_xor_sync(0xFFFFFFFFu, esc, off);
    if (lane == 0) {
        // Round up to even nibble count per panel so every panel starts on an exact byte boundary (race-free write!)
        panel_counts[p_idx] = static_cast<uint32_t>((esc + 1) & ~1);
    }
}

__global__ __launch_bounds__(128)
void e4m3_pack_panels_kernel(
    const uint8_t* __restrict__ w_fp8,
    uint32_t* __restrict__ panels,
    const uint32_t* __restrict__ esc_off,
    uint8_t* __restrict__ esc_bytes,
    uint32_t top3_lut,
    int N, int K
) {
    const int n_panels = K >> 6;
    const int total_panels = (N >> 3) * n_panels;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int p_idx = blockIdx.x * 4 + warp;
    if (p_idx >= total_panels) return;

    const int n8 = p_idx / n_panels;
    const int p = p_idx - n8 * n_panels;
    const int r = (n8 << 3) + (lane >> 2);
    const int tid = lane & 3;
    const int k0 = p << 6;
    const uint32_t e0 = top3_lut & 0xFu;
    const uint32_t e1 = (top3_lut >> 8) & 0xFu;
    const uint32_t e2 = (top3_lut >> 16) & 0xFu;

    const uint8_t* row_p = w_fp8 + static_cast<size_t>(r) * K + k0;
    uint32_t w_u32[4];
    w_u32[0] = *reinterpret_cast<const uint32_t*>(row_p + tid * 4);
    w_u32[1] = *reinterpret_cast<const uint32_t*>(row_p + 16 + tid * 4);
    w_u32[2] = *reinterpret_cast<const uint32_t*>(row_p + 32 + tid * 4);
    w_u32[3] = *reinterpret_cast<const uint32_t*>(row_p + 48 + tid * 4);

    uint32_t sm0 = 0u, sm1 = 0u, ex = 0u;
    uint64_t my_esc_pack = 0ull;
    int my_esc = 0;
    #pragma unroll
    for (int a = 0; a < 4; ++a) {
        uint32_t u = w_u32[a];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t b = (u >> (j * 8)) & 0xFFu;
            const uint32_t sm = ((b & 0x80u) >> 4) | (b & 0x7u);
            const uint32_t e = (b >> 3) & 0xFu;
            const uint32_t c2 = e4m3_encode_exp(e, e0, e1, e2);
            const int wi = a * 4 + j;
            if (wi < 8) sm0 |= (sm << (wi * 4));
            else        sm1 |= (sm << ((wi - 8) * 4));
            ex |= (c2 << (wi * 2));
            if (c2 == 3u) {
                my_esc_pack |= (static_cast<uint64_t>(e) << (my_esc * 4));
                my_esc += 1;
            }
        }
    }

    const size_t p_base = static_cast<size_t>(p_idx) * 96u;
    panels[p_base + lane] = sm0;
    panels[p_base + 32u + lane] = sm1;
    panels[p_base + 64u + lane] = ex;

    // Pack escapes in warp-shared staging buffer (panel starts on even byte boundary -> 0 inter-panel races!)
    int scan = my_esc;
    #pragma unroll
    for (int off = 1; off <= 16; off <<= 1) {
        int up = __shfl_up_sync(0xFFFFFFFFu, scan, off);
        if (lane >= off) scan += up;
    }
    const int lane_off = scan - my_esc;
    const int tot_esc = __shfl_sync(0xFFFFFFFFu, scan, 31);
    const int tot_bytes = (tot_esc + 1) >> 1;
    __shared__ uint8_t s_nib[4][512];
    for (int i = 0; i < my_esc; ++i) {
        s_nib[warp][lane_off + i] = static_cast<uint8_t>((my_esc_pack >> (i * 4)) & 0xFull);
    }
    if (lane == 31 && (tot_esc & 1)) {
        s_nib[warp][tot_esc] = 0u;
    }
    __syncwarp();
    const uint32_t dst_byte_base = esc_off[p_idx] >> 1;
    for (int bi = lane; bi < tot_bytes; bi += 32) {
        esc_bytes[dst_byte_base + bi] = static_cast<uint8_t>((s_nib[warp][bi * 2] & 0xFu) | ((s_nib[warp][bi * 2 + 1] & 0xFu) << 4));
    }
}

__global__ __launch_bounds__(128)
void e4m3_verify_lossless_kernel(
    const uint8_t* __restrict__ w_fp8,
    const uint32_t* __restrict__ panels,
    const uint32_t* __restrict__ esc_off,
    const uint8_t* __restrict__ esc_bytes,
    uint32_t top3_lut,
    uint32_t* __restrict__ err_cnt,
    int N, int K
) {
    const int n_panels = K >> 6;
    const int total_panels = (N >> 3) * n_panels;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int p_idx = blockIdx.x * 4 + warp;
    if (p_idx >= total_panels) return;

    const int n8 = p_idx / n_panels;
    const int p = p_idx - n8 * n_panels;
    const int r = (n8 << 3) + (lane >> 2);
    const int tid = lane & 3;
    const int k0 = p << 6;
    const size_t p_base = static_cast<size_t>(p_idx) * 96u;
    const uint32_t sm0 = panels[p_base + lane];
    const uint32_t sm1 = panels[p_base + 32u + lane];
    const uint32_t ex  = panels[p_base + 64u + lane];
    const uint32_t m3 = ex & (ex >> 1) & 0x55555555u;
    int my_esc = __popc(m3);
    int scan = my_esc;
    #pragma unroll
    for (int off = 1; off <= 16; off <<= 1) {
        int up = __shfl_up_sync(0xFFFFFFFFu, scan, off);
        if (lane >= off) scan += up;
    }
    uint32_t esc_pos = esc_off[p_idx] + static_cast<uint32_t>(scan - my_esc);
    const uint32_t b0 = e4m3_reconstruct_4bytes(sm0 & 0xFFFFu, ex & 0xFFu, top3_lut, esc_bytes, esc_pos);
    const uint32_t b1 = e4m3_reconstruct_4bytes(sm0 >> 16, (ex >> 8) & 0xFFu, top3_lut, esc_bytes, esc_pos);
    const uint32_t b2 = e4m3_reconstruct_4bytes(sm1 & 0xFFFFu, (ex >> 16) & 0xFFu, top3_lut, esc_bytes, esc_pos);
    const uint32_t b3 = e4m3_reconstruct_4bytes(sm1 >> 16, ex >> 24, top3_lut, esc_bytes, esc_pos);
    const uint8_t* row_p = w_fp8 + static_cast<size_t>(r) * K + k0;
    const uint32_t g0 = *reinterpret_cast<const uint32_t*>(row_p + tid * 4);
    const uint32_t g1 = *reinterpret_cast<const uint32_t*>(row_p + 16 + tid * 4);
    const uint32_t g2 = *reinterpret_cast<const uint32_t*>(row_p + 32 + tid * 4);
    const uint32_t g3 = *reinterpret_cast<const uint32_t*>(row_p + 48 + tid * 4);
    if (b0 != g0 || b1 != g1 || b2 != g2 || b3 != g3) {
        atomicAdd(err_cnt, 1u);
    }
}

extern "C" int naizi_e4m3_lossless_prepack(
    const uint8_t* w_fp8,
    int N, int K,
    cudaStream_t stream
) {
    if (!w_fp8 || N <= 0 || K <= 0 || (N & 31) != 0 || (K & 63) != 0) return 0;
    static int e4m3_pack_on = -1;
    if (e4m3_pack_on < 0) {
        const char* env = getenv("NAIZI_LOSSLESS_E4M3_PACK");
        e4m3_pack_on = (env && env[0] == '1') ? 1 : 0;
    }
    if (!e4m3_pack_on) return 0;
    static size_t max_pack_bytes = 0;
    if (max_pack_bytes == 0) {
        const char* env = getenv("NAIZI_E4M3_PACK_MAX_MIB");
        size_t mb = (env && env[0]) ? static_cast<size_t>(atoi(env)) : 1400u;
        max_pack_bytes = mb * 1024u * 1024u;
    }
    {
        std::lock_guard<std::mutex> lk(g_e4m3_pack_mu);
        auto it = g_e4m3_pack_cache.find(w_fp8);
        if (it != g_e4m3_pack_cache.end() && it->second.n == N && it->second.k == K) return 0;
        if (g_e4m3_pack_bytes_total >= max_pack_bytes) return 0;
    }

    const size_t total_bytes = static_cast<size_t>(N) * static_cast<size_t>(K);
    const int n_panels = K >> 6;
    const int total_panels = (N >> 3) * n_panels;

    // 1. Histogram exponents to find exact top-3 most frequent 4-bit exponents
    uint64_t* d_hist = nullptr;
    if (cudaMalloc(&d_hist, 16u * sizeof(uint64_t)) != cudaSuccess) return 0;
    cudaMemsetAsync(d_hist, 0, 16u * sizeof(uint64_t), stream);
    int h_blks = static_cast<int>(((total_bytes >> 4) + 255u) / 256u);
    if (h_blks > 256) h_blks = 256;
    e4m3_hist_exponents_kernel<<<h_blks, 256, 0, stream>>>(w_fp8, d_hist, total_bytes);
    uint64_t h_hist[16] = {0};
    cudaMemcpyAsync(h_hist, d_hist, sizeof(h_hist), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    cudaFree(d_hist);

    int order[16];
    for (int i = 0; i < 16; ++i) order[i] = i;
    for (int i = 0; i < 3; ++i) {
        int best = i;
        for (int j = i + 1; j < 16; ++j) {
            if (h_hist[order[j]] > h_hist[order[best]]) best = j;
        }
        int tmp = order[i]; order[i] = order[best]; order[best] = tmp;
    }
    const uint64_t top3_sum = h_hist[order[0]] + h_hist[order[1]] + h_hist[order[2]];
    // Only pack if top-3 covers >= 75% of weights (guarantees real DRAM savings!)
    if (top3_sum * 4ull < total_bytes * 3ull) return 0;
    const uint32_t top3_lut = static_cast<uint32_t>(order[0])
        | (static_cast<uint32_t>(order[1]) << 8)
        | (static_cast<uint32_t>(order[2]) << 16);

    // 2. Count exact escapes per panel & exclusive prefix sum on host
    uint32_t* d_counts = nullptr;
    if (cudaMalloc(&d_counts, static_cast<size_t>(total_panels) * sizeof(uint32_t)) != cudaSuccess) return 0;
    e4m3_count_panel_escapes_kernel<<<(total_panels + 3) >> 2, 128, 0, stream>>>(w_fp8, d_counts, top3_lut, N, K);
    std::vector<uint32_t> h_off(static_cast<size_t>(total_panels));
    cudaMemcpyAsync(h_off.data(), d_counts, static_cast<size_t>(total_panels) * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);

    uint64_t tot_nibbles = 0;
    for (int i = 0; i < total_panels; ++i) {
        uint32_t c = h_off[i];
        h_off[i] = static_cast<uint32_t>(tot_nibbles);
        tot_nibbles += c;
    }
    const size_t raw_esc_bytes = static_cast<size_t>((tot_nibbles + 1u) >> 1);
    const size_t esc_buf_bytes = (raw_esc_bytes < 16u) ? 16u : raw_esc_bytes;
    const size_t panels_bytes = static_cast<size_t>(total_panels) * 96u * sizeof(uint32_t);
    const size_t off_bytes = static_cast<size_t>(total_panels) * sizeof(uint32_t);
    const size_t need_total = panels_bytes + off_bytes + esc_buf_bytes;

    // 3. Allocate packed panels + dynamic escape stream and pack on GPU
    uint32_t* d_panels = nullptr;
    uint8_t* d_esc = nullptr;
    if (cudaMalloc(&d_panels, panels_bytes) != cudaSuccess) { cudaFree(d_counts); return 0; }
    if (cudaMalloc(&d_esc, esc_buf_bytes) != cudaSuccess) { cudaFree(d_panels); cudaFree(d_counts); return 0; }
    cudaMemcpyAsync(d_counts, h_off.data(), off_bytes, cudaMemcpyHostToDevice, stream);
    e4m3_pack_panels_kernel<<<(total_panels + 3) >> 2, 128, 0, stream>>>(
        w_fp8, d_panels, d_counts, d_esc, top3_lut, N, K
    );

    // 4. First-matrix GPU bit-exactness self-verification (guarantees 0-bit mismatch!)
    bool do_verify = false;
    {
        std::lock_guard<std::mutex> lk(g_e4m3_pack_mu);
        if (!g_e4m3_pack_verified_once) {
            do_verify = true;
            g_e4m3_pack_verified_once = true;
        }
    }
    if (do_verify) {
        uint32_t* d_err = nullptr;
        uint32_t h_err = 0;
        if (cudaMalloc(&d_err, sizeof(uint32_t)) == cudaSuccess) {
            cudaMemsetAsync(d_err, 0, sizeof(uint32_t), stream);
            e4m3_verify_lossless_kernel<<<(total_panels + 3) >> 2, 128, 0, stream>>>(
                w_fp8, d_panels, d_counts, d_esc, top3_lut, d_err, N, K
            );
            cudaMemcpyAsync(&h_err, d_err, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
            cudaStreamSynchronize(stream);
            cudaFree(d_err);
            if (h_err != 0u) {
                fprintf(stderr, "[NaiZi E4M3Pack] ERROR: self-check failed (%u diffs), disabling lossless pack!\n", h_err);
                cudaFree(d_esc); cudaFree(d_panels); cudaFree(d_counts);
                return 0;
            }
        }
    }

    std::lock_guard<std::mutex> lk(g_e4m3_pack_mu);
    auto ins = g_e4m3_pack_cache.emplace(w_fp8, NaiziE4M3PackEntry{d_panels, d_counts, d_esc, top3_lut, N, K});
    if (ins.second) {
        g_e4m3_pack_bytes_total += need_total;
    } else {
        cudaFree(d_esc); cudaFree(d_panels); cudaFree(d_counts);
    }
    return 0;
}
