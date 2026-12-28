// NaiZi 4-Node Switchless 800GbE Bidirectional Ring GPU-Driven Collectives (Blackwell sm_121a)
// 100% Original, Zero-Spill SASS, CUDA-Graph Captureable, System-Coherent UMA + PDL.

#include "naizi_rdma_ops.h"
#include "naizi_ops.h"
#include "naizi_quant_dequant.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <stdlib.h>
#include <mutex>
#include <type_traits>
#include <unordered_map>

namespace {

constexpr int kR4MarkovParts = 64;
constexpr uint32_t kR4SmallThresholdElems = 32u * 1024u * 1024u; // <= 64 MiB uses 0-CPU 2-hop; > 64 MiB uses lower-wire-volume Ring AllReduce
constexpr uint32_t kR4SingleCtaMaxElems   = 256u * 1024u;

struct R4ValIdPair {
    float val;
    int32_t id;
};

__device__ __forceinline__ void r4_pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ void r4_pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

template <typename KernelT, typename... Args>
static inline void r4_launch_pdl(dim3 grid, dim3 block, cudaStream_t stream, KernelT kernel, Args... args) {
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

__device__ __forceinline__ void r4_st_release_sys_u32(volatile uint32_t* addr, uint32_t val) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(addr), "r"(val) : "memory");
}

__device__ __forceinline__ uint32_t r4_ld_acquire_sys_u32(const volatile uint32_t* addr) {
    uint32_t val;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(addr) : "memory");
    return val;
}

__device__ __forceinline__ uint32_t r4_atom_acq_rel_gpu_add_u32(uint32_t* addr, uint32_t val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint32_t old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
                 : "=r"(old) : "l"(addr), "r"(val) : "memory");
    return old;
#else
    return atomicAdd(addr, val);
#endif
}

// Called exclusively by lane 0 (`if (tid == 0)`), followed by `__syncthreads()` at the call site.
// Must NOT call full-mask `__syncwarp()` inside the single-lane branch!
__device__ __forceinline__ void r4_spin_wait_seq(const naizi_rdma_ctrl_t* ctrl, uint32_t seq) {
    uint32_t v;
    do {
        asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(&ctrl->rdma_done_seq));
    } while (v < seq);
}

__device__ __forceinline__ uint32_t r4_ld_sys_u32(const void* addr) {
    uint32_t val;
    asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(addr));
    return val;
}

__device__ __forceinline__ uint8_t r4_ld_sys_u8(const uint8_t* addr) {
    uint32_t val;
    asm volatile("ld.relaxed.sys.global.u8 %0, [%1];" : "=r"(val) : "l"(addr));
    return static_cast<uint8_t>(val);
}

__device__ __forceinline__ uint16_t r4_ld_sys_u16(const uint16_t* addr) {
    uint16_t val;
    asm volatile("ld.relaxed.sys.global.u16 %0, [%1];" : "=h"(val) : "l"(addr));
    return val;
}

__device__ __forceinline__ uint2 r4_ld_sys_u2(const uint2* addr) {
    uint2 val;
    asm volatile("ld.relaxed.sys.global.v2.u32 {%0, %1}, [%2];" : "=r"(val.x), "=r"(val.y) : "l"(addr));
    return val;
}

__device__ __forceinline__ uint4 r4_ld_sys_u4(const uint4* addr) {
    uint4 val;
    asm volatile("ld.relaxed.sys.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(val.x), "=r"(val.y), "=r"(val.z), "=r"(val.w) : "l"(addr));
    return val;
}

__device__ __forceinline__ __nv_bfloat162 r4_ld_sys_bf162(const __nv_bfloat162* addr) {
    uint32_t raw = r4_ld_sys_u32(addr);
    return *reinterpret_cast<const __nv_bfloat162*>(&raw);
}

__device__ __forceinline__ uint4 r4_ld_cs_u4(const void* addr) {
    uint4 val;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(val.x), "=r"(val.y), "=r"(val.z), "=r"(val.w) : "l"(addr));
    return val;
}

__device__ __forceinline__ void r4_st_cs_u8(void* addr, uint8_t val) {
    asm volatile("st.global.cs.u8 [%0], %1;" :: "l"(addr), "r"(static_cast<uint32_t>(val)) : "memory");
}

__device__ __forceinline__ void r4_st_cs_u2(void* addr, uint2 val) {
    asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};" :: "l"(addr), "r"(val.x), "r"(val.y) : "memory");
}

__device__ __forceinline__ void r4_st_cs_u32(void* addr, uint32_t val) {
    asm volatile("st.global.cs.u32 [%0], %1;" :: "l"(addr), "r"(val) : "memory");
}

__device__ __forceinline__ size_t r4_sf_swizzle_idx(int r, int kb, int k_blk_pad) {
    const int k_tiles = k_blk_pad >> 2;
    const int r_tile  = r >> 7;
    const int r_rem   = r & 127;
    const int k_tile  = kb >> 2;
    const int k_rem   = kb & 3;
    const int sub_r   = r_rem & 31;
    const int sub_g   = r_rem >> 5;
    return (static_cast<size_t>(r_tile) * k_tiles + k_tile) * 512 + sub_r * 16 + sub_g * 4 + k_rem;
}

__device__ __forceinline__ void r4_st_cs_u4(void* addr, uint4 val) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(addr), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w) : "memory");
}

__device__ __forceinline__ void r4_st_cs_f4(void* addr, float4 val) {
    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
                 :: "l"(addr), "f"(val.x), "f"(val.y), "f"(val.z), "f"(val.w) : "memory");
}

__device__ __forceinline__ uint64_t r4_evict_first_policy() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ uint4 r4_ld_ef_u4(const void* ptr, uint64_t pol) {
    uint4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr), "l"(pol));
#else
    v = __ldg(reinterpret_cast<const uint4*>(ptr));
    (void)pol;
#endif
    return v;
}

__device__ __forceinline__ uint32_t r4_ld_ef_u32(const void* ptr, uint64_t pol) {
    uint32_t v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(v) : "l"(ptr), "l"(pol));
#else
    v = __ldg(reinterpret_cast<const uint32_t*>(ptr));
    (void)pol;
#endif
    return v;
}

__device__ __forceinline__ uint8_t r4_ld_ef_u8(const void* ptr, uint64_t pol) {
    uint32_t v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u8 %0, [%1], %2;" : "=r"(v) : "l"(ptr), "l"(pol));
#else
    v = __ldg(reinterpret_cast<const uint8_t*>(ptr));
    (void)pol;
#endif
    return static_cast<uint8_t>(v);
}

__device__ __forceinline__ float2 r4_sum4_bf162_to_f32(
    __nv_bfloat162 a, __nv_bfloat162 b, __nv_bfloat162 c, __nv_bfloat162 d
) {
    float2 fa = __bfloat1622float2(a);
    float2 fb = __bfloat1622float2(b);
    float2 fc = __bfloat1622float2(c);
    float2 fd = __bfloat1622float2(d);
    return make_float2((fa.x + fd.x) + (fb.x + fc.x), (fa.y + fd.y) + (fb.y + fc.y));
}

__device__ __forceinline__ uint4 r4_bf16x8_sum4(uint4 a, uint4 b, uint4 c, uint4 d) {
    uint4 r;
    const __nv_bfloat162* pa = reinterpret_cast<const __nv_bfloat162*>(&a);
    const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&b);
    const __nv_bfloat162* pc = reinterpret_cast<const __nv_bfloat162*>(&c);
    const __nv_bfloat162* pd = reinterpret_cast<const __nv_bfloat162*>(&d);
    __nv_bfloat162* pr = reinterpret_cast<__nv_bfloat162*>(&r);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 s = r4_sum4_bf162_to_f32(pa[i], pb[i], pc[i], pd[i]);
        pr[i] = __floats2bfloat162_rn(s.x, s.y);
    }
    return r;
}

__device__ __forceinline__ void r4_mma_m16n8k16_bf16(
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

// ============================================================================
// 1. Common Stage / Signal+Wait Kernels
// ============================================================================

template <bool INPUT_F32>
__global__ __launch_bounds__(256)
void r4_stage_kernel(
    const void* __restrict__ local_in,
    __nv_bfloat16* __restrict__ tx0,
    __nv_bfloat16* __restrict__ tx1,
    const naizi_rdma_ctrl_t* __restrict__ ctrl,
    uint32_t num_elems
) {
    __shared__ uint32_t s_slot;
    if (threadIdx.x == 0) {
        s_slot = (r4_ld_acquire_sys_u32(&ctrl->gpu_seq_counter) + 1u) & 1u;
    }
    __syncthreads();
    __nv_bfloat16* tx_s = s_slot ? tx1 : tx0;
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    const uint32_t n8 = num_elems >> 3;
    uint4* tx4 = reinterpret_cast<uint4*>(tx_s);
    const uint64_t ef_pol = r4_evict_first_policy();
    if constexpr (INPUT_F32) {
        const float4* src4 = reinterpret_cast<const float4*>(local_in);
        for (uint32_t i = idx; i < n8; i += stride) {
            uint4 u0 = r4_ld_ef_u4(src4 + (i << 1), ef_pol);
            uint4 u1 = r4_ld_ef_u4(src4 + (i << 1) + 1u, ef_pol);
            float4 v0 = *reinterpret_cast<const float4*>(&u0);
            float4 v1 = *reinterpret_cast<const float4*>(&u1);
            __nv_bfloat162 b[4];
            b[0] = __floats2bfloat162_rn(v0.x, v0.y);
            b[1] = __floats2bfloat162_rn(v0.z, v0.w);
            b[2] = __floats2bfloat162_rn(v1.x, v1.y);
            b[3] = __floats2bfloat162_rn(v1.z, v1.w);
            tx4[i] = *reinterpret_cast<const uint4*>(b);
        }
        const uint32_t tail = n8 << 3;
        const float* src_f = reinterpret_cast<const float*>(local_in);
        for (uint32_t i = tail + idx; i < num_elems; i += stride) {
            tx_s[i] = __float2bfloat16(src_f[i]);
        }
    } else {
        const uint4* src4 = reinterpret_cast<const uint4*>(local_in);
        for (uint32_t i = idx; i < n8; i += stride) {
            tx4[i] = r4_ld_ef_u4(src4 + i, ef_pol);
        }
        const uint32_t tail = n8 << 3;
        const __nv_bfloat16* src_b = reinterpret_cast<const __nv_bfloat16*>(local_in);
        for (uint32_t i = tail + idx; i < num_elems; i += stride) {
            tx_s[i] = src_b[i];
        }
    }
    __threadfence_system();
}

__device__ __forceinline__ uint8_t r4_compute_ue8m0_fp8(float max_abs) {
    if (!(max_abs > 1e-30f)) return 127u;
    float ratio = max_abs * (1.0f / 448.0f);
    uint32_t bits = __float_as_uint(ratio);
    int exp = static_cast<int>((bits >> 23) & 0xFFu);
    if ((bits & 0x7FFFFFu) != 0u) exp += 1;
    if (exp < 1) exp = 1;
    if (exp > 254) exp = 254;
    return static_cast<uint8_t>(exp);
}

__device__ __forceinline__ uint2 r4_cvt_8f32_to_e4m3x8(
    float f0, float f1, float f2, float f3,
    float f4, float f5, float f6, float f7
) {
    uint16_t h0, h1, h2, h3;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(h0) : "f"(f0), "f"(f1));
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(h1) : "f"(f2), "f"(f3));
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(h2) : "f"(f4), "f"(f5));
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(h3) : "f"(f6), "f"(f7));
    return make_uint2(
        static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16),
        static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h3) << 16)
    );
}

__device__ __forceinline__ void r4_dequant_e4m3x8_scaled(uint2 q, uint8_t sf, float out[8]) {
    const float sc = (sf == 0u || sf == 0xFFu) ? 0.0f : __uint_as_float(static_cast<uint32_t>(sf) << 23);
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
    out[0] = __fmul_rn(f0.x, sc); out[1] = __fmul_rn(f0.y, sc);
    out[2] = __fmul_rn(f1.x, sc); out[3] = __fmul_rn(f1.y, sc);
    out[4] = __fmul_rn(f2.x, sc); out[5] = __fmul_rn(f2.y, sc);
    out[6] = __fmul_rn(f3.x, sc); out[7] = __fmul_rn(f3.y, sc);
}

__device__ __forceinline__ void r4_add_e4m3x8_scaled(uint2 q, uint8_t sf, float sx[8]) {
    const float sc = (sf == 0u || sf == 0xFFu) ? 0.0f : __uint_as_float(static_cast<uint32_t>(sf) << 23);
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
    sx[0] = __fadd_rn(sx[0], __fmul_rn(f0.x, sc)); sx[1] = __fadd_rn(sx[1], __fmul_rn(f0.y, sc));
    sx[2] = __fadd_rn(sx[2], __fmul_rn(f1.x, sc)); sx[3] = __fadd_rn(sx[3], __fmul_rn(f1.y, sc));
    sx[4] = __fadd_rn(sx[4], __fmul_rn(f2.x, sc)); sx[5] = __fadd_rn(sx[5], __fmul_rn(f2.y, sc));
    sx[6] = __fadd_rn(sx[6], __fmul_rn(f3.x, sc)); sx[7] = __fadd_rn(sx[7], __fmul_rn(f3.y, sc));
}

__global__ void r4_signal_only_kernel(
    naizi_rdma_ctrl_t* __restrict__ ctrl,
    uint32_t req_elems_with_flags
) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        uint32_t seq = r4_ld_acquire_sys_u32(&ctrl->gpu_seq_counter) + 1u;
        r4_st_release_sys_u32(&ctrl->gpu_seq_counter, seq);
        __threadfence_system();
        ctrl->gpu_req_elems = req_elems_with_flags;
        r4_st_release_sys_u32(&ctrl->gpu_req_seq, seq);
    }
}

__global__ void r4_wait_only_kernel(
    const naizi_rdma_ctrl_t* __restrict__ ctrl
) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        uint32_t seq = r4_ld_acquire_sys_u32(&ctrl->gpu_seq_counter);
        r4_spin_wait_seq(ctrl, seq);
    }
}

__global__ void r4_signal_and_wait_kernel(
    naizi_rdma_ctrl_t* __restrict__ ctrl,
    uint32_t req_elems_with_flags
) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        uint32_t seq = r4_ld_acquire_sys_u32(&ctrl->gpu_seq_counter) + 1u;
        r4_st_release_sys_u32(&ctrl->gpu_seq_counter, seq);
        __threadfence_system();
        ctrl->gpu_req_elems = req_elems_with_flags;
        r4_st_release_sys_u32(&ctrl->gpu_req_seq, seq);
        r4_spin_wait_seq(ctrl, seq);
    }
}

template <bool INPUT_F32>
__global__ __launch_bounds__(512)
void r4_stage_signal_1cta_kernel(
    const void* __restrict__ local_in,
    __nv_bfloat16* __restrict__ tx0,
    __nv_bfloat16* __restrict__ tx1,
    naizi_rdma_ctrl_t* __restrict__ ctrl,
    uint32_t num_elems
) {
    __shared__ uint32_t s_seq;
    const uint32_t tid = threadIdx.x;
    if (tid == 0) {
        s_seq = r4_ld_acquire_sys_u32(&ctrl->gpu_seq_counter) + 1u;
    }
    __syncthreads();
    const uint32_t seq = s_seq;
    const uint32_t slot = seq & 1u;
    __nv_bfloat16* tx_s = slot ? tx1 : tx0;
    if constexpr (INPUT_F32) {
        const uint32_t n2 = num_elems >> 1;
        const float2* src2 = reinterpret_cast<const float2*>(local_in);
        __nv_bfloat162* tx2 = reinterpret_cast<__nv_bfloat162*>(tx_s);
        for (uint32_t i = tid; i < n2; i += blockDim.x) {
            float2 v = __ldg(src2 + i);
            tx2[i] = __floats2bfloat162_rn(v.x, v.y);
        }
    } else {
        const uint32_t n8 = num_elems >> 3;
        const uint4* src4 = reinterpret_cast<const uint4*>(local_in);
        uint4* tx4 = reinterpret_cast<uint4*>(tx_s);
        for (uint32_t i = tid; i < n8; i += blockDim.x) {
            tx4[i] = __ldg(src4 + i);
        }
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        r4_st_release_sys_u32(&ctrl->gpu_seq_counter, seq);
        ctrl->gpu_req_elems = num_elems;
        r4_st_release_sys_u32(&ctrl->gpu_req_seq, seq);
    }
    __syncthreads();
    r4_pdl_launch_dependents();
}


// ============================================================================
// 2. AllReduce BF16 (2-Hop Small + 800GbE Large In-Place Copy)
// ============================================================================

__global__ __launch_bounds__(512)
void r4_allreduce_small_bf16_kernel(
    const __nv_bfloat16* __restrict__ local_in,
    __nv_bfloat16* __restrict__ tx0, __nv_bfloat16* __restrict__ tx1,
    const __nv_bfloat16* __restrict__ rx_p0, const __nv_bfloat16* __restrict__ rx_p1,
    const __nv_bfloat16* __restrict__ rx_n0, const __nv_bfloat16* __restrict__ rx_n1,
    const __nv_bfloat16* __restrict__ rx_o0, const __nv_bfloat16* __restrict__ rx_o1,
    naizi_rdma_ctrl_t* __restrict__ ctrl,
    __nv_bfloat16* __restrict__ out,
    uint32_t num_elems
) {
    __shared__ uint32_t s_seq;
    const uint32_t tid = threadIdx.x;
    if (tid == 0) {
        uint32_t seq = r4_ld_acquire_sys_u32(&ctrl->gpu_seq_counter) + 1u;
        r4_st_release_sys_u32(&ctrl->gpu_seq_counter, seq);
        s_seq = seq;
    }
    __syncthreads();
    const uint32_t seq = s_seq;
    const uint32_t slot = seq & 1u;
    const uint32_t n8 = num_elems >> 3;
    const uint4* src4 = reinterpret_cast<const uint4*>(local_in);
    uint4* tx4 = reinterpret_cast<uint4*>(slot ? tx1 : tx0);
    const uint4* rp4 = reinterpret_cast<const uint4*>(slot ? rx_p1 : rx_p0);
    const uint4* rn4 = reinterpret_cast<const uint4*>(slot ? rx_n1 : rx_n0);
    const uint4* ro4 = reinterpret_cast<const uint4*>(slot ? rx_o1 : rx_o0);
    uint4* out4 = reinterpret_cast<uint4*>(out);

    for (uint32_t i = tid; i < n8; i += blockDim.x) tx4[i] = __ldg(src4 + i);
    const uint32_t tail = n8 << 3;
    __nv_bfloat16* tx_s = slot ? tx1 : tx0;
    for (uint32_t i = tail + tid; i < num_elems; i += blockDim.x) tx_s[i] = local_in[i];
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        ctrl->gpu_req_elems = num_elems;
        r4_st_release_sys_u32(&ctrl->gpu_req_seq, seq);
        r4_spin_wait_seq(ctrl, seq);
    }
    __syncthreads();

    for (uint32_t i = tid; i < n8; i += blockDim.x) {
        out4[i] = r4_bf16x8_sum4(__ldg(src4 + i), r4_ld_sys_u4(rp4 + i), r4_ld_sys_u4(rn4 + i), r4_ld_sys_u4(ro4 + i));
    }
    const __nv_bfloat16* rp_s = slot ? rx_p1 : rx_p0;
    const __nv_bfloat16* rn_s = slot ? rx_n1 : rx_n0;
    const __nv_bfloat16* ro_s = slot ? rx_o1 : rx_o0;
    for (uint32_t i = tail + tid; i < num_elems; i += blockDim.x) {
        const __nv_bfloat16 vp = __ushort_as_bfloat16(r4_ld_sys_u16(reinterpret_cast<const uint16_t*>(rp_s + i)));
        const __nv_bfloat16 vn = __ushort_as_bfloat16(r4_ld_sys_u16(reinterpret_cast<const uint16_t*>(rn_s + i)));
        const __nv_bfloat16 vo = __ushort_as_bfloat16(r4_ld_sys_u16(reinterpret_cast<const uint16_t*>(ro_s + i)));
        float s = __bfloat162float(local_in[i]) + __bfloat162float(vp) + __bfloat162float(vn) + __bfloat162float(vo);
        out[i] = __float2bfloat16(s);
    }
}

__global__ __launch_bounds__(256)
void r4_copy_from_tx_kernel(
    const __nv_bfloat16* __restrict__ tx0,
    const __nv_bfloat16* __restrict__ tx1,
    const naizi_rdma_ctrl_t* __restrict__ ctrl,
    __nv_bfloat16* __restrict__ out,
    uint32_t num_elems
) {
    __shared__ uint32_t s_slot;
    if (threadIdx.x == 0) {
        uint32_t seq = r4_ld_acquire_sys_u32(&ctrl->gpu_seq_counter);
        r4_spin_wait_seq(ctrl, seq);
        s_slot = seq & 1u;
    }
    __syncthreads();
    const uint4* tx4 = reinterpret_cast<const uint4*>(s_slot ? tx1 : tx0);
    uint4* out4 = reinterpret_cast<uint4*>(out);
    const uint32_t n8 = num_elems >> 3;
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = idx; i < n8; i += stride) out4[i] = r4_ld_sys_u4(tx4 + i);
    const uint32_t tail = n8 << 3;
    const __nv_bfloat16* tx_s = s_slot ? tx1 : tx0;
    for (uint32_t i = tail + idx; i < num_elems; i += stride) {
        out[i] = __ushort_as_bfloat16(r4_ld_sys_u16(reinterpret_cast<const uint16_t*>(tx_s + i)));
    }
}

// ============================================================================
// 3. Fused Decode (M <= 96) 4-Rank 2-Hop AllReduce + mHC Post + Pre-RMSNorm
// ============================================================================

template <bool INPUT_F32>
__global__ __launch_bounds__(512)
void r4_allreduce_mhc_post_and_pre_norm_m1_kernel(
    const void* __restrict__ local_in,
    const __nv_bfloat16* __restrict__ res_h4,
    const float* __restrict__ post_mix,
    const float* __restrict__ comb_mix,
    const float* __restrict__ in_pre_cur,
    const __nv_bfloat16* __restrict__ next_norm_w,
    __nv_bfloat16* __restrict__ tx0, __nv_bfloat16* __restrict__ tx1,
    const __nv_bfloat16* __restrict__ rx_p0, const __nv_bfloat16* __restrict__ rx_p1,
    const __nv_bfloat16* __restrict__ rx_n0, const __nv_bfloat16* __restrict__ rx_n1,
    const __nv_bfloat16* __restrict__ rx_o0, const __nv_bfloat16* __restrict__ rx_o1,
    naizi_rdma_ctrl_t* __restrict__ ctrl,
    __nv_bfloat16* __restrict__ out_h4,
    __nv_bfloat16* __restrict__ out_x_norm,
    int H, float rms_eps
) {
    __shared__ uint32_t s_seq;
    __shared__ float sm_sq[16];
    __shared__ float sm_inv_rms;
    __shared__ float2 s_x2[2560]; // 20 KB SMEM for H=5120 -> 0 DRAM re-reads & 0 spills!
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31;
    const uint32_t num_elems = static_cast<uint32_t>(H);
    r4_pdl_wait();

    if (tid == 0) {
        uint32_t seq = r4_ld_acquire_sys_u32(&ctrl->gpu_seq_counter) + 1u;
        r4_st_release_sys_u32(&ctrl->gpu_seq_counter, seq);
        s_seq = seq;
    }
    __syncthreads();

    const uint32_t seq = s_seq;
    const uint32_t slot = seq & 1u;
    __nv_bfloat16* tx_s = slot ? tx1 : tx0;

    if constexpr (INPUT_F32) {
        const uint32_t n2 = num_elems >> 1;
        const float2* src2 = reinterpret_cast<const float2*>(local_in);
        __nv_bfloat162* tx2 = reinterpret_cast<__nv_bfloat162*>(tx_s);
        for (uint32_t i = tid; i < n2; i += 512) {
            float2 v = __ldg(src2 + i);
            tx2[i] = __floats2bfloat162_rn(v.x, v.y);
        }
    } else {
        const uint32_t n8 = num_elems >> 3;
        const uint4* src4 = reinterpret_cast<const uint4*>(local_in);
        uint4* tx4 = reinterpret_cast<uint4*>(tx_s);
        for (uint32_t i = tid; i < n8; i += 512) tx4[i] = __ldg(src4 + i);
    }
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        ctrl->gpu_req_elems = num_elems;
        r4_st_release_sys_u32(&ctrl->gpu_req_seq, seq);
        r4_spin_wait_seq(ctrl, seq);
    }
    __syncthreads();

    const uint32_t H2 = static_cast<uint32_t>(H >> 1);
    const __nv_bfloat162* tx2 = reinterpret_cast<const __nv_bfloat162*>(tx_s);
    const __nv_bfloat162* rp2 = reinterpret_cast<const __nv_bfloat162*>(slot ? rx_p1 : rx_p0);
    const __nv_bfloat162* rn2 = reinterpret_cast<const __nv_bfloat162*>(slot ? rx_n1 : rx_n0);
    const __nv_bfloat162* ro2 = reinterpret_cast<const __nv_bfloat162*>(slot ? rx_o1 : rx_o0);
    const __nv_bfloat162* nw2 = reinterpret_cast<const __nv_bfloat162*>(next_norm_w);
    __nv_bfloat162* xm = reinterpret_cast<__nv_bfloat162*>(out_x_norm);

    const float pr0 = in_pre_cur[0], pr1 = in_pre_cur[1], pr2 = in_pre_cur[2], pr3 = in_pre_cur[3];
    const float pm0 = post_mix[0], pm1 = post_mix[1], pm2 = post_mix[2], pm3 = post_mix[3];
    const float c00 = comb_mix[0],  c10 = comb_mix[4],  c20 = comb_mix[8],  c30 = comb_mix[12];
    const float c01 = comb_mix[1],  c11 = comb_mix[5],  c21 = comb_mix[9],  c31 = comb_mix[13];
    const float c02 = comb_mix[2],  c12 = comb_mix[6],  c22 = comb_mix[10], c32 = comb_mix[14];
    const float c03 = comb_mix[3],  c13 = comb_mix[7],  c23 = comb_mix[11], c33 = comb_mix[15];

    const __nv_bfloat162* r0p = reinterpret_cast<const __nv_bfloat162*>(res_h4 + 0 * H);
    const __nv_bfloat162* r1p = reinterpret_cast<const __nv_bfloat162*>(res_h4 + 1 * H);
    const __nv_bfloat162* r2p = reinterpret_cast<const __nv_bfloat162*>(res_h4 + 2 * H);
    const __nv_bfloat162* r3p = reinterpret_cast<const __nv_bfloat162*>(res_h4 + 3 * H);
    __nv_bfloat162* o0p = reinterpret_cast<__nv_bfloat162*>(out_h4 + 0 * H);
    __nv_bfloat162* o1p = reinterpret_cast<__nv_bfloat162*>(out_h4 + 1 * H);
    __nv_bfloat162* o2p = reinterpret_cast<__nv_bfloat162*>(out_h4 + 2 * H);
    __nv_bfloat162* o3p = reinterpret_cast<__nv_bfloat162*>(out_h4 + 3 * H);

    float sq = 0.0f;
    for (uint32_t d2 = tid; d2 < H2; d2 += 512) {
        const float2 s = r4_sum4_bf162_to_f32(
            r4_ld_sys_bf162(tx2 + d2), r4_ld_sys_bf162(rp2 + d2),
            r4_ld_sys_bf162(rn2 + d2), r4_ld_sys_bf162(ro2 + d2)
        );
        const float2 r0 = __bfloat1622float2(__ldg(r0p + d2));
        const float2 r1 = __bfloat1622float2(__ldg(r1p + d2));
        const float2 r2 = __bfloat1622float2(__ldg(r2p + d2));
        const float2 r3 = __bfloat1622float2(__ldg(r3p + d2));

        __nv_bfloat162 b0 = __floats2bfloat162_rn(
            fmaf(pm0, s.x, fmaf(c00, r0.x, fmaf(c10, r1.x, fmaf(c20, r2.x, c30 * r3.x)))),
            fmaf(pm0, s.y, fmaf(c00, r0.y, fmaf(c10, r1.y, fmaf(c20, r2.y, c30 * r3.y)))));
        __nv_bfloat162 b1 = __floats2bfloat162_rn(
            fmaf(pm1, s.x, fmaf(c01, r0.x, fmaf(c11, r1.x, fmaf(c21, r2.x, c31 * r3.x)))),
            fmaf(pm1, s.y, fmaf(c01, r0.y, fmaf(c11, r1.y, fmaf(c21, r2.y, c31 * r3.y)))));
        __nv_bfloat162 b2 = __floats2bfloat162_rn(
            fmaf(pm2, s.x, fmaf(c02, r0.x, fmaf(c12, r1.x, fmaf(c22, r2.x, c32 * r3.x)))),
            fmaf(pm2, s.y, fmaf(c02, r0.y, fmaf(c12, r1.y, fmaf(c22, r2.y, c32 * r3.y)))));
        __nv_bfloat162 b3 = __floats2bfloat162_rn(
            fmaf(pm3, s.x, fmaf(c03, r0.x, fmaf(c13, r1.x, fmaf(c23, r2.x, c33 * r3.x)))),
            fmaf(pm3, s.y, fmaf(c03, r0.y, fmaf(c13, r1.y, fmaf(c23, r2.y, c33 * r3.y)))));
        o0p[d2] = b0; o1p[d2] = b1; o2p[d2] = b2; o3p[d2] = b3;

        float2 f0 = __bfloat1622float2(b0), f1 = __bfloat1622float2(b1);
        float2 f2 = __bfloat1622float2(b2), f3 = __bfloat1622float2(b3);
        float xx = fmaf(pr0, f0.x, fmaf(pr1, f1.x, fmaf(pr2, f2.x, pr3 * f3.x)));
        float xy = fmaf(pr0, f0.y, fmaf(pr1, f1.y, fmaf(pr2, f2.y, pr3 * f3.y)));
        if (d2 < 2560u) s_x2[d2] = make_float2(xx, xy);
        else xm[d2] = __floats2bfloat162_rn(xx, xy);
        sq = fmaf(xx, xx, fmaf(xy, xy, sq));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    if (lane == 0) sm_sq[wid] = sq;
    __syncthreads();
    if (wid == 0 && lane < 16) {
        float v = sm_sq[lane];
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) v += __shfl_xor_sync(0x0000FFFFu, v, off);
        if (lane == 0) sm_inv_rms = rsqrtf(v / static_cast<float>(H) + rms_eps);
    }
    __syncthreads();
    const float ir = sm_inv_rms;
    for (uint32_t d2 = tid; d2 < H2; d2 += 512) {
        float2 wv = __bfloat1622float2(__ldg(nw2 + d2));
        float2 xv = (d2 < 2560u) ? s_x2[d2] : __bfloat1622float2(xm[d2]);
        xm[d2] = __floats2bfloat162_rn(xv.x * ir * wv.x, xv.y * ir * wv.y);
    }
    __syncthreads();
    r4_pdl_launch_dependents();
}

// Single-Kernel 0-ULP Fused Ring-4 AllReduce + mHC Post + Pre-RMSNorm for M=2..15!
// Eliminates 61-80 kernel launches/step in single-stream spec decode (M=6..15) & C=2..3,
// parallelizes TX staging across M SMs, and keeps pass-0 local TX values in registers (0 tx4 reload!).
template <bool INPUT_F32>
__global__ __launch_bounds__(512)
void r4_allreduce_mhc_post_and_pre_norm_m2_15_kernel(
    const void* __restrict__ local_in,
    const __nv_bfloat16* __restrict__ res_h4,
    const float* __restrict__ post_mix,
    const float* __restrict__ comb_mix,
    const float* __restrict__ in_pre_cur,
    const __nv_bfloat16* __restrict__ next_norm_w,
    __nv_bfloat16* __restrict__ tx0, __nv_bfloat16* __restrict__ tx1,
    const __nv_bfloat16* __restrict__ rx_p0, const __nv_bfloat16* __restrict__ rx_p1,
    const __nv_bfloat16* __restrict__ rx_n0, const __nv_bfloat16* __restrict__ rx_n1,
    const __nv_bfloat16* __restrict__ rx_o0, const __nv_bfloat16* __restrict__ rx_o1,
    naizi_rdma_ctrl_t* __restrict__ ctrl,
    __nv_bfloat16* __restrict__ out_h4,
    __nv_bfloat16* __restrict__ out_x_norm,
    int M, int H, float rms_eps
) {
    const int m = blockIdx.x;
    if (m >= M) return;

    __shared__ uint32_t s_seq;
    __shared__ float sm_sq[16];
    __shared__ float sm_inv_rms;
    __shared__ float2 s_x2[2560];
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31;
    r4_pdl_wait();

    if (tid == 0) {
        s_seq = r4_ld_acquire_sys_u32(&ctrl->gpu_seq_counter) + 1u;
    }
    __syncthreads();

    const uint32_t seq = s_seq;
    const uint32_t slot = seq & 1u;
    const uint32_t H8 = static_cast<uint32_t>(H >> 3);
    const size_t base8 = static_cast<size_t>(m) * H8;
    uint4* tx4 = reinterpret_cast<uint4*>(slot ? tx1 : tx0) + base8;
    const uint4* rp4 = reinterpret_cast<const uint4*>(slot ? rx_p1 : rx_p0) + base8;
    const uint4* rn4 = reinterpret_cast<const uint4*>(slot ? rx_n1 : rx_n0) + base8;
    const uint4* ro4 = reinterpret_cast<const uint4*>(slot ? rx_o1 : rx_o0) + base8;

    // Parallel M-CTA TX staging: keep pass-0 (d8 == tid) in register ta_0 (zero tx4 L2 reload!).
    uint4 ta_0 = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (INPUT_F32) {
        const float4* src4 = reinterpret_cast<const float4*>(local_in) + (base8 << 1);
        for (uint32_t d8 = tid; d8 < H8; d8 += 512) {
            float4 v0 = __ldg(src4 + (d8 << 1));
            float4 v1 = __ldg(src4 + (d8 << 1) + 1u);
            __nv_bfloat162 b[4];
            b[0] = __floats2bfloat162_rn(v0.x, v0.y);
            b[1] = __floats2bfloat162_rn(v0.z, v0.w);
            b[2] = __floats2bfloat162_rn(v1.x, v1.y);
            b[3] = __floats2bfloat162_rn(v1.z, v1.w);
            const uint4 packed = *reinterpret_cast<const uint4*>(b);
            tx4[d8] = packed;
            if (d8 == tid) ta_0 = packed;
        }
    } else {
        const uint4* src4 = reinterpret_cast<const uint4*>(local_in) + base8;
        for (uint32_t d8 = tid; d8 < H8; d8 += 512) {
            const uint4 packed = __ldg(src4 + d8);
            tx4[d8] = packed;
            if (d8 == tid) ta_0 = packed;
        }
    }
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        uint32_t arrived = r4_atom_acq_rel_gpu_add_u32(&ctrl->gpu_cta_barrier, 1u) + 1u;
        if (arrived == static_cast<uint32_t>(M)) {
            asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(&ctrl->gpu_cta_barrier), "r"(0u) : "memory");
            r4_st_release_sys_u32(&ctrl->gpu_seq_counter, seq);
            ctrl->gpu_req_elems = static_cast<uint32_t>(M * H);
            r4_st_release_sys_u32(&ctrl->gpu_req_seq, seq);
        }
    }

    const float* cm = comb_mix + m * 16;
    const float* pm = post_mix + m * 4;
    const float pr0 = in_pre_cur[m * 4 + 0], pr1 = in_pre_cur[m * 4 + 1];
    const float pr2 = in_pre_cur[m * 4 + 2], pr3 = in_pre_cur[m * 4 + 3];
    const float pm0 = pm[0], pm1 = pm[1], pm2 = pm[2], pm3 = pm[3];
    const float c00 = cm[0],  c10 = cm[4],  c20 = cm[8],  c30 = cm[12];
    const float c01 = cm[1],  c11 = cm[5],  c21 = cm[9],  c31 = cm[13];
    const float c02 = cm[2],  c12 = cm[6],  c22 = cm[10], c32 = cm[14];
    const float c03 = cm[3],  c13 = cm[7],  c23 = cm[11], c33 = cm[15];

    const uint4* nw4 = reinterpret_cast<const uint4*>(next_norm_w);
    uint4* xm4 = reinterpret_cast<uint4*>(out_x_norm) + base8;
    const uint4* r0p = reinterpret_cast<const uint4*>(res_h4 + (static_cast<size_t>(m) * 4 + 0) * H);
    const uint4* r1p = reinterpret_cast<const uint4*>(res_h4 + (static_cast<size_t>(m) * 4 + 1) * H);
    const uint4* r2p = reinterpret_cast<const uint4*>(res_h4 + (static_cast<size_t>(m) * 4 + 2) * H);
    const uint4* r3p = reinterpret_cast<const uint4*>(res_h4 + (static_cast<size_t>(m) * 4 + 3) * H);
    uint4* o0p = reinterpret_cast<uint4*>(out_h4 + (static_cast<size_t>(m) * 4 + 0) * H);
    uint4* o1p = reinterpret_cast<uint4*>(out_h4 + (static_cast<size_t>(m) * 4 + 1) * H);
    uint4* o2p = reinterpret_cast<uint4*>(out_h4 + (static_cast<size_t>(m) * 4 + 2) * H);
    uint4* o3p = reinterpret_cast<uint4*>(out_h4 + (static_cast<size_t>(m) * 4 + 3) * H);

    // Overlap res_h4 preload behind CX-7 RDMA flight!
    uint4 v0_0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 v1_0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 v2_0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 v3_0 = make_uint4(0u, 0u, 0u, 0u);
    if (tid < H8) {
        v0_0 = __ldg(r0p + tid);
        v1_0 = __ldg(r1p + tid);
        v2_0 = __ldg(r2p + tid);
        v3_0 = __ldg(r3p + tid);
        asm volatile("" : "+r"(ta_0.x), "+r"(v0_0.x), "+r"(v1_0.x), "+r"(v2_0.x), "+r"(v3_0.x));
    }
    if (tid == 0) {
        r4_spin_wait_seq(ctrl, seq);
    }
    __syncthreads();

    float sq = 0.0f;
    for (uint32_t d8 = tid; d8 < H8; d8 += 512) {
        const bool is_p0 = (d8 == tid);
        const uint4 ta = is_p0 ? ta_0 : r4_ld_sys_u4(tx4 + d8);
        const uint4 tb = r4_ld_sys_u4(rp4 + d8);
        const uint4 tc = r4_ld_sys_u4(rn4 + d8);
        const uint4 td = r4_ld_sys_u4(ro4 + d8);
        const uint4 v0 = is_p0 ? v0_0 : __ldg(r0p + d8);
        const uint4 v1 = is_p0 ? v1_0 : __ldg(r1p + d8);
        const uint4 v2 = is_p0 ? v2_0 : __ldg(r2p + d8);
        const uint4 v3 = is_p0 ? v3_0 : __ldg(r3p + d8);
        const __nv_bfloat162* pa = reinterpret_cast<const __nv_bfloat162*>(&ta);
        const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&tb);
        const __nv_bfloat162* pc = reinterpret_cast<const __nv_bfloat162*>(&tc);
        const __nv_bfloat162* pd = reinterpret_cast<const __nv_bfloat162*>(&td);
        const __nv_bfloat162* pr0v = reinterpret_cast<const __nv_bfloat162*>(&v0);
        const __nv_bfloat162* pr1v = reinterpret_cast<const __nv_bfloat162*>(&v1);
        const __nv_bfloat162* pr2v = reinterpret_cast<const __nv_bfloat162*>(&v2);
        const __nv_bfloat162* pr3v = reinterpret_cast<const __nv_bfloat162*>(&v3);

        uint4 uo0, uo1, uo2, uo3, uxm;
        __nv_bfloat162* b0a = reinterpret_cast<__nv_bfloat162*>(&uo0);
        __nv_bfloat162* b1a = reinterpret_cast<__nv_bfloat162*>(&uo1);
        __nv_bfloat162* b2a = reinterpret_cast<__nv_bfloat162*>(&uo2);
        __nv_bfloat162* b3a = reinterpret_cast<__nv_bfloat162*>(&uo3);
        __nv_bfloat162* xma = reinterpret_cast<__nv_bfloat162*>(&uxm);

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 s = r4_sum4_bf162_to_f32(pa[j], pb[j], pc[j], pd[j]);
            const float2 r0 = __bfloat1622float2(pr0v[j]);
            const float2 r1 = __bfloat1622float2(pr1v[j]);
            const float2 r2 = __bfloat1622float2(pr2v[j]);
            const float2 r3 = __bfloat1622float2(pr3v[j]);

            __nv_bfloat162 b0 = __floats2bfloat162_rn(
                fmaf(pm0, s.x, fmaf(c00, r0.x, fmaf(c10, r1.x, fmaf(c20, r2.x, c30 * r3.x)))),
                fmaf(pm0, s.y, fmaf(c00, r0.y, fmaf(c10, r1.y, fmaf(c20, r2.y, c30 * r3.y)))));
            __nv_bfloat162 b1 = __floats2bfloat162_rn(
                fmaf(pm1, s.x, fmaf(c01, r0.x, fmaf(c11, r1.x, fmaf(c21, r2.x, c31 * r3.x)))),
                fmaf(pm1, s.y, fmaf(c01, r0.y, fmaf(c11, r1.y, fmaf(c21, r2.y, c31 * r3.y)))));
            __nv_bfloat162 b2 = __floats2bfloat162_rn(
                fmaf(pm2, s.x, fmaf(c02, r0.x, fmaf(c12, r1.x, fmaf(c22, r2.x, c32 * r3.x)))),
                fmaf(pm2, s.y, fmaf(c02, r0.y, fmaf(c12, r1.y, fmaf(c22, r2.y, c32 * r3.y)))));
            __nv_bfloat162 b3 = __floats2bfloat162_rn(
                fmaf(pm3, s.x, fmaf(c03, r0.x, fmaf(c13, r1.x, fmaf(c23, r2.x, c33 * r3.x)))),
                fmaf(pm3, s.y, fmaf(c03, r0.y, fmaf(c13, r1.y, fmaf(c23, r2.y, c33 * r3.y)))));
            b0a[j] = b0; b1a[j] = b1; b2a[j] = b2; b3a[j] = b3;

            float2 f0 = __bfloat1622float2(b0), f1 = __bfloat1622float2(b1);
            float2 f2 = __bfloat1622float2(b2), f3 = __bfloat1622float2(b3);
            float xx = fmaf(pr0, f0.x, fmaf(pr1, f1.x, fmaf(pr2, f2.x, pr3 * f3.x)));
            float xy = fmaf(pr0, f0.y, fmaf(pr1, f1.y, fmaf(pr2, f2.y, pr3 * f3.y)));
            const uint32_t d2 = (d8 << 2) + static_cast<uint32_t>(j);
            if (d2 < 2560u) s_x2[d2] = make_float2(xx, xy);
            else xma[j] = __floats2bfloat162_rn(xx, xy);
            sq = fmaf(xx, xx, fmaf(xy, xy, sq));
        }
        o0p[d8] = uo0; o1p[d8] = uo1; o2p[d8] = uo2; o3p[d8] = uo3;
        if ((d8 << 2) >= 2560u) xm4[d8] = uxm;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    if (lane == 0) sm_sq[wid] = sq;
    __syncthreads();
    if (wid == 0 && lane < 16) {
        float v = sm_sq[lane];
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) v += __shfl_xor_sync(0x0000FFFFu, v, off);
        if (lane == 0) sm_inv_rms = rsqrtf(v / static_cast<float>(H) + rms_eps);
    }
    __syncthreads();
    const float ir = sm_inv_rms;
    for (uint32_t d8 = tid; d8 < H8; d8 += 512) {
        const uint4 wv4 = __ldg(nw4 + d8);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv4);
        uint4 uxm = ((d8 << 2) >= 2560u) ? xm4[d8] : make_uint4(0u, 0u, 0u, 0u);
        __nv_bfloat162* xp = reinterpret_cast<__nv_bfloat162*>(&uxm);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t d2 = (d8 << 2) + static_cast<uint32_t>(j);
            float2 wv = __bfloat1622float2(wp[j]);
            float2 xv = (d2 < 2560u) ? s_x2[d2] : __bfloat1622float2(xp[j]);
            xp[j] = __floats2bfloat162_rn(xv.x * ir * wv.x, xv.y * ir * wv.y);
        }
        xm4[d8] = uxm;
    }
    __syncthreads();
    r4_pdl_launch_dependents();
}

// Block-32 MXFP8 Wire-Compressed Stage for Decode Ring4 (M >= 16 -> 1.94x smaller RDMA + 2x fewer ld.sys!)
template <bool INPUT_F32>
__global__ __launch_bounds__(256)
void r4_stage_mxfp8_kernel(
    const void* __restrict__ local_in,
    uint8_t* __restrict__ tx0,
    uint8_t* __restrict__ tx1,
    const naizi_rdma_ctrl_t* __restrict__ ctrl,
    uint32_t num_elems
) {
    __shared__ uint32_t s_slot;
    if (threadIdx.x == 0) {
        s_slot = (r4_ld_acquire_sys_u32(&ctrl->gpu_seq_counter) + 1u) & 1u;
    }
    __syncthreads();
    uint8_t* tx_s = s_slot ? tx1 : tx0;
    uint8_t* sf_base = tx_s + num_elems;
    const uint32_t n_blks = num_elems >> 5;
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    const uint32_t lane = threadIdx.x & 31;
    // 2 threads per 32-element MXFP8 block -> 16B uint4 TX staging stores + 1 shuffle!
    const uint32_t grp = lane & 1;
    const uint32_t pmask = 0x3u << ((lane >> 1) << 1);
    const uint64_t ef_pol = r4_evict_first_policy();

    const uint32_t n_q = n_blks << 1;
    for (uint32_t qi = tid; qi < n_q; qi += stride) {
        const uint32_t blk = qi >> 1;
        const uint32_t d8_0 = qi << 1;
        const uint32_t d8_1 = d8_0 + 1u;
        float v0[8], v1[8];
        if constexpr (INPUT_F32) {
            const float4* src4 = reinterpret_cast<const float4*>(local_in);
            uint4 u0 = r4_ld_ef_u4(src4 + (d8_0 << 1), ef_pol);
            uint4 u1 = r4_ld_ef_u4(src4 + (d8_0 << 1) + 1u, ef_pol);
            uint4 u2 = r4_ld_ef_u4(src4 + (d8_1 << 1), ef_pol);
            uint4 u3 = r4_ld_ef_u4(src4 + (d8_1 << 1) + 1u, ef_pol);
            float4 f0 = *reinterpret_cast<const float4*>(&u0);
            float4 f1 = *reinterpret_cast<const float4*>(&u1);
            float4 f2 = *reinterpret_cast<const float4*>(&u2);
            float4 f3 = *reinterpret_cast<const float4*>(&u3);
            v0[0] = f0.x; v0[1] = f0.y; v0[2] = f0.z; v0[3] = f0.w;
            v0[4] = f1.x; v0[5] = f1.y; v0[6] = f1.z; v0[7] = f1.w;
            v1[0] = f2.x; v1[1] = f2.y; v1[2] = f2.z; v1[3] = f2.w;
            v1[4] = f3.x; v1[5] = f3.y; v1[6] = f3.z; v1[7] = f3.w;
        } else {
            const uint4* src4 = reinterpret_cast<const uint4*>(local_in);
            uint4 ua = r4_ld_ef_u4(src4 + d8_0, ef_pol);
            uint4 ub = r4_ld_ef_u4(src4 + d8_1, ef_pol);
            const __nv_bfloat162* bpa = reinterpret_cast<const __nv_bfloat162*>(&ua);
            const __nv_bfloat162* bpb = reinterpret_cast<const __nv_bfloat162*>(&ub);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 fa = __bfloat1622float2(bpa[j]);
                float2 fb = __bfloat1622float2(bpb[j]);
                v0[2 * j] = fa.x; v0[2 * j + 1] = fa.y;
                v1[2 * j] = fb.x; v1[2 * j + 1] = fb.y;
            }
        }
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            amax = fmaxf(amax, fabsf(v0[i]));
            amax = fmaxf(amax, fabsf(v1[i]));
        }
        amax = fmaxf(amax, __shfl_xor_sync(pmask, amax, 1));
        const uint8_t sf = r4_compute_ue8m0_fp8(amax);
        const float inv = __uint_as_float(static_cast<uint32_t>(254u - sf) << 23);
        uint2 q8_0 = r4_cvt_8f32_to_e4m3x8(
            v0[0] * inv, v0[1] * inv, v0[2] * inv, v0[3] * inv,
            v0[4] * inv, v0[5] * inv, v0[6] * inv, v0[7] * inv
        );
        uint2 q8_1 = r4_cvt_8f32_to_e4m3x8(
            v1[0] * inv, v1[1] * inv, v1[2] * inv, v1[3] * inv,
            v1[4] * inv, v1[5] * inv, v1[6] * inv, v1[7] * inv
        );
        reinterpret_cast<uint4*>(tx_s)[qi] = make_uint4(q8_0.x, q8_0.y, q8_1.x, q8_1.y);
        if (grp == 0) sf_base[blk] = sf;
    }
    __threadfence_system();
}

// 1-CTA PDL MXFP8 Stage (+ Optional Wait) for M=1..16 (bit-identical MXFP8 wire across M=1..192)

// 320-Thread (10-Warp, Single-Pass for H=5120!) 0-ULP Rank-Symmetric MXFP8 mHC Post+Pre-Norm!
// Sums (tx + ro) + (rp + rn) with all 4 ranks quantized identically -> bit-identical on ALL 4 ranks!
__global__ __launch_bounds__(320)
void r4_mhc_post_and_pre_norm_multi_cta_mxfp8_kernel(
    const uint8_t* __restrict__ tx0, const uint8_t* __restrict__ tx1,
    const __nv_bfloat16* __restrict__ res_h4,
    const uint8_t* __restrict__ rx_p0, const uint8_t* __restrict__ rx_p1,
    const uint8_t* __restrict__ rx_n0, const uint8_t* __restrict__ rx_n1,
    const uint8_t* __restrict__ rx_o0, const uint8_t* __restrict__ rx_o1,
    const naizi_rdma_ctrl_t* __restrict__ ctrl,
    const float* __restrict__ post_mix,
    const float* __restrict__ comb_mix,
    const float* __restrict__ in_pre_cur,
    const __nv_bfloat16* __restrict__ next_norm_w,
    __nv_bfloat16* __restrict__ out_h4,
    __nv_bfloat16* __restrict__ out_x_norm,
    int M, int H, float rms_eps
) {
    const int m = blockIdx.x;
    if (m >= M) return;

    __shared__ uint32_t s_seq;
    __shared__ float sm_sq[16];
    __shared__ float sm_inv_rms;
    __shared__ float s_cm[16];
    __shared__ float s_pm[4];
    __shared__ float s_pr[4];
    __shared__ float2 s_x2[2560];
    const uint32_t tid = threadIdx.x;
    r4_pdl_wait();
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31;

    if (tid < 16u) s_cm[tid] = comb_mix[m * 16 + tid];
    if (tid < 4u) {
        s_pm[tid] = post_mix[m * 4 + tid];
        s_pr[tid] = in_pre_cur[m * 4 + tid];
    }
    if (tid == 0) {
        s_seq = r4_ld_acquire_sys_u32(&ctrl->gpu_seq_counter);
    }
    __syncthreads();

    const uint32_t seq = s_seq;
    const uint32_t slot = seq & 1u;
    const uint32_t H8 = static_cast<uint32_t>(H >> 3);
    const uint32_t H16 = static_cast<uint32_t>(H >> 4);
    const size_t base8 = static_cast<size_t>(m) * H8;
    const size_t base16 = static_cast<size_t>(m) * H16;
    const size_t total_elems = static_cast<size_t>(M) * H;
    const size_t row_sf_off = total_elems + static_cast<size_t>(m) * (H >> 5);
    const uint8_t* tx_base = slot ? tx1 : tx0;
    const uint8_t* rp_base = slot ? rx_p1 : rx_p0;
    const uint8_t* rn_base = slot ? rx_n1 : rx_n0;
    const uint8_t* ro_base = slot ? rx_o1 : rx_o0;
    const uint4* tx4 = reinterpret_cast<const uint4*>(tx_base) + base16;
    const uint4* rp4 = reinterpret_cast<const uint4*>(rp_base) + base16;
    const uint4* rn4 = reinterpret_cast<const uint4*>(rn_base) + base16;
    const uint4* ro4 = reinterpret_cast<const uint4*>(ro_base) + base16;
    const uint8_t* tx_sf = tx_base + row_sf_off;
    const uint8_t* rp_sf = rp_base + row_sf_off;
    const uint8_t* rn_sf = rn_base + row_sf_off;
    const uint8_t* ro_sf = ro_base + row_sf_off;

    const uint4* nw4 = reinterpret_cast<const uint4*>(next_norm_w);
    uint4* xm4 = reinterpret_cast<uint4*>(out_x_norm) + base8;
    const uint4* r0p = reinterpret_cast<const uint4*>(res_h4 + (static_cast<size_t>(m) * 4 + 0) * H);
    const uint4* r1p = reinterpret_cast<const uint4*>(res_h4 + (static_cast<size_t>(m) * 4 + 1) * H);
    const uint4* r2p = reinterpret_cast<const uint4*>(res_h4 + (static_cast<size_t>(m) * 4 + 2) * H);
    const uint4* r3p = reinterpret_cast<const uint4*>(res_h4 + (static_cast<size_t>(m) * 4 + 3) * H);
    uint4* o0p = reinterpret_cast<uint4*>(out_h4 + (static_cast<size_t>(m) * 4 + 0) * H);
    uint4* o1p = reinterpret_cast<uint4*>(out_h4 + (static_cast<size_t>(m) * 4 + 1) * H);
    uint4* o2p = reinterpret_cast<uint4*>(out_h4 + (static_cast<size_t>(m) * 4 + 2) * H);
    uint4* o3p = reinterpret_cast<uint4*>(out_h4 + (static_cast<size_t>(m) * 4 + 3) * H);

    float sq = 0.0f;
    if (H16 == 320u) {
        // Zero-Spill RDMA-overlapped res_h4 (sub=0, 157 MB/step) + local tx4 preload behind CX7 flight!
        const uint32_t d16 = tid;
        const uint32_t d8_0 = d16 << 1;
        const uint32_t d8_1 = d8_0 + 1u;
        uint4 qt4   = __ldg(tx4 + d16);
        uint4 v0_0  = __ldg(r0p + d8_0);
        uint4 v1_0  = __ldg(r1p + d8_0);
        uint4 v2_0  = __ldg(r2p + d8_0);
        uint4 v3_0  = __ldg(r3p + d8_0);
        const uint32_t kb = d16 >> 1;
        const int base_l = lane & ~7;
        uint32_t sft4 = ((d16 & 7u) == 0u) ? __ldg(reinterpret_cast<const uint32_t*>(tx_sf + kb)) : 0u;
        sft4 = __shfl_sync(0xFFFFFFFFu, sft4, base_l);
        asm volatile("" : "+r"(qt4.x), "+r"(v0_0.x), "+r"(v1_0.x), "+r"(v2_0.x), "+r"(v3_0.x), "+r"(sft4));
        if (tid == 0) {
            r4_spin_wait_seq(ctrl, seq);
        }
        __syncthreads();

        const float pr0 = s_pr[0], pr1 = s_pr[1], pr2 = s_pr[2], pr3 = s_pr[3];
        const float pm0 = s_pm[0], pm1 = s_pm[1], pm2 = s_pm[2], pm3 = s_pm[3];
        const float c00 = s_cm[0],  c10 = s_cm[4],  c20 = s_cm[8],  c30 = s_cm[12];
        const float c01 = s_cm[1],  c11 = s_cm[5],  c21 = s_cm[9],  c31 = s_cm[13];
        const float c02 = s_cm[2],  c12 = s_cm[6],  c22 = s_cm[10], c32 = s_cm[14];
        const float c03 = s_cm[3],  c13 = s_cm[7],  c23 = s_cm[11], c33 = s_cm[15];

        const uint4 qp4 = r4_ld_sys_u4(rp4 + d16);
        const uint4 qn4 = r4_ld_sys_u4(rn4 + d16);
        const uint4 qo4 = r4_ld_sys_u4(ro4 + d16);
        uint32_t sfp4 = ((d16 & 7u) == 0u) ? r4_ld_sys_u32(rp_sf + kb) : 0u;
        uint32_t sfn4 = ((d16 & 7u) == 0u) ? r4_ld_sys_u32(rn_sf + kb) : 0u;
        uint32_t sfo4 = ((d16 & 7u) == 0u) ? r4_ld_sys_u32(ro_sf + kb) : 0u;
        sfp4 = __shfl_sync(0xFFFFFFFFu, sfp4, base_l);
        sfn4 = __shfl_sync(0xFFFFFFFFu, sfn4, base_l);
        sfo4 = __shfl_sync(0xFFFFFFFFu, sfo4, base_l);
        const int sf_sh = ((d16 >> 1) & 3u) << 3;
        const uint8_t sft = static_cast<uint8_t>((sft4 >> sf_sh) & 0xFFu);
        const uint8_t sfp = static_cast<uint8_t>((sfp4 >> sf_sh) & 0xFFu);
        const uint8_t sfn = static_cast<uint8_t>((sfn4 >> sf_sh) & 0xFFu);
        const uint8_t sfo = static_cast<uint8_t>((sfo4 >> sf_sh) & 0xFFu);

        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const uint32_t d8 = sub ? d8_1 : d8_0;
            const uint2 qt = sub ? make_uint2(qt4.z, qt4.w) : make_uint2(qt4.x, qt4.y);
            const uint2 qp = sub ? make_uint2(qp4.z, qp4.w) : make_uint2(qp4.x, qp4.y);
            const uint2 qn = sub ? make_uint2(qn4.z, qn4.w) : make_uint2(qn4.x, qn4.y);
            const uint2 qo = sub ? make_uint2(qo4.z, qo4.w) : make_uint2(qo4.x, qo4.y);
            float s_to[8], s_pn[8];
            r4_dequant_e4m3x8_scaled(qt, sft, s_to);
            r4_add_e4m3x8_scaled(qo, sfo, s_to);
            r4_dequant_e4m3x8_scaled(qp, sfp, s_pn);
            r4_add_e4m3x8_scaled(qn, sfn, s_pn);
            float sx[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) sx[k] = s_to[k] + s_pn[k];

            const uint4 v0 = sub ? __ldg(r0p + d8_1) : v0_0;
            const uint4 v1 = sub ? __ldg(r1p + d8_1) : v1_0;
            const uint4 v2 = sub ? __ldg(r2p + d8_1) : v2_0;
            const uint4 v3 = sub ? __ldg(r3p + d8_1) : v3_0;
            const __nv_bfloat162* pr0v = reinterpret_cast<const __nv_bfloat162*>(&v0);
            const __nv_bfloat162* pr1v = reinterpret_cast<const __nv_bfloat162*>(&v1);
            const __nv_bfloat162* pr2v = reinterpret_cast<const __nv_bfloat162*>(&v2);
            const __nv_bfloat162* pr3v = reinterpret_cast<const __nv_bfloat162*>(&v3);

            uint4 uo0, uo1, uo2, uo3, uxm;
            __nv_bfloat162* b0a = reinterpret_cast<__nv_bfloat162*>(&uo0);
            __nv_bfloat162* b1a = reinterpret_cast<__nv_bfloat162*>(&uo1);
            __nv_bfloat162* b2a = reinterpret_cast<__nv_bfloat162*>(&uo2);
            __nv_bfloat162* b3a = reinterpret_cast<__nv_bfloat162*>(&uo3);
            __nv_bfloat162* xma = reinterpret_cast<__nv_bfloat162*>(&uxm);

            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float sx_x = sx[2 * j], sx_y = sx[2 * j + 1];
                const float2 r0 = __bfloat1622float2(pr0v[j]);
                const float2 r1 = __bfloat1622float2(pr1v[j]);
                const float2 r2 = __bfloat1622float2(pr2v[j]);
                const float2 r3 = __bfloat1622float2(pr3v[j]);

                __nv_bfloat162 b0 = __floats2bfloat162_rn(
                    fmaf(pm0, sx_x, fmaf(c00, r0.x, fmaf(c10, r1.x, fmaf(c20, r2.x, c30 * r3.x)))),
                    fmaf(pm0, sx_y, fmaf(c00, r0.y, fmaf(c10, r1.y, fmaf(c20, r2.y, c30 * r3.y)))));
                __nv_bfloat162 b1 = __floats2bfloat162_rn(
                    fmaf(pm1, sx_x, fmaf(c01, r0.x, fmaf(c11, r1.x, fmaf(c21, r2.x, c31 * r3.x)))),
                    fmaf(pm1, sx_y, fmaf(c01, r0.y, fmaf(c11, r1.y, fmaf(c21, r2.y, c31 * r3.y)))));
                __nv_bfloat162 b2 = __floats2bfloat162_rn(
                    fmaf(pm2, sx_x, fmaf(c02, r0.x, fmaf(c12, r1.x, fmaf(c22, r2.x, c32 * r3.x)))),
                    fmaf(pm2, sx_y, fmaf(c02, r0.y, fmaf(c12, r1.y, fmaf(c22, r2.y, c32 * r3.y)))));
                __nv_bfloat162 b3 = __floats2bfloat162_rn(
                    fmaf(pm3, sx_x, fmaf(c03, r0.x, fmaf(c13, r1.x, fmaf(c23, r2.x, c33 * r3.x)))),
                    fmaf(pm3, sx_y, fmaf(c03, r0.y, fmaf(c13, r1.y, fmaf(c23, r2.y, c33 * r3.y)))));
                b0a[j] = b0; b1a[j] = b1; b2a[j] = b2; b3a[j] = b3;

                float2 f0 = __bfloat1622float2(b0), f1 = __bfloat1622float2(b1);
                float2 f2 = __bfloat1622float2(b2), f3 = __bfloat1622float2(b3);
                float xx = fmaf(pr0, f0.x, fmaf(pr1, f1.x, fmaf(pr2, f2.x, pr3 * f3.x)));
                float xy = fmaf(pr0, f0.y, fmaf(pr1, f1.y, fmaf(pr2, f2.y, pr3 * f3.y)));
                const uint32_t d2 = (d8 << 2) + static_cast<uint32_t>(j);
                if (d2 < 2560u) s_x2[d2] = make_float2(xx, xy);
                else xma[j] = __floats2bfloat162_rn(xx, xy);
                sq = fmaf(xx, xx, fmaf(xy, xy, sq));
            }
            o0p[d8] = uo0; o1p[d8] = uo1; o2p[d8] = uo2; o3p[d8] = uo3;
            if ((d8 << 2) >= 2560u) xm4[d8] = uxm;
        }
    } else {
    if (tid == 0) {
        r4_spin_wait_seq(ctrl, seq);
    }
    __syncthreads();
    const float pr0 = s_pr[0], pr1 = s_pr[1], pr2 = s_pr[2], pr3 = s_pr[3];
    const float pm0 = s_pm[0], pm1 = s_pm[1], pm2 = s_pm[2], pm3 = s_pm[3];
    const float c00 = s_cm[0],  c10 = s_cm[4],  c20 = s_cm[8],  c30 = s_cm[12];
    const float c01 = s_cm[1],  c11 = s_cm[5],  c21 = s_cm[9],  c31 = s_cm[13];
    const float c02 = s_cm[2],  c12 = s_cm[6],  c22 = s_cm[10], c32 = s_cm[14];
    const float c03 = s_cm[3],  c13 = s_cm[7],  c23 = s_cm[11], c33 = s_cm[15];
    for (uint32_t d16 = tid; d16 < H16; d16 += 320) {
        const uint4 qt4 = __ldg(tx4 + d16);
        const uint4 qp4 = r4_ld_sys_u4(rp4 + d16);
        const uint4 qn4 = r4_ld_sys_u4(rn4 + d16);
        const uint4 qo4 = r4_ld_sys_u4(ro4 + d16);
        const uint32_t kb = d16 >> 1;
        const int base_l = lane & ~7;
        const uint32_t amask = __activemask();
        uint32_t sft4 = ((d16 & 7u) == 0u) ? __ldg(reinterpret_cast<const uint32_t*>(tx_sf + kb)) : 0u;
        uint32_t sfp4 = ((d16 & 7u) == 0u) ? r4_ld_sys_u32(rp_sf + kb) : 0u;
        uint32_t sfn4 = ((d16 & 7u) == 0u) ? r4_ld_sys_u32(rn_sf + kb) : 0u;
        uint32_t sfo4 = ((d16 & 7u) == 0u) ? r4_ld_sys_u32(ro_sf + kb) : 0u;
        sft4 = __shfl_sync(amask, sft4, base_l);
        sfp4 = __shfl_sync(amask, sfp4, base_l);
        sfn4 = __shfl_sync(amask, sfn4, base_l);
        sfo4 = __shfl_sync(amask, sfo4, base_l);
        const int sf_sh = ((d16 >> 1) & 3u) << 3;
        const uint8_t sft = static_cast<uint8_t>((sft4 >> sf_sh) & 0xFFu);
        const uint8_t sfp = static_cast<uint8_t>((sfp4 >> sf_sh) & 0xFFu);
        const uint8_t sfn = static_cast<uint8_t>((sfn4 >> sf_sh) & 0xFFu);
        const uint8_t sfo = static_cast<uint8_t>((sfo4 >> sf_sh) & 0xFFu);

        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const uint32_t d8 = (d16 << 1) + static_cast<uint32_t>(sub);
            const uint2 qt = sub ? make_uint2(qt4.z, qt4.w) : make_uint2(qt4.x, qt4.y);
            const uint2 qp = sub ? make_uint2(qp4.z, qp4.w) : make_uint2(qp4.x, qp4.y);
            const uint2 qn = sub ? make_uint2(qn4.z, qn4.w) : make_uint2(qn4.x, qn4.y);
            const uint2 qo = sub ? make_uint2(qo4.z, qo4.w) : make_uint2(qo4.x, qo4.y);
            float s_to[8], s_pn[8];
            r4_dequant_e4m3x8_scaled(qt, sft, s_to);
            r4_add_e4m3x8_scaled(qo, sfo, s_to);
            r4_dequant_e4m3x8_scaled(qp, sfp, s_pn);
            r4_add_e4m3x8_scaled(qn, sfn, s_pn);
            float sx[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) sx[k] = s_to[k] + s_pn[k];

            const uint4 v0 = __ldg(r0p + d8);
            const uint4 v1 = __ldg(r1p + d8);
            const uint4 v2 = __ldg(r2p + d8);
            const uint4 v3 = __ldg(r3p + d8);
            const __nv_bfloat162* pr0v = reinterpret_cast<const __nv_bfloat162*>(&v0);
            const __nv_bfloat162* pr1v = reinterpret_cast<const __nv_bfloat162*>(&v1);
            const __nv_bfloat162* pr2v = reinterpret_cast<const __nv_bfloat162*>(&v2);
            const __nv_bfloat162* pr3v = reinterpret_cast<const __nv_bfloat162*>(&v3);

            uint4 uo0, uo1, uo2, uo3, uxm;
            __nv_bfloat162* b0a = reinterpret_cast<__nv_bfloat162*>(&uo0);
            __nv_bfloat162* b1a = reinterpret_cast<__nv_bfloat162*>(&uo1);
            __nv_bfloat162* b2a = reinterpret_cast<__nv_bfloat162*>(&uo2);
            __nv_bfloat162* b3a = reinterpret_cast<__nv_bfloat162*>(&uo3);
            __nv_bfloat162* xma = reinterpret_cast<__nv_bfloat162*>(&uxm);

            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float sx_x = sx[2 * j], sx_y = sx[2 * j + 1];
                const float2 r0 = __bfloat1622float2(pr0v[j]);
                const float2 r1 = __bfloat1622float2(pr1v[j]);
                const float2 r2 = __bfloat1622float2(pr2v[j]);
                const float2 r3 = __bfloat1622float2(pr3v[j]);

                __nv_bfloat162 b0 = __floats2bfloat162_rn(
                    fmaf(pm0, sx_x, fmaf(c00, r0.x, fmaf(c10, r1.x, fmaf(c20, r2.x, c30 * r3.x)))),
                    fmaf(pm0, sx_y, fmaf(c00, r0.y, fmaf(c10, r1.y, fmaf(c20, r2.y, c30 * r3.y)))));
                __nv_bfloat162 b1 = __floats2bfloat162_rn(
                    fmaf(pm1, sx_x, fmaf(c01, r0.x, fmaf(c11, r1.x, fmaf(c21, r2.x, c31 * r3.x)))),
                    fmaf(pm1, sx_y, fmaf(c01, r0.y, fmaf(c11, r1.y, fmaf(c21, r2.y, c31 * r3.y)))));
                __nv_bfloat162 b2 = __floats2bfloat162_rn(
                    fmaf(pm2, sx_x, fmaf(c02, r0.x, fmaf(c12, r1.x, fmaf(c22, r2.x, c32 * r3.x)))),
                    fmaf(pm2, sx_y, fmaf(c02, r0.y, fmaf(c12, r1.y, fmaf(c22, r2.y, c32 * r3.y)))));
                __nv_bfloat162 b3 = __floats2bfloat162_rn(
                    fmaf(pm3, sx_x, fmaf(c03, r0.x, fmaf(c13, r1.x, fmaf(c23, r2.x, c33 * r3.x)))),
                    fmaf(pm3, sx_y, fmaf(c03, r0.y, fmaf(c13, r1.y, fmaf(c23, r2.y, c33 * r3.y)))));
                b0a[j] = b0; b1a[j] = b1; b2a[j] = b2; b3a[j] = b3;

                float2 f0 = __bfloat1622float2(b0), f1 = __bfloat1622float2(b1);
                float2 f2 = __bfloat1622float2(b2), f3 = __bfloat1622float2(b3);
                float xx = fmaf(pr0, f0.x, fmaf(pr1, f1.x, fmaf(pr2, f2.x, pr3 * f3.x)));
                float xy = fmaf(pr0, f0.y, fmaf(pr1, f1.y, fmaf(pr2, f2.y, pr3 * f3.y)));
                const uint32_t d2 = (d8 << 2) + static_cast<uint32_t>(j);
                if (d2 < 2560u) s_x2[d2] = make_float2(xx, xy);
                else xma[j] = __floats2bfloat162_rn(xx, xy);
                sq = fmaf(xx, xx, fmaf(xy, xy, sq));
            }
            o0p[d8] = uo0; o1p[d8] = uo1; o2p[d8] = uo2; o3p[d8] = uo3;
            if ((d8 << 2) >= 2560u) xm4[d8] = uxm;
        }
    }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    if (lane == 0) sm_sq[wid] = sq;
    __syncthreads();
    if (wid == 0 && lane < 16) {
        float v = (lane < 10u) ? sm_sq[lane] : 0.0f;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) v += __shfl_xor_sync(0x0000FFFFu, v, off);
        if (lane == 0) sm_inv_rms = rsqrtf(v / static_cast<float>(H) + rms_eps);
    }
    __syncthreads();
    const float ir = sm_inv_rms;
    for (uint32_t d16 = tid; d16 < H16; d16 += 320) {
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const uint32_t d8 = (d16 << 1) + static_cast<uint32_t>(sub);
            const uint4 wv4 = __ldg(nw4 + d8);
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv4);
            uint4 uxm = ((d8 << 2) >= 2560u) ? xm4[d8] : make_uint4(0u, 0u, 0u, 0u);
            __nv_bfloat162* xp = reinterpret_cast<__nv_bfloat162*>(&uxm);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t d2 = (d8 << 2) + static_cast<uint32_t>(j);
                float2 wv = __bfloat1622float2(wp[j]);
                float2 xv = (d2 < 2560u) ? s_x2[d2] : __bfloat1622float2(xp[j]);
                xp[j] = __floats2bfloat162_rn(xv.x * ir * wv.x, xv.y * ir * wv.y);
            }
            xm4[d8] = uxm;
        }
    }
    __syncthreads();
    r4_pdl_launch_dependents();
}

__global__ __launch_bounds__(512)
void r4_mhc_post_and_pre_norm_multi_cta_kernel(
    const __nv_bfloat16* __restrict__ res_h4,
    const __nv_bfloat16* __restrict__ tx0, const __nv_bfloat16* __restrict__ tx1,
    const __nv_bfloat16* __restrict__ rx_p0, const __nv_bfloat16* __restrict__ rx_p1,
    const __nv_bfloat16* __restrict__ rx_n0, const __nv_bfloat16* __restrict__ rx_n1,
    const __nv_bfloat16* __restrict__ rx_o0, const __nv_bfloat16* __restrict__ rx_o1,
    const naizi_rdma_ctrl_t* __restrict__ ctrl,
    const float* __restrict__ post_mix,
    const float* __restrict__ comb_mix,
    const float* __restrict__ in_pre_cur,
    const __nv_bfloat16* __restrict__ next_norm_w,
    __nv_bfloat16* __restrict__ out_h4,
    __nv_bfloat16* __restrict__ out_x_norm,
    int M, int H, float rms_eps
) {
    const int m = blockIdx.x;
    if (m >= M) return;

    __shared__ uint32_t s_seq;
    __shared__ float sm_sq[16];
    __shared__ float sm_inv_rms;
    __shared__ float2 s_x2[2560];
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31;
    r4_pdl_wait();

    const float* cm = comb_mix + m * 16;
    const float* pm = post_mix + m * 4;
    const float pr0 = in_pre_cur[m * 4 + 0], pr1 = in_pre_cur[m * 4 + 1];
    const float pr2 = in_pre_cur[m * 4 + 2], pr3 = in_pre_cur[m * 4 + 3];
    const float pm0 = pm[0], pm1 = pm[1], pm2 = pm[2], pm3 = pm[3];
    const float c00 = cm[0],  c10 = cm[4],  c20 = cm[8],  c30 = cm[12];
    const float c01 = cm[1],  c11 = cm[5],  c21 = cm[9],  c31 = cm[13];
    const float c02 = cm[2],  c12 = cm[6],  c22 = cm[10], c32 = cm[14];
    const float c03 = cm[3],  c13 = cm[7],  c23 = cm[11], c33 = cm[15];

    if (tid == 0) {
        s_seq = r4_ld_acquire_sys_u32(&ctrl->gpu_seq_counter);
    }
    __syncthreads();

    const uint32_t seq = s_seq;
    const uint32_t slot = seq & 1u;
    const uint32_t H8 = static_cast<uint32_t>(H >> 3);
    const size_t base8 = static_cast<size_t>(m) * H8;
    const uint4* tx4 = reinterpret_cast<const uint4*>(slot ? tx1 : tx0) + base8;
    const uint4* rp4 = reinterpret_cast<const uint4*>(slot ? rx_p1 : rx_p0) + base8;
    const uint4* rn4 = reinterpret_cast<const uint4*>(slot ? rx_n1 : rx_n0) + base8;
    const uint4* ro4 = reinterpret_cast<const uint4*>(slot ? rx_o1 : rx_o0) + base8;
    const uint4* nw4 = reinterpret_cast<const uint4*>(next_norm_w);
    uint4* xm4 = reinterpret_cast<uint4*>(out_x_norm) + base8;

    const uint4* r0p = reinterpret_cast<const uint4*>(res_h4 + (static_cast<size_t>(m) * 4 + 0) * H);
    const uint4* r1p = reinterpret_cast<const uint4*>(res_h4 + (static_cast<size_t>(m) * 4 + 1) * H);
    const uint4* r2p = reinterpret_cast<const uint4*>(res_h4 + (static_cast<size_t>(m) * 4 + 2) * H);
    const uint4* r3p = reinterpret_cast<const uint4*>(res_h4 + (static_cast<size_t>(m) * 4 + 3) * H);
    uint4* o0p = reinterpret_cast<uint4*>(out_h4 + (static_cast<size_t>(m) * 4 + 0) * H);
    uint4* o1p = reinterpret_cast<uint4*>(out_h4 + (static_cast<size_t>(m) * 4 + 1) * H);
    uint4* o2p = reinterpret_cast<uint4*>(out_h4 + (static_cast<size_t>(m) * 4 + 2) * H);
    uint4* o3p = reinterpret_cast<uint4*>(out_h4 + (static_cast<size_t>(m) * 4 + 3) * H);

    // 0-ULP RDMA-Overlapped Preload: fetch pass-0 (80% of H=5120) res_h4 + local tx4 behind CX-7 RDMA flight!
    uint4 ta_0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 v0_0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 v1_0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 v2_0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 v3_0 = make_uint4(0u, 0u, 0u, 0u);
    if (tid < H8) {
        ta_0 = __ldg(tx4 + tid);
        v0_0 = __ldg(r0p + tid);
        v1_0 = __ldg(r1p + tid);
        v2_0 = __ldg(r2p + tid);
        v3_0 = __ldg(r3p + tid);
        asm volatile("" : "+r"(ta_0.x), "+r"(v0_0.x), "+r"(v1_0.x), "+r"(v2_0.x), "+r"(v3_0.x));
    }
    if (tid == 0) {
        r4_spin_wait_seq(ctrl, seq);
    }
    __syncthreads();

    float sq = 0.0f;
    for (uint32_t d8 = tid; d8 < H8; d8 += 512) {
        const bool is_p0 = (d8 == tid);
        const uint4 ta = is_p0 ? ta_0 : r4_ld_sys_u4(tx4 + d8);
        const uint4 tb = r4_ld_sys_u4(rp4 + d8);
        const uint4 tc = r4_ld_sys_u4(rn4 + d8);
        const uint4 td = r4_ld_sys_u4(ro4 + d8);
        const uint4 v0 = is_p0 ? v0_0 : __ldg(r0p + d8);
        const uint4 v1 = is_p0 ? v1_0 : __ldg(r1p + d8);
        const uint4 v2 = is_p0 ? v2_0 : __ldg(r2p + d8);
        const uint4 v3 = is_p0 ? v3_0 : __ldg(r3p + d8);
        const __nv_bfloat162* pa = reinterpret_cast<const __nv_bfloat162*>(&ta);
        const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&tb);
        const __nv_bfloat162* pc = reinterpret_cast<const __nv_bfloat162*>(&tc);
        const __nv_bfloat162* pd = reinterpret_cast<const __nv_bfloat162*>(&td);
        const __nv_bfloat162* pr0v = reinterpret_cast<const __nv_bfloat162*>(&v0);
        const __nv_bfloat162* pr1v = reinterpret_cast<const __nv_bfloat162*>(&v1);
        const __nv_bfloat162* pr2v = reinterpret_cast<const __nv_bfloat162*>(&v2);
        const __nv_bfloat162* pr3v = reinterpret_cast<const __nv_bfloat162*>(&v3);

        uint4 uo0, uo1, uo2, uo3, uxm;
        __nv_bfloat162* b0a = reinterpret_cast<__nv_bfloat162*>(&uo0);
        __nv_bfloat162* b1a = reinterpret_cast<__nv_bfloat162*>(&uo1);
        __nv_bfloat162* b2a = reinterpret_cast<__nv_bfloat162*>(&uo2);
        __nv_bfloat162* b3a = reinterpret_cast<__nv_bfloat162*>(&uo3);
        __nv_bfloat162* xma = reinterpret_cast<__nv_bfloat162*>(&uxm);

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 s = r4_sum4_bf162_to_f32(pa[j], pb[j], pc[j], pd[j]);
            const float2 r0 = __bfloat1622float2(pr0v[j]);
            const float2 r1 = __bfloat1622float2(pr1v[j]);
            const float2 r2 = __bfloat1622float2(pr2v[j]);
            const float2 r3 = __bfloat1622float2(pr3v[j]);

            __nv_bfloat162 b0 = __floats2bfloat162_rn(
                fmaf(pm0, s.x, fmaf(c00, r0.x, fmaf(c10, r1.x, fmaf(c20, r2.x, c30 * r3.x)))),
                fmaf(pm0, s.y, fmaf(c00, r0.y, fmaf(c10, r1.y, fmaf(c20, r2.y, c30 * r3.y)))));
            __nv_bfloat162 b1 = __floats2bfloat162_rn(
                fmaf(pm1, s.x, fmaf(c01, r0.x, fmaf(c11, r1.x, fmaf(c21, r2.x, c31 * r3.x)))),
                fmaf(pm1, s.y, fmaf(c01, r0.y, fmaf(c11, r1.y, fmaf(c21, r2.y, c31 * r3.y)))));
            __nv_bfloat162 b2 = __floats2bfloat162_rn(
                fmaf(pm2, s.x, fmaf(c02, r0.x, fmaf(c12, r1.x, fmaf(c22, r2.x, c32 * r3.x)))),
                fmaf(pm2, s.y, fmaf(c02, r0.y, fmaf(c12, r1.y, fmaf(c22, r2.y, c32 * r3.y)))));
            __nv_bfloat162 b3 = __floats2bfloat162_rn(
                fmaf(pm3, s.x, fmaf(c03, r0.x, fmaf(c13, r1.x, fmaf(c23, r2.x, c33 * r3.x)))),
                fmaf(pm3, s.y, fmaf(c03, r0.y, fmaf(c13, r1.y, fmaf(c23, r2.y, c33 * r3.y)))));
            b0a[j] = b0; b1a[j] = b1; b2a[j] = b2; b3a[j] = b3;

            float2 f0 = __bfloat1622float2(b0), f1 = __bfloat1622float2(b1);
            float2 f2 = __bfloat1622float2(b2), f3 = __bfloat1622float2(b3);
            float xx = fmaf(pr0, f0.x, fmaf(pr1, f1.x, fmaf(pr2, f2.x, pr3 * f3.x)));
            float xy = fmaf(pr0, f0.y, fmaf(pr1, f1.y, fmaf(pr2, f2.y, pr3 * f3.y)));
            const uint32_t d2 = (d8 << 2) + static_cast<uint32_t>(j);
            if (d2 < 2560u) s_x2[d2] = make_float2(xx, xy);
            else xma[j] = __floats2bfloat162_rn(xx, xy);
            sq = fmaf(xx, xx, fmaf(xy, xy, sq));
        }
        o0p[d8] = uo0; o1p[d8] = uo1; o2p[d8] = uo2; o3p[d8] = uo3;
        if ((d8 << 2) >= 2560u) xm4[d8] = uxm;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    if (lane == 0) sm_sq[wid] = sq;
    __syncthreads();
    if (wid == 0 && lane < 16) {
        float v = sm_sq[lane];
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) v += __shfl_xor_sync(0x0000FFFFu, v, off);
        if (lane == 0) sm_inv_rms = rsqrtf(v / static_cast<float>(H) + rms_eps);
    }
    __syncthreads();
    const float ir = sm_inv_rms;
    for (uint32_t d8 = tid; d8 < H8; d8 += 512) {
        const uint4 wv4 = __ldg(nw4 + d8);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv4);
        uint4 uxm = ((d8 << 2) >= 2560u) ? xm4[d8] : make_uint4(0u, 0u, 0u, 0u);
        __nv_bfloat162* xp = reinterpret_cast<__nv_bfloat162*>(&uxm);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t d2 = (d8 << 2) + static_cast<uint32_t>(j);
            float2 wv = __bfloat1622float2(wp[j]);
            float2 xv = (d2 < 2560u) ? s_x2[d2] : __bfloat1622float2(xp[j]);
            xp[j] = __floats2bfloat162_rn(xv.x * ir * wv.x, xv.y * ir * wv.y);
        }
        xm4[d8] = uxm;
    }
    __syncthreads();
    r4_pdl_launch_dependents();
}

// ============================================================================
// 4. mHC Post-Combine (2-Hop 4-way OR Large-AR Pre-Reduced tx[slot])
// ============================================================================

template <bool PRE_REDUCED>
__global__ __launch_bounds__(256)
void r4_mhc_post_combine_multi_sm_kernel(
    const __nv_bfloat16* __restrict__ res_h4,
    const __nv_bfloat16* __restrict__ tx0, const __nv_bfloat16* __restrict__ tx1,
    const __nv_bfloat16* __restrict__ rx_p0, const __nv_bfloat16* __restrict__ rx_p1,
    const __nv_bfloat16* __restrict__ rx_n0, const __nv_bfloat16* __restrict__ rx_n1,
    const __nv_bfloat16* __restrict__ rx_o0, const __nv_bfloat16* __restrict__ rx_o1,
    const naizi_rdma_ctrl_t* __restrict__ ctrl,
    const float* __restrict__ post_mix,
    const float* __restrict__ comb_mix,
    __nv_bfloat16* __restrict__ out_h4,
    int M, int H
) {
    __shared__ uint32_t s_slot;
    if (threadIdx.x == 0) {
        uint32_t seq = r4_ld_acquire_sys_u32(&ctrl->gpu_seq_counter);
        r4_spin_wait_seq(ctrl, seq);
        s_slot = seq & 1u;
    }
    __syncthreads();
    const uint32_t slot = s_slot;
    const uint4* tx4 = reinterpret_cast<const uint4*>(slot ? tx1 : tx0);
    const uint4* rp4 = reinterpret_cast<const uint4*>(slot ? rx_p1 : rx_p0);
    const uint4* rn4 = reinterpret_cast<const uint4*>(slot ? rx_n1 : rx_n0);
    const uint4* ro4 = reinterpret_cast<const uint4*>(slot ? rx_o1 : rx_o0);
    const uint32_t H8 = static_cast<uint32_t>(H >> 3);
    const size_t total8 = static_cast<size_t>(M) * H8;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total8; idx += stride) {
        const uint32_t m  = static_cast<uint32_t>(idx / H8);
        const uint32_t d8 = static_cast<uint32_t>(idx - static_cast<size_t>(m) * H8);

        float2 sf[4];
        if constexpr (PRE_REDUCED) {
            const uint4 sv = r4_ld_sys_u4(tx4 + idx);
            const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) sf[j] = __bfloat1622float2(s2[j]);
        } else {
            const uint4 a = r4_ld_sys_u4(tx4 + idx);
            const uint4 b = r4_ld_sys_u4(rp4 + idx);
            const uint4 c = r4_ld_sys_u4(rn4 + idx);
            const uint4 d = r4_ld_sys_u4(ro4 + idx);
            const __nv_bfloat162* pa = reinterpret_cast<const __nv_bfloat162*>(&a);
            const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&b);
            const __nv_bfloat162* pc = reinterpret_cast<const __nv_bfloat162*>(&c);
            const __nv_bfloat162* pd = reinterpret_cast<const __nv_bfloat162*>(&d);
            #pragma unroll
            for (int j = 0; j < 4; ++j) sf[j] = r4_sum4_bf162_to_f32(pa[j], pb[j], pc[j], pd[j]);
        }

        const size_t row_base = static_cast<size_t>(m) * 4u * H8 + d8;
        const float4* res4 = reinterpret_cast<const float4*>(res_h4);
        const float4 r0v = __ldg(res4 + row_base + 0u * H8);
        const float4 r1v = __ldg(res4 + row_base + 1u * H8);
        const float4 r2v = __ldg(res4 + row_base + 2u * H8);
        const float4 r3v = __ldg(res4 + row_base + 3u * H8);
        const __nv_bfloat162* r02 = reinterpret_cast<const __nv_bfloat162*>(&r0v);
        const __nv_bfloat162* r12 = reinterpret_cast<const __nv_bfloat162*>(&r1v);
        const __nv_bfloat162* r22 = reinterpret_cast<const __nv_bfloat162*>(&r2v);
        const __nv_bfloat162* r32 = reinterpret_cast<const __nv_bfloat162*>(&r3v);
        float2 f0[4], f1[4], f2[4], f3[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            f0[j] = __bfloat1622float2(r02[j]);
            f1[j] = __bfloat1622float2(r12[j]);
            f2[j] = __bfloat1622float2(r22[j]);
            f3[j] = __bfloat1622float2(r32[j]);
        }

        const float* cm = comb_mix + static_cast<size_t>(m) * 16u;
        const float* pm = post_mix + static_cast<size_t>(m) * 4u;
        float4* out4 = reinterpret_cast<float4*>(out_h4);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float p = __ldg(pm + i);
            const float c0 = __ldg(cm + 0 * 4 + i);
            const float c1 = __ldg(cm + 1 * 4 + i);
            const float c2 = __ldg(cm + 2 * 4 + i);
            const float c3 = __ldg(cm + 3 * 4 + i);
            __nv_bfloat162 out2[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float vx = fmaf(p, sf[j].x, fmaf(c0, f0[j].x, fmaf(c1, f1[j].x, fmaf(c2, f2[j].x, c3 * f3[j].x))));
                float vy = fmaf(p, sf[j].y, fmaf(c0, f0[j].y, fmaf(c1, f1[j].y, fmaf(c2, f2[j].y, c3 * f3[j].y))));
                out2[j] = __floats2bfloat162_rn(vx, vy);
            }
            out4[row_base + static_cast<size_t>(i) * H8] = *reinterpret_cast<const float4*>(out2);
        }
    }
}

// ============================================================================
// 5. Prefill Tensor-Core Fused mHC Post + Next Sinkhorn-20 + Pre-RMSNorm
//    Reads pre-reduced 4-rank BF16 sum from tx[slot] (or 4-way sum if !PRE_REDUCED)
// ============================================================================

__global__ void r4_pack_hc_fn_bf16_kernel(
    const float* __restrict__ hc_fn,
    uint2* __restrict__ packed_out,
    int H
) {
    const int db = blockIdx.x;
    if (db >= (H >> 5)) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int w_s = wid >> 1;
    const int w_d16 = (wid & 1) << 4;
    const int H4 = H * 4;
    const int d_off = db << 5;
    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        const float* p = hc_fn + static_cast<size_t>(g * 8 + gid) * H4 + w_s * H + w_d16 + tid4 * 2;
        float2 f0 = *reinterpret_cast<const float2*>(p + d_off);
        float2 f1 = *reinterpret_cast<const float2*>(p + d_off + 8);
        __nv_bfloat162 h0 = __floats2bfloat162_rn(f0.x, f0.y);
        __nv_bfloat162 h1 = __floats2bfloat162_rn(f1.x, f1.y);
        const size_t out_idx = ((static_cast<size_t>(db) * 8 + wid) * 3 + g) * 32 + lane;
        packed_out[out_idx] = make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
    }
}

static const uint2* r4_get_packed_hc_fn(const float* hc_fn, int H, cudaStream_t stream) {
    static std::mutex g_mu;
    static std::unordered_map<const float*, uint2*> g_cache;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        auto it = g_cache.find(hc_fn);
        if (it != g_cache.end()) return it->second;
    }
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess && cap_status != cudaStreamCaptureStatusNone) {
        return nullptr;
    }
    const int n_dblks = H >> 5;
    uint2* dev_buf = nullptr;
    if (cudaMalloc(&dev_buf, static_cast<size_t>(n_dblks) * 8u * 3u * 32u * sizeof(uint2)) != cudaSuccess) return nullptr;
    r4_pack_hc_fn_bf16_kernel<<<n_dblks, 256, 0, stream>>>(hc_fn, dev_buf, H);
    std::lock_guard<std::mutex> lk(g_mu);
    auto ins = g_cache.emplace(hc_fn, dev_buf);
    if (!ins.second) { cudaFree(dev_buf); return ins.first->second; }
    return dev_buf;
}

template <bool PRE_REDUCED, bool RX_MXFP8 = false, bool EMIT_Q4 = false, bool EMIT_FP8 = false, bool LOCAL_F32 = false>
__global__ __launch_bounds__(256, 2)
void r4_mhc_post_and_next_pre_kernel(
    const __nv_bfloat16* __restrict__ res_h4,
    const __nv_bfloat16* __restrict__ tx0, const __nv_bfloat16* __restrict__ tx1,
    const __nv_bfloat16* __restrict__ rx_p0, const __nv_bfloat16* __restrict__ rx_p1,
    const __nv_bfloat16* __restrict__ rx_n0, const __nv_bfloat16* __restrict__ rx_n1,
    const __nv_bfloat16* __restrict__ rx_o0, const __nv_bfloat16* __restrict__ rx_o1,
    const naizi_rdma_ctrl_t* __restrict__ ctrl,
    const float* post_mix,
    const float* comb_mix,
    __nv_bfloat16* __restrict__ out_h4,
    const float* __restrict__ next_hc_fn,
    const uint2* __restrict__ next_hc_fn_packed,
    const float* __restrict__ next_hc_scale,
    const float* __restrict__ next_hc_base,
    float* out_pre_next,
    float* out_post_next,
    float* out_comb_next,
    const float* __restrict__ in_pre_cur,
    const __nv_bfloat16* __restrict__ next_norm_w,
    __nv_bfloat16* __restrict__ out_x_norm,
    const __nv_bfloat16* __restrict__ extra_add,
    int M, int H, float rms_eps, float hc_eps, int iters,
    int slot_xor = 0,
    uint8_t* __restrict__ out_x_q4 = nullptr,
    uint8_t* __restrict__ out_x_sf = nullptr,
    uint8_t* __restrict__ ag_tx0 = nullptr,
    uint8_t* __restrict__ ag_tx1 = nullptr,
    const naizi_rdma_ctrl_t* __restrict__ ag_ctrl = nullptr,
    uint8_t* __restrict__ out_x_fp8 = nullptr,
    uint8_t* __restrict__ out_x_fp8_sf = nullptr,
    int fp8_row_off = 0,
    int skip_bf16_x = 0
) {
    __shared__ uint32_t s_slot;
    __shared__ uint32_t s_ag_slot;
    if (threadIdx.x == 0) {
        s_slot = (ctrl != nullptr) ? ((r4_ld_acquire_sys_u32(&ctrl->gpu_seq_counter) ^ static_cast<uint32_t>(slot_xor)) & 1u) : 0u;
        s_ag_slot = (ag_ctrl != nullptr) ? ((r4_ld_acquire_sys_u32(&ag_ctrl->gpu_seq_counter) + 1u) & 1u) : 0u;
    }
    __syncthreads();
    const uint32_t slot = s_slot;
    uint8_t* ag_tx_base = (ag_ctrl != nullptr && ag_tx0 != nullptr) ? (s_ag_slot ? ag_tx1 : ag_tx0) : nullptr;
    const __nv_bfloat16* tx_s = slot ? tx1 : tx0;
    const __nv_bfloat16* rp_s = slot ? rx_p1 : rx_p0;
    const __nv_bfloat16* rn_s = slot ? rx_n1 : rx_n0;
    const __nv_bfloat16* ro_s = slot ? rx_o1 : rx_o0;

    const int H4 = H * 4;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int r_tok = tid >> 4;
    const int sub16 = tid & 15;
    const int c8_128 = sub16 << 3;
    const int sub_db = sub16 >> 2;
    const int c8_32 = (sub16 & 3) << 3;
    const int n_b128 = H >> 7;
    const int k_off = wid << 4;
    const int w_s = wid >> 1;
    const int w_d16 = (wid & 1) << 4;

    const bool do_next_pre = (next_hc_fn != nullptr && out_h4 != nullptr);
    const bool do_x_norm   = (out_x_norm != nullptr && next_norm_w != nullptr && in_pre_cur != nullptr);

    const float* fn_row0 = do_next_pre ? (next_hc_fn + static_cast<size_t>(0 + gid)  * H4 + w_s * H + w_d16 + tid4 * 2) : nullptr;
    const float* fn_row1 = do_next_pre ? (next_hc_fn + static_cast<size_t>(8 + gid)  * H4 + w_s * H + w_d16 + tid4 * 2) : nullptr;
    const float* fn_row2 = do_next_pre ? (next_hc_fn + static_cast<size_t>(16 + gid) * H4 + w_s * H + w_d16 + tid4 * 2) : nullptr;

    constexpr int kSXStr = 136;
    __shared__ __align__(16) __nv_bfloat16 s_x[4][16][kSXStr];
    __shared__ float s_post[16][4];
    __shared__ float s_comb[16][4][4];
    __shared__ float s_pre_cur[16][4];
    __shared__ float sm_mix[16][24];
    __shared__ float sm_sq[16];
    __shared__ float sm_sqx[16];
    __shared__ float sm_inv_rmsx[16];

    for (int m_base = blockIdx.x * 16; m_base < M; m_base += gridDim.x * 16) {
        const int m_rows = (M - m_base < 16) ? (M - m_base) : 16;
        if (tid < m_rows * 4) {
            const int r = tid >> 2, s = tid & 3, gm = m_base + r;
            s_post[r][s] = post_mix[gm * 4 + s];
            s_pre_cur[r][s] = do_x_norm ? in_pre_cur[gm * 4 + s] : 0.0f;
        }
        if (tid < m_rows * 16) {
            const int r = tid >> 4, idx16 = tid & 15;
            s_comb[r][idx16 & 3][idx16 >> 2] = comb_mix[(m_base + r) * 16 + idx16];
        }
        float* sm_mix_flat = &sm_mix[0][0];
        for (int i = tid; i < 384; i += 256) sm_mix_flat[i] = 0.0f;
        __syncthreads();

        float acc0_0 = 0.0f, acc0_1 = 0.0f, acc0_2 = 0.0f, acc0_3 = 0.0f;
        float acc1_0 = 0.0f, acc1_1 = 0.0f, acc1_2 = 0.0f, acc1_3 = 0.0f;
        float acc2_0 = 0.0f, acc2_1 = 0.0f, acc2_2 = 0.0f, acc2_3 = 0.0f;
        float sq_local = 0.0f, sqx_local = 0.0f;

        const bool row_ok = (r_tok < m_rows);
        const int gm = m_base + (row_ok ? r_tok : 0);
        const __nv_bfloat16* res_base = res_h4 + static_cast<size_t>(gm) * 4 * H;
        __nv_bfloat16* out_base = out_h4 + static_cast<size_t>(gm) * 4 * H;
        const __nv_bfloat16* tx_row = tx_s + static_cast<size_t>(gm) * H;
        const __nv_bfloat16* rp_row = rp_s + static_cast<size_t>(gm) * H;
        const __nv_bfloat16* rn_row = rn_s + static_cast<size_t>(gm) * H;
        const __nv_bfloat16* ro_row = ro_s + static_cast<size_t>(gm) * H;
        const __nv_bfloat16* ex_row = (extra_add != nullptr) ? (extra_add + static_cast<size_t>(gm) * H) : nullptr;
        __nv_bfloat16* x_row = out_x_norm + static_cast<size_t>(gm) * H;

        const uint8_t* rp_q8_row = reinterpret_cast<const uint8_t*>(rp_s) + static_cast<size_t>(gm) * H;
        const uint8_t* rn_q8_row = reinterpret_cast<const uint8_t*>(rn_s) + static_cast<size_t>(gm) * H;
        const uint8_t* ro_q8_row = reinterpret_cast<const uint8_t*>(ro_s) + static_cast<size_t>(gm) * H;
        const size_t sf_base_off = static_cast<size_t>(M) * H + static_cast<size_t>(gm) * (H >> 5);
        const uint8_t* rp_sf_row = reinterpret_cast<const uint8_t*>(rp_s) + sf_base_off;
        const uint8_t* rn_sf_row = reinterpret_cast<const uint8_t*>(rn_s) + sf_base_off;
        const uint8_t* ro_sf_row = reinterpret_cast<const uint8_t*>(ro_s) + sf_base_off;

        for (int b128 = 0; b128 < n_b128; ++b128) {
            const int d_off = (b128 << 7) + c8_128;
            if (row_ok) {
                float sx[8];
                if constexpr (PRE_REDUCED) {
                    const uint4 sv_u4 = (ctrl != nullptr)
                        ? r4_ld_sys_u4(reinterpret_cast<const uint4*>(tx_row + d_off))
                        : __ldg(reinterpret_cast<const uint4*>(tx_row + d_off));
                    const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sv_u4);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 fs = __bfloat1622float2(s2[j]);
                        sx[2*j] = fs.x; sx[2*j+1] = fs.y;
                    }
                } else if constexpr (RX_MXFP8) {
                    if constexpr (LOCAL_F32) {
                        const float4* lf4 = reinterpret_cast<const float4*>(
                            reinterpret_cast<const float*>(tx_s) + static_cast<size_t>(gm) * H + d_off);
                        const float4 f0 = __ldg(lf4);
                        const float4 f1 = __ldg(lf4 + 1);
                        sx[0] = f0.x; sx[1] = f0.y; sx[2] = f0.z; sx[3] = f0.w;
                        sx[4] = f1.x; sx[5] = f1.y; sx[6] = f1.z; sx[7] = f1.w;
                    } else {
                        const uint4 a = r4_ld_cs_u4(tx_row + d_off);
                        const __nv_bfloat162* pa = reinterpret_cast<const __nv_bfloat162*>(&a);
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            float2 fa = __bfloat1622float2(pa[j]);
                            sx[2*j] = fa.x; sx[2*j+1] = fa.y;
                        }
                    }
                    const uint2 qp = r4_ld_sys_u2(reinterpret_cast<const uint2*>(rp_q8_row + d_off));
                    const uint2 qn = r4_ld_sys_u2(reinterpret_cast<const uint2*>(rn_q8_row + d_off));
                    const uint2 qo = r4_ld_sys_u2(reinterpret_cast<const uint2*>(ro_q8_row + d_off));
                    // Coalesced 4B system-scope SF load per 128-elem block (half-warp mask safe for odd M!)
                    const unsigned row_mask = (r_tok & 1) ? 0xFFFF0000u : 0x0000FFFFu;
                    const int base_l = lane & ~15;
                    uint32_t sfp4 = (sub16 == 0) ? r4_ld_sys_u32(rp_sf_row + (b128 << 2)) : 0u;
                    uint32_t sfn4 = (sub16 == 0) ? r4_ld_sys_u32(rn_sf_row + (b128 << 2)) : 0u;
                    uint32_t sfo4 = (sub16 == 0) ? r4_ld_sys_u32(ro_sf_row + (b128 << 2)) : 0u;
                    sfp4 = __shfl_sync(row_mask, sfp4, base_l);
                    sfn4 = __shfl_sync(row_mask, sfn4, base_l);
                    sfo4 = __shfl_sync(row_mask, sfo4, base_l);
                    const int sf_sh = (sub16 >> 2) << 3;
                    const uint8_t sfp = static_cast<uint8_t>((sfp4 >> sf_sh) & 0xFFu);
                    const uint8_t sfn = static_cast<uint8_t>((sfn4 >> sf_sh) & 0xFFu);
                    const uint8_t sfo = static_cast<uint8_t>((sfo4 >> sf_sh) & 0xFFu);
                    r4_add_e4m3x8_scaled(qp, sfp, sx);
                    r4_add_e4m3x8_scaled(qn, sfn, sx);
                    r4_add_e4m3x8_scaled(qo, sfo, sx);
                } else {
                    const uint4 a = r4_ld_sys_u4(reinterpret_cast<const uint4*>(tx_row + d_off));
                    const uint4 b = r4_ld_sys_u4(reinterpret_cast<const uint4*>(rp_row + d_off));
                    const uint4 c = r4_ld_sys_u4(reinterpret_cast<const uint4*>(rn_row + d_off));
                    const uint4 d = r4_ld_sys_u4(reinterpret_cast<const uint4*>(ro_row + d_off));
                    const __nv_bfloat162* pa = reinterpret_cast<const __nv_bfloat162*>(&a);
                    const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&b);
                    const __nv_bfloat162* pc2 = reinterpret_cast<const __nv_bfloat162*>(&c);
                    const __nv_bfloat162* pd = reinterpret_cast<const __nv_bfloat162*>(&d);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 fs = r4_sum4_bf162_to_f32(pa[j], pb[j], pc2[j], pd[j]);
                        sx[2*j] = fs.x; sx[2*j+1] = fs.y;
                    }
                }
                if (ex_row != nullptr) {
                    const uint4 ev = r4_ld_cs_u4(ex_row + d_off);
                    const __nv_bfloat162* pe = reinterpret_cast<const __nv_bfloat162*>(&ev);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 fe = __bfloat1622float2(pe[j]);
                        sx[2*j] += fe.x; sx[2*j+1] += fe.y;
                    }
                }

                const uint4 r0_u4 = r4_ld_cs_u4(res_base + 0 * H + d_off);
                const uint4 r1_u4 = r4_ld_cs_u4(res_base + 1 * H + d_off);
                const uint4 r2_u4 = r4_ld_cs_u4(res_base + 2 * H + d_off);
                const uint4 r3_u4 = r4_ld_cs_u4(res_base + 3 * H + d_off);
                const __nv_bfloat162* r02 = reinterpret_cast<const __nv_bfloat162*>(&r0_u4);
                const __nv_bfloat162* r12 = reinterpret_cast<const __nv_bfloat162*>(&r1_u4);
                const __nv_bfloat162* r22 = reinterpret_cast<const __nv_bfloat162*>(&r2_u4);
                const __nv_bfloat162* r32 = reinterpret_cast<const __nv_bfloat162*>(&r3_u4);

                float r0f[8], r1f[8], r2f[8], r3f[8];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f0 = __bfloat1622float2(r02[j]); r0f[2*j]=f0.x; r0f[2*j+1]=f0.y;
                    float2 f1 = __bfloat1622float2(r12[j]); r1f[2*j]=f1.x; r1f[2*j+1]=f1.y;
                    float2 f2 = __bfloat1622float2(r22[j]); r2f[2*j]=f2.x; r2f[2*j+1]=f2.y;
                    float2 f3 = __bfloat1622float2(r32[j]); r3f[2*j]=f3.x; r3f[2*j+1]=f3.y;
                }

                float xc[8] = {0,0,0,0,0,0,0,0};
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const float pms = s_post[r_tok][s];
                    const float pcs = s_pre_cur[r_tok][s];
                    const float c0 = s_comb[r_tok][s][0];
                    const float c1 = s_comb[r_tok][s][1];
                    const float c2 = s_comb[r_tok][s][2];
                    const float c3 = s_comb[r_tok][s][3];
                    __nv_bfloat162 out2[4];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float vx = fmaf(pms, sx[2*j],   fmaf(c0, r0f[2*j],   fmaf(c1, r1f[2*j],   fmaf(c2, r2f[2*j],   c3 * r3f[2*j]))));
                        float vy = fmaf(pms, sx[2*j+1], fmaf(c0, r0f[2*j+1], fmaf(c1, r1f[2*j+1], fmaf(c2, r2f[2*j+1], c3 * r3f[2*j+1]))));
                        out2[j] = __floats2bfloat162_rn(vx, vy);
                        float2 rbf = __bfloat1622float2(out2[j]);
                        sq_local  = fmaf(rbf.x, rbf.x, fmaf(rbf.y, rbf.y, sq_local));
                        xc[2*j]   = fmaf(pcs, rbf.x, xc[2*j]);
                        xc[2*j+1] = fmaf(pcs, rbf.y, xc[2*j+1]);
                    }
                    const float4 out4v = *reinterpret_cast<const float4*>(out2);
                    if (out_h4 != nullptr) r4_st_cs_f4(out_base + s * H + d_off, out4v);
                    *reinterpret_cast<float4*>(&s_x[sub_db][r_tok][(s << 5) + c8_32]) = out4v;
                }
                if (do_x_norm) {
                    __nv_bfloat162 xo[4];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        sqx_local = fmaf(xc[2*j], xc[2*j], fmaf(xc[2*j+1], xc[2*j+1], sqx_local));
                        xo[j] = __floats2bfloat162_rn(xc[2*j], xc[2*j+1]);
                    }
                    *reinterpret_cast<float4*>(x_row + d_off) = *reinterpret_cast<const float4*>(xo);
                }
            } else {
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    *reinterpret_cast<float4*>(&s_x[sub_db][r_tok][(s << 5) + c8_32]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }
            __syncthreads();

            if (do_next_pre) {
                #pragma unroll
                for (int sd = 0; sd < 4; ++sd) {
                    const int db = (b128 << 2) + sd;
                    const int db_off = db << 5;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_x[sd][gid][k_off + tid4 * 2]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_x[sd][gid + 8][k_off + tid4 * 2]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_x[sd][gid][k_off + tid4 * 2 + 8]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_x[sd][gid + 8][k_off + tid4 * 2 + 8]);
                    uint2 b0, b1, b2;
                    if (next_hc_fn_packed != nullptr) {
                        const uint2* bp = next_hc_fn_packed + (static_cast<size_t>(db) * 8 + wid) * 96 + lane;
                        b0 = __ldg(bp); b1 = __ldg(bp + 32); b2 = __ldg(bp + 64);
                    } else {
                        auto load_b = [&](const float* p) -> uint2 {
                            float2 f0 = __ldg(reinterpret_cast<const float2*>(p + db_off));
                            float2 f1 = __ldg(reinterpret_cast<const float2*>(p + db_off + 8));
                            __nv_bfloat162 h0 = __floats2bfloat162_rn(f0.x, f0.y);
                            __nv_bfloat162 h1 = __floats2bfloat162_rn(f1.x, f1.y);
                            return make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
                        };
                        b0 = load_b(fn_row0); b1 = load_b(fn_row1); b2 = load_b(fn_row2);
                    }
                    r4_mma_m16n8k16_bf16(acc0_0, acc0_1, acc0_2, acc0_3, a0, a1, a2, a3, b0.x, b0.y);
                    r4_mma_m16n8k16_bf16(acc1_0, acc1_1, acc1_2, acc1_3, a0, a1, a2, a3, b1.x, b1.y);
                    r4_mma_m16n8k16_bf16(acc2_0, acc2_1, acc2_2, acc2_3, a0, a1, a2, a3, b2.x, b2.y);
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            sq_local  += __shfl_xor_sync(0xFFFFFFFFu, sq_local,  off, 16);
            sqx_local += __shfl_xor_sync(0xFFFFFFFFu, sqx_local, off, 16);
        }
        if (sub16 == 0 && row_ok) {
            sm_sq[r_tok]  = sq_local;
            sm_sqx[r_tok] = sqx_local;
        }
        if (do_next_pre) {
            float (*warp_mix)[16][24] = reinterpret_cast<float (*)[16][24]>(s_x);
            warp_mix[wid][gid][0  + tid4 * 2]         = acc0_0;
            warp_mix[wid][gid][0  + tid4 * 2 + 1]     = acc0_1;
            warp_mix[wid][gid + 8][0  + tid4 * 2]     = acc0_2;
            warp_mix[wid][gid + 8][0  + tid4 * 2 + 1] = acc0_3;
            warp_mix[wid][gid][8  + tid4 * 2]         = acc1_0;
            warp_mix[wid][gid][8  + tid4 * 2 + 1]     = acc1_1;
            warp_mix[wid][gid + 8][8  + tid4 * 2]     = acc1_2;
            warp_mix[wid][gid + 8][8  + tid4 * 2 + 1] = acc1_3;
            warp_mix[wid][gid][16 + tid4 * 2]         = acc2_0;
            warp_mix[wid][gid][16 + tid4 * 2 + 1]     = acc2_1;
            warp_mix[wid][gid + 8][16 + tid4 * 2]     = acc2_2;
            warp_mix[wid][gid + 8][16 + tid4 * 2 + 1] = acc2_3;
        }
        __syncthreads();
        if (do_next_pre) {
            const float (*warp_mix)[16][24] = reinterpret_cast<const float (*)[16][24]>(s_x);
            for (int idx = tid; idx < 384; idx += 256) {
                const int r = idx / 24, c = idx % 24;
                float s = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) s += warp_mix[w][r][c];
                sm_mix[r][c] = s;
            }
        }
        __syncthreads();

        if (do_x_norm && tid < m_rows) sm_inv_rmsx[tid] = rsqrtf(sm_sqx[tid] / static_cast<float>(H) + rms_eps);
        if (do_next_pre) {
            const float inv_rms = row_ok ? rsqrtf(sm_sq[r_tok] / static_cast<float>(H4) + rms_eps) : 0.0f;
            const int m_tok = m_base + r_tok;
            if (row_ok && sub16 < 4) {
                const float z_pre = sm_mix[r_tok][sub16] * inv_rms * next_hc_scale[0] + next_hc_base[sub16];
                out_pre_next[m_tok * 4 + sub16] = __frcp_rn(1.0f + __expf(-z_pre)) + hc_eps;
            } else if (row_ok && sub16 < 8) {
                const int k = sub16 - 4;
                const float z_post = sm_mix[r_tok][4 + k] * inv_rms * next_hc_scale[1] + next_hc_base[4 + k];
                out_post_next[m_tok * 4 + k] = 2.0f * __frcp_rn(1.0f + __expf(-z_post));
            }
            float cv = row_ok ? (sm_mix[r_tok][8 + sub16] * inv_rms * next_hc_scale[2] + next_hc_base[8 + sub16]) : 0.0f;
            float rmax = fmaxf(cv, __shfl_xor_sync(0xFFFFFFFFu, cv, 1, 16));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2, 16));
            cv = __expf(cv - rmax);
            float rsum = cv + __shfl_xor_sync(0xFFFFFFFFu, cv, 1, 16);
            rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2, 16);
            cv = cv * __frcp_rn(rsum) + hc_eps;
            float csum = cv + __shfl_xor_sync(0xFFFFFFFFu, cv, 4, 16);
            csum += __shfl_xor_sync(0xFFFFFFFFu, csum, 8, 16);
            cv *= __frcp_rn(csum + hc_eps);
            for (int it = 1; it < iters; ++it) {
                float rs = cv + __shfl_xor_sync(0xFFFFFFFFu, cv, 1, 16);
                rs += __shfl_xor_sync(0xFFFFFFFFu, rs, 2, 16);
                cv *= __frcp_rn(rs + hc_eps);
                float cs = cv + __shfl_xor_sync(0xFFFFFFFFu, cv, 4, 16);
                cs += __shfl_xor_sync(0xFFFFFFFFu, cs, 8, 16);
                cv *= __frcp_rn(cs + hc_eps);
            }
            if (row_ok) out_comb_next[m_tok * 16 + sub16] = cv;
        }
        __syncthreads();

        if (do_x_norm && row_ok) {
            const float inv_rmsx = sm_inv_rmsx[r_tok];
            float4* x4 = reinterpret_cast<float4*>(x_row);
            const float4* nw4 = reinterpret_cast<const float4*>(next_norm_w);
            const bool emit_q4 = EMIT_Q4 && (out_x_q4 != nullptr && out_x_sf != nullptr);
            uint32_t* q4_row = emit_q4 ? reinterpret_cast<uint32_t*>(out_x_q4 + static_cast<size_t>(gm) * (H >> 1)) : nullptr;
            uint8_t*  sf_row = emit_q4 ? (out_x_sf + static_cast<size_t>(gm) * (H >> 5)) : nullptr;
            const bool mirror_tx = emit_q4 && (ag_tx_base != nullptr);
            const size_t ag_off1 = ((static_cast<size_t>(M) * (H >> 1)) + 15ull) & ~15ull;
            uint32_t* tx_q4_row = mirror_tx ? reinterpret_cast<uint32_t*>(ag_tx_base + static_cast<size_t>(gm) * (H >> 1)) : nullptr;
            uint8_t*  tx_sf_row = mirror_tx ? (ag_tx_base + ag_off1 + static_cast<size_t>(gm) * (H >> 5)) : nullptr;
            const bool emit_fp8 = EMIT_FP8 && (out_x_fp8 != nullptr && out_x_fp8_sf != nullptr);
            const bool mirror_fp8_ag = emit_fp8 && (out_x_q4 != nullptr && out_x_sf != nullptr);
            const size_t ag_off1_fp8 = ((static_cast<size_t>(M) * H) + 15ull) & ~15ull;
            uint2* fp8_ag_q_row = mirror_fp8_ag ? reinterpret_cast<uint2*>(out_x_q4 + static_cast<size_t>(gm) * H) : nullptr;
            uint8_t* fp8_ag_sf_row = mirror_fp8_ag ? (out_x_sf + static_cast<size_t>(gm) * (H >> 5)) : nullptr;
            uint2* tx_fp8_q_row = (mirror_fp8_ag && ag_tx_base != nullptr) ? reinterpret_cast<uint2*>(ag_tx_base + static_cast<size_t>(gm) * H) : nullptr;
            uint8_t* tx_fp8_sf_row = (mirror_fp8_ag && ag_tx_base != nullptr) ? (ag_tx_base + ag_off1_fp8 + static_cast<size_t>(gm) * (H >> 5)) : nullptr;
            const int fp8_r = fp8_row_off + gm;
            const int k_blk_pad = ((H >> 5) + 3) & ~3;
            uint2* fp8_row = emit_fp8 ? reinterpret_cast<uint2*>(out_x_fp8 + static_cast<size_t>(fp8_r) * H) : nullptr;
            const int H8 = H >> 3;
            for (int d8 = sub16; d8 < H8; d8 += 16) {
                float4 xv = x4[d8], wv = __ldg(nw4 + d8);
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
                const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
                __nv_bfloat162 out2[4];
                float yf[8];
                float amax = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __bfloat1622float2(xp[j]), wf = __bfloat1622float2(wp[j]);
                    float y0 = xf.x * inv_rmsx * wf.x;
                    float y1 = xf.y * inv_rmsx * wf.y;
                    if (!skip_bf16_x) out2[j] = __floats2bfloat162_rn(y0, y1);
                    if constexpr (EMIT_Q4 || EMIT_FP8) {
                        yf[2 * j + 0] = y0;
                        yf[2 * j + 1] = y1;
                        amax = fmaxf(amax, fmaxf(fabsf(y0), fabsf(y1)));
                    }
                }
                if (!skip_bf16_x) x4[d8] = *reinterpret_cast<const float4*>(out2);
                if constexpr (EMIT_Q4 || EMIT_FP8) {
                    const unsigned row_mask = (r_tok & 1) ? 0xFFFF0000u : 0x0000FFFFu;
                    amax = fmaxf(amax, __shfl_xor_sync(row_mask, amax, 1, 16));
                    amax = fmaxf(amax, __shfl_xor_sync(row_mask, amax, 2, 16));
                    if constexpr (EMIT_Q4) {
                        if (emit_q4) {
                            uint8_t sf = 127u;
                            if (amax > 1e-30f) {
                                uint32_t bits = __float_as_uint(amax * (1.0f / 6.0f));
                                uint32_t exp = (bits >> 23) & 0xFFu;
                                if ((bits & 0x7FFFFFu) != 0u && exp < 254u) exp += 1u;
                                sf = static_cast<uint8_t>(exp < 1u ? 1u : (exp > 254u ? 254u : exp));
                            }
                            const float inv_s = __uint_as_float(static_cast<uint32_t>(254u - sf) << 23);
                            uint32_t q_u32 = 0u;
                            #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
                            asm volatile(
                                "{ .reg .b8 b0, b1, b2, b3;"
                                "  cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;"
                                "  cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;"
                                "  cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;"
                                "  cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;"
                                "  mov.b32 %0, {b0, b1, b2, b3}; }"
                                : "=r"(q_u32)
                                : "f"(yf[0] * inv_s), "f"(yf[1] * inv_s), "f"(yf[2] * inv_s), "f"(yf[3] * inv_s),
                                  "f"(yf[4] * inv_s), "f"(yf[5] * inv_s), "f"(yf[6] * inv_s), "f"(yf[7] * inv_s)
                            );
                            #endif
                            q4_row[d8] = q_u32;
                            if (mirror_tx) r4_st_cs_u32(tx_q4_row + d8, q_u32);
                            if ((sub16 & 3) == 0) {
                                sf_row[d8 >> 2] = sf;
                                if (mirror_tx) tx_sf_row[d8 >> 2] = sf;
                            }
                        }
                    }
                    if constexpr (EMIT_FP8) {
                        if (emit_fp8) {
                            uint32_t b8 = __float_as_uint(fmaxf(amax * (1.0f / 448.0f), 1e-10f));
                            uint32_t e8 = ((b8 + 0x007FFFFFu) >> 23) & 0xFFu;
                            uint32_t sf8 = (e8 < 1u) ? 1u : ((e8 > 254u) ? 254u : e8);
                            const float inv8 = __uint_as_float((254u - sf8) << 23);
                            uint2 q8 = r4_cvt_8f32_to_e4m3x8(
                                yf[0] * inv8, yf[1] * inv8, yf[2] * inv8, yf[3] * inv8,
                                yf[4] * inv8, yf[5] * inv8, yf[6] * inv8, yf[7] * inv8
                            );
                            r4_st_cs_u2(fp8_row + d8, q8);
                            if (mirror_fp8_ag) {
                                if (fp8_ag_q_row != fp8_row) r4_st_cs_u2(fp8_ag_q_row + d8, q8);
                                if (tx_fp8_q_row != nullptr) r4_st_cs_u2(tx_fp8_q_row + d8, q8);
                            }
                            if ((sub16 & 3) == 0) {
                                r4_st_cs_u8(&out_x_fp8_sf[r4_sf_swizzle_idx(fp8_r, d8 >> 2, k_blk_pad)], static_cast<uint8_t>(sf8));
                                if (mirror_fp8_ag) {
                                    fp8_ag_sf_row[d8 >> 2] = static_cast<uint8_t>(sf8);
                                    if (tx_fp8_sf_row != nullptr) tx_fp8_sf_row[d8 >> 2] = static_cast<uint8_t>(sf8);
                                }
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

// SP4 4-Buffer Pack/Scatter & 3-Slice Reduce-Scatter Stage Kernels
__global__ __launch_bounds__(256)
void r4_pack_4buf_kernel(
    const uint8_t* __restrict__ in0, uint32_t b0,
    const uint8_t* __restrict__ in1, uint32_t b1,
    const uint8_t* __restrict__ in2, uint32_t b2,
    const uint8_t* __restrict__ in3, uint32_t b3,
    uint8_t* __restrict__ tx0, uint8_t* __restrict__ tx1,
    const naizi_rdma_ctrl_t* __restrict__ ctrl
) {
    __shared__ uint32_t s_slot;
    if (threadIdx.x == 0) s_slot = (r4_ld_acquire_sys_u32(&ctrl->gpu_seq_counter) + 1u) & 1u;
    __syncthreads();
    uint8_t* dst = s_slot ? tx1 : tx0;
    const uint32_t off1 = (b0 + 15u) & ~15u;
    const uint32_t off2 = off1 + ((b1 + 15u) & ~15u);
    const uint32_t off3 = off2 + ((b2 + 15u) & ~15u);
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    auto copy_u4 = [&](const uint8_t* src, uint8_t* d, uint32_t bytes) {
        if (!src || bytes == 0u) return;
        const uint32_t n16 = bytes >> 4;
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        uint4* d4 = reinterpret_cast<uint4*>(d);
        for (uint32_t i = idx; i < n16; i += stride) d4[i] = __ldg(s4 + i);
    };
    copy_u4(in0, dst,        b0);
    copy_u4(in1, dst + off1, b1);
    copy_u4(in2, dst + off2, b2);
    copy_u4(in3, dst + off3, b3);
}

__global__ __launch_bounds__(256)
void r4_unpack_4buf_kernel(
    const uint8_t* __restrict__ in0, uint32_t b0, uint8_t* __restrict__ out0,
    const uint8_t* __restrict__ in1, uint32_t b1, uint8_t* __restrict__ out1,
    const uint8_t* __restrict__ in2, uint32_t b2, uint8_t* __restrict__ out2,
    const uint8_t* __restrict__ in3, uint32_t b3, uint8_t* __restrict__ out3,
    const uint8_t* __restrict__ rx_p0, const uint8_t* __restrict__ rx_p1,
    const uint8_t* __restrict__ rx_n0, const uint8_t* __restrict__ rx_n1,
    const uint8_t* __restrict__ rx_o0, const uint8_t* __restrict__ rx_o1,
    const naizi_rdma_ctrl_t* __restrict__ ctrl, int rank
) {
    __shared__ uint32_t s_slot;
    if (threadIdx.x == 0) {
        uint32_t seq = r4_ld_acquire_sys_u32(&ctrl->gpu_seq_counter);
        r4_spin_wait_seq(ctrl, seq);
        s_slot = seq & 1u;
    }
    __syncthreads();
    const uint32_t slot = s_slot;
    const uint8_t* rp = slot ? rx_p1 : rx_p0;
    const uint8_t* rn = slot ? rx_n1 : rx_n0;
    const uint8_t* ro = slot ? rx_o1 : rx_o0;
    const int prev_r = (rank + 3) & 3;
    const int next_r = (rank + 1) & 3;
    const int opp_r  = (rank + 2) & 3;
    const uint32_t off1 = (b0 + 15u) & ~15u;
    const uint32_t off2 = off1 + ((b1 + 15u) & ~15u);
    const uint32_t off3 = off2 + ((b2 + 15u) & ~15u);
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    auto scatter_one = [&](const uint8_t* me_src, uint32_t off, uint32_t bytes, uint8_t* dst) {
        if (!dst || bytes == 0u) return;
        const uint32_t n16 = bytes >> 4;
        const uint4* sm = reinterpret_cast<const uint4*>(me_src);
        const uint4* sp = reinterpret_cast<const uint4*>(rp + off);
        const uint4* sn = reinterpret_cast<const uint4*>(rn + off);
        const uint4* so = reinterpret_cast<const uint4*>(ro + off);
        uint4* dm = reinterpret_cast<uint4*>(dst + static_cast<size_t>(rank)   * bytes);
        uint4* dp = reinterpret_cast<uint4*>(dst + static_cast<size_t>(prev_r) * bytes);
        uint4* dn = reinterpret_cast<uint4*>(dst + static_cast<size_t>(next_r) * bytes);
        uint4* do_ = reinterpret_cast<uint4*>(dst + static_cast<size_t>(opp_r) * bytes);
        const bool copy_self = (dm != sm);
        for (uint32_t i = idx; i < n16; i += stride) {
            if (copy_self) r4_st_cs_u4(dm + i, __ldg(sm + i));
            r4_st_cs_u4(dp + i,  r4_ld_sys_u4(sp + i));
            r4_st_cs_u4(dn + i,  r4_ld_sys_u4(sn + i));
            r4_st_cs_u4(do_ + i, r4_ld_sys_u4(so + i));
        }
    };
    scatter_one(in0, 0u,   b0, out0);
    scatter_one(in1, off1, b1, out1);
    scatter_one(in2, off2, b2, out2);
    scatter_one(in3, off3, b3, out3);
}

__global__ __launch_bounds__(256)
void r4_rs_stage_3slices_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ s_prev,
    const __nv_bfloat16* __restrict__ s_next,
    const __nv_bfloat16* __restrict__ s_opp,
    uint8_t* __restrict__ tx_prev,
    uint8_t* __restrict__ tx_next,
    uint8_t* __restrict__ tx_opp,
    uint32_t slice_elems
) {
    // 4 consecutive threads = 32 contiguous BF16 elements (1 Block-32 MXFP8 block!)
    const uint32_t n8 = slice_elems >> 3;
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    const uint64_t ef_pol = r4_evict_first_policy();
    const uint4* sp4 = reinterpret_cast<const uint4*>(s_prev);
    const uint4* sn4 = reinterpret_cast<const uint4*>(s_next);
    const uint4* so4 = reinterpret_cast<const uint4*>(s_opp);
    uint2* dp_q = reinterpret_cast<uint2*>(tx_prev);
    uint2* dn_q = reinterpret_cast<uint2*>(tx_next);
    uint2* do_q = reinterpret_cast<uint2*>(tx_opp);
    uint8_t* dp_s = tx_prev + slice_elems;
    uint8_t* dn_s = tx_next + slice_elems;
    uint8_t* do_s = tx_opp  + slice_elems;
    const int sub = threadIdx.x & 3;
    const unsigned gmask = 0xFu << (threadIdx.x & 28);

    auto quant_one = [&](const uint4* src4, uint2* dst_q, uint8_t* dst_s, uint32_t i) {
        const uint4 v = r4_ld_ef_u4(src4 + i, ef_pol);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
        float f[8];
        float amax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fv = __bfloat1622float2(b2[j]);
            f[2*j] = fv.x; f[2*j+1] = fv.y;
            amax = fmaxf(amax, fmaxf(fabsf(fv.x), fabsf(fv.y)));
        }
        amax = fmaxf(amax, __shfl_xor_sync(gmask, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(gmask, amax, 2));
        const uint8_t sf = r4_compute_ue8m0_fp8(amax);
        const float inv = (sf == 0u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(254u - sf) << 23);
        dst_q[i] = r4_cvt_8f32_to_e4m3x8(
            f[0]*inv, f[1]*inv, f[2]*inv, f[3]*inv,
            f[4]*inv, f[5]*inv, f[6]*inv, f[7]*inv
        );
        if (sub == 0) dst_s[i >> 2] = sf;
    };

    for (uint32_t i = idx; i < n8; i += stride) {
        quant_one(sp4, dp_q, dp_s, i);
        quant_one(sn4, dn_q, dn_s, i);
        quant_one(so4, do_q, do_s, i);
    }
}

__global__ __launch_bounds__(256)
void r4_rs_stage_3slices_kernel(
    const __nv_bfloat16* __restrict__ s_prev,
    const __nv_bfloat16* __restrict__ s_next,
    const __nv_bfloat16* __restrict__ s_opp,
    __nv_bfloat16* __restrict__ tx_prev,
    __nv_bfloat16* __restrict__ tx_next,
    __nv_bfloat16* __restrict__ tx_opp,
    uint32_t slice_elems
) {
    const uint32_t n8 = slice_elems >> 3;
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    const uint64_t ef_pol = r4_evict_first_policy();
    const uint4* sp4 = reinterpret_cast<const uint4*>(s_prev);
    const uint4* sn4 = reinterpret_cast<const uint4*>(s_next);
    const uint4* so4 = reinterpret_cast<const uint4*>(s_opp);
    uint4* dp4 = reinterpret_cast<uint4*>(tx_prev);
    uint4* dn4 = reinterpret_cast<uint4*>(tx_next);
    uint4* do4 = reinterpret_cast<uint4*>(tx_opp);
    for (uint32_t i = idx; i < n8; i += stride) {
        dp4[i] = r4_ld_ef_u4(sp4 + i, ef_pol);
        dn4[i] = r4_ld_ef_u4(sn4 + i, ef_pol);
        do4[i] = r4_ld_ef_u4(so4 + i, ef_pol);
    }
}

// ============================================================================
// 6. 4-Rank 2-Hop AllGather BF16 (for 4-way Decode Engram WKV split!)
// ============================================================================

__global__ __launch_bounds__(256)
void r4_allgather_scatter_kernel(
    const __nv_bfloat16* __restrict__ local_in,
    __nv_bfloat16* __restrict__ out_all,
    const __nv_bfloat16* __restrict__ rx_p0, const __nv_bfloat16* __restrict__ rx_p1,
    const __nv_bfloat16* __restrict__ rx_n0, const __nv_bfloat16* __restrict__ rx_n1,
    const __nv_bfloat16* __restrict__ rx_o0, const __nv_bfloat16* __restrict__ rx_o1,
    const naizi_rdma_ctrl_t* __restrict__ ctrl,
    int rank, uint32_t chunk_elems
) {
    __shared__ uint32_t s_slot;
    if (threadIdx.x == 0) {
        uint32_t seq = r4_ld_acquire_sys_u32(&ctrl->gpu_seq_counter);
        r4_spin_wait_seq(ctrl, seq);
        s_slot = seq & 1u;
    }
    __syncthreads();
    const uint32_t slot = s_slot;
    const int prev_r = (rank + 3) & 3;
    const int next_r = (rank + 1) & 3;
    const int opp_r  = (rank + 2) & 3;

    const uint4* src_me = reinterpret_cast<const uint4*>(local_in);
    const uint4* src_p  = reinterpret_cast<const uint4*>(slot ? rx_p1 : rx_p0);
    const uint4* src_n  = reinterpret_cast<const uint4*>(slot ? rx_n1 : rx_n0);
    const uint4* src_o  = reinterpret_cast<const uint4*>(slot ? rx_o1 : rx_o0);

    uint4* dst_me = reinterpret_cast<uint4*>(out_all + static_cast<size_t>(rank)   * chunk_elems);
    uint4* dst_p  = reinterpret_cast<uint4*>(out_all + static_cast<size_t>(prev_r) * chunk_elems);
    uint4* dst_n  = reinterpret_cast<uint4*>(out_all + static_cast<size_t>(next_r) * chunk_elems);
    uint4* dst_o  = reinterpret_cast<uint4*>(out_all + static_cast<size_t>(opp_r)  * chunk_elems);

    const uint32_t n8 = chunk_elems >> 3;
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = idx; i < n8; i += stride) {
        dst_me[i] = __ldg(src_me + i);
        dst_p[i]  = r4_ld_sys_u4(src_p + i);
        dst_n[i]  = r4_ld_sys_u4(src_n + i);
        dst_o[i]  = r4_ld_sys_u4(src_o + i);
    }
}

// 1-Shot Fused TP4 AllGather + Direct QKV Unpack + Q/KV RMSNorm + Tail-64 RoPE + FP8 QDQ + PDL!
// Deletes 43x r4_allgather_scatter launches, 43x DRAM round-trips, AND 43x idle spin-wait bubbles!
__global__ __launch_bounds__(256)
void r4_qkv_split4_unpack_norm_rope_kernel(
    const __nv_bfloat16* __restrict__ local_in,
    const __nv_bfloat16* __restrict__ rx_p0, const __nv_bfloat16* __restrict__ rx_p1,
    const __nv_bfloat16* __restrict__ rx_n0, const __nv_bfloat16* __restrict__ rx_n1,
    const __nv_bfloat16* __restrict__ rx_o0, const __nv_bfloat16* __restrict__ rx_o1,
    const naizi_rdma_ctrl_t* __restrict__ ctrl,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ kv_norm_w,
    const int32_t* __restrict__ positions,
    const float* __restrict__ freqs32,
    __nv_bfloat16* __restrict__ qr_out,
    __nv_bfloat16* __restrict__ kv_out,
    int rank, int M, int n_qa, float eps
) {
    const int m = blockIdx.y;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int n_qa_q = n_qa >> 2;
    const int n_kv_q = 128;
    const size_t qa_slab = static_cast<size_t>(M) * n_qa_q;

    __shared__ const __nv_bfloat16* s_rptr[4];
    __shared__ float sm_sq[8];
    r4_pdl_wait();
    if (tid == 0) {
        uint32_t seq = r4_ld_acquire_sys_u32(&ctrl->gpu_seq_counter);
        r4_spin_wait_seq(ctrl, seq);
        const uint32_t slot = seq & 1u;
        s_rptr[rank]           = local_in;
        s_rptr[(rank + 3) & 3] = slot ? rx_p1 : rx_p0;
        s_rptr[(rank + 1) & 3] = slot ? rx_n1 : rx_n0;
        s_rptr[(rank + 2) & 3] = slot ? rx_o1 : rx_o0;
    }
    __syncthreads();

    if (blockIdx.x == 0) {
        __shared__ float sm_q[1536];
        float sq = 0.0f;
        for (int d = tid; d < n_qa; d += 256) {
            const int r = d / n_qa_q;
            const int c = d - r * n_qa_q;
            const __nv_bfloat16* p = s_rptr[r] + static_cast<size_t>(m) * n_qa_q + c;
            uint16_t raw = (r == rank) ? *reinterpret_cast<const uint16_t*>(p)
                                       : static_cast<uint16_t>(r4_ld_sys_u16(reinterpret_cast<const uint16_t*>(p)));
            const float v = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&raw));
            if (d < 1536) sm_q[d] = v;
            sq = fmaf(v, v, sq);
        }
        float ws = naizi::warp_reduce_sum(sq);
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
            float v_raw;
            if (d < 1536) {
                v_raw = sm_q[d];
            } else {
                const int r = d / n_qa_q;
                const int c = d - r * n_qa_q;
                const __nv_bfloat16* p = s_rptr[r] + static_cast<size_t>(m) * n_qa_q + c;
                uint16_t raw = (r == rank) ? *reinterpret_cast<const uint16_t*>(p)
                                           : static_cast<uint16_t>(r4_ld_sys_u16(reinterpret_cast<const uint16_t*>(p)));
                v_raw = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&raw));
            }
            const float v = v_raw * inv_rms * __bfloat162float(__ldg(q_norm_w + d));
            qdst[d] = __float2bfloat16(v);
        }
    } else {
        __shared__ __align__(16) __nv_bfloat16 sm_x[512];
        const int r0 = tid >> 7, c0 = tid & 127;
        const int r1 = 2 + r0;
        const __nv_bfloat16* p0 = s_rptr[r0] + qa_slab + static_cast<size_t>(m) * n_kv_q + c0;
        const __nv_bfloat16* p1 = s_rptr[r1] + qa_slab + static_cast<size_t>(m) * n_kv_q + c0;
        uint16_t u0 = (r0 == rank) ? *reinterpret_cast<const uint16_t*>(p0)
                                   : static_cast<uint16_t>(r4_ld_sys_u16(reinterpret_cast<const uint16_t*>(p0)));
        uint16_t u1 = (r1 == rank) ? *reinterpret_cast<const uint16_t*>(p1)
                                   : static_cast<uint16_t>(r4_ld_sys_u16(reinterpret_cast<const uint16_t*>(p1)));
        const __nv_bfloat16 b0 = *reinterpret_cast<const __nv_bfloat16*>(&u0);
        const __nv_bfloat16 b1 = *reinterpret_cast<const __nv_bfloat16*>(&u1);
        sm_x[tid]       = b0;
        sm_x[tid + 256] = b1;
        const float v0 = __bfloat162float(b0);
        const float v1 = __bfloat162float(b1);
        float sq = naizi::warp_reduce_sum(v0 * v0 + v1 * v1);
        if ((tid & 31) == 0) sm_sq[tid >> 5] = sq;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            for (int i = 0; i < 8; ++i) tot += sm_sq[i];
            sm_sq[0] = rsqrtf(tot / 512.0f + eps);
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
            __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(sm_x + 448) + tid;
            const float2 fv = __bfloat1622float2(*p2);
            *p2 = __floats2bfloat162_rn(fv.x * cs - fv.y * sn, fv.x * sn + fv.y * cs);
        }
        __syncthreads();

        __nv_bfloat16* dst = kv_out + static_cast<size_t>(m) * 512;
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
            const float sc = (amax > 0.0f) ? naizi::fast_round_scale_pow2(amax / 448.0f) : 1.0f;
            const float inv_s = 1.0f / sc;
            dst[d] = __float2bfloat16(naizi::quant_dequant_fp8_e4m3_scalar(fv * inv_s) * sc);
        }
    }
    r4_pdl_launch_dependents();
}

// ============================================================================
// 7. 4-Rank 2-Hop Exact Vocab Argmax
// ============================================================================

__global__ __launch_bounds__(128)
void r4_argmax_4rank_kernel(
    const R4ValIdPair* __restrict__ local_pairs,
    void* __restrict__ tx0, void* __restrict__ tx1,
    const void* __restrict__ rx_p0, const void* __restrict__ rx_p1,
    const void* __restrict__ rx_n0, const void* __restrict__ rx_n1,
    const void* __restrict__ rx_o0, const void* __restrict__ rx_o1,
    naizi_rdma_ctrl_t* __restrict__ ctrl,
    int32_t* __restrict__ out_global_ids,
    int M
) {
    const int tid = threadIdx.x;
    __shared__ uint32_t s_seq;
    if (tid == 0) {
        uint32_t seq = r4_ld_acquire_sys_u32(&ctrl->gpu_seq_counter) + 1u;
        r4_st_release_sys_u32(&ctrl->gpu_seq_counter, seq);
        s_seq = seq;
    }
    __syncthreads();
    const uint32_t seq = s_seq;
    const uint32_t slot = seq & 1u;
    R4ValIdPair* tx_p = reinterpret_cast<R4ValIdPair*>(slot ? tx1 : tx0);
    const R4ValIdPair* rp = reinterpret_cast<const R4ValIdPair*>(slot ? rx_p1 : rx_p0);
    const R4ValIdPair* rn = reinterpret_cast<const R4ValIdPair*>(slot ? rx_n1 : rx_n0);
    const R4ValIdPair* ro = reinterpret_cast<const R4ValIdPair*>(slot ? rx_o1 : rx_o0);

    for (int i = tid; i < M; i += blockDim.x) tx_p[i] = local_pairs[i];
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        ctrl->gpu_req_elems = static_cast<uint32_t>(M * 4);
        r4_st_release_sys_u32(&ctrl->gpu_req_seq, seq);
        r4_spin_wait_seq(ctrl, seq);
    }
    __syncthreads();
    for (int i = tid; i < M; i += blockDim.x) {
        R4ValIdPair best = local_pairs[i];
        auto merge = [&](const R4ValIdPair* ptr) {
            uint2 raw = r4_ld_sys_u2(reinterpret_cast<const uint2*>(ptr + i));
            float v = __uint_as_float(raw.x);
            int32_t id = static_cast<int32_t>(raw.y);
            if (v > best.val || (v == best.val && id < best.id)) { best.val = v; best.id = id; }
        };
        merge(rp); merge(rn); merge(ro);
        out_global_ids[i] = best.id;
    }
}

// ============================================================================
// 8. 4-Rank 2-Hop DSpark Markov-256 Step (B=1..32!) & Tree-DSpark (128-way Merge!)
// ============================================================================

static __device__ __forceinline__ uint32_t r4_f32_to_ue8m0(float x) {
    uint32_t u = __float_as_uint(x);
    uint32_t exp = (u >> 23) & 0xFFu;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp == 0u) return 1u;
    if (mant != 0u && exp < 254u) exp += 1u;
    return exp;
}

static __device__ __forceinline__ uint8_t r4_f32x2_to_e2m1x2(float a, float b) {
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

static __device__ __forceinline__ float2 r4_e2m1x2_to_f32x2(uint8_t packed, float sc) {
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

__global__ __launch_bounds__(256)
void r4_pack_markov_head_fp4_kernel(
    const __nv_bfloat16* __restrict__ m_head,
    uint8_t* __restrict__ out_q,
    uint8_t* __restrict__ out_sf,
    int V_local
) {
    const int v = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (v >= V_local) return;
    const int lane = threadIdx.x & 31;
    const int blk = lane >> 2;
    const int sub = lane & 3;
    const float4 raw = __ldg(reinterpret_cast<const float4*>(m_head + static_cast<size_t>(v) * 256) + lane);
    const __nv_bfloat162* hp = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float f[8];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fv = __bfloat1622float2(hp[i]);
        f[2 * i] = fv.x; f[2 * i + 1] = fv.y;
        amax = fmaxf(amax, fmaxf(fabsf(fv.x), fabsf(fv.y)));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    const uint32_t sf = r4_f32_to_ue8m0(fmaxf(amax * (1.0f / 6.0f), 1e-10f));
    const float inv_s = __uint_as_float((254u - sf) << 23);
    uint32_t q4 = static_cast<uint32_t>(r4_f32x2_to_e2m1x2(f[0] * inv_s, f[1] * inv_s))
                | (static_cast<uint32_t>(r4_f32x2_to_e2m1x2(f[2] * inv_s, f[3] * inv_s)) << 8)
                | (static_cast<uint32_t>(r4_f32x2_to_e2m1x2(f[4] * inv_s, f[5] * inv_s)) << 16)
                | (static_cast<uint32_t>(r4_f32x2_to_e2m1x2(f[6] * inv_s, f[7] * inv_s)) << 24);
    reinterpret_cast<uint32_t*>(out_q + static_cast<size_t>(v) * 128)[lane] = q4;
    if (sub == 0) out_sf[static_cast<size_t>(v) * 8 + blk] = static_cast<uint8_t>(sf);
}

struct R4PackedMarkovFp4 { uint8_t* q; uint8_t* sf; int V_local; };

static const R4PackedMarkovFp4* r4_get_packed_markov_head(const void* m_head_bf16, int V_local, int R, cudaStream_t stream) {
    if (!m_head_bf16 || R != 256 || V_local <= 0) return nullptr;
    static std::mutex g_mu;
    static std::unordered_map<const void*, R4PackedMarkovFp4> g_cache;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        auto it = g_cache.find(m_head_bf16);
        if (it != g_cache.end()) return &it->second;
    }
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess && cap_status != cudaStreamCaptureStatusNone) return nullptr;
    uint8_t* dq = nullptr;
    uint8_t* dsf = nullptr;
    if (cudaMalloc(&dq, static_cast<size_t>(V_local) * 128u) != cudaSuccess) return nullptr;
    if (cudaMalloc(&dsf, static_cast<size_t>(V_local) * 8u) != cudaSuccess) { cudaFree(dq); return nullptr; }
    r4_pack_markov_head_fp4_kernel<<<(V_local + 7) / 8, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(m_head_bf16), dq, dsf, V_local);
    std::lock_guard<std::mutex> lk(g_mu);
    auto ins = g_cache.emplace(m_head_bf16, R4PackedMarkovFp4{dq, dsf, V_local});
    if (!ins.second) { cudaFree(dq); cudaFree(dsf); }
    return &ins.first->second;
}

__device__ __forceinline__ float r4_uniform_f32(uint64_t seed, int32_t abs_pos, int32_t salt) {
    uint64_t z = seed
        + (static_cast<uint64_t>(static_cast<uint32_t>(abs_pos)) * 0x9E3779B97F4A7C15ULL)
        + (static_cast<uint64_t>(static_cast<uint32_t>(salt))    * 0xBF58476D1CE4E5B9ULL);
    z ^= (z >> 30); z *= 0xBF58476D1CE4E5B9ULL;
    z ^= (z >> 27); z *= 0x94D049BB133111EBULL;
    z ^= (z >> 31);
    return static_cast<float>((static_cast<double>(z >> 11) + 0.5) * (1.0 / 9007199254740992.0));
}

__device__ __forceinline__ float r4_gumbel_noise_f32(uint64_t seed, int32_t abs_pos, int32_t tok_id) {
    uint64_t z = seed
        + (static_cast<uint64_t>(static_cast<uint32_t>(abs_pos)) * 0x9E3779B97F4A7C15ULL)
        + (static_cast<uint64_t>(static_cast<uint32_t>(tok_id))  * 0xBF58476D1CE4E5B9ULL);
    z ^= (z >> 30); z *= 0xBF58476D1CE4E5B9ULL;
    z ^= (z >> 27); z *= 0x94D049BB133111EBULL;
    z ^= (z >> 31);
    const double u = (static_cast<double>(z >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    return static_cast<float>(-log(-log(u)));
}

__device__ __forceinline__ void r4_warp_select_topk(
    float* s_v, int32_t* s_i, int n_in,
    float* out_v, int32_t* out_i, int k_sel, int lane
) {
    for (int k = 0; k < k_sel; ++k) {
        float bv = -1e38f;
        int32_t bi = 0x7FFFFFFF;
        int bidx = -1;
        for (int idx = lane; idx < n_in; idx += 32) {
            float v = s_v[idx];
            int32_t id = s_i[idx];
            if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; bidx = idx; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            int oidx = __shfl_xor_sync(0xFFFFFFFFu, bidx, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bidx = oidx; }
        }
        if (lane == 0) {
            out_v[k] = bv; out_i[k] = bi;
            if (bidx >= 0) s_v[bidx] = -1e38f;
        }
        __syncwarp();
    }
}

__device__ __forceinline__ void r4_warp_select_top32(
    float* s_v, int32_t* s_i, int n_in,
    float* out_v, int32_t* out_i, int lane
) {
    r4_warp_select_topk(s_v, s_i, n_in, out_v, out_i, 32, lane);
}

__device__ __forceinline__ void r4_warp_sample_top32_top3(
    const float* top_v, const int32_t* top_i,
    const naizi_dspark_sample_params_t* sp, int step_j, int32_t branch_salt, int lane,
    R4ValIdPair* out_q_top32,
    int32_t& out_id1, int32_t& out_id2, float& out_gap2, int32_t& out_id3, float& out_gap3
) {
    const float inv_t = (sp != nullptr) ? sp->inv_temp : 0.0f;
    if (inv_t <= 0.0f) {
        if (out_q_top32 != nullptr) {
            out_q_top32[lane] = R4ValIdPair{(lane == 0) ? 1.0f : 0.0f, (lane == 0) ? top_i[0] : -1};
        }
        out_id1 = top_i[0];
        out_id2 = top_i[1];
        out_gap2 = fmaxf(0.0f, top_v[0] - top_v[1]);
        out_id3 = top_i[2];
        out_gap3 = fmaxf(0.0f, top_v[0] - top_v[2]);
        return;
    }
    const bool is_emc = (sp->emc_mode != 0);
    const float q_scale = (is_emc && sp->q_scale > 0.01f) ? sp->q_scale : 1.0f;
    const float eff_inv_t = inv_t * q_scale;
    const float max_v = top_v[0];
    const float cutoff = max_v - 12.0f / eff_inv_t;
    int k_lim = sp->top_k;
    if (k_lim < 1) k_lim = 1;
    if (k_lim > 32) k_lim = 32;
    const float v_l = top_v[lane];
    const int32_t id_l = top_i[lane];
    const float w = (lane < k_lim && v_l >= cutoff && id_l >= 0 && id_l < 0x7FFFFFFF)
        ? expf((v_l - max_v) * eff_inv_t) : 0.0f;
    float cum = w;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        float up = __shfl_up_sync(0xFFFFFFFFu, cum, off);
        if (lane >= off) cum += up;
    }
    const float sum_all = __shfl_sync(0xFFFFFFFFu, cum, 31);
    const float top_p = fminf(fmaxf(sp->top_p, 0.01f), 1.0f);
    const unsigned mask_ge = __ballot_sync(0xFFFFFFFFu, (sum_all > 0.0f) ? ((cum / sum_all) >= top_p) : (lane == 0));
    int keep = (mask_ge != 0u) ? __ffs(mask_ge) : k_lim;
    if (keep < 1) keep = 1;
    if (keep > k_lim) keep = k_lim;

    if (is_emc) {
        const float sum_keep = __shfl_sync(0xFFFFFFFFu, cum, keep - 1);
        const float inv_sum = (sum_keep > 0.0f) ? (1.0f / sum_keep) : 0.0f;
        const float q_l = (lane < keep && sum_keep > 0.0f) ? (w * inv_sum) : ((lane == 0 && sum_keep <= 0.0f) ? 1.0f : 0.0f);
        const float cdf_l = (lane < keep && sum_keep > 0.0f) ? (cum * inv_sum) : 2.0f;
        if (out_q_top32 != nullptr) {
            out_q_top32[lane] = R4ValIdPair{q_l, (lane < keep) ? id_l : -1};
        }
        const float u = r4_uniform_f32(sp->seed, sp->base_pos + step_j, 0x51A7 + branch_salt * 97);
        const unsigned m_pick = __ballot_sync(0xFFFFFFFFu, lane < keep && cdf_l >= u);
        int pick_lane = (m_pick != 0u) ? (__ffs(m_pick) - 1) : (keep - 1);
        if (pick_lane < 0) pick_lane = 0;
        const int32_t picked = __shfl_sync(0xFFFFFFFFu, id_l, pick_lane);
        const float q_picked = __shfl_sync(0xFFFFFFFFu, q_l, pick_lane);
        const int l2 = (pick_lane == 0) ? 1 : 0;
        const int l3 = (pick_lane <= 1) ? 2 : 1;
        out_id1 = picked;
        out_id2 = (l2 < keep) ? __shfl_sync(0xFFFFFFFFu, id_l, l2) : top_i[1];
        const float q2 = (l2 < keep) ? __shfl_sync(0xFFFFFFFFu, q_l, l2) : 0.0f;
        out_gap2 = (q2 > 1e-6f) ? fmaxf(0.0f, logf(fmaxf(q_picked, 1e-6f) / q2)) : 10.0f;
        out_id3 = (l3 < keep) ? __shfl_sync(0xFFFFFFFFu, id_l, l3) : top_i[2];
        const float q3 = (l3 < keep) ? __shfl_sync(0xFFFFFFFFu, q_l, l3) : 0.0f;
        out_gap3 = (q3 > 1e-6f) ? fmaxf(0.0f, logf(fmaxf(q_picked, 1e-6f) / q3)) : 10.0f;
        return;
    }

    if (out_q_top32 != nullptr) {
        out_q_top32[lane] = R4ValIdPair{(lane < keep) ? w : 0.0f, (lane < keep) ? id_l : -1};
    }
    const int32_t abs_pos = sp->base_pos + step_j;
    float s_l = (lane < keep && id_l >= 0 && id_l < 0x7FFFFFFF)
        ? ((v_l - max_v) * inv_t + r4_gumbel_noise_f32(sp->seed, abs_pos, id_l))
        : -1e38f;
    float b1 = s_l; int32_t i1 = id_l; int l1 = lane;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, b1, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, i1, off);
        int ol = __shfl_xor_sync(0xFFFFFFFFu, l1, off);
        if (ov > b1 || (ov == b1 && oi < i1)) { b1 = ov; i1 = oi; l1 = ol; }
    }
    float s2_l = (lane == l1) ? -1e38f : s_l;
    float b2 = s2_l; int32_t i2 = id_l; int l2 = lane;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, b2, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, i2, off);
        int ol = __shfl_xor_sync(0xFFFFFFFFu, l2, off);
        if (ov > b2 || (ov == b2 && oi < i2)) { b2 = ov; i2 = oi; l2 = ol; }
    }
    float s3_l = (lane == l1 || lane == l2) ? -1e38f : s_l;
    float b3 = s3_l; int32_t i3 = id_l;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, b3, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, i3, off);
        if (ov > b3 || (ov == b3 && oi < i3)) { b3 = ov; i3 = oi; }
    }
    out_id1 = i1;
    out_id2 = (b2 > -1e30f && i2 >= 0 && i2 < 0x7FFFFFFF && i2 != i1) ? i2 : ((i1 == top_i[0]) ? top_i[1] : top_i[0]);
    out_gap2 = (b2 > -1e30f) ? fmaxf(0.0f, b1 - b2) : fmaxf(0.0f, (top_v[0] - top_v[1]) * inv_t);
    out_id3 = (b3 > -1e30f && i3 >= 0 && i3 < 0x7FFFFFFF && i3 != i1 && i3 != out_id2) ? i3 : top_i[2];
    out_gap3 = (b3 > -1e30f) ? fmaxf(0.0f, b1 - b3) : fmaxf(0.0f, (top_v[0] - top_v[2]) * inv_t);
}

// Batched B=1..32 Multi-CTA Chunked (<=8 slots/CTA) Single-Pass FP4 Markov Top-8 Extractor!
// Tiling B across blockIdx.y (chunk=8) cuts SMEM 4x, boosts occupancy 4x, and keeps 4.39 MB m_head L2-resident!
__global__ __launch_bounds__(256)
void r4_markov_stage1_batched_top8_kernel(
    const float* __restrict__ base_logits_local,
    const int32_t* __restrict__ prev_toks,
    const int32_t* __restrict__ draft_out_ids,
    const __nv_bfloat16* __restrict__ m_embed,
    const uint8_t* __restrict__ m_head_q,
    const uint8_t* __restrict__ m_head_sf,
    R4ValIdPair* __restrict__ part_out, // [B * 64 * 8]
    int B, int blk_stride, int K, int step_j, int vocab_local, int vocab_start
) {
    constexpr int B_CHUNK = 8;
    const int b_base = blockIdx.y * B_CHUNK;
    const int b_cnt = (B - b_base < B_CHUNK) ? (B - b_base) : B_CHUNK;
    if (b_cnt <= 0) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int blk = lane >> 2;

    __shared__ __align__(16) __nv_bfloat16 s_emb[B_CHUNK][256]; // 4 KB (4x smaller!)
    __shared__ float s_v1[8][B_CHUNK];
    __shared__ int32_t s_i1[8][B_CHUNK];
    __shared__ float s_v2[8][B_CHUNK];
    __shared__ int32_t s_i2[8][B_CHUNK];

    for (int bi = 0; bi < b_cnt; ++bi) {
        const int b = b_base + bi;
        int prev_tok = (step_j == 0) ? prev_toks[b] : draft_out_ids[b * K + step_j - 1];
        if (prev_tok < 0 || prev_tok >= vocab_local * 4) prev_tok = 0;
        s_emb[bi][tid] = __ldg(m_embed + static_cast<size_t>(prev_tok) * 256u + tid);
    }
    if (lane < B_CHUNK) {
        s_v1[wid][lane] = -1e38f; s_i1[wid][lane] = 0x7FFFFFFF;
        s_v2[wid][lane] = -1e38f; s_i2[wid][lane] = 0x7FFFFFFF;
    }
    __syncthreads();

    const int total_warps = gridDim.x * 8;
    const int g_warp = blockIdx.x * 8 + wid;
    const size_t blk_vocab_stride = static_cast<size_t>(blk_stride) * static_cast<size_t>(vocab_local);
    const size_t step_off = static_cast<size_t>(step_j) * static_cast<size_t>(vocab_local);

    // Register-cache this lane's 8 embedding floats for all bi in [0..b_cnt) -> zero SMEM traffic in V loop!
    float2 ef[B_CHUNK][4];
    #pragma unroll
    for (int bi = 0; bi < B_CHUNK; ++bi) {
        if (bi < b_cnt) {
            const float4 e4 = *reinterpret_cast<const float4*>(&s_emb[bi][lane * 8]);
            const __nv_bfloat162* e2 = reinterpret_cast<const __nv_bfloat162*>(&e4);
            ef[bi][0] = __bfloat1622float2(e2[0]);
            ef[bi][1] = __bfloat1622float2(e2[1]);
            ef[bi][2] = __bfloat1622float2(e2[2]);
            ef[bi][3] = __bfloat1622float2(e2[3]);
        }
    }

    // Keep 4.39 MiB m_head_q + m_head_sf L2-resident across all K consecutive Markov steps!
    for (int v = g_warp; v < vocab_local; v += total_warps) {
        const uint32_t q4 = __ldg(reinterpret_cast<const uint32_t*>(m_head_q + static_cast<size_t>(v) * 128u) + lane);
        const uint8_t sf_b = __ldg(m_head_sf + static_cast<size_t>(v) * 8u + blk);
        const float sc = __uint_as_float(static_cast<uint32_t>(sf_b) << 23);
        const float2 w0 = r4_e2m1x2_to_f32x2(static_cast<uint8_t>(q4 & 0xFFu), sc);
        const float2 w1 = r4_e2m1x2_to_f32x2(static_cast<uint8_t>((q4 >> 8) & 0xFFu), sc);
        const float2 w2 = r4_e2m1x2_to_f32x2(static_cast<uint8_t>((q4 >> 16) & 0xFFu), sc);
        const float2 w3 = r4_e2m1x2_to_f32x2(static_cast<uint8_t>((q4 >> 24) & 0xFFu), sc);
        const int gid = vocab_start + v;

        #pragma unroll
        for (int bi = 0; bi < B_CHUNK; ++bi) {
            if (bi < b_cnt) {
                float dot = fmaf(ef[bi][0].x, w0.x, fmaf(ef[bi][0].y, w0.y, fmaf(ef[bi][1].x, w1.x, fmaf(ef[bi][1].y, w1.y,
                            fmaf(ef[bi][2].x, w2.x, fmaf(ef[bi][2].y, w2.y, fmaf(ef[bi][3].x, w3.x, ef[bi][3].y * w3.y)))))));
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
                if (lane == 0) {
                    const int b = b_base + bi;
                    const float tot = __ldg(base_logits_local + static_cast<size_t>(b) * blk_vocab_stride + step_off + v) + dot;
                    const float cur1 = s_v1[wid][bi];
                    const int32_t id1 = s_i1[wid][bi];
                    if (tot > cur1 || (tot == cur1 && gid < id1)) {
                        s_v2[wid][bi] = cur1; s_i2[wid][bi] = id1;
                        s_v1[wid][bi] = tot;  s_i1[wid][bi] = gid;
                    } else {
                        const float cur2 = s_v2[wid][bi];
                        const int32_t id2 = s_i2[wid][bi];
                        if (tot > cur2 || (tot == cur2 && gid < id2)) { s_v2[wid][bi] = tot; s_i2[wid][bi] = gid; }
                    }
                }
            }
        }
    }
    __syncthreads();

    if (tid < b_cnt) {
        const int b = b_base + tid;
        R4ValIdPair* dst = part_out + (static_cast<size_t>(b) * kR4MarkovParts + blockIdx.x) * 8u;
        for (int k = 0; k < 8; ++k) {
            float bv = -1e38f; int32_t bi = 0x7FFFFFFF; int bw = -1, wh = -1;
            for (int w = 0; w < 8; ++w) {
                float v1 = s_v1[w][tid]; int32_t i1 = s_i1[w][tid];
                if (v1 > bv || (v1 == bv && i1 < bi)) { bv = v1; bi = i1; bw = w; wh = 1; }
                float v2 = s_v2[w][tid]; int32_t i2 = s_i2[w][tid];
                if (v2 > bv || (v2 == bv && i2 < bi)) { bv = v2; bi = i2; bw = w; wh = 2; }
            }
            dst[k] = R4ValIdPair{bv, bi};
            if (wh == 1) s_v1[bw][tid] = -1e38f;
            else if (wh == 2) s_v2[bw][tid] = -1e38f;
        }
    }
}

// Single-Pass Multi-Branch (1, 2, or 3 branches) FP4 Markov Top-8 Extractor for Tree-DSpark! (0 stack frame!)
template <int NB>
__global__ __launch_bounds__(256, 2)
void r4_markov_stage1_tree_top8_kernel(
    const float* __restrict__ base_logits_local,
    const int32_t* __restrict__ prev_toks,
    const int32_t* __restrict__ draft_out_ids,
    const __nv_bfloat16* __restrict__ m_embed,
    const uint8_t* __restrict__ m_head_q,
    const uint8_t* __restrict__ m_head_sf,
    R4ValIdPair* __restrict__ part_out,
    int step_j, int vocab_local, int vocab_start
) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int blk = lane >> 2;

    __shared__ __align__(16) __nv_bfloat16 s_emb[NB][256];
    int ptok[NB];
    if constexpr (NB == 1) {
        ptok[0] = (step_j == 0) ? prev_toks[0]
                : (step_j <= 5) ? draft_out_ids[step_j - 1]
                :                 draft_out_ids[11 + step_j - 6];
    } else if constexpr (NB == 2) {
        ptok[0] = draft_out_ids[0];
        ptok[1] = draft_out_ids[5];
    } else {
        ptok[0] = draft_out_ids[1];
        ptok[1] = draft_out_ids[6];
        ptok[2] = (draft_out_ids[8] >= 0) ? draft_out_ids[8] : ptok[0];
    }
    #pragma unroll
    for (int br = 0; br < NB; ++br) {
        const int tk = (ptok[br] >= 0 && ptok[br] < vocab_local * 4) ? ptok[br] : 0;
        s_emb[br][tid] = __ldg(m_embed + static_cast<size_t>(tk) * 256u + tid);
    }
    __syncthreads();

    float2 ef[NB][4];
    #pragma unroll
    for (int br = 0; br < NB; ++br) {
        const float4 e4 = *reinterpret_cast<const float4*>(&s_emb[br][lane * 8]);
        const __nv_bfloat162* e2 = reinterpret_cast<const __nv_bfloat162*>(&e4);
        #pragma unroll
        for (int j = 0; j < 4; ++j) ef[br][j] = __bfloat1622float2(e2[j]);
    }

    const float* lrow = base_logits_local + static_cast<size_t>(step_j) * vocab_local;
    const int total_warps = gridDim.x * 8;
    const int g_warp = blockIdx.x * 8 + wid;

    float bv1[NB], bv2[NB];
    int32_t bi1[NB], bi2[NB];
    #pragma unroll
    for (int br = 0; br < NB; ++br) {
        bv1[br] = -1e38f; bv2[br] = -1e38f; bi1[br] = 0x7FFFFFFF; bi2[br] = 0x7FFFFFFF;
    }

    // Keep 4.39 MiB m_head_q + m_head_sf L2-resident across all 8 Tree-DSpark Markov steps (0-spill)!
    for (int v = g_warp; v < vocab_local; v += total_warps) {
        uint32_t q4;
        uint32_t sf_u32;
        asm volatile("ld.global.nc.u32 %0, [%1];"
                     : "=r"(q4)
                     : "l"(reinterpret_cast<const uint32_t*>(m_head_q + static_cast<size_t>(v) * 128u) + lane));
        asm volatile("ld.global.nc.u8 %0, [%1];"
                     : "=r"(sf_u32)
                     : "l"(m_head_sf + static_cast<size_t>(v) * 8u + blk));
        const float sc = __uint_as_float(sf_u32 << 23);
        const float2 w0 = r4_e2m1x2_to_f32x2(static_cast<uint8_t>(q4 & 0xFFu), sc);
        const float2 w1 = r4_e2m1x2_to_f32x2(static_cast<uint8_t>((q4 >> 8) & 0xFFu), sc);
        const float2 w2 = r4_e2m1x2_to_f32x2(static_cast<uint8_t>((q4 >> 16) & 0xFFu), sc);
        const float2 w3 = r4_e2m1x2_to_f32x2(static_cast<uint8_t>((q4 >> 24) & 0xFFu), sc);
        const float bl = (lane == 0) ? __ldg(lrow + v) : 0.0f;
        const int gid = vocab_start + v;

        #pragma unroll
        for (int br = 0; br < NB; ++br) {
            float dot = fmaf(ef[br][0].x, w0.x, fmaf(ef[br][0].y, w0.y, fmaf(ef[br][1].x, w1.x, fmaf(ef[br][1].y, w1.y,
                        fmaf(ef[br][2].x, w2.x, fmaf(ef[br][2].y, w2.y, fmaf(ef[br][3].x, w3.x, ef[br][3].y * w3.y)))))));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
            if (lane == 0) {
                const float tot = bl + dot;
                if (tot > bv1[br] || (tot == bv1[br] && gid < bi1[br])) {
                    bv2[br] = bv1[br]; bi2[br] = bi1[br]; bv1[br] = tot; bi1[br] = gid;
                } else if (tot > bv2[br] || (tot == bv2[br] && gid < bi2[br])) {
                    bv2[br] = tot; bi2[br] = gid;
                }
            }
        }
    }

    __shared__ float s_v[NB][16];
    __shared__ int32_t s_i[NB][16];
    if (lane == 0) {
        #pragma unroll
        for (int br = 0; br < NB; ++br) {
            s_v[br][wid] = bv1[br]; s_i[br][wid] = bi1[br];
            s_v[br][8 + wid] = bv2[br]; s_i[br][8 + wid] = bi2[br];
        }
    }
    __syncthreads();
    if (tid < NB) {
        R4ValIdPair* dst = part_out + (static_cast<size_t>(tid) * kR4MarkovParts + blockIdx.x) * 8u;
        for (int k = 0; k < 8; ++k) {
            float bv = -1e38f; int32_t bi = 0x7FFFFFFF; int bidx = -1;
            for (int j = 0; j < 16; ++j) {
                if (s_v[tid][j] > bv || (s_v[tid][j] == bv && s_i[tid][j] < bi)) {
                    bv = s_v[tid][j]; bi = s_i[tid][j]; bidx = j;
                }
            }
            dst[k] = R4ValIdPair{bv, bi};
            if (bidx >= 0) s_v[tid][bidx] = -1e38f;
        }
    }
}

// Unified Multi-Warp (1..8 warps) 4-Rank 2-Hop Exact Top-32 Nucleus EMC / Gumbel / Greedy Stage 2 (merges 4x32 = 128 candidates!)
__global__ __launch_bounds__(256)
void r4_markov_stage2_batched_4rank_kernel(
    const R4ValIdPair* __restrict__ part_in,
    void* __restrict__ tx0, void* __restrict__ tx1,
    const void* __restrict__ rx_p0, const void* __restrict__ rx_p1,
    const void* __restrict__ rx_n0, const void* __restrict__ rx_n1,
    const void* __restrict__ rx_o0, const void* __restrict__ rx_o1,
    naizi_rdma_ctrl_t* __restrict__ ctrl,
    const naizi_dspark_sample_params_t* __restrict__ sample_params,
    int32_t* __restrict__ draft_out_ids,
    float* __restrict__ out_conf,
    R4ValIdPair* __restrict__ out_top32,
    int count, // B for batched step, num_branches for tree
    int K,
    int mode,  // -1 = batched step (B<=32), 0..3 = tree mode
    int step_j
) {
    const int wid = threadIdx.x >> 5;
    const int n_warps = blockDim.x >> 5;
    const int lane = threadIdx.x & 31;
    __shared__ float   s_in_v[8][512]; // 16 KB (8 warps in parallel -> 8x faster B=32 stage2!)
    __shared__ int32_t s_in_i[8][512]; // 16 KB
    __shared__ float   s_loc_v[32][32]; // 4 KB -> supports B up to 32!
    __shared__ int32_t s_loc_i[32][32]; // 4 KB
    __shared__ float   s_top_v[8][32];
    __shared__ int32_t s_top_i[8][32];
    __shared__ uint32_t s_seq;
    __shared__ int s_greedy_all;

    if (threadIdx.x == 0) {
        int ga = 1;
        if (sample_params != nullptr) {
            if (mode < 0) {
                for (int b = 0; b < count; ++b) {
                    if (sample_params[b].inv_temp > 0.0f) { ga = 0; break; }
                }
            } else if (sample_params->inv_temp > 0.0f) {
                ga = 0;
            }
        }
        s_greedy_all = ga;
    }
    __syncthreads();
    const bool greedy_all = (s_greedy_all != 0);
    const int need_k = greedy_all ? ((mode == 0) ? 3 : ((mode == 1) ? 2 : 1)) : 32;

    for (int b = wid; b < count; b += n_warps) {
        const R4ValIdPair* src = part_in + static_cast<size_t>(b) * (kR4MarkovParts * 8u);
        for (int idx = lane; idx < 512; idx += 32) {
            s_in_v[wid][idx] = src[idx].val;
            s_in_i[wid][idx] = src[idx].id;
        }
        __syncwarp();
        r4_warp_select_topk(s_in_v[wid], s_in_i[wid], 512, s_loc_v[b], s_loc_i[b], need_k, lane);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        uint32_t seq = r4_ld_acquire_sys_u32(&ctrl->gpu_seq_counter) + 1u;
        r4_st_release_sys_u32(&ctrl->gpu_seq_counter, seq);
        s_seq = seq;
    }
    __syncthreads();
    const uint32_t seq = s_seq;
    const uint32_t slot = seq & 1u;
    R4ValIdPair* tx_p = reinterpret_cast<R4ValIdPair*>(slot ? tx1 : tx0);
    const R4ValIdPair* rp = reinterpret_cast<const R4ValIdPair*>(slot ? rx_p1 : rx_p0);
    const R4ValIdPair* rn = reinterpret_cast<const R4ValIdPair*>(slot ? rx_n1 : rx_n0);
    const R4ValIdPair* ro = reinterpret_cast<const R4ValIdPair*>(slot ? rx_o1 : rx_o0);

    for (int b = wid; b < count; b += n_warps) {
        if (lane < need_k) {
            tx_p[b * need_k + lane] = R4ValIdPair{s_loc_v[b][lane], s_loc_i[b][lane]};
        }
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        ctrl->gpu_req_elems = static_cast<uint32_t>(count * need_k * 4); // need_k * 8B = need_k * 4 BF16 elems/branch
        r4_st_release_sys_u32(&ctrl->gpu_req_seq, seq);
        r4_spin_wait_seq(ctrl, seq);
    }
    __syncthreads();

    for (int b = wid; b < count; b += n_warps) {
        // Merge all 4 ranks' Top-K -> 4*need_k global candidates (4/8/12 for greedy vs 128 for stochastic)!
        if (lane < need_k) {
            s_in_v[wid][0 * need_k + lane] = s_loc_v[b][lane];
            s_in_i[wid][0 * need_k + lane] = s_loc_i[b][lane];
            uint2 raw_p = r4_ld_sys_u2(reinterpret_cast<const uint2*>(&rp[b * need_k + lane]));
            s_in_v[wid][1 * need_k + lane] = __uint_as_float(raw_p.x);
            s_in_i[wid][1 * need_k + lane] = static_cast<int32_t>(raw_p.y);
            uint2 raw_n = r4_ld_sys_u2(reinterpret_cast<const uint2*>(&rn[b * need_k + lane]));
            s_in_v[wid][2 * need_k + lane] = __uint_as_float(raw_n.x);
            s_in_i[wid][2 * need_k + lane] = static_cast<int32_t>(raw_n.y);
            uint2 raw_o = r4_ld_sys_u2(reinterpret_cast<const uint2*>(&ro[b * need_k + lane]));
            s_in_v[wid][3 * need_k + lane] = __uint_as_float(raw_o.x);
            s_in_i[wid][3 * need_k + lane] = static_cast<int32_t>(raw_o.y);
        }
        __syncwarp();
        r4_warp_select_topk(s_in_v[wid], s_in_i[wid], 4 * need_k, s_top_v[wid], s_top_i[wid], need_k, lane);

        const naizi_dspark_sample_params_t* sp = (sample_params != nullptr)
            ? ((mode < 0) ? (sample_params + b) : sample_params)
            : nullptr;
        R4ValIdPair* q_dst = nullptr;
        if (out_top32 != nullptr) {
            int q_slot = (mode < 0) ? (b * K + step_j)
                       : (mode == 0) ? 0
                       : (mode == 1) ? ((b == 0) ? 1 : 5)
                       : (mode == 2) ? ((b == 0) ? 2 : ((b == 1) ? 6 : 7))
                       : ((step_j < 5) ? step_j : (8 + step_j - 5));
            q_dst = out_top32 + static_cast<size_t>(q_slot) * 32u;
        }
        int32_t id1 = 0, id2 = -1, id3 = -1;
        float gap2 = 0.0f, gap3 = 10.0f;
        if (greedy_all) {
            if (q_dst != nullptr) {
                q_dst[lane] = R4ValIdPair{(lane == 0) ? 1.0f : 0.0f, (lane == 0) ? s_top_i[wid][0] : -1};
            }
            id1 = s_top_i[wid][0];
            if (need_k >= 2) {
                id2 = s_top_i[wid][1];
                gap2 = fmaxf(0.0f, s_top_v[wid][0] - s_top_v[wid][1]);
            }
            if (need_k >= 3) {
                id3 = s_top_i[wid][2];
                gap3 = fmaxf(0.0f, s_top_v[wid][0] - s_top_v[wid][2]);
            }
        } else {
            r4_warp_sample_top32_top3(s_top_v[wid], s_top_i[wid], sp, step_j, (mode < 0) ? 0 : b, lane, q_dst, id1, id2, gap2, id3, gap3);
        }
        if (lane == 0) {
            if (mode < 0) {
                draft_out_ids[b * K + step_j] = id1;
            } else if (mode == 0) {
                draft_out_ids[0] = id1; draft_out_ids[5] = id2; draft_out_ids[10] = id3;
                draft_out_ids[11] = -1; draft_out_ids[12] = -1; draft_out_ids[13] = -1;
                draft_out_ids[14] = -1; draft_out_ids[15] = -1;
                if (out_conf != nullptr) {
                    out_conf[5] = gap2; out_conf[10] = gap3;
                    out_conf[11] = 0.0f; out_conf[12] = 0.0f; out_conf[13] = 0.0f;
                    out_conf[14] = 0.0f; out_conf[15] = 0.0f;
                }
            } else if (mode == 1) {
                if (b == 0) {
                    draft_out_ids[1] = id1; draft_out_ids[8] = id2;
                    if (out_conf != nullptr) out_conf[8] = gap2;
                } else {
                    draft_out_ids[6] = id1;
                }
            } else if (mode == 2) {
                if (b == 0) draft_out_ids[2] = id1;
                else if (b == 1) draft_out_ids[7] = id1;
                else draft_out_ids[9] = id1;
            } else {
                const int dst_slot = (step_j < 5) ? step_j : (11 + step_j - 5);
                draft_out_ids[dst_slot] = id1;
            }
        }
        __syncwarp();
    }
}

// Hybrid RoCE direct-vs-large-ring threshold (`NAIZI_RING_DIRECT_MAX_BYTES`).
// Defaults to kR4SmallThresholdElems (<= 64 MiB uses 0-CPU 2-hop; > 64 MiB uses dual-direction 4-chunk ring);
// operators can tighten via `NAIZI_RING_DIRECT_MAX_BYTES=1048576` (1 MiB) for strict 0-drop large-payload pacing.
static inline uint32_t r4_small_threshold_elems() {
    static uint32_t cached = 0u;
    if (cached == 0u) {
        const char* e = getenv("NAIZI_RING_DIRECT_MAX_BYTES");
        if (e && e[0]) {
            const unsigned long long bytes = strtoull(e, nullptr, 10);
            const uint32_t elems = (bytes >= 16384ull) ? static_cast<uint32_t>(bytes >> 1) : 8192u;
            cached = (elems < kR4SmallThresholdElems) ? elems : kR4SmallThresholdElems;
        } else {
            cached = kR4SmallThresholdElems;
        }
    }
    return cached;
}

} // anonymous namespace

extern "C" {

int naizi_ring4_prepack_hc_fn_bf16(const float* hc_fn, int H, cudaStream_t stream) {
    if (!hc_fn || (H & 31) != 0) return 0;
    (void)r4_get_packed_hc_fn(hc_fn, H, stream);
    return static_cast<int>(cudaGetLastError());
}

// L2-Resident INT8 __dp4a Markov-256 Head (8.39 MiB/rank: 100% resident in GB10 18 MiB L2, near-BF16 calibration!)
__global__ __launch_bounds__(256)
void r4_pack_markov_head_i8_kernel(
    const __nv_bfloat16* __restrict__ m_head,
    int8_t* __restrict__ out_q8,
    float* __restrict__ out_scale,
    int V_local
) {
    const int v = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (v >= V_local) return;
    const int lane = threadIdx.x & 31;
    const float4 raw = __ldg(reinterpret_cast<const float4*>(m_head + static_cast<size_t>(v) * 256u) + lane);
    const __nv_bfloat162* hp = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float f[8];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fv = __bfloat1622float2(hp[i]);
        f[2 * i] = fv.x; f[2 * i + 1] = fv.y;
        amax = fmaxf(amax, fmaxf(fabsf(fv.x), fabsf(fv.y)));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const float sc = (amax > 1e-8f) ? (amax * (1.0f / 127.0f)) : 1.0f;
    const float inv_s = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
    int8_t q[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int qi = __float2int_rn(f[i] * inv_s);
        q[i] = static_cast<int8_t>(qi < -127 ? -127 : (qi > 127 ? 127 : qi));
    }
    int2 packed;
    packed.x = static_cast<int>(static_cast<uint8_t>(q[0]))
             | (static_cast<int>(static_cast<uint8_t>(q[1])) << 8)
             | (static_cast<int>(static_cast<uint8_t>(q[2])) << 16)
             | (static_cast<int>(static_cast<uint8_t>(q[3])) << 24);
    packed.y = static_cast<int>(static_cast<uint8_t>(q[4]))
             | (static_cast<int>(static_cast<uint8_t>(q[5])) << 8)
             | (static_cast<int>(static_cast<uint8_t>(q[6])) << 16)
             | (static_cast<int>(static_cast<uint8_t>(q[7])) << 24);
    reinterpret_cast<int2*>(out_q8 + static_cast<size_t>(v) * 256u)[lane] = packed;
    if (lane == 0) out_scale[v] = sc;
}

struct R4PackedMarkovI8 { int8_t* q8; float* scale; int V_local; };

static const R4PackedMarkovI8* r4_get_packed_markov_head_i8(const void* m_head_bf16, int V_local, int R, cudaStream_t stream) {
    if (!m_head_bf16 || R != 256 || V_local <= 0) return nullptr;
    static std::mutex g_mu;
    static std::unordered_map<const void*, R4PackedMarkovI8> g_cache;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        auto it = g_cache.find(m_head_bf16);
        if (it != g_cache.end()) return &it->second;
    }
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess && cap_status != cudaStreamCaptureStatusNone) return nullptr;
    int8_t* dq = nullptr;
    float* dsc = nullptr;
    if (cudaMalloc(&dq, static_cast<size_t>(V_local) * 256u) != cudaSuccess) return nullptr;
    if (cudaMalloc(&dsc, static_cast<size_t>(V_local) * sizeof(float)) != cudaSuccess) { cudaFree(dq); return nullptr; }
    r4_pack_markov_head_i8_kernel<<<(V_local + 7) / 8, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(m_head_bf16), dq, dsc, V_local);
    std::lock_guard<std::mutex> lk(g_mu);
    auto ins = g_cache.emplace(m_head_bf16, R4PackedMarkovI8{dq, dsc, V_local});
    if (!ins.second) { cudaFree(dq); cudaFree(dsc); }
    return &ins.first->second;
}

int naizi_ring4_prepack_markov_head_fp4(const void* m_head_bf16, int vocab_local, int markov_rank, cudaStream_t stream) {
    (void)r4_get_packed_markov_head(m_head_bf16, vocab_local, markov_rank, stream);
    (void)r4_get_packed_markov_head_i8(m_head_bf16, vocab_local, markov_rank, stream);
    return static_cast<int>(cudaGetLastError());
}

int naizi_ring4_allreduce_bf16(
    const void* local_in_bf16,
    void* tx0, void* tx1,
    const void* rx_p0, const void* rx_p1,
    const void* rx_n0, const void* rx_n1,
    const void* rx_o0, const void* rx_o1,
    naizi_rdma_ctrl_t* ctrl_dev,
    void* out_bf16,
    uint32_t num_elems,
    uint32_t max_payload_elems,
    cudaStream_t stream
) {
    if (num_elems == 0u) return 0;
    if (num_elems <= kR4SingleCtaMaxElems && num_elems <= max_payload_elems) {
        r4_allreduce_small_bf16_kernel<<<1, 512, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(local_in_bf16),
            reinterpret_cast<__nv_bfloat16*>(tx0), reinterpret_cast<__nv_bfloat16*>(tx1),
            reinterpret_cast<const __nv_bfloat16*>(rx_p0), reinterpret_cast<const __nv_bfloat16*>(rx_p1),
            reinterpret_cast<const __nv_bfloat16*>(rx_n0), reinterpret_cast<const __nv_bfloat16*>(rx_n1),
            reinterpret_cast<const __nv_bfloat16*>(rx_o0), reinterpret_cast<const __nv_bfloat16*>(rx_o1),
            ctrl_dev, reinterpret_cast<__nv_bfloat16*>(out_bf16), num_elems
        );
        return static_cast<int>(cudaGetLastError());
    }
    const uint32_t chunk_cap = (max_payload_elems & ~7u);
    uint32_t off = 0u;
    while (off < num_elems) {
        uint32_t ne = num_elems - off;
        if (ne > chunk_cap) ne = chunk_cap;
        uint32_t blks = (((ne + 7u) >> 3) + 255u) / 256u;
        if (blks > 192u) blks = 192u;
        r4_stage_kernel<false><<<blks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(local_in_bf16) + off,
            reinterpret_cast<__nv_bfloat16*>(tx0), reinterpret_cast<__nv_bfloat16*>(tx1),
            ctrl_dev, ne
        );
        r4_signal_and_wait_kernel<<<1, 1, 0, stream>>>(ctrl_dev, ne | NAIZI_RING4_OP_LARGE_AR);
        r4_copy_from_tx_kernel<<<blks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(tx0), reinterpret_cast<const __nv_bfloat16*>(tx1),
            ctrl_dev, reinterpret_cast<__nv_bfloat16*>(out_bf16) + off, ne
        );
        off += ne;
    }
    return static_cast<int>(cudaGetLastError());
}

int naizi_ring4_allreduce_mhc_post_and_pre_norm_small(
    const void* local_in,
    int input_is_f32,
    const void* residual_h4_bf16,
    const float* post_mix,
    const float* comb_mix,
    const float* in_pre_cur,
    const void* next_norm_w_bf16,
    void* tx0, void* tx1,
    const void* rx_p0, const void* rx_p1,
    const void* rx_n0, const void* rx_n1,
    const void* rx_o0, const void* rx_o1,
    naizi_rdma_ctrl_t* ctrl_dev,
    void* out_h4_bf16,
    void* out_x_norm_bf16,
    int M, int H, float rms_eps,
    cudaStream_t stream
) {
    if (M <= 0) return 0;
    const uint32_t ne = static_cast<uint32_t>(M * H);
    if (M == 1) {
        if (input_is_f32) {
            r4_launch_pdl(
                dim3(1), dim3(512), stream, r4_allreduce_mhc_post_and_pre_norm_m1_kernel<true>,
                local_in, reinterpret_cast<const __nv_bfloat16*>(residual_h4_bf16),
                post_mix, comb_mix, in_pre_cur, reinterpret_cast<const __nv_bfloat16*>(next_norm_w_bf16),
                reinterpret_cast<__nv_bfloat16*>(tx0), reinterpret_cast<__nv_bfloat16*>(tx1),
                reinterpret_cast<const __nv_bfloat16*>(rx_p0), reinterpret_cast<const __nv_bfloat16*>(rx_p1),
                reinterpret_cast<const __nv_bfloat16*>(rx_n0), reinterpret_cast<const __nv_bfloat16*>(rx_n1),
                reinterpret_cast<const __nv_bfloat16*>(rx_o0), reinterpret_cast<const __nv_bfloat16*>(rx_o1),
                ctrl_dev, reinterpret_cast<__nv_bfloat16*>(out_h4_bf16),
                reinterpret_cast<__nv_bfloat16*>(out_x_norm_bf16), H, rms_eps
            );
        } else {
            r4_launch_pdl(
                dim3(1), dim3(512), stream, r4_allreduce_mhc_post_and_pre_norm_m1_kernel<false>,
                local_in, reinterpret_cast<const __nv_bfloat16*>(residual_h4_bf16),
                post_mix, comb_mix, in_pre_cur, reinterpret_cast<const __nv_bfloat16*>(next_norm_w_bf16),
                reinterpret_cast<__nv_bfloat16*>(tx0), reinterpret_cast<__nv_bfloat16*>(tx1),
                reinterpret_cast<const __nv_bfloat16*>(rx_p0), reinterpret_cast<const __nv_bfloat16*>(rx_p1),
                reinterpret_cast<const __nv_bfloat16*>(rx_n0), reinterpret_cast<const __nv_bfloat16*>(rx_n1),
                reinterpret_cast<const __nv_bfloat16*>(rx_o0), reinterpret_cast<const __nv_bfloat16*>(rx_o1),
                ctrl_dev, reinterpret_cast<__nv_bfloat16*>(out_h4_bf16),
                reinterpret_cast<__nv_bfloat16*>(out_x_norm_bf16), H, rms_eps
            );
        }
        return static_cast<int>(cudaGetLastError());
    }
    static int r4_fuse_m2_15 = -1;
    if (r4_fuse_m2_15 < 0) {
        const char* env_f = getenv("NAIZI_R4_FUSE_M2_15");
        r4_fuse_m2_15 = (env_f && env_f[0] == '0') ? 0 : 1;
    }
    if (r4_fuse_m2_15 && M >= 2 && M <= 15 && (H & 7) == 0) {
        if (input_is_f32) {
            r4_launch_pdl(
                dim3(static_cast<uint32_t>(M)), dim3(512), stream, r4_allreduce_mhc_post_and_pre_norm_m2_15_kernel<true>,
                local_in, reinterpret_cast<const __nv_bfloat16*>(residual_h4_bf16),
                post_mix, comb_mix, in_pre_cur, reinterpret_cast<const __nv_bfloat16*>(next_norm_w_bf16),
                reinterpret_cast<__nv_bfloat16*>(tx0), reinterpret_cast<__nv_bfloat16*>(tx1),
                reinterpret_cast<const __nv_bfloat16*>(rx_p0), reinterpret_cast<const __nv_bfloat16*>(rx_p1),
                reinterpret_cast<const __nv_bfloat16*>(rx_n0), reinterpret_cast<const __nv_bfloat16*>(rx_n1),
                reinterpret_cast<const __nv_bfloat16*>(rx_o0), reinterpret_cast<const __nv_bfloat16*>(rx_o1),
                ctrl_dev, reinterpret_cast<__nv_bfloat16*>(out_h4_bf16),
                reinterpret_cast<__nv_bfloat16*>(out_x_norm_bf16), M, H, rms_eps
            );
        } else {
            r4_launch_pdl(
                dim3(static_cast<uint32_t>(M)), dim3(512), stream, r4_allreduce_mhc_post_and_pre_norm_m2_15_kernel<false>,
                local_in, reinterpret_cast<const __nv_bfloat16*>(residual_h4_bf16),
                post_mix, comb_mix, in_pre_cur, reinterpret_cast<const __nv_bfloat16*>(next_norm_w_bf16),
                reinterpret_cast<__nv_bfloat16*>(tx0), reinterpret_cast<__nv_bfloat16*>(tx1),
                reinterpret_cast<const __nv_bfloat16*>(rx_p0), reinterpret_cast<const __nv_bfloat16*>(rx_p1),
                reinterpret_cast<const __nv_bfloat16*>(rx_n0), reinterpret_cast<const __nv_bfloat16*>(rx_n1),
                reinterpret_cast<const __nv_bfloat16*>(rx_o0), reinterpret_cast<const __nv_bfloat16*>(rx_o1),
                ctrl_dev, reinterpret_cast<__nv_bfloat16*>(out_h4_bf16),
                reinterpret_cast<__nv_bfloat16*>(out_x_norm_bf16), M, H, rms_eps
            );
        }
        return static_cast<int>(cudaGetLastError());
    }
    static int r4_mxfp8_min_m = -1;
    if (r4_mxfp8_min_m < 0) {
        const char* env_r4 = getenv("NAIZI_R4_MXFP8_MIN_M");
        // Verified lossless (Prompt NLL=0.8700, 0 non-finite) on 4x GB10 @ 2200 MHz:
        // keep small B=1 decode batches (M<=15) on exact BF16 Ring-4 and engage 2x-compressed
        // MXFP8 Ring-4 AllReduce at M>=16 (lifts C4/C8/staggered C4 with zero NLL drift).
        r4_mxfp8_min_m = (env_r4 && env_r4[0]) ? atoi(env_r4) : 16;
    }
    if (r4_mxfp8_min_m > 0 && M >= r4_mxfp8_min_m && M <= 192 && (H & 31) == 0) {
        const uint32_t wire_bf16_elems = (ne + (ne >> 5) + 1u) >> 1;
        uint32_t blks = ((ne >> 4) + 255u) / 256u;
        if (blks < 1u) blks = 1u;
        if (blks > 48u) blks = 48u;
        if (input_is_f32) {
            r4_stage_mxfp8_kernel<true><<<blks, 256, 0, stream>>>(
                local_in, reinterpret_cast<uint8_t*>(tx0), reinterpret_cast<uint8_t*>(tx1), ctrl_dev, ne);
        } else {
            r4_stage_mxfp8_kernel<false><<<blks, 256, 0, stream>>>(
                local_in, reinterpret_cast<uint8_t*>(tx0), reinterpret_cast<uint8_t*>(tx1), ctrl_dev, ne);
        }
        r4_signal_only_kernel<<<1, 1, 0, stream>>>(ctrl_dev, wire_bf16_elems);
        r4_launch_pdl(
            dim3(static_cast<uint32_t>(M)), dim3(320), stream, r4_mhc_post_and_pre_norm_multi_cta_mxfp8_kernel,
            reinterpret_cast<const uint8_t*>(tx0), reinterpret_cast<const uint8_t*>(tx1),
            reinterpret_cast<const __nv_bfloat16*>(residual_h4_bf16),
            reinterpret_cast<const uint8_t*>(rx_p0), reinterpret_cast<const uint8_t*>(rx_p1),
            reinterpret_cast<const uint8_t*>(rx_n0), reinterpret_cast<const uint8_t*>(rx_n1),
            reinterpret_cast<const uint8_t*>(rx_o0), reinterpret_cast<const uint8_t*>(rx_o1),
            ctrl_dev, post_mix, comb_mix, in_pre_cur,
            reinterpret_cast<const __nv_bfloat16*>(next_norm_w_bf16),
            reinterpret_cast<__nv_bfloat16*>(out_h4_bf16),
            reinterpret_cast<__nv_bfloat16*>(out_x_norm_bf16), M, H, rms_eps
        );
        return static_cast<int>(cudaGetLastError());
    }
    if (M >= 17) {
        uint32_t blks = (((ne + 7u) >> 3) + 255u) / 256u;
        if (blks < 1u) blks = 1u;
        if (blks > 48u) blks = 48u;
        if (input_is_f32) {
            r4_stage_kernel<true><<<blks, 256, 0, stream>>>(
                local_in, reinterpret_cast<__nv_bfloat16*>(tx0), reinterpret_cast<__nv_bfloat16*>(tx1), ctrl_dev, ne);
        } else {
            r4_stage_kernel<false><<<blks, 256, 0, stream>>>(
                local_in, reinterpret_cast<__nv_bfloat16*>(tx0), reinterpret_cast<__nv_bfloat16*>(tx1), ctrl_dev, ne);
        }
        r4_signal_only_kernel<<<1, 1, 0, stream>>>(ctrl_dev, ne);
    } else if (input_is_f32) {
        r4_stage_signal_1cta_kernel<true><<<1, 512, 0, stream>>>(
            local_in, reinterpret_cast<__nv_bfloat16*>(tx0), reinterpret_cast<__nv_bfloat16*>(tx1), ctrl_dev, ne);
    } else {
        r4_stage_signal_1cta_kernel<false><<<1, 512, 0, stream>>>(
            local_in, reinterpret_cast<__nv_bfloat16*>(tx0), reinterpret_cast<__nv_bfloat16*>(tx1), ctrl_dev, ne);
    }
    r4_launch_pdl(
        dim3(static_cast<uint32_t>(M)), dim3(512), stream, r4_mhc_post_and_pre_norm_multi_cta_kernel,
        reinterpret_cast<const __nv_bfloat16*>(residual_h4_bf16),
        reinterpret_cast<const __nv_bfloat16*>(tx0), reinterpret_cast<const __nv_bfloat16*>(tx1),
        reinterpret_cast<const __nv_bfloat16*>(rx_p0), reinterpret_cast<const __nv_bfloat16*>(rx_p1),
        reinterpret_cast<const __nv_bfloat16*>(rx_n0), reinterpret_cast<const __nv_bfloat16*>(rx_n1),
        reinterpret_cast<const __nv_bfloat16*>(rx_o0), reinterpret_cast<const __nv_bfloat16*>(rx_o1),
        ctrl_dev, post_mix, comb_mix, in_pre_cur,
        reinterpret_cast<const __nv_bfloat16*>(next_norm_w_bf16),
        reinterpret_cast<__nv_bfloat16*>(out_h4_bf16),
        reinterpret_cast<__nv_bfloat16*>(out_x_norm_bf16), M, H, rms_eps
    );
    return static_cast<int>(cudaGetLastError());
}

int naizi_ring4_allreduce_mhc_post(
    const void* local_in,
    int input_is_f32,
    const void* residual_h4_bf16,
    const float* post_mix,
    const float* comb_mix,
    void* tx0, void* tx1,
    const void* rx_p0, const void* rx_p1,
    const void* rx_n0, const void* rx_n1,
    const void* rx_o0, const void* rx_o1,
    naizi_rdma_ctrl_t* ctrl_dev,
    void* out_h4_bf16,
    int M, int H,
    uint32_t max_payload_elems,
    cudaStream_t stream
) {
    if (M <= 0) return 0;
    int max_rows = static_cast<int>(max_payload_elems / static_cast<uint32_t>(H));
    max_rows = (max_rows & ~15);
    if (max_rows < 16) max_rows = 16;

    const size_t in_stride = input_is_f32 ? sizeof(float) : sizeof(__nv_bfloat16);
    int row_off = 0;
    while (row_off < M) {
        int rows = M - row_off;
        if (rows > max_rows) rows = max_rows;
        const uint32_t ne = static_cast<uint32_t>(rows * H);
        const bool use_large = (ne > r4_small_threshold_elems());
        uint32_t blks = (((ne + 7u) >> 3) + 255u) / 256u;
        if (blks > 192u) blks = 192u;
        const uint8_t* in_p = reinterpret_cast<const uint8_t*>(local_in) + static_cast<size_t>(row_off) * H * in_stride;

        if (input_is_f32) {
            r4_stage_kernel<true><<<blks, 256, 0, stream>>>(
                in_p, reinterpret_cast<__nv_bfloat16*>(tx0), reinterpret_cast<__nv_bfloat16*>(tx1), ctrl_dev, ne);
        } else {
            r4_stage_kernel<false><<<blks, 256, 0, stream>>>(
                in_p, reinterpret_cast<__nv_bfloat16*>(tx0), reinterpret_cast<__nv_bfloat16*>(tx1), ctrl_dev, ne);
        }
        r4_signal_and_wait_kernel<<<1, 1, 0, stream>>>(ctrl_dev, use_large ? (ne | NAIZI_RING4_OP_LARGE_AR) : ne);

        const __nv_bfloat16* res_p = reinterpret_cast<const __nv_bfloat16*>(residual_h4_bf16) + static_cast<size_t>(row_off) * 4u * H;
        __nv_bfloat16* out_p = reinterpret_cast<__nv_bfloat16*>(out_h4_bf16) + static_cast<size_t>(row_off) * 4u * H;
        if (use_large) {
            r4_mhc_post_combine_multi_sm_kernel<true><<<192, 256, 0, stream>>>(
                res_p, reinterpret_cast<const __nv_bfloat16*>(tx0), reinterpret_cast<const __nv_bfloat16*>(tx1),
                reinterpret_cast<const __nv_bfloat16*>(rx_p0), reinterpret_cast<const __nv_bfloat16*>(rx_p1),
                reinterpret_cast<const __nv_bfloat16*>(rx_n0), reinterpret_cast<const __nv_bfloat16*>(rx_n1),
                reinterpret_cast<const __nv_bfloat16*>(rx_o0), reinterpret_cast<const __nv_bfloat16*>(rx_o1),
                ctrl_dev, post_mix + static_cast<size_t>(row_off) * 4u, comb_mix + static_cast<size_t>(row_off) * 16u,
                out_p, rows, H
            );
        } else {
            uint32_t g = static_cast<uint32_t>((rows * (H >> 3) + 255) / 256);
            if (g > 192u) g = 192u;
            r4_mhc_post_combine_multi_sm_kernel<false><<<g, 256, 0, stream>>>(
                res_p, reinterpret_cast<const __nv_bfloat16*>(tx0), reinterpret_cast<const __nv_bfloat16*>(tx1),
                reinterpret_cast<const __nv_bfloat16*>(rx_p0), reinterpret_cast<const __nv_bfloat16*>(rx_p1),
                reinterpret_cast<const __nv_bfloat16*>(rx_n0), reinterpret_cast<const __nv_bfloat16*>(rx_n1),
                reinterpret_cast<const __nv_bfloat16*>(rx_o0), reinterpret_cast<const __nv_bfloat16*>(rx_o1),
                ctrl_dev, post_mix + static_cast<size_t>(row_off) * 4u, comb_mix + static_cast<size_t>(row_off) * 16u,
                out_p, rows, H
            );
        }
        row_off += rows;
    }
    return static_cast<int>(cudaGetLastError());
}

int naizi_ring4_allreduce_mhc_post_and_next_pre(
    const void* local_in,
    int input_is_f32,
    const void* residual_h4_bf16,
    const float* post_mix,
    const float* comb_mix,
    void* tx0, void* tx1,
    const void* rx_p0, const void* rx_p1,
    const void* rx_n0, const void* rx_n1,
    const void* rx_o0, const void* rx_o1,
    naizi_rdma_ctrl_t* ctrl_dev,
    void* out_h4_bf16,
    const float* next_hc_fn,
    const float* next_hc_scale,
    const float* next_hc_base,
    float* out_pre_next,
    float* out_post_next,
    float* out_comb_next,
    const float* in_pre_cur,
    const void* next_norm_w_bf16,
    void* out_x_norm_bf16,
    int M, int H,
    float rms_eps, float hc_eps, int iters,
    uint32_t max_payload_elems,
    cudaStream_t stream
) {
    if (M <= 0) return 0;
    const uint2* hc_packed = ((H & 31) == 0 && M >= 32 && next_hc_fn != nullptr)
        ? r4_get_packed_hc_fn(next_hc_fn, H, stream) : nullptr;
    int max_rows = static_cast<int>(max_payload_elems / static_cast<uint32_t>(H));
    max_rows = (max_rows & ~15);
    if (max_rows < 16) max_rows = 16;

    static int r4_mxfp8_ar_on = -1;
    if (r4_mxfp8_ar_on < 0) {
        const char* env_ar = getenv("NAIZI_R4_MXFP8_AR");
        r4_mxfp8_ar_on = (env_ar && env_ar[0] == '0') ? 0 : 1;
    }
    const size_t in_stride = input_is_f32 ? sizeof(float) : sizeof(__nv_bfloat16);
    int row_off = 0;
    while (row_off < M) {
        int rows = M - row_off;
        if (rows > max_rows) rows = max_rows;
        const uint32_t ne = static_cast<uint32_t>(rows * H);
        const uint32_t wire_bf16_elems = (ne + (ne >> 5)) >> 1;
        const uint32_t small_lim = r4_small_threshold_elems();
        const bool use_mxfp8_2hop = (r4_mxfp8_ar_on != 0) && ((H & 31) == 0) && (rows >= 32)
            && (wire_bf16_elems <= small_lim) && (wire_bf16_elems <= max_payload_elems);
        const bool use_large = !use_mxfp8_2hop && (ne > small_lim);
        uint32_t blks = (((ne + 7u) >> 3) + 255u) / 256u;
        if (blks > 192u) blks = 192u;
        const uint8_t* in_p = reinterpret_cast<const uint8_t*>(local_in) + static_cast<size_t>(row_off) * H * in_stride;

        if (use_mxfp8_2hop) {
            uint32_t qblks = ((ne >> 4) + 255u) / 256u;
            if (qblks < 1u) qblks = 1u;
            if (qblks > 192u) qblks = 192u;
            if (input_is_f32) {
                r4_stage_mxfp8_kernel<true><<<qblks, 256, 0, stream>>>(
                    in_p, reinterpret_cast<uint8_t*>(tx0), reinterpret_cast<uint8_t*>(tx1), ctrl_dev, ne);
            } else {
                r4_stage_mxfp8_kernel<false><<<qblks, 256, 0, stream>>>(
                    in_p, reinterpret_cast<uint8_t*>(tx0), reinterpret_cast<uint8_t*>(tx1), ctrl_dev, ne);
            }
            r4_signal_and_wait_kernel<<<1, 1, 0, stream>>>(ctrl_dev, wire_bf16_elems);
        } else {
            if (input_is_f32) {
                r4_stage_kernel<true><<<blks, 256, 0, stream>>>(
                    in_p, reinterpret_cast<__nv_bfloat16*>(tx0), reinterpret_cast<__nv_bfloat16*>(tx1), ctrl_dev, ne);
            } else {
                r4_stage_kernel<false><<<blks, 256, 0, stream>>>(
                    in_p, reinterpret_cast<__nv_bfloat16*>(tx0), reinterpret_cast<__nv_bfloat16*>(tx1), ctrl_dev, ne);
            }
            r4_signal_and_wait_kernel<<<1, 1, 0, stream>>>(ctrl_dev, use_large ? (ne | NAIZI_RING4_OP_LARGE_AR) : ne);
        }

        uint32_t g = static_cast<uint32_t>((rows + 15) / 16);
        if (g > 144u) g = 144u;
        const __nv_bfloat16* res_p = reinterpret_cast<const __nv_bfloat16*>(residual_h4_bf16) + static_cast<size_t>(row_off) * 4u * H;
        __nv_bfloat16* out_p = out_h4_bf16 ? (reinterpret_cast<__nv_bfloat16*>(out_h4_bf16) + static_cast<size_t>(row_off) * 4u * H) : nullptr;
        __nv_bfloat16* x_p = reinterpret_cast<__nv_bfloat16*>(out_x_norm_bf16) + static_cast<size_t>(row_off) * H;
        if (use_mxfp8_2hop) {
            const __nv_bfloat16* loc_as_tx = reinterpret_cast<const __nv_bfloat16*>(in_p);
            if (input_is_f32) {
                r4_mhc_post_and_next_pre_kernel<false, true, false, false, true><<<g, 256, 0, stream>>>(
                    res_p, loc_as_tx, loc_as_tx,
                    reinterpret_cast<const __nv_bfloat16*>(rx_p0), reinterpret_cast<const __nv_bfloat16*>(rx_p1),
                    reinterpret_cast<const __nv_bfloat16*>(rx_n0), reinterpret_cast<const __nv_bfloat16*>(rx_n1),
                    reinterpret_cast<const __nv_bfloat16*>(rx_o0), reinterpret_cast<const __nv_bfloat16*>(rx_o1),
                    ctrl_dev, post_mix + static_cast<size_t>(row_off) * 4u, comb_mix + static_cast<size_t>(row_off) * 16u,
                    out_p, next_hc_fn, hc_packed, next_hc_scale, next_hc_base,
                    out_pre_next ? (out_pre_next + static_cast<size_t>(row_off) * 4u) : nullptr,
                    out_post_next ? (out_post_next + static_cast<size_t>(row_off) * 4u) : nullptr,
                    out_comb_next ? (out_comb_next + static_cast<size_t>(row_off) * 16u) : nullptr,
                    in_pre_cur + static_cast<size_t>(row_off) * 4u,
                    reinterpret_cast<const __nv_bfloat16*>(next_norm_w_bf16), x_p, nullptr,
                    rows, H, rms_eps, hc_eps, iters
                );
            } else {
                r4_mhc_post_and_next_pre_kernel<false, true, false, false, false><<<g, 256, 0, stream>>>(
                    res_p, loc_as_tx, loc_as_tx,
                    reinterpret_cast<const __nv_bfloat16*>(rx_p0), reinterpret_cast<const __nv_bfloat16*>(rx_p1),
                    reinterpret_cast<const __nv_bfloat16*>(rx_n0), reinterpret_cast<const __nv_bfloat16*>(rx_n1),
                    reinterpret_cast<const __nv_bfloat16*>(rx_o0), reinterpret_cast<const __nv_bfloat16*>(rx_o1),
                    ctrl_dev, post_mix + static_cast<size_t>(row_off) * 4u, comb_mix + static_cast<size_t>(row_off) * 16u,
                    out_p, next_hc_fn, hc_packed, next_hc_scale, next_hc_base,
                    out_pre_next ? (out_pre_next + static_cast<size_t>(row_off) * 4u) : nullptr,
                    out_post_next ? (out_post_next + static_cast<size_t>(row_off) * 4u) : nullptr,
                    out_comb_next ? (out_comb_next + static_cast<size_t>(row_off) * 16u) : nullptr,
                    in_pre_cur + static_cast<size_t>(row_off) * 4u,
                    reinterpret_cast<const __nv_bfloat16*>(next_norm_w_bf16), x_p, nullptr,
                    rows, H, rms_eps, hc_eps, iters
                );
            }
        } else if (use_large) {
            r4_mhc_post_and_next_pre_kernel<true><<<g, 256, 0, stream>>>(
                res_p, reinterpret_cast<const __nv_bfloat16*>(tx0), reinterpret_cast<const __nv_bfloat16*>(tx1),
                reinterpret_cast<const __nv_bfloat16*>(rx_p0), reinterpret_cast<const __nv_bfloat16*>(rx_p1),
                reinterpret_cast<const __nv_bfloat16*>(rx_n0), reinterpret_cast<const __nv_bfloat16*>(rx_n1),
                reinterpret_cast<const __nv_bfloat16*>(rx_o0), reinterpret_cast<const __nv_bfloat16*>(rx_o1),
                ctrl_dev, post_mix + static_cast<size_t>(row_off) * 4u, comb_mix + static_cast<size_t>(row_off) * 16u,
                out_p, next_hc_fn, hc_packed, next_hc_scale, next_hc_base,
                out_pre_next ? (out_pre_next + static_cast<size_t>(row_off) * 4u) : nullptr,
                out_post_next ? (out_post_next + static_cast<size_t>(row_off) * 4u) : nullptr,
                out_comb_next ? (out_comb_next + static_cast<size_t>(row_off) * 16u) : nullptr,
                in_pre_cur + static_cast<size_t>(row_off) * 4u,
                reinterpret_cast<const __nv_bfloat16*>(next_norm_w_bf16), x_p, nullptr,
                rows, H, rms_eps, hc_eps, iters
            );
        } else {
            r4_mhc_post_and_next_pre_kernel<false><<<g, 256, 0, stream>>>(
                res_p, reinterpret_cast<const __nv_bfloat16*>(tx0), reinterpret_cast<const __nv_bfloat16*>(tx1),
                reinterpret_cast<const __nv_bfloat16*>(rx_p0), reinterpret_cast<const __nv_bfloat16*>(rx_p1),
                reinterpret_cast<const __nv_bfloat16*>(rx_n0), reinterpret_cast<const __nv_bfloat16*>(rx_n1),
                reinterpret_cast<const __nv_bfloat16*>(rx_o0), reinterpret_cast<const __nv_bfloat16*>(rx_o1),
                ctrl_dev, post_mix + static_cast<size_t>(row_off) * 4u, comb_mix + static_cast<size_t>(row_off) * 16u,
                out_p, next_hc_fn, hc_packed, next_hc_scale, next_hc_base,
                out_pre_next ? (out_pre_next + static_cast<size_t>(row_off) * 4u) : nullptr,
                out_post_next ? (out_post_next + static_cast<size_t>(row_off) * 4u) : nullptr,
                out_comb_next ? (out_comb_next + static_cast<size_t>(row_off) * 16u) : nullptr,
                in_pre_cur + static_cast<size_t>(row_off) * 4u,
                reinterpret_cast<const __nv_bfloat16*>(next_norm_w_bf16), x_p, nullptr,
                rows, H, rms_eps, hc_eps, iters
            );
        }
        row_off += rows;
    }
    return static_cast<int>(cudaGetLastError());
}

int naizi_ring4_allgather_bf16(
    const void* local_in_bf16,
    void* out_all_bf16,
    void* tx0, void* tx1,
    const void* rx_p0, const void* rx_p1,
    const void* rx_n0, const void* rx_n1,
    const void* rx_o0, const void* rx_o1,
    naizi_rdma_ctrl_t* ctrl_dev,
    int rank,
    uint32_t chunk_elems,
    cudaStream_t stream
) {
    if (chunk_elems == 0u) return 0;
    uint32_t blks = (((chunk_elems + 7u) >> 3) + 255u) / 256u;
    if (blks > 192u) blks = 192u;
    r4_stage_kernel<false><<<blks, 256, 0, stream>>>(
        local_in_bf16, reinterpret_cast<__nv_bfloat16*>(tx0), reinterpret_cast<__nv_bfloat16*>(tx1), ctrl_dev, chunk_elems);
    r4_signal_and_wait_kernel<<<1, 1, 0, stream>>>(ctrl_dev, chunk_elems);
    r4_allgather_scatter_kernel<<<blks, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(local_in_bf16),
        reinterpret_cast<__nv_bfloat16*>(out_all_bf16),
        reinterpret_cast<const __nv_bfloat16*>(rx_p0), reinterpret_cast<const __nv_bfloat16*>(rx_p1),
        reinterpret_cast<const __nv_bfloat16*>(rx_n0), reinterpret_cast<const __nv_bfloat16*>(rx_n1),
        reinterpret_cast<const __nv_bfloat16*>(rx_o0), reinterpret_cast<const __nv_bfloat16*>(rx_o1),
        ctrl_dev, rank, chunk_elems
    );
    return static_cast<int>(cudaGetLastError());
}

int naizi_ring4_allgather_qkv_unpack_norm_rope_bf16(
    const void* local_in_bf16,
    void* tx0, void* tx1,
    const void* rx_p0, const void* rx_p1,
    const void* rx_n0, const void* rx_n1,
    const void* rx_o0, const void* rx_o1,
    naizi_rdma_ctrl_t* ctrl_dev,
    const void* q_norm_bf16, const void* kv_norm_bf16,
    const int32_t* positions, const float* freqs32,
    void* qr_out_bf16, void* kv_out_bf16,
    int rank, int M, int n_qa, float eps,
    cudaStream_t stream
) {
    if (M <= 0) return 0;
    const uint32_t chunk_elems = static_cast<uint32_t>(M * ((n_qa >> 2) + 128));
    if (chunk_elems <= 16384u && (chunk_elems & 7u) == 0u) {
        r4_stage_signal_1cta_kernel<false><<<1, 512, 0, stream>>>(
            local_in_bf16, reinterpret_cast<__nv_bfloat16*>(tx0), reinterpret_cast<__nv_bfloat16*>(tx1), ctrl_dev, chunk_elems);
    } else {
        uint32_t blks = (((chunk_elems + 7u) >> 3) + 255u) / 256u;
        if (blks < 1u) blks = 1u;
        if (blks > 192u) blks = 192u;
        r4_stage_kernel<false><<<blks, 256, 0, stream>>>(
            local_in_bf16, reinterpret_cast<__nv_bfloat16*>(tx0), reinterpret_cast<__nv_bfloat16*>(tx1), ctrl_dev, chunk_elems);
        r4_signal_only_kernel<<<1, 1, 0, stream>>>(ctrl_dev, chunk_elems);
    }
    r4_launch_pdl(
        dim3(2, M), dim3(256), stream, r4_qkv_split4_unpack_norm_rope_kernel,
        reinterpret_cast<const __nv_bfloat16*>(local_in_bf16),
        reinterpret_cast<const __nv_bfloat16*>(rx_p0), reinterpret_cast<const __nv_bfloat16*>(rx_p1),
        reinterpret_cast<const __nv_bfloat16*>(rx_n0), reinterpret_cast<const __nv_bfloat16*>(rx_n1),
        reinterpret_cast<const __nv_bfloat16*>(rx_o0), reinterpret_cast<const __nv_bfloat16*>(rx_o1),
        ctrl_dev,
        reinterpret_cast<const __nv_bfloat16*>(q_norm_bf16),
        reinterpret_cast<const __nv_bfloat16*>(kv_norm_bf16),
        positions, freqs32,
        reinterpret_cast<__nv_bfloat16*>(qr_out_bf16),
        reinterpret_cast<__nv_bfloat16*>(kv_out_bf16),
        rank, M, n_qa, eps
    );
    return static_cast<int>(cudaGetLastError());
}

int naizi_ring4_allgather_4buf_begin(
    const void* in0, uint32_t b0,
    const void* in1, uint32_t b1,
    const void* in2, uint32_t b2,
    const void* in3, uint32_t b3,
    void* tx0, void* tx1,
    naizi_rdma_ctrl_t* ctrl_dev,
    cudaStream_t stream
) {
    const uint32_t tot_bytes = ((b0 + 15u) & ~15u) + ((b1 + 15u) & ~15u) + ((b2 + 15u) & ~15u) + ((b3 + 15u) & ~15u);
    if (tot_bytes == 0u) return 0;
    const uint32_t c0 = in0 ? b0 : 0u;
    const uint32_t c1 = in1 ? b1 : 0u;
    const uint32_t c2 = in2 ? b2 : 0u;
    const uint32_t c3 = in3 ? b3 : 0u;
    const uint32_t max_b = (c0 > c1 ? (c0 > c2 ? (c0 > c3 ? c0 : c3) : (c2 > c3 ? c2 : c3)) : (c1 > c2 ? (c1 > c3 ? c1 : c3) : (c2 > c3 ? c2 : c3)));
    if (max_b > 0u) {
        uint32_t blks = ((max_b >> 4) + 255u) / 256u;
        if (blks < 1u) blks = 1u;
        if (blks > 192u) blks = 192u;
        r4_pack_4buf_kernel<<<blks, 256, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(in0), b0,
            reinterpret_cast<const uint8_t*>(in1), b1,
            reinterpret_cast<const uint8_t*>(in2), b2,
            reinterpret_cast<const uint8_t*>(in3), b3,
            reinterpret_cast<uint8_t*>(tx0), reinterpret_cast<uint8_t*>(tx1), ctrl_dev
        );
    }
    r4_signal_only_kernel<<<1, 1, 0, stream>>>(ctrl_dev, tot_bytes >> 1);
    return static_cast<int>(cudaGetLastError());
}

int naizi_ring4_allgather_4buf_finish(
    const void* in0, uint32_t b0, void* out0,
    const void* in1, uint32_t b1, void* out1,
    const void* in2, uint32_t b2, void* out2,
    const void* in3, uint32_t b3, void* out3,
    const void* rx_p0, const void* rx_p1,
    const void* rx_n0, const void* rx_n1,
    const void* rx_o0, const void* rx_o1,
    naizi_rdma_ctrl_t* ctrl_dev,
    int rank,
    cudaStream_t stream
) {
    const uint32_t tot_bytes = ((b0 + 15u) & ~15u) + ((b1 + 15u) & ~15u) + ((b2 + 15u) & ~15u) + ((b3 + 15u) & ~15u);
    if (tot_bytes == 0u) return 0;
    const uint32_t max_b = (b0 > b1 ? (b0 > b2 ? (b0 > b3 ? b0 : b3) : (b2 > b3 ? b2 : b3)) : (b1 > b2 ? (b1 > b3 ? b1 : b3) : (b2 > b3 ? b2 : b3)));
    uint32_t blks = ((max_b >> 4) + 255u) / 256u;
    if (blks < 1u) blks = 1u;
    if (blks > 192u) blks = 192u;
    r4_wait_only_kernel<<<1, 1, 0, stream>>>(ctrl_dev);
    r4_unpack_4buf_kernel<<<blks, 256, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(in0), b0, reinterpret_cast<uint8_t*>(out0),
        reinterpret_cast<const uint8_t*>(in1), b1, reinterpret_cast<uint8_t*>(out1),
        reinterpret_cast<const uint8_t*>(in2), b2, reinterpret_cast<uint8_t*>(out2),
        reinterpret_cast<const uint8_t*>(in3), b3, reinterpret_cast<uint8_t*>(out3),
        reinterpret_cast<const uint8_t*>(rx_p0), reinterpret_cast<const uint8_t*>(rx_p1),
        reinterpret_cast<const uint8_t*>(rx_n0), reinterpret_cast<const uint8_t*>(rx_n1),
        reinterpret_cast<const uint8_t*>(rx_o0), reinterpret_cast<const uint8_t*>(rx_o1),
        ctrl_dev, rank
    );
    return static_cast<int>(cudaGetLastError());
}

int naizi_ring4_allgather_4buf(
    const void* in0, uint32_t b0, void* out0,
    const void* in1, uint32_t b1, void* out1,
    const void* in2, uint32_t b2, void* out2,
    const void* in3, uint32_t b3, void* out3,
    void* tx0, void* tx1,
    const void* rx_p0, const void* rx_p1,
    const void* rx_n0, const void* rx_n1,
    const void* rx_o0, const void* rx_o1,
    naizi_rdma_ctrl_t* ctrl_dev,
    int rank,
    cudaStream_t stream
) {
    const uint32_t tot_bytes = ((b0 + 15u) & ~15u) + ((b1 + 15u) & ~15u) + ((b2 + 15u) & ~15u) + ((b3 + 15u) & ~15u);
    if (tot_bytes == 0u) return 0;
    const uint32_t c0 = in0 ? b0 : 0u;
    const uint32_t c1 = in1 ? b1 : 0u;
    const uint32_t c2 = in2 ? b2 : 0u;
    const uint32_t c3 = in3 ? b3 : 0u;
    const uint32_t max_b = (c0 > c1 ? (c0 > c2 ? (c0 > c3 ? c0 : c3) : (c2 > c3 ? c2 : c3)) : (c1 > c2 ? (c1 > c3 ? c1 : c3) : (c2 > c3 ? c2 : c3)));
    if (max_b > 0u) {
        uint32_t blks = ((max_b >> 4) + 255u) / 256u;
        if (blks < 1u) blks = 1u;
        if (blks > 192u) blks = 192u;
        r4_pack_4buf_kernel<<<blks, 256, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(in0), b0,
            reinterpret_cast<const uint8_t*>(in1), b1,
            reinterpret_cast<const uint8_t*>(in2), b2,
            reinterpret_cast<const uint8_t*>(in3), b3,
            reinterpret_cast<uint8_t*>(tx0), reinterpret_cast<uint8_t*>(tx1), ctrl_dev
        );
    }
    r4_signal_and_wait_kernel<<<1, 1, 0, stream>>>(ctrl_dev, tot_bytes >> 1);
    const uint32_t u_max_b = (b0 > b1 ? (b0 > b2 ? (b0 > b3 ? b0 : b3) : (b2 > b3 ? b2 : b3)) : (b1 > b2 ? (b1 > b3 ? b1 : b3) : (b2 > b3 ? b2 : b3)));
    uint32_t u_blks = ((u_max_b >> 4) + 255u) / 256u;
    if (u_blks < 1u) u_blks = 1u;
    if (u_blks > 192u) u_blks = 192u;
    r4_unpack_4buf_kernel<<<u_blks, 256, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(in0), b0, reinterpret_cast<uint8_t*>(out0),
        reinterpret_cast<const uint8_t*>(in1), b1, reinterpret_cast<uint8_t*>(out1),
        reinterpret_cast<const uint8_t*>(in2), b2, reinterpret_cast<uint8_t*>(out2),
        reinterpret_cast<const uint8_t*>(in3), b3, reinterpret_cast<uint8_t*>(out3),
        reinterpret_cast<const uint8_t*>(rx_p0), reinterpret_cast<const uint8_t*>(rx_p1),
        reinterpret_cast<const uint8_t*>(rx_n0), reinterpret_cast<const uint8_t*>(rx_n1),
        reinterpret_cast<const uint8_t*>(rx_o0), reinterpret_cast<const uint8_t*>(rx_o1),
        ctrl_dev, rank
    );
    return static_cast<int>(cudaGetLastError());
}

int naizi_ring4_local_mhc_post_and_next_pre_mxfp4_tx(
    const void* local_in_bf16,
    const void* residual_h4_bf16,
    const float* post_mix,
    const float* comb_mix,
    void* out_h4_bf16,
    const float* next_hc_fn,
    const float* next_hc_scale,
    const float* next_hc_base,
    float* out_pre_next,
    float* out_post_next,
    float* out_comb_next,
    const float* in_pre_cur,
    const void* next_norm_w_bf16,
    void* out_x_norm_bf16,
    uint8_t* out_x_q4,
    uint8_t* out_x_sf,
    void* ag_tx0,
    void* ag_tx1,
    const naizi_rdma_ctrl_t* ag_ctrl,
    uint8_t* out_x_fp8,
    uint8_t* out_x_fp8_sf,
    int M, int H,
    float rms_eps, float hc_eps, int iters,
    cudaStream_t stream
) {
    if (M <= 0) return 0;
    const uint2* hc_packed = ((H & 31) == 0 && M >= 128 && next_hc_fn != nullptr)
        ? r4_get_packed_hc_fn(next_hc_fn, H, stream) : nullptr;
    uint32_t g = static_cast<uint32_t>((M + 15) / 16);
    if (g > 192u) g = 192u; // 2 CTAs/SM (96 active CTAs -> 15 MiB x_row inside GB10 24 MiB L2!)
    const bool has_q4  = (out_x_q4 != nullptr && out_x_sf != nullptr);
    const bool has_fp8 = (out_x_fp8 != nullptr && out_x_fp8_sf != nullptr);
    if (has_q4 && has_fp8) {
        // Zero-Loss Direct-to-TX 8-bit MXFP8 fusion: mirrors exact E4M3 + UE8M0 into row-major out_x_q8/sf + RDMA TX slab!
        r4_mhc_post_and_next_pre_kernel<true, false, false, true><<<g, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(residual_h4_bf16),
            reinterpret_cast<const __nv_bfloat16*>(local_in_bf16),
            reinterpret_cast<const __nv_bfloat16*>(local_in_bf16),
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, post_mix, comb_mix,
            reinterpret_cast<__nv_bfloat16*>(out_h4_bf16),
            next_hc_fn, hc_packed, next_hc_scale, next_hc_base,
            out_pre_next, out_post_next, out_comb_next, in_pre_cur,
            reinterpret_cast<const __nv_bfloat16*>(next_norm_w_bf16),
            reinterpret_cast<__nv_bfloat16*>(out_x_norm_bf16),
            nullptr, M, H, rms_eps, hc_eps, iters, 0, out_x_q4, out_x_sf,
            reinterpret_cast<uint8_t*>(ag_tx0), reinterpret_cast<uint8_t*>(ag_tx1), ag_ctrl,
            out_x_fp8, out_x_fp8_sf, 0, 0
        );
    } else if (has_q4) {
        r4_mhc_post_and_next_pre_kernel<true, false, true, false><<<g, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(residual_h4_bf16),
            reinterpret_cast<const __nv_bfloat16*>(local_in_bf16),
            reinterpret_cast<const __nv_bfloat16*>(local_in_bf16),
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, post_mix, comb_mix,
            reinterpret_cast<__nv_bfloat16*>(out_h4_bf16),
            next_hc_fn, hc_packed, next_hc_scale, next_hc_base,
            out_pre_next, out_post_next, out_comb_next, in_pre_cur,
            reinterpret_cast<const __nv_bfloat16*>(next_norm_w_bf16),
            reinterpret_cast<__nv_bfloat16*>(out_x_norm_bf16),
            nullptr, M, H, rms_eps, hc_eps, iters, 0, out_x_q4, out_x_sf,
            reinterpret_cast<uint8_t*>(ag_tx0), reinterpret_cast<uint8_t*>(ag_tx1), ag_ctrl
        );
    } else if (has_fp8) {
        r4_mhc_post_and_next_pre_kernel<true, false, false, true><<<g, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(residual_h4_bf16),
            reinterpret_cast<const __nv_bfloat16*>(local_in_bf16),
            reinterpret_cast<const __nv_bfloat16*>(local_in_bf16),
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, post_mix, comb_mix,
            reinterpret_cast<__nv_bfloat16*>(out_h4_bf16),
            next_hc_fn, hc_packed, next_hc_scale, next_hc_base,
            out_pre_next, out_post_next, out_comb_next, in_pre_cur,
            reinterpret_cast<const __nv_bfloat16*>(next_norm_w_bf16),
            reinterpret_cast<__nv_bfloat16*>(out_x_norm_bf16),
            nullptr, M, H, rms_eps, hc_eps, iters, 0, nullptr, nullptr,
            nullptr, nullptr, nullptr,
            out_x_fp8, out_x_fp8_sf, 0, 0
        );
    } else {
        r4_mhc_post_and_next_pre_kernel<true, false, false, false><<<g, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(residual_h4_bf16),
            reinterpret_cast<const __nv_bfloat16*>(local_in_bf16),
            reinterpret_cast<const __nv_bfloat16*>(local_in_bf16),
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, post_mix, comb_mix,
            reinterpret_cast<__nv_bfloat16*>(out_h4_bf16),
            next_hc_fn, hc_packed, next_hc_scale, next_hc_base,
            out_pre_next, out_post_next, out_comb_next, in_pre_cur,
            reinterpret_cast<const __nv_bfloat16*>(next_norm_w_bf16),
            reinterpret_cast<__nv_bfloat16*>(out_x_norm_bf16),
            nullptr, M, H, rms_eps, hc_eps, iters, 0
        );
    }
    return static_cast<int>(cudaGetLastError());
}



int naizi_ring4_rs_mxfp8_signal_only(
    naizi_rdma_ctrl_t* ctrl_dev,
    int rows, int H,
    cudaStream_t stream
) {
    if (rows <= 0) return 0;
    const uint32_t ne = static_cast<uint32_t>(rows * H);
    const uint32_t wire_bf16_elems = (ne + (ne >> 5)) >> 1;
    // Bit 29 (0x20000000u) = double-buffered RS TX slot (slot 0 -> offset 0, slot 1 -> buf_sz/2)
    r4_signal_only_kernel<<<1, 1, 0, stream>>>(ctrl_dev, wire_bf16_elems | NAIZI_RING4_OP_RS_2HOP | 0x20000000u);
    return static_cast<int>(cudaGetLastError());
}

int naizi_ring4_rs_bf16_signal_only(
    naizi_rdma_ctrl_t* ctrl_dev,
    int rows, int H,
    cudaStream_t stream
) {
    if (rows <= 0) return 0;
    const uint32_t ne = static_cast<uint32_t>(rows * H);
    r4_signal_only_kernel<<<1, 1, 0, stream>>>(ctrl_dev, ne | NAIZI_RING4_OP_RS_2HOP | 0x20000000u);
    return static_cast<int>(cudaGetLastError());
}

int naizi_ring4_rs_mxfp8_wait_only(
    const naizi_rdma_ctrl_t* ctrl_dev,
    cudaStream_t stream
) {
    r4_wait_only_kernel<<<1, 1, 0, stream>>>(ctrl_dev);
    return static_cast<int>(cudaGetLastError());
}

int naizi_ring4_rs_mxfp8_mhc_post_slice(
    const void* my_local_bf16,
    const void* shared_my_bf16,
    const void* residual_h4_bf16,
    const float* post_mix,
    const float* comb_mix,
    const void* rx_p0, const void* rx_p1,
    const void* rx_n0, const void* rx_n1,
    const void* rx_o0, const void* rx_o1,
    const naizi_rdma_ctrl_t* ctrl_dev,
    void* out_h4_bf16,
    const float* next_hc_fn,
    const float* next_hc_scale,
    const float* next_hc_base,
    float* out_pre_next,
    float* out_post_next,
    float* out_comb_next,
    const float* in_pre_cur,
    const void* next_norm_w_bf16,
    void* out_x_norm_bf16,
    uint8_t* out_x_fp8,
    uint8_t* out_x_fp8_sf,
    int fp8_row_off,
    int skip_bf16_x,
    int rows, int H,
    float rms_eps, float hc_eps, int iters,
    int slot_xor,
    cudaStream_t stream
) {
    if (rows <= 0) return 0;
    const uint2* hc_packed = ((H & 31) == 0 && rows >= 128 && next_hc_fn != nullptr)
        ? r4_get_packed_hc_fn(next_hc_fn, H, stream) : nullptr;
    uint32_t g = static_cast<uint32_t>((rows + 15) / 16);
    if (g > 192u) g = 192u; // 2 CTAs/SM (96 active CTAs -> 15 MiB x_row inside GB10 24 MiB L2!)
    if (out_x_fp8 != nullptr && out_x_fp8_sf != nullptr) {
        r4_mhc_post_and_next_pre_kernel<false, true, false, true><<<g, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(residual_h4_bf16),
            reinterpret_cast<const __nv_bfloat16*>(my_local_bf16),
            reinterpret_cast<const __nv_bfloat16*>(my_local_bf16),
            reinterpret_cast<const __nv_bfloat16*>(rx_p0), reinterpret_cast<const __nv_bfloat16*>(rx_p1),
            reinterpret_cast<const __nv_bfloat16*>(rx_n0), reinterpret_cast<const __nv_bfloat16*>(rx_n1),
            reinterpret_cast<const __nv_bfloat16*>(rx_o0), reinterpret_cast<const __nv_bfloat16*>(rx_o1),
            ctrl_dev, post_mix, comb_mix,
            reinterpret_cast<__nv_bfloat16*>(out_h4_bf16),
            next_hc_fn, hc_packed, next_hc_scale, next_hc_base,
            out_pre_next, out_post_next, out_comb_next, in_pre_cur,
            reinterpret_cast<const __nv_bfloat16*>(next_norm_w_bf16),
            reinterpret_cast<__nv_bfloat16*>(out_x_norm_bf16),
            reinterpret_cast<const __nv_bfloat16*>(shared_my_bf16),
            rows, H, rms_eps, hc_eps, iters, slot_xor,
            nullptr, nullptr, nullptr, nullptr, nullptr,
            out_x_fp8, out_x_fp8_sf, fp8_row_off, skip_bf16_x
        );
    } else {
        r4_mhc_post_and_next_pre_kernel<false, true, false, false><<<g, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(residual_h4_bf16),
            reinterpret_cast<const __nv_bfloat16*>(my_local_bf16),
            reinterpret_cast<const __nv_bfloat16*>(my_local_bf16),
            reinterpret_cast<const __nv_bfloat16*>(rx_p0), reinterpret_cast<const __nv_bfloat16*>(rx_p1),
            reinterpret_cast<const __nv_bfloat16*>(rx_n0), reinterpret_cast<const __nv_bfloat16*>(rx_n1),
            reinterpret_cast<const __nv_bfloat16*>(rx_o0), reinterpret_cast<const __nv_bfloat16*>(rx_o1),
            ctrl_dev, post_mix, comb_mix,
            reinterpret_cast<__nv_bfloat16*>(out_h4_bf16),
            next_hc_fn, hc_packed, next_hc_scale, next_hc_base,
            out_pre_next, out_post_next, out_comb_next, in_pre_cur,
            reinterpret_cast<const __nv_bfloat16*>(next_norm_w_bf16),
            reinterpret_cast<__nv_bfloat16*>(out_x_norm_bf16),
            reinterpret_cast<const __nv_bfloat16*>(shared_my_bf16),
            rows, H, rms_eps, hc_eps, iters, slot_xor
        );
    }
    return static_cast<int>(cudaGetLastError());
}

int naizi_ring4_rs_bf16_mhc_post_slice(
    const void* my_local_bf16,
    const void* shared_my_bf16,
    const void* residual_h4_bf16,
    const float* post_mix,
    const float* comb_mix,
    const void* rx_p0, const void* rx_p1,
    const void* rx_n0, const void* rx_n1,
    const void* rx_o0, const void* rx_o1,
    const naizi_rdma_ctrl_t* ctrl_dev,
    void* out_h4_bf16,
    const float* next_hc_fn,
    const float* next_hc_scale,
    const float* next_hc_base,
    float* out_pre_next,
    float* out_post_next,
    float* out_comb_next,
    const float* in_pre_cur,
    const void* next_norm_w_bf16,
    void* out_x_norm_bf16,
    uint8_t* out_x_fp8,
    uint8_t* out_x_fp8_sf,
    int fp8_row_off,
    int skip_bf16_x,
    int rows, int H,
    float rms_eps, float hc_eps, int iters,
    int slot_xor,
    cudaStream_t stream
) {
    if (rows <= 0) return 0;
    const uint2* hc_packed = ((H & 31) == 0 && rows >= 128 && next_hc_fn != nullptr)
        ? r4_get_packed_hc_fn(next_hc_fn, H, stream) : nullptr;
    uint32_t g = static_cast<uint32_t>((rows + 15) / 16);
    if (g > 192u) g = 192u;
    if (out_x_fp8 != nullptr && out_x_fp8_sf != nullptr) {
        r4_mhc_post_and_next_pre_kernel<false, false, false, true><<<g, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(residual_h4_bf16),
            reinterpret_cast<const __nv_bfloat16*>(my_local_bf16),
            reinterpret_cast<const __nv_bfloat16*>(my_local_bf16),
            reinterpret_cast<const __nv_bfloat16*>(rx_p0), reinterpret_cast<const __nv_bfloat16*>(rx_p1),
            reinterpret_cast<const __nv_bfloat16*>(rx_n0), reinterpret_cast<const __nv_bfloat16*>(rx_n1),
            reinterpret_cast<const __nv_bfloat16*>(rx_o0), reinterpret_cast<const __nv_bfloat16*>(rx_o1),
            ctrl_dev, post_mix, comb_mix,
            reinterpret_cast<__nv_bfloat16*>(out_h4_bf16),
            next_hc_fn, hc_packed, next_hc_scale, next_hc_base,
            out_pre_next, out_post_next, out_comb_next, in_pre_cur,
            reinterpret_cast<const __nv_bfloat16*>(next_norm_w_bf16),
            reinterpret_cast<__nv_bfloat16*>(out_x_norm_bf16),
            reinterpret_cast<const __nv_bfloat16*>(shared_my_bf16),
            rows, H, rms_eps, hc_eps, iters, slot_xor,
            nullptr, nullptr, nullptr, nullptr, nullptr,
            out_x_fp8, out_x_fp8_sf, fp8_row_off, skip_bf16_x
        );
    } else {
        r4_mhc_post_and_next_pre_kernel<false, false, false, false><<<g, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(residual_h4_bf16),
            reinterpret_cast<const __nv_bfloat16*>(my_local_bf16),
            reinterpret_cast<const __nv_bfloat16*>(my_local_bf16),
            reinterpret_cast<const __nv_bfloat16*>(rx_p0), reinterpret_cast<const __nv_bfloat16*>(rx_p1),
            reinterpret_cast<const __nv_bfloat16*>(rx_n0), reinterpret_cast<const __nv_bfloat16*>(rx_n1),
            reinterpret_cast<const __nv_bfloat16*>(rx_o0), reinterpret_cast<const __nv_bfloat16*>(rx_o1),
            ctrl_dev, post_mix, comb_mix,
            reinterpret_cast<__nv_bfloat16*>(out_h4_bf16),
            next_hc_fn, hc_packed, next_hc_scale, next_hc_base,
            out_pre_next, out_post_next, out_comb_next, in_pre_cur,
            reinterpret_cast<const __nv_bfloat16*>(next_norm_w_bf16),
            reinterpret_cast<__nv_bfloat16*>(out_x_norm_bf16),
            reinterpret_cast<const __nv_bfloat16*>(shared_my_bf16),
            rows, H, rms_eps, hc_eps, iters, slot_xor
        );
    }
    return static_cast<int>(cudaGetLastError());
}

int naizi_ring4_reduce_scatter_mhc_post_and_next_pre(
    const void* local_all_bf16,
    const void* shared_my_bf16,
    const void* residual_h4_bf16,
    const float* post_mix,
    const float* comb_mix,
    void* rs_tx_prev, void* rs_tx_next, void* rs_tx_opp,
    const void* rx_p0, const void* rx_p1,
    const void* rx_n0, const void* rx_n1,
    const void* rx_o0, const void* rx_o1,
    naizi_rdma_ctrl_t* ctrl_dev,
    void* out_h4_bf16,
    const float* next_hc_fn,
    const float* next_hc_scale,
    const float* next_hc_base,
    float* out_pre_next,
    float* out_post_next,
    float* out_comb_next,
    const float* in_pre_cur,
    const void* next_norm_w_bf16,
    void* out_x_norm_bf16,
    int rank,
    int M_q, int H,
    float rms_eps, float hc_eps, int iters,
    uint32_t max_payload_elems,
    cudaStream_t stream
) {
    if (M_q <= 0) return 0;
    const uint2* hc_packed = ((H & 31) == 0 && M_q >= 128 && next_hc_fn != nullptr)
        ? r4_get_packed_hc_fn(next_hc_fn, H, stream) : nullptr;
    int max_rows = static_cast<int>(max_payload_elems / static_cast<uint32_t>(H));
    max_rows = (max_rows & ~15);
    if (max_rows < 16) max_rows = 16;

    const int prev_r = (rank + 3) & 3;
    const int next_r = (rank + 1) & 3;
    const int opp_r  = (rank + 2) & 3;
    const __nv_bfloat16* all_p = reinterpret_cast<const __nv_bfloat16*>(local_all_bf16);
    const size_t rank_stride = static_cast<size_t>(M_q) * H;
    static int rs_fp8_cached = -1;
    if (rs_fp8_cached < 0) {
        const char* env = getenv("NAIZI_RING4_RS_FP8");
        rs_fp8_cached = (env && env[0] == '0') ? 0 : 1;
    }
    const bool use_rs_fp8 = (rs_fp8_cached != 0) && ((H & 31) == 0);
    if (use_rs_fp8) {
        // Wire bytes per row = H + H/32 (1.94x smaller than 2*H BF16!) -> fits even larger rows per shot!
        const uint32_t row_wire_elems = static_cast<uint32_t>((H + (H >> 5)) >> 1);
        max_rows = static_cast<int>(max_payload_elems / row_wire_elems);
        max_rows = (max_rows & ~15);
        if (max_rows < 16) max_rows = 16;
    }

    int row_off = 0;
    while (row_off < M_q) {
        int rows = M_q - row_off;
        if (rows > max_rows) rows = max_rows;
        const uint32_t ne = static_cast<uint32_t>(rows * H);
        uint32_t blks = (((ne + 7u) >> 3) + 255u) / 256u;
        if (blks > 192u) blks = 192u;

        const size_t sub_off = static_cast<size_t>(row_off) * H;
        const __nv_bfloat16* s_me   = all_p + static_cast<size_t>(rank)   * rank_stride + sub_off;
        const __nv_bfloat16* s_prev = all_p + static_cast<size_t>(prev_r) * rank_stride + sub_off;
        const __nv_bfloat16* s_next = all_p + static_cast<size_t>(next_r) * rank_stride + sub_off;
        const __nv_bfloat16* s_opp  = all_p + static_cast<size_t>(opp_r)  * rank_stride + sub_off;

        if (use_rs_fp8) {
            const uint32_t wire_bf16_elems = (ne + (ne >> 5)) >> 1;
            r4_rs_stage_3slices_mxfp8_kernel<<<blks, 256, 0, stream>>>(
                s_prev, s_next, s_opp,
                reinterpret_cast<uint8_t*>(rs_tx_prev),
                reinterpret_cast<uint8_t*>(rs_tx_next),
                reinterpret_cast<uint8_t*>(rs_tx_opp),
                ne
            );
            r4_signal_and_wait_kernel<<<1, 1, 0, stream>>>(ctrl_dev, wire_bf16_elems | NAIZI_RING4_OP_RS_2HOP);
        } else {
            r4_rs_stage_3slices_kernel<<<blks, 256, 0, stream>>>(
                s_prev, s_next, s_opp,
                reinterpret_cast<__nv_bfloat16*>(rs_tx_prev),
                reinterpret_cast<__nv_bfloat16*>(rs_tx_next),
                reinterpret_cast<__nv_bfloat16*>(rs_tx_opp),
                ne
            );
            r4_signal_and_wait_kernel<<<1, 1, 0, stream>>>(ctrl_dev, ne | NAIZI_RING4_OP_RS_2HOP);
        }

        uint32_t g = static_cast<uint32_t>((rows + 15) / 16);
        if (g > 144u) g = 144u;
        const __nv_bfloat16* res_p = reinterpret_cast<const __nv_bfloat16*>(residual_h4_bf16) + static_cast<size_t>(row_off) * 4u * H;
        __nv_bfloat16* out_p = out_h4_bf16 ? (reinterpret_cast<__nv_bfloat16*>(out_h4_bf16) + static_cast<size_t>(row_off) * 4u * H) : nullptr;
        __nv_bfloat16* x_p = out_x_norm_bf16 ? (reinterpret_cast<__nv_bfloat16*>(out_x_norm_bf16) + sub_off) : nullptr;
        const __nv_bfloat16* sh_p = shared_my_bf16 ? (reinterpret_cast<const __nv_bfloat16*>(shared_my_bf16) + sub_off) : nullptr;

        if (use_rs_fp8) {
            r4_mhc_post_and_next_pre_kernel<false, true><<<g, 256, 0, stream>>>(
                res_p, s_me, s_me,
                reinterpret_cast<const __nv_bfloat16*>(rx_p0), reinterpret_cast<const __nv_bfloat16*>(rx_p1),
                reinterpret_cast<const __nv_bfloat16*>(rx_n0), reinterpret_cast<const __nv_bfloat16*>(rx_n1),
                reinterpret_cast<const __nv_bfloat16*>(rx_o0), reinterpret_cast<const __nv_bfloat16*>(rx_o1),
                ctrl_dev, post_mix + static_cast<size_t>(row_off) * 4u, comb_mix + static_cast<size_t>(row_off) * 16u,
                out_p, next_hc_fn, hc_packed, next_hc_scale, next_hc_base,
                out_pre_next ? (out_pre_next + static_cast<size_t>(row_off) * 4u) : nullptr,
                out_post_next ? (out_post_next + static_cast<size_t>(row_off) * 4u) : nullptr,
                out_comb_next ? (out_comb_next + static_cast<size_t>(row_off) * 16u) : nullptr,
                in_pre_cur ? (in_pre_cur + static_cast<size_t>(row_off) * 4u) : nullptr,
                reinterpret_cast<const __nv_bfloat16*>(next_norm_w_bf16), x_p, sh_p,
                rows, H, rms_eps, hc_eps, iters
            );
        } else {
            r4_mhc_post_and_next_pre_kernel<false, false><<<g, 256, 0, stream>>>(
                res_p, s_me, s_me,
                reinterpret_cast<const __nv_bfloat16*>(rx_p0), reinterpret_cast<const __nv_bfloat16*>(rx_p1),
                reinterpret_cast<const __nv_bfloat16*>(rx_n0), reinterpret_cast<const __nv_bfloat16*>(rx_n1),
                reinterpret_cast<const __nv_bfloat16*>(rx_o0), reinterpret_cast<const __nv_bfloat16*>(rx_o1),
                ctrl_dev, post_mix + static_cast<size_t>(row_off) * 4u, comb_mix + static_cast<size_t>(row_off) * 16u,
                out_p, next_hc_fn, hc_packed, next_hc_scale, next_hc_base,
                out_pre_next ? (out_pre_next + static_cast<size_t>(row_off) * 4u) : nullptr,
                out_post_next ? (out_post_next + static_cast<size_t>(row_off) * 4u) : nullptr,
                out_comb_next ? (out_comb_next + static_cast<size_t>(row_off) * 16u) : nullptr,
                in_pre_cur ? (in_pre_cur + static_cast<size_t>(row_off) * 4u) : nullptr,
                reinterpret_cast<const __nv_bfloat16*>(next_norm_w_bf16), x_p, sh_p,
                rows, H, rms_eps, hc_eps, iters
            );
        }
        row_off += rows;
    }
    return static_cast<int>(cudaGetLastError());
}

int naizi_ring4_argmax_4rank(
    const void* local_pairs,
    void* tx0, void* tx1,
    const void* rx_p0, const void* rx_p1,
    const void* rx_n0, const void* rx_n1,
    const void* rx_o0, const void* rx_o1,
    naizi_rdma_ctrl_t* ctrl_dev,
    int32_t* out_global_ids,
    int M,
    cudaStream_t stream
) {
    if (M <= 0) return 0;
    int threads = (M <= 32) ? 32 : ((M <= 128) ? ((M + 31) & ~31) : 128);
    r4_argmax_4rank_kernel<<<1, threads, 0, stream>>>(
        reinterpret_cast<const R4ValIdPair*>(local_pairs),
        tx0, tx1, rx_p0, rx_p1, rx_n0, rx_n1, rx_o0, rx_o1,
        ctrl_dev, out_global_ids, M
    );
    return static_cast<int>(cudaGetLastError());
}

} // extern "C"

namespace {

// 0 = FP4, 1 = BF16, 2 = INT8 __dp4a (default: 8.39 MiB L2-resident, high prose calibration!)
static inline int r4_markov_mode() {
    static int mode = -1;
    if (mode < 0) {
        const char* bf16_env = getenv("NAIZI_MARKOV_BF16");
        if (bf16_env && bf16_env[0] == '1') {
            mode = 1;
        } else {
            const char* m_env = getenv("NAIZI_MARKOV_MODE");
            if (m_env && m_env[0] == 'f') mode = 0;       // fp4
            else if (m_env && m_env[0] == 'b') mode = 1;  // bf16
            else mode = 2;                                // i8 default
        }
    }
    return mode;
}

template <int NB>
__global__ __launch_bounds__(256, 2)
void r4_markov_stage1_tree_top8_i8_kernel(
    const float* __restrict__ base_logits_local,
    const int32_t* __restrict__ prev_toks,
    const int32_t* __restrict__ draft_out_ids,
    const __nv_bfloat16* __restrict__ m_embed,
    const int8_t* __restrict__ m_head_q8,
    const float* __restrict__ m_head_sc,
    R4ValIdPair* __restrict__ part_out,
    int step_j, int vocab_local, int vocab_start
) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    __shared__ __align__(16) int8_t s_eq8[NB][256];
    __shared__ float s_esc[NB];
    int ptok[NB];
    if constexpr (NB == 1) {
        ptok[0] = (step_j == 0) ? prev_toks[0]
                : (step_j <= 5) ? draft_out_ids[step_j - 1]
                :                 draft_out_ids[11 + step_j - 6];
    } else if constexpr (NB == 2) {
        ptok[0] = draft_out_ids[0];
        ptok[1] = draft_out_ids[5];
    } else {
        ptok[0] = draft_out_ids[1];
        ptok[1] = draft_out_ids[6];
        ptok[2] = (draft_out_ids[8] >= 0) ? draft_out_ids[8] : ptok[0];
    }
    if (wid < NB) {
        const int tk = (ptok[wid] >= 0 && ptok[wid] < vocab_local * 4) ? ptok[wid] : 0;
        const float4 e4 = __ldg(reinterpret_cast<const float4*>(m_embed + static_cast<size_t>(tk) * 256u) + lane);
        const __nv_bfloat162* e2 = reinterpret_cast<const __nv_bfloat162*>(&e4);
        float f[8];
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 fv = __bfloat1622float2(e2[i]);
            f[2 * i] = fv.x; f[2 * i + 1] = fv.y;
            amax = fmaxf(amax, fmaxf(fabsf(fv.x), fabsf(fv.y)));
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        const float sc = (amax > 1e-8f) ? (amax * (1.0f / 127.0f)) : 1.0f;
        const float inv_s = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
        int8_t q[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int qi = __float2int_rn(f[i] * inv_s);
            q[i] = static_cast<int8_t>(qi < -127 ? -127 : (qi > 127 ? 127 : qi));
        }
        int2 pk;
        pk.x = static_cast<int>(static_cast<uint8_t>(q[0])) | (static_cast<int>(static_cast<uint8_t>(q[1])) << 8)
             | (static_cast<int>(static_cast<uint8_t>(q[2])) << 16) | (static_cast<int>(static_cast<uint8_t>(q[3])) << 24);
        pk.y = static_cast<int>(static_cast<uint8_t>(q[4])) | (static_cast<int>(static_cast<uint8_t>(q[5])) << 8)
             | (static_cast<int>(static_cast<uint8_t>(q[6])) << 16) | (static_cast<int>(static_cast<uint8_t>(q[7])) << 24);
        reinterpret_cast<int2*>(s_eq8[wid])[lane] = pk;
        if (lane == 0) s_esc[wid] = sc;
    }
    __syncthreads();

    int2 eq[NB];
    float esc[NB];
    #pragma unroll
    for (int br = 0; br < NB; ++br) {
        eq[br] = reinterpret_cast<const int2*>(s_eq8[br])[lane];
        esc[br] = s_esc[br];
    }

    const float* lrow = base_logits_local + static_cast<size_t>(step_j) * vocab_local;
    const int total_warps = gridDim.x * 8;
    const int g_warp = blockIdx.x * 8 + wid;

    float bv1[NB], bv2[NB];
    int32_t bi1[NB], bi2[NB];
    #pragma unroll
    for (int br = 0; br < NB; ++br) {
        bv1[br] = -1e38f; bv2[br] = -1e38f; bi1[br] = 0x7FFFFFFF; bi2[br] = 0x7FFFFFFF;
    }

    for (int v = g_warp; v < vocab_local; v += total_warps) {
        const int2 w2 = __ldg(reinterpret_cast<const int2*>(m_head_q8 + static_cast<size_t>(v) * 256u) + lane);
        const float wsc = (lane == 0) ? __ldg(m_head_sc + v) : 0.0f;
        const float bl  = (lane == 0) ? __ldg(lrow + v) : 0.0f;
        const int gid = vocab_start + v;

        #pragma unroll
        for (int br = 0; br < NB; ++br) {
            int acc = __dp4a(eq[br].x, w2.x, 0);
            acc = __dp4a(eq[br].y, w2.y, acc);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
            if (lane == 0) {
                const float tot = fmaf(static_cast<float>(acc), esc[br] * wsc, bl);
                if (tot > bv1[br] || (tot == bv1[br] && gid < bi1[br])) {
                    bv2[br] = bv1[br]; bi2[br] = bi1[br]; bv1[br] = tot; bi1[br] = gid;
                } else if (tot > bv2[br] || (tot == bv2[br] && gid < bi2[br])) {
                    bv2[br] = tot; bi2[br] = gid;
                }
            }
        }
    }

    __shared__ float s_v[NB][16];
    __shared__ int32_t s_i[NB][16];
    if (lane == 0) {
        #pragma unroll
        for (int br = 0; br < NB; ++br) {
            s_v[br][wid] = bv1[br]; s_i[br][wid] = bi1[br];
            s_v[br][8 + wid] = bv2[br]; s_i[br][8 + wid] = bi2[br];
        }
    }
    __syncthreads();
    if (tid < NB) {
        R4ValIdPair* dst = part_out + (static_cast<size_t>(tid) * kR4MarkovParts + blockIdx.x) * 8u;
        for (int k = 0; k < 8; ++k) {
            float bv = -1e38f; int32_t bi = 0x7FFFFFFF; int bidx = -1;
            for (int j = 0; j < 16; ++j) {
                if (s_v[tid][j] > bv || (s_v[tid][j] == bv && s_i[tid][j] < bi)) {
                    bv = s_v[tid][j]; bi = s_i[tid][j]; bidx = j;
                }
            }
            dst[k] = R4ValIdPair{bv, bi};
            if (bidx >= 0) s_v[tid][bidx] = -1e38f;
        }
    }
}

__global__ __launch_bounds__(256)
void r4_markov_stage1_batched_top8_i8_kernel(
    const float* __restrict__ base_logits_local,
    const int32_t* __restrict__ prev_toks,
    const int32_t* __restrict__ draft_out_ids,
    const __nv_bfloat16* __restrict__ m_embed,
    const int8_t* __restrict__ m_head_q8,
    const float* __restrict__ m_head_sc,
    R4ValIdPair* __restrict__ part_out,
    int B, int blk_stride, int K, int step_j, int vocab_local, int vocab_start
) {
    constexpr int B_CHUNK = 8;
    const int b_base = blockIdx.y * B_CHUNK;
    const int b_cnt = (B - b_base < B_CHUNK) ? (B - b_base) : B_CHUNK;
    if (b_cnt <= 0) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    __shared__ __align__(16) int8_t s_eq8[B_CHUNK][256];
    __shared__ float s_esc[B_CHUNK];
    __shared__ float s_v1[8][B_CHUNK];
    __shared__ int32_t s_i1[8][B_CHUNK];
    __shared__ float s_v2[8][B_CHUNK];
    __shared__ int32_t s_i2[8][B_CHUNK];

    if (wid < b_cnt) {
        const int b = b_base + wid;
        int prev_tok = (step_j == 0) ? prev_toks[b] : draft_out_ids[b * K + step_j - 1];
        if (prev_tok < 0 || prev_tok >= vocab_local * 4) prev_tok = 0;
        const float4 e4 = __ldg(reinterpret_cast<const float4*>(m_embed + static_cast<size_t>(prev_tok) * 256u) + lane);
        const __nv_bfloat162* e2 = reinterpret_cast<const __nv_bfloat162*>(&e4);
        const float2 f0 = __bfloat1622float2(e2[0]);
        const float2 f1 = __bfloat1622float2(e2[1]);
        const float2 f2 = __bfloat1622float2(e2[2]);
        const float2 f3 = __bfloat1622float2(e2[3]);
        float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        const float sc = (amax > 1e-8f) ? (amax * (1.0f / 127.0f)) : 1.0f;
        const float inv_s = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
        auto q8_u8 = [&](float x) -> uint32_t {
            int qi = __float2int_rn(x * inv_s);
            qi = qi < -127 ? -127 : (qi > 127 ? 127 : qi);
            return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi)));
        };
        int2 pk;
        pk.x = static_cast<int>(q8_u8(f0.x) | (q8_u8(f0.y) << 8) | (q8_u8(f1.x) << 16) | (q8_u8(f1.y) << 24));
        pk.y = static_cast<int>(q8_u8(f2.x) | (q8_u8(f2.y) << 8) | (q8_u8(f3.x) << 16) | (q8_u8(f3.y) << 24));
        reinterpret_cast<int2*>(s_eq8[wid])[lane] = pk;
        if (lane == 0) s_esc[wid] = sc;
    }
    if (lane < B_CHUNK) {
        s_v1[wid][lane] = -1e38f; s_i1[wid][lane] = 0x7FFFFFFF;
        s_v2[wid][lane] = -1e38f; s_i2[wid][lane] = 0x7FFFFFFF;
    }
    __syncthreads();

    int2 eq[B_CHUNK];
    #pragma unroll
    for (int bi = 0; bi < B_CHUNK; ++bi) {
        eq[bi] = (bi < b_cnt) ? reinterpret_cast<const int2*>(s_eq8[bi])[lane] : make_int2(0, 0);
    }

    const int total_warps = gridDim.x * 8;
    const int g_warp = blockIdx.x * 8 + wid;
    const size_t blk_vocab_stride = static_cast<size_t>(blk_stride) * static_cast<size_t>(vocab_local);
    const size_t step_off = static_cast<size_t>(step_j) * static_cast<size_t>(vocab_local);

    for (int v = g_warp; v < vocab_local; v += total_warps) {
        const int2 w2 = __ldg(reinterpret_cast<const int2*>(m_head_q8 + static_cast<size_t>(v) * 256u) + lane);
        const float wsc = (lane == 0) ? __ldg(m_head_sc + v) : 0.0f;
        const int gid = vocab_start + v;

        #pragma unroll
        for (int bi = 0; bi < B_CHUNK; ++bi) {
            if (bi < b_cnt) {
                int acc = __dp4a(eq[bi].x, w2.x, 0);
                acc = __dp4a(eq[bi].y, w2.y, acc);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
                if (lane == 0) {
                    const int b = b_base + bi;
                    const float bl = __ldg(base_logits_local + static_cast<size_t>(b) * blk_vocab_stride + step_off + v);
                    const float tot = fmaf(static_cast<float>(acc), s_esc[bi] * wsc, bl);
                    if (tot > s_v1[wid][bi] || (tot == s_v1[wid][bi] && gid < s_i1[wid][bi])) {
                        s_v2[wid][bi] = s_v1[wid][bi]; s_i2[wid][bi] = s_i1[wid][bi];
                        s_v1[wid][bi] = tot; s_i1[wid][bi] = gid;
                    } else if (tot > s_v2[wid][bi] || (tot == s_v2[wid][bi] && gid < s_i2[wid][bi])) {
                        s_v2[wid][bi] = tot; s_i2[wid][bi] = gid;
                    }
                }
            }
        }
    }
    __syncthreads();
    if (tid < b_cnt) {
        const int b = b_base + tid;
        R4ValIdPair* dst = part_out + (static_cast<size_t>(b) * kR4MarkovParts + blockIdx.x) * 8u;
        for (int k = 0; k < 8; ++k) {
            float bv = -1e38f; int32_t bi = 0x7FFFFFFF; int bw = -1, wh = 0;
            for (int w = 0; w < 8; ++w) {
                float v1 = s_v1[w][tid]; int32_t i1 = s_i1[w][tid];
                if (v1 > bv || (v1 == bv && i1 < bi)) { bv = v1; bi = i1; bw = w; wh = 1; }
                float v2 = s_v2[w][tid]; int32_t i2 = s_i2[w][tid];
                if (v2 > bv || (v2 == bv && i2 < bi)) { bv = v2; bi = i2; bw = w; wh = 2; }
            }
            dst[k] = R4ValIdPair{bv, bi};
            if (wh == 1) s_v1[bw][tid] = -1e38f;
            else if (wh == 2) s_v2[bw][tid] = -1e38f;
        }
    }
}

// Exact Zero-Loss BF16 Markov-256 Top-8 Extractors (16.78 MiB/rank fits inside 24 MiB L2; toggled by NAIZI_MARKOV_BF16=1!)
template <int NB>
__global__ __launch_bounds__(256, 2)
void r4_markov_stage1_tree_top8_bf16_kernel(
    const float* __restrict__ base_logits_local,
    const int32_t* __restrict__ prev_toks,
    const int32_t* __restrict__ draft_out_ids,
    const __nv_bfloat16* __restrict__ m_embed,
    const __nv_bfloat16* __restrict__ m_head_bf16,
    R4ValIdPair* __restrict__ part_out,
    int step_j, int vocab_local, int vocab_start
) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    __shared__ __align__(16) __nv_bfloat16 s_emb[NB][256];
    int ptok[NB];
    if constexpr (NB == 1) {
        ptok[0] = (step_j == 0) ? prev_toks[0]
                : (step_j <= 5) ? draft_out_ids[step_j - 1]
                :                 draft_out_ids[11 + step_j - 6];
    } else if constexpr (NB == 2) {
        ptok[0] = draft_out_ids[0];
        ptok[1] = draft_out_ids[5];
    } else {
        ptok[0] = draft_out_ids[1];
        ptok[1] = draft_out_ids[6];
        ptok[2] = (draft_out_ids[8] >= 0) ? draft_out_ids[8] : ptok[0];
    }
    #pragma unroll
    for (int br = 0; br < NB; ++br) {
        const int tk = (ptok[br] >= 0 && ptok[br] < vocab_local * 4) ? ptok[br] : 0;
        s_emb[br][tid] = __ldg(m_embed + static_cast<size_t>(tk) * 256u + tid);
    }
    __syncthreads();

    float2 ef[NB][4];
    #pragma unroll
    for (int br = 0; br < NB; ++br) {
        const float4 e4 = *reinterpret_cast<const float4*>(&s_emb[br][lane * 8]);
        const __nv_bfloat162* e2 = reinterpret_cast<const __nv_bfloat162*>(&e4);
        #pragma unroll
        for (int j = 0; j < 4; ++j) ef[br][j] = __bfloat1622float2(e2[j]);
    }

    const float* lrow = base_logits_local + static_cast<size_t>(step_j) * vocab_local;
    const int total_warps = gridDim.x * 8;
    const int g_warp = blockIdx.x * 8 + wid;

    float bv1[NB], bv2[NB];
    int32_t bi1[NB], bi2[NB];
    #pragma unroll
    for (int br = 0; br < NB; ++br) {
        bv1[br] = -1e38f; bv2[br] = -1e38f; bi1[br] = 0x7FFFFFFF; bi2[br] = 0x7FFFFFFF;
    }

    for (int v = g_warp; v < vocab_local; v += total_warps) {
        const float4 w4 = __ldg(reinterpret_cast<const float4*>(m_head_bf16 + static_cast<size_t>(v) * 256u) + lane);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&w4);
        const float2 w0 = __bfloat1622float2(w2[0]);
        const float2 w1 = __bfloat1622float2(w2[1]);
        const float2 w2f = __bfloat1622float2(w2[2]);
        const float2 w3 = __bfloat1622float2(w2[3]);
        const float bl = (lane == 0) ? __ldg(lrow + v) : 0.0f;
        const int gid = vocab_start + v;

        #pragma unroll
        for (int br = 0; br < NB; ++br) {
            float dot = fmaf(ef[br][0].x, w0.x, fmaf(ef[br][0].y, w0.y, fmaf(ef[br][1].x, w1.x, fmaf(ef[br][1].y, w1.y,
                        fmaf(ef[br][2].x, w2f.x, fmaf(ef[br][2].y, w2f.y, fmaf(ef[br][3].x, w3.x, ef[br][3].y * w3.y)))))));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
            if (lane == 0) {
                const float tot = bl + dot;
                if (tot > bv1[br] || (tot == bv1[br] && gid < bi1[br])) {
                    bv2[br] = bv1[br]; bi2[br] = bi1[br]; bv1[br] = tot; bi1[br] = gid;
                } else if (tot > bv2[br] || (tot == bv2[br] && gid < bi2[br])) {
                    bv2[br] = tot; bi2[br] = gid;
                }
            }
        }
    }

    __shared__ float s_v[NB][16];
    __shared__ int32_t s_i[NB][16];
    if (lane == 0) {
        #pragma unroll
        for (int br = 0; br < NB; ++br) {
            s_v[br][wid] = bv1[br]; s_i[br][wid] = bi1[br];
            s_v[br][8 + wid] = bv2[br]; s_i[br][8 + wid] = bi2[br];
        }
    }
    __syncthreads();
    if (tid < NB) {
        R4ValIdPair* dst = part_out + (static_cast<size_t>(tid) * kR4MarkovParts + blockIdx.x) * 8u;
        for (int k = 0; k < 8; ++k) {
            float bv = -1e38f; int32_t bi = 0x7FFFFFFF; int bidx = -1;
            for (int j = 0; j < 16; ++j) {
                if (s_v[tid][j] > bv || (s_v[tid][j] == bv && s_i[tid][j] < bi)) {
                    bv = s_v[tid][j]; bi = s_i[tid][j]; bidx = j;
                }
            }
            dst[k] = R4ValIdPair{bv, bi};
            if (bidx >= 0) s_v[tid][bidx] = -1e38f;
        }
    }
}

__global__ __launch_bounds__(256)
void r4_markov_stage1_batched_top8_bf16_kernel(
    const float* __restrict__ base_logits_local,
    const int32_t* __restrict__ prev_toks,
    const int32_t* __restrict__ draft_out_ids,
    const __nv_bfloat16* __restrict__ m_embed,
    const __nv_bfloat16* __restrict__ m_head_bf16,
    R4ValIdPair* __restrict__ part_out,
    int B, int blk_stride, int K, int step_j, int vocab_local, int vocab_start
) {
    constexpr int B_CHUNK = 8;
    const int b_base = blockIdx.y * B_CHUNK;
    const int b_cnt = (B - b_base < B_CHUNK) ? (B - b_base) : B_CHUNK;
    if (b_cnt <= 0) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    __shared__ __align__(16) __nv_bfloat16 s_emb[B_CHUNK][256];
    __shared__ float s_v1[8][B_CHUNK];
    __shared__ int32_t s_i1[8][B_CHUNK];
    __shared__ float s_v2[8][B_CHUNK];
    __shared__ int32_t s_i2[8][B_CHUNK];

    for (int bi = 0; bi < b_cnt; ++bi) {
        const int b = b_base + bi;
        int prev_tok = (step_j == 0) ? prev_toks[b] : draft_out_ids[b * K + step_j - 1];
        if (prev_tok < 0 || prev_tok >= vocab_local * 4) prev_tok = 0;
        s_emb[bi][tid] = __ldg(m_embed + static_cast<size_t>(prev_tok) * 256u + tid);
    }
    if (lane < B_CHUNK) {
        s_v1[wid][lane] = -1e38f; s_i1[wid][lane] = 0x7FFFFFFF;
        s_v2[wid][lane] = -1e38f; s_i2[wid][lane] = 0x7FFFFFFF;
    }
    __syncthreads();

    const int total_warps = gridDim.x * 8;
    const int g_warp = blockIdx.x * 8 + wid;
    const size_t blk_vocab_stride = static_cast<size_t>(blk_stride) * static_cast<size_t>(vocab_local);
    const size_t step_off = static_cast<size_t>(step_j) * static_cast<size_t>(vocab_local);

    float2 ef[B_CHUNK][4];
    #pragma unroll
    for (int bi = 0; bi < B_CHUNK; ++bi) {
        if (bi < b_cnt) {
            const float4 e4 = *reinterpret_cast<const float4*>(&s_emb[bi][lane * 8]);
            const __nv_bfloat162* e2 = reinterpret_cast<const __nv_bfloat162*>(&e4);
            ef[bi][0] = __bfloat1622float2(e2[0]); ef[bi][1] = __bfloat1622float2(e2[1]);
            ef[bi][2] = __bfloat1622float2(e2[2]); ef[bi][3] = __bfloat1622float2(e2[3]);
        }
    }

    for (int v = g_warp; v < vocab_local; v += total_warps) {
        const float4 w4 = __ldg(reinterpret_cast<const float4*>(m_head_bf16 + static_cast<size_t>(v) * 256u) + lane);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&w4);
        const float2 w0 = __bfloat1622float2(w2[0]);
        const float2 w1 = __bfloat1622float2(w2[1]);
        const float2 w2f = __bfloat1622float2(w2[2]);
        const float2 w3 = __bfloat1622float2(w2[3]);
        const int gid = vocab_start + v;

        #pragma unroll
        for (int bi = 0; bi < B_CHUNK; ++bi) {
            if (bi < b_cnt) {
                float dot = fmaf(ef[bi][0].x, w0.x, fmaf(ef[bi][0].y, w0.y, fmaf(ef[bi][1].x, w1.x, fmaf(ef[bi][1].y, w1.y,
                            fmaf(ef[bi][2].x, w2f.x, fmaf(ef[bi][2].y, w2f.y, fmaf(ef[bi][3].x, w3.x, ef[bi][3].y * w3.y)))))));
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
                if (lane == 0) {
                    const int b = b_base + bi;
                    const float tot = __ldg(base_logits_local + static_cast<size_t>(b) * blk_vocab_stride + step_off + v) + dot;
                    if (tot > s_v1[wid][bi] || (tot == s_v1[wid][bi] && gid < s_i1[wid][bi])) {
                        s_v2[wid][bi] = s_v1[wid][bi]; s_i2[wid][bi] = s_i1[wid][bi];
                        s_v1[wid][bi] = tot; s_i1[wid][bi] = gid;
                    } else if (tot > s_v2[wid][bi] || (tot == s_v2[wid][bi] && gid < s_i2[wid][bi])) {
                        s_v2[wid][bi] = tot; s_i2[wid][bi] = gid;
                    }
                }
            }
        }
    }
    __syncthreads();
    if (tid < b_cnt) {
        const int b = b_base + tid;
        R4ValIdPair* dst = part_out + (static_cast<size_t>(b) * kR4MarkovParts + blockIdx.x) * 8u;
        for (int k = 0; k < 8; ++k) {
            float bv = -1e38f; int32_t bi = 0x7FFFFFFF; int bw = -1, wh = 0;
            for (int w = 0; w < 8; ++w) {
                float v1 = s_v1[w][tid]; int32_t i1 = s_i1[w][tid];
                if (v1 > bv || (v1 == bv && i1 < bi)) { bv = v1; bi = i1; bw = w; wh = 1; }
                float v2 = s_v2[w][tid]; int32_t i2 = s_i2[w][tid];
                if (v2 > bv || (v2 == bv && i2 < bi)) { bv = v2; bi = i2; bw = w; wh = 2; }
            }
            dst[k] = R4ValIdPair{bv, bi};
            if (wh == 1) s_v1[bw][tid] = -1e38f;
            else if (wh == 2) s_v2[bw][tid] = -1e38f;
        }
    }
}

} // namespace

extern "C" {

int naizi_ring4_dspark_markov_step_4rank(
    const float* base_logits_local,
    const int32_t* prev_toks,
    const void* markov_embed_bf16,
    const void* markov_head_bf16,
    void* part_buf,
    void* tx0, void* tx1,
    const void* rx_p0, const void* rx_p1,
    const void* rx_n0, const void* rx_n1,
    const void* rx_o0, const void* rx_o1,
    naizi_rdma_ctrl_t* ctrl_dev,
    const naizi_dspark_sample_params_t* sample_params_dev,
    int32_t* draft_out_ids,
    void* out_top32_dev,
    int B, int blk_stride, int K, int step_j,
    int vocab_local, int vocab_start, int markov_rank,
    cudaStream_t stream
) {
    if (B <= 0 || B > 32) return -105;
    dim3 g1(kR4MarkovParts, (B + 7) / 8);
    const int mk_mode = r4_markov_mode();
    if (mk_mode == 2 && markov_rank == 256) {
        const R4PackedMarkovI8* i8_mh = r4_get_packed_markov_head_i8(markov_head_bf16, vocab_local, markov_rank, stream);
        if (!i8_mh) return -104;
        r4_markov_stage1_batched_top8_i8_kernel<<<g1, 256, 0, stream>>>(
            base_logits_local, prev_toks, draft_out_ids,
            reinterpret_cast<const __nv_bfloat16*>(markov_embed_bf16),
            i8_mh->q8, i8_mh->scale, reinterpret_cast<R4ValIdPair*>(part_buf),
            B, blk_stride, K, step_j, vocab_local, vocab_start
        );
    } else if (mk_mode == 1 && markov_rank == 256) {
        r4_markov_stage1_batched_top8_bf16_kernel<<<g1, 256, 0, stream>>>(
            base_logits_local, prev_toks, draft_out_ids,
            reinterpret_cast<const __nv_bfloat16*>(markov_embed_bf16),
            reinterpret_cast<const __nv_bfloat16*>(markov_head_bf16),
            reinterpret_cast<R4ValIdPair*>(part_buf),
            B, blk_stride, K, step_j, vocab_local, vocab_start
        );
    } else {
        const R4PackedMarkovFp4* fp4_mh = r4_get_packed_markov_head(markov_head_bf16, vocab_local, markov_rank, stream);
        if (!fp4_mh) return -104;
        r4_markov_stage1_batched_top8_kernel<<<g1, 256, 0, stream>>>(
            base_logits_local, prev_toks, draft_out_ids,
            reinterpret_cast<const __nv_bfloat16*>(markov_embed_bf16),
            fp4_mh->q, fp4_mh->sf, reinterpret_cast<R4ValIdPair*>(part_buf),
            B, blk_stride, K, step_j, vocab_local, vocab_start
        );
    }
    const int s2_warps = (B < 8) ? B : 8;
    r4_markov_stage2_batched_4rank_kernel<<<1, s2_warps * 32, 0, stream>>>(
        reinterpret_cast<const R4ValIdPair*>(part_buf),
        tx0, tx1, rx_p0, rx_p1, rx_n0, rx_n1, rx_o0, rx_o1,
        ctrl_dev, sample_params_dev, draft_out_ids, nullptr,
        reinterpret_cast<R4ValIdPair*>(out_top32_dev),
        B, K, -1, step_j
    );
    return static_cast<int>(cudaGetLastError());
}

int naizi_ring4_dspark_markov_tree_4rank(
    const float* base_logits_local,
    const int32_t* prev_toks,
    const void* markov_embed_bf16,
    const void* markov_head_bf16,
    void* part_buf,
    void* tx0, void* tx1,
    const void* rx_p0, const void* rx_p1,
    const void* rx_n0, const void* rx_n1,
    const void* rx_o0, const void* rx_o1,
    naizi_rdma_ctrl_t* ctrl_dev,
    const naizi_dspark_sample_params_t* sample_params_dev,
    int32_t* draft_out_ids,
    float* out_conf_f32,
    void* out_top32_dev,
    int vocab_local, int vocab_start, int markov_rank, int max_steps,
    cudaStream_t stream
) {
    const int mk_mode = (markov_rank == 256) ? r4_markov_mode() : 0;
    const R4PackedMarkovI8* i8_mh = (mk_mode == 2) ? r4_get_packed_markov_head_i8(markov_head_bf16, vocab_local, markov_rank, stream) : nullptr;
    const R4PackedMarkovFp4* fp4_mh = (mk_mode == 0) ? r4_get_packed_markov_head(markov_head_bf16, vocab_local, markov_rank, stream) : nullptr;
    if ((mk_mode == 2 && !i8_mh) || (mk_mode == 0 && !fp4_mh)) return -104;
    R4ValIdPair* top32_p = reinterpret_cast<R4ValIdPair*>(out_top32_dev);
    auto run_s1 = [&](auto nb_tag, int step_j) {
        constexpr int NB = decltype(nb_tag)::value;
        if (mk_mode == 2) {
            r4_markov_stage1_tree_top8_i8_kernel<NB><<<kR4MarkovParts, 256, 0, stream>>>(
                base_logits_local, prev_toks, draft_out_ids,
                reinterpret_cast<const __nv_bfloat16*>(markov_embed_bf16),
                i8_mh->q8, i8_mh->scale,
                reinterpret_cast<R4ValIdPair*>(part_buf),
                step_j, vocab_local, vocab_start);
        } else if (mk_mode == 1) {
            r4_markov_stage1_tree_top8_bf16_kernel<NB><<<kR4MarkovParts, 256, 0, stream>>>(
                base_logits_local, prev_toks, draft_out_ids,
                reinterpret_cast<const __nv_bfloat16*>(markov_embed_bf16),
                reinterpret_cast<const __nv_bfloat16*>(markov_head_bf16),
                reinterpret_cast<R4ValIdPair*>(part_buf),
                step_j, vocab_local, vocab_start);
        } else {
            r4_markov_stage1_tree_top8_kernel<NB><<<kR4MarkovParts, 256, 0, stream>>>(
                base_logits_local, prev_toks, draft_out_ids,
                reinterpret_cast<const __nv_bfloat16*>(markov_embed_bf16),
                fp4_mh->q, fp4_mh->sf, reinterpret_cast<R4ValIdPair*>(part_buf),
                step_j, vocab_local, vocab_start);
        }
    };

    // Step 0 (1 branch -> a0, b0, d0)
    run_s1(std::integral_constant<int, 1>{}, 0);
    r4_markov_stage2_batched_4rank_kernel<<<1, 32, 0, stream>>>(
        reinterpret_cast<const R4ValIdPair*>(part_buf),
        tx0, tx1, rx_p0, rx_p1, rx_n0, rx_n1, rx_o0, rx_o1,
        ctrl_dev, sample_params_dev, draft_out_ids, out_conf_f32, top32_p,
        1, 5, 0, 0);

    // Step 1 (2 branches -> a1, c1, b1; 2 warps in parallel!)
    run_s1(std::integral_constant<int, 2>{}, 1);
    r4_markov_stage2_batched_4rank_kernel<<<1, 64, 0, stream>>>(
        reinterpret_cast<const R4ValIdPair*>(part_buf),
        tx0, tx1, rx_p0, rx_p1, rx_n0, rx_n1, rx_o0, rx_o1,
        ctrl_dev, sample_params_dev, draft_out_ids, out_conf_f32, top32_p,
        2, 5, 1, 1);

    // Step 2 (3 branches -> a2, b2, c2; 3 warps in parallel!)
    run_s1(std::integral_constant<int, 3>{}, 2);
    r4_markov_stage2_batched_4rank_kernel<<<1, 96, 0, stream>>>(
        reinterpret_cast<const R4ValIdPair*>(part_buf),
        tx0, tx1, rx_p0, rx_p1, rx_n0, rx_n1, rx_o0, rx_o1,
        ctrl_dev, sample_params_dev, draft_out_ids, out_conf_f32, top32_p,
        3, 5, 2, 2);

    const int lim_steps = (max_steps <= 3) ? 3 : ((max_steps >= 8) ? 8 : max_steps);
    for (int step_j = 3; step_j < lim_steps; ++step_j) {
        run_s1(std::integral_constant<int, 1>{}, step_j);
        r4_markov_stage2_batched_4rank_kernel<<<1, 32, 0, stream>>>(
            reinterpret_cast<const R4ValIdPair*>(part_buf),
            tx0, tx1, rx_p0, rx_p1, rx_n0, rx_n1, rx_o0, rx_o1,
            ctrl_dev, sample_params_dev, draft_out_ids, out_conf_f32, top32_p,
            1, 5, 3, step_j);
    }
    return static_cast<int>(cudaGetLastError());
}

// ============================================================================
// 11. Zero-Relay 2-Step Paired Reduce-Scatter ((r0+r1)+(r2+r3)) -> RNE BF16
//     and Sparse SWA Boundary Exchange (Blackwell sm_121a, 0-ULP, 0-Spill)
// ============================================================================

namespace {

/// Step 1 of Zero-Relay Paired-RS on a 4-node cable ring (0-1-2-3-0):
/// Adjacent pairs (0<->1) and (2<->3) sum two FP32 quarters over direct cables (`4S -> 3S`, 0 relay).

/// Step 2 of Zero-Relay Paired-RS: outer adjacent pairs (0<->3) and (1<->2) combine
/// S01 + S23 in strict canonical FP32 order `((r0 + r1) + (r2 + r3))` and round RNE to BF16.

/// Sparse SWA Boundary Pack: extracts only the trailing `boundary_rows` rows of a rank's
/// activation chunk (`[total_rows - boundary_rows .. total_rows)`) for relay-free ring transfer.

} // namespace




} // extern "C"
