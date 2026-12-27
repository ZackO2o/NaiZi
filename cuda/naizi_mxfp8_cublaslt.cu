#include "naizi_mxfp8_cublaslt.h"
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
// NaiZi Blackwell sm_121a Native Block-32 MXFP8 cuBLASLt & Fused GEMM Engine
// Zero third-party quantization formats; pure native Block-32 E4M3 x E4M3.
//============================================================================

namespace naizi_lt {

__device__ __forceinline__ uint16_t f32x2_to_e4m3x2(float a, float b) {
    uint16_t res;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(res) : "f"(a), "f"(b));
    return res;
}

__device__ __forceinline__ uint32_t f32_to_ue8m0_u32(float x) {
    uint32_t bits = __float_as_uint(x);
    uint32_t exp = ((bits + 0x007FFFFFu) >> 23) & 0xFFu;
    return exp < 1u ? 1u : (exp > 254u ? 254u : exp);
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

__device__ __forceinline__ void st_cs_u8(void* addr, uint8_t val) {
    uint32_t v = static_cast<uint32_t>(val);
    asm volatile("st.global.cs.u8 [%0], %1;" :: "l"(addr), "r"(v) : "memory");
}

__device__ __forceinline__ void st_cs_u32(void* addr, uint32_t val) {
    asm volatile("st.global.cs.u32 [%0], %1;" :: "l"(addr), "r"(val) : "memory");
}

__device__ __forceinline__ void st_cs_u4(void* addr, uint4 val) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(addr), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w) : "memory");
}

__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
    uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(src));
}

__device__ __forceinline__ void cp_async4(void* dst, const void* src) {
    uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(s), "l"(src));
}

__device__ __forceinline__ void ldm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(s));
}

__device__ __forceinline__ void mma_mxf8(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

struct AlgoCacheEntry {
    int M, N, K, ldD;
    cublasLtMatrixLayout_t layA, layB, layD;
    cublasLtMatmulAlgo_t algo;
    uint64_t last_use;
    bool valid;
};

struct DescKey {
    const void* w_sf;
    const void* a_sf;
    bool operator==(const DescKey& o) const { return w_sf == o.w_sf && a_sf == o.a_sf; }
};

struct DescKeyHash {
    size_t operator()(const DescKey& k) const {
        uintptr_t a = reinterpret_cast<uintptr_t>(k.w_sf);
        uintptr_t b = reinterpret_cast<uintptr_t>(k.a_sf);
        return (a * 11400714819323198485ull) ^ (b * 14029467366897019727ull >> 7);
    }
};

struct MxFp8LtCtx {
    std::mutex mu;
    std::mutex desc_mu;
    bool initialized = false;
    cublasLtHandle_t lt = nullptr;
    cublasLtMatmulDesc_t desc_fp8 = nullptr;
    std::unordered_map<DescKey, cublasLtMatmulDesc_t, DescKeyHash> desc_cache;
    void* lt_ws = nullptr;
    size_t lt_ws_bytes = 64 * 1024 * 1024;
    static constexpr size_t kWsSliceBytes = 8 * 1024 * 1024;
    static constexpr uint32_t kWsSlices = 8;
    uint32_t ws_ring_idx = 0;

    void* d_w_sf = nullptr; size_t w_sf_cap = 0;
    void* d_a_q  = nullptr; size_t a_q_cap  = 0;
    void* d_a_sf = nullptr; size_t a_sf_cap = 0;
    void* d_y_tmp = nullptr; size_t y_tmp_cap = 0;

    static constexpr int kCacheCap = 2048;
    AlgoCacheEntry cache[kCacheCap];
    int cache_len = 0;
    uint64_t access_clock = 0;

    cudaError_t ensure_init() {
        if (initialized) return cudaSuccess;
        std::lock_guard<std::mutex> lk(mu);
        if (initialized) return cudaSuccess;
        if (cublasLtCreate(&lt) != CUBLAS_STATUS_SUCCESS) return cudaErrorUnknown;
        cudaError_t err = cudaMalloc(&lt_ws, lt_ws_bytes);
        if (err != cudaSuccess) return err;
        memset(cache, 0, sizeof(cache));
        cublasLtMatmulDescCreate(&desc_fp8, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasOperation_t opA = CUBLAS_OP_T, opB = CUBLAS_OP_N;
        int32_t sm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
        cublasLtMatmulDescSetAttribute(desc_fp8, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
        cublasLtMatmulDescSetAttribute(desc_fp8, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));
        cublasLtMatmulDescSetAttribute(desc_fp8, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm));
        cublasLtMatmulDescSetAttribute(desc_fp8, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm));

        int max_persist = 0;
        cudaDeviceGetAttribute(&max_persist, cudaDevAttrMaxPersistingL2CacheSize, 0);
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
            cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, target);
        }
        initialized = true;
        return cudaSuccess;
    }

    static cudaError_t ensure_buf(void*& ptr, size_t& cap, size_t need) {
        if (need <= cap && ptr != nullptr) return cudaSuccess;
        if (ptr) { cudaFree(ptr); ptr = nullptr; cap = 0; }
        constexpr size_t kPage2M = 2 * 1024 * 1024;
        size_t alloc_sz = (need >= kPage2M)
            ? ((need + kPage2M - 1) & ~(kPage2M - 1))
            : ((need + 4095) & ~size_t(4095));
        cudaError_t err = cudaMalloc(&ptr, alloc_sz);
        if (err != cudaSuccess) return err;
        cap = alloc_sz;
        return cudaSuccess;
    }

    cublasLtMatmulDesc_t get_or_create_desc(const void* dW_sf, const void* dA_sf) {
        DescKey key{dW_sf, dA_sf};
        std::lock_guard<std::mutex> lk(desc_mu);
        auto it = desc_cache.find(key);
        if (it != desc_cache.end()) return it->second;
        if (desc_cache.size() >= 4096) {
            cublasLtMatmulDescSetAttribute(desc_fp8, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dW_sf, sizeof(dW_sf));
            cublasLtMatmulDescSetAttribute(desc_fp8, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dA_sf, sizeof(dA_sf));
            return desc_fp8;
        }
        cublasLtMatmulDesc_t d = nullptr;
        cublasLtMatmulDescCreate(&d, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasOperation_t opA = CUBLAS_OP_T, opB = CUBLAS_OP_N;
        int32_t sm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
        cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
        cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));
        cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm));
        cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm));
        cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dW_sf, sizeof(dW_sf));
        cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dA_sf, sizeof(dA_sf));
        desc_cache.emplace(key, d);
        return d;
    }

    inline void* next_ws_slice() {
        uint32_t slot = (ws_ring_idx++) & (kWsSlices - 1);
        return reinterpret_cast<uint8_t*>(lt_ws) + static_cast<size_t>(slot) * kWsSliceBytes;
    }

    bool has_plan(int M, int N, int K, int ldD) const {
        for (int i = 0; i < cache_len; ++i) {
            if (cache[i].valid && cache[i].M == M && cache[i].N == N && cache[i].K == K && cache[i].ldD == ldD) {
                return true;
            }
        }
        return false;
    }

    bool find_or_tune_plan(
        int M, int N, int K, int ldD,
        cublasLtMatmulDesc_t desc,
        const void* dA, const void* dB, void* dD,
        cudaStream_t stream,
        cublasLtMatrixLayout_t& out_layA,
        cublasLtMatrixLayout_t& out_layB,
        cublasLtMatrixLayout_t& out_layD,
        cublasLtMatmulAlgo_t& out_algo,
        bool& out_cached
    ) {
        std::lock_guard<std::mutex> lk(mu);
        for (int i = 0; i < cache_len; ++i) {
            if (cache[i].valid && cache[i].M == M && cache[i].N == N && cache[i].K == K && cache[i].ldD == ldD) {
                cache[i].last_use = ++access_clock;
                out_layA = cache[i].layA; out_layB = cache[i].layB; out_layD = cache[i].layD;
                out_algo = cache[i].algo;
                out_cached = true;
                return true;
            }
        }

        cublasLtMatrixLayout_t layA, layB, layD;
        cublasLtMatrixLayoutCreate(&layA, CUDA_R_8F_E4M3, K, N, K);
        cublasLtMatrixLayoutCreate(&layB, CUDA_R_8F_E4M3, K, M, K);
        cublasLtMatrixLayoutCreate(&layD, CUDA_R_16BF, N, M, ldD);

        cublasLtMatmulPreference_t pref;
        cublasLtMatmulPreferenceCreate(&pref);
        size_t ws_lim = kWsSliceBytes;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_lim, sizeof(ws_lim));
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
        static int force_retune = -1;
        if (force_retune < 0) {
            const char* e = getenv("NAIZI_LT_RETUNE");
            force_retune = (e && e[0] == '1') ? 1 : 0;
        }
        bool is_tune_m = (M >= 512) && (((M & (M - 1)) == 0) || ((M & 511) == 0));
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        cudaStreamIsCapturing(stream, &cap_st);
        bool reused_algo = false;
        // Reuse any compatible prewarmed/cached M>=512 algo for the same (N, K, ldD) to eliminate
        // 150-540 ms live cuBLASLt autotune stalls on arbitrary prompt lengths (e.g. M=3856 / 4608).
        if (!force_retune && M >= 512) {
            int best_ci = -1;
            int best_diff = 1 << 30;
            for (int i = 0; i < cache_len; ++i) {
                if (cache[i].valid && cache[i].M >= 512 && cache[i].N == N && cache[i].K == K && cache[i].ldD == ldD) {
                    int diff = (cache[i].M > M) ? (cache[i].M - M) : (M - cache[i].M);
                    if (diff < best_diff) {
                        cublasLtMatmulHeuristicResult_t chk;
                        if (cublasLtMatmulAlgoCheck(lt, desc, layA, layB, layD, layD, &cache[i].algo, &chk) == CUBLAS_STATUS_SUCCESS &&
                            chk.workspaceSize <= kWsSliceBytes) {
                            best_diff = diff;
                            best_ci = i;
                        }
                    }
                }
            }
            if (best_ci >= 0) {
                out_algo = cache[best_ci].algo;
                reused_algo = true;
            }
        }
        if (!reused_algo && (is_tune_m || M >= 512) && cap_st == cudaStreamCaptureStatusNone && returned > 1) {
            float alpha = 1.0f, beta = 0.0f;
            float best_ms = 1e30f;
            cudaEvent_t t0, t1;
            cudaEventCreate(&t0); cudaEventCreate(&t1);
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
                fprintf(stderr, "[NaiZi-LT] tuned M=%d N=%d K=%d -> h=%d/%d (%.3f ms)\n",
                        M, N, K, best_idx, max_try, best_ms);
            }
            cudaEventDestroy(t0); cudaEventDestroy(t1);
        }

        bool cached = false;
        out_layA = layA; out_layB = layB; out_layD = layD;
        if (!reused_algo) out_algo = heur[best_idx].algo;
        const uint64_t now_tick = ++access_clock;
        if (cache_len < kCacheCap) {
            cache[cache_len++] = {M, N, K, ldD, layA, layB, layD, out_algo, now_tick, true};
            cached = true;
        } else {
            // LRU eviction prevents long-running servers from locking out new (M, N, K, ldD) shapes
            // (e.g. LoRA grouped_wo_a_prequant after thousands of varied-length base prompts).
            int lru_i = 0;
            uint64_t lru_t = cache[0].last_use;
            for (int i = 1; i < kCacheCap; ++i) {
                if (!cache[i].valid || cache[i].last_use < lru_t) {
                    lru_t = cache[i].last_use;
                    lru_i = i;
                    if (!cache[i].valid) break;
                }
            }
            if (cache[lru_i].valid) {
                cublasLtMatrixLayoutDestroy(cache[lru_i].layA);
                cublasLtMatrixLayoutDestroy(cache[lru_i].layB);
                cublasLtMatrixLayoutDestroy(cache[lru_i].layD);
            }
            cache[lru_i] = {M, N, K, ldD, layA, layB, layD, out_algo, now_tick, true};
            cached = true;
        }
        out_cached = cached;
        return true;
    }
};

static MxFp8LtCtx g_ctx;

static cudaError_t run_cublaslt_mxfp8_strided(
    const void* dW_q, const void* dW_sf,
    const void* dA_q, const void* dA_sf,
    void* dY_bf16,
    int M_eff, int N, int K, int ldD,
    cudaStream_t stream
) {
    // Immutable per-(dW_sf, dA_sf) MatmulDesc eliminates per-call SetAttribute mutations & lock contention!
    cublasLtMatmulDesc_t desc = g_ctx.get_or_create_desc(dW_sf, dA_sf);

    cublasLtMatrixLayout_t layA, layB, layD;
    cublasLtMatmulAlgo_t algo;
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone) {
        if (!g_ctx.has_plan(M_eff, N, K, ldD)) return cudaErrorNotSupported;
    }
    bool cached = true;
    bool ok = g_ctx.find_or_tune_plan(M_eff, N, K, ldD, desc, dW_q, dA_q, dY_bf16, stream, layA, layB, layD, algo, cached);
    if (!ok) return cudaErrorNotSupported;

    float alpha = 1.0f, beta = 0.0f;
    void* ws_slice = g_ctx.next_ws_slice();
    cublasStatus_t st = cublasLtMatmul(
        g_ctx.lt, desc, &alpha,
        dW_q, layA, dA_q, layB, &beta,
        dY_bf16, layD, dY_bf16, layD,
        &algo, ws_slice, MxFp8LtCtx::kWsSliceBytes, stream
    );
    if (!cached) {
        cublasLtMatrixLayoutDestroy(layA);
        cublasLtMatrixLayoutDestroy(layB);
        cublasLtMatrixLayoutDestroy(layD);
    }
    return (st == CUBLAS_STATUS_SUCCESS) ? cudaSuccess : cudaErrorUnknown;
}

__global__ void expand_block32x32_scale_to_swizzled_ue8m0_kernel(
    const uint8_t* __restrict__ w_scale_blk32,
    uint8_t* __restrict__ w_sf_swizzled,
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

__global__ __launch_bounds__(256)
void quant_bf16_to_mxfp8_cublaslt_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    uint8_t* __restrict__ a_q,
    uint8_t* __restrict__ a_sf,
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
    st_cs_u4(a_q + static_cast<size_t>(m) * K + col, make_uint4(w[0], w[1], w[2], w[3]));
    if (half == 0) {
        st_cs_u8(&a_sf[sf_swizzle_idx(m, kb, k_blk_pad)], static_cast<uint8_t>(sf));
    }
}

template <bool WRITE_GATE_OUT>
__global__ __launch_bounds__(256)
void swiglu_bf16_to_mxfp8_cublaslt_kernel(
    __nv_bfloat16* __restrict__ gate_bf16,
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
        if constexpr (WRITE_GATE_OUT) {
            uint4 out0, out1;
            __nv_bfloat162* po0 = reinterpret_cast<__nv_bfloat162*>(&out0);
            __nv_bfloat162* po1 = reinterpret_cast<__nv_bfloat162*>(&out1);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                po0[i] = __floats2bfloat162_rn(f[2 * i + 0], f[2 * i + 1]);
                po1[i] = __floats2bfloat162_rn(f[8 + 2 * i], f[8 + 2 * i + 1]);
            }
            uint4* dst4 = reinterpret_cast<uint4*>(gate_bf16 + off);
            dst4[0] = out0;
            dst4[1] = out1;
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
    st_cs_u4(a_q + static_cast<size_t>(m) * K + col, make_uint4(w[0], w[1], w[2], w[3]));
    if (half == 0) {
        st_cs_u8(&a_sf[sf_swizzle_idx(m, kb, k_blk_pad)], static_cast<uint8_t>(sf));
    }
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
    st_cs_u4(a_q + static_cast<size_t>(m) * K + col, make_uint4(w[0], w[1], w[2], w[3]));
    if (half == 0) {
        st_cs_u8(a_sf + static_cast<size_t>(m) * k_blks + kb, static_cast<uint8_t>(sf));
    }
}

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
            if (bm + r < M) cp_async16(&sm_a[st][r][sc], a_q + static_cast<size_t>(bm + r) * K + kb + c16);
            else *reinterpret_cast<uint4*>(&sm_a[st][r][sc]) = make_uint4(0u, 0u, 0u, 0u);
            cp_async16(&sm_b[st][r][sc], w_q + static_cast<size_t>(bn + r) * K + kb + c16);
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
                ldm_x4(b0[np * 2], b1[np * 2], b0[np * 2 + 1], b1[np * 2 + 1], &sm_b[st][br][bc]);
            }
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int ar = wm * 64 + mi * 16 + (lane & 15);
                const int ac = (koff + ((lane >> 4) << 4)) ^ ((ar & 3) << 4);
                uint32_t a0, a1, a2, a3;
                ldm_x4(a0, a1, a2, a3, &sm_a[st][ar][ac]);
                const uint32_t sfa = (ks == 0) ? (sfa_both[mi] & 0xFFu) : (sfa_both[mi] >> 8);
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    mma_mxf8(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                             a0, a1, a2, a3, b0[ni], b1[ni], sfa, sfb);
                }
            }
        }
        __syncthreads();
    }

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
                constexpr double kInvTwoPi = 0.15915494309189533577;
                constexpr double kTwoPi    = 6.28318530717958647693;
                float s0, c0, s1, c1;
                const double a0 = static_cast<double>(fp0 * fq[ni]);
                const double a1 = static_cast<double>(fp1 * fq[ni]);
                __sincosf(static_cast<float>(a0 - rint(a0 * kInvTwoPi) * kTwoPi), &s0, &c0);
                __sincosf(static_cast<float>(a1 - rint(a1 * kInvTwoPi) * kTwoPi), &s1, &c1);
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
            st_cs_u4(q_out + static_cast<size_t>(bm + r) * N + bn + c16, *reinterpret_cast<const uint4*>(&sm_q[r][c16]));
        }
    }
    if (t < BM && bm + t < M) {
        st_cs_u32(q_sf_out + static_cast<size_t>(bm + t) * (N >> 5) + (bn >> 5), *reinterpret_cast<const uint32_t*>(&sm_s[t][0]));
    }
}

__global__ __launch_bounds__(256)
void mxfp8_wo_a_to_mxfp8_swz_3stage_kernel(
    const uint8_t* __restrict__ a_q_base,
    const uint8_t* __restrict__ a_sf_base,
    const uint8_t* __restrict__ w_q_base,
    const uint8_t* __restrict__ w_sf_base,
    uint8_t* __restrict__ y_q_out,
    uint8_t* __restrict__ y_sf_swz_out,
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
    uint8_t (*sm_a)[BM][64]   = reinterpret_cast<uint8_t (*)[BM][64]>(dyn);
    uint8_t (*sm_b)[BN][64]   = reinterpret_cast<uint8_t (*)[BN][64]>(dyn + STAGES * BM * 64);
    uint32_t (*sm_as)[BM]     = reinterpret_cast<uint32_t (*)[BM]>(dyn + STAGES * (BM + BN) * 64);
    uint8_t (*sm_bs_all)[128] = reinterpret_cast<uint8_t (*)[128]>(dyn + STAGES * (BM + BN) * 64 + 2 * BM * 4);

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
            if (bm + r < M) cp_async16(&sm_a[st][r][sc], a_q + static_cast<size_t>(bm + r) * K_g + kb + c16);
            else *reinterpret_cast<uint4*>(&sm_a[st][r][sc]) = make_uint4(0u, 0u, 0u, 0u);
            cp_async16(&sm_b[st][r][sc], w_q + static_cast<size_t>(bn + r) * K_g + kb + c16);
        }
        if ((ki & 1) == 0 && t < BM) {
            const int pair_st = (ki >> 1) & 1;
            const size_t tile_k = static_cast<size_t>(ki >> 1);
            if (bm + t < M) {
                cp_async4(&sm_as[pair_st][t], a_sf + ((a_sf_tile_row + tile_k) << 9) + t_sf_in_tile);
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
        if (ki + 1 < k_iters) { issue(st ^ 1, ki + 1); asm volatile("cp.async.wait_group 1;\n"); }
        else { asm volatile("cp.async.wait_group 0;\n"); }
        __syncthreads();
        const uint32_t sfb_both = (k_blks <= 128)
            ? static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sm_bs_all[wn][ki << 1]))
            : static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(w_sf + static_cast<size_t>((bn >> 5) + wn) * k_blks + (ki << 1))));
        const uint32_t sfb0 = sfb_both & 0xFFu;
        const uint32_t sfb1 = sfb_both >> 8;
        const int pair_st = (ki >> 1) & 1;
        const int as_sh = (ki & 1) << 4;
        uint32_t sfa_row[4];
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int as_r = wm * 64 + mi * 16 + group + ((tid4 & 1) << 3);
            sfa_row[mi] = sm_as[pair_st][as_r];
        }
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int koff = ks << 5;
            const uint32_t sfb = (ks == 0) ? sfb0 : sfb1;
            const int sfa_sh = as_sh + (ks << 3);
            uint32_t b0[4], b1[4];
            #pragma unroll
            for (int np = 0; np < 2; ++np) {
                const int br = wn * 32 + np * 16 + (lane & 7) + ((lane >> 4) << 3);
                const int bc = (koff + (((lane >> 3) & 1) << 4)) ^ ((br & 3) << 4);
                ldm_x4(b0[np * 2], b1[np * 2], b0[np * 2 + 1], b1[np * 2 + 1], &sm_b[st][br][bc]);
            }
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int ar = wm * 64 + mi * 16 + (lane & 15);
                const int ac = (koff + ((lane >> 4) << 4)) ^ ((ar & 3) << 4);
                uint32_t a0, a1, a2, a3;
                ldm_x4(a0, a1, a2, a3, &sm_a[st][ar][ac]);
                const uint32_t sfa = (sfa_row[mi] >> sfa_sh) & 0xFFu;
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    mma_mxf8(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                             a0, a1, a2, a3, b0[ni], b1[ni], sfa, sfb);
                }
            }
        }
        __syncthreads();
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
    const int y_stride = G * N_g;
    const int y_col_base = g * N_g + bn;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        int idx = t + p * 256, r = idx >> 3, c16 = (idx & 7) << 4;
        if (bm + r < M) {
            st_cs_u4(y_q_out + static_cast<size_t>(bm + r) * y_stride + y_col_base + c16, *reinterpret_cast<const uint4*>(&sm_q[r][c16]));
        }
    }
    if (t < 128) {
        const int r_mod = t >> 2, r_grp = t & 3;
        const int row_in_tile = (r_grp << 5) + r_mod;
        const size_t tile_k = static_cast<size_t>(y_col_base >> 7);
        const size_t out_k_tiles = static_cast<size_t>(y_stride >> 7);
        uint32_t sf4 = (bm + row_in_tile < M) ? *reinterpret_cast<const uint32_t*>(&sm_s[row_in_tile][0]) : 0x7F7F7F7Fu;
        st_cs_u32(y_sf_swz_out + (((static_cast<size_t>(tm) * out_k_tiles) + tile_k) << 9) + static_cast<size_t>(t) * 4u, sf4);
    }
}

struct SwzWsfCacheKey {
    const uint8_t* ptr;
    int N;
    int K;
    bool operator==(const SwzWsfCacheKey& o) const {
        return ptr == o.ptr && N == o.N && K == o.K;
    }
};

struct SwzWsfCacheKeyHash {
    size_t operator()(const SwzWsfCacheKey& k) const {
        size_t h = std::hash<const void*>{}(k.ptr);
        h ^= static_cast<size_t>(k.N) * 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(k.K) * 0xBF58476D1CE4E5B9ULL + (h << 6) + (h >> 2);
        return h;
    }
};

static const void* get_or_expand_w_sf(
    const uint8_t* w_scale_blk32, int N, int K, cudaStream_t stream
) {
    const int k_blk = K >> 5;
    const int k_blk_pad = (k_blk + 3) & ~3;
    const int n_pad = (N + 127) & ~127;
    const size_t w_sf_bytes = static_cast<size_t>(n_pad) * k_blk_pad;
    const SwzWsfCacheKey key{w_scale_blk32, N, K};

    static std::mutex g_wsf_mu;
    static std::unordered_map<SwzWsfCacheKey, uint8_t*, SwzWsfCacheKeyHash> g_wsf_cache;
    {
        std::lock_guard<std::mutex> lk(g_wsf_mu);
        auto it = g_wsf_cache.find(key);
        if (it != g_wsf_cache.end()) {
            return it->second;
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
            auto ins = g_wsf_cache.emplace(key, dev_buf);
            if (!ins.second) {
                cudaFree(dev_buf);
                return ins.first->second;
            }
            return dev_buf;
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

} // namespace naizi_lt

using namespace naizi_lt;

extern "C" int naizi_fp8_block32_mxfp8_prewarm_decode(int max_m, int max_n, int max_k) {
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
    const int ms[7] = {96, 112, 128, 144, 160, 176, 192};
    const int shapes[6][3] = {
        {1280, 5120, 1280},
        {512,  5120, 512},
        {8192, 1280, 8192},
        {4096, 1280, 4096},
        {1024, 4096, 2048},
        {5120, 2048, 5120},
    };
    cublasLtMatrixLayout_t layA, layB, layD;
    cublasLtMatmulAlgo_t algo;
    for (int mi = 0; mi < 7; ++mi) {
        for (int si = 0; si < 6; ++si) {
            bool cached = false;
            bool ok = g_ctx.find_or_tune_plan(
                ms[mi], shapes[si][0], shapes[si][1], shapes[si][2],
                g_ctx.desc_fp8, g_ctx.d_a_q, g_ctx.d_a_q, g_ctx.d_y_tmp,
                nullptr, layA, layB, layD, algo, cached
            );
            if (ok && !cached) {
                cublasLtMatrixLayoutDestroy(layA);
                cublasLtMatrixLayoutDestroy(layB);
                cublasLtMatrixLayoutDestroy(layD);
            }
        }
    }
    g_decode_lt_prewarmed = true;
    return 0;
}

extern "C" int naizi_fp8_block32_mxfp8_prewarm_prefill_sp4(cudaStream_t stream) {
    cudaError_t err = g_ctx.ensure_init();
    if (err != cudaSuccess) return static_cast<int>(err);
    const int max_m = 8192, max_n = 32768, max_k = 8192;
    const int k_blk_pad = ((max_k >> 5) + 3) & ~3;
    const int m_pad = (max_m + 127) & ~127;
    const int n_pad = (max_n + 127) & ~127;
    err = g_ctx.ensure_buf(g_ctx.d_a_q,  g_ctx.a_q_cap,  static_cast<size_t>(max_m) * max_k);          if (err != cudaSuccess) return static_cast<int>(err);
    err = g_ctx.ensure_buf(g_ctx.d_a_sf, g_ctx.a_sf_cap, static_cast<size_t>(m_pad) * k_blk_pad);      if (err != cudaSuccess) return static_cast<int>(err);
    err = g_ctx.ensure_buf(g_ctx.d_w_sf, g_ctx.w_sf_cap, static_cast<size_t>(n_pad) * k_blk_pad);      if (err != cudaSuccess) return static_cast<int>(err);
    void* d_tmp_w = nullptr;
    void* d_tmp_y = nullptr;
    const size_t tmp_w_bytes = static_cast<size_t>(25600) * 6144ull;
    const size_t tmp_y_bytes = static_cast<size_t>(max_m) * 32768ull * 2ull;
    err = cudaMalloc(&d_tmp_w, tmp_w_bytes);
    if (err != cudaSuccess) return static_cast<int>(err);
    err = cudaMalloc(&d_tmp_y, tmp_y_bytes);
    if (err != cudaSuccess) { cudaFree(d_tmp_w); return static_cast<int>(err); }
    cudaMemsetAsync(g_ctx.d_a_q,  0,    static_cast<size_t>(max_m) * max_k, stream);
    cudaMemsetAsync(g_ctx.d_a_sf, 0x7F, static_cast<size_t>(m_pad) * k_blk_pad, stream);
    cudaMemsetAsync(g_ctx.d_w_sf, 0x7F, static_cast<size_t>(n_pad) * k_blk_pad, stream);
    cudaMemsetAsync(d_tmp_w,      0,    tmp_w_bytes, stream);
    const void* w_sf = g_ctx.d_w_sf;
    const void* a_sf = g_ctx.d_a_sf;
    cublasLtMatmulDescSetAttribute(g_ctx.desc_fp8, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &w_sf, sizeof(w_sf));
    cublasLtMatmulDescSetAttribute(g_ctx.desc_fp8, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &a_sf, sizeof(a_sf));
    const int ms[6] = {8192, 4096, 3840, 2048, 1024, 512};
    const int shapes[12][3] = {
        {1280,  5120, 1280},
        {512,   5120, 512},
        {8192,  1280, 8192},
        {32768, 1280, 32768},
        {4096,  1280, 4096},
        {1024,  4096, 1024},
        {5120,  4096, 5120},
        {5120,  8192, 5120},
        {25600, 6144, 25600},
        {10240, 1280, 10240},
        {2304,  5120, 2304},
        {5120,  2304, 5120},
    };
    cublasLtMatrixLayout_t layA, layB, layD;
    cublasLtMatmulAlgo_t algo;
    for (int mi = 0; mi < 6; ++mi) {
        for (int si = 0; si < 12; ++si) {
            bool cached = false;
            bool ok = g_ctx.find_or_tune_plan(
                ms[mi], shapes[si][0], shapes[si][1], shapes[si][2],
                g_ctx.desc_fp8, d_tmp_w, g_ctx.d_a_q, d_tmp_y,
                stream, layA, layB, layD, algo, cached
            );
            if (ok && !cached) {
                cublasLtMatrixLayoutDestroy(layA);
                cublasLtMatrixLayoutDestroy(layB);
                cublasLtMatrixLayoutDestroy(layD);
            }
        }
    }
    cudaStreamSynchronize(stream);
    cudaFree(d_tmp_y);
    cudaFree(d_tmp_w);
    return 0;
}

extern "C" int naizi_fp8_block32_mxfp8_prewarm_prefill_tp2(cudaStream_t stream) {
    cudaError_t err = g_ctx.ensure_init();
    if (err != cudaSuccess) return static_cast<int>(err);
    std::lock_guard<std::mutex> desc_lk(g_ctx.desc_mu);
    const int max_m = 8192, max_n = 25600, max_k = 6144;
    const int k_blk_pad = ((max_k >> 5) + 3) & ~3;
    const int m_pad = (max_m + 127) & ~127;
    const int n_pad = (max_n + 127) & ~127;
    err = g_ctx.ensure_buf(g_ctx.d_a_q,  g_ctx.a_q_cap,  static_cast<size_t>(max_m) * max_k);          if (err != cudaSuccess) return static_cast<int>(err);
    err = g_ctx.ensure_buf(g_ctx.d_a_sf, g_ctx.a_sf_cap, static_cast<size_t>(m_pad) * k_blk_pad);      if (err != cudaSuccess) return static_cast<int>(err);
    err = g_ctx.ensure_buf(g_ctx.d_w_sf, g_ctx.w_sf_cap, static_cast<size_t>(n_pad) * k_blk_pad);      if (err != cudaSuccess) return static_cast<int>(err);
    void* d_tmp_w = nullptr;
    void* d_tmp_y = nullptr;
    const size_t tmp_w_bytes = static_cast<size_t>(25600) * 6144ull;
    const size_t tmp_y_bytes = static_cast<size_t>(max_m) * 25600ull * 2ull;
    err = cudaMalloc(&d_tmp_w, tmp_w_bytes);
    if (err != cudaSuccess) { (void)cudaGetLastError(); return 0; }
    err = cudaMalloc(&d_tmp_y, tmp_y_bytes);
    if (err != cudaSuccess) { (void)cudaGetLastError(); cudaFree(d_tmp_w); return 0; }
    cudaMemsetAsync(g_ctx.d_a_q,  0,    static_cast<size_t>(max_m) * max_k, stream);
    cudaMemsetAsync(g_ctx.d_a_sf, 0x7F, static_cast<size_t>(m_pad) * k_blk_pad, stream);
    cudaMemsetAsync(g_ctx.d_w_sf, 0x7F, static_cast<size_t>(n_pad) * k_blk_pad, stream);
    cudaMemsetAsync(d_tmp_w,      0,    tmp_w_bytes, stream);
    const void* w_sf = g_ctx.d_w_sf;
    const void* a_sf = g_ctx.d_a_sf;
    cublasLtMatmulDescSetAttribute(g_ctx.desc_fp8, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &w_sf, sizeof(w_sf));
    cublasLtMatmulDescSetAttribute(g_ctx.desc_fp8, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &a_sf, sizeof(a_sf));
    const int ms[3] = {8192, 4096, 2048};
    const int shapes[2][3] = {
        {25600, 6144, 25600},
        {16384, 1280, 16384},
    };
    cublasLtMatrixLayout_t layA, layB, layD;
    cublasLtMatmulAlgo_t algo;
    for (int mi = 0; mi < 3; ++mi) {
        for (int si = 0; si < 2; ++si) {
            bool cached = false;
            bool ok = g_ctx.find_or_tune_plan(
                ms[mi], shapes[si][0], shapes[si][1], shapes[si][2],
                g_ctx.desc_fp8, d_tmp_w, g_ctx.d_a_q, d_tmp_y,
                stream, layA, layB, layD, algo, cached
            );
            if (ok && !cached) {
                cublasLtMatrixLayoutDestroy(layA);
                cublasLtMatrixLayoutDestroy(layB);
                cublasLtMatrixLayoutDestroy(layD);
            }
        }
    }
    cudaStreamSynchronize(stream);
    cudaFree(d_tmp_y);
    cudaFree(d_tmp_w);
    return 0;
}

extern "C" int naizi_fp8_block32_mxfp8_precache_wsf(
    const uint8_t* w_scale_blk32, int N, int K, cudaStream_t stream
) {
    if (!w_scale_blk32 || N <= 0 || K <= 0 || (N & 127) != 0 || (K & 127) != 0) return 0;
    cudaError_t err = g_ctx.ensure_init();
    if (err != cudaSuccess) return static_cast<int>(err);
    const void* p = get_or_expand_w_sf(w_scale_blk32, N, K, stream);
    return p ? 0 : static_cast<int>(cudaErrorMemoryAllocation);
}

extern "C" int naizi_fp8_block32_mxfp8_linear_bf16(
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
        err = run_cublaslt_mxfp8_strided(
            w_fp8, w_sf_ptr, g_ctx.d_a_q, g_ctx.d_a_sf,
            y_bf16, M_main, N, K, N, stream
        );
        if (err != cudaSuccess) return err;
    }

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
        err = run_cublaslt_mxfp8_strided(
            w_fp8, w_sf_ptr, g_ctx.d_a_q, g_ctx.d_a_sf,
            g_ctx.d_y_tmp, M_tail_eff, N, K, N, stream
        );
        if (err != cudaSuccess) return err;
        __nv_bfloat16* y_tail = reinterpret_cast<__nv_bfloat16*>(y_bf16) + static_cast<size_t>(M_main) * N;
        err = cudaMemcpyAsync(y_tail, g_ctx.d_y_tmp, static_cast<size_t>(M_rem) * N * 2, cudaMemcpyDeviceToDevice, stream);
        if (err != cudaSuccess) return err;
    }
    return 0;
}

extern "C" int naizi_fp8_block32_mxfp8_dual_linear_bf16(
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
    err = g_ctx.ensure_buf(g_ctx.d_a_q,  g_ctx.a_q_cap,  static_cast<size_t>(M) * K);             if (err != cudaSuccess) return err;
    err = g_ctx.ensure_buf(g_ctx.d_a_sf, g_ctx.a_sf_cap, static_cast<size_t>(m_pad) * k_blk_pad); if (err != cudaSuccess) return err;

    int q_blks = ((M * k_blks) + 127) >> 7;
    quant_bf16_to_mxfp8_cublaslt_kernel<<<q_blks, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16),
        reinterpret_cast<uint8_t*>(g_ctx.d_a_q), reinterpret_cast<uint8_t*>(g_ctx.d_a_sf),
        M, M, K, K, k_blk_pad
    );
    {
        const void* w1_sf = get_or_expand_w_sf(s1_blk32, N1, K, stream);
        if (!w1_sf) return cudaErrorMemoryAllocation;
        err = run_cublaslt_mxfp8_strided(
            w1_fp8, w1_sf, g_ctx.d_a_q, g_ctx.d_a_sf, y1_bf16, M, N1, K, N1, stream
        );
        if (err != cudaSuccess) return err;
    }
    {
        const void* w2_sf = get_or_expand_w_sf(s2_blk32, N2, K, stream);
        if (!w2_sf) return cudaErrorMemoryAllocation;
        err = run_cublaslt_mxfp8_strided(
            w2_fp8, w2_sf, g_ctx.d_a_q, g_ctx.d_a_sf, y2_bf16, M, N2, K, N2, stream
        );
        if (err != cudaSuccess) return err;
    }
    return 0;
}

extern "C" int naizi_fp8_block32_mxfp8_dual_linear_prequant_bf16(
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
        err = run_cublaslt_mxfp8_strided(
            w1_fp8, w1_sf, a_q, a_sf_swz, y1_bf16, M, N1, K, N1, stream
        );
        if (err != cudaSuccess) return err;
    }
    {
        const void* w2_sf = get_or_expand_w_sf(s2_blk32, N2, K, stream);
        if (!w2_sf) return cudaErrorMemoryAllocation;
        err = run_cublaslt_mxfp8_strided(
            w2_fp8, w2_sf, a_q, a_sf_swz, y2_bf16, M, N2, K, N2, stream
        );
        if (err != cudaSuccess) return err;
    }
    return 0;
}

extern "C" int naizi_fp8_block32_mxfp8_swiglu_w2_bf16(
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
    swiglu_bf16_to_mxfp8_cublaslt_kernel<false><<<q_blks, 256, 0, stream>>>(
        const_cast<__nv_bfloat16*>(reinterpret_cast<const __nv_bfloat16*>(gate_bf16)),
        reinterpret_cast<const __nv_bfloat16*>(up_bf16),
        reinterpret_cast<uint8_t*>(g_ctx.d_a_q), reinterpret_cast<uint8_t*>(g_ctx.d_a_sf),
        M, M, K, k_blk_pad, swiglu_limit
    );
    err = run_cublaslt_mxfp8_strided(
        w2_fp8, w2_sf, g_ctx.d_a_q, g_ctx.d_a_sf, y_bf16, M, N, K, N, stream
    );
    return (err == cudaSuccess) ? 0 : err;
}

extern "C" int naizi_fp8_block32_mxfp8_swiglu_w2_bf16_keep_act(
    void* gate_bf16_inout,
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
    swiglu_bf16_to_mxfp8_cublaslt_kernel<true><<<q_blks, 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(gate_bf16_inout),
        reinterpret_cast<const __nv_bfloat16*>(up_bf16),
        reinterpret_cast<uint8_t*>(g_ctx.d_a_q), reinterpret_cast<uint8_t*>(g_ctx.d_a_sf),
        M, M, K, k_blk_pad, swiglu_limit
    );
    err = run_cublaslt_mxfp8_strided(
        w2_fp8, w2_sf, g_ctx.d_a_q, g_ctx.d_a_sf, y_bf16, M, N, K, N, stream
    );
    return (err == cudaSuccess) ? 0 : err;
}

extern "C" int naizi_fp8_block32_mxfp8_grouped_wo_a_prequant_bf16(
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
        err = run_cublaslt_mxfp8_strided(
            wg, wg_sf,
            aq_base + static_cast<size_t>(g) * aq_g_bytes,
            asf_base + static_cast<size_t>(g) * asf_g_bytes,
            y_base + static_cast<size_t>(g) * N_g, M, N_g, K_g, y_stride, stream
        );
        if (err != cudaSuccess) return err;
    }
    return 0;
}

extern "C" int naizi_fp8_block32_mxfp8_wqb_rope_to_mxfp8(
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

extern "C" int naizi_fp8_block32_mxfp8_grouped_wo_a_to_wo_b_bf16(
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
    err = g_ctx.ensure_buf(g_ctx.d_a_q,  g_ctx.a_q_cap,  static_cast<size_t>(M) * K_b);            if (err != cudaSuccess) return err;
    err = g_ctx.ensure_buf(g_ctx.d_a_sf, g_ctx.a_sf_cap, static_cast<size_t>(m_pad) * kb_blk_pad); if (err != cudaSuccess) return err;

    static bool woa_smem_cfg = false;
    constexpr int kSmem = 2 * (128 + 128) * 64 + 2 * 128 * 4 + 4 * 128;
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
    err = run_cublaslt_mxfp8_strided(
        wob_fp8, wob_sf, g_ctx.d_a_q, g_ctx.d_a_sf,
        y_bf16, M, N_b, K_b, N_b, stream
    );
    return (err == cudaSuccess) ? 0 : err;
}

extern "C" int naizi_fp8_block32_mxfp8_grouped_wo_a_bf16(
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
    err = g_ctx.ensure_buf(g_ctx.d_a_q,  g_ctx.a_q_cap,  static_cast<size_t>(M) * K_g);            if (err != cudaSuccess) return err;
    err = g_ctx.ensure_buf(g_ctx.d_a_sf, g_ctx.a_sf_cap, static_cast<size_t>(m_pad) * k_blk_pad);  if (err != cudaSuccess) return err;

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
        err = run_cublaslt_mxfp8_strided(
            wg, wg_sf, g_ctx.d_a_q, g_ctx.d_a_sf,
            y_base + static_cast<size_t>(g) * N_g, M, N_g, K_g, y_stride, stream
        );
        if (err != cudaSuccess) return err;
    }
    return 0;
}

__global__ void naizi_combine_f32_bf16_kernel(
    const float* __restrict__ routed,
    const __nv_bfloat16* __restrict__ shared,
    __nv_bfloat16* __restrict__ out,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = routed[i];
    if (shared) v += __bfloat162float(shared[i]);
    out[i] = __float2bfloat16(v);
}

extern "C" int naizi_combine_f32_bf16_to_bf16(
    const float* routed_f32,
    const void* shared_bf16,
    void* out_bf16,
    int num_elems,
    cudaStream_t stream
) {
    if (num_elems <= 0) return 0;
    naizi_combine_f32_bf16_kernel<<<(num_elems + 255) / 256, 256, 0, stream>>>(
        routed_f32,
        reinterpret_cast<const __nv_bfloat16*>(shared_bf16),
        reinterpret_cast<__nv_bfloat16*>(out_bf16),
        num_elems
    );
    return static_cast<int>(cudaGetLastError());
}

__global__ void naizi_add_bf16_inplace_kernel(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ src,
    int n
) {
    int i2 = blockIdx.x * blockDim.x + threadIdx.x;
    int idx = i2 * 2;
    if (idx + 1 < n) {
        __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(dst + idx);
        __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(src + idx);
        float2 fa = __bfloat1622float2(a);
        float2 fb = __bfloat1622float2(b);
        *reinterpret_cast<__nv_bfloat162*>(dst + idx) = __floats2bfloat162_rn(fa.x + fb.x, fa.y + fb.y);
    } else if (idx < n) {
        dst[idx] = __float2bfloat16(__bfloat162float(dst[idx]) + __bfloat162float(src[idx]));
    }
}

extern "C" int naizi_add_bf16_inplace(
    void* dst_bf16,
    const void* src_bf16,
    int num_elems,
    cudaStream_t stream
) {
    if (num_elems <= 0) return 0;
    int pairs = (num_elems + 1) / 2;
    naizi_add_bf16_inplace_kernel<<<(pairs + 255) / 256, 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(dst_bf16),
        reinterpret_cast<const __nv_bfloat16*>(src_bf16),
        num_elems
    );
    return static_cast<int>(cudaGetLastError());
}

extern "C" int naizi_set_l2_persist_window(
    cudaStream_t stream,
    void* base_ptr,
    size_t num_bytes,
    float hit_ratio
) {
    int max_persist = 0;
    if (cudaDeviceGetAttribute(&max_persist, cudaDevAttrMaxPersistingL2CacheSize, 0) != cudaSuccess || max_persist <= 0) {
        return 0;
    }
    cudaStreamAttrValue attr{};
    if (!base_ptr || num_bytes == 0 || hit_ratio <= 0.0f) {
        attr.accessPolicyWindow.num_bytes = 0;
        cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
        return 0;
    }
    size_t cap = static_cast<size_t>(max_persist);
    size_t req_mb = 0;
    if (const char* env_mb = getenv("NAIZI_L2_PERSIST_MB")) {
        int parsed = atoi(env_mb);
        if (parsed > 0) req_mb = static_cast<size_t>(parsed);
    }
    if (req_mb == 0) return 0;
    size_t target = req_mb * 1024ull * 1024ull;
    if (target > cap) target = cap;
    cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, target);
    size_t win_bytes = (num_bytes > target) ? target : num_bytes;
    attr.accessPolicyWindow.base_ptr = base_ptr;
    attr.accessPolicyWindow.num_bytes = win_bytes;
    attr.accessPolicyWindow.hitRatio = (hit_ratio > 1.0f) ? 1.0f : hit_ratio;
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
    return static_cast<int>(cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr));
}
