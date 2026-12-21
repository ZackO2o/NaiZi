# NaiZi v1.0.0 — System & Kernel Architecture

**NaiZi** is a dedicated **Pure Rust + CUDA `sm_121a`** distributed inference engine engineered for **2× GB10 Grace-Blackwell Unified Memory Architecture (UMA)** nodes interconnected by **Dual-Rail 200GbE (400GbE aggregate) ConnectX-7 RoCEv2**.

---

## 1. Target Hardware & Verified Model Weights

- **Target Model Weights (Zero Modification)**:
  - **Quantized Backbone (`198.24 GiB`, 41 shards)**: [`Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw) (`exl3` v1.7.1, `2.92 bpw` backbone, `6 bpw` `lm_head`, `mul1` codebook; `40L`, `H=5120`, `V=129,280`, `384` routed MoE experts Top-6 + `1` shared, `kv_source=[2,8,14,20]`, `index_source=[2,8,14,20,24,28,32,36]`, `candidate_source=20`, `SWA=128`, `hc_mult=4` Sinkhorn-20, `1,048,576` context YaRN 16×, `3`-layer DSpark, bundled lossless 32L BF16 ViT + 3×3 Aligner).
  - **Lossless Conditional Engram (`189.0 GiB`, 2 shards)**: [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (`model-00047-of-00048.safetensors` + `model-00048-of-00048.safetensors`, `engram_layer_ids=[1, 14]`, `384M` rows/layer, Block-32 FP8 streamed via `O_DIRECT` + 4-ring `io_uring` on Node 0; **0 GiB local disk on Node 1**).
- **Compute**: 2× GB10 (`sm_121a`, 48 SMs / 6,144 CUDA cores, 5th-gen Tensor Cores, 3003 MHz max; 20-core Grace ARM: 10× Cortex-X925 @ 3.9 GHz + 10× Cortex-A725 @ 2.8 GHz)
- **Unified Memory**: 2× 123.7 GiB OS-usable LPDDR5X-8533 (**247.4 GiB aggregate**, `263.8 GB/s` clean-L2 measured read peak per node → **`527.6 GB/s`** cluster effective)
- **Dual-Rail RoCEv2 Interconnect**:
  - Rail 0: PCIe Gen5 ×4, 200GbE RoCEv2 MTU 4096 (e.g., `10.10.1.1/30 ↔ 10.10.1.2/30`)
  - Rail 1: PCIe Gen5 ×4, 200GbE RoCEv2 MTU 4096 (e.g., `10.10.2.1/30 ↔ 10.10.2.2/30`)
- **Storage**: NVMe on Node 0 with Linux 64 KB page kernel; **Node 1 requires 0 GiB local model storage** via zero-disk RDMA weight streaming.

---

## 2. Core Architectural Components

### 2.1 Full-Symmetric TP2, SP=2 Replicated Attention & Zero-Disk Arena Streaming (`src/config.rs`, `src/loader.rs`, `src/engine.rs`)
- **Bit-Exact Symmetric TP2 Sharding**: Every split projection (`wq_b: 16384`, `wo_a: 4 slices`, `wo_b: 4096`, `shared MLP: 1152`, `384 routed experts × 1152`, `128 draft experts × 1152`, `lm_head: 64640`) aligns cleanly to 128-dim Hadamard blocks, eliminating MoE straggler variance across nodes.
- **SP=2 Replicated 64-Head Attention (`NAIZI_SP2_ATTN=1`, `+1.45 GiB/node`)**: Replicates peer attention projections (`wq_b`, `attn_sink`, `wo_a`, `wo_b`) across both nodes so each node runs full 64-head attention over its local half-chunk with zero `d_qr` AllGather, zero `d_topk_kv` AllGather, and zero Attention RDMA ReduceScatter — synchronizing only a `128 KiB` (`4 µs`) SWA-128 boundary followed by local `LocalMode` fused `mHC Post + Sinkhorn-20 + Next Pre`.
- **Single-Slab `GpuArena`**: Allocates one contiguous slab per layer to prevent 2 MiB UMA page fragmentation, streaming Node 1's pre-sharded slabs directly over 200GbE at startup and immediately releasing OS page cache via `posix_fadvise(POSIX_FADV_DONTNEED)`.
- **Optional Asymmetric PP2 Mode (`--parallel pp2`)**: Supports 20L + 20L pipeline sharding across the natural Layer-20 KV-source boundary with double-buffered micro-batching.

### 2.2 Blackwell `sm_121a` Decode & Prefill Compute (`cuda/naizi_exl3_sm121.cu`, `cuda/naizi_exl3_blackwell_prefill.cu`)
- **3-Stage Ring-Buffered `cp.async` Decode Kernels (`785/785 STACK:0`)**:
  - Exact 48-SM multiples (`140 / 144 / 192 / 240 / 432 CTAs`) with union SMEM (`5 CTAs/SM`), `L2::evict_first` weight streaming (`cp_async_16b_w`) across single-pass decode kernels, and Blackwell hardware Programmatic Dependent Launch (`cudaLaunchKernelEx` + `cudaLaunchAttributeProgrammaticStreamSerialization=1`).
  - Achieves **`252.0 GB/s`** (`95.5%` of measured GB10 peak) on 6.0bpw TP2 `lm_head` (`M=6`) and cosine parity `1.0000000` across all quantization bitrates (`2.5–6.0 bpw`).
- **Block-Scaled MXFP8 / NVFP4 Hybrid Prefill (`NAIZI_PREFILL_PREC=hybrid`, `--max-chunk 16384`)**:
  - Executes cached-layout Top-8 autotuned weight-folded post-Hadamard `cuBLASLt 13.8` `NVFP4` (`VEC16_UE4M3`, `kNvf4ScaleA=64, kNvf4ScaleW=8`, 4×8 MiB PDL ring) on dense projections, lossless `MXFP8` on `shared_mlp`, and **In-CTA Fused EXL3 `W1+W3+SwiGLU+PreHad+MXFP8`** (`BK=128`, `REG:119–125, STACK:0`, 2 CTAs/SM) on routed MoE.
  - **Layer-20 KV Compaction**: Intermediate chunks short-circuit after Layer 20 commits global `comp_kv` and `index_k`, while final/checkpoint chunks compact the tail cleanly to the exact SWA-128 boundary.

### 2.3 Fused CSA2 Attention & 500-TFLOPS MXFP4 Paged Indexer (`cuda/naizi_csa2_attn.cu`)
- **Physically Packed FP4 Paged Global KV Pool**: Stores `comp_kv` in `288 B/vec` (`256 B` E2M1 + `32 B` Block-16 E4M3, `3.56×` smaller than BF16) and `index_k` in `68 B/vec` (`64 B` E2M1 + `4 B` Block-32 UE8M0, `3.76×` smaller), requiring only **`890 B/logical token` (`933.8 MiB/node` for 1M context across 5,372 pages)**.
- **Native MXFP4 Lightning Indexer (`REG:99 STACK:0`)**: Runs `sm_121a` `mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64` directly over paged 68 B `index_k`, paired with 3-pass 1024-bin order-preserving float radix Top-512 and 1-µs iota skip for short contexts.
- **Co-Resident SP=2 Fused CSA2-`wo_a` Tile Attention (`41.5 KiB`, `REG:128`, `STACK:0`, 2 CTAs/SM)**: Launches `dim3(2, M_eff)` dual-half 64-head MQA for 100% L2 KV reuse across both halves, fusing XOR-swizzled `ldmatrix.x4` QK, zero-shuffle `ldmatrix.m8n8.x4.trans` + 4×`__byte_perm` PV, Q-RoPE, and `wo_a` Pre-Hadamard + NVFP4 quantization.

### 2.4 Dual-Rail 400GbE ConnectX-7 RDMA & System-Scope UMA Coherence (`cuda/naizi_ibv_bridge.c`, `cuda/naizi_rdma_sync.cu`, `src/rdma.rs`)
- **Lock-Free Verbs Thread Domain (`ibv_alloc_td` + `ibv_create_qp_ex` / `ibv_wr_rdma_write_imm`, `inline=924`)**: Achieves **`10.35 µs`** `M=1` direct / **`10.38 µs`** CUDA-Graph AllReduce and **`18.61 GB/s`** dual-rail `M=512` AllReduce with unsignaled 31/32 TX and 32-WR batched RX.
- **Zero-Copy RDMA Slab (`160 MiB` inside `ibv_reg_mr` UMA)** + deferred-range MoE gather overlaps `my_half` gather behind the Dual-Rail 400GbE wire and eliminates `13.4 GB/chunk` staging copies.
- **System-Scope Grace-Blackwell DMA Coherence**: Uses `ld.acquire.sys.global.u32` / `st.release.sys.global.u32` fences and system-scope `ld.relaxed.sys.global.*` loads on ConnectX-7 UMA `rx_buf` (including small-packet argmax & DSpark Markov stages), delivering `16/16 = 100%` bit-exact `M=8` repeatability.
- **Atomic-Free Fused RDMA + mHC Sinkhorn-20 + Pre-RMSNorm (`STACK:0`)**: Uses 16-thread/token warp-register Sinkhorn-20, pre-packed MMA-native BF16 `hc_fn`, and zero-atomic fixed-order 8-warp reduction aliased onto dead `s_x` SMEM (`0 B` extra SMEM).

### 2.5 Native Block-32 FP8 189 GiB Engram Subsystem (`src/engram_uring.rs`, `cuda/naizi_fp8_sm80.cu`)
- **4-Ring Continuous Sliding-Window `io_uring + O_DIRECT` + `O(1)` CLOCK Hot Cache**: Streams cold n-gram lookups from the 189 GiB table on Node 0 with **0 bytes of Linux 64 KB page-cache bloat**, pinned to Grace performance cores `{3..6}` and overlapped in 3 phases behind Layer 0 and Layers 1–13 (`0 ms` Chunk-0 GPU bubble).
- **Replicated Full-K `[25600, 6144]` FP8 `engram.wkv`**: Eliminates `838.8 MB/chunk` of CX-7 AllReduce traffic and executes native `cvt.rn.f16x2.e4m3x2` + `L2::evict_first` + 4-stream fused gating.

### 2.6 `NaiZi-KVPool`: 3-Tier CoW Paged KV Hierarchy (`src/kv_store.rs`, `src/engine.rs`, `src/server.rs`)
- **L0 Zero-Copy CoW Paged FP4 Pool**: Reference-counted 512-vec global pages (`~0.03 ms` lockstep dual-rank CoW fork) with 128-aligned leader-follower prefix coalescing and non-destructive warm-slot fan-out (`10.6×` physical KV reduction on 16-agent 47K storms).
- **L2 16384-Slot Hash-Sharded One-Sided CX-7 RDMA Pool**: Shards 1 MiB fixed slabs across Node 0 (`512 MiB` local) and Node 1 (`4 GiB` remote, 0% remote CPU) using pinned UMA staging (`cudaHostRegisterMapped`) and ONE `STACK:0` 250 GB/s GPU gather/scatter kernel (`kv_paged_fp4_transfer_kernel`, **`0.637 ms`** average restore, `0xB5` dual-GPU completion barrier).
- **L3 `32 GiB` `O_DIRECT` NVMe Pool**: 24-bit logarithmic LFU counter with 1-minute decay demotes cold snapshots to `O_DIRECT` NVMe with zero page-cache pressure.

### 2.7 Native Multimodal Vision (`src/vision.rs`, `cuda/naizi_vision.cu`)
- **100% Lossless BF16 32-Layer ViT + 3×3 Aligner (`925.58 MiB`, Node 0 only)**: Pure Rust decoding (PNG/WebP/GIF/BMP + JPEG), 2D split-half RoPE, dual-rank `gate.bias_vl` MoE routing over RDMA, Engram visual-span masking, and Blackwell `mma.sync.aligned.m16n8k16` BF16→FP32 bidirectional FlashAttention-2 (`REG:128, STACK:0, SHARED:9.25 KiB`) encoding 1080p in **`1.28s`** and 4K posters in **`3.12s`**.

### 2.8 Determinism, Speculation, Automated SASS Gate & Production Server (`src/server.rs`, `cuda/naizi_dspark.cu`, `scripts/audit_sass.py`)
- **Atomic-Free Determinism & Stateless Gumbel-Max `seed`**: Eliminates MoE W2, RDMA+mHC, and cuBLASLt split-K atomics; uses stateless `(seed, abs_pos, token_id)` Gumbel-Max coupled speculative verification with `explicit_seed` fixed-`M` pinning.
- **KV-Source Protection & Decode/Prefill Routing Isolation**: Protects critical layers (`L0, L1, L14, L19, L38, L39`) at 100% Full Top-6 and isolates decode/DSpark verification (`M < 256`) from long-prefill entropy-adaptive Top-P (`min_k=3`).
- **Batched Speculative Decode (`C=1..16`)**: 3-layer DSpark draft engine with Block-32 FP4 L2-resident Markov head, dual-chain `CHAIN2`, `O(1)` 3/4-gram lookup (`165.3 tok/s`), adaptive draft horizon, GPU Top-64 logit reduction, and bounded LRU CUDA Graph cache (`GRAPH_CAP=64`).
- **Production HTTP/SSE Server**: OpenAI + Anthropic compatible (`64 MiB` body limit), interleaved prefill-decode scheduling, GB10-aware `/proc/meminfo` `max(MemAvailable, MemFree)` UMA admission control (`NAIZI_MIN_FREE_UMA_MIB=3072`), live `/health` ACPI thermal (`gpu_temp_c`, `uncore_temp_c`) & UMA telemetry, strict KV-exact thinking-budget & repetition-spiral guards, zero-leak UTF-8/stop-sequence streaming, and full multi-format tool parser (`<tool_call>`, spaced/unspaced DeepSeek DSML in direct & `<think>` modes, fenced JSON) with `tool_choice="none"` enforcement, HTTP `404` model validation, `reasoning_effort` auto-thinking, and `/v1/models` metadata.
- **Automated Zero-Spill Build Gate**: `scripts/audit_sass.py` verifies **`785/785` CUDA kernels `STACK:0 / LOCAL:0`** with `CUDA 13.4.92 + libcublasLt 13.8.0.4` (`BUILD_WARNINGS=0`).

---

## 3. Production Environment Tuning Reference

```bash
NAIZI_PREFILL_PREC=hybrid
NAIZI_SP2_ATTN=1
NAIZI_KV_L2_LOCAL_MIB=512
NAIZI_LAGGED_MHC=1
NAIZI_FUSE_MHC_SMALL=1
NAIZI_NARROW_DSPARK=0
NAIZI_EXPERT_TOPP=0.78
NAIZI_EXPERT_TOPP_PREFILL=0.68
NAIZI_EXPERT_TOPP_MIN_K=3
NAIZI_EXPERT_TOPP_MODE=energy
NAIZI_EXPERT_TOPP_LAYER_PROTECT=2
NAIZI_ENTROPY_TOPP_BOOST=0.16
NAIZI_ENTROPY_TOPP_THRESH=0.960
NAIZI_MIN_FREE_UMA_MIB=3072
```
