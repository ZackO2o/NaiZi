# NaiZi v1.1.0 — System & Kernel Architecture

**NaiZi** is a **100% Native Zero-Loss Pure Rust + Blackwell `sm_121a`** distributed inference engine engineered for **NVIDIA DGX Spark (GB10) Grace-Blackwell Unified Memory Architecture (UMA)** clusters interconnected by **ConnectX-7 RoCEv2** (`4× GB10` switchless `16× 200GbE` Ring-4 TP4 + SP4 flagship, plus unified TP1/TP2/PP2 support).

---

## 1. Target Hardware & Official Unmodified Weights

- **Target Model Weights (100% Unmodified Official Hugging Face `safetensors`, Zero Conversion)**:
  - **Repository**: [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)
  - **On-Disk Format**: Standard Hugging Face `config.json`, `tokenizer.json`, `model.safetensors.index.json`, and `*.safetensors` shards (no third-party containers or overlays).
  - **Precision Layout**: Native Block-32 **MXFP8** Attention & Shared MLP, Block-32 **MXFP4** 384-expert MoE, **BF16** Embeddings / Norms / LM Head, **`189.0 GiB`** lossless Block-32 FP8 Conditional Engram (`engram_layer_ids=[1, 14]`, `384M` rows/layer), and **`925.58 MiB`** lossless **BF16** 32-Layer ViT + 3×3 Aligner.
  - **Model Geometry**: `40L`, `H=5120`, `V=129,280`, `64` heads (`d=512`, `q_lora=1280`), `384` routed MoE experts (`inter=2304`, exact Full `top_k=6` + `1` shared), `kv_source=[2,8,14,20]`, `index_source=[2,8,14,20,24,28,32,36]`, `candidate_source=20`, `SWA=128`, `hc_mult=4` Sinkhorn-20, `1,048,576` context (YaRN 16×), `3`-layer D-Spark MTP.
- **Compute (`4× GB10` Flagship)**: `4×` Blackwell `sm_121a` (`48` SMs / `6,144` CUDA cores per node, 5th-gen Tensor Cores, 20-core Grace ARM CPU per node).
- **Unified Memory**: `4× 123.7 GiB` OS-usable LPDDR5X-8533 (**`~512 GiB` aggregate cluster UMA**).
- **ConnectX-7 RoCEv2 Interconnect**: Switchless `16× 200GbE` Ring-4 fabric (`MTU 9000`, PCIe `MaxReadReq 4096B`, auto-discovered HCAs & IPv4 RoCEv2 GIDs).

---

## 2. Core Architectural Components

### 2.1 10-Crate Pure-Rust Modular Workspace (`crates/`)
- **`naizi-core`**: Model configuration, BF16 math helpers, `ParallelMode` (`Tp1`, `Tp2`, `Tp4`, `Pp2`), N-rank topology descriptors, progressive `NaiziThermalBackoff`, and 12-path `FatalWatchdog` with atomic First-Fault CAS latching, fail-closed RDMA control poisoning, sticky `NaiziSlotQuarantine`, and `NaiziGraceWait`.
- **`naizi-guard`**: Strict OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`) and Anthropic (`/v1/messages`, `/v1/messages/count_tokens`) request & sampling-bound validators (`max_output_tokens=200000`, `HTTP 529` UMA OOM floor guard), RFC 8259 incremental JSON grammar FSM (`<think>` bypass), strictly monotonic thinking-budget & zero-alloc repetition-spiral guards (`should_break_repetition_loop`), and GB10 UMA/ACPI thermal admission control.
- **`naizi-vision`**: Pure-Rust `SOF0/1/2` Progressive JPEG (cached `idct_8x8`), PNG, WebP, GIF, BMP decoding, zero-copy `Arc<[u16]>` 128-bit content-hashed `VisionEmbedCache` with multimodal L1 KV prefix reuse across Chat, Responses, and Anthropic Messages, and SSRF IP-pinning guard.
- **`naizi-ffi`**: Checked `extern "C"` bindings for the unified `naizi_*` CUDA/RDMA ABI (`cuda/`), plus `NAIZI_STUB_FFI=1` GPU-less CI stub mode.
- **`naizi-fabric`**: Auto-GID ConnectX-7 discovery, magic-validated timeout-guarded TCP rendezvous (`NAIZI_RENDEZVOUS_TIMEOUT_SECS`) + `NaiziClusterDigest` config-hash helper, Dual-Rail & Ring-4 `libibverbs` transport orchestration with thermal-first deep-idle poller backoff (`NAIZI_RDMA_IDLE_MS`), and ARM NEON Ring-N host collectives.
- **`naizi-engram`**: Zero-page-cache `O_DIRECT` + 8-worker `io_uring` 189 GiB FP8 Engram streamer (pinned to Cortex-X925 cores `6..9, 16..19`, coordinator on core `15`) with scan-resistant `NaiziS3FifoCache` (`Small` 10% + `Main` 90% + `Ghost` promotion ring), strict `[0, vocab_size)` token-ID bounds sanitization (`sanitize_engram_token_id`), fail-closed `EngramIoFailure` watchdog integration, `NAIZI_ENGRAM_APST_MS=7` ms background APST keepalive, and bit-exact 3-bit packed in-RAM scales.
- **`naizi-kv`**: 3-tier hash-sharded KV pool (`L0` GPU paged FP4 CoW with transitive `slot_lineage` fault isolation; `L2` one-sided CX-7 RDMA RAM slabs; `L3` `O_DIRECT` NVMe `naizi_kv_l3.bin`).
- **`naizi-engine`**: Native `safetensors` memory-mapped loader (`loader.rs`, `loader_native.rs`), single-slab `GpuArena` with RAII `GpuScratch` lifetime management, modular `forward/{mod,attn,moe_sp4,moe_std}.rs` execution pipeline, certified BF16 LM-head rescoring (`NAIZI_CERT_HEAD`, `NAIZI_INTERVAL_CERT_HEAD`), `DsparkState`, drain-safe live LoRA hot-swap with `lora_epoch` KV isolation, N-rank coordinator/worker RPC, and slot-invariant `ctx_b=0..3` CUDA Graph prewarm.
- **`naizi-serve`**: Axum HTTP/SSE server with cooperative client-disconnect cancellation (`sse_tx.closed()`), modular `scheduler/{mod,admission,prefill,spec_planner,decode}.rs` featuring short-request Head-of-Line preemption at chunk boundaries (`rem <= 1024`), `NaiziBigSlotGuard` (`NAIZI_BIG_SLOTS=1`), `6 ms` burst prefix coalescing (`NAIZI_BURST_DEDUP_MS`), `NaiziSliceController` (`NAIZI_ADAPTIVE_SLICE`, `NAIZI_INTERLEAVE_ITL_MS=1350`, `NAIZI_MULTI_PREFILL_SLICE=16384`), opt-in dual-confidence prefix cutoff (`NAIZI_C1_DUAL_CUTOFF`, default `0`) & sibling fork planner, marginal-gain waterfill speculation, incremental Blumer Suffix Automaton (`NaiziSuffixIndex`), rejection-feedback hybrid speculation (`NAIZI_REJECT_FEEDBACK` + `NAIZI_SUFFIX_TAIL_EXT`), prompt-scoped lossless `SpecMem`, streaming & non-streaming DSML / hybrid Chinese `<｜调用｜>` `tool_calls` parser, and Prometheus `/metrics`.
- **`naizi-cli`**: Single zero-env binary (`probe | serve | worker | rank1 | bench`).

### 2.2 Native Block-32 MXFP8 / MXFP4 Blackwell `sm_121a` Compute (`cuda/sm121/*.cuh`, `cuda/naizi_mxfp4_sm121.cu`, `cuda/naizi_mxfp8_cublaslt.cu`)
- **Modular Header Decomposition (`cuda/sm121/`)**: Split cleanly into `primitives.cuh`, `mxfp8_linear.cuh`, `e4m3_pack.cuh`, `mxfp4_moe.cuh`, `lm_head.cuh`, and `c_api.cuh`, compiled via the `naizi_mxfp4_sm121.cu` translation unit.
- **Zero-Loss Precision Contract**:
  - Dense projections (`wq_a`, `wq_b`, `wk`, `wv`, `wo_a`, `wo_b`, `shared_mlp`) execute native Block-32 MXFP8 via mutex-guarded `cuBLASLt` descriptors / custom `sm_121a` Split-K kernels.
  - Routed 384-expert MoE runs native Block-32 MXFP4 weights against high-precision BF16/FP8 activations (`0%` FP4 activation quantization) with **100% Full Top-6 routing** (`cuda/naizi_norm_mhc_rope.cu`).
  - `lm_head` and norms stay in native BF16/FP32 with zero weight mutation (`M <= 192` 2-stage BF16-rescored certified head + opt-in Cauchy-Schwarz `NAIZI_INTERVAL_CERT_HEAD=1` interval verifier; opt-in 100% bit-exact lossless 2-bit Top-3 exponent packing `NAIZI_LOSSLESS_E4M3_PACK=1` with GPU bit-parity self-check).
- **Zero-Spill SASS Gate (`487 / 487`, `MAX_REG = 148`, `0 LDL/STL`, `0 odd desc[URn]`, `L2::evict_first = 117`)**: Every compiled kernel is enforced by `scripts/audit_sass.sh` (`spills=0`), utilizing single-pass `cnt=5..8` MXFP4 MoE decode (`NAIZI_MOE_HYBRID_MIN_M=12`, `NAIZI_MOE_HYBRID_HOT_MIN=3`, `NAIZI_MOE_DEC_MIN_M=40`), FP64 range-reduced RoPE (`csa_sincos_exact_f32`), branchless OCP MXFP `UE8M0 == 0x00` exact scaling, Tiled32 SMEM/register-shared Prefill LoRA (`cuda/naizi_lora_sm121.cu`), 0-bit-diff `csa2_kv_l2_prefetch_kernel` sparse KV L2 prefetch (`NAIZI_KV_L2_PREFETCH`), 3-stage `cp.async` with zero-bank-conflict XOR-swizzled `W13`/`W2` (`2 CTAs/SM`), hoisted-B `wo_a`, 6-way MLP MoE gather, `aux_stream` SWA overlap (`NAIZI_SP4_OVERLAP_SWA`), `L2::evict_first`/`L2::evict_last` cache hints, Blackwell Programmatic Dependent Launch (PDL), and post-consume `discard.global.L2`.

### 2.3 Fused CSA2 Attention & 500-TFLOPS MXFP4 Paged Indexer (`cuda/csa2/*.cuh`, `cuda/naizi_csa2_attn.cu`)
- **Modular Header Decomposition (`cuda/csa2/`)**: Organized into `kv_commit.cuh`, `indexer.cuh`, `flash_attn.cuh`, and `c_api.cuh` with defensive `-1` sentinel page-table bounds checks.
- **Physically Packed FP4 Paged Global KV Pool**: Stores `comp_kv` in `288 B/vec` (`256 B` E2M1 + `32 B` Block-16 E4M3) and `index_k` in `68 B/vec` (`64 B` E2M1 + `4 B` Block-32 UE8M0), fitting **`1,048,576` tokens across 32 concurrent slots** comfortably in GB10 UMA.
- **Native MXFP4 Lightning Indexer + Exact 0-ULP Ball-Bound Page Pruning (`NAIZI_CSA2_BALL_PRUNE`)**: Runs `sm_121a` `mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64` directly over paged `index_k` with cross-layer cached full-key Cauchy-Schwarz ball certificates (FP64 centroids + strictly rounded-up `nextafterf` L2 radii) to provably skip dominated pages with **0-ULP exact Top-512 parity**, paired with 3-pass 1024-bin order-preserving float radix Top-512 selection and 1-µs iota skip for short contexts.
- **Co-Resident SP4 CSA2 Attention**: Runs full 64-head MQA over local sequence-parallel shards with `ldmatrix` XOR-swizzled QK/PV tiles, Q-RoPE, and SWA-128 cross-rank boundary exchange.

### 2.4 Ring-4 800GbE ConnectX-7 RDMA & System-Scope UMA Coherence (`cuda/naizi_ibv_bridge.c`, `cuda/naizi_rdma_sync.cu`, `cuda/naizi_rdma_ring4.cu`)
- **Lock-Free Verbs Thread Domain (`ibv_alloc_td` + `ibv_create_qp_ex` / `ibv_wr_rdma_write_imm`)**: Supports both 2-node dual-rail and 4-node switchless Ring-4 (`NAIZI_MAX_PEERS`) with 3-slice unequal ping-pong overlapped MXFP8 Reduce-Scatter fused with mHC post-combine & next-layer pre-norm, exact BF16 Ring-4 decode AllReduce across all single-stream batches (`M < 32`), and block-32 MXFP8 wire compression for `M >= 32` (`NAIZI_R4_MXFP8_MIN_M`).
- **System-Scope Grace-Blackwell DMA Coherence**: Uses `ld.acquire.sys.global.u32` / `st.release.sys.global.u32` fences and `ld.relaxed.sys.global.*` loads on ConnectX-7 UMA `rx_buf`, guaranteeing bit-exact cross-node repeatability.

### 2.5 Native Block-32 FP8 189 GiB Conditional Engram (`crates/naizi-engram/`, `cuda/naizi_fp8_sm80.cu`)
- **8-Worker Continuous Sliding-Window `io_uring + O_DIRECT` + Scan-Resistant `NaiziS3FifoCache`**: Streams cold n-gram lookups directly from NVMe with **`0 B` Linux page-cache bloat**, overlapped in 3 phases behind Layer 0 and Layers 1–13 (`Split-L0/L1/L14`), and dynamically promotes idle GB10 UMA headroom above a strict safety floor (`12 GiB/node` = `48 GiB` cluster-wide on 4× GB10) with active keepalive (`touch_io()`) and clean slot recycling.
- **Bit-Exact 3-Bit Packed In-RAM Scales**: Keeps all `768M` row scales resident in `2.14 GiB` RAM for zero-stall dequantization.

### 2.6 `NaiZi-KVPool`: 3-Tier CoW Paged KV Hierarchy (`crates/naizi-kv/`)
- **L0 Zero-Copy CoW Paged FP4 Pool**: Reference-counted 512-vec global pages (`~0.03 ms` lockstep CoW fork) with 128-aligned leader-follower prefix coalescing and atomic multi-table allocation rollback.
- **L2 Hash-Sharded One-Sided CX-7 RDMA Pool**: Shards 1 MiB slabs across cluster nodes using pinned UMA staging and a single `STACK:0` GPU gather/scatter kernel.
- **L3 `O_DIRECT` NVMe Pool (`naizi_kv_l3.bin`)**: 24-bit logarithmic LFU counter with decay demotes cold ephemeral snapshots to `O_DIRECT` NVMe with zero page-cache pressure and zero redundant fsync latency.

### 2.7 Native 32-Layer BF16 Vision (`crates/naizi-vision/`, `cuda/naizi_vision.cu`)
- **100% Lossless BF16 32L ViT + 3×3 Aligner (`925.58 MiB`)**: Pure Rust image decoding, 2D split-half RoPE, cross-rank `gate.bias_vl` MoE routing, Engram visual-span masking, and `mma.sync.aligned.m16n8k16` BF16→FP32 bidirectional FlashAttention-2.

### 2.8 Unbiased Speculation, Exact Logprobs & Production Serving (`crates/naizi-serve/`, `cuda/naizi_dspark.cu`)
- **Batched Speculative Decoding (`B = 1..32`)**: 3-layer D-Spark draft engine (opt-in draft-only MXFP4 dense projections `NAIZI_DSPARK_DRAFT_FP4=1`, default `0`) + 4-Branch Wide-Root Tree (`a0..a4`, `b0..b2`, `c1..c2`, `d0`), Exact Maximal Coupling (EMC) for `T > 0` (`KL = 0`), stateless `(seed, abs_pos, token_id)` Gumbel-Max verification, incremental Blumer Suffix Automaton (`NaiziSuffixIndex`) with zero-cost tail extension (`NAIZI_SUFFIX_TAIL_EXT`), rejection-feedback posterior update (`NAIZI_REJECT_FEEDBACK`), marginal-gain waterfill multi-slot K allocation, prompt-scoped lossless `SpecMem`, and bucketed CUDA Graph caching with automatic capture error recovery.
- **Short-Request Preemption & Slack-Guided Adaptive Prefill Slicing**: Short incoming requests (`rem <= 1024`) preempt giant cold prefills cleanly at chunk boundaries (keeping concurrent TTFT at **`340.7 ms`** even during a `362K` cold prefill), while `NaiziSliceController` dynamically scales interleaved SP4 prefill slices (`NAIZI_INTERLEAVE_ITL_MS=1350`, `NAIZI_MULTI_PREFILL_SLICE=16384` for multi-prefill backlogs) with zero overhead on idle decode or pure cold prefill.
- **Exact `logprobs` Parity**: Computes exact log-softmax over full `V=129,280` logits with identical results across streaming and non-streaming responses (`max diff = 0.000000`).
- **Automated Zero-Spill & Static Quality Gate**: `.github/workflows/ci.yml` + `scripts/audit_sass.sh` enforce zero Python files, zero secrets, zero prod `unwrap/expect/panic!`, `RUSTFLAGS="-D warnings"`, and `0-spill` SASS on every change.
