<p align="center">
  <img src="assets/naizi_logo.png" alt="NaiZi Logo" width="180" />
</p>

<h1 align="center">NaiZi v1.4.0</h1>

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="README.ja.md">日本語</a>
</p>

<p align="center">
  <strong>100% Native Zero-Loss Pure Rust + Blackwell <code>sm_121a</code> Distributed Inference Engine for NVIDIA DGX Spark (GB10) Clusters over ConnectX-7 RoCEv2</strong>
</p>

<p align="center">
  <a href="https://github.com/ZackO2o/NaiZi/actions/workflows/ci.yml"><img src="https://github.com/ZackO2o/NaiZi/actions/workflows/ci.yml/badge.svg" alt="CI Quality Gate" /></a>
  <img src="https://img.shields.io/badge/release-v1.4.0-22d3ee?style=flat-square" alt="Release v1.4.0" />
  <img src="https://img.shields.io/badge/SparkIndex_P5-85.3_Default_%7C_83.5_Strict-10b981?style=flat-square" alt="SparkIndex P5: 85.3 Default | 83.5 Strict" />
  <img src="https://img.shields.io/badge/Quality-12%2F12_(16.0%2F16.0)-10b981?style=flat-square" alt="Quality 12/12 (16.0/16.0)" />
  <img src="https://img.shields.io/badge/license-MITNC--1.0-a855f7?style=flat-square" alt="MITNC-1.0 License" />
  <img src="https://img.shields.io/badge/Precision-100%25_Native_Zero--Loss-10b981?style=flat-square" alt="100% Native Zero-Loss" />
  <img src="https://img.shields.io/badge/GPU_Clock-2200_MHz_Locked-06b6d4?style=flat-square" alt="2200 MHz Locked" />
  <img src="https://img.shields.io/badge/Prefill_Peak-17%2C521_Default_%7C_15%2C429_Strict-06b6d4?style=flat-square" alt="17,521 Default | 15,429 Strict Cold Prefill" />
  <img src="https://img.shields.io/badge/Swarm_C16-660.0_tok%2Fs-f59e0b?style=flat-square" alt="660.0 tok/s C16 Swarm" />
  <img src="https://img.shields.io/badge/362K_Short_TTFT-340.7_ms-10b981?style=flat-square" alt="340.7 ms Short TTFT During 362K Prefill" />
  <img src="https://img.shields.io/badge/SASS_Audit-0--Spill_Verified-f59e0b?style=flat-square" alt="0-Spill SASS Verified" />
  <img src="https://img.shields.io/badge/Zero_Python-Pure_Rust_%2B_CUDA-06b6d4?style=flat-square" alt="Pure Rust + CUDA" />
  <img src="https://img.shields.io/badge/Context-1%2C048%2C576_Tokens-a855f7?style=flat-square" alt="1M Context" />
</p>

<p align="center">
  <img src="assets/naizi_v1_0_benchmarks.jpg" alt="NaiZi v1.0.0 Real-Silicon Certified Benchmarks" width="100%" />
</p>

---

## 1. At-a-Glance Scorecard (`4× NVIDIA DGX Spark GB10 · 2200 MHz Locked · 800GbE ConnectX-7`)

> **Why NaiZi?** Most engines sacrifice accuracy with lossy quantization or stall when someone uploads a giant codebase. **NaiZi** loads **official unmodified Hugging Face weights** with **zero Python** and delivers datacenter-grade speed on 4 compact desktop GB10 nodes locked at a cool, thermally sustainable **`2200 MHz`**.

| Capability | Verified Result | What This Means in Plain English | Technical Scope & Evidence |
| :--- | :---: | :--- | :--- |
| **SparkModelBench Protocol 5 (`2200 MHz`)** | **`85.3` / `83.5` (`--strict`)** | **`12/12` Quality (`16.0/16.0`) · `0.87075` Strict NLL · `Unchanged` + `Full Features` (`--strict`)** | Default `v1.2.0` (`5cbd3dc`, `85.3`) · Strict BF16 **`v1.4.0`** (`2c05735`, **`83.5`**, **`15,429 tok/s` +30.5% cold prefill**, `6/6` + `8/8` reasoning supplement PASS) |
| **Cold Reading Speed (`cached = 0`)** | **`17,512` / `15,429` (`--strict`)** | Reads an entire **25,000-word book in `1.95–2.20 s`** from scratch (zero cache) | Default `128K` **`17,512`** · Strict BF16 `v1.4.0`: `8K` **`11,809`** · `32K` **`14,878`** · `64K` **`15,301`** · `128K` **`15,429`** · `256K` **`15,330 tok/s`** |
| **Multi-User Swarm (`C=2 → C=24`)** | **`660.0 tok/s`** | Serves **8–16 users coding at once** at **`44+ tok/s` each** on 4 desktop nodes | Protocol 5 `C1/C2/C4/C8` **`115.3 / 153.7 / 207.7 / 307.1`** (`7.3` #1) · `C=16` peak **`660.0`** · `C=24 + RST` **`271.8`** |
| **Single-User Typing Speed (`C=1`)** | **`133–142 tok/s`** | **`3×–4×` faster than human reading speed** for live JSON, code & prose | Protocol 5 `varied-v1` (Base): Code **`102.2`** · Prose **`72.8`** · Structured **`133.1`** (`5/5` all gates) · Staggered C4 **`14.98 s`** (`14.42 s` R3) |
| **Instant Context Memory Replay** | **`30.47M tok/s`** | Re-reads **`131K–654K` tokens in `4–120 ms`** with exact zero-loss cache hit | `128K` warm replay **`4.3 ms`** (`30.47M tok/s`) · `256K` **`10.8 ms`** (`24.3M tok/s`) · `654K` **`120.4 ms`** |
| **Zero-Lag Under Heavy Load** | **`340.7 ms` P50** | Short chats still reply in **`0.34 s`** even while another user loads a `362K`-token repo | `16/16` short requests preempt `361,879`-tok cold prefill cleanly · Staggered C4 longest gap **`1.23 s`** (`TTFTs 1.16..1.73 s`) |
| **Native 32L BF16 Vision** | **`95.4 ms` Warm** | Follow-up image Q&A responds in **under `0.1 s`** (`4.8×` faster) with zero bleed | Cold `459.4 ms` → Turn-2 warm **`95.4 ms`** (`92.7%` KV hit) · `0%` cross-image cache collision |
| **Exact Fidelity & 24/7 Stability** | **`0-Spill` SASS Verified** | **0% quality loss** vs official weights; zero memory leaks, zero network drops | Prompt NLL **`0.86942`** / **`0.87075`** (`--strict`, `0` non-finite) · **`24/24`** 2-hop needles · `0` `LDL/STL` · `0 B` Swap · `0` CX-7 err |

---

## 2. Architecture Overview

**NaiZi** is a clean-slate, lightweight, **zero-Python**, **100% native zero-loss** distributed LLM & multimodal inference engine engineered from scratch in **Pure Rust** (10-crate workspace) and **hand-tuned Blackwell `sm_121a` CUDA** (`libibverbs` + `io_uring`), purpose-built for **NVIDIA DGX Spark (GB10) Grace-Blackwell Unified Memory Architecture (UMA)** clusters over **ConnectX-7 RoCEv2**.

NaiZi loads **only official unmodified Hugging Face `safetensors` checkpoints** (`deepseek-ai/DeepSeek-V4.1-Flash-1214`) directly from disk — with **zero third-party quantization containers**, **zero weight conversion**, **zero FP4 activation approximation**, and **100% exact Full Top-6 MoE routing**.

### Core Engineering Pillars

- **100% Native Zero-Loss Numerical Contract**:
  - Native Block-32 **MXFP8** Attention & Shared MLP, Block-32 **MXFP4** 384-expert MoE (3-stage `cp.async` XOR-swizzled prefill + 128B-coalesced decode), exact **BF16** LM Head (`M <= 192` 2-stage certified Top-64 rescore), FP64 range-reduced RoPE (`< 1e-7 rad` to `1M`), branchless OCP UE8M0 `0x00` exact scaling, `189 GiB` lossless FP8 Conditional Engram, and `32L` native BF16 Vision.
  - **Dual-Model Serving with Runtime BF16 LoRA (`r <= 8`, Tiled32 Prefill)**: Serves official unmodified weights (`DeepSeek-V4.1-Flash-1214-0104`) and runtime-isolated LoRA (`DeepSeek-V4.1-Flash-1214-DGX0104-Uncensored`) concurrently on one cluster at **`1.00×` base prefill parity** with strict KV cache-salt isolation and drain-safe hot-swapping.
- **Blackwell `sm_121a` Zero-Spill Kernel Suite (Native TP4 + Compact TP2 EXL3, `0` Spills)**:
  - **Pure-BF16 64-Head SP4 FlashAttention (`--strict`)**: 100% `mma_m16n8k16_f32_bf16` for both `Q*K^T` and `P*V` with bank-conflict-free `ldmatrix.x4` / `ldmatrix.x4.trans`, FP32 online softmax, exact BF16-rounded output epilogue into checkpoint-native MXFP8 `wo_a`, and pure-BF16 multi-slice ping-pong overlapped Ring-4 Reduce-Scatter (`15,429 tok/s` cold prefill @ `2200 MHz`).
  - **Ring-4 800GbE SP4 + Compact TP2 EXL3 Pipeline**: Single-pass 0-ULP SMEM Tier-1 HFMA2 MoE across `M <= 23`, Hybrid MoE Tensor Core (`M >= 24, hot >= 3`), 3-slice overlapped MXFP8 Reduce-Scatter fused with mHC post-combine & next-layer pre-norm, lossless 2×-compressed MXFP8 Ring-4 AllReduce at `M >= 16` (exact BF16 for `M <= 15`), zero-stall SP4 `cuBLASLt` prewarm (`{5120, 8192, 5120}` + nearest-bucket algo reuse), slot-invariant `ctx_b=0..3` CUDA Graph prewarm (`2.87 s` boot), TP2 SP2 encoder attention + EXL3 Blackwell prefill/decode kernels, and 0-ULP Cauchy-Schwarz ball-bound CSA2 page pruning + sparse KV L2 prefetch.
  - **Batched `B = 1..32` Lossless Speculative Engine (`KL = 0`)**: Exact Maximal Coupling (EMC) for `T > 0`, 4-Branch Wide-Root Tree-DSpark (`K <= 8` + Chain-2) with draft-only MXFP4 dense projections, Pure-Rust `O(1)` incremental Blumer Suffix Automaton (`NaiziSuffixIndex`), 2-tier `SpecMem`, closed-form draft-width guard (`NaiziDraftWidthGuard`), and marginal-gain waterfill scheduler.
- **Zero-Page-Cache `O_DIRECT` + `io_uring` Conditional Engram**:
  - Streams `189 GiB` native Block-32 FP8 Engram tables directly from NVMe with **`0 B` Swap** and **`0 MiB` OS page-cache bloat**, paired with 100% bit-exact 3-bit in-RAM scales (`2.14 GiB` for all `768M` rows), scan-resistant 3-queue `NaiziS3FifoCache`, dynamic idle-UMA hot-cache promotion (`48 GiB` cluster-wide), and `7 ms` NVMe APST keepalive.
- **3-Tier Hash-Sharded KV Pool & Preemptive Scheduler**:
  - L0 packed FP4 GPU KV pool (`1,048,576` context, `5,372` pages / `933.8 MiB/node`) + L2 cross-node CX-7 RDMA slab + L3 `O_DIRECT` NVMe pool, zero-copy CoW prefix fork with transitive `slot_lineage` isolation, `NaiziBigSlotGuard` dual-pool admission, and **short-request preemption** over giant prefills (`340.7 ms` P50 TTFT during `362K` cold prefill).
- **Production API & Fault Resilience**:
  - OpenAI `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/models` + Anthropic `/v1/messages`, `/v1/messages/count_tokens` + `/health`, Prometheus `/metrics`, `/v1/state/stats`.
  - **12-Path First-Fault CAS `FatalWatchdog`**, RFC 8259 incremental JSON grammar FSM (`<think>` bypass), strictly monotonic thinking/answer budget reserve, streaming & non-streaming DSML `tool_calls` parser, pure-Rust `JPEG/PNG/WebP/GIF/BMP` decoder with SSRF IP-pinning & zero-copy `Arc<[u16]>` `VisionEmbedCache`, and progressive Grace ARM `NaiziThermalBackoff`.

---

## 3. Official Unmodified Model Weights

NaiZi loads **100% unmodified official Hugging Face `safetensors`** directly from disk:

| Component | Hugging Face Repository | Native On-Disk Precision | Architecture Specification |
| :--- | :--- | :--- | :--- |
| **Backbone + 189 GiB Engram + 32L ViT** | [**`deepseek-ai/DeepSeek-V4.1-Flash-1214`**](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | Block-32 **MXFP8** Attn/Shared · **MXFP4** 384-Expert MoE · **BF16** LM Head · **`189.0 GiB`** FP8 Engram · **`925.58 MiB`** BF16 ViT | `40L`, `H=5120`, `V=129,280`, `64` heads (`d=512`, `q_lora=1280`), `384` routed MoE (`inter=2304`, `top_k=6`, `1` shared), `SWA=128`, `hc_mult=4`, `max_ctx=1,048,576` (YaRN 16×), `3L` D-Spark MTP |

```bash
huggingface-cli download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --local-dir /data/models/DeepSeek-V4.1-Flash-1214
```

---

## 4. Real-Silicon Certified Benchmarks (`4× DGX Spark GB10 · 2200 MHz Locked · TP4 + SP4`)

> **Test Environment**: `4× NVIDIA DGX Spark (GB10)` (`512 GiB` aggregate LPDDR5X UMA, GPU clocks strictly locked at **`2200 MHz`** via `hw_tune.sh`, switchless `16× 200GbE` ConnectX-7 RoCEv2 Ring-4, `MTU 9000`, PCIe `MaxReadReq 4096B`). Zero-env single release binary (`--parallel tp4 --max-slots 32 --max-chunk 32768 --max-comp-len 1048576`). All cold prefill rows strictly verified with `cached_tokens = 0`.

### 4.1 Cold Prefill Scaling (`12.8K → 1M`) & Exact Warm Replay

| Context Depth | Cold Prefill Speed | Cold Latency | Exact Warm Replay / Warm Decode | Verification |
| :--- | :---: | :---: | :---: | :--- |
| **`12.8K` (`12,762` tok)** | **`11,651 tok/s`** | `1.10 s` | Sub-ms L1 hit | `cached = 0` · exact |
| **`32K` Peak** | **`17,045 tok/s`** | `1.88 s` | Sub-ms L1 hit | `cached = 0` · exact |
| **`103K` (`103,022` tok)** | **`15,520 tok/s`** | `6.64 s` | `~20 ms` (`>5M tok/s`) | `cached = 0` · exact |
| **`151K` Dual BigSlot (`2×151,419` Base+UNC)** | **`15,956 tok/s`** | `9.49 s` / `19.26 s` total | Clean serialized `BigSlotGuard` | **`2/2` exact NIAH**, `0` OOM |
| **`165K` Tiled32 LoRA (`165,523` tok)** | **`16,686 tok/s`** | `9.92 s` | `49.7 tok/s` warm decode | **`1.00×` base parity** · exact |
| **`211K` (`211,183` tok)** | **`16,296 tok/s`** | `12.96 s` | `~40 ms` (`>5M tok/s`) | `cached = 0` · exact |
| **`362K` Multi-Turn (`361,913` tok)** | **`15,786 tok/s`** | `22.92 s` | **`192.1 ms` TTFT · `54.1 tok/s` decode** | **`361,887/361,913` (`99.993%`)** |
| **`415K` (`415,022` tok)** | **`16,098 tok/s`** | `25.78 s` | `81.6 ms` (`5.00M tok/s`) | `cached = 0` · exact |
| **`654K` (`654,022` tok)** | **`15,845 tok/s`** | `41.28 s` | **`120.4 ms` (`5.43M tok/s`)** | **`654,022/654,022` exact** |
| **`1M` RULER Multi-Needle** | **Full 1M Window** | **`73.9 s`** | `5,372` FP4 pages (`933.8 MiB/node`) | **`3/3` exact retrieval** |

### 4.2 Interactive Decode (`C=1`) & Multi-Session Swarm Concurrency (`C=4 → C=24`)

| Workload / Concurrency Tier | Throughput (`tok/s`) | Key Latency & Quality Metrics |
| :--- | :---: | :--- |
| **`C=1` · Structured JSON (UNC / Base)** | **`138.2` / `104.0`** | Exact BF16 Ring-4 (`M <= 31`) + calibrated dual-conf cutoff (`TVD = 0`) |
| **`C=1` · Code (`T=0.6` EMC / `T=0` UNC / Base)** | **`111.6` / `100.9` / `90.4`** | Unbiased Exact Maximal Coupling (`KL = 0`), TTFT `98 ms` |
| **`C=1` · Reasoning + Long SVG (`4096` / `8192`)** | **`103.3` / `101.1`** | `fin = stop`, `valid_svg = True` (monotonic `640/3456` @ 4K, `4096/4096` @ 8K) |
| **`C=1` · Prose (UNC / Base)** | **`65.0` / `59.6`** | Factual-FFN-protected LoRA (`photon_511keV` `3/3`, `Abstain 12/12`, `UNC 6/6`) |
| **`C=4` · Quad Diverse Code** | **`276.8`** | `72.4–75.9 tok/s` per stream · `0` errors |
| **`C=8` · Octa Diverse Code / Mixed Code+Prose** | **`342.2` / `195.6`** | `45.0–66.6 tok/s` per stream · `0` errors |
| **`C=16` · Peak Swarm / Sustained 512t / Mixed Multi-Protocol** | **`660.0` / `412.3` / `237.3`** | `TTFT P50 = 397 ms / P95 = 530 ms` · `0` 5xx · `0` DSML leak |
| **`C=24` · High-Load Mixed + 6 Hard TCP RST Aborts** | **`271.8`** | `42/42 OK + 6/6 clean RST` · `0` 5xx · `0` slot/KV leak |

### 4.3 Real-World Production Soak & Silicon Integrity Certification

| Certification Gate | Verified Real-Silicon Result | Status |
| :--- | :--- | :---: |
| **Multi-Protocol Production Routing** | OpenAI `/v1/chat/completions` (Base+UNC SSE), `/v1/responses`, `/v1/completions` (`echo+logprobs`), Anthropic `/v1/messages` (Thinking SSE) + `count_tokens` (`1 ms`) | **PASS** |
| **4-Turn Agentic Tool-Calling Loop** | `3.7K → 4.5K` multi-turn KV prefix reuse (`95.4%–97.3%` cached), TTFT `783 ms → 222 ms`, valid JSON args, `0` DSML leak | **PASS** |
| **362K Cold Prefill + Concurrent Short-Req Preemption** | `16/16` short requests completed during live `361,879`-tok cold prefill: **TTFT P50 = `340.7 ms`**, **ITL P95 = `310.8 ms`**, `362K` Needle `exact = True` | **PASS** |
| **Multimodal 32L BF16 Vision Isolation** | Turn 1 cold `459.4 ms` → Turn 2 warm **`95.4 ms` (`4.8×`, `92.7%` cached)** → Distinct Image B `0` cache hit, `0` cross-image bleed | **PASS** |
| **0-ULP Numerical & `sm_121a` SASS Audit** | Exact prompt NLL **`0.86942`** (`0` non-finite) · `0-Spill` SASS across all Native + EXL3 kernels (`MAX_REG <= 149`, `0` `LDL/STL`, `0` odd `desc[URn]`) | **PASS** |
| **4-Node Hardware, `O_DIRECT` & CX-7 RoCEv2** | **`0 kB` Swap** · `buff/cache` delta `0–1 MiB` across `1.59M` tokens · **`16/16` CX-7 ports `packet_seq_err = 0`** · **`0` new Xids** · `active = 0, waiting = 0` | **PASS** |

---

## 5. Modular Workspace Architecture

```text
NaiZi/                              # 98,000+ LOC Pure Rust + CUDA (0 .py files, -D warnings)
├── Cargo.toml                      # 10-crate Pure Rust workspace (v1.4.0, MITNC-1.0)
├── ARCHITECTURE.md                 # Deep dive into sm_121a kernels, Ring-4 RDMA, Engram & KV pool
├── assets/
│   ├── naizi_logo.png              # Official NaiZi emblem
│   └── naizi_v1_0_benchmarks.jpg   # v1.0.0 Real-Silicon Certification Dashboard
├── crates/
│   ├── naizi-core/                 # Model config, BF16 math, TP1..TP8 topology, 12-path FatalWatchdog
│   ├── naizi-guard/                # RFC 8259 + UTF-8 JSON Schema FSM, thinking/loop guards, GB10 UMA/thermal guards
│   ├── naizi-vision/               # Pure-Rust SOF0/1/2 JPEG/PNG/WebP/GIF/BMP + SSRF + Arc<[u16]> LRU cache
│   ├── naizi-ffi/                  # Checked CUDA/RDMA FFI bindings + GPU-less CI stub mode
│   ├── naizi-fabric/               # Dual-Rail 400GbE & Ring-4 800GbE CX-7 RoCEv2, Auto-GID, thermal backoff
│   ├── naizi-engram/               # O_DIRECT + io_uring 189 GiB FP8 Engram streamer + S3-FIFO + 3-bit scales
│   ├── naizi-kv/                   # 3-Tier hash-sharded KV store (L0 GPU FP4 / L2 RDMA / L3 NVMe)
│   ├── naizi-engine/               # Orchestrator, Runner, Native + EXL3 loaders, modular forward/{mod,attn,moe_sp4,moe_std}
│   ├── naizi-serve/                # Axum HTTP/SSE server, modular scheduler/{mod,admission,prefill,spec_planner,decode}
│   └── naizi-cli/                  # Unified CLI: probe | serve | worker | rank1 | bench | bake-lora
├── cuda/
│   ├── sm121/                      # Modular Blackwell kernels: primitives, mxfp8_linear, e4m3_pack, mxfp4_moe, lm_head, c_api
│   ├── csa2/                       # Modular CSA2 attention: kv_commit, indexer (ball-cert), flash_attn, c_api
│   ├── naizi_exl3_sm121.{h,cu}     # Blackwell sm_121a EXL3 decode/MoE/CERT-head kernels (2× GB10 TP2)
│   ├── naizi_exl3_blackwell_prefill.cu # Blackwell sm_121a EXL3 grouped/MoE MXFP8 prefill kernels
│   ├── naizi_rdma_ring4.cu         # 4-node 800GbE Ring-4 RoCEv2 collectives & fused mHC + Markov-256
│   ├── naizi_mxfp8_cublaslt.cu     # Blackwell cuBLASLt Block-32 MXFP8 + fused Wq_b/RoPE & Wo_a/Wo_b
│   ├── naizi_norm_mhc_rope.cu      # FP64 range-reduced RoPE, Sinkhorn-20 mHC, Engram gate-add, Top-6 router
│   ├── naizi_dspark.cu             # 3-layer D-Spark BiDir attention & KV scatter
│   ├── naizi_lora_sm121.cu         # Row-masked Tiled32 prefill & decode BF16 LoRA kernels
│   ├── naizi_vision.cu             # Native 32-layer BF16 Vision Transformer + Aligner
│   └── naizi_ibv_bridge.c          # Zero-dependency libibverbs + liburing C bridge
└── scripts/
    ├── audit_sass.sh               # Pure Bash+awk strict 0-spill SASS verification gate
    ├── hw_tune.sh                  # GB10 UMA sysctl, NVMe APST=0, CX-7 MaxReadReq 4KB, MTU 9000, 2200 MHz lock
    └── launch_cluster.sh           # 1-command unified TP1 / TP2 / TP4 cluster lifecycle manager
```

---

## 6. Quick Start

### Prerequisites

- **OS / Hardware**: Ubuntu 24.04 ARM64 on NVIDIA DGX Spark (GB10) with ConnectX-7 RoCEv2
- **Toolchain**: Rust (`>= 1.80`), CUDA Toolkit (`>= 13.0` supporting `sm_121a`), `libibverbs-dev`, `liburing-dev`

### Build, Test & 0-Spill SASS Audit

```bash
# 1. Run all workspace unit & Axum HTTP integration tests (zero warnings)
RUSTFLAGS="-D warnings" cargo test --workspace

# 2. Build optimized release binary & enforce 0-spill SASS gate
RUSTFLAGS="-D warnings" cargo build --release
bash scripts/audit_sass.sh target/release/naizi
```

> **GPU-less CI / Cross-Platform Test Mode**: Run the full test suite on any x86_64/ARM64 machine without CUDA installed:
> ```bash
> NAIZI_STUB_FFI=1 RUSTFLAGS="-D warnings" cargo test --workspace
> ```

### Hardware Tuning (`2200 MHz` Clock Lock) & RDMA Auto-Discovery

```bash
# Tune GB10 UMA watermarks, NVMe APST, CX-7 4KB MaxReadReq, X925 Engram governors & lock GPU clock at 2200 MHz
# (preserves existing NIC MTU by default; pass `--mtu 9000` on jumbo-frame switchless fabrics)
sudo ./scripts/hw_tune.sh --mtu 9000

# Auto-discover active ConnectX-7 HCAs and RoCEv2 IPv4 GID indices
./target/release/naizi probe
```

### Launch Cluster — Flagship TP4 + SP4 (`4× GB10`, Zero-Env)

```bash
# On Worker Nodes (Ranks 1, 2, 3 — official unmodified safetensors):
./target/release/naizi worker \
  --rank <1|2|3> --world-size 4 --parallel tp4 \
  --master <RANK0_MGMT_IP> \
  --model-dir /data/models/DeepSeek-V4.1-Flash-1214 \
  --max-slots 32 --max-chunk 32768 --max-comp-len 1048576 --gids auto

# On Master Node (Rank 0 — OpenAI & Anthropic HTTP/SSE API on :8100):
./target/release/naizi serve \
  --parallel tp4 --bind-ip <RANK0_MGMT_IP> \
  --model-dir /data/models/DeepSeek-V4.1-Flash-1214 \
  --max-slots 32 --max-chunk 32768 --max-comp-len 1048576 --gids auto \
  --host 0.0.0.0 --port 8100
```

> Add `--strict` on all ranks (`worker` & `serve`) for pure BF16 reference-matching FlashAttention (`Q×K^T` & `P×V`), BF16 Ring-4 collectives, and full-vocabulary BF16 LM-head (`Unchanged` mode). Add `--lora-dir /path/to/lora-adapter` on Rank 0 to simultaneously serve the runtime-isolated Uncensored LoRA model alongside official base weights on the same cluster (Rank 0 broadcasts adapter bytes inline to all worker ranks — zero local LoRA files needed on workers).

### Launch Cluster — Compact 2-Node TP2 (`2× GB10`, Zero-Disk Rank 1 EXL3 Support)

For compact `2× NVIDIA DGX Spark (GB10)` (`256 GiB` aggregate UMA) deployments using EXL3 safetensors checkpoints (auto-detected alongside native MXFP8+MXFP4+BF16 checkpoints):

```bash
# On Worker Node (Rank 1 — zero local model disk required for EXL3):
./target/release/naizi rank1 \
  --master <RANK0_RDMA_IP> \
  --max-slots 16 --max-chunk 16384 --max-comp-len 1048576

# On Master Node (Rank 0 — streams Rank 1 shard over 200GbE & serves OpenAI/Anthropic API on :8100):
./target/release/naizi serve \
  --parallel tp2 --bind-ip <RANK0_RDMA_IP> \
  --model-dir /path/to/dsv41-1214-exl3 \
  --engram-dir /path/to/dsv41-1214-engram \
  --lora-dir /path/to/lora-adapter \
  --max-slots 16 --max-chunk 16384 --max-comp-len 1048576 \
  --host 0.0.0.0 --port 8100
```

### Pure-Rust Epistemic-Orthogonal LoRA Baker (`bake-lora`)

Bake standard Hugging Face PEFT (`adapter_config.json` + `adapter_model.safetensors`) uncensored adapters with zero Python and exact Gram-Schmidt epistemic-abstention orthogonality (`wo_b` + `shared_experts.w2`):

```bash
./target/release/naizi bake-lora \
  --parallel tp2 --bind-ip <RANK0_RDMA_IP> \
  --model-dir /path/to/checkpoint \
  --engram-dir /path/to/engram \
  --output-base ./naizi-orthogonal-uncensored \
  --layer-start 12 --layer-end 34
```

### Health & Telemetry Endpoints

```bash
curl -s http://127.0.0.1:8100/health | jq
curl -s http://127.0.0.1:8100/v1/state/stats | jq
curl -s http://127.0.0.1:8100/metrics
```

---

## 7. Contributors

Thanks to all **17** maintainers and collaborators building **NaiZi** (see full roster in [CONTRIBUTORS.md](CONTRIBUTORS.md)):

<table>
  <tr>
    <td align="center"><a href="https://github.com/ZackO2o"><img src="https://avatars.githubusercontent.com/u/132591805?v=4&s=80" width="64" alt="ZackO2o"/><br /><sub><b>ZackO2o</b></sub></a></td>
    <td align="center"><a href="https://github.com/Holdmyhand"><img src="https://avatars.githubusercontent.com/u/16079362?v=4&s=80" width="64" alt="Holdmyhand"/><br /><sub><b>Holdmyhand</b></sub></a></td>
    <td align="center"><a href="https://github.com/volvo007"><img src="https://avatars.githubusercontent.com/u/30701632?v=4&s=80" width="64" alt="volvo007"/><br /><sub><b>volvo007</b></sub></a></td>
    <td align="center"><a href="https://github.com/DulyHao"><img src="https://avatars.githubusercontent.com/u/78410098?v=4&s=80" width="64" alt="DulyHao"/><br /><sub><b>DulyHao</b></sub></a></td>
    <td align="center"><a href="https://github.com/5JXZY"><img src="https://avatars.githubusercontent.com/u/127080243?v=4&s=80" width="64" alt="5JXZY"/><br /><sub><b>5JXZY</b></sub></a></td>
    <td align="center"><a href="https://github.com/unholySora"><img src="https://avatars.githubusercontent.com/u/136414227?v=4&s=80" width="64" alt="unholySora"/><br /><sub><b>unholySora</b></sub></a></td>
  </tr>
  <tr>
    <td align="center"><a href="https://github.com/lwd11223"><img src="https://avatars.githubusercontent.com/u/138687162?v=4&s=80" width="64" alt="lwd11223"/><br /><sub><b>lwd11223</b></sub></a></td>
    <td align="center"><a href="https://github.com/rikka3110"><img src="https://avatars.githubusercontent.com/u/149549012?v=4&s=80" width="64" alt="rikka3110"/><br /><sub><b>rikka3110</b></sub></a></td>
    <td align="center"><a href="https://github.com/qimaosan"><img src="https://avatars.githubusercontent.com/u/184077650?v=4&s=80" width="64" alt="qimaosan"/><br /><sub><b>qimaosan</b></sub></a></td>
    <td align="center"><a href="https://github.com/wylgl"><img src="https://avatars.githubusercontent.com/u/184334380?v=4&s=80" width="64" alt="wylgl"/><br /><sub><b>wylgl</b></sub></a></td>
    <td align="center"><a href="https://github.com/yongj6948-lgtm"><img src="https://avatars.githubusercontent.com/u/250461497?v=4&s=80" width="64" alt="yongj6948-lgtm"/><br /><sub><b>yongj6948-lgtm</b></sub></a></td>
    <td align="center"><a href="https://github.com/hdjnh122-max"><img src="https://avatars.githubusercontent.com/u/254143381?v=4&s=80" width="64" alt="hdjnh122-max"/><br /><sub><b>hdjnh122-max</b></sub></a></td>
  </tr>
  <tr>
    <td align="center"><a href="https://github.com/chenchenw42-cpu"><img src="https://avatars.githubusercontent.com/u/258721715?v=4&s=80" width="64" alt="chenchenw42-cpu"/><br /><sub><b>chenchenw42-cpu</b></sub></a></td>
    <td align="center"><a href="https://github.com/chaosuwang"><img src="https://avatars.githubusercontent.com/u/371732470?v=4&s=80" width="64" alt="chaosuwang"/><br /><sub><b>chaosuwang</b></sub></a></td>
    <td align="center"><a href="https://github.com/DCH126-coder"><img src="https://avatars.githubusercontent.com/u/371752278?v=4&s=80" width="64" alt="DCH126-coder"/><br /><sub><b>DCH126-coder</b></sub></a></td>
    <td align="center"><a href="https://github.com/youluo1230"><img src="https://avatars.githubusercontent.com/u/65381585?v=4&s=80" width="64" alt="youluo1230"/><br /><sub><b>youluo1230</b></sub></a></td>
    <td align="center"><a href="https://github.com/a181463454-art"><img src="https://avatars.githubusercontent.com/u/371763990?v=4&s=80" width="64" alt="a181463454-art"/><br /><sub><b>a181463454-art</b></sub></a></td>
    <td></td>
  </tr>
</table>

---

## 8. License

Licensed under the **[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)** (`SPDX-License-Identifier: LicenseRef-MITNC-1.0`, upstream specification: [the-shop/mitnc](https://github.com/the-shop/mitnc)). See [LICENSE](LICENSE) for full terms.
