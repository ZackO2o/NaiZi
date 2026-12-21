<p align="center">
  <img src="assets/naizi_logo.png" alt="NaiZi-G Logo" width="144" />
  &nbsp;&nbsp;&nbsp;&nbsp;
  <img src="assets/naizi_mascot.png" alt="NaiZi-G Mascot" width="144" />
</p>

<h1 align="center">NaiZi-G v1.0.0</h1>

<p align="center">
  <strong>Pure Rust + Blackwell <code>sm_121a</code> Distributed Inference Engine for NVIDIA DGX Spark (GB10) Grace-Blackwell UMA Clusters over ConnectX-7 RoCEv2</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/version-1.0.0-10b981?style=flat-square" alt="Version 1.0.0" />
  <img src="https://img.shields.io/badge/license-MITNC--1.0-6366f1?style=flat-square" alt="MITNC-1.0 License" />
  <img src="https://img.shields.io/badge/SASS_Audit-900%2F900%200--Spill-06b6d4?style=flat-square" alt="900/900 0-Spill SASS" />
  <img src="https://img.shields.io/badge/Tests-113%2F113%20PASS-10b981?style=flat-square" alt="113/113 Tests PASS" />
  <img src="https://img.shields.io/badge/16K_Peak-9%2C412%20tok%2Fs-06b6d4?style=flat-square" alt="16K Peak 9,412 tok/s" />
  <img src="https://img.shields.io/badge/TRUE_1M_Random-7%2C196%20tok%2Fs-a855f7?style=flat-square" alt="TRUE 1M Random 7,196 tok/s" />
  <img src="https://img.shields.io/badge/Context-1%2C048%2C576%20Tokens-a855f7?style=flat-square" alt="1M Context" />
</p>

![NaiZi-G v1.0.0 Live Silicon Benchmarks](assets/naizi_g_v1_benchmarks.png)

---

## 1. Overview

**NaiZi-G** is a clean-slate, lightweight distributed LLM & multimodal inference engine authored from scratch in **Pure Rust** (10-crate workspace) and **hand-tuned Blackwell `sm_121a` CUDA** (`libibverbs` + `io_uring`), engineered natively for **NVIDIA DGX Spark (GB10) Grace-Blackwell Unified Memory Architecture (UMA)** clusters over **ConnectX-7 RoCEv2**.

With **zero modification to on-disk weights**, NaiZi-G serves **DeepSeek-V4.1-Flash-1214** (`EXL3 2.92 bpw` sparse MoE backbone) paired with the **full `189 GiB` lossless Block-32 FP8 conditional Engram tables** and the **full `925.58 MiB` lossless 32-layer BF16 Vision Encoder** across a **TRUE `1,048,576` (1M) token context window** and **16 concurrent active slots** — requiring **`0 GiB` local model disk** and **`0 B` vision VRAM** on worker nodes.

### Key Architectural Pillars

- **10-Crate Modular Rust Workspace**: Clean separation across `naizi-core`, `naizi-guard`, `naizi-vision`, `naizi-ffi`, `naizi-fabric`, `naizi-engram`, `naizi-kv`, `naizi-engine`, `naizi-serve`, and `naizi-cli` — **`0` runtime production `.unwrap()`/`.expect()`/`panic!()`**, **`197` `// SAFETY:` memory invariants (100% coverage)**, and **`-D warnings` CI gate**.
- **Blackwell `sm_121a` Zero-Spill Kernels**: **`900 / 900` compiled device kernels** pass `0 LOCAL / 0 STACK` SASS spill verification (`max_reg = 128`) with end-to-end Programmatic Dependent Launch (PDL) including **RDMA stage-wait → fused mHC post-combine + pre-norm PDL chaining**, **`BM=32/64` 3-stage `cp.async` + `L2::evict_first` Split-K GEMM/QKV/Shared-MLP/wo_a kernels (`M=17..96`)**, **Multi-CTA (`48×256`) RDMA staging**, **async `aux_stream` D-Spark Sinkhorn-20 overlap**, **128-bit `uint4` GPU active-row compactor for D-Spark `lm_head`**, post-consume **`discard.global.L2`** dirty-line invalidation, bit-exact **fused `wo_a → wo_b` & `q_norm → wq_b` Pre-Hadamard (`M<=96`)**, **`M = 9..32` L2-resident-X FP8 Engram**, **Batched `B = 1..16` Exact Maximal Coupling (EMC)** with **3-way decoupled MoE latency EMA (`B=1` / batch-spec / direct) & Dinkelbach Auto-Bypass**, **lossless drafter-only MoE Top-P (`KL=0`)**, **`O(1)` incremental BPE tail decoding**, **4-Branch Wide-Root Tree-DSpark (`a0..a4`, `b0..b2`, `c1..c2`, `d0`)**, 2-tier lossless **`SpecMem`**, and packed FP4 global KV paging.
- **Zero-Disk Dual-Rail 400GbE ConnectX-7 Fabric (`TP1 / TP2 / TP4 / TP8`)**: Direct `libibverbs` dual-rail RoCEv2 with automatic RoCEv2 IPv4 GID discovery (`naizi probe` / `--gids auto`), ARM NEON BF16↔FP32 Ring-N AllReduce/AllGather, rank-ordered out-of-order worker rendezvous, and single-slab 256-byte GPU arena streaming at boot.
- **Lossless `O_DIRECT` + `io_uring` Conditional Engram with 3-Bit Packed In-RAM Scales**: Streams `189 GiB` native Block-32 FP8 Engram tables directly from NVMe with **`0 B` OS page-cache bloat**, plus **100% bit-exact 3-bit lossless scale packing** (`2.14 GiB` resident for all `768M` rows across L1 `[117..122]` & L14 `[116..123]`, eliminating `100%` of scale NVMe IOPS and accelerating worst-case 1M random-word prefill by **`+75.6%`**).
- **3-Tier Hash-Sharded KV Pool & Zero-Copy CoW**: L0 packed FP4 GPU KV pages (`5,372` pages / 1M ctx) + L2 cross-node CX-7 RDMA RAM slab + L3 `O_DIRECT` NVMe persistence, with dynamic Leader-Follower shared-prefix coalescing.
- **Production Safety & Full Protocol Compliance**:
  - OpenAI `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/models`
  - Anthropic `/v1/messages`, `/v1/messages/count_tokens`
  - Observability: `/health`, Prometheus `/metrics`, `/v1/state/stats`
  - **12-Path Fatal Watchdog** + automatic GB10 `vm.min_free_kbytes` anti-false-OOM guard + `32 KiB` newline-aligned streaming `encode_fast` tokenizer (zero 1M heap spike)
  - **RFC 8259 Incremental JSON Grammar Constrained Decoding** (`<think>` bypass) + streaming & non-streaming DSML / XML `tool_calls` parser
  - **Pure-Rust Vision Pipeline**: Native `SOF0` / `SOF1` / `SOF2` Progressive JPEG, PNG, WebP, GIF, BMP decoding + SSRF IP-pinning guard (zero Python/PIL runtime dependency).

---

## 2. Verified Model Weights (Hugging Face)

All benchmarks in this repository were measured end-to-end on real GB10 silicon using **unmodified** weights (zero Engram pruning, 100% lossless FP8 conditional memory, 100% lossless BF16 32-layer Vision Encoder):

| Component | Hugging Face Repository | Format & Storage Footprint | Architecture Specification |
| :--- | :--- | :--- | :--- |
| **EXL3 Backbone + Bundled 32L ViT** | [**`Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw`**](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw) | `exl3` v1.7.1 · `2.92 bpw` backbone · `6 bpw` `lm_head` · **`198.24 GiB`** (`41` shards, Node 0 only) + **`925.58 MiB`** BF16 ViT (`262` tensors) | `40L`, `H=5120`, `V=129,280`, `384` routed MoE experts (`inter=2304`, `1` shared), `kv_source=[2,8,14,20]`, `SWA=128`, `hc_mult=4`, `max_ctx=1,048,576` (YaRN 16×), `3L` D-Spark MTP |
| **Lossless FP8 Conditional Engram** | [**`deepseek-ai/DeepSeek-V4.1-Flash-1214`**](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (`shards 47–48` + `index.json`) | Native **Block-32 FP8** (`O_DIRECT` + 4-ring `io_uring`, **`189.0 GiB`**, Node 0 only) | `engram_layer_ids=[1, 14]`, `384M` rows/layer, `max_ngram=4`, `8` heads × `256` dim |

```bash
# Download EXL3 2.92bpw Backbone + Bundled 32L BF16 Vision (Node 0 only — 0 GiB disk on Worker nodes)
huggingface-cli download Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw \
  --local-dir /data/models/deepseek-v4.1-flash-exl3

# Download Official 189 GiB Lossless Block-32 FP8 Engram Shards (Node 0 only)
huggingface-cli download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  model.safetensors.index.json model-00047-of-00048.safetensors model-00048-of-00048.safetensors \
  --local-dir /data/models/engram_fp8
```

---

## 3. Real-Silicon Benchmark Suite (`2× NVIDIA DGX Spark GB10`)

### Test Environment & Verification Protocol

- **Hardware**: `2× NVIDIA DGX Spark (GB10)` (`256 GiB` aggregate LPDDR5X UMA, dual-rail `2× 200GbE` ConnectX-7 RoCEv2 direct link, `MTU 9000` / RoCE `active_mtu 4096`, PCIe `MaxReadReq 4096B`)
- **Engine Build**: `NaiZi-G v1.0.0` (`RUSTFLAGS="-D warnings"`, `900/900` 0-spill SASS, `--parallel tp2 --max-slots 16 --max-chunk 16384 --max-comp-len 1048576 --engram-cache-mib 512`)
- **Strict Anti-Cheat Protocol**: Every cold benchmark request uses a distinct prompt (`CacheHitDelta = 0`) over live Streaming SSE HTTP (`/v1/chat/completions`), reporting exact wall-clock TTFT, pure inter-token decode throughput (`(completion_tokens - 1) / (t_end - t_first_token)`), and end-to-end aggregate throughput (`total_tokens / wall_s`). All `T > 0` speculative steps run **100% mathematically unbiased Exact Maximal Coupling (EMC)** verified by a 20,000-trial statistical unit test.

### 3.1 C1 Single-Stream Streaming Decode (`2× GB10`, 512-Token Spectrum)

| Workload | Regime & Sampling | Output | TTFT | Pure Decode Throughput | Per-GPU Efficiency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Verbatim Copy / Repeat** | Cold · `T=1.0, top_k=20, Think=OFF` | `512` tok | `348 ms` | **`225.9 tok/s`** *(AGG `196.1`)* | **`113.0 tok/s/GPU`** |
| **Multi-Turn Agent Prose (CN)** | `SpecMem` Warm · `T=0.6` | `256` tok | `219.9 ms` | **`202.03 tok/s`** *(steady `174.11`)* | **`101.0 tok/s/GPU`** |
| **Multi-Turn Agent Prose (EN)** | `SpecMem` Warm · `T=0.6` | `256` tok | `289.2 ms` | **`187.02 tok/s`** | **`93.5 tok/s/GPU`** |
| **Structured Sequence (Count 1–300)** | Cold · `T=0.0, Think=OFF` | `500` tok | `67 ms` | **`144.0 tok/s`** *(AGG `141.5`)* | **`72.0 tok/s/GPU`** |
| **Python FastAPI Microservice Code** | Cold · `T=0.0, Think=OFF` | `512` tok | `76–92 ms` | **`108.0–109.6 tok/s`** *(AGG `106.5–107.7`)* | **`54.8 tok/s/GPU`** |
| **Math Reasoning (Multi-Step)** | Cold · `T=0.0` | `220` tok | `119.0 ms` | **`104.47 tok/s`** *(steady `98.48`)* | **`52.2 tok/s/GPU`** |
| **Python LRU Cache / Async Rate Limiter** | Cold · `T=0.0 / T=1.0, k=20, Think=ON` | `512` tok | `86–95 ms` | **`72.7–74.8 / 69.7 tok/s`** | **`37.4 / 34.9 tok/s/GPU`** |
| **Technical Prose (`Think=ON`)** | Cold · `T=1.0, top_k=20, top_p=0.95` | `512` tok | `84–89 ms` | **`64.2–66.6 tok/s`** *(AGG `63.6–65.9`)* | **`33.3 tok/s/GPU`** |
| **Chinese Technical Prose (`Think=ON`)** | Cold · `T=1.0, top_k=20, top_p=0.95` | `512` tok | `79–91 ms` | **`62.6–65.3 tok/s`** *(AGG `62.1–64.7`)* | **`32.7 tok/s/GPU`** |

### 3.2 Multi-Session Concurrency Scaling (`C1 → C16`, Prose `T=1.0` & Code `T=0.0`)

Each concurrent slot runs independent prompts over live Streaming SSE (`256–512` tokens/req):

| Concurrency & Workload | Success Rate | Total Output | Avg TTFT | Aggregate (`tot/wall`) | Steady-State (`Σ per-req`) | Per-Request Mean | Per-GPU Efficiency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`C=1` Prose** (`T=1.0, Think=ON`, `512`) | `1 / 1` (`100%`) | `512` tok | `84 ms` | **`63.6–65.9 tok/s`** | **`64.2–66.6 tok/s`** | `64.2–66.6 tok/s` | `33.3 tok/s/GPU` |
| **`C=2` Prose** (`T=1.0, Think=ON`, `512`) | `2 / 2` (`100%`) | `1,024` tok | `136 ms` | **`92.8 tok/s`** | **`96.4 tok/s`** | `48.2 tok/s` | `48.2 tok/s/GPU` |
| **`C=4` Prose** (`T=1.0, Think=ON`, `4×256`) | `4 / 4` (`100%`) | `1,024` tok | `208 ms` | **`146.8 tok/s`** | **`153.3 tok/s`** | `38.3 tok/s` | `76.6 tok/s/GPU` |
| **`C=4` Code** (`T=0.0, 4×256`) | `4 / 4` (`100%`) | `1,024` tok | `190 ms` | **`153.8 tok/s`** | **`161.7 tok/s`** | `40.4 tok/s` | `80.9 tok/s/GPU` |
| **`C=8` Prose** (`T=1.0, 8×256`) | `8 / 8` (`100%`) | `2,048` tok | `256 ms` | **`183.2 tok/s`** | **`200.8 tok/s`** | `25.1 tok/s` | **`100.4 tok/s/GPU`** |
| **`C=8` Code** (`T=0.0, 8×256`) | `8 / 8` (`100%`) | `2,048` tok | `256 ms` | **`243.7 tok/s`** | **`280.6 tok/s`** | `35.1 tok/s` | **`140.3 tok/s/GPU`** |
| **`C=16` Prose** (`T=1.0, 16×256`) | `16 / 16` (`100%`) | `4,096` tok | `318 ms` | **`265.8 tok/s`** | **`284.1–287.1 tok/s`** | `17.9 tok/s` | **`143.5 tok/s/GPU`** |
| **`C=16` Code** (`T=0.0, 16×256`) | `16 / 16` (`100%`) | `4,096` tok | `353 ms` | **`311.7–318.9 tok/s`** | **`354.2–368.3 tok/s`** | `22.1–23.0 tok/s` | **`184.2 tok/s/GPU`** |
| **`C=16` Matrix Code** *(same-prompt, `T=0.0`)* | `16 / 16` (`100%`) | `4,096` tok | `349 ms` | **`399.5 tok/s`** | **`440.7 tok/s`** | `27.5 tok/s` | **`220.3 tok/s/GPU`** |

### 3.3 Cold Prefill Curve & 100% Exact NIAH Recall (`27K → 1,001,654` Tokens)

Every context tier embeds a fresh random passcode needle at `57%–62%` depth inside unique non-repeating archive logs (`CacheHitDelta = 0`):

| Context Tier | Exact Prompt Tokens | Wall TTFT | Cold Prefill Speed | NIAH Exact Recall | Post-Run Free UMA |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **16K Single Chunk** | `16,384` (40L GPU Peak) | `1.74 s` | **`9,412.0 tok/s`** | — | — |
| **~107K Archive Log** | `107,537` | `12.35 s` | **`8,705.0 tok/s`** | **PASS** (`100%`) | `7,548 MiB` |
| **~215K Archive Log** | `214,927` | `25.33 s` | **`8,485.8 tok/s`** | **PASS** (`100%`) | `7,301 MiB` |
| **~430K Archive Log** | `429,735` | `53.22 s` | **`8,075.4 tok/s`** | **PASS** (`100%`) | `7,214 MiB` |
| **~859K Archive Log** | `859,351` | `115.84 s` | **`7,418.4 tok/s`** | **PASS** (`100%`) | `7,201 MiB` |
| **TRUE 1M Archive Log** | **`1,001,654`** | **`139.58 s`** | **`7,176.4 tok/s`** | **PASS** (`62%` depth exact) | `6,855 MiB` (`MemAvail 6,195 MiB`) |
| **TRUE 1M Fresh Random Words** | **`1,003,709`** | **`139.48 s`** | **`7,196.0 tok/s`** | **PASS** (`58%` depth exact, `stream=false`) | `3,965 MiB` (`MemAvail 4,058 MiB`) |
| **Overflow Guard (`>1M`)** | `1,061,604` | `< 1 s` | Rejected cleanly | **PASS** (`HTTP 400 context_length_exceeded`) | Stable (`0` crash) |

### 3.4 Functional, Multimodal & Engineering Certification Matrix

| Verification Pillar | Verified Live Result | Status |
| :--- | :--- | :---: |
| **Thinking + Tool Calling** | `1.30 s`, structured `tool_calls` extracted cleanly, `0` raw DSML tag leaks | **PASS** |
| **RFC 8259 JSON Grammar Constrained Decoding** | `3 / 3` (`100%`) strict valid JSON objects at `T=0.8` with zero prose wrapper | **PASS** |
| **Pure-Rust Vision (`SOF2` Progressive JPEG OCR)** | `0.38 s`, exact OCR text extraction with zero Python/PIL dependency | **PASS** |
| **API Security & Input Validation** | `4/4` endpoints unknown model `HTTP 404`, sampling bounds `HTTP 400`, `3/3` SSRF vectors blocked `HTTP 400` | **PASS** |
| **Anthropic `/v1/messages/count_tokens`** | Exact token count for `1,000,004` tokens via `32 KiB` chunked `encode_fast` (minimal heap delta) | **PASS** |
| **Observability & Auto-Recovery** | `/health`, Prometheus `/metrics` (12 watchdog counters), `/v1/state/stats`; automatic peer reconnect | **PASS** |
| **Workspace Quality Gate (`ci.yml`)** | `10` Crates / `41` `.rs` · **`113/113` tests PASS** · **`0` prod unwrap/expect/panic!** · **100% `// SAFETY:`** · `Max Fn <= 610 LOC` | **PASS** |
| **Blackwell SASS Spill Audit** | `scripts/audit_sass.py`: **`899 / 899` kernels `0 LOCAL / 0 STACK`** (`max_reg = 128`) | **PASS** |

---

## 4. Workspace Structure

```text
NaiZi-G/
├── Cargo.toml                  # 10-crate Pure Rust workspace (v1.0.0, MITNC-1.0)
├── ARCHITECTURE.md             # Deep dive into sm_121a kernels, RDMA, and KV architecture
├── crates/
│   ├── naizi-core/             # Model config, BF16 math, TP1..TP8 topology, 12-path FatalWatchdog
│   ├── naizi-guard/            # RFC 8259 JSON FSM, thinking/loop guards, GB10 UMA/thermal guards
│   ├── naizi-vision/           # Pure-Rust SOF0/1/2 JPEG/PNG/WebP/GIF/BMP + SSRF IP-pinning guard
│   ├── naizi-ffi/              # Checked CUDA/RDMA FFI bindings + GPU-less CI stub mode
│   ├── naizi-fabric/           # Dual-Rail 400GbE CX-7 RoCEv2, NEON Ring-N, Auto-GID probe
│   ├── naizi-engram/           # O_DIRECT + io_uring 189 GiB FP8 Engram streamer + CLOCK cache
│   ├── naizi-kv/               # 3-Tier hash-sharded KV store (L0 GPU FP4 / L2 RDMA / L3 NVMe)
│   ├── naizi-engine/           # Rank-0 orchestrator, ForwardCtx, CUDA Graph runner, N-rank RPC
│   ├── naizi-serve/            # Axum HTTP/SSE server, SchedulerLoop, streaming tool parser
│   └── naizi-cli/              # Unified CLI: probe | serve | worker | rank1 | bench
├── cuda/                       # Blackwell sm_121a kernels & libibverbs Ring-N bridge
└── scripts/
    ├── audit_sass.py           # Strict 0-spill SASS verification gate
    ├── hw_tune.sh              # GB10 UMA sysctl, NVMe APST=0, CX-7 MaxReadReq 4KB, MTU 9000
    ├── launch_cluster.sh       # 1-command unified TP1 / TP2 / TP4 cluster lifecycle manager
    └── bench_naizi.py          # Reproducible benchmark harness
```

---

## 5. Quick Start

### Prerequisites

- **OS / Hardware**: Ubuntu 24.04 ARM64 on NVIDIA DGX Spark (GB10) with ConnectX-7 RoCEv2
- **Toolchain**: Rust (`>= 1.80`), CUDA Toolkit (`>= 13.0` supporting `sm_121a`), `libibverbs-dev`, `liburing-dev`

### Build, Test & SASS Audit

```bash
# 1. Run all 113 workspace unit & Axum HTTP integration tests (zero warnings)
RUSTFLAGS="-D warnings" cargo test --workspace

# 2. Build optimized release binary & enforce 828/828 0-spill SASS gate
RUSTFLAGS="-D warnings" cargo build --release
python3 scripts/audit_sass.py target/release/naizi
```

> **GPU-less CI / Cross-Platform Test Mode**: Run the full 113-test suite on any x86_64/ARM64 machine without CUDA installed:
> ```bash
> NAIZI_STUB_FFI=1 RUSTFLAGS="-D warnings" cargo test --workspace
> ```

### Hardware Tuning & RDMA Auto-Discovery

```bash
# Tune GB10 UMA watermarks (prevents false OOM), NVMe APST, CX-7 4KB MaxReadReq & MTU 9000
sudo ./scripts/hw_tune.sh

# Auto-discover active ConnectX-7 HCAs and RoCEv2 IPv4 GID indices
./target/release/naizi probe
```

### Launch Cluster (Unified TP1 / TP2 / TP4)

**Option A — One-Command Cluster Launcher** (`--gids auto` enabled by default):

```bash
NODE0=<NODE0_MGMT_IP> NODE1=<NODE1_MGMT_IP> \
MASTER_RDMA_IP=10.10.1.1 \
MODEL_DIR=/data/models/deepseek-v4.1-flash-exl3 \
ENGRAM_DIR=/data/models/engram_fp8 \
./scripts/launch_cluster.sh up
```

**Option B — Manual Dual-Node Startup**:

```bash
# On Worker Node (Rank 1 — 0 GiB local model disk):
./target/release/naizi rank1 \
  --master 10.10.1.1 \
  --max-slots 16 --max-chunk 16384 --max-comp-len 1048576

# On Master Node (Rank 0 — HTTP/SSE server on :8100):
./target/release/naizi serve \
  --parallel tp2 --bind-ip 10.10.1.1 \
  --model-dir /data/models/deepseek-v4.1-flash-exl3 \
  --engram-dir /data/models/engram_fp8 \
  --engram-cache-mib 512 \
  --max-slots 16 --max-chunk 16384 --max-comp-len 1048576 \
  --host 0.0.0.0 --port 8100
```

### Health & Telemetry Endpoints

```bash
curl -s http://127.0.0.1:8100/health | jq
curl -s http://127.0.0.1:8100/v1/state/stats | jq
curl -s http://127.0.0.1:8100/metrics
```

---

## 6. License

Licensed under the **[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)** (`SPDX-License-Identifier: LicenseRef-MITNC-1.0`, upstream specification: [the-shop/mitnc](https://github.com/the-shop/mitnc)). See [LICENSE](LICENSE) for full terms.
