<p align="center">
  <img src="assets/naizi_logo.png" alt="NaiZi-G Logo" width="144" />
  &nbsp;&nbsp;&nbsp;&nbsp;
  <img src="assets/naizi_mascot.png" alt="NaiZi-G Mascot" width="144" />
</p>

<h1 align="center">NaiZi-G v1.0.0</h1>

<p align="center">
  <strong>Pure Rust + Blackwell <code>sm_121a</code> Unified Distributed Inference Engine for NVIDIA DGX Spark (GB10) Clusters over ConnectX-7 RoCEv2</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/version-1.0.0-10b981?style=flat-square" alt="Version 1.0.0" />
  <img src="https://img.shields.io/badge/license-MITNC--1.0-6366f1?style=flat-square" alt="MITNC-1.0 License" />
  <img src="https://img.shields.io/badge/SASS_Audit-1%2C107%2F1%2C107%200--Spill-f59e0b?style=flat-square" alt="1107/1107 0-Spill SASS" />
  <img src="https://img.shields.io/badge/Tests-114%2F114%20PASS-10b981?style=flat-square" alt="114/114 Tests PASS" />
  <img src="https://img.shields.io/badge/TP4_32K_Peak-21%2C700.6%20tok%2Fs-10b981?style=flat-square" alt="TP4 32K Peak 21,700.6 tok/s" />
  <img src="https://img.shields.io/badge/TRUE_1M_Cold-18%2C785.1%20tok%2Fs-06b6d4?style=flat-square" alt="TRUE 1M Cold 18,785.1 tok/s" />
  <img src="https://img.shields.io/badge/C%3D32_Swarm-2%2C155.3%20tok%2Fs-a855f7?style=flat-square" alt="C=32 Swarm 2,155.3 tok/s" />
  <img src="https://img.shields.io/badge/Context-1%2C048%2C576%20Tokens-a855f7?style=flat-square" alt="1M Context" />
</p>

![NaiZi-G v1.0.0 Live Silicon Benchmarks](assets/naizi_g_v1_benchmarks.png)

---

## 1. Overview

**NaiZi-G** is a clean-slate, lightweight, zero-Python distributed LLM & multimodal inference engine authored from scratch in **Pure Rust** (10-crate workspace) and **hand-tuned Blackwell `sm_121a` CUDA 13.4** (`libibverbs` + `io_uring`), engineered natively for **NVIDIA DGX Spark (GB10) Grace-Blackwell Unified Memory Architecture (UMA)** clusters over **ConnectX-7 RoCEv2**.

From a **single zero-env production binary**, NaiZi-G scales seamlessly across two flagship cluster topologies with **zero modification to on-disk weights**:

- **TP4 + SP4 Flagship (`4× NVIDIA DGX Spark GB10`, 512 GiB UMA)**: Runs **100% unmodified official native lossless DeepSeek-V4.1-Flash-1214 weights** (Block-32 MXFP8 Attention & Shared MLP + Block-32 MXFP4 384-expert MoE + BF16 LM Head + `189 GiB` lossless FP8 Engram + `32L` BF16 Vision) over switchless **16× 200GbE ConnectX-7 Ring-4** with **32 concurrent active slots** and **TRUE `1,048,576` (1M) token context** — reaching **`21,700.6 tok/s`** cold 32K peak, **`18,785.1 tok/s`** (`52.44s`) TRUE 1M cold prefill (`100%` NIAH), **`2,155.3 tok/s`** `C=32` Code Swarm, and **`324.3 tok/s`** `C=1` Warm SpecMem.
- **TP2 Dual-Node (`2× NVIDIA DGX Spark GB10`, 256 GiB UMA)**: Runs **unmodified EXL3 2.92 bpw backbone** + **`189 GiB` lossless FP8 Engram** + **`32L` BF16 Vision** over dual-rail **400GbE ConnectX-7 RoCEv2** with **16 active slots**, **TRUE 1M context**, and **`0 GiB` local model disk** on worker nodes — reaching **`9,412.0 tok/s`** 16K peak, **`7,196.0 tok/s`** TRUE 1M random-word prefill, and **`368.3 tok/s`** (`440.7 tok/s` matrix) `C=16` Code decode.

### Key Architectural Pillars

- **10-Crate Modular Pure-Rust Workspace**: Clean separation across `naizi-core`, `naizi-guard`, `naizi-vision`, `naizi-ffi`, `naizi-fabric`, `naizi-engram`, `naizi-kv`, `naizi-engine`, `naizi-serve`, and `naizi-cli` — **`0` runtime production `.unwrap()`/`.expect()`/`panic!()`**, **`114/114` unit & Axum HTTP integration tests PASS**, and strict `-D warnings` CI gate.
- **Blackwell `sm_121a` Zero-Spill Kernel Suite (`1,107 / 1,107` 0-Spill SASS)**: Every compiled device kernel passes `0 LOCAL / 0 STACK` SASS verification (`max_reg = 128`):
  - **Ring-4 800GbE SP4 Pipeline**: 3-slice unequal ping-pong overlapped MXFP8 Reduce-Scatter fused with mHC post-combine & next-layer pre-norm, zero-ULP RDMA-overlapped `res_h4` + `tx4` preloading, 1-shot fused `allgather_qkv_unpack_norm_rope_bf16`, and 3-phase async Split-L0/L1/L14 Engram overlap across both body and `LastLogits` prefill chunks.
  - **Adaptive Quarter-N Split-QKV & Unified Split-K MXFP8/MXFP4 MMA**: 3-stage `cp.async` + `L2::evict_first` Split-K GEMM/QKV/Shared-MLP/wo_a kernels (`M=1..192`), bucketed D-Spark CUDA Graph padding (`B ∈ {2,4,6,8,12,16,24,32}`) + 2-hit transient main-graph capture gate, end-to-end Programmatic Dependent Launch (PDL), post-consume `discard.global.L2`, and `1,024`-row packed non-greedy multi-slot prefill.
  - **Batched `B = 1..32` Speculative Decoding**: Exact Maximal Coupling (EMC) for `T > 0` (`KL = 0`), entropy-adaptive decode router protection, 4-Branch Wide-Root Tree-DSpark (`a0..a4`, `b0..b2`, `c1..c2`, `d0`), prompt-scoped 2-tier lossless `SpecMem`, `O(1)` incremental BPE tail decoding, and packed FP4 global KV paging.
- **Zero-Page-Cache `O_DIRECT` + `io_uring` Conditional Engram**: Streams `189 GiB` native Block-32 FP8 Engram tables directly from NVMe with **`0 B` OS page-cache bloat**, 3-phase async Split-L0/L1/L14 NVMe-GPU overlap, and **100% bit-exact 3-bit packed in-RAM scales** (`2.14 GiB` resident for all `768M` rows).
- **3-Tier Hash-Sharded KV Pool & Zero-Copy CoW**: L0 packed FP4 GPU KV pages (`1M` context) + L2 cross-node CX-7 RDMA RAM slab + L3 `O_DIRECT` NVMe persistence, with Leader-Follower shared-prefix coalescing.
- **Full Production API & Safety Hardening**:
  - OpenAI `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/models` (full `max_input_tokens`, `max_output_tokens`, `modalities`, `capabilities`, `supported_thinking_params` schema)
  - Official DeepSeek-V4.1 `chat_template.jinja` parity (`<｜System｜>`, native `Reasoning Effort: 50/75/100` gradient, top-level `thinking: {"type": "disabled" | "enabled"}`, `usage.completion_tokens_details.reasoning_tokens`)
  - Anthropic `/v1/messages`, `/v1/messages/count_tokens`
  - Observability: `/health`, Prometheus `/metrics`, `/v1/state/stats`
  - **12-Path Fatal Watchdog** + GB10 `vm.min_free_kbytes` guard + `32 KiB` streaming `encode_fast` tokenizer
  - **RFC 8259 Incremental JSON Grammar Constrained Decoding** (`<think>` bypass) + streaming & non-streaming DSML `tool_calls` parser
  - **Pure-Rust 32L BF16 Vision Pipeline**: Native `SOF0/1/2` Progressive JPEG, PNG, WebP, GIF, BMP decoding + SSRF IP-pinning guard.

---

## 2. Verified Unmodified Model Weights (Hugging Face)

All benchmarks were measured end-to-end on real NVIDIA DGX Spark (GB10) silicon using **100% unmodified weights**:

| Deployment Mode | Component | Hugging Face Repository | Format & Storage Footprint | Architecture Specification |
| :--- | :--- | :--- | :--- | :--- |
| **TP4 + SP4 (4× GB10)** | **Official Native Lossless Weights + 189 GiB Engram + 32L ViT** | [**`deepseek-ai/DeepSeek-V4.1-Flash-1214`**](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | Native Block-32 **MXFP8** Attn/Shared + **MXFP4** 384-Expert MoE + **BF16** Head + **`189.0 GiB`** FP8 Engram + **`925.58 MiB`** BF16 ViT | `40L`, `H=5120`, `V=129,280`, `64` heads (`d=512`, `q_lora=1280`), `384` routed MoE (`inter=2304`, `top_k=6`, `1` shared), `SWA=128`, `hc_mult=4`, `max_ctx=1,048,576` (YaRN 16×), `3L` D-Spark MTP |
| **TP2 (2× GB10)** | **EXL3 2.92 bpw Backbone + Bundled 32L ViT** | [**`Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw`**](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw) | `exl3` v1.7.1 · `2.92 bpw` backbone · `6 bpw` `lm_head` · **`198.24 GiB`** (`41` shards, Node 0 only) + **`925.58 MiB`** BF16 ViT | Same `40L` + `3L` D-Spark architecture; **`0 GiB`** local model disk on Rank 1 |
| **TP2 (2× GB10)** | **Lossless FP8 Conditional Engram** | [**`deepseek-ai/DeepSeek-V4.1-Flash-1214`**](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (`shards 47–48` + `index.json`) | Native **Block-32 FP8** (`O_DIRECT` + 4-ring `io_uring`, **`189.0 GiB`**, Node 0 only) | `engram_layer_ids=[1, 14]`, `384M` rows/layer, `max_ngram=4`, `8` heads × `256` dim |

```bash
# TP4 Flagship (Official Native Lossless Weights on each node's local NVMe):
huggingface-cli download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --local-dir /data/models/deepseek-v4.1-flash-native

# TP2 Dual-Node (Node 0 only — 0 GiB model disk on Worker node):
huggingface-cli download Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw \
  --local-dir /data/models/deepseek-v4.1-flash-exl3
huggingface-cli download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  model.safetensors.index.json model-00047-of-00048.safetensors model-00048-of-00048.safetensors \
  --local-dir /data/models/engram_fp8
```

---

## 3. Flagship Real-Silicon Benchmarks — TP4 + SP4 (`4× NVIDIA DGX Spark GB10`)

### Test Environment & Strict Verification Protocol

- **Cluster**: `4× NVIDIA DGX Spark (GB10)` (`512 GiB` aggregate LPDDR5X UMA, switchless `16× 200GbE` ConnectX-7 RoCEv2 Ring-4 fabric, `MTU 9000`, PCIe `MaxReadReq 4096B`)
- **Build & Launch**: Single **zero-env** `NaiZi-G v1.0.0` release binary (`1,107 / 1,107` 0-spill SASS, `--parallel tp4 --max-slots 32 --max-chunk 32768 --max-comp-len 1048576`)
- **Strict Anti-Cheat Protocol**: All prefill measurements are **100% cold (`pfx_delta = 0`)** over live HTTP (`/v1/chat/completions`). All `T > 0` speculative steps run **mathematically unbiased Exact Maximal Coupling (EMC)** (`KL = 0`).

### 3.1 Cold Prefill Scaling & TRUE 1M Exact NIAH (`32K → 985,053` Tokens, `pfx_delta = 0`)

| Benchmark Tier | Exact Prompt Tokens | Wall Latency | Cold Prefill Speed | Verification Result |
| :--- | :---: | :---: | :---: | :--- |
| **32K Single-Chunk Peak (SP4)** | `32,768` | `1.51 s` | **`21,700.6 tok/s`** | `pfx_delta = 0` · 40L Full Model + Engram |
| **`pp64K` Cold (`mt=1`)** | `65,505` | `3.26 s` | **`20,102.3 tok/s`** | `pfx_delta = 0` · End-to-End HTTP |
| **`pp128K` Cold (`mt=1`)** | `131,039` | `6.40 s` | **`20,469.1 tok/s`** | `pfx_delta = 0` · End-to-End HTTP |
| **`pp256K` Cold (`mt=1`)** | `262,052` | `12.85 s` | **`20,391.4 tok/s`** | `pfx_delta = 0` · End-to-End HTTP |
| **`TRUE 1M` Cold (`mt=1`)** | **`985,053`** | **`52.44 s`** | **`18,785.1 tok/s`** | **`3 / 3 (100%)` Exact 1M NIAH (`5% / 50% / 95%` depth)** |

### 3.2 Single-Stream Speculative & Multi-Session Concurrency (`C=1 → C=32`)

| Concurrency & Workload | Sampling / Regime | Aggregate Throughput | Verification & Quality Proof |
| :--- | :---: | :---: | :--- |
| **`C=1` Warm SpecMem** | Greedy · Prompt-Scoped 2-Tier | **`324.3 tok/s`** | Bit-exact `Run1 == Run2: True`, `Run2 == Run3: True` |
| **`C=1` Code** | `T = 0.3` (EMC) | **`147.5 tok/s`** | Exact compilation & execution |
| **`C=1` Prose** | `T = 0.6` (EMC) | **`82.7 tok/s`** | Zero IQ drop · fluent long-form prose |
| **`C=8` Diverse Code** | `8` independent streams | **`590.2 tok/s`** | `8 / 8` (`100%`) clean completions |
| **`C=32` Diverse Prose** | `32` independent `T=0.6` essays | **`769.8 tok/s`** | `3 / 3` runs spotless essays · `0` cross-slot leaks |
| **`C=32` Diverse Code** | `32` independent coding tasks | **`1,086.4 tok/s`** | `32 / 32` (`100%`) clean code completions |
| **`C=32` Code Swarm** | `32` concurrent agent workers | **`2,155.3 tok/s`** | **`uniq = 1 / 32`** bit-exact across consecutive runs |

### 3.3 Production Stability & Golden v2.0 Quality Certification Matrix (`4× GB10`)

| Certification Battery | Verified Real-Silicon Result | Status |
| :--- | :--- | :---: |
| **Tool Calling + Thinking Matrix (15 Tests)** | `auto`, `required`, `none`, specific, parallel, nested JSON, 10-tool, round-trip, stream, think `low/high` -> **`15 / 15 PASS` · `0` DSML leaks** | **PASS** |
| **Native `Reasoning Effort` Gradient** | `disabled=0`, `low(50)=514`, `high(75)=1,131` (`2.2×`), `max(100)=1,539` (`3.0×`) reasoning tokens | **PASS** |
| **Fictional Entity Abstention (12-Q)** | **`10 / 12` (`83.3% >= 80%`)** clean abstention (`thinking=disabled`) | **PASS** |
| **RULER Multi-Needle + TRUE 1M NIAH** | **`32K` `5/5`** · **`128K` `5/5`** (`5/25/50/75/95%`) · **`TRUE 1M` `3/3 (100%)`** | **PASS** |
| **32-Prompt Repetition & Pelican SVG** | **`0 / 32`** bad 9-gram loops · **Pelican SVG** valid XML (`6,902` chars, `fin=stop`) | **PASS** |
| **Native 32-Layer BF16 Vision Matrix (9 Tests)** | Colors, shape, counting, layout, solid, multi-image, stream, ZH, Vision+Tool+Think -> **`9 / 9 PASS`** | **PASS** |
| **RFC 8259 JSON & 16-Slot Isolation** | **`5 / 5` strict JSON PASS** · **`16 / 16` concurrent isolation PASS** (`0` cross-slot leaks) | **PASS** |
| **Mathematical & Executable Code IQ** | **`Math = 10 / 10`** · **`Code exec() = 5 / 5`** | **PASS** |
| **Silicon, SASS & RoCE Fabric Integrity** | **`1,107 / 1,107` 0-Spill SASS** · **`0` new Xids** · **`0` loop breaks** · **`0` RoCE errors** · `29 GiB` free UMA/node | **PASS** |
| **CI Workspace Quality Gate (`ci.yml`)** | **`114 / 114` tests PASS** · **`0` prod unwrap/expect/panic!** · `Max Fn = 622 LOC` · `0` secrets | **PASS** |

---

## 4. Dual-Node Real-Silicon Benchmarks — TP2 (`2× NVIDIA DGX Spark GB10`, EXL3)

Measured on `2× NVIDIA DGX Spark (GB10)` (`256 GiB` UMA, dual-rail `400GbE` CX-7 RoCEv2, `--parallel tp2 --max-slots 16 --max-chunk 16384 --max-comp-len 1048576`):

| Category | Workload / Tier | Verified Result | Notes |
| :--- | :--- | :---: | :--- |
| **Cold Prefill** | `16K` Single Chunk Peak (40L) | **`9,412.0 tok/s`** | `1.74 s` · `pfx_delta = 0` |
| **Cold Prefill** | `107K` / `215K` / `430K` Archive Log | **`8,705` / `8,486` / `8,075 tok/s`** | `100%` exact NIAH recall |
| **Cold Prefill** | `TRUE 1M` (`1,003,709` fresh random words) | **`7,196.0 tok/s`** (`139.48 s`) | `100%` exact NIAH (`58%` depth) |
| **C=1 Decode** | Verbatim Copy / Warm SpecMem (CN) | **`225.9` / `202.0 tok/s`** | `113.0` / `101.0 tok/s/GPU` |
| **C=1 Decode** | Python FastAPI Code / Math (`T=0.0`) | **`109.6` / `104.5 tok/s`** | TTFT `76–119 ms` |
| **C=1 Decode** | EN / CN Technical Prose (`T=1.0, Think=ON`) | **`66.6` / `65.3 tok/s`** | TTFT `79–91 ms` |
| **Concurrency** | `C=4` / `C=8` / `C=16` Code (`T=0.0`) | **`161.7` / `280.6` / `368.3 tok/s`** | `C=16` Matrix Code: **`440.7 tok/s`** |
| **Concurrency** | `C=4` / `C=8` / `C=16` Prose (`T=1.0`) | **`153.3` / `200.8` / `287.1 tok/s`** | `100%` completion across all slots |

---

## 5. Workspace Structure

```text
NaiZi-G/
├── Cargo.toml                  # 10-crate Pure Rust workspace (v1.0.0, MITNC-1.0)
├── ARCHITECTURE.md             # Deep dive into sm_121a kernels, Ring-4 RDMA, and KV architecture
├── crates/
│   ├── naizi-core/             # Model config, BF16 math, TP1..TP8 topology, 12-path FatalWatchdog
│   ├── naizi-guard/            # RFC 8259 JSON FSM, thinking/loop guards, GB10 UMA/thermal guards
│   ├── naizi-vision/           # Pure-Rust SOF0/1/2 JPEG/PNG/WebP/GIF/BMP + SSRF IP-pinning guard
│   ├── naizi-ffi/              # Checked CUDA/RDMA FFI bindings + GPU-less CI stub mode
│   ├── naizi-fabric/           # Dual-Rail 400GbE & Ring-4 800GbE CX-7 RoCEv2, NEON Ring-N, Auto-GID
│   ├── naizi-engram/           # O_DIRECT + io_uring 189 GiB FP8 Engram streamer + 3-bit scales
│   ├── naizi-kv/               # 3-Tier hash-sharded KV store (L0 GPU FP4 / L2 RDMA / L3 NVMe)
│   ├── naizi-engine/           # Rank-0 orchestrator, ForwardCtx, Native MXFP/EXL3 loaders, N-rank RPC
│   ├── naizi-serve/            # Axum HTTP/SSE server, SchedulerLoop, SpecMem, streaming tool parser
│   └── naizi-cli/              # Unified CLI: probe | serve | worker | rank1 | bench
├── cuda/                       # Blackwell sm_121a kernels (MXFP8/MXFP4/EXL3/CSA2/Ring-4/D-Spark)
└── scripts/
    ├── audit_sass.py           # Strict 0-spill SASS verification gate (1,107/1,107 kernels)
    ├── hw_tune.sh              # GB10 UMA sysctl, NVMe APST=0, CX-7 MaxReadReq 4KB, MTU 9000
    ├── launch_cluster.sh       # 1-command unified TP1 / TP2 / TP4 cluster lifecycle manager
    └── bench_naizi.py          # Reproducible benchmark harness
```

---

## 6. Quick Start

### Prerequisites

- **OS / Hardware**: Ubuntu 24.04 ARM64 on NVIDIA DGX Spark (GB10) with ConnectX-7 RoCEv2
- **Toolchain**: Rust (`>= 1.80`), CUDA Toolkit (`>= 13.0` supporting `sm_121a`), `libibverbs-dev`, `liburing-dev`

### Build, Test & 0-Spill SASS Audit

```bash
# 1. Run all 113 workspace unit & Axum HTTP integration tests (zero warnings)
RUSTFLAGS="-D warnings" cargo test --workspace

# 2. Build optimized release binary & enforce 1,107/1,107 0-spill SASS gate
RUSTFLAGS="-D warnings" cargo build --release
python3 scripts/audit_sass.py target/release/naizi
```

> **GPU-less CI / Cross-Platform Test Mode**: Run the full 113-test suite on any x86_64/ARM64 machine without CUDA installed:
> ```bash
> NAIZI_STUB_FFI=1 RUSTFLAGS="-D warnings" cargo test --workspace
> ```

### Hardware Tuning & RDMA Auto-Discovery

```bash
# Tune GB10 UMA watermarks, NVMe APST, CX-7 4KB MaxReadReq & MTU 9000
sudo ./scripts/hw_tune.sh

# Auto-discover active ConnectX-7 HCAs and RoCEv2 IPv4 GID indices
./target/release/naizi probe
```

### Launch Cluster — Flagship TP4 + SP4 (`4× GB10`, Zero-Env)

```bash
# On Worker Nodes (Ranks 1, 2, 3 — local official native lossless weights):
./target/release/naizi worker \
  --rank <1|2|3> --parallel tp4 \
  --master <RANK0_MGMT_IP> \
  --model-dir /data/models/deepseek-v4.1-flash-native \
  --engram-dir /data/models/deepseek-v4.1-flash-native \
  --max-slots 32 --max-chunk 32768 --max-comp-len 1048576

# On Master Node (Rank 0 — OpenAI & Anthropic HTTP/SSE API on :8100):
./target/release/naizi serve \
  --parallel tp4 --bind-ip <RANK0_MGMT_IP> \
  --model-dir /data/models/deepseek-v4.1-flash-native \
  --engram-dir /data/models/deepseek-v4.1-flash-native \
  --max-slots 32 --max-chunk 32768 --max-comp-len 1048576 \
  --host 0.0.0.0 --port 8100
```

### Launch Cluster — Dual-Node TP2 (`2× GB10`, EXL3, `0 GiB` Worker Disk)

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

## 7. License

Licensed under the **[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)** (`SPDX-License-Identifier: LicenseRef-MITNC-1.0`, upstream specification: [the-shop/mitnc](https://github.com/the-shop/mitnc)). See [LICENSE](LICENSE) for full terms.
