<p align="center">
  <img src="assets/naizi_logo.png" alt="NaiZi Logo" width="180" />
</p>

<h1 align="center">NaiZi v1.2.0</h1>

<p align="center">
  <strong>100% Native Zero-Loss Pure Rust + Blackwell <code>sm_121a</code> Distributed Inference Engine for NVIDIA DGX Spark (GB10) Clusters over ConnectX-7 RoCEv2</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/version-1.2.0-22d3ee?style=flat-square" alt="Version 1.2.0" />
  <img src="https://img.shields.io/badge/license-MITNC--1.0-a855f7?style=flat-square" alt="MITNC-1.0 License" />
  <img src="https://img.shields.io/badge/Precision-100%25_Native_Zero--Loss-10b981?style=flat-square" alt="100% Native Zero-Loss" />
  <img src="https://img.shields.io/badge/Concurrency_C16-350.4_tok%2Fs-f59e0b?style=flat-square" alt="350.4 tok/s C16" />
  <img src="https://img.shields.io/badge/Prefill_Peak-17%2C331_tok%2Fs-06b6d4?style=flat-square" alt="17,331 tok/s Cold Prefill" />
  <img src="https://img.shields.io/badge/SASS_Audit-499%2F499_0--Spill-f59e0b?style=flat-square" alt="0-Spill SASS Verified" />
  <img src="https://img.shields.io/badge/Zero_Python-Pure_Rust_%2B_CUDA-06b6d4?style=flat-square" alt="Pure Rust + CUDA" />
  <img src="https://img.shields.io/badge/Context-1%2C048%2C576_Tokens-a855f7?style=flat-square" alt="1M Context" />
</p>

<p align="center">
  <img src="assets/naizi_v1_2_benchmarks.png" alt="NaiZi v1.2.0 Real-Silicon Certified Benchmarks" width="100%" />
</p>

---

## 1. Overview

**NaiZi** is a clean-slate, lightweight, **zero-Python**, **100% native zero-loss** distributed LLM & multimodal inference engine authored from scratch in **Pure Rust** (10-crate workspace) and **hand-tuned Blackwell `sm_121a` CUDA 13.5** (`libibverbs` + `io_uring`), engineered natively for **NVIDIA DGX Spark (GB10) Grace-Blackwell Unified Memory Architecture (UMA)** clusters over **ConnectX-7 RoCEv2**.

NaiZi loads **only official unmodified Hugging Face `safetensors` checkpoints** (`deepseek-ai/DeepSeek-V4.1-Flash-1214`) directly from disk — with **zero third-party quantization containers**, **zero weight conversion**, **zero FP4 activation approximation**, **zero expert pruning (100% exact Full Top-6 MoE routing)**, and **exact BF16 small-batch (`M < 16`) / block-32 MXFP8 (`M >= 16`) Ring-4 decode AllReduce**.

### What's New in `v1.2.0`

- **Original Pure-Rust Incremental Suffix Automaton (`NaiziSuffixIndex`) + Elastic Wide-Jump Speculation (`K <= 24..31`)**: Replaces fixed 4-gram hash limits with an `O(1)` amortized Blumer Suffix Automaton supporting exact longest-suffix lookup up to 64 tokens (zero hash collisions, bounded 32K sliding window, 32-slot KV snap ring), reaching **`135.9 tok/s`** Structured JSON (`277 tok/s` bursts) and **`115.0 tok/s`** Code Refactor with **0-ULP target verification**.
- **Multi-Concurrency Marginal-Gain Waterfill Scheduler (`compute_waterfill_k_budget`) + `M = 1..192` 0-ULP Certified Head**: Greedily allocates heterogeneous per-slot speculative depths across mixed concurrent batches inside exact CUDA-Graph row buckets while extending 2-stage BF16-rescored certified LM-Head to `M <= 192` — lifting **`C2` → `154.3 tok/s` (`+18.2%`)**, **`C4` → `220.1 tok/s` (`+18.5%`)**, **`C8` → `272.8 tok/s` (`+13.0%`)**, and **`C16` → `350.4 tok/s`** (`7.88 s` Staggered `4×15.4K` Cold `C4`).
- **Draft-Only 3-Layer MXFP4 Dense Projections (`NAIZI_DSPARK_DRAFT_FP4`)**: Pre-packs D-Spark 3-layer drafter dense weights (`wq_b`, `wo_b`, TP4 `main_proj`) into tight `1×32` MXFP4 at startup with a zero-SMEM 1-launch decode kernel (`M <= 8`) and Blackwell `e4m3×e2m1` MMA (`M <= 192`) — halving drafter DRAM traffic while leaving the 40-layer target model **100% unmodified (`KL = 0`)**.
- **128-Bit Content-Hashed `VisionEmbedCache` + Multimodal L1 KV Prefix Reuse**: Eliminates redundant 32L ViT passes and prefills across multi-turn vision sessions with exact per-image span isolation — cutting Turn-2 TTFT by **`4.23×`** (**`411.5 ms → 97.2 ms`**, `94.1%` prefix hit) and `0%` cross-image collision.
- **SP4 64H Double-Buffered FP8 CSA2 Restoration + Zero-Straggler MoE Scheduling**: Restores the fast 64-head pre-quantized FP8 CSA2 path under `--max-comp-len 1048576` (`-138 ms/32K`) and unifies zero-straggler strided scheduling across `W13`/`W2`, sustaining **`16,657 tok/s`** at `256K` cold stress (`17,331 tok/s` natural peak), **`499/499` `0-spill` SASS** (`0` odd `desc[URn]`), **`136/136` unit tests**, and **`0` new Xids**.

### What's New in `v1.1.0`

- **128B-Coalesced SMEM MoE W2 (`coal18`) + 4-Warp W13 (`M <= 16`)**: Eliminates unaligned 288 B row strides and idle tail lanes on TP4 (`inter = 576`) via 100% 128B-coalesced SMEM streaming + `s2_u64` packed scales (`cos_sim = 0.9999995`, `0` NaN/Inf across `M = 1..64`), cutting 40L MoE latency by `-4.4 ms` @ `M=6`, `-9.3 ms` @ `M=16`, and `-21.8 ms` @ `M=40`.
- **Zero-Quant Fused BF16-In MXFP8 MMA (`wq_b` / `wo_b`)**: Eliminates standalone activation quantization launches and SM drain barriers with **0-ULP bit-exact parity** vs. 2-pass reference across `M = 1..16`.
- **2-Stage Certified BF16 Top-64 LM-Head (`AllRowsTop64`)**: Extends exact BF16 Top-64 rescoring to `T > 0` sampling (`-1.03 ms/step` on concurrent `C4/C8`) with strict-aliasing UB eliminated.
- **Exact `/v1/completions` Tokenizer & Echo Spec Compliance**: Defaults `add_special_tokens` to `false` (matching official `tokenizer_config.json` `"add_bos_token": false`), achieving **`23,527 / 23,527`** short tokens (`1.29698` NLL, `Δ = +0.00148`) and **`31,430 / 31,430`** 32K tokens (`0.55291` NLL, `Δ = -0.00129`), plus full `echo=true` prompt prefix compliance.
- **Full Real-Silicon Zero-Loss Verification**: **100% pass rate** across agentic coding & tool tasks (`12/12` tasks, `15/15` decode gates) and long-context 2-hop retrieval (`24/24` needles up to `131K`), verified **`490/490` `0-spill` SASS** (`0` odd `desc[URn]`) and **`0` new Xids** across 9+ hours continuous 4-node operation.

### Key Architectural Pillars

- **100% Native Zero-Loss Numerical Contract (Hard-Coded, Zero Lossy Switches)**:
  - Loads Block-32 MXFP8 Attention/Shared MLP, Block-32 MXFP4 384-expert MoE, BF16 LM Head, `189 GiB` lossless FP8 Conditional Engram, and `32L` BF16 Vision directly from official `*.safetensors`.
  - Strict dual-model `/v1/models` with zero-overhead runtime BF16 LoRA (`r = 1`) hot-isolation (`DeepSeek-V4.1-Flash-1214-0104` + `DeepSeek-V4.1-Flash-1214-DGX0104-Uncensored`).
- **10-Crate Modular Pure-Rust Workspace**: Clean separation across `naizi-core`, `naizi-guard`, `naizi-vision`, `naizi-ffi`, `naizi-fabric`, `naizi-engram`, `naizi-kv`, `naizi-engine`, `naizi-serve`, and `naizi-cli` — **`0` runtime production `.unwrap()` / `.expect()` / `panic!()`**, **`0` Python files**, strict `-D warnings` CI gate, and pure Bash+awk SASS verification.
- **Blackwell `sm_121a` Zero-Spill Kernel Suite (`490/490`, `0 LOCAL / 0 STACK`, `0` odd `desc[URn]`)**:
  - **Ring-4 800GbE SP4 Pipeline**: Overlapped MXFP8 Reduce-Scatter fused with mHC post-combine & next-layer pre-norm, 1-shot fused `allgather_qkv_unpack_norm_rope_bf16`, and 3-phase async Split-L0/L1/L14 Engram overlap.
  - **Batched `B = 1..32` Speculative Decoding**: Mathematically unbiased Exact Maximal Coupling (EMC) for `T > 0` (`KL = 0`), 4-Branch Wide-Root Tree-DSpark (`K <= 8` + Chain-2), prompt-scoped 2-tier lossless `SpecMem`, and `O(1)` incremental BPE tail decoding.
- **Zero-Page-Cache `O_DIRECT` + `io_uring` Conditional Engram**: Streams `189 GiB` native Block-32 FP8 Engram tables directly from NVMe with **`0 B` OS page-cache bloat** and **100% bit-exact 3-bit packed in-RAM scales** (`2.14 GiB` resident for all `768M` rows).
- **3-Tier Hash-Sharded KV Pool & Zero-Copy CoW**: L0 packed FP4 GPU KV pages (`1M` context, `5,372` pages / `933.8 MiB/node`) + L2 cross-node CX-7 RDMA RAM slab + L3 `O_DIRECT` NVMe persistence, with automatic idle eviction & `3,072 MiB` UMA guard.
- **Full Production API & Safety Hardening**:
  - OpenAI `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/models` + Anthropic `/v1/messages`, `/v1/messages/count_tokens` + `/health`, Prometheus `/metrics`, `/v1/state/stats`.
  - **12-Path Fatal Watchdog** + RFC 8259 incremental JSON grammar FSM (`<think>` bypass) + streaming & non-streaming DSML `tool_calls` parser + pure-Rust 32L BF16 Vision pipeline (`JPEG/PNG/WebP/GIF/BMP` + SSRF guard).

---

## 2. Official Unmodified Model Weights (Hugging Face)

NaiZi runs exclusively on **100% unmodified official Hugging Face `safetensors`** with zero conversion or external quantization formats:

| Component | Hugging Face Repository | On-Disk Format | Architecture Specification |
| :--- | :--- | :--- | :--- |
| **Official Native Lossless Checkpoint (Backbone + 189 GiB Engram + 32L ViT)** | [**`deepseek-ai/DeepSeek-V4.1-Flash-1214`**](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | Native Block-32 **MXFP8** Attn/Shared + **MXFP4** 384-Expert MoE + **BF16** LM Head + **`189.0 GiB`** FP8 Engram + **`925.58 MiB`** BF16 ViT (`*.safetensors`) | `40L`, `H=5120`, `V=129,280`, `64` heads (`d=512`, `q_lora=1280`), `384` routed MoE (`inter=2304`, `top_k=6`, `1` shared), `SWA=128`, `hc_mult=4`, `max_ctx=1,048,576` (YaRN 16×), `3L` D-Spark MTP |

```bash
huggingface-cli download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --local-dir /data/models/DeepSeek-V4.1-Flash-1214
```

---

## 3. Real-Silicon Verified Benchmarks (TP4 + SP4 · `4× DGX Spark GB10`)

### Test Environment & Strict Verification Protocol

- **Cluster**: `4× NVIDIA DGX Spark (GB10)` (`512 GiB` aggregate LPDDR5X UMA, GPU clocks locked at `2197 MHz` on all 4 nodes, switchless `16× 200GbE` ConnectX-7 RoCEv2 Ring-4 fabric, `MTU 9000`, PCIe `MaxReadReq 4096B`)
- **Build & Launch**: Single **zero-env** `NaiZi v1.2.0` release binary (`499/499` `0-spill` SASS, `0` odd `desc[URn]`, `--parallel tp4 --max-slots 32 --max-chunk 32768 --max-comp-len 1048576`)
- **Strict Zero-Loss Protocol**: All measurements executed on **100% unmodified `deepseek-ai/DeepSeek-V4.1-Flash-1214`**, **`0%` FP4 activation quantization**, **`100%` Full Top-6 MoE routing**, and **`cached_tokens = [0, 0, 0]`** verified cold prefill.

### 3.1 Real-Silicon Performance & Fidelity Summary (`v1.2.0`)

| Category | `NaiZi v1.2.0` Result | Verified Real-Silicon Evidence |
| :--- | :---: | :--- |
| **Waterfill Concurrency (`C2–C16`)** | **`350.4 tok/s` (`C16`)** | `C2` **`154.26`** (`+18.2%`) · `C4` **`220.05`** (`+18.5%`) · `C8` **`272.76`** (`+13.0%`) · `C16` **`350.35 tok/s`** · Mixed `C8` **`186.65 tok/s`** |
| **Staggered C4 (`4× 15.4K` Cold)** | **`7.88 s` total wall** | `4/4` Cold (`cached = [0, 0, 0, 0]`) + `128`-tok decode · TTFTs `1.16 / 1.88 / 2.72 / 3.59 s` |
| **Cold Prefill & Warm Replay** | **`17,331 tok/s` peak** | Natural 128K **`17,331`** · Stress 256K **`16,657`** (`128K 16,602` / `64K 16,243` / `32K 15,366`) · Warm Replay **`5.35M–21.96M tok/s`** |
| **Interactive Decode (`C=1`)** | **`135.87 tok/s`** | Structured **`135.87`** (`277` burst) · Code Refactor **`115.01`** · Python `T=0.6` **`109.35`** (`T=0` **`108.27`**) · Prose **`71.18`** (`92.8` pk) |
| **Multi-Turn Vision Cache** | **`97.2 ms` (`4.23×`)** | Turn 1 Cold `411.5 ms` → Turn 2 Warm **`97.2 ms`** (`241/256` cached) · Diff Image `404.1 ms` (`0` cached — 100% isolated) |
| **Zero-Loss Fidelity & Silicon** | **`0-ULP / 0-Spill`** | **`499/499`** `0-spill` SASS (`max_reg=163`, `0` odd `desc[URn]`) · **`136/136`** tests · `0` non-finite NLL · Rank-2 LoRA `86.9 ms` · **`0` new Xids** |

### 3.2 Cold Prefill Scaling (`8K → 256K`, `cached_tokens = [0, 0, 0]`) & Warm Replay

| Prompt Depth | Cold Prefill Speed | Cold TTFT | Warm Replay Speed | Warm Replay TTFT | Cache Proof |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`8,192` tok (8K)** | **`12,720 tok/s`** | `0.644 s` | **`6.05M tok/s`** | `0.001 s` | `cached = [0, 0, 0]` |
| **`32,768` tok (32K)** | **`16,741 tok/s`** | `1.957 s` | **`12.95M tok/s`** | `0.003 s` | `cached = [0, 0, 0]` |
| **`65,536` tok (64K)** | **`17,216 tok/s`** | `3.807 s` | **`17.17M tok/s`** | `0.004 s` | `cached = [0, 0, 0]` |
| **`131,072` tok (128K)** | **`17,331 tok/s`** | `7.563 s` | **`21.96M tok/s`** | `0.006 s` | `cached = [0, 0, 0]` |
| **`262,144` tok (256K)** | **`17,199 tok/s`** | `15.242 s` | **`21.87M tok/s`** | `0.012 s` | `cached = [0, 0, 0]` |

### 3.3 Interactive Decode & Concurrency Stability Matrix

| Workload / Tier | Median (`tok/s`) | Measured Multi-Round Range | Per-Stream / TTFT | Verification |
| :--- | :---: | :---: | :---: | :--- |
| **Decode · Code (5 rounds)** | **`98.68`** | `95.1 – 100.6` (`< ±3%` jitter) | TTFT `0.223–0.225 s` | **5 / 5** gates PASS |
| **Decode · Prose (5 rounds)** | **`71.18`** | `66.5 – 92.8` (`92.8` peak) | TTFT `0.224–0.244 s` | **5 / 5** gates PASS |
| **Decode · Structured (5 rounds)** | **`133.03`** | `121.5 – 135.9` | TTFT `0.217–0.231 s` | **5 / 5** gates PASS |
| **Concurrency · `C1` (3 rounds)** | **`89.03`** | `79.4 / 89.0 / 91.6` | `96.12 tok/s` stream · `0.22 s` | Zero drops |
| **Concurrency · `C2` (3 rounds)** | **`130.47`** | `123.9 / 130.5 / 146.7` | `74.41 tok/s` stream · `0.31 s` | Zero drops |
| **Concurrency · `C4` (3 rounds)** | **`185.68`** | `183.0 / 185.7 / 192.9` | `52.12 tok/s` stream · `0.41 s` | Zero drops |
| **Concurrency · `C8` (3 rounds)** | **`241.49`** | `235.5 / 241.5 / 253.4` | `34.53 tok/s` stream · `0.61 s` | Zero drops |

### 3.4 Production Hardening, Numerical Parity & Stability Audit

| Certification Gate | Verified Real-Silicon Result | Status |
| :--- | :--- | :---: |
| **Prompt NLL Fidelity (`54,957` tok)** | Short **`1.29698`** (`23,527/23,527` exact, `Δ=+0.00148`) · 32K **`0.55291`** (`31,430/31,430` exact, `Δ=-0.00129`) · `0` non-finite | **PASS** |
| **GPU Kernel Numerical Parity** | Fused BF16-in MXFP8 (`wq_b/wo_b`, `M=1..16`) **0-ULP bit-exact** vs 2-pass · `4w W13 + coal18 W2` (`M=1..64`, `cnt=8`) **`cos_sim = 0.9999995`** | **PASS** |
| **Dual-Model LoRA + Tool + Vision + Fuzz** | Dual-model isolation · Stream/Non-stream Thinking + DSML `tool_calls` (OpenAI + Anthropic + Responses) · 32L BF16 Vision · 16-way mixed concurrency (`0 U+FFFD`) · 4-way TCP abort recovery · 7-case fuzzing (`0` 5xx) · 3× greedy bit-exact determinism | **PASS** |
| **Silicon, SASS & Continuous Uptime** | **`499 / 499` `0-Spill` SASS** (`max_reg=163`, `0` odd `desc[URn]`) · **`0` new Xids** across 4 nodes · `52.7°C` · `2197 MHz` · `20.7 GiB` free UMA | **PASS** |

---

## 4. Workspace Structure

```text
NaiZi/
├── Cargo.toml                  # 10-crate Pure Rust workspace (v1.2.0, MITNC-1.0)
├── ARCHITECTURE.md             # Deep dive into sm_121a kernels, Ring-4 RDMA, Engram, and KV pool
├── assets/
│   ├── naizi_logo.png          # Official NaiZi emblem
│   └── naizi_v1_2_benchmarks.png
├── crates/
│   ├── naizi-core/             # Model config, BF16 math, TP1..TP8 topology, 12-path FatalWatchdog
│   ├── naizi-guard/            # RFC 8259 JSON FSM, thinking/loop guards, GB10 UMA/thermal guards
│   ├── naizi-vision/           # Pure-Rust SOF0/1/2 JPEG/PNG/WebP/GIF/BMP + SSRF IP-pinning guard
│   ├── naizi-ffi/              # Checked CUDA/RDMA FFI bindings + GPU-less CI stub mode
│   ├── naizi-fabric/           # Dual-Rail 400GbE & Ring-4 800GbE CX-7 RoCEv2, NEON Ring-N, Auto-GID
│   ├── naizi-engram/           # O_DIRECT + io_uring 189 GiB FP8 Engram streamer + 3-bit scales
│   ├── naizi-kv/               # 3-Tier hash-sharded KV store (L0 GPU FP4 / L2 RDMA / L3 NVMe)
│   ├── naizi-engine/           # Rank-0 orchestrator, ForwardCtx, Native safetensors loader, N-rank RPC
│   ├── naizi-serve/            # Axum HTTP/SSE server, SchedulerLoop, SpecMem, streaming tool parser
│   └── naizi-cli/              # Unified CLI: probe | serve | worker | rank1 | bench
├── cuda/                       # Pure native Blackwell sm_121a kernels (MXFP8/MXFP4/CSA2/Ring-4/D-Spark/ViT)
└── scripts/
    ├── audit_sass.sh           # Pure Bash+awk strict 0-spill SASS verification gate
    ├── hw_tune.sh              # GB10 UMA sysctl, NVMe APST=0, CX-7 MaxReadReq 4KB, MTU 9000
    └── launch_cluster.sh       # 1-command unified TP1 / TP2 / TP4 cluster lifecycle manager
```

---

## 5. Quick Start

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

### Hardware Tuning & RDMA Auto-Discovery

```bash
# Tune GB10 UMA watermarks, NVMe APST, CX-7 4KB MaxReadReq & MTU 9000
sudo ./scripts/hw_tune.sh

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

### Health & Telemetry Endpoints

```bash
curl -s http://127.0.0.1:8100/health | jq
curl -s http://127.0.0.1:8100/v1/state/stats | jq
curl -s http://127.0.0.1:8100/metrics
```

---

## 6. Contributors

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

## 7. License

Licensed under the **[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)** (`SPDX-License-Identifier: LicenseRef-MITNC-1.0`, upstream specification: [the-shop/mitnc](https://github.com/the-shop/mitnc)). See [LICENSE](LICENSE) for full terms.
