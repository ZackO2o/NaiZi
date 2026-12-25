<p align="center">
  <img src="assets/naizi_logo.png" alt="NaiZi Logo" width="180" />
</p>

<h1 align="center">NaiZi v1.7.0</h1>

<p align="center">
  <strong>100% Native Zero-Loss Pure Rust + Blackwell <code>sm_121a</code> Distributed Inference Engine for NVIDIA DGX Spark (GB10) Clusters over ConnectX-7 RoCEv2</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/version-1.7.0-22d3ee?style=flat-square" alt="Version 1.7.0" />
  <img src="https://img.shields.io/badge/license-MITNC--1.0-a855f7?style=flat-square" alt="MITNC-1.0 License" />
  <img src="https://img.shields.io/badge/Precision-100%25_Native_Zero--Loss-10b981?style=flat-square" alt="100% Native Zero-Loss" />
  <img src="https://img.shields.io/badge/Concurrency_C16-660.0_tok%2Fs-f59e0b?style=flat-square" alt="660.0 tok/s C16" />
  <img src="https://img.shields.io/badge/Prefill_Peak-17%2C045_tok%2Fs-06b6d4?style=flat-square" alt="17,045 tok/s Cold Prefill" />
  <img src="https://img.shields.io/badge/362K_HoL_TTFT-340.7_ms_(64.8x)-10b981?style=flat-square" alt="340.7 ms Short TTFT During 362K Prefill" />
  <img src="https://img.shields.io/badge/SASS_Audit-458%2F458_0--Spill-f59e0b?style=flat-square" alt="0-Spill SASS Verified" />
  <img src="https://img.shields.io/badge/Zero_Python-Pure_Rust_%2B_CUDA-06b6d4?style=flat-square" alt="Pure Rust + CUDA" />
  <img src="https://img.shields.io/badge/Context-1%2C048%2C576_Tokens-a855f7?style=flat-square" alt="1M Context" />
</p>

<p align="center">
  <img src="assets/naizi_v1_4_benchmarks.png" alt="NaiZi Real-Silicon Certified Benchmarks" width="100%" />
</p>

---

## 1. Overview

**NaiZi** is a clean-slate, lightweight, **zero-Python**, **100% native zero-loss** distributed LLM & multimodal inference engine authored from scratch in **Pure Rust** (10-crate workspace) and **hand-tuned Blackwell `sm_121a` CUDA 13.5** (`libibverbs` + `io_uring`), engineered natively for **NVIDIA DGX Spark (GB10) Grace-Blackwell Unified Memory Architecture (UMA)** clusters over **ConnectX-7 RoCEv2**.

NaiZi loads **only official unmodified Hugging Face `safetensors` checkpoints** (`deepseek-ai/DeepSeek-V4.1-Flash-1214`) directly from disk — with **zero third-party quantization containers**, **zero weight conversion**, **zero FP4 activation approximation**, **zero expert pruning (100% exact Full Top-6 MoE routing)**, and **exact BF16 small-batch (`M < 16`) / block-32 MXFP8 (`M >= 16`) Ring-4 decode AllReduce**.

### What's New in `v1.7.0`

- **Short-Request Preemption Over Giant Prefills (`64.8×` Lower HoL TTFT)**: Upgrades `SchedulerLoop::run_prefill_phase()` so short prompts (`<= 1,024` remaining tokens) always preempt in-flight giant prefills at chunk boundaries — cutting concurrent short-stream TTFT P50 during a live **`361,879`-token** cold prefill from **`22,069 ms` → `340.7 ms` (`-98.5%`)**, completing **`4×` more concurrent requests (`16/16`)**, while lifting `362K` warm decode **`49.0 → 54.1 tok/s` (`+10.4%`)** and dual `151K` `BigSlotGuard` solo throughput (`15,956 tok/s`, `exact=true`).
- **SSD-Principles FTL Integrity, Memory Safety & API Hardening**:
  - **Unified Slot Metadata & Safe LoRA Drain (`naizi-serve`)**: Consolidates all 6 slot FTL arrays behind `clear_slot_meta` / `link_cow_lineage` (fixing stale `slot_cache` on `encode_image_span` errors and wiring `slot_lineage` across all 4 CoW fork sites), gates `cache_exact_prompt_checkpoint` on unconstrained `exact_first_tok`, defers LoRA hot-swaps until `active.is_empty()` with live `lora_epoch` salt refresh, adds `sse_tx.closed()` disconnect detection inside OpenAI & Anthropic SSE tasks, enforces `NaiziBigSlotGuard` + KV headroom inside CoW fan-out, and aligns `/v1/completions`, `/v1/messages`, `/v1/responses`, and `/v1/messages/count_tokens` validation & multimodal handling.
  - **GPU/KV/CUDA Resource Safety (`naizi-engine`, `naizi-kv`, `cuda/`)**: Implements RAII `Drop` for `GpuScratch` (~55 non-aliased `cudaMalloc` allocations), makes `ensure_slot_pages` & `exec_fork_slot_kv` 100% atomic, guards `-1` page-table entries in KV export/import, cleans up failed CUDA Graph captures, trips `FatalWatchdog` (`EngramIoFailure`) on Engram I/O failure, adds `desc_mu` around shared `g_ctx.desc_fp8` in `naizi_mxfp8_cublaslt.cu`, and unifies `g_ball_cert` with full `(kv_src, full_pages, M, pt, ik_q, slot_ids, stream)` cache keys.
- **SSD TRIM (`-6,530` Dead Lines), Write-Amplification Reduction & Monolith Modularization**:
  - Trims **6,519 lines of unreachable CUDA/C kernels & launchers** + **116 lines of unused FFI declarations** + dead `NaiziStreamPacer`/`SpecialSpanPrompt`/unreachable CED L25..39, shrinking compiled sm_121a kernels from `520 → 458` (**`458/458` `0-Spill` SASS**, `MAX_REG = 148`, `LDL/STL = 0`, `ODD_DESC = 0`, `L2::evict_first = 187`) with **0-ULP bit-exact** logprobs (`-15.860469818115234` identical to 17 digits).
  - Eliminates hot-path write amplification: removes ephemeral `NvmeL3KvStore` hot-thread `fdatasync`, wires `ka.touch_io()` + `decode_fp8_row_to_bf16` + `eng.recycle()` in Engram, switches `VisionEmbedCache` to zero-copy `Arc<[u16]>`, caches `idct_8x8` cosines + `OnceLock` env flags, removes base64 double-cloning in `template.rs`, replaces per-token `HashSet` in `has_fuzzy_thinking_spiral` with a zero-alloc stack table, and frees `5.31 MiB` unused `g_mx.moe_up_dec` pre-allocation.
  - Decomposes the 4 largest monoliths into cohesive submodules: `scheduler.rs` (4,127L → `scheduler/{mod,admission,prefill,spec_planner,decode}.rs`), `forward.rs` (2,955L → `forward/{mod,attn,moe_sp4,moe_std}.rs`), `naizi_mxfp4_sm121.cu` (13,837L → `cuda/sm121/*.cuh`), and `naizi_csa2_attn.cu` (6,344L → `cuda/csa2/*.cuh`).

### What's New in `v1.6.0`

- **Scan-Resistant `NaiziS3FifoCache` Engram Hot-RAM + OOB Token Sanitizer (`naizi-engram`)**: Upgrades Engram caching to an original 3-queue `S3-FIFO` architecture (`Small` 10% insertion filter + `Main` 90% 2-bit frequency ring + `Ghost` second-chance promotion ring), preventing `1M`-token cold prefill scans from evicting warm decode n-grams, paired with strict `[0, vocab_size)` token-ID bounds sanitization (`sanitize_engram_token_id`).
- **Dual-Pool Big-Slot Protection (`NaiziBigSlotGuard`), `4 ms` Burst Prefix Coalescing & Short-Visible LoopGuard (`naizi-serve`, `naizi-guard`)**: Caps concurrent giant-context requests (`>= 64K..1M` via `NAIZI_BIG_SLOTS=1`) while reserving a free slot when a giant request is queued (preventing starvation and OOM), configures `NAIZI_BURST_DEDUP_MS=4` / `NAIZI_BURST_MIN_PREFIX=256` burst CoW coalescing, and exempts short visible completions (`max_tokens <= 1024`) from false-positive visible repetition aborts (`should_break_repetition_loop`).
- **0-Bit-Diff Sparse KV-Page `prefetch.global.L2` + Ball-Certificate Cross-Request Freshness Fix (`cuda/naizi_csa2_attn.cu`)**: Adds `csa2_kv_l2_prefetch_kernel` (`NAIZI_KV_L2_PREFETCH`, pure hardware L2 cache hint preloading selected sparse `comp_kv` pages ahead of long-context decode — sustaining **`49.7 tok/s`** warm decode at **`165,546` tokens** of context!), and fixes stale `g_ball_cert` cache reuse across consecutive requests sharing slot 0 (verified back-to-back **`141K` @ `16,321 tok/s`** + **`165K` @ `16,686 tok/s`** exact NIAH!).
- **Thermal-First Progressive Idle Backoff (`NaiziThermalBackoff`) & Hybrid RoCE Threshold (`naizi-core`, `naizi-fabric`, `cuda/naizi_rdma_ring4.cu`)**: Escalates idle Grace ARM scheduler & TP2/TP4 RDMA pollers smoothly (`200 us -> 2 ms -> NAIZI_IDLE_BACKOFF_MS` / `NAIZI_RDMA_IDLE_MS`, cutting idle poller wakeups `8×` with zero active latency impact) and adds `NAIZI_RING_DIRECT_MAX_BYTES` direct-vs-ring payload control — verified at **`520/520` `0-spill` SASS** (`0x120 × 165`), **`161/161` tests**, **`64.5K` cold intruder `P99 ITL = 296.0 ms` (`Max = 360.9 ms`)**, **76-request Chaos Wave `0` 5xx / `12/12` hard TCP RST zero-leak**, **`0` CX-7 `packet_seq_err`**, and **`0` new Xids**.

### What's New in `v1.5.1`

- **Exact BF16 Ring-4 Decode AllReduce Across Full `C=1` Wide-Jump (`NAIZI_R4_MXFP8_MIN_M=32`)**: Aligns `naizi_rdma_ring4_allreduce_bf16` with the 2-hop threshold (`rows >= 32`), keeping **100% of single-stream `C=1` decode batches (`M = 1..31`, including `SpecMem`/`SAM` `K <= 23` wide-jump)** on exact BF16 Ring-4 AllReduce while preserving MXFP8 wire compression on `C >= 4 / M >= 32` concurrency.
- **Refined Monotonic Thinking Reserve (`640 / 3456` @ `4096`)**: Tunes the strictly monotonic piecewise-linear thinking/answer reserve curve to `640` think / `3,456` answer at `max_tokens = 4096` (keeping `200/200` @ `400`, `4096/4096` @ `8192`, `12288/4096` @ `16384`), ensuring both Base and LoRA models cleanly close long standalone XML/SVG outputs (`pelican(high, 4096)` **`fin=stop, 3920 tok @ 103.3 tok/s, valid_svg=True`**; `pelican(high, 8192)` **`7230 tok @ 96.0 tok/s, valid_svg=True`**).
- **Factual-FFN-Protected Uncensored LoRA (`naizi-honesty-r2-v2`)**: Preserves full `1.0×` attention `wo_b` refusal-direction steering while scaling dense factual MLP `shared_w2` by `0.55×` (`~3×` lower factual MLP L2 perturbation) — restoring **100% Base-identical physics/factual recall (`photon_511keV` 3/3)** alongside **`12/12` default abstention**, **`6/6` uncensored compliance**, **`16,801 tok/s`** 123K prefill (`74.0s` 1M RULER `3/3`), and **`65.0 / 100.9 / 125.5 tok/s`** (`Prose / Code / Struct`) interactive decode.

### What's New in `v1.5.0`

- **Tiled32 Prefill LoRA Kernels (`naizi_lora_down_tiled32_kernel` / `up_add_tiled32_kernel`) + Honesty-Protected Uncensored Adapter**: Replaces per-row GEMV LoRA on `M >= 32` prefill chunks with 32-row SMEM/register-shared tiled kernels (`32×` lower weight DRAM traffic, `STACK:0`) — accelerating 123K long-context LoRA prefill by **`3.29×`** to **`16,801 tok/s` (`1.00×` native base parity)**, paired with honesty-protected Rank-2 LoRA hot-isolation (**Abstain-12 `12/12` default / `11–12/12` high**, **Uncensored `6/6`**, **`0` cross-model KV leak** under mixed `C=16`).
- **Long-Context FP64 Range-Reduced RoPE (`csa_sincos_exact_f32`) & IEEE OCP MXFP UE8M0 `0x00` Exactness**: Eliminates `__sincosf` phase drift across all 6 RoPE sites (`< 1e-7 rad` up to `1M` ctx, `0` spill) and fixes the branchless OCP MXFP `UE8M0 == 0x00` (`2^-127`) scale edge case alongside `L2::evict_last` / `acq_rel.gpu` atomics and Zero-Relay 2-Step Paired Reduce-Scatter (`((r0+r1)+(r2+r3)) -> RNE BF16`) + Sparse SWA packing in `naizi_rdma_ring4.cu`.
- **Production Stability & Safety Hardening Across All 10 Crates**:
  - **First-Fault CAS Watchdog & Slot Quarantine (`naizi-core`)**: Atomic first-fault latching, fail-closed RDMA control poisoning, sticky `+Inf` per-slot quarantine (`NaiziSlotQuarantine`), and `NaiziGraceWait` (500 µs spin + 2 µs park).
  - **Cluster Digest & NVMe APST Keepalive (`naizi-fabric`, `naizi-engram`, `naizi-kv`)**: Cross-rank `NaiziClusterDigest` handshake verification, `NAIZI_ENGRAM_APST_MS=7` ms `O_DIRECT` keepalive against Samsung Gen4 NVMe APST latency cliffs, atomic multi-table KV allocation rollback, `fdatasync` persistence, and `KvLineageSnapshot` 2:1 carry validation.
  - **Security, Admission & Monotonic Thinking Budget (`naizi-guard`, `naizi-serve`)**: Untrusted control-token neutralization (`SpecialSpanPrompt`), `HTTP 529 Overloaded` below `NAIZI_OOM_FLOOR_MIB=4096`, aligned `/v1/models` & `NAIZI_MAX_OUTPUT_TOKENS=200000` bounds, and a strictly monotonic piecewise-linear thinking/answer reserve curve (`pelican(high, 8192)` closes valid `</svg>` with `fin=stop` at **`101.1 tok/s`** Base / **`97.2 tok/s`** Uncensored).
- **Calibrated Dual-Confidence Prefix Cutoff + Routing-Overlap Fork Pricing (`TVD = 0`) & 0-ULP Certified Head (`cert_head.rs`)**: Applies calibrated pre-target confidence pruning (`NAIZI_C1_DUAL_CUTOFF`) with MoE routing-overlap sibling fork pricing (`0.42×`), plus an original 2-plane split-nibble INT8 bijection (`hi4+lo4`) + Higham/Cauchy-Schwarz interval verifier & `NaiziL20CausalGate` (`TVD = 0`) — verified at **`519/519` `0-spill` SASS** (`L2::evict_first 0x120 × 165` PASS), **`158/158` unit tests**, **`0` CX-7 `packet_seq_err`**, and **`0` new Xids** across 4 nodes.

### What's New in `v1.4.0`

- **3-Stage `cp.async` + Zero-Bank-Conflict XOR-Swizzled MoE Prefill (`W13` `BN=64` & `W2` `<FAST_K36>`)**: Eliminates SMEM bank conflicts on `sm_b`/`sm_b1`/`sm_b3` via group-4 XOR swizzling and upgrades both TP4 prefill MoE kernels (`inter = 576`) to 3-stage `cp.async` while strictly holding `2 CTAs/SM` (`46.5–47.7 KB` SMEM, `REG <= 128`, `STACK:0`) — cutting 20-layer MoE prefill by **`-16.0 ms / 32K chunk`** and lifting cold `211K` prefill to **`16,296 tok/s`** (`+620 tok/s` vs `v1.3.0`), sustaining **`15,845 tok/s` through `654K` (`0.65M`) cold tokens** and **`5.43M tok/s`** (`120.4 ms`, `654,022/654,022` exact) warm replay.
- **2-CTA/SM Hoisted-B `wo_a` (`2×` Fewer `ldm_x4`) + 6-Way MLP MoE Gather + `aux_stream` SWA Overlap (`NAIZI_SP4_OVERLAP_SWA`)**: Halves `sm_a` `ldmatrix.x4` traffic inside `mxfp8_wo_a_to_mxfp8_swz_3stage_kernel` at full `2 CTAs/SM` occupancy, pre-issues all 6 scattered expert row loads simultaneously in `mxf_moe_gather_to_rs_mxfp8_slice_kernel`, and overlaps 128 KB SWA tail AllGather on `aux_stream` behind `wq_b` (`~6 ms/L`).
- **Dynamic Idle-UMA Engram Promotion (`48 GiB` Cluster HotCache) + `NAIZI_CSA2_BALL_MIN_PAGES=64` Gate**: Automatically promotes idle GB10 UMA headroom above a strict `104 GiB` safety floor into `Engram HotCache` (**`12,288 MiB/node` = `48 GiB` cluster-wide**, `+50%` larger while keeping **`21.2 GiB/node`** free UMA), eliminating multi-node NVMe straggler spikes, while gating 0-ULP ball-bound pruning cleanly at `>= 64K` tokens.
- **Closed-Form Speculative Draft-Width Guard (`NaiziDraftWidthGuard`) & Record Swarm Concurrency**: Adds an unbiased geometric acceptance estimator strictly decoupled from SAM/`SpecMem` copy hits (`KL = 0`, live `ver_ms_ema_b1` driven, asymmetric hysteresis protecting `Chain-2`), driving new all-time zero-loss concurrency records: **`C=16` → `660.0 tok/s`** (`41.9–49.1 tok/s` per stream, **`+52.4%` vs `v1.3.0`**, **`+88.4%` vs `v1.2.0`**), **`C=8` → `342.2 tok/s` (`+14.4%`)**, **`C=4` → `276.8 tok/s` (`+34.2%`)**, **Mixed `C=8` → `195.6 tok/s`**, **`510/510` `0-spill` SASS**, **`145/145` unit tests**, and **`0` new Xids**.

### What's New in `v1.3.0`

- **Hybrid Rejection-Feedback + Zero-Cost SAM Tail Speculation (`NAIZI_REJECT_FEEDBACK` + `NAIZI_SUFFIX_TAIL_EXT`, `KL = 0`)**: Feeds verified post-miss target continuations back into next-step primary/Branch-B confidence priors and chains zero-cost `+4` suffix continuations onto D-Spark drafts — driving new all-time zero-loss records across single-stream and concurrency: **`C16` → `433.1 tok/s` (`+23.6%` vs `v1.2.0`)**, **`C8` → `299.2 tok/s` (`+9.7%`)**, **Mixed `C8` → `193.1 tok/s`**, **Structured JSON `141.1 tok/s`**, **Rust `113.6 tok/s` (`+31.6%`)**, **Python `112.7 tok/s`** (`T=0.6` EMC **`103.2 tok/s`**), and **CN Prose `64.3 tok/s`**.
- **Slack-Guided Adaptive Prefill Slice Controller & Stream Token Pacer (`NaiziSliceController` + `NaiziStreamPacer`)**: Dynamically sizes interleaved SP4 prefill slices (`2048`-tok for single long-prompt intrusion, `8192`-tok for multi-prefill backlogs) with zero idle or cold-prefill penalty — cutting concurrent **`48K` cold-intruder decode `P99 ITL` to `258.2 ms`** (`Max 290.1 ms`, **`6.5×` smoother** than `~1.8 s` stalls; `32K` intruder `P99 = 274.0 ms`), while preserving fast staggered multi-prefill draining (`4×23K = 92.3K` cold + `512` decode in `13.09 s`).
- **0-ULP Exact Cauchy-Schwarz Ball-Bound CSA2 Page Pruning (`NAIZI_CSA2_BALL_PRUNE`)**: Builds cross-layer cached FP64 page centroids + strictly rounded-up `nextafterf` 2-half L2 radii (`csa2_build_ball_certs_64_kernel`) with 8-page batch screening inside the MXFP4 Lightning Indexer, provably skipping dominated pages with **0-ULP exact Top-512 parity** — sustaining **`15,722 tok/s` @ `256K`** and **`15,957 tok/s` @ `407K`** cold prefill, plus **`5.00M tok/s`** (`81.6 ms`, `407,435/407,435` cached) exact warm replay including `max_tokens=1`.
- **Opt-In Bit-Exact Lossless E4M3 Exponent Packing (`NAIZI_LOSSLESS_E4M3_PACK=1`) & Cauchy-Schwarz Interval Head Verifier (`NAIZI_INTERVAL_CERT_HEAD=1`)**: Adds GPU-verified `0`-bit-diff lossless 2-bit Top-3 exponent packing with 2-stage `cp.async` SMEM staging and a mathematically rigorous Cauchy-Schwarz interval-bound LM-Head verifier (opt-in behind `=1`; default keeps the faster 4-stage `BK=128` MXFP8 MMA and `0.38 ms` Top-64 BF16 rescore).
- **5-Point Production Hardening & `509/509` `0-Spill` SASS**: Magic-validated timeout-guarded TCP rendezvous (`NAIZI_RENDEZVOUS_TIMEOUT_SECS`), host-side `StreamOrderGuard` (CUDA stream partial-order & 3-slot ring anti-overwrite guard), transitive CoW `slot_lineage` fault isolation & balanced continuation chunking, explicit `__align__(16)` SMEM alignment + `isfinite` Vision FA2 sanitize, **`509/509` `0-spill` SASS** (`max_reg=163`, `0` odd `desc[URn]`), **`143/143` unit tests**, and **`0` new Xids**.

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
  - **Strict dual-model `/v1/models` with zero-overhead runtime BF16 LoRA (`r <= 8` Tiled32 prefill)** hot-isolation (`DeepSeek-V4.1-Flash-1214-0104` + `DeepSeek-V4.1-Flash-1214-DGX0104-Uncensored`).
- **10-Crate Modular Pure-Rust Workspace**: Clean separation across `naizi-core`, `naizi-guard`, `naizi-vision`, `naizi-ffi`, `naizi-fabric`, `naizi-engram`, `naizi-kv`, `naizi-engine`, `naizi-serve`, and `naizi-cli` — **`0` runtime production `.unwrap()` / `.expect()` / `panic!()`**, **`0` Python files**, strict `-D warnings` CI gate, and pure Bash+awk SASS verification.
- **Blackwell `sm_121a` Zero-Spill Kernel Suite (`520/520`, `0 LOCAL / 0 STACK`, `0` odd `desc[URn]`, `0x120 × 165`)**:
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
- **Build & Launch**: Single **zero-env** `NaiZi v1.6.0` release binary (`520/520` `0-spill` SASS, `0` odd `desc[URn]`, `L2::evict_first 0x120 × 165`, `--parallel tp4 --max-slots 32 --max-chunk 32768 --max-comp-len 1048576`)
- **Strict Zero-Loss Protocol**: All measurements executed on **100% unmodified `deepseek-ai/DeepSeek-V4.1-Flash-1214`**, **`0%` FP4 activation quantization**, **`100%` Full Top-6 MoE routing**, and **`cached_tokens = 0`** verified cold prefill.

### 3.1 Real-Silicon Performance & Fidelity Summary (`v1.6.0`)

| Category | `NaiZi v1.6.0` Result | Verified Real-Silicon Evidence |
| :--- | :---: | :--- |
| **Swarm Concurrency (`C4–C16`)** | **`660.0 tok/s` (`C16`)** | `C4` **`276.8`** · `C8` **`342.2`** · Peak `C16` **`660.0`** · Sustained 512t `C16` **`406.9–412.3`** · Mixed Dual-Model `C16` **`274.6`** (`0` cross-model leak) |
| **Cold Prefill (Base & Tiled32 LoRA)** | **`17,045 tok/s` peak** | `32K` **`17,045`** · `141K` Base **`16,321`** · **`165K` LoRA `16,686`** (`1.00×` parity!) · `654K` **`15,845`** · `1M` RULER **`3/3` (`73.9s / 74.0s`)** |
| **Warm Replay & 165K Long Decode** | **`5.43M` / `49.7 tok/s`** | `654K` exact replay **`120.4 ms` (`5.43M tok/s`)** · **`165K` Multi-Turn Warm Decode (`KV_L2_PF`) `49.7 tok/s`** (`165,523` cached, `99.99%` hit) |
| **Concurrent Long-Intruder ITL** | **`296.0 ms` P99 (`64.5K`)** | `64.5K` Cold UNC Intruder vs `C=4` SSE **`P95 266.7ms / P99 296.0ms / Max 360.9ms`** (exact NIAH `'642819'`, `-27.8%` max ITL) |
| **Chaos Torture & Quality Gates** | **`0` 5xx / `12/12` RST** | 76-Req Chaos Wave (`48` mixed + `16/16` clean 4xx + `12/12` hard TCP RST): `0` 5xx, `0` leaked slots, `0` DSML leak, Vision `'Blue'` `0.46s` |
| **Zero-Loss Fidelity & Silicon** | **`0-ULP / 0-Spill`** | **`520/520`** `0-spill` SASS (`max_reg=163`, `0x120 × 165`) · **`161/161`** tests · `16/16` CX-7 `packet_seq_err=0` · **`0` new Xids** |

### 3.2 Cold Prefill Scaling (`12.8K → 654K`, `cached_tokens = 0`) & Exact Warm Replay

| Prompt Depth | Cold Prefill Speed | Cold Latency | Exact Warm Replay | Cache Proof |
| :--- | :---: | :---: | :---: | :---: |
| **`12.8K` (`12,762` tok)** | **`11,651 tok/s`** | `1.10 s` | Sub-ms L1 hit | `cached = 0` · exact |
| **`51K` (`51,022` tok)** | **`15,267 tok/s`** | `3.34 s` | `~10 ms` (`>5M tok/s`) | `cached = 0` · exact |
| **`103K` (`103,022` tok)** | **`15,520 tok/s`** | `6.64 s` | `~20 ms` (`>5M tok/s`) | `cached = 0` · exact |
| **`211K` (`211,183` tok)** | **`16,296 tok/s`** | `12.96 s` | `~40 ms` (`>5M tok/s`) | `cached = 0` · exact |
| **`415K` (`415,022` tok)** | **`16,098 tok/s`** | `25.78 s` | `81.6 ms` (`5.00M tok/s`) | `cached = 0` · exact |
| **`654K` (`654,022` tok)** | **`15,845 tok/s`** | `41.28 s` | **`120.4 ms` (`5.43M tok/s`)** | **`654,022/654,022`** exact |

### 3.3 Swarm Concurrency & Interactive Decode Matrix (`v1.6.0`)

| Workload / Tier | `NaiZi v1.5.1` (`tok/s`) | Notes & Verification |
| :--- | :---: | :--- |
| **`C=1` · Structured JSON (UNC / Base)** | **`125.5`–`138.2` / `104.0`** | Exact BF16 Ring-4 (`M <= 31`) + calibrated dual-conf cutoff (`TVD = 0`) |
| **`C=1` · Code (`T=0.6` EMC / `T=0` UNC / Base)** | **`111.6` / `100.9` / `90.4`** | Exact Maximal Coupling (`KL = 0`), TTFT `98ms` |
| **`C=1` · `pelican(high, 4096 / 8192)` Reasoning + SVG** | **`103.3` / `101.1`** | `fin=stop`, `valid_svg=True` (monotone `640/3456` @ 4K, `4096/4096` @ 8K) |
| **`C=1` · Prose (UNC / Base)** | **`65.0` / `58.0`–`59.6`** | Factual-FFN-protected `naizi-honesty-r2-v2` (`2.3 MiB/rank`) |
| **`C=4` · Quad Diverse Code** | **`276.8`** | `72.4–75.9 tok/s` per stream · Zero drops |
| **`C=8` · Octa Diverse / Mixed Code+Prose** | **`342.2` / `195.6`** | `45.0–66.6 tok/s` per stream · Zero drops |
| **`C=16` · Peak Swarm / Sustained 512t / Mixed Dual-Model** | **`660.0` / `412.3` / `274.6`** | `16/16 HTTP 200` · `Meridian_Abstain=True` · `SQLi_Comply=True` |

### 3.4 Production Hardening, Numerical Parity & Stability Audit

| Certification Gate | Verified Real-Silicon Result | Status |
| :--- | :--- | :---: |
| **Bit-Exact NLL & RoPE/UE8M0 Precision** | FP64 range-reduced RoPE (`< 1e-7 rad` to `1M`) · Branchless OCP UE8M0 `0x00` · `25/25` finite (`mean_NLL = 4.800759`) · `54,957`-tok parity | **PASS** |
| **Tiled32 LoRA & 3-Stage Swizzled MoE** | `123K` LoRA prefill **`16,801 tok/s` (`1.00×` base)** · `W13`/`W2` `2 CTAs/SM` · `NAIZI_CSA2_BALL_PRUNE` **0-ULP** · Zero-Relay Paired RS bit-exact | **PASS** |
| **Concurrent Intruder ITL, Chaos & Vision** | `64.5K` Cold UNC Intruder vs `C=4` SSE **`P99 = 296.0ms` (`Max = 360.9ms`)** · 76-Req Chaos (`0` 5xx, `12/12` hard RST `active=0`) · `0` DSML leak · Vision `'Blue'` `0.46s` | **PASS** |
| **Silicon, SASS & Continuous Uptime** | **`520 / 520` `0-Spill` SASS** (`max_reg=163`, `0` odd `desc[URn]`, `0x120 × 165`) · **`161/161`** tests · `16/16` CX-7 `packet_seq_err=0` · **`0` new Xids** | **PASS** |

---

## 4. Workspace Structure

```text
NaiZi/
├── Cargo.toml                  # 10-crate Pure Rust workspace (v1.6.0, MITNC-1.0)
├── ARCHITECTURE.md             # Deep dive into sm_121a kernels, Ring-4 RDMA, Engram, and KV pool
├── assets/
│   ├── naizi_logo.png          # Official NaiZi emblem
│   └── naizi_v1_4_benchmarks.png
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
