//! NaiZi Engine — Modular Multi-Node Distributed Inference Core (`naizi-engine`).
//!
//! Cleanly decomposed into focused modules:
//! - `loader`: Zero-disk Safetensors single-slab arena loader & multi-worker streamer
//! - `rpc`: Binary RPC wire codec + generic `WorkerRpcPool` (`Vec<TcpStream>`)
//! - `scratch`: GPU scratch allocator & YOCO Layer-20 compaction planner
//! - `forward`: 40-layer Blackwell `sm_121a` forward emitter
//! - `dspark`: 3-layer D-Spark + Binary-Root Tree + Markov-256 emitter
//! - `runner`: Local GPU execution engine (Paged FP4 CoW KV, CUDA Graph LRU, Vision)
//! - `engram_worker`: Async `io_uring` + `O_DIRECT` Engram prefetcher
//! - `orchestrator`: Rank-0 coordinator with 12-path `FatalWatchdog` & `Result`-based hot path
//! - `worker`: Generic N-rank worker daemon (`run_worker` / `run_rank1_worker`)

pub mod dspark;
pub mod engram_worker;
pub mod forward;
pub mod loader;
pub mod loader_exl3;
pub mod loader_native;
pub mod lora;
pub mod orchestrator;
pub mod rpc;
pub mod runner;
pub mod scratch;
pub mod worker;

pub use engram_worker::DsparkStats;
pub use lora::LoraAdapterGpu;
pub use naizi_core::ParallelMode;
pub use naizi_ffi::{DsparkSampleParams, ValIdPair};
pub use orchestrator::NaiZiEngine;
pub use scratch::{compute_yoco_chunk_plan, yoco_keep_tokens, HeadMode};
pub use worker::{default_ring4_rails_for_rank, run_rank1_worker, run_worker, run_worker_with_options, Ring4Rails};
