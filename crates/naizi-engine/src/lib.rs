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
//! - `cert_head`: 0-ULP 2-plane split-nibble LM-head certification, compact UE8M0 scales, causal L20 gate
//! - `orchestrator`: Rank-0 coordinator with 12-path `FatalWatchdog` & `Result`-based hot path
//! - `worker`: Generic N-rank worker daemon (`run_worker` / `run_rank1_worker`)

pub mod cert_head;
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

pub use cert_head::{
    certify_hi4_dot_interval, integer_gumbel_bounds, split_nibble_decode, split_nibble_encode,
    NaiziCompactUe8m0, NaiziL20CausalGate,
};
pub use engram_worker::DsparkStats;
pub use lora::LoraAdapterGpu;
pub use naizi_core::ParallelMode;
pub use naizi_ffi::{DsparkSampleParams, ValIdPair};
pub use orchestrator::NaiZiEngine;
pub use scratch::{compute_yoco_chunk_plan, yoco_keep_tokens, HeadMode};
pub use worker::{default_ring4_rails_for_rank, run_rank1_worker, run_worker, run_worker_with_options, Ring4Rails};

use anyhow::Result;

/// Pluggable precision/execution backend seam (enables 100% native MXFP8/MXFP4/BF16 on 1x/2x/4x/8x GB10
/// to share the exact same `naizi-serve`, `naizi-guard`, `naizi-vision`, and `naizi-cli` layers).
pub trait ForwardBackend: Send {
    fn backend_name(&self) -> &'static str;
    fn parallel_mode(&self) -> ParallelMode;
    fn max_context_tokens(&self) -> usize;
    fn is_healthy(&self) -> bool;
    fn reset_slot(&mut self, slot_id: i32) -> Result<()>;
}

impl ForwardBackend for NaiZiEngine {
    fn backend_name(&self) -> &'static str {
        "naizi-native-sm121a"
    }

    fn parallel_mode(&self) -> ParallelMode {
        self.parallel_mode
    }

    fn max_context_tokens(&self) -> usize {
        self.max_comp_len
    }

    fn is_healthy(&self) -> bool {
        !self.watchdog.is_tripped()
    }

    fn reset_slot(&mut self, slot_id: i32) -> Result<()> {
        NaiZiEngine::reset_slot(self, slot_id);
        Ok(())
    }
}
