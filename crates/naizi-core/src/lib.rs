//! NaiZi Core — Model Config, Generic N-Rank Topology, BF16 Utilities, and 12-Path Fatal Watchdog.

pub mod bf16;
pub mod config;
pub mod topology;
pub mod watchdog;

pub use bf16::{bf16_bits_to_f32, f32_to_bf16_bits};
pub use config::{ModelConfig, RopeScaling, TextConfig, VisionConfig};
pub use topology::{ClusterTopology, ParallelMode};
pub use watchdog::{
    FatalFaultKind, FatalWatchdog, NaiziGraceWait, NaiziSlotQuarantine, NaiziThermalBackoff,
    FAULT_SCORE_F64,
};
