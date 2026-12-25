//! NaiZi Fabric — Pluggable N-Rank Collective Communication (`TP=1 Local`, `TP=2 Dual-Rail P2P`, `TP=4/8 RingN`).

pub mod p2p;
pub mod rendezvous;
pub mod ring;

pub use p2p::DualRailRdmaAllReduce;
pub use rendezvous::{
    add_port_offset, exchange_endpoints_tcp_pub, rendezvous_ring_endpoints_tcp,
    sim_ring4_paired_rs_f32_to_bf16, verify_cluster_digest_match, NaiziClusterDigest,
};
pub use ring::{probe_rdma_devices, CollectiveFabric, LocalFabric, RingNFabric};
