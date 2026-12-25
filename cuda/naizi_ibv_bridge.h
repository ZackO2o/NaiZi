#pragma once
#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NAIZI_MAX_RAILS 2
#define NAIZI_MAX_PEERS 8

typedef struct {
    uint32_t qpn;
    uint32_t psn;
    uint32_t rkey;
    uint16_t lid;
    uint16_t _pad;
    uint64_t rx0_addr;
    uint64_t rx1_addr;
    uint8_t  gid[16];
} naizi_rail_endpoint_t;

typedef struct naizi_rdma_ctx naizi_rdma_ctx_t;
typedef struct naizi_rdma_mesh_ctx naizi_rdma_mesh_ctx_t;

//Open up to 2 RoCEv2 rails (e.g. "rocep1s0f1", "roceP2p1s0f1"),
//register the coherent UMA region on all rails, and populate local endpoints.
naizi_rdma_ctx_t* naizi_rdma_open(
    int num_rails,
    const char** dev_names,
    const int* gid_indices,
    void* uma_host_ptr,
    size_t uma_bytes,
    size_t rx0_offset,
    size_t rx1_offset,
    naizi_rail_endpoint_t* out_local_eps
);

//Transition all rail QPs to RTR -> RTS using peer endpoints and pre-post recv ring.
int naizi_rdma_connect(
    naizi_rdma_ctx_t* ctx,
    const naizi_rail_endpoint_t* remote_eps
);

//Execute one Dual-Rail bidirectional RDMA_WRITE_WITH_IMM exchange for `bytes`
//from local tx_offset to peer rx_offset (slot = seq & 1).
//Splits payload across all active rails in parallel and waits until both
//remote write completion (RX imm) and local send completion arrive.
int naizi_rdma_exchange(
    naizi_rdma_ctx_t* ctx,
    size_t local_tx_offset,
    uint32_t slot,
    uint32_t bytes,
    uint32_t seq
);

//One-Sided Dual-Rail 400GbE ConnectX-7 RDMA_WRITE / RDMA_READ for Hash-Sharded-style L2 KV Pool
//(0% remote CPU involvement! Splits payload 50/50 across both 200GbE rails.)
int naizi_rdma_onesided_write(
    naizi_rdma_ctx_t* ctx,
    size_t local_offset,
    size_t remote_offset,
    size_t bytes
);

int naizi_rdma_onesided_read(
    naizi_rdma_ctx_t* ctx,
    size_t local_offset,
    size_t remote_offset,
    size_t bytes
);

void naizi_rdma_close(naizi_rdma_ctx_t* ctx);

//---- Generic Multi-Peer N-Rank Ring/Mesh Dual-Rail RoCEv2 Transport (TP=2/4/8) ----
//Opens neighbor Dual-Rail RC QPs:
//  - world_size == 2: 1 peer slot (peer 0 = remote rank, 1-hop zero-copy fast path)
//  - world_size >= 3: 2 neighbor slots (slot 0 = ring_next, slot 1 = ring_prev)
naizi_rdma_mesh_ctx_t* naizi_rdma_mesh_open(
    int rank,
    int world_size,
    int num_rails,
    const char** dev_names,
    const int* gid_indices,
    void* uma_host_ptr,
    size_t uma_bytes,
    size_t rx0_offset,
    size_t rx1_offset,
    naizi_rail_endpoint_t* out_neighbor_eps // [num_neighbors * num_rails]
);

int naizi_rdma_mesh_connect(
    naizi_rdma_mesh_ctx_t* mesh,
    const naizi_rail_endpoint_t* remote_neighbor_eps // [num_neighbors * num_rails]
);

int naizi_rdma_mesh_ring_step(
    naizi_rdma_mesh_ctx_t* mesh,
    size_t local_tx_offset,
    uint32_t recv_slot,
    uint32_t bytes,
    uint32_t seq
);

// Full N-node Dual-Rail Ring AllReduce (BF16, Reduce-Scatter + NEON FP32 Accumulate + AllGather).
int naizi_rdma_mesh_allreduce_bf16(
    naizi_rdma_mesh_ctx_t* mesh,
    size_t data_offset,
    size_t rx0_offset,
    size_t rx1_offset,
    uint32_t num_elems,
    uint32_t base_seq
);

// Full N-node Dual-Rail Ring AllGather (each rank starts with its chunk at `base_offset + rank*chunk_bytes`).
int naizi_rdma_mesh_allgather(
    naizi_rdma_mesh_ctx_t* mesh,
    size_t base_offset,
    size_t rx0_offset,
    size_t rx1_offset,
    uint32_t chunk_bytes,
    uint32_t base_seq
);

// Probe local ConnectX-7 HCAs, port states, MTUs, and auto-detected RoCEv2 IPv4 GIDs.
int naizi_rdma_probe_devices(void);

void naizi_rdma_mesh_close(naizi_rdma_mesh_ctx_t* mesh);

//---- 4-Node Switchless Dual-Rail 400GbE Bidirectional Ring (800GbE/node, 2-Hop AllReduce!) ----
// Opens 2 rails to prev ((rank+3)%4) + 2 rails to next ((rank+1)%4) = 4 active 200GbE ports/node.
typedef struct naizi_ring4_ctx naizi_ring4_ctx_t;

naizi_ring4_ctx_t* naizi_ring4_open(
    int rank,
    int num_rails,
    const char** prev_devs,
    const int* prev_gids,
    const char** next_devs,
    const int* next_gids,
    void* uma_host_ptr,
    size_t uma_bytes,
    size_t rx_prev0_off,
    size_t rx_prev1_off,
    size_t rx_next0_off,
    size_t rx_next1_off,
    size_t rx_opp0_off,
    size_t rx_opp1_off,
    naizi_rail_endpoint_t* out_prev_eps, // [num_rails] -> send to prev's next_ctx
    naizi_rail_endpoint_t* out_next_eps  // [num_rails] -> send to next's prev_ctx
);

int naizi_ring4_connect(
    naizi_ring4_ctx_t* ctx,
    const naizi_rail_endpoint_t* remote_prev_eps, // prev's out_next_eps
    const naizi_rail_endpoint_t* remote_next_eps  // next's out_prev_eps
);

// 2-Hop Bidirectional 4-Node All-to-All Exchange (zero CPU data copy, ~7-12us wire latency!).
// After return, UMA holds all 4 ranks' exact buffers: tx[slot], rx_prev[slot], rx_next[slot], rx_opp[slot].
int naizi_ring4_exchange_2hop(
    naizi_ring4_ctx_t* ctx,
    size_t tx_offset,
    size_t rx_prev_offset,
    uint32_t slot,
    uint32_t bytes,
    uint32_t seq
);

// Dual-Direction 4-Node Ring AllReduce (BF16, simultaneous CW + CCW on all 4 200GbE ports = 800GbE/node!).
int naizi_ring4_allreduce_large_bf16(
    naizi_ring4_ctx_t* ctx,
    size_t data_offset,
    size_t rx_prev_offset,
    size_t rx_next_offset,
    uint32_t num_elems,
    uint32_t base_seq
);

// Bidirectional 4-Node AllGather (each rank starts with its chunk at `base_offset + rank * chunk_bytes`).
int naizi_ring4_allgather_2hop(
    naizi_ring4_ctx_t* ctx,
    size_t base_offset,
    uint32_t chunk_bytes,
    uint32_t base_seq
);

// 800GbE Direct-Target 2-Hop Reduce-Scatter (sends slice[prev]->prev, slice[next]->next, slice[opp]->opp via 50/50 split relay).
int naizi_ring4_reduce_scatter_2hop(
    naizi_ring4_ctx_t* ctx,
    size_t rs_tx_prev_off,
    size_t rs_tx_next_off,
    size_t rs_tx_opp_off,
    uint32_t slot,
    uint32_t slice_bytes,
    uint32_t seq
);

void naizi_ring4_close(naizi_ring4_ctx_t* ctx);

//---- io_uring O_DIRECT batched async reader for Engram ----
typedef struct naizi_uring_ctx naizi_uring_ctx_t;

naizi_uring_ctx_t* naizi_uring_open(uint32_t queue_depth);
int naizi_uring_pread_batch(
    naizi_uring_ctx_t* ctx,
    int fd,
    const uint64_t* offsets,
    const uint32_t* lengths,
    void** bufs,
    uint32_t count
);
int naizi_uring_pread_batch_multifd(
    naizi_uring_ctx_t* ctx,
    const int* fds,
    const uint64_t* offsets,
    const uint32_t* lengths,
    void** bufs,
    uint32_t count
);
void naizi_uring_close(naizi_uring_ctx_t* ctx);

#ifdef __cplusplus
}
#endif
