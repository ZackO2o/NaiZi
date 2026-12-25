//! Generic N-Rank TCP Rendezvous for 2-Node P2P and N-Node Ring/Mesh (`TP=2/4/8`) RDMA Bootstrap.

use anyhow::{bail, Context, Result};
use naizi_ffi::NaiZiRailEndpoint;
use std::io::{ErrorKind, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::thread;
use std::time::{Duration, Instant};

/// 64-bit cluster handshake greeting magic ("NAIZI130") to reject rogue scanners / mismatched builds.
const NAIZI_RENDEZVOUS_MAGIC: u64 = 0x4E41_495A_4931_3330;

fn rendezvous_timeout() -> Duration {
    static TIMEOUT_SECS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let secs = *TIMEOUT_SECS.get_or_init(|| {
        std::env::var("NAIZI_RENDEZVOUS_TIMEOUT_SECS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(180)
            .clamp(5, 3600)
    });
    Duration::from_secs(secs)
}

fn rendezvous_io_timeout() -> Duration {
    Duration::from_secs(15)
}

fn accept_with_deadline(listener: &TcpListener, deadline: Instant, label: &str) -> Result<(TcpStream, std::net::SocketAddr)> {
    listener.set_nonblocking(true)?;
    loop {
        match listener.accept() {
            Ok((stream, peer)) => {
                stream.set_nonblocking(false)?;
                stream.set_nodelay(true)?;
                stream.set_read_timeout(Some(rendezvous_io_timeout()))?;
                stream.set_write_timeout(Some(rendezvous_io_timeout()))?;
                return Ok((stream, peer));
            }
            Err(e) if e.kind() == ErrorKind::WouldBlock => {
                if Instant::now() >= deadline {
                    bail!("Rendezvous accept timed out waiting for {} ({:?})", label, rendezvous_timeout());
                }
                thread::sleep(Duration::from_millis(10));
            }
            Err(e) => return Err(e).with_context(|| format!("Rendezvous accept failed ({})", label)),
        }
    }
}

fn configure_stream(stream: &TcpStream) -> Result<()> {
    stream.set_nonblocking(false)?;
    stream.set_nodelay(true)?;
    stream.set_read_timeout(Some(rendezvous_io_timeout()))?;
    stream.set_write_timeout(Some(rendezvous_io_timeout()))?;
    Ok(())
}

fn encode_greeting(world_size: usize, rank: usize) -> [u8; 16] {
    let mut buf = [0u8; 16];
    buf[0..8].copy_from_slice(&NAIZI_RENDEZVOUS_MAGIC.to_le_bytes());
    buf[8..12].copy_from_slice(&(world_size as u32).to_le_bytes());
    buf[12..16].copy_from_slice(&(rank as u32).to_le_bytes());
    buf
}

fn decode_greeting(buf: &[u8; 16], expected_world: usize) -> Result<usize> {
    let magic = u64::from_le_bytes([buf[0], buf[1], buf[2], buf[3], buf[4], buf[5], buf[6], buf[7]]);
    if magic != NAIZI_RENDEZVOUS_MAGIC {
        bail!("Rejected non-NaiZi peer during rendezvous (bad magic 0x{:016X})", magic);
    }
    let world = u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]) as usize;
    let rank = u32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]) as usize;
    if world != expected_world {
        bail!("Rendezvous world_size mismatch: peer={}, expected={}", world, expected_world);
    }
    Ok(rank)
}

pub fn add_port_offset(addr: &str, delta: u16) -> Result<String> {
    let (host, port_s) = addr
        .rsplit_once(':')
        .ok_or_else(|| anyhow::anyhow!("Invalid host:port {}", addr))?;
    let port: u16 = port_s.parse()?;
    let next_port = port
        .checked_add(delta)
        .ok_or_else(|| anyhow::anyhow!("Port overflow: {} + {}", port, delta))?;
    Ok(format!("{}:{}", host, next_port))
}

fn encode_eps(eps: &[NaiZiRailEndpoint]) -> Vec<u8> {
    let nbytes = std::mem::size_of_val(eps);
    let mut raw = vec![0u8; nbytes];
    if nbytes > 0 {
        // SAFETY: Source/destination pointers are valid, non-overlapping, aligned POD buffers within allocated bounds.
        unsafe {
            std::ptr::copy_nonoverlapping(eps.as_ptr() as *const u8, raw.as_mut_ptr(), nbytes);
        }
    }
    raw
}

fn decode_eps(raw: &[u8], count: usize) -> Result<Vec<NaiZiRailEndpoint>> {
    let expected = std::mem::size_of::<NaiZiRailEndpoint>() * count;
    if raw.len() != expected {
        bail!("RDMA endpoint byte length mismatch ({} vs {})", raw.len(), expected);
    }
    let mut out = vec![NaiZiRailEndpoint::default(); count];
    if expected > 0 {
        // SAFETY: Source/destination pointers are valid, non-overlapping, aligned POD buffers within allocated bounds.
        unsafe {
            std::ptr::copy_nonoverlapping(raw.as_ptr(), out.as_mut_ptr() as *mut u8, expected);
        }
    }
    Ok(out)
}

fn connect_with_retry(master_addr: &str, rank: usize) -> Result<TcpStream> {
    let deadline = Instant::now() + rendezvous_timeout();
    loop {
        match TcpStream::connect(master_addr) {
            Ok(conn) => {
                configure_stream(&conn)?;
                return Ok(conn);
            }
            Err(e) => {
                if Instant::now() >= deadline {
                    return Err(e).with_context(|| {
                        format!("Rank {} timed out connecting to {} ({:?})", rank, master_addr, rendezvous_timeout())
                    });
                }
                thread::sleep(Duration::from_millis(100));
            }
        }
    }
}

/// 2-Rank P2P endpoint exchange (preserved for zero-overhead TP=2 startup).
pub fn exchange_endpoints_tcp_pub(
    rank: usize,
    master_addr: &str,
    local_eps: &[NaiZiRailEndpoint],
) -> Result<Vec<NaiZiRailEndpoint>> {
    let tx_raw = encode_eps(local_eps);
    let mut rx_raw = vec![0u8; tx_raw.len()];
    let deadline = Instant::now() + rendezvous_timeout();

    let mut stream = if rank == 0 {
        let listener = TcpListener::bind(master_addr)
            .with_context(|| format!("Rank 0 failed to bind {}", master_addr))?;
        eprintln!("[NaiZi RDMA] Rank 0 listening on {} for Rank 1...", master_addr);
        loop {
            let (mut s, peer) = accept_with_deadline(&listener, deadline, "Rank 1")?;
            let mut greet = [0u8; 16];
            if s.read_exact(&mut greet).is_err() {
                eprintln!("[NaiZi RDMA] Dropped silent/short peer {} on {}", peer, master_addr);
                continue;
            }
            match decode_greeting(&greet, 2) {
                Ok(1) => {
                    s.write_all(&encode_greeting(2, 0))?;
                    eprintln!("[NaiZi RDMA] Rank 1 authenticated from {}", peer);
                    break s;
                }
                Ok(bad_r) => {
                    eprintln!("[NaiZi RDMA] Rejected unexpected rank {} from {}", bad_r, peer);
                }
                Err(e) => {
                    eprintln!("[NaiZi RDMA] Rejected stray peer {}: {}", peer, e);
                }
            }
        }
    } else {
        let mut s = connect_with_retry(master_addr, rank)?;
        s.write_all(&encode_greeting(2, rank))?;
        let mut peer_greet = [0u8; 16];
        s.read_exact(&mut peer_greet).context("Rank 1 failed reading Rank 0 greeting")?;
        let master_rank = decode_greeting(&peer_greet, 2)?;
        if master_rank != 0 {
            bail!("Expected Rank 0 greeting, got rank {}", master_rank);
        }
        s
    };

    configure_stream(&stream)?;
    if rank == 0 {
        stream.write_all(&tx_raw)?;
        stream.read_exact(&mut rx_raw)?;
    } else {
        stream.read_exact(&mut rx_raw)?;
        stream.write_all(&tx_raw)?;
    }

    let mut ack = [0u8; 1];
    stream.write_all(&[1u8])?;
    stream.read_exact(&mut ack)?;
    decode_eps(&rx_raw, local_eps.len())
}

/// Generic N-Rank Ring TCP Rendezvous supporting `world_size ∈ {2, 4, 8}`.
///
/// Each rank supplies its local neighbor endpoint list:
/// - `world_size == 2`: `[peer_rails...]` (`1 * num_rails` endpoints)
/// - `world_size >= 3`: `[to_next_rails..., to_prev_rails...]` (`2 * num_rails` endpoints)
///
/// Rank 0 accepts all `world_size - 1` workers, indexes them by announced rank, and returns
/// each rank's matched remote neighbor endpoints:
/// - `world_size == 2`: `[remote_peer_rails...]`
/// - `world_size >= 3`: `[next_rank's to_prev_rails..., prev_rank's to_next_rails...]`
pub fn rendezvous_ring_endpoints_tcp(
    rank: usize,
    world_size: usize,
    num_rails: usize,
    master_addr: &str,
    local_neighbor_eps: &[NaiZiRailEndpoint],
) -> Result<Vec<NaiZiRailEndpoint>> {
    if world_size < 2 || rank >= world_size {
        bail!("Invalid ring rendezvous rank={} world_size={}", rank, world_size);
    }
    let num_neighbors = if world_size == 2 { 1 } else { 2 };
    let expected_cnt = num_neighbors * num_rails;
    if local_neighbor_eps.len() != expected_cnt {
        bail!(
            "Expected {} local endpoints (neighbors={} * rails={}), got {}",
            expected_cnt,
            num_neighbors,
            num_rails,
            local_neighbor_eps.len()
        );
    }
    if world_size == 2 {
        return exchange_endpoints_tcp_pub(rank, master_addr, local_neighbor_eps);
    }

    let ep_bytes = std::mem::size_of::<NaiZiRailEndpoint>() * expected_cnt;
    let deadline = Instant::now() + rendezvous_timeout();
    if rank == 0 {
        let listener = TcpListener::bind(master_addr)
            .with_context(|| format!("Rank 0 failed to bind ring rendezvous {}", master_addr))?;
        let mut all_eps: Vec<Option<Vec<NaiZiRailEndpoint>>> = vec![None; world_size];
        all_eps[0] = Some(local_neighbor_eps.to_vec());
        let mut streams: Vec<Option<TcpStream>> = (0..world_size).map(|_| None).collect();
        let mut connected = 0usize;

        while connected < world_size - 1 {
            let (mut s, peer) = accept_with_deadline(&listener, deadline, "ring worker")?;
            let mut greet = [0u8; 16];
            if s.read_exact(&mut greet).is_err() {
                eprintln!("[NaiZi RDMA] Dropped silent peer {} during ring rendezvous", peer);
                continue;
            }
            let r = match decode_greeting(&greet, world_size) {
                Ok(r) => r,
                Err(e) => {
                    eprintln!("[NaiZi RDMA] Rejected rogue peer {}: {}", peer, e);
                    continue;
                }
            };
            if r == 0 || r >= world_size || streams[r].is_some() {
                eprintln!("[NaiZi RDMA] Rejected duplicate/invalid worker rank {} from {}", r, peer);
                continue;
            }
            s.write_all(&encode_greeting(world_size, 0))?;
            let mut raw = vec![0u8; ep_bytes];
            s.read_exact(&mut raw)
                .with_context(|| format!("Rank 0 timed out reading endpoints from rank {}", r))?;
            all_eps[r] = Some(decode_eps(&raw, expected_cnt)?);
            streams[r] = Some(s);
            connected += 1;
        }

        let build_remote_for = |r: usize| -> Result<Vec<NaiZiRailEndpoint>> {
            let next_r = (r + 1) % world_size;
            let prev_r = (r + world_size - 1) % world_size;
            let next_eps = all_eps[next_r]
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("Missing endpoints for rank {}", next_r))?;
            let prev_eps = all_eps[prev_r]
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("Missing endpoints for rank {}", prev_r))?;
            // Rank r's slot 0 (to_next) connects to next_r's slot 1 (to_prev);
            // Rank r's slot 1 (to_prev) connects to prev_r's slot 0 (to_next).
            let mut out = Vec::with_capacity(expected_cnt);
            out.extend_from_slice(&next_eps[num_rails..2 * num_rails]);
            out.extend_from_slice(&prev_eps[0..num_rails]);
            Ok(out)
        };

        for r in 1..world_size {
            let rem = build_remote_for(r)?;
            let raw = encode_eps(&rem);
            if let Some(s) = streams[r].as_mut() {
                s.write_all(&raw)?;
            }
        }
        // Final two-phase synchronized barrier across all N ranks (wait for all ACKs before releasing any rank)
        for r in 1..world_size {
            if let Some(s) = streams[r].as_mut() {
                let mut ack = [0u8; 1];
                s.read_exact(&mut ack)?;
            }
        }
        for r in 1..world_size {
            if let Some(s) = streams[r].as_mut() {
                s.write_all(&[1u8])?;
            }
        }
        build_remote_for(0)
    } else {
        let mut s = connect_with_retry(master_addr, rank)?;
        s.write_all(&encode_greeting(world_size, rank))?;
        let mut master_greet = [0u8; 16];
        s.read_exact(&mut master_greet)
            .with_context(|| format!("Rank {} failed reading Rank 0 greeting", rank))?;
        let master_rank = decode_greeting(&master_greet, world_size)?;
        if master_rank != 0 {
            bail!("Rank {} expected Rank 0 greeting, got rank {}", rank, master_rank);
        }
        s.write_all(&encode_eps(local_neighbor_eps))?;
        let mut rx_raw = vec![0u8; ep_bytes];
        s.read_exact(&mut rx_raw)?;
        s.write_all(&[1u8])?;
        let mut ack = [0u8; 1];
        s.read_exact(&mut ack)?;
        decode_eps(&rx_raw, expected_cnt)
    }
}

/// Canonical cluster startup digest exchanged across all ranks at rendezvous.
/// Fails closed if any rank runs a mismatched ABI, topology, model, or numerical flag.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NaiziClusterDigest {
    pub abi_version: u32,
    pub world_size: u32,
    pub num_rails: u32,
    pub config_hash: u64,
}

impl NaiziClusterDigest {
    pub const ABI_V1_5: u32 = 0x0001_0500;

    fn fnv1a_update(mut h: u64, bytes: &[u8]) -> u64 {
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01B3);
        }
        h
    }

    /// Compute deterministic startup agreement hash from topology, model identity, and active `NAIZI_*` flags.
    pub fn compute(world_size: usize, num_rails: usize, model_tag: &str, lora_active: bool) -> Self {
        let mut h: u64 = 0xCBF2_9CE4_8422_2325;
        h = Self::fnv1a_update(h, &Self::ABI_V1_5.to_le_bytes());
        h = Self::fnv1a_update(h, &(world_size as u32).to_le_bytes());
        h = Self::fnv1a_update(h, &(num_rails as u32).to_le_bytes());
        h = Self::fnv1a_update(h, model_tag.as_bytes());
        h = Self::fnv1a_update(h, &[lora_active as u8]);
        for key in [
            "NAIZI_MOE_DET_SLOT",
            "NAIZI_RING4_PAIRED_RS",
            "NAIZI_RING4_SPARSE_SWA",
            "NAIZI_CERT_LM_HEAD",
            "NAIZI_L20_CAUSAL_PRUNE",
            "NAIZI_ENGRAM_DOUBLE_BUF",
            "NAIZI_CSA2_BALL_MIN_PAGES",
        ] {
            h = Self::fnv1a_update(h, key.as_bytes());
            h = Self::fnv1a_update(h, b"=");
            if let Ok(v) = std::env::var(key) {
                h = Self::fnv1a_update(h, v.trim().as_bytes());
            }
            h = Self::fnv1a_update(h, b";");
        }
        Self {
            abi_version: Self::ABI_V1_5,
            world_size: world_size as u32,
            num_rails: num_rails as u32,
            config_hash: h,
        }
    }

    pub fn to_bytes(&self) -> [u8; 20] {
        let mut out = [0u8; 20];
        out[0..4].copy_from_slice(&self.abi_version.to_le_bytes());
        out[4..8].copy_from_slice(&self.world_size.to_le_bytes());
        out[8..12].copy_from_slice(&self.num_rails.to_le_bytes());
        out[12..20].copy_from_slice(&self.config_hash.to_le_bytes());
        out
    }

    pub fn from_bytes(raw: &[u8; 20]) -> Self {
        Self {
            abi_version: u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]),
            world_size: u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]),
            num_rails: u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]),
            config_hash: u64::from_le_bytes([
                raw[12], raw[13], raw[14], raw[15], raw[16], raw[17], raw[18], raw[19],
            ]),
        }
    }
}

/// Fail-closed check comparing a worker rank's startup digest against Rank 0's digest.
pub fn verify_cluster_digest_match(
    rank0: NaiziClusterDigest,
    worker_rank: usize,
    worker: NaiziClusterDigest,
) -> Result<()> {
    if rank0 != worker {
        bail!(
            "NaiZi startup agreement mismatch on rank {} (fail-closed): \
             rank0=(abi=0x{:08x}, world={}, rails={}, hash=0x{:016x}) vs \
             rank{}=(abi=0x{:08x}, world={}, rails={}, hash=0x{:016x}). \
             Ensure all nodes run the same binary, NAIZI_* flags, and model config.",
            worker_rank,
            rank0.abi_version,
            rank0.world_size,
            rank0.num_rails,
            rank0.config_hash,
            worker_rank,
            worker.abi_version,
            worker.world_size,
            worker.num_rails,
            worker.config_hash
        );
    }
    Ok(())
}

/// Zero-Relay 2-Step Paired Reduce-Scatter on a 4-node cable ring (`0-1-2-3-0`).
/// Preserves exact canonical FP32 order `((r0 + r1) + (r2 + r3))` -> RNE BF16 (`0-ULP`)
/// using ONLY physical adjacent cables (`0<->1`, `2<->3` then `0<->3`, `1<->2`), reducing
/// wire volume from `4S` to `3S` (-25%) with zero opposite-rank CPU relay.
pub fn sim_ring4_paired_rs_f32_to_bf16(ranks: [&[f32]; 4]) -> [Vec<u16>; 4] {
    let n = ranks[0].len();
    assert!(ranks.iter().all(|r| r.len() == n && n % 4 == 0));
    let q = n / 4;

    // Step 1: Direct adjacent inner-pair reductions (0<->1) and (2<->3).
    // Each rank owns 2 quarters after Step 1:
    //   rank 0 holds S01[q0], S01[q3]; rank 1 holds S01[q1], S01[q2];
    //   rank 2 holds S23[q1], S23[q2]; rank 3 holds S23[q0], S23[q3].
    let sum_pair = |a: &[f32], b: &[f32], qi: usize| -> Vec<f32> {
        let base = qi * q;
        (0..q).map(|i| a[base + i] + b[base + i]).collect()
    };
    let s01_q0 = sum_pair(ranks[0], ranks[1], 0);
    let s01_q1 = sum_pair(ranks[0], ranks[1], 1);
    let s01_q2 = sum_pair(ranks[0], ranks[1], 2);
    let s01_q3 = sum_pair(ranks[0], ranks[1], 3);
    let s23_q0 = sum_pair(ranks[2], ranks[3], 0);
    let s23_q1 = sum_pair(ranks[2], ranks[3], 1);
    let s23_q2 = sum_pair(ranks[2], ranks[3], 2);
    let s23_q3 = sum_pair(ranks[2], ranks[3], 3);

    // Step 2: Direct adjacent outer-pair exchanges (0<->3) and (1<->2), forming ((r0+r1)+(r2+r3)).
    let combine = |s01: &[f32], s23: &[f32]| -> Vec<u16> {
        (0..q)
            .map(|i| naizi_core::f32_to_bf16_bits(s01[i] + s23[i]))
            .collect()
    };
    [
        combine(&s01_q0, &s23_q0), // rank 0 final quarter 0
        combine(&s01_q1, &s23_q1), // rank 1 final quarter 1
        combine(&s01_q2, &s23_q2), // rank 2 final quarter 2
        combine(&s01_q3, &s23_q3), // rank 3 final quarter 3
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn port_offset_handles_valid_and_invalid_addrs() {
        assert_eq!(add_port_offset("10.0.0.1:29500", 1).unwrap(), "10.0.0.1:29501");
        assert_eq!(add_port_offset("0.0.0.0:29500", 10).unwrap(), "0.0.0.0:29510");
        assert!(add_port_offset("no_port_here", 1).is_err());
    }

    #[test]
    fn four_rank_ring_tcp_rendezvous_routes_neighbors_correctly() {
        // Reserve an ephemeral free port on loopback
        let probe = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = probe.local_addr().unwrap().port();
        drop(probe);
        let addr = format!("127.0.0.1:{}", port);

        let num_rails = 2usize;
        let world = 4usize;
        let mut handles = Vec::new();
        for rank in 0..world {
            let a = addr.clone();
            handles.push(thread::spawn(move || {
                // Tag each endpoint's qpn uniquely: rank * 100 + slot * 10 + rail
                let mut local = Vec::new();
                for slot in 0..2u32 {
                    for rail in 0..num_rails as u32 {
                        let mut ep = NaiZiRailEndpoint::default();
                        ep.qpn = (rank as u32) * 100 + slot * 10 + rail;
                        local.push(ep);
                    }
                }
                let rem = rendezvous_ring_endpoints_tcp(rank, world, num_rails, &a, &local).unwrap();
                (rank, rem)
            }));
        }

        for h in handles {
            let (rank, rem) = h.join().unwrap();
            let next_r = ((rank + 1) % world) as u32;
            let prev_r = ((rank + world - 1) % world) as u32;
            // Slot 0 matches next_r's slot 1
            assert_eq!(rem[0].qpn, next_r * 100 + 10);
            assert_eq!(rem[1].qpn, next_r * 100 + 11);
            // Slot 1 matches prev_r's slot 0
            assert_eq!(rem[2].qpn, prev_r * 100);
            assert_eq!(rem[3].qpn, prev_r * 100 + 1);
        }
    }

    #[test]
    fn rogue_peer_is_rejected_without_breaking_rendezvous() {
        let probe = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = probe.local_addr().unwrap().port();
        drop(probe);
        let addr = format!("127.0.0.1:{}", port);

        let a0 = addr.clone();
        let h0 = thread::spawn(move || {
            let mut ep = NaiZiRailEndpoint::default();
            ep.qpn = 111;
            exchange_endpoints_tcp_pub(0, &a0, &[ep]).unwrap()
        });

        // Give Rank 0 a brief moment to bind, then send a rogue garbage connection first
        thread::sleep(Duration::from_millis(40));
        if let Ok(mut rogue) = TcpStream::connect(&addr) {
            let _ = rogue.write_all(b"GET / HTTP/1.1\r\n");
        }

        // Now connect real Rank 1 — must succeed cleanly despite the rogue peer!
        let mut ep1 = NaiZiRailEndpoint::default();
        ep1.qpn = 222;
        let rem1 = exchange_endpoints_tcp_pub(1, &addr, &[ep1]).unwrap();
        let rem0 = h0.join().unwrap();
        assert_eq!(rem0[0].qpn, 222);
        assert_eq!(rem1[0].qpn, 111);
    }

    #[test]
    fn cluster_digest_roundtrips_and_fails_closed_on_mismatch() {
        let d0 = NaiziClusterDigest::compute(4, 2, "DeepSeek-V4.1-Flash-1214", false);
        let raw = d0.to_bytes();
        assert_eq!(NaiziClusterDigest::from_bytes(&raw), d0);
        assert!(verify_cluster_digest_match(d0, 1, d0).is_ok());

        let d_bad = NaiziClusterDigest::compute(4, 2, "DeepSeek-V4.1-Flash-1214", true);
        assert!(verify_cluster_digest_match(d0, 2, d_bad).is_err());
    }

    #[test]
    fn sim_ring4_paired_rs_matches_canonical_order_bit_for_bit() {
        let n = 64usize;
        let r0: Vec<f32> = (0..n).map(|i| (i as f32) * 0.125 - 3.0).collect();
        let r1: Vec<f32> = (0..n).map(|i| ((i * 7) % 19) as f32 * 0.03125 - 0.5).collect();
        let r2: Vec<f32> = (0..n).map(|i| -(((i * 11) % 23) as f32) * 0.0625 + 1.25).collect();
        let r3: Vec<f32> = (0..n).map(|i| ((i * 5) % 13) as f32 * 0.25 - 1.0).collect();

        let quarters = sim_ring4_paired_rs_f32_to_bf16([&r0, &r1, &r2, &r3]);
        let q = n / 4;
        for rank in 0..4usize {
            for j in 0..q {
                let idx = rank * q + j;
                let expected = naizi_core::f32_to_bf16_bits((r0[idx] + r1[idx]) + (r2[idx] + r3[idx]));
                assert_eq!(quarters[rank][j], expected, "0-ULP mismatch at rank={} idx={}", rank, idx);
            }
        }
    }
}
