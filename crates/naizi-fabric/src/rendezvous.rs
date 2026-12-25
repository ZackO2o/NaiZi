//! Generic N-Rank TCP Rendezvous for 2-Node P2P and N-Node Ring/Mesh (`TP=2/4/8`) RDMA Bootstrap.

use anyhow::{bail, Context, Result};
use naizi_ffi::NaiZiRailEndpoint;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::thread;
use std::time::Duration;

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
    for attempt in 0..3000 {
        match TcpStream::connect(master_addr) {
            Ok(conn) => return Ok(conn),
            Err(_) if attempt < 2999 => thread::sleep(Duration::from_millis(200)),
            Err(e) => {
                return Err(e).with_context(|| format!("Rank {} failed connecting {}", rank, master_addr));
            }
        }
    }
    bail!("Rank {} exhausted connect retries to {}", rank, master_addr)
}

/// 2-Rank P2P endpoint exchange (preserved for zero-overhead TP=2 startup).
pub fn exchange_endpoints_tcp_pub(
    rank: usize,
    master_addr: &str,
    local_eps: &[NaiZiRailEndpoint],
) -> Result<Vec<NaiZiRailEndpoint>> {
    let tx_raw = encode_eps(local_eps);
    let mut rx_raw = vec![0u8; tx_raw.len()];

    let mut stream = if rank == 0 {
        let listener = TcpListener::bind(master_addr)
            .with_context(|| format!("Rank 0 failed to bind {}", master_addr))?;
        eprintln!("[NaiZi RDMA] Rank 0 listening on {} for Rank 1...", master_addr);
        let (s, peer) = listener.accept()?;
        eprintln!("[NaiZi RDMA] Rank 1 connected from {}", peer);
        s
    } else {
        connect_with_retry(master_addr, rank)?
    };

    stream.set_nodelay(true)?;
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
    if rank == 0 {
        let listener = TcpListener::bind(master_addr)
            .with_context(|| format!("Rank 0 failed to bind ring rendezvous {}", master_addr))?;
        let mut all_eps: Vec<Option<Vec<NaiZiRailEndpoint>>> = vec![None; world_size];
        all_eps[0] = Some(local_neighbor_eps.to_vec());
        let mut streams: Vec<Option<TcpStream>> = (0..world_size).map(|_| None).collect();

        for _ in 1..world_size {
            let (mut s, _peer) = listener.accept()?;
            s.set_nodelay(true)?;
            let mut hdr = [0u8; 4];
            s.read_exact(&mut hdr)?;
            let r = u32::from_le_bytes(hdr) as usize;
            if r == 0 || r >= world_size || streams[r].is_some() {
                bail!("Duplicate or invalid worker rank {} during ring rendezvous", r);
            }
            let mut raw = vec![0u8; ep_bytes];
            s.read_exact(&mut raw)?;
            all_eps[r] = Some(decode_eps(&raw, expected_cnt)?);
            streams[r] = Some(s);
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
        s.set_nodelay(true)?;
        s.write_all(&(rank as u32).to_le_bytes())?;
        s.write_all(&encode_eps(local_neighbor_eps))?;
        let mut rx_raw = vec![0u8; ep_bytes];
        s.read_exact(&mut rx_raw)?;
        s.write_all(&[1u8])?;
        let mut ack = [0u8; 1];
        s.read_exact(&mut ack)?;
        decode_eps(&rx_raw, expected_cnt)
    }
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
}
