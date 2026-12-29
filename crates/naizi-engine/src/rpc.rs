//! Binary RPC wire codec + generic N-worker `WorkerRpcPool` (`0` for TP1, `1` for TP2, `N-1` for TP4/TP8).

use crate::scratch::HeadMode;
use anyhow::{bail, Result};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::time::{Duration, Instant};

const RPC_RANK_HANDSHAKE_MAGIC: u32 = 0x4E5A_524B; // "NZRK"
const RPC_IO_IDLE_TIMEOUT: Duration = Duration::from_secs(30);
const RPC_IO_ABS_CAP: Duration = Duration::from_secs(300);
const RPC_HEARTBEAT_ACK: u8 = 0xAC;

pub(crate) fn configure_rpc_socket(stream: &TcpStream) {
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;
        let fd = stream.as_raw_fd();
        let on: libc::c_int = 1;
        let idle: libc::c_int = 10;
        let intvl: libc::c_int = 5;
        let cnt: libc::c_int = 3;
        // SAFETY: Valid connected TCP socket fd with POD integer sockopt values.
        unsafe {
            let _ = libc::setsockopt(
                fd, libc::SOL_SOCKET, libc::SO_KEEPALIVE,
                &on as *const _ as *const libc::c_void, std::mem::size_of_val(&on) as libc::socklen_t,
            );
            let _ = libc::setsockopt(
                fd, libc::IPPROTO_TCP, libc::TCP_KEEPIDLE,
                &idle as *const _ as *const libc::c_void, std::mem::size_of_val(&idle) as libc::socklen_t,
            );
            let _ = libc::setsockopt(
                fd, libc::IPPROTO_TCP, libc::TCP_KEEPINTVL,
                &intvl as *const _ as *const libc::c_void, std::mem::size_of_val(&intvl) as libc::socklen_t,
            );
            let _ = libc::setsockopt(
                fd, libc::IPPROTO_TCP, libc::TCP_KEEPCNT,
                &cnt as *const _ as *const libc::c_void, std::mem::size_of_val(&cnt) as libc::socklen_t,
            );
        }
    }
}

/// Buffered worker RPC channel: collapses 45-120 per-field `read()` syscalls per step into 1 `recv()`.
pub(crate) struct BufferedRpc {
    rx: std::io::BufReader<TcpStream>,
    tx: TcpStream,
}

impl BufferedRpc {
    pub(crate) fn new(stream: TcpStream) -> Result<Self> {
        configure_rpc_socket(&stream);
        let rx_stream = stream.try_clone()?;
        Ok(Self {
            rx: std::io::BufReader::with_capacity(65536, rx_stream),
            tx: stream,
        })
    }
}

impl Read for BufferedRpc {
    #[inline]
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        self.rx.read(buf)
    }
}

impl Write for BufferedRpc {
    #[inline]
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.tx.write(buf)
    }
    #[inline]
    fn flush(&mut self) -> std::io::Result<()> {
        self.tx.flush()
    }
}

/// Progress-based bounded TCP write (30s no-progress idle timeout, 300s absolute cap).
/// Relies on the 5s socket write timeout configured once in `configure_rpc_socket` (0 sockopt syscalls/call).
pub(crate) fn write_all_bounded<W: Write>(stream: &mut W, mut buf: &[u8]) -> Result<()> {
    let start = Instant::now();
    let mut last_progress = start;
    loop {
        if buf.is_empty() {
            return Ok(());
        }
        if start.elapsed() >= RPC_IO_ABS_CAP {
            bail!("RPC TCP write exceeded 300s absolute cap");
        }
        if last_progress.elapsed() >= RPC_IO_IDLE_TIMEOUT {
            bail!("RPC TCP write stalled with no progress for >30s");
        }
        match stream.write(buf) {
            Ok(0) => bail!("RPC TCP write returned 0 bytes (peer closed)"),
            Ok(n) => {
                buf = &buf[n..];
                last_progress = Instant::now();
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e)
                if e.kind() == std::io::ErrorKind::WouldBlock
                    || e.kind() == std::io::ErrorKind::TimedOut =>
            {
                continue;
            }
            Err(e) => return Err(e.into()),
        }
    }
}

/// Progress-based bounded TCP read (30s no-progress idle timeout, 300s absolute cap).
/// Relies on the 5s socket read timeout configured once in `configure_rpc_socket` (0 sockopt syscalls/call).
pub(crate) fn read_exact_bounded<R: Read>(stream: &mut R, mut buf: &mut [u8]) -> Result<()> {
    let start = Instant::now();
    let mut last_progress = start;
    loop {
        if buf.is_empty() {
            return Ok(());
        }
        if start.elapsed() >= RPC_IO_ABS_CAP {
            bail!("RPC TCP read exceeded 300s absolute cap");
        }
        if last_progress.elapsed() >= RPC_IO_IDLE_TIMEOUT {
            bail!("RPC TCP read stalled with no progress for >30s");
        }
        match stream.read(buf) {
            Ok(0) => bail!("RPC TCP unexpected EOF (peer closed)"),
            Ok(n) => {
                buf = &mut buf[n..];
                last_progress = Instant::now();
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e)
                if e.kind() == std::io::ErrorKind::WouldBlock
                    || e.kind() == std::io::ErrorKind::TimedOut =>
            {
                continue;
            }
            Err(e) => return Err(e.into()),
        }
    }
}

/// Non-blocking peer socket liveness probe tolerating TCP half-close FIN (secondary POLLOUT + SO_ERROR check).
pub fn probe_tcp_peer_alive(stream: &TcpStream) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::io::AsRawFd;
        let fd = stream.as_raw_fd();
        let mut pfd = libc::pollfd {
            fd,
            events: libc::POLLIN | libc::POLLERR | libc::POLLHUP,
            revents: 0,
        };
        // SAFETY: Valid pollfd pointing to a live TcpStream descriptor.
        let rc = unsafe { libc::poll(&mut pfd, 1, 0) };
        if rc < 0 {
            return false;
        }
        if (pfd.revents & (libc::POLLERR | libc::POLLNVAL)) != 0 {
            return false;
        }
        if (pfd.revents & (libc::POLLHUP | libc::POLLIN)) != 0 {
            let mut b = [0u8; 1];
            // SAFETY: Valid fd and 1-byte buffer with MSG_PEEK | MSG_DONTWAIT.
            let peek = unsafe {
                libc::recv(
                    fd,
                    b.as_mut_ptr() as *mut libc::c_void,
                    1,
                    libc::MSG_PEEK | libc::MSG_DONTWAIT,
                )
            };
            if peek == 0 {
                // Peer sent FIN: distinguish TCP half-close from fully dead/RST socket via POLLOUT + SO_ERROR.
                let mut p_out = libc::pollfd {
                    fd,
                    events: libc::POLLOUT | libc::POLLERR | libc::POLLHUP,
                    revents: 0,
                };
                // SAFETY: Valid pollfd on live fd.
                let rc2 = unsafe { libc::poll(&mut p_out, 1, 0) };
                if rc2 < 0 || (p_out.revents & (libc::POLLERR | libc::POLLHUP | libc::POLLNVAL)) != 0 {
                    return false;
                }
                let mut so_err: libc::c_int = 0;
                let mut len = std::mem::size_of::<libc::c_int>() as libc::socklen_t;
                // SAFETY: Valid getsockopt(SO_ERROR) on live fd.
                let g_rc = unsafe {
                    libc::getsockopt(
                        fd,
                        libc::SOL_SOCKET,
                        libc::SO_ERROR,
                        &mut so_err as *mut _ as *mut libc::c_void,
                        &mut len,
                    )
                };
                if g_rc != 0 || so_err != 0 {
                    return false;
                }
                return (p_out.revents & libc::POLLOUT) != 0;
            }
            if peek < 0 {
                let err = std::io::Error::last_os_error();
                if err.kind() != std::io::ErrorKind::WouldBlock && err.kind() != std::io::ErrorKind::Interrupted {
                    return false;
                }
            }
        }
        true
    }
    #[cfg(not(unix))]
    {
        stream.peer_addr().is_ok()
    }
}

/// Generic pool of worker TCP control channels (`world_size - 1` workers, ordered by rank `1..world_size`).
pub struct WorkerRpcPool {
    streams: Vec<TcpStream>,
}

impl WorkerRpcPool {
    pub fn empty() -> Self {
        Self { streams: Vec::new() }
    }

    pub fn from_streams(streams: Vec<TcpStream>) -> Self {
        Self { streams }
    }

    /// Accept `world_size - 1` worker connections ordered strictly by rank (`1..world_size`).
    /// For `world_size == 2`, accepts directly for 100% backward compatibility with `naizi rank1`.
    /// For `world_size >= 3` (`TP4`/`TP8`), performs an explicit `[magic: u32, rank: u32]` handshake
    /// so worker nodes may boot in arbitrary order without race conditions.
    pub fn accept_ordered(listener: &TcpListener, world_size: usize) -> Result<Self> {
        if world_size <= 1 {
            return Ok(Self::empty());
        }
        let n_workers = world_size - 1;
        if n_workers == 1 {
            let (s, _addr) = listener.accept()?;
            configure_rpc_socket(&s);
            return Ok(Self { streams: vec![s] });
        }
        let mut slots: Vec<Option<TcpStream>> = (0..n_workers).map(|_| None).collect();
        for _ in 0..n_workers {
            let (mut s, addr) = listener.accept()?;
            configure_rpc_socket(&s);
            let mut hdr = [0u8; 8];
            read_exact_bounded(&mut s, &mut hdr)?;
            let magic = u32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
            let rank = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
            if magic != RPC_RANK_HANDSHAKE_MAGIC {
                bail!("Invalid worker RPC handshake magic 0x{:08x} from {}", magic, addr);
            }
            if rank == 0 || rank >= world_size || slots[rank - 1].is_some() {
                bail!(
                    "Invalid or duplicate worker rank {} (world_size={}) from {}",
                    rank,
                    world_size,
                    addr
                );
            }
            slots[rank - 1] = Some(s);
        }
        let mut streams = Vec::with_capacity(n_workers);
        for (idx, opt) in slots.into_iter().enumerate() {
            let s = opt.ok_or_else(|| anyhow::anyhow!("Missing worker rank {} after accept", idx + 1))?;
            streams.push(s);
        }
        Ok(Self { streams })
    }

    /// Worker-side connect to Rank 0 control listener (sends rank handshake when `world_size >= 3`).
    pub fn connect_ranked(addr: &str, rank: usize, world_size: usize) -> Result<TcpStream> {
        if rank == 0 || rank >= world_size {
            bail!("connect_ranked invalid rank={} world_size={}", rank, world_size);
        }
        let mut last_err = None;
        for attempt in 0..300 {
            match TcpStream::connect(addr) {
                Ok(mut s) => {
                    configure_rpc_socket(&s);
                    if world_size >= 3 {
                        let mut hdr = [0u8; 8];
                        hdr[0..4].copy_from_slice(&RPC_RANK_HANDSHAKE_MAGIC.to_le_bytes());
                        hdr[4..8].copy_from_slice(&(rank as u32).to_le_bytes());
                        write_all_bounded(&mut s, &hdr)?;
                    }
                    return Ok(s);
                }
                Err(e) => {
                    last_err = Some(e);
                    if attempt < 299 {
                        std::thread::sleep(Duration::from_millis(100));
                    }
                }
            }
        }
        bail!(
            "Worker rank={} failed connecting to {}: {}",
            rank,
            addr,
            last_err.map(|e| e.to_string()).unwrap_or_else(|| "unknown error".into())
        )
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.streams.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.streams.is_empty()
    }

    /// Mutable access to primary worker (Rank 1 in TP2/PP2).
    #[inline]
    pub fn primary_mut(&mut self) -> Option<&mut TcpStream> {
        self.streams.first_mut()
    }

    /// Mutable access to specific worker rank (`1..world_size`).
    #[inline]
    pub fn rank_mut(&mut self, rank: usize) -> Option<&mut TcpStream> {
        if rank == 0 {
            None
        } else {
            self.streams.get_mut(rank - 1)
        }
    }

    /// Non-blocking liveness count across all connected worker TCP sockets (tolerates TCP half-close FIN).
    pub fn probe_peers_alive(&self) -> usize {
        self.streams.iter().filter(|s| probe_tcp_peer_alive(s)).count()
    }

    /// Idle RPC heartbeat round-trip across all connected workers (bounded <10s ACK per worker).
    pub fn heartbeat_all(&mut self) -> Result<()> {
        for (idx, s) in self.streams.iter_mut().enumerate() {
            write_all_bounded(s, &[RPC_TAG_HEARTBEAT])?;
            let prev_rt = s.read_timeout().ok().flatten();
            let _ = s.set_read_timeout(Some(Duration::from_secs(10)));
            let mut ack = [0u8; 1];
            let r = s.read_exact(&mut ack);
            let _ = s.set_read_timeout(prev_rt);
            r.map_err(|e| anyhow::anyhow!("Worker rank {} heartbeat ACK failed: {}", idx + 1, e))?;
            if ack[0] != RPC_HEARTBEAT_ACK {
                bail!("Worker rank {} invalid heartbeat ACK 0x{:02x}", idx + 1, ack[0]);
            }
        }
        Ok(())
    }

    /// Broadcast a pre-framed RPC payload byte slice to ALL connected workers (`1..world_size`).
    pub fn broadcast_raw(&mut self, payload: &[u8]) -> Result<()> {
        if self.streams.len() <= 1 || payload.len() < 4096 {
            for s in &mut self.streams {
                write_all_bounded(s, payload)?;
            }
            return Ok(());
        }
        std::thread::scope(|sc| -> Result<()> {
            let mut handles = Vec::with_capacity(self.streams.len());
            for s in &mut self.streams {
                handles.push(sc.spawn(move || write_all_bounded(s, payload)));
            }
            for h in handles {
                h.join().map_err(|_| anyhow::anyhow!("worker broadcast thread panicked"))??;
            }
            Ok(())
        })
    }

    /// Send distinct per-worker payloads (`payloads[rank - 1]`) to ALL connected workers in parallel!
    pub fn send_per_worker_parallel(&mut self, payloads: &[Vec<u8>]) -> Result<()> {
        if payloads.len() != self.streams.len() {
            bail!(
                "send_per_worker_parallel len mismatch: {} payloads vs {} workers",
                payloads.len(),
                self.streams.len()
            );
        }
        if self.streams.len() <= 1 {
            for (s, p) in self.streams.iter_mut().zip(payloads.iter()) {
                write_all_bounded(s, p)?;
            }
            return Ok(());
        }
        std::thread::scope(|sc| -> Result<()> {
            let mut handles = Vec::with_capacity(self.streams.len());
            for (s, p) in self.streams.iter_mut().zip(payloads.iter()) {
                handles.push(sc.spawn(move || -> Result<()> {
                    write_all_bounded(s, p)?;
                    Ok(())
                }));
            }
            for h in handles {
                h.join().map_err(|_| anyhow::anyhow!("worker parallel send thread panicked"))??;
            }
            Ok(())
        })
    }

    /// Iterate mutably over all connected workers (`1..world_size`).
    #[inline]
    pub fn iter_mut(&mut self) -> std::slice::IterMut<'_, TcpStream> {
        self.streams.iter_mut()
    }

    pub fn shutdown_all(&mut self) {
        for s in &mut self.streams {
            let _ = send_rpc_shutdown(s);
        }
    }
}

pub(crate) const RPC_TAG_STEP: u8 = 1;
pub(crate) const RPC_TAG_SEED_DSPARK: u8 = 2;
pub(crate) const RPC_TAG_DRAFT_DSPARK: u8 = 3;
pub(crate) const RPC_TAG_SNAPSHOT_KV: u8 = 4;
pub(crate) const RPC_TAG_ROLLBACK_KV: u8 = 5;
pub(crate) const RPC_TAG_RESET_SLOT: u8 = 6;
pub(crate) const RPC_TAG_SHUTDOWN: u8 = 7;
pub(crate) const RPC_TAG_KV_IMPORT_STAGING: u8 = 8;
pub(crate) const RPC_TAG_KV_IMPORT_LOCAL_PAGES: u8 = 9;
pub(crate) const RPC_TAG_PP2_STAGE1: u8 = 10;
pub(crate) const RPC_TAG_PP2_DRAFT_DSPARK: u8 = 11;
pub(crate) const RPC_TAG_PP2_KV_SAVE: u8 = 12;
pub(crate) const RPC_TAG_PP2_KV_RESTORE: u8 = 13;
pub(crate) const RPC_TAG_PP2_KV_EVICT: u8 = 14;
pub(crate) const RPC_TAG_STEP_RDMA: u8 = 15;
pub(crate) const RPC_TAG_SEED_DSPARK_BATCH: u8 = 16;
pub(crate) const RPC_TAG_SNAPSHOT_KV_BATCH: u8 = 17;
pub(crate) const RPC_TAG_FORK_SLOT_KV: u8 = 19;
pub(crate) const RPC_TAG_SET_TREE_SPEC: u8 = 20;
pub(crate) const RPC_TAG_COMMIT_TREE_B: u8 = 21;
pub(crate) const RPC_TAG_POST_SPEC_COMMIT: u8 = 22;
pub(crate) const RPC_TAG_STEP_TOKENS: u8 = 23;
pub(crate) const RPC_TAG_DRAFT_DSPARK_LOCAL: u8 = 24;
pub(crate) const RPC_TAG_STEP_TOKENS_COMPACT: u8 = 25;
pub(crate) const RPC_TAG_SET_LORA_MASK: u8 = 26;
pub(crate) const RPC_TAG_SWAP_LORA: u8 = 27;
pub(crate) const RPC_TAG_WARM_ENGRAM_L1: u8 = 28;
pub(crate) const RPC_TAG_VERIFY_SPEC_STEP: u8 = 29;
pub(crate) const RPC_TAG_HEARTBEAT: u8 = 30;
pub(crate) const RPC_TAG_SWAP_LORA_BYTES: u8 = 31;
pub(crate) const RPC_TAG_PROJECT_WOB: u8 = 32;

#[inline]
pub(crate) fn push_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}
#[inline]
pub(crate) fn push_i32(buf: &mut Vec<u8>, v: i32) {
    buf.extend_from_slice(&v.to_le_bytes());
}
#[inline]
pub(crate) fn push_u64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}
#[inline]
pub(crate) fn push_i32_slice(buf: &mut Vec<u8>, s: &[i32]) {
    // SAFETY: Source/destination pointers are valid, non-overlapping, aligned POD buffers within allocated bounds.
    let raw = unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) };
    buf.extend_from_slice(raw);
}
#[inline]
pub(crate) fn push_u16_slice(buf: &mut Vec<u8>, s: &[u16]) {
    // SAFETY: Source/destination pointers are valid, non-overlapping, aligned POD buffers within allocated bounds.
    let raw = unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 2) };
    buf.extend_from_slice(raw);
}

/// Idle-safe top-level RPC tag read for workers: blocks indefinitely across 5s `WouldBlock`/`TimedOut`
/// slices while the cluster is idle (dead peers are still detected by TCP keepalive + EOF).
#[inline]
pub(crate) fn read_rpc_tag<R: Read>(stream: &mut R) -> Result<u8> {
    let mut b = [0u8; 1];
    loop {
        match stream.read(&mut b) {
            Ok(0) => bail!("RPC TCP unexpected EOF waiting for tag (peer closed)"),
            Ok(_) => return Ok(b[0]),
            Err(e)
                if e.kind() == std::io::ErrorKind::Interrupted
                    || e.kind() == std::io::ErrorKind::WouldBlock
                    || e.kind() == std::io::ErrorKind::TimedOut =>
            {
                continue;
            }
            Err(e) => return Err(e.into()),
        }
    }
}

#[inline]
pub(crate) fn read_u8<R: Read>(stream: &mut R) -> Result<u8> {
    let mut b = [0u8; 1];
    read_exact_bounded(stream, &mut b)?;
    Ok(b[0])
}
#[inline]
pub(crate) fn read_u32<R: Read>(stream: &mut R) -> Result<u32> {
    let mut b = [0u8; 4];
    read_exact_bounded(stream, &mut b)?;
    Ok(u32::from_le_bytes(b))
}
#[inline]
pub(crate) fn read_i32<R: Read>(stream: &mut R) -> Result<i32> {
    let mut b = [0u8; 4];
    read_exact_bounded(stream, &mut b)?;
    Ok(i32::from_le_bytes(b))
}
#[inline]
pub(crate) fn read_u64<R: Read>(stream: &mut R) -> Result<u64> {
    let mut b = [0u8; 8];
    read_exact_bounded(stream, &mut b)?;
    Ok(u64::from_le_bytes(b))
}
#[inline]
pub(crate) fn read_i32_vec<R: Read>(stream: &mut R, dst: &mut Vec<i32>, count: usize) -> Result<()> {
    dst.resize(count, 0);
    // SAFETY: Source/destination pointers are valid, non-overlapping, aligned POD buffers within allocated bounds.
    let raw = unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, count * 4) };
    read_exact_bounded(stream, raw)?;
    Ok(())
}
#[inline]
pub(crate) fn read_u16_vec<R: Read>(stream: &mut R, dst: &mut Vec<u16>, count: usize) -> Result<()> {
    dst.resize(count, 0);
    // SAFETY: Source/destination pointers are valid, non-overlapping, aligned POD buffers within allocated bounds.
    let raw = unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, count * 2) };
    read_exact_bounded(stream, raw)?;
    Ok(())
}


pub(crate) fn encode_rpc_step_tokens_compact_for_rank(
    tx: &mut Vec<u8>,
    rank: usize,
    m: usize,
    slot_id: i32,
    start_pos: i32,
    token_ids: &[i32],
    ctx4_batch: &[[i32; 4]],
    use_engram: bool,
    use_cuda_graph: bool,
    head_mode: HeadMode,
    yoco_keep: i32,
    yoco_swa_min_pos: i32,
    next_ctx4: Option<&[[i32; 4]]>,
    next_is_sp4: bool,
    split_l0_engram: bool,
) {
    let m_q = m / 4;
    let r_start = rank * m_q;
    let has_next_pf = use_engram && next_ctx4.map(|n| !n.is_empty()).unwrap_or(false);
    let flags: u8 = (use_engram as u8)
        | ((use_cuda_graph as u8) << 1)
        | ((head_mode as u8) << 2)
        | ((has_next_pf as u8) << 5)
        | (((has_next_pf && next_is_sp4) as u8) << 6)
        | ((split_l0_engram as u8) << 7);
    tx.clear();
    tx.push(RPC_TAG_STEP_TOKENS_COMPACT);
    push_u32(tx, m as u32);
    tx.push(flags);
    push_i32(tx, yoco_keep);
    push_i32(tx, yoco_swa_min_pos);
    push_i32(tx, slot_id);
    push_i32(tx, start_pos);
    push_u32(tx, m_q as u32);
    // 3 preceding context tokens [p-3, p-2, p-1] so worker reconstructs exact ctx4 locally!
    let pre3 = if use_engram && m_q > 0 {
        let c0 = ctx4_batch[r_start];
        [c0[3], c0[2], c0[1]]
    } else {
        [0, 0, 0]
    };
    push_i32_slice(tx, &pre3);
    push_i32_slice(tx, &token_ids[r_start..r_start + m_q]);
    if let Some(nxt) = next_ctx4.filter(|_| has_next_pf) {
        let nm = nxt.len();
        let (nr_start, n_rows) = if next_is_sp4 {
            let nm_q = nm / 4;
            (rank * nm_q, nm_q)
        } else {
            (0, nm)
        };
        push_u32(tx, nm as u32);
        push_u32(tx, n_rows as u32);
        let npre3 = if n_rows > 0 {
            let c0 = nxt[nr_start];
            [c0[3], c0[2], c0[1]]
        } else {
            [0, 0, 0]
        };
        push_i32_slice(tx, &npre3);
        tx.reserve(n_rows * 4);
        for row in &nxt[nr_start..nr_start + n_rows] {
            push_i32(tx, row[0]);
        }
    }
}

pub(crate) fn encode_rpc_step_tokens_ex(
    tx: &mut Vec<u8>,
    slot_ids: &[i32],
    positions: &[i32],
    token_ids: &[i32],
    ctx4_batch: &[[i32; 4]],
    use_engram: bool,
    use_cuda_graph: bool,
    head_mode: HeadMode,
    yoco_keep: i32,
    yoco_swa_min_pos: i32,
    next_ctx4: Option<&[[i32; 4]]>,
    next_is_sp4: bool,
    split_l0_engram: bool,
) {
    let m = slot_ids.len() as u32;
    let has_next_pf = use_engram && next_ctx4.map(|n| !n.is_empty()).unwrap_or(false);
    let flags: u8 = (use_engram as u8)
        | ((use_cuda_graph as u8) << 1)
        | ((head_mode as u8) << 2)
        | ((has_next_pf as u8) << 5)
        | (((has_next_pf && next_is_sp4) as u8) << 6)
        | (((use_engram && split_l0_engram) as u8) << 7);
    tx.clear();
    tx.push(RPC_TAG_STEP_TOKENS);
    push_u32(tx, m);
    tx.push(flags);
    push_i32(tx, yoco_keep);
    push_i32(tx, yoco_swa_min_pos);
    push_i32_slice(tx, slot_ids);
    push_i32_slice(tx, positions);
    push_i32_slice(tx, token_ids);
    if use_engram {
        // SAFETY: `[i32; 4]` is contiguous POD with alignment 4 and size 16 bytes.
        let flat = unsafe { std::slice::from_raw_parts(ctx4_batch.as_ptr() as *const i32, ctx4_batch.len() * 4) };
        push_i32_slice(tx, flat);
    }
    if let Some(nxt) = next_ctx4.filter(|_| has_next_pf) {
        push_u32(tx, nxt.len() as u32);
        // SAFETY: `[i32; 4]` is contiguous POD with alignment 4 and size 16 bytes.
        let nflat = unsafe { std::slice::from_raw_parts(nxt.as_ptr() as *const i32, nxt.len() * 4) };
        push_i32_slice(tx, nflat);
    }
}

pub(crate) fn encode_rpc_step_tokens_with_prefetch(
    tx: &mut Vec<u8>,
    slot_ids: &[i32],
    positions: &[i32],
    token_ids: &[i32],
    ctx4_batch: &[[i32; 4]],
    use_engram: bool,
    use_cuda_graph: bool,
    head_mode: HeadMode,
    yoco_keep: i32,
    yoco_swa_min_pos: i32,
    next_ctx4: Option<&[[i32; 4]]>,
    next_is_sp4: bool,
) {
    encode_rpc_step_tokens_ex(
        tx, slot_ids, positions, token_ids, ctx4_batch,
        use_engram, use_cuda_graph, head_mode, yoco_keep, yoco_swa_min_pos,
        next_ctx4, next_is_sp4, false,
    );
}

pub(crate) fn encode_rpc_step_tokens_split(
    tx: &mut Vec<u8>,
    slot_ids: &[i32],
    positions: &[i32],
    token_ids: &[i32],
    ctx4_batch: &[[i32; 4]],
    use_engram: bool,
    use_cuda_graph: bool,
    head_mode: HeadMode,
    yoco_keep: i32,
    yoco_swa_min_pos: i32,
    split_l0_engram: bool,
) {
    encode_rpc_step_tokens_ex(
        tx, slot_ids, positions, token_ids, ctx4_batch,
        use_engram, use_cuda_graph, head_mode, yoco_keep, yoco_swa_min_pos,
        None, false, split_l0_engram,
    );
}

pub(crate) fn encode_rpc_warm_engram_l1(tx: &mut Vec<u8>, ctx4_batch: &[[i32; 4]]) {
    tx.clear();
    tx.push(RPC_TAG_WARM_ENGRAM_L1);
    push_u32(tx, ctx4_batch.len() as u32);
    if !ctx4_batch.is_empty() {
        // SAFETY: `[i32; 4]` is contiguous POD with alignment 4 and size 16 bytes.
        let flat = unsafe { std::slice::from_raw_parts(ctx4_batch.as_ptr() as *const i32, ctx4_batch.len() * 4) };
        push_i32_slice(tx, flat);
    }
}

pub(crate) fn encode_rpc_verify_spec_step(
    tx: &mut Vec<u8>,
    tree_spec: Option<(i32, i32, i32, i32, &[u32; 16], &[i32; 16])>,
    snap_items: &[(i32, i32, i32)],
    slot_ids: &[i32],
    positions: &[i32],
    token_ids: &[i32],
    ctx4_batch: &[[i32; 4]],
    use_engram: bool,
    use_cuda_graph: bool,
    head_mode: HeadMode,
    split_l0_engram: bool,
) {
    let m = slot_ids.len() as u32;
    let has_tree = tree_spec.is_some();
    let flags: u8 = (use_engram as u8)
        | ((use_cuda_graph as u8) << 1)
        | ((head_mode as u8) << 2)
        | ((has_tree as u8) << 5)
        | (((use_engram && split_l0_engram) as u8) << 7);
    tx.clear();
    tx.push(RPC_TAG_VERIFY_SPEC_STEP);
    push_u32(tx, m);
    tx.push(flags);
    push_u32(tx, snap_items.len() as u32);
    for &(sl, bp, cnt) in snap_items {
        push_i32(tx, sl);
        push_i32(tx, bp);
        push_i32(tx, cnt);
    }
    if let Some((t_sl, t_bp, t_ka, t_kb, mask_16, b_idx_16)) = tree_spec {
        push_i32(tx, t_sl);
        push_i32(tx, t_bp);
        push_i32(tx, t_ka);
        push_i32(tx, t_kb);
        for &mv in mask_16 {
            push_u32(tx, mv);
        }
        push_i32_slice(tx, b_idx_16);
    }
    push_i32_slice(tx, slot_ids);
    push_i32_slice(tx, positions);
    push_i32_slice(tx, token_ids);
    if use_engram {
        // SAFETY: `[i32; 4]` is contiguous POD with alignment 4 and size 16 bytes.
        let flat = unsafe { std::slice::from_raw_parts(ctx4_batch.as_ptr() as *const i32, ctx4_batch.len() * 4) };
        push_i32_slice(tx, flat);
    }
}

pub(crate) fn encode_rpc_step_tokens(
    tx: &mut Vec<u8>,
    slot_ids: &[i32],
    positions: &[i32],
    token_ids: &[i32],
    ctx4_batch: &[[i32; 4]],
    use_engram: bool,
    use_cuda_graph: bool,
    head_mode: HeadMode,
    yoco_keep: i32,
    yoco_swa_min_pos: i32,
) {
    encode_rpc_step_tokens_ex(
        tx, slot_ids, positions, token_ids, ctx4_batch,
        use_engram, use_cuda_graph, head_mode, yoco_keep, yoco_swa_min_pos,
        None, false, false,
    );
}

pub(crate) fn encode_rpc_draft_dspark_local(
    tx: &mut Vec<u8>,
    slot_ids: &[i32],
    win_start: &[i32],
    win_count: &[i32],
    draft_positions: &[i32],
    prev_toks: &[i32],
    blk: i32,
    k: i32,
    chain_mode: i32,
    use_cuda_graph: bool,
    sample_params: &[naizi_ffi::DsparkSampleParams],
) {
    tx.clear();
    tx.push(RPC_TAG_DRAFT_DSPARK_LOCAL);
    push_u32(tx, slot_ids.len() as u32);
    push_i32(tx, blk);
    push_i32(tx, k);
    push_i32(tx, chain_mode);
    tx.push(use_cuda_graph as u8);
    for sp in sample_params {
        push_u64(tx, sp.seed);
        push_i32(tx, sp.base_pos);
        push_u32(tx, sp.inv_temp.to_bits());
        push_u32(tx, sp.top_p.to_bits());
        push_i32(tx, sp.top_k);
        push_u32(tx, sp.q_scale.to_bits());
        push_i32(tx, sp.emc_mode);
    }
    push_i32_slice(tx, slot_ids);
    push_i32_slice(tx, win_start);
    push_i32_slice(tx, win_count);
    push_i32_slice(tx, prev_toks);
    push_i32_slice(tx, draft_positions);
}

pub(crate) fn send_rpc_step_vl(
    stream: &mut TcpStream,
    tx: &mut Vec<u8>,
    slot_ids: &[i32],
    positions: &[i32],
    embed_bf16: &[u16],
    engram_bf16: &[Vec<u16>; 2],
    image_mask: Option<&[u8]>,
    use_engram: bool,
    use_cuda_graph: bool,
    head_mode: HeadMode,
    yoco_keep: i32,
    yoco_swa_min_pos: i32,
) -> Result<()> {
    let m = slot_ids.len() as u32;
    let has_img = image_mask.is_some();
    let flags: u8 = (use_engram as u8)
        | (((use_cuda_graph && !has_img) as u8) << 1)
        | ((head_mode as u8) << 2)
        | ((has_img as u8) << 7);
    tx.clear();
    tx.push(RPC_TAG_STEP);
    push_u32(tx, m);
    tx.push(flags);
    push_i32(tx, yoco_keep);
    push_i32(tx, yoco_swa_min_pos);
    push_i32_slice(tx, slot_ids);
    push_i32_slice(tx, positions);
    push_u16_slice(tx, embed_bf16);
    if use_engram {
        push_u16_slice(tx, &engram_bf16[0]);
        push_u16_slice(tx, &engram_bf16[1]);
    }
    if let Some(mask) = image_mask {
        tx.extend_from_slice(mask);
    }
    stream.write_all(tx)?;
    Ok(())
}

pub(crate) fn send_rpc_step(
    stream: &mut TcpStream,
    tx: &mut Vec<u8>,
    slot_ids: &[i32],
    positions: &[i32],
    embed_bf16: &[u16],
    engram_bf16: &[Vec<u16>; 2],
    use_engram: bool,
    use_cuda_graph: bool,
    head_mode: HeadMode,
    yoco_keep: i32,
    yoco_swa_min_pos: i32,
) -> Result<()> {
    send_rpc_step_vl(
        stream, tx, slot_ids, positions, embed_bf16, engram_bf16, None,
        use_engram, use_cuda_graph, head_mode, yoco_keep, yoco_swa_min_pos,
    )
}

/// Ultra-lightweight TCP trigger after one-sided CX-7 RDMA_WRITE of embed + Engram payloads.
/// When `rs_half_staged == true`, Rank 0 stages only Rank 1's `[m/2..m)` half.
pub(crate) fn send_rpc_step_rdma(
    stream: &mut TcpStream,
    tx: &mut Vec<u8>,
    slot_ids: &[i32],
    positions: &[i32],
    use_engram: bool,
    use_cuda_graph: bool,
    head_mode: HeadMode,
    yoco_keep: i32,
    yoco_swa_min_pos: i32,
    want_h2d_ack: bool,
    rs_half_staged: bool,
    split_l0_engram: bool,
) -> Result<()> {
    let m = slot_ids.len() as u32;
    let flags: u8 = (use_engram as u8)
        | ((use_cuda_graph as u8) << 1)
        | ((head_mode as u8) << 2)
        | ((want_h2d_ack as u8) << 5)
        | ((rs_half_staged as u8) << 6)
        | ((split_l0_engram as u8) << 7);
    tx.clear();
    tx.push(RPC_TAG_STEP_RDMA);
    push_u32(tx, m);
    tx.push(flags);
    push_i32(tx, yoco_keep);
    push_i32(tx, yoco_swa_min_pos);
    push_i32_slice(tx, slot_ids);
    push_i32_slice(tx, positions);
    stream.write_all(tx)?;
    Ok(())
}

pub(crate) fn send_rpc_seed_dspark_batch(
    stream: &mut TcpStream,
    tx: &mut Vec<u8>,
    slot_ids: &[i32],
    positions: &[i32],
    row_ids: &[i32],
) -> Result<()> {
    tx.clear();
    tx.push(RPC_TAG_SEED_DSPARK_BATCH);
    push_u32(tx, slot_ids.len() as u32);
    push_i32_slice(tx, slot_ids);
    push_i32_slice(tx, positions);
    push_i32_slice(tx, row_ids);
    stream.write_all(tx)?;
    Ok(())
}

pub(crate) fn encode_rpc_snapshot_kv_batch(
    tx: &mut Vec<u8>,
    items: &[(i32, i32, i32)],
) {
    tx.clear();
    tx.push(RPC_TAG_SNAPSHOT_KV_BATCH);
    push_u32(tx, items.len() as u32);
    for &(sl, bp, cnt) in items {
        push_i32(tx, sl);
        push_i32(tx, bp);
        push_i32(tx, cnt);
    }
}

pub(crate) fn send_rpc_seed_dspark(
    stream: &mut TcpStream,
    tx: &mut Vec<u8>,
    slot_ids: &[i32],
    positions: &[i32],
    start_row: usize,
) -> Result<()> {
    tx.clear();
    tx.push(RPC_TAG_SEED_DSPARK);
    push_u32(tx, slot_ids.len() as u32);
    push_u64(tx, start_row as u64);
    push_i32_slice(tx, slot_ids);
    push_i32_slice(tx, positions);
    stream.write_all(tx)?;
    Ok(())
}

pub(crate) fn send_rpc_draft_dspark(
    stream: &mut TcpStream,
    tx: &mut Vec<u8>,
    slot_ids: &[i32],
    win_start: &[i32],
    win_count: &[i32],
    draft_positions: &[i32],
    prev_toks: &[i32],
    embed_bf16: &[u16],
    blk: i32,
    k: i32,
    chain_mode: i32,
    use_cuda_graph: bool,
    sample_params: &[naizi_ffi::DsparkSampleParams],
) -> Result<()> {
    tx.clear();
    tx.push(RPC_TAG_DRAFT_DSPARK);
    push_u32(tx, slot_ids.len() as u32);
    push_i32(tx, blk);
    push_i32(tx, k);
    push_i32(tx, chain_mode);
    tx.push(use_cuda_graph as u8);
    for sp in sample_params {
        push_u64(tx, sp.seed);
        push_i32(tx, sp.base_pos);
        push_u32(tx, sp.inv_temp.to_bits());
        push_u32(tx, sp.top_p.to_bits());
        push_i32(tx, sp.top_k);
        push_u32(tx, sp.q_scale.to_bits());
        push_i32(tx, sp.emc_mode);
    }
    push_i32_slice(tx, slot_ids);
    push_i32_slice(tx, win_start);
    push_i32_slice(tx, win_count);
    push_i32_slice(tx, prev_toks);
    push_i32_slice(tx, draft_positions);
    push_u16_slice(tx, embed_bf16);
    stream.write_all(tx)?;
    Ok(())
}

pub(crate) fn encode_rpc_snapshot_kv(tx: &mut Vec<u8>, slot_id: i32, base_pos: i32, snap_cnt: i32) {
    tx.clear();
    tx.push(RPC_TAG_SNAPSHOT_KV);
    push_i32(tx, slot_id);
    push_i32(tx, base_pos);
    push_i32(tx, snap_cnt);
}

pub(crate) fn send_rpc_rollback_kv(stream: &mut TcpStream, tx: &mut Vec<u8>, slot_id: i32, base_pos: i32, new_len: i32, restore_cnt: i32) -> Result<()> {
    tx.clear();
    tx.push(RPC_TAG_ROLLBACK_KV);
    push_i32(tx, slot_id);
    push_i32(tx, base_pos);
    push_i32(tx, new_len);
    push_i32(tx, restore_cnt);
    stream.write_all(tx)?;
    Ok(())
}

pub(crate) fn send_rpc_reset_slot(stream: &mut TcpStream, tx: &mut Vec<u8>, slot_id: i32) -> Result<()> {
    tx.clear();
    tx.push(RPC_TAG_RESET_SLOT);
    push_i32(tx, slot_id);
    stream.write_all(tx)?;
    Ok(())
}

pub(crate) fn send_rpc_fork_slot_kv(stream: &mut TcpStream, tx: &mut Vec<u8>, src_slot: i32, dst_slot: i32, seq_len: usize) -> Result<()> {
    tx.clear();
    tx.push(RPC_TAG_FORK_SLOT_KV);
    push_i32(tx, src_slot);
    push_i32(tx, dst_slot);
    push_u32(tx, seq_len as u32);
    stream.write_all(tx)?;
    Ok(())
}

pub(crate) fn encode_rpc_set_tree_spec(
    tx: &mut Vec<u8>,
    active: bool,
    slot_id: i32,
    base_pos: i32,
    k_a: i32,
    k_b: i32,
    mask_16: &[u32; 16],
    b_idx_16: &[i32; 16],
) {
    tx.clear();
    tx.push(RPC_TAG_SET_TREE_SPEC);
    tx.push(active as u8);
    push_i32(tx, slot_id);
    push_i32(tx, base_pos);
    push_i32(tx, k_a);
    push_i32(tx, k_b);
    if active {
        for &m in mask_16 {
            push_u32(tx, m);
        }
        for &bi in b_idx_16 {
            push_i32(tx, bi);
        }
    }
}

pub(crate) fn send_rpc_commit_tree_b(
    stream: &mut TcpStream,
    tx: &mut Vec<u8>,
    slot_id: i32,
    base_pos: i32,
    b_offset: i32,
    k_b_acc: i32,
    new_len: i32,
) -> Result<()> {
    tx.clear();
    tx.push(RPC_TAG_COMMIT_TREE_B);
    push_i32(tx, slot_id);
    push_i32(tx, base_pos);
    push_i32(tx, b_offset);
    push_i32(tx, k_b_acc);
    push_i32(tx, new_len);
    stream.write_all(tx)?;
    Ok(())
}

/// Fused single-syscall post-speculative commit RPC: combines rollback_kv + optional alt-branch commit + DSpark seeding + optional tree-spec clear!
pub(crate) fn encode_rpc_post_spec_commit(
    tx: &mut Vec<u8>,
    rb_items: &[(i32, i32, i32, i32)],
    alt_commit: Option<(i32, i32, i32, i32, i32)>, //(slot_id, base_pos, b_offset, k_b_acc, new_len)
    seed_sids: &[i32],
    seed_poss: &[i32],
    seed_rows: &[i32],
    clear_tree_spec: bool,
) {
    tx.clear();
    tx.push(RPC_TAG_POST_SPEC_COMMIT);
    push_u32(tx, rb_items.len() as u32);
    for &(sl, bp, nl, rc) in rb_items {
        push_i32(tx, sl);
        push_i32(tx, bp);
        push_i32(tx, nl);
        push_i32(tx, rc);
    }
    let flags: u8 = (alt_commit.is_some() as u8) | ((clear_tree_spec as u8) << 1);
    tx.push(flags);
    if let Some((sl, bp, boff, kb, nl)) = alt_commit {
        push_i32(tx, sl);
        push_i32(tx, bp);
        push_i32(tx, boff);
        push_i32(tx, kb);
        push_i32(tx, nl);
    }
    push_u32(tx, seed_sids.len() as u32);
    if !seed_sids.is_empty() {
        push_i32_slice(tx, seed_sids);
        push_i32_slice(tx, seed_poss);
        push_i32_slice(tx, seed_rows);
    }
}

pub(crate) fn send_rpc_kv_import_staging(
    stream: &mut TcpStream,
    tx: &mut Vec<u8>,
    slot_id: i32,
    seq_len: usize,
) -> Result<()> {
    tx.clear();
    tx.push(RPC_TAG_KV_IMPORT_STAGING);
    push_i32(tx, slot_id);
    push_u32(tx, seq_len as u32);
    stream.write_all(tx)?;
    Ok(())
}

pub(crate) fn send_rpc_kv_import_local_pages(
    stream: &mut TcpStream,
    tx: &mut Vec<u8>,
    slot_id: i32,
    seq_len: usize,
    total_bytes: usize,
    pages: &[u32],
) -> Result<()> {
    tx.clear();
    tx.push(RPC_TAG_KV_IMPORT_LOCAL_PAGES);
    push_i32(tx, slot_id);
    push_u32(tx, seq_len as u32);
    push_u32(tx, total_bytes as u32);
    push_u32(tx, pages.len() as u32);
    for &p in pages {
        push_u32(tx, p);
    }
    stream.write_all(tx)?;
    Ok(())
}

pub(crate) fn send_rpc_pp2_stage1(
    stream: &mut TcpStream,
    tx: &mut Vec<u8>,
    buf_slot: u8,
    slot_ids: &[i32],
    positions: &[i32],
    use_cuda_graph: bool,
    head_mode: HeadMode,
) -> Result<()> {
    let flags: u8 = ((use_cuda_graph as u8) << 1) | ((head_mode as u8) << 2);
    tx.clear();
    tx.push(RPC_TAG_PP2_STAGE1);
    tx.push(buf_slot);
    push_u32(tx, slot_ids.len() as u32);
    tx.push(flags);
    push_i32_slice(tx, slot_ids);
    push_i32_slice(tx, positions);
    stream.write_all(tx)?;
    Ok(())
}

pub(crate) fn send_rpc_pp2_draft_dspark(
    stream: &mut TcpStream,
    tx: &mut Vec<u8>,
    slot_ids: &[i32],
    win_start: &[i32],
    win_count: &[i32],
    draft_positions: &[i32],
    prev_toks: &[i32],
    embed_bf16: &[u16],
    blk: i32,
    k: i32,
    use_cuda_graph: bool,
) -> Result<()> {
    tx.clear();
    tx.push(RPC_TAG_PP2_DRAFT_DSPARK);
    push_u32(tx, slot_ids.len() as u32);
    push_i32(tx, blk);
    push_i32(tx, k);
    tx.push(use_cuda_graph as u8);
    push_i32_slice(tx, slot_ids);
    push_i32_slice(tx, win_start);
    push_i32_slice(tx, win_count);
    push_i32_slice(tx, prev_toks);
    push_i32_slice(tx, draft_positions);
    push_u16_slice(tx, embed_bf16);
    stream.write_all(tx)?;
    Ok(())
}

pub(crate) fn send_rpc_pp2_kv_save(
    stream: &mut TcpStream,
    tx: &mut Vec<u8>,
    slot_id: i32,
    seq_len: usize,
    key: u128,
    dspark_valid: bool,
) -> Result<()> {
    tx.clear();
    tx.push(RPC_TAG_PP2_KV_SAVE);
    push_i32(tx, slot_id);
    push_u32(tx, seq_len as u32);
    push_u64(tx, (key >> 64) as u64);
    push_u64(tx, key as u64);
    tx.push(dspark_valid as u8);
    stream.write_all(tx)?;
    Ok(())
}

pub(crate) fn send_rpc_pp2_kv_restore(
    stream: &mut TcpStream,
    tx: &mut Vec<u8>,
    slot_id: i32,
    key: u128,
) -> Result<()> {
    tx.clear();
    tx.push(RPC_TAG_PP2_KV_RESTORE);
    push_i32(tx, slot_id);
    push_u64(tx, (key >> 64) as u64);
    push_u64(tx, key as u64);
    stream.write_all(tx)?;
    Ok(())
}

pub(crate) fn send_rpc_pp2_kv_evict(stream: &mut TcpStream, tx: &mut Vec<u8>, key: u128) -> Result<()> {
    tx.clear();
    tx.push(RPC_TAG_PP2_KV_EVICT);
    push_u64(tx, (key >> 64) as u64);
    push_u64(tx, key as u64);
    stream.write_all(tx)?;
    Ok(())
}

pub(crate) fn write_i32_slice<W: Write>(stream: &mut W, data: &[i32]) -> Result<()> {
    // SAFETY: Source/destination pointers are valid, non-overlapping, aligned POD buffers within allocated bounds.
    let raw = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
    stream.write_all(raw)?;
    Ok(())
}

pub(crate) fn read_i32_slice_exact<R: Read>(stream: &mut R, dst: &mut [i32]) -> Result<()> {
    // SAFETY: Source/destination pointers are valid, non-overlapping, aligned POD buffers within allocated bounds.
    let raw = unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, dst.len() * 4) };
    read_exact_bounded(stream, raw)?;
    Ok(())
}

pub(crate) fn send_rpc_shutdown(stream: &mut TcpStream) -> Result<()> {
    stream.write_all(&[RPC_TAG_SHUTDOWN])?;
    Ok(())
}

pub(crate) fn send_rpc_set_lora_mask(stream: &mut TcpStream, tx: &mut Vec<u8>, rows: &[u8]) -> Result<()> {
    tx.clear();
    tx.push(RPC_TAG_SET_LORA_MASK);
    let active = !rows.is_empty() && rows.iter().any(|&v| v != 0);
    tx.push(active as u8);
    if active {
        push_u32(tx, rows.len() as u32);
        tx.extend_from_slice(rows);
    }
    stream.write_all(tx)?;
    Ok(())
}

pub(crate) fn send_rpc_swap_lora(stream: &mut TcpStream, tx: &mut Vec<u8>, path: Option<&str>) -> Result<()> {
    tx.clear();
    tx.push(RPC_TAG_SWAP_LORA);
    if let Some(p) = path {
        let b = p.as_bytes();
        push_u32(tx, b.len() as u32);
        tx.extend_from_slice(b);
    } else {
        push_u32(tx, 0);
    }
    stream.write_all(tx)?;
    let status = read_u8(stream)?;
    if status != 0 {
        anyhow::bail!("Worker failed swapping LoRA (status={})", status);
    }
    Ok(())
}

pub(crate) fn write_f32_slice<W: Write>(stream: &mut W, data: &[f32]) -> Result<()> {
    // SAFETY: Source/destination pointers are valid, non-overlapping, aligned POD buffers within allocated bounds.
    let raw = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
    stream.write_all(&(raw.len() as u64).to_le_bytes())?;
    stream.write_all(raw)?;
    Ok(())
}

pub(crate) fn read_f32_slice<R: Read>(stream: &mut R, dst: &mut [f32]) -> Result<()> {
    let mut lb = [0u8; 8];
    read_exact_bounded(stream, &mut lb)?;
    let nbytes = u64::from_le_bytes(lb) as usize;
    if nbytes != dst.len() * 4 {
        bail!("RPC f32 slice size mismatch: got {} B, expected {} B", nbytes, dst.len() * 4);
    }
    // SAFETY: Source/destination pointers are valid, non-overlapping, aligned POD buffers within allocated bounds.
    let raw = unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, nbytes) };
    read_exact_bounded(stream, raw)?;
    Ok(())
}

/// Broadcast raw PEFT LoRA adapter bytes (`adapter_config.json` + `adapter_model.safetensors`)
/// to zero-disk worker ranks so hot-swapping requires ZERO local LoRA files on workers!
pub(crate) fn send_rpc_swap_lora_bytes(
    stream: &mut TcpStream,
    tx: &mut Vec<u8>,
    name: &str,
    path_label: &str,
    cfg_json: Option<&[u8]>,
    st_bytes: &[u8],
) -> Result<()> {
    tx.clear();
    tx.push(RPC_TAG_SWAP_LORA_BYTES);
    let nb = name.as_bytes();
    push_u32(tx, nb.len() as u32);
    tx.extend_from_slice(nb);
    let pb = path_label.as_bytes();
    push_u32(tx, pb.len() as u32);
    tx.extend_from_slice(pb);
    let cb = cfg_json.unwrap_or(&[]);
    push_u32(tx, cb.len() as u32);
    tx.extend_from_slice(cb);
    push_u64(tx, st_bytes.len() as u64);
    stream.write_all(tx)?;
    stream.write_all(st_bytes)?;
    let status = read_u8(stream)?;
    if status != 0 {
        anyhow::bail!("Worker failed loading inline LoRA bytes (status={})", status);
    }
    Ok(())
}

pub(crate) fn send_rpc_project_wob(
    s: &mut TcpStream,
    buf: &mut Vec<u8>,
    local_lid: usize,
    target_kind: u8,
    rank_r: usize,
    dirs_f32: &[f32],
) -> Result<Vec<f32>> {
    buf.clear();
    buf.push(RPC_TAG_PROJECT_WOB);
    push_u32(buf, local_lid as u32);
    buf.push(target_kind);
    push_u32(buf, rank_r as u32);
    push_u32(buf, dirs_f32.len() as u32);
    s.write_all(buf)?;
    write_f32_slice(s, dirs_f32)?;
    let status = read_u8(s)?;
    if status != 0 {
        bail!("Worker RPC_TAG_PROJECT_WOB failed with status {}", status);
    }
    let out_len = read_u32(s)? as usize;
    let mut out = vec![0.0f32; out_len];
    read_f32_slice(s, &mut out)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn worker_pool_empty_for_tp1_and_wire_codec_roundtrips() {
        let mut pool = WorkerRpcPool::empty();
        assert!(pool.is_empty());
        assert_eq!(pool.len(), 0);
        assert!(pool.primary_mut().is_none());

        let mut buf = Vec::new();
        push_u32(&mut buf, 0x1234_5678);
        push_i32(&mut buf, -42);
        push_u64(&mut buf, 0xDEAD_BEEF_CAFE_BABE);
        push_i32_slice(&mut buf, &[1, -2, 3]);
        push_u16_slice(&mut buf, &[10, 20]);
        assert_eq!(buf.len(), 4 + 4 + 8 + 12 + 4);
    }

    #[test]
    fn worker_rpc_pool_iter_and_shutdown_on_empty_pool_is_noop() {
        let mut pool = WorkerRpcPool::from_streams(Vec::new());
        assert_eq!(pool.iter_mut().count(), 0);
        pool.shutdown_all();
    }

    #[test]
    fn wire_codec_f32_and_i32_slices_roundtrip_over_tcp_loopback() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            let mut fbuf = [0.0f32; 4];
            read_f32_slice(&mut s, &mut fbuf).unwrap();
            let mut ibuf = [0i32; 3];
            read_i32_slice_exact(&mut s, &mut ibuf).unwrap();
            (fbuf, ibuf)
        });
        let mut client = TcpStream::connect(addr).unwrap();
        write_f32_slice(&mut client, &[1.5, -2.25, 0.0, 42.0]).unwrap();
        write_i32_slice(&mut client, &[-7, 0, 128805]).unwrap();
        let (fbuf, ibuf) = server.join().unwrap();
        assert_eq!(fbuf, [1.5, -2.25, 0.0, 42.0]);
        assert_eq!(ibuf, [-7, 0, 128805]);
    }

    #[test]
    fn read_f32_slice_rejects_mismatched_byte_length() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            let mut fbuf = [0.0f32; 8];
            read_f32_slice(&mut s, &mut fbuf).is_err()
        });
        let mut client = TcpStream::connect(addr).unwrap();
        write_f32_slice(&mut client, &[1.0, 2.0]).unwrap();
        assert!(server.join().unwrap());
    }

    #[test]
    fn worker_rpc_pool_accepts_4_ranks_out_of_order_and_broadcasts() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        // Connect ranks 3, 1, 2 deliberately out of order!
        let mut handles = Vec::new();
        for rank in [3usize, 1, 2] {
            let a = addr.clone();
            handles.push(std::thread::spawn(move || {
                let mut s = WorkerRpcPool::connect_ranked(&a, rank, 4).unwrap();
                let mut buf = [0u8; 4];
                s.read_exact(&mut buf).unwrap();
                // Echo back `[buf[0], rank]` so Rank 0 verifies exact slot ordering!
                s.write_all(&[buf[0], rank as u8]).unwrap();
            }));
        }
        let mut pool = WorkerRpcPool::accept_ordered(&listener, 4).unwrap();
        assert_eq!(pool.len(), 3);
        pool.broadcast_raw(&[0xAA, 0xBB, 0xCC, 0xDD]).unwrap();
        for expected_rank in 1..=3usize {
            let s = pool.rank_mut(expected_rank).unwrap();
            let mut reply = [0u8; 2];
            s.read_exact(&mut reply).unwrap();
            assert_eq!(reply, [0xAA, expected_rank as u8]);
        }
        for h in handles {
            h.join().unwrap();
        }
    }

    #[test]
    fn worker_rpc_pool_rejects_duplicate_or_invalid_rank() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let h = std::thread::spawn(move || {
            let _s1 = WorkerRpcPool::connect_ranked(&addr, 1, 4).unwrap();
            let _s2 = WorkerRpcPool::connect_ranked(&addr, 1, 4).unwrap(); // duplicate rank 1!
        });
        assert!(WorkerRpcPool::accept_ordered(&listener, 4).is_err());
        let _ = h.join();
    }
}
