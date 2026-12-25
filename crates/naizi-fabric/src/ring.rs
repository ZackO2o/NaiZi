//! Pluggable `CollectiveFabric` trait with `LocalFabric` (`TP=1`) and `RingNFabric` (`TP=2/4/8`).

use crate::rendezvous::{add_port_offset, rendezvous_ring_endpoints_tcp};
use anyhow::{bail, Result};
use libc::c_void;
use naizi_core::{FatalFaultKind, FatalWatchdog};
use naizi_ffi::{
    cuda_check, cudaMemcpyAsync, cudaStreamSynchronize, naizi_rdma_mesh_allgather,
    naizi_rdma_mesh_allreduce_bf16, naizi_rdma_mesh_close, naizi_rdma_mesh_connect, naizi_rdma_mesh_open,
    naizi_rdma_mesh_ring_step, naizi_rdma_probe_devices, naizi_uma_alloc_mapped, naizi_uma_free_mapped,
    CudaStream, NaiZiRailEndpoint, NaiZiRdmaMeshCtx, CUDA_MEMCPY_DEVICE_TO_HOST,
    CUDA_MEMCPY_HOST_TO_DEVICE,
};
use std::ffi::CString;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Arc;

/// Probe local ConnectX-7 RoCEv2 HCAs, active port states, MTUs, and auto-detected IPv4 GIDs.
pub fn probe_rdma_devices() -> i32 {
    // SAFETY: `naizi_rdma_probe_devices` is a stateless read-only libibverbs device enumeration call.
    unsafe { naizi_rdma_probe_devices() }
}

/// Unified collective transport interface decoupling the inference engine from hardcoded 2-rank RDMA.
pub trait CollectiveFabric: Send + Sync {
    fn rank(&self) -> usize;
    fn world_size(&self) -> usize;
    fn is_faulted(&self) -> bool;
    fn allreduce_bf16(
        &self,
        local_in_dev: *const c_void,
        out_dev: *mut c_void,
        num_elems: u32,
        stream: CudaStream,
    ) -> Result<()>;
}

/// Zero-overhead `TP=1` single-node fabric (no-op collectives).
pub struct LocalFabric;

impl CollectiveFabric for LocalFabric {
    fn rank(&self) -> usize { 0 }
    fn world_size(&self) -> usize { 1 }
    fn is_faulted(&self) -> bool { false }

    fn allreduce_bf16(
        &self,
        local_in_dev: *const c_void,
        out_dev: *mut c_void,
        num_elems: u32,
        stream: CudaStream,
    ) -> Result<()> {
        if local_in_dev as *const u8 != out_dev as *const u8 && num_elems > 0 {
            cuda_check(
                // SAFETY: All device pointers, stream handles, and dimensions are validated for the active CUDA context.
                unsafe {
                    naizi_ffi::cudaMemcpyAsync(
                        out_dev,
                        local_in_dev,
                        (num_elems as usize) * 2,
                        naizi_ffi::CUDA_MEMCPY_DEVICE_TO_DEVICE,
                        stream,
                    )
                },
                "LocalFabric memcpy",
            )?;
        }
        Ok(())
    }
}

/// Multi-peer N-rank Dual-Rail Ring fabric (`world_size ∈ {2, 4, 8}`) backed by `naizi_rdma_mesh_*`.
pub struct RingNFabric {
    rank: usize,
    world_size: usize,
    aligned_chunk: usize,
    uma_host: *mut c_void,
    mesh: *mut NaiZiRdmaMeshCtx,
    io_lock: std::sync::Mutex<()>,
    seq: AtomicU32,
    faulted: Arc<AtomicBool>,
    watchdog: Option<Arc<FatalWatchdog>>,
}

// SAFETY: Handle owns exclusive CUDA/RDMA/UMA resources moved between threads under engine synchronization.
unsafe impl Send for RingNFabric {}
unsafe impl Sync for RingNFabric {}

impl RingNFabric {
    pub fn init(
        rank: usize,
        world_size: usize,
        master_addr: &str,
        rail_devs: &[String],
        gid_indices: &[i32],
        slab_bytes: usize,
        watchdog: Option<Arc<FatalWatchdog>>,
    ) -> Result<Self> {
        if !matches!(world_size, 2 | 4 | 8) || rank >= world_size {
            bail!("RingNFabric invalid rank={} world_size={}", rank, world_size);
        }
        let num_rails = rail_devs.len();
        if num_rails == 0 || num_rails > 2 {
            bail!("RingNFabric requires 1 or 2 rails, got {}", num_rails);
        }
        let aligned = (slab_bytes.max(4096) + 4095) & !4095;
        let mut uma_host: *mut c_void = std::ptr::null_mut();
        let mut uma_dev: *mut c_void = std::ptr::null_mut();
        cuda_check(
            // SAFETY: RDMA/UMA handle is initialized and live for the duration of this FFI call on the pinned slab.
            unsafe { naizi_uma_alloc_mapped(aligned * 4, &mut uma_host, &mut uma_dev) },
            "RingNFabric uma alloc",
        )?;

        let c_names: Result<Vec<CString>> = rail_devs
            .iter()
            .map(|s| CString::new(s.as_str()).map_err(Into::into))
            .collect();
        let c_names = c_names?;
        let c_ptrs: Vec<*const libc::c_char> = c_names.iter().map(|s| s.as_ptr()).collect();
        let gids: Vec<i32> = if gid_indices.len() == num_rails {
            gid_indices.to_vec()
        } else {
            vec![-1i32; num_rails]
        };
        let num_neighbors = if world_size == 2 { 1 } else { 2 };
        let mut local_eps = vec![NaiZiRailEndpoint::default(); num_neighbors * num_rails];
        // SAFETY: RDMA/UMA handle is initialized and live for the duration of this FFI call on the pinned slab.
        let mesh = unsafe {
            naizi_rdma_mesh_open(
                rank as i32,
                world_size as i32,
                num_rails as i32,
                c_ptrs.as_ptr(),
                gids.as_ptr(),
                uma_host,
                aligned * 4,
                aligned * 2,
                aligned * 3,
                local_eps.as_mut_ptr(),
            )
        };
        if mesh.is_null() {
            // SAFETY: RDMA/UMA handle is initialized and live for the duration of this FFI call on the pinned slab.
            unsafe { naizi_uma_free_mapped(uma_host) };
            bail!("naizi_rdma_mesh_open failed for rank={} world={}", rank, world_size);
        }

        let remote_eps = match rendezvous_ring_endpoints_tcp(rank, world_size, num_rails, master_addr, &local_eps) {
            Ok(eps) => eps,
            Err(e) => {
                unsafe {
                    naizi_rdma_mesh_close(mesh);
                    naizi_uma_free_mapped(uma_host);
                }
                return Err(e);
            }
        };
        // SAFETY: RDMA/UMA handle is initialized and live for the duration of this FFI call on the pinned slab.
        let rc = unsafe { naizi_rdma_mesh_connect(mesh, remote_eps.as_ptr()) };
        if rc != 0 {
            unsafe {
                naizi_rdma_mesh_close(mesh);
                naizi_uma_free_mapped(uma_host);
            }
            bail!("naizi_rdma_mesh_connect failed with code {}", rc);
        }
        let sync_addr = match add_port_offset(master_addr, 1) {
            Ok(a) => a,
            Err(e) => {
                unsafe {
                    naizi_rdma_mesh_close(mesh);
                    naizi_uma_free_mapped(uma_host);
                }
                return Err(e);
            }
        };
        if let Err(e) = rendezvous_ring_endpoints_tcp(rank, world_size, num_rails, &sync_addr, &local_eps) {
            unsafe {
                naizi_rdma_mesh_close(mesh);
                naizi_uma_free_mapped(uma_host);
            }
            return Err(e);
        }

        Ok(Self {
            rank,
            world_size,
            aligned_chunk: aligned,
            uma_host,
            mesh,
            io_lock: std::sync::Mutex::new(()),
            seq: AtomicU32::new(1),
            faulted: Arc::new(AtomicBool::new(false)),
            watchdog,
        })
    }

    pub fn allgather_bytes(&self, chunk_bytes: u32) -> Result<()> {
        if (chunk_bytes as usize) > self.aligned_chunk {
            bail!(
                "RingNFabric allgather {} B exceeds per-rank chunk capacity {} B",
                chunk_bytes,
                self.aligned_chunk
            );
        }
        let _guard = self.io_lock.lock().map_err(|_| anyhow::anyhow!("RingNFabric lock poisoned"))?;
        let base_seq = self.seq.fetch_add(self.world_size as u32, Ordering::Relaxed);
        // SAFETY: `self.mesh` is valid and `rx0_offset`/`rx1_offset` match the registered 4x slab layout.
        let rc = unsafe {
            naizi_rdma_mesh_allgather(
                self.mesh,
                0,
                self.aligned_chunk * 2,
                self.aligned_chunk * 3,
                chunk_bytes,
                base_seq,
            )
        };
        if rc != 0 {
            self.faulted.store(true, Ordering::Release);
            let kind = if rc == -7 {
                FatalFaultKind::RdmaExchangeTimeout
            } else {
                FatalFaultKind::RdmaPollError
            };
            if let Some(ref wd) = self.watchdog {
                wd.trip(kind, format!("RingNFabric allgather failed rc={} seq={}", rc, base_seq));
            }
            bail!("RingNFabric allgather failed rc={} seq={}", rc, base_seq);
        }
        Ok(())
    }

    pub fn ring_step(&self, local_tx_offset: usize, recv_slot: u32, bytes: u32, seq: u32) -> Result<()> {
        // SAFETY: RDMA/UMA handle is initialized and live for the duration of this FFI call on the pinned slab.
        let rc = unsafe { naizi_rdma_mesh_ring_step(self.mesh, local_tx_offset, recv_slot, bytes, seq) };
        if rc != 0 {
            self.faulted.store(true, Ordering::Release);
            let kind = if rc == -7 {
                FatalFaultKind::RdmaExchangeTimeout
            } else {
                FatalFaultKind::RdmaPollError
            };
            if let Some(ref wd) = self.watchdog {
                wd.trip(kind, format!("RingNFabric ring_step failed rc={} seq={}", rc, seq));
            }
            bail!("RingNFabric ring_step failed rc={} seq={}", rc, seq);
        }
        Ok(())
    }

    pub fn rank(&self) -> usize { self.rank }
    pub fn world_size(&self) -> usize { self.world_size }
    pub fn is_faulted(&self) -> bool { self.faulted.load(Ordering::Acquire) }
}

impl CollectiveFabric for RingNFabric {
    fn rank(&self) -> usize { self.rank }
    fn world_size(&self) -> usize { self.world_size }
    fn is_faulted(&self) -> bool { self.faulted.load(Ordering::Acquire) }

    fn allreduce_bf16(
        &self,
        local_in_dev: *const c_void,
        out_dev: *mut c_void,
        num_elems: u32,
        stream: CudaStream,
    ) -> Result<()> {
        if num_elems == 0 {
            return Ok(());
        }
        let bytes = (num_elems as usize) * 2;
        if bytes > self.aligned_chunk * 2 {
            bail!(
                "RingNFabric allreduce {} B exceeds staging capacity {} B",
                bytes,
                self.aligned_chunk * 2
            );
        }
        let _guard = self.io_lock.lock().map_err(|_| anyhow::anyhow!("RingNFabric lock poisoned"))?;
        // SAFETY: Device buffers and pinned UMA host slab are valid for `bytes` on active CUDA stream.
        unsafe {
            cuda_check(
                cudaMemcpyAsync(self.uma_host, local_in_dev, bytes, CUDA_MEMCPY_DEVICE_TO_HOST, stream),
                "RingNFabric D2H",
            )?;
            cuda_check(cudaStreamSynchronize(stream), "RingNFabric sync D2H")?;
        }
        let base_seq = self.seq.fetch_add((self.world_size * 2) as u32, Ordering::Relaxed);
        // SAFETY: `self.mesh` is valid and `rx0`/`rx1` offsets lie within the registered 4x UMA slab.
        let rc = unsafe {
            naizi_rdma_mesh_allreduce_bf16(
                self.mesh,
                0,
                self.aligned_chunk * 2,
                self.aligned_chunk * 3,
                num_elems,
                base_seq,
            )
        };
        if rc != 0 {
            self.faulted.store(true, Ordering::Release);
            let kind = if rc == -7 {
                FatalFaultKind::RdmaExchangeTimeout
            } else {
                FatalFaultKind::RdmaPollError
            };
            if let Some(ref wd) = self.watchdog {
                wd.trip(kind, format!("RingNFabric allreduce_bf16 failed rc={} seq={}", rc, base_seq));
            }
            bail!("RingNFabric allreduce_bf16 failed rc={} seq={}", rc, base_seq);
        }
        // SAFETY: Pinned UMA host slab holds reduced BF16 result; copy back to device output buffer.
        unsafe {
            cuda_check(
                cudaMemcpyAsync(out_dev, self.uma_host, bytes, CUDA_MEMCPY_HOST_TO_DEVICE, stream),
                "RingNFabric H2D",
            )?;
        }
        Ok(())
    }
}

impl Drop for RingNFabric {
    fn drop(&mut self) {
        // SAFETY: RDMA/UMA handle is initialized and live for the duration of this FFI call on the pinned slab.
        unsafe {
            naizi_rdma_mesh_close(self.mesh);
            naizi_uma_free_mapped(self.uma_host);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_fabric_reports_tp1_identity() {
        let f = LocalFabric;
        assert_eq!(f.rank(), 0);
        assert_eq!(f.world_size(), 1);
        assert!(!f.is_faulted());
        assert!(f.allreduce_bf16(std::ptr::null(), std::ptr::null_mut(), 0, std::ptr::null_mut()).is_ok());
    }

    #[test]
    fn local_fabric_works_as_boxed_collective_trait_object() {
        let fab: Box<dyn CollectiveFabric> = Box::new(LocalFabric);
        assert_eq!(fab.rank(), 0);
        assert_eq!(fab.world_size(), 1);
        assert!(!fab.is_faulted());
    }

    #[test]
    fn ring_n_fabric_rejects_invalid_topology_before_touching_hardware() {
        let err = RingNFabric::init(0, 1, "127.0.0.1:1", &["roce0".into()], &[3], 4096, None);
        assert!(err.is_err());
        let err2 = RingNFabric::init(4, 4, "127.0.0.1:1", &["roce0".into()], &[3], 4096, None);
        assert!(err2.is_err());
        let err3 = RingNFabric::init(0, 4, "127.0.0.1:1", &[], &[], 4096, None);
        assert!(err3.is_err());
    }

    #[test]
    fn ring_n_fabric_implements_collective_fabric_trait() {
        fn assert_collective<T: CollectiveFabric>() {}
        assert_collective::<LocalFabric>();
        assert_collective::<RingNFabric>();
    }

    #[test]
    fn probe_rdma_devices_returns_non_negative_count() {
        assert!(probe_rdma_devices() >= 0);
    }
}
