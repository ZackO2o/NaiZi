//! NaiZi FFI — Clean, dead-code-free CUDA/IBV/io_uring bindings + RAII GPU memory wrappers.

use anyhow::{bail, Result};
use std::ffi::CStr;

use libc::{c_char, c_float, c_int, c_void, size_t};

pub type CudaStream = *mut c_void;
pub type CudaEvent = *mut c_void;
pub type CublasHandle = *mut c_void;
pub type CudaGraph = *mut c_void;
pub type CudaGraphExec = *mut c_void;

pub const CUDA_MEMCPY_HOST_TO_DEVICE: c_int = 1;
pub const CUDA_MEMCPY_DEVICE_TO_HOST: c_int = 2;
pub const CUDA_MEMCPY_DEVICE_TO_DEVICE: c_int = 3;
pub const CUDA_STREAM_CAPTURE_MODE_THREAD_LOCAL: c_int = 1;

#[repr(C, align(64))]
pub struct NaiZiRdmaCtrl {
    pub gpu_req_seq: std::sync::atomic::AtomicU32,
    pub gpu_req_elems: std::sync::atomic::AtomicU32,
    pub gpu_req_tx_off: std::sync::atomic::AtomicU64,
    pub _pad0: [u32; 12],
    pub rdma_done_seq: std::sync::atomic::AtomicU32,
    pub _pad1: [u32; 15],
    pub gpu_seq_counter: u32,
    pub gpu_cta_barrier: u32,
    pub _pad2: [u32; 14],
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct ValIdPair {
    pub val: f32,
    pub id: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct NaiZiRailEndpoint {
    pub qpn: u32,
    pub psn: u32,
    pub rkey: u32,
    pub lid: u16,
    pub _pad: u16,
    pub rx0_addr: u64,
    pub rx1_addr: u64,
    pub gid: [u8; 16],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VisionBlockWeightsC {
    pub norm1_bf16: *const c_void,
    pub wqkv_w_bf16: *const c_void,
    pub wqkv_b_bf16: *const c_void,
    pub wo_w_bf16: *const c_void,
    pub wo_b_bf16: *const c_void,
    pub norm2_bf16: *const c_void,
    pub mlp_w1_bf16: *const c_void,
    pub mlp_w2_bf16: *const c_void,
}

#[repr(C)]
pub struct VisionWeightsC {
    pub patch_w_bf16: *const c_void,
    pub patch_b_bf16: *const c_void,
    pub blocks: *const VisionBlockWeightsC,
    pub norm_bf16: *const c_void,
    pub aligner_w1_w_bf16: *const c_void,
    pub aligner_w1_b_bf16: *const c_void,
    pub aligner_w2_w_bf16: *const c_void,
    pub aligner_w2_b_bf16: *const c_void,
    pub n_layers: c_int,
    pub hidden_size: c_int,
    pub n_heads: c_int,
    pub inter_size: c_int,
    pub patch_size: c_int,
    pub downsample_ratio: c_int,
    pub out_dim: c_int,
    pub rope_theta: c_float,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DsparkSampleParams {
    pub seed: u64,
    pub base_pos: i32,
    pub inv_temp: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub q_scale: f32,
    pub emc_mode: i32,
}

impl DsparkSampleParams {
    #[inline]
    pub fn emc_enabled() -> bool {
        Self::emc_enabled_for(1) || Self::emc_enabled_for(2)
    }

    #[inline]
    pub fn emc_enabled_for(b: usize) -> bool {
        // NAIZI_EMC modes: 0 = off (default Coupled Gumbel-Max), 1 = b==1 ("b1"), 2 = b>=2 ("2"/"auto"), 3 = all ("1"/"all").
        static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        let mode = *MODE.get_or_init(|| {
            match std::env::var("NAIZI_EMC").ok().as_deref() {
                Some("0") => 0,
                Some("b1") => 1,
                Some("2") | Some("auto") => 2,
                Some("1") | Some("all") => 3,
                _ => 0,
            }
        });
        match mode {
            1 => b == 1,
            2 => b >= 2,
            3 => b >= 1,
            _ => false,
        }
    }

    #[inline]
    pub fn emc_q_scale() -> f32 {
        static QS: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
        *QS.get_or_init(|| {
            std::env::var("NAIZI_EMC_Q_SCALE")
                .ok()
                .and_then(|s| s.trim().parse::<f32>().ok())
                .unwrap_or(1.0f32)
                .clamp(0.25f32, 2.5f32)
        })
    }

    #[inline]
    pub fn greedy() -> Self {
        Self {
            seed: 0,
            base_pos: 0,
            inv_temp: 0.0,
            top_p: 1.0,
            top_k: 32,
            q_scale: 1.0,
            emc_mode: 0,
        }
    }

    #[inline]
    pub fn coupled_for(b: usize, seed: u64, base_pos: i32, temperature: f32, top_p: f32, top_k: usize) -> Self {
        if !temperature.is_finite() || temperature <= 0.01 {
            Self::greedy()
        } else {
            let emc = Self::emc_enabled_for(b);
            let safe_top_p = if top_p.is_finite() { top_p.clamp(0.01, 1.0) } else { 1.0 };
            Self {
                seed: seed.max(1),
                base_pos,
                inv_temp: 1.0 / temperature,
                top_p: safe_top_p,
                top_k: top_k.clamp(1, 32) as i32,
                q_scale: if emc { Self::emc_q_scale() } else { 1.0 },
                emc_mode: if emc { 1 } else { 0 },
            }
        }
    }

    #[inline]
    pub fn coupled(seed: u64, base_pos: i32, temperature: f32, top_p: f32, top_k: usize) -> Self {
        Self::coupled_for(1, seed, base_pos, temperature, top_p, top_k)
    }
}

pub const NAIZI_RING4_OP_LARGE_AR: u32 = 0x8000_0000;
pub const NAIZI_RING4_OP_RS_2HOP: u32 = 0x4000_0000;
pub const NAIZI_RING4_OP_RS_DBLBUF: u32 = 0x2000_0000;

pub enum NaiZiRdmaCtx {}
pub enum NaiZiRdmaMeshCtx {}
pub enum NaiZiRing4Ctx {}
pub enum NaiZiUringCtx {}

/// Check a CUDA runtime / kernel return code, translating it via `cudaGetErrorString` on Linux.
#[inline]
pub fn cuda_check(code: c_int, op: &str) -> Result<()> {
    if code == 0 {
        Ok(())
    } else {
        // SAFETY: All device pointers, stream handles, and dimensions are validated for the active CUDA context.
        let msg = unsafe {
            let ptr = cudaGetErrorString(code);
            if ptr.is_null() {
                "unknown CUDA error".to_string()
            } else {
                CStr::from_ptr(ptr).to_string_lossy().into_owned()
            }
        };
        bail!("CUDA error {} ({}) in {}", code, msg, op)
    }
}

/// Allocate a typed device buffer via `cudaMalloc`.
pub fn cuda_alloc_typed<T>(count: usize) -> Result<*mut T> {
    let bytes = count
        .max(1)
        .checked_mul(std::mem::size_of::<T>())
        .ok_or_else(|| anyhow::anyhow!("cuda_alloc_typed byte size overflow"))?;
    let mut p: *mut c_void = std::ptr::null_mut();
    // SAFETY: All device pointers, stream handles, and dimensions are validated for the active CUDA context.
    cuda_check(unsafe { cudaMalloc(&mut p, bytes) }, "cudaMalloc")?;
    Ok(p as *mut T)
}

/// Allocate and zero-initialize a typed device buffer via `cudaMalloc` + `cudaMemset`.
pub fn cuda_alloc_zeroed<T>(count: usize) -> Result<*mut T> {
    let bytes = count
        .max(1)
        .checked_mul(std::mem::size_of::<T>())
        .ok_or_else(|| anyhow::anyhow!("cuda_alloc_zeroed byte size overflow"))?;
    let mut p: *mut c_void = std::ptr::null_mut();
    // SAFETY: All device pointers, stream handles, and dimensions are validated for the active CUDA context.
    cuda_check(unsafe { cudaMalloc(&mut p, bytes) }, "cudaMalloc zeroed")?;
    if let Err(e) = cuda_check(unsafe { cudaMemset(p, 0, bytes) }, "cudaMemset zeroed") {
        // SAFETY: `p` was freshly returned by `cudaMalloc` and is freed before propagating error.
        unsafe { let _ = cudaFree(p); }
        return Err(e);
    }
    Ok(p as *mut T)
}

/// Safe RAII wrapper for a single `cudaMalloc` allocation (auto-freed on drop, zero leaks).
pub struct GpuBuf<T> {
    ptr: *mut T,
    len: usize,
}

// SAFETY: Pointer and FFI invariants are upheld by the owning struct's lifecycle and bounds checks.
unsafe impl<T: Send> Send for GpuBuf<T> {}
unsafe impl<T: Sync> Sync for GpuBuf<T> {}

impl<T> GpuBuf<T> {
    pub fn alloc(len: usize) -> Result<Self> {
        Ok(Self { ptr: cuda_alloc_typed::<T>(len)?, len })
    }

    pub fn alloc_zeroed(len: usize) -> Result<Self> {
        Ok(Self { ptr: cuda_alloc_zeroed::<T>(len)?, len })
    }

    #[inline]
    pub fn as_ptr(&self) -> *const T { self.ptr }

    #[inline]
    pub fn as_mut_ptr(&self) -> *mut T { self.ptr }

    #[inline]
    pub fn len(&self) -> usize { self.len }

    #[inline]
    pub fn is_empty(&self) -> bool { self.len == 0 }
}

impl<T> Drop for GpuBuf<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: All device pointers, stream handles, and dimensions are validated for the active CUDA context.
            unsafe { let _ = cudaFree(self.ptr as *mut c_void); }
            self.ptr = std::ptr::null_mut();
        }
    }
}

#[cfg(all(target_os = "linux", not(naizi_stub_ffi)))]
extern "C" {
    pub fn cudaSetDevice(device: c_int) -> c_int;
    pub fn cudaMalloc(dev_ptr: *mut *mut c_void, size: size_t) -> c_int;
    pub fn cudaFree(dev_ptr: *mut c_void) -> c_int;
    pub fn cudaMemset(dev_ptr: *mut c_void, value: c_int, count: size_t) -> c_int;
    pub fn cudaMemsetAsync(dev_ptr: *mut c_void, value: c_int, count: size_t, stream: CudaStream) -> c_int;
    pub fn cudaMemcpy(dst: *mut c_void, src: *const c_void, count: size_t, kind: c_int) -> c_int;
    pub fn cudaMemcpyAsync(dst: *mut c_void, src: *const c_void, count: size_t, kind: c_int, stream: CudaStream) -> c_int;
    pub fn cudaHostRegister(ptr: *mut c_void, size: size_t, flags: u32) -> c_int;
    pub fn cudaHostUnregister(ptr: *mut c_void) -> c_int;
    pub fn cudaHostGetDevicePointer(p_device: *mut *mut c_void, p_host: *mut c_void, flags: u32) -> c_int;
    pub fn cudaMemGetInfo(free: *mut size_t, total: *mut size_t) -> c_int;
    pub fn cublasCreate_v2(handle: *mut CublasHandle) -> c_int;
    pub fn cublasDestroy_v2(handle: CublasHandle) -> c_int;
    pub fn cublasSetStream_v2(handle: CublasHandle, stream: CudaStream) -> c_int;
    pub fn cublasSetAtomicsMode(handle: CublasHandle, mode: c_int) -> c_int;
    pub fn cudaStreamCreate(stream: *mut CudaStream) -> c_int;
    pub fn cudaStreamCreateWithFlags(stream: *mut CudaStream, flags: u32) -> c_int;
    pub fn cudaStreamDestroy(stream: CudaStream) -> c_int;
    pub fn cudaStreamSynchronize(stream: CudaStream) -> c_int;
    pub fn cudaStreamWaitEvent(stream: CudaStream, event: CudaEvent, flags: u32) -> c_int;
    pub fn cudaEventCreate(event: *mut CudaEvent) -> c_int;
    pub fn cudaEventCreateWithFlags(event: *mut CudaEvent, flags: u32) -> c_int;
    pub fn cudaEventDestroy(event: CudaEvent) -> c_int;
    pub fn cudaEventRecord(event: CudaEvent, stream: CudaStream) -> c_int;
    pub fn cudaEventSynchronize(event: CudaEvent) -> c_int;
    pub fn cudaStreamBeginCapture(stream: CudaStream, mode: c_int) -> c_int;
    pub fn cudaStreamEndCapture(stream: CudaStream, graph: *mut CudaGraph) -> c_int;
    pub fn cudaGraphInstantiateWithFlags(
        graph_exec: *mut CudaGraphExec,
        graph: CudaGraph,
        flags: u64,
    ) -> c_int;
    pub fn cudaGraphLaunch(graph_exec: CudaGraphExec, stream: CudaStream) -> c_int;
    pub fn cudaGraphDestroy(graph: CudaGraph) -> c_int;
    pub fn cudaGraphExecDestroy(graph_exec: CudaGraphExec) -> c_int;
    pub fn cudaGetErrorString(error: c_int) -> *const c_char;
    pub fn naizi_uma_alloc_mapped(
        bytes: size_t,
        out_host_ptr: *mut *mut c_void,
        out_dev_ptr: *mut *mut c_void,
    ) -> c_int;
    pub fn naizi_uma_free_mapped(host_ptr: *mut c_void) -> c_int;
    pub fn naizi_rdma_allreduce_bf16(
        local_in_bf16: *const c_void,
        tx_buf0_dev: *mut c_void,
        tx_buf1_dev: *mut c_void,
        rx_buf0_dev: *const c_void,
        rx_buf1_dev: *const c_void,
        ctrl_dev: *mut NaiZiRdmaCtrl,
        out_bf16: *mut c_void,
        num_elems: u32,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_rdma_allreduce_mhc_post(
        local_in: *const c_void,
        input_is_f32: c_int,
        residual_h4_bf16: *const c_void,
        post_mix: *const c_float,
        comb_mix: *const c_float,
        tx_buf0_dev: *mut c_void,
        tx_buf1_dev: *mut c_void,
        rx_buf0_dev: *const c_void,
        rx_buf1_dev: *const c_void,
        ctrl_dev: *mut NaiZiRdmaCtrl,
        out_h4_bf16: *mut c_void,
        tmp_sub_bf16: *mut c_void,
        m: c_int, h: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_rdma_allreduce_mhc_post_and_next_pre(
        local_in: *const c_void,
        input_is_f32: c_int,
        residual_h4_bf16: *const c_void,
        post_mix: *const c_float,
        comb_mix: *const c_float,
        tx_buf0_dev: *mut c_void,
        tx_buf1_dev: *mut c_void,
        rx_buf0_dev: *const c_void,
        rx_buf1_dev: *const c_void,
        ctrl_dev: *mut NaiZiRdmaCtrl,
        out_h4_bf16: *mut c_void,
        next_hc_fn: *const c_float,
        next_hc_scale: *const c_float,
        next_hc_base: *const c_float,
        out_pre_next: *mut c_float,
        out_post_next: *mut c_float,
        out_comb_next: *mut c_float,
        in_pre_cur: *const c_float,
        next_norm_w_bf16: *const c_void,
        out_x_norm_bf16: *mut c_void,
        m: c_int, h: c_int,
        rms_eps: c_float, hc_eps: c_float, iters: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_rdma_allreduce_engram_gate_add(
        h4_bf16: *mut c_void,
        local_kv_25600_bf16: *const c_void,
        q_weight_bf16: *const c_void,
        k_weight_bf16: *const c_void,
        tx_buf0_dev: *mut c_void,
        tx_buf1_dev: *mut c_void,
        rx_buf0_dev: *const c_void,
        rx_buf1_dev: *const c_void,
        ctrl_dev: *mut NaiZiRdmaCtrl,
        m: c_int, h: c_int, eps: c_float,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_rdma_allgather_i32(
        local_in: *const i32,
        peer_out: *mut i32,
        tx_buf0_dev: *mut c_void,
        tx_buf1_dev: *mut c_void,
        rx_buf0_dev: *const c_void,
        rx_buf1_dev: *const c_void,
        ctrl_dev: *mut NaiZiRdmaCtrl,
        count_i32: u32,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_rdma_allgather_bf16(
        local_in_bf16: *const c_void,
        peer_out_bf16: *mut c_void,
        tx_buf0_dev: *mut c_void,
        tx_buf1_dev: *mut c_void,
        rx_buf0_dev: *const c_void,
        rx_buf1_dev: *const c_void,
        ctrl_dev: *mut NaiZiRdmaCtrl,
        num_elems: u32,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_rdma_prepack_hc_fn_bf16(
        hc_fn: *const c_float,
        h: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_rdma_prepack_markov_head_fp4(
        m_head_bf16: *const c_void,
        vocab_local: c_int,
        markov_rank: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_rdma_allgather_bf16_mxfp8(
        local_in_bf16: *const c_void,
        peer_out_bf16: *mut c_void,
        tx_buf0_dev: *mut c_void,
        tx_buf1_dev: *mut c_void,
        rx_buf0_dev: *const c_void,
        rx_buf1_dev: *const c_void,
        ctrl_dev: *mut NaiZiRdmaCtrl,
        rows: c_int, cols: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_rdma_allgather_mxfp8_plus_raw_begin(
        local_in_bf16: *const c_void,
        rows: c_int, cols: c_int,
        raw1_src: *const c_void, raw1_bytes: u32,
        raw2_src: *const c_void, raw2_bytes: u32,
        tx_buf0_dev: *mut c_void,
        tx_buf1_dev: *mut c_void,
        ctrl_dev: *mut NaiZiRdmaCtrl,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_rdma_allgather_mxfp8_plus_raw_finish(
        peer_out_bf16: *mut c_void,
        rows: c_int, cols: c_int,
        raw1_dst: *mut c_void, raw1_bytes: u32,
        raw2_dst: *mut c_void, raw2_bytes: u32,
        rx_buf0_dev: *const c_void,
        rx_buf1_dev: *const c_void,
        ctrl_dev: *mut NaiZiRdmaCtrl,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_rdma_allreduce_mhc_post_and_pre_norm_small(
        local_in: *const c_void,
        input_is_f32: c_int,
        residual_h4_bf16: *const c_void,
        post_mix: *const c_float,
        comb_mix: *const c_float,
        in_pre_cur: *const c_float,
        next_norm_w_bf16: *const c_void,
        tx_buf0_dev: *mut c_void,
        tx_buf1_dev: *mut c_void,
        rx_buf0_dev: *const c_void,
        rx_buf1_dev: *const c_void,
        ctrl_dev: *mut NaiZiRdmaCtrl,
        out_h4_bf16: *mut c_void,
        out_x_norm_bf16: *mut c_void,
        m: c_int, h: c_int, rms_eps: c_float,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_rdma_reduce_scatter_mhc_post(
        send_local_in_bf16: *const c_void,
        my_local_in_bf16: *const c_void,
        residual_h4_bf16: *const c_void,
        post_mix: *const c_float,
        comb_mix: *const c_float,
        tx_buf0_dev: *mut c_void,
        tx_buf1_dev: *mut c_void,
        rx_buf0_dev: *const c_void,
        rx_buf1_dev: *const c_void,
        ctrl_dev: *mut NaiZiRdmaCtrl,
        out_h4_bf16: *mut c_void,
        m_half: c_int, h: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_rdma_reduce_scatter_mhc_post_and_next_pre(
        send_local_in_bf16: *const c_void,
        my_local_in_bf16: *const c_void,
        residual_h4_bf16: *const c_void,
        post_mix: *const c_float,
        comb_mix: *const c_float,
        tx_buf0_dev: *mut c_void,
        tx_buf1_dev: *mut c_void,
        rx_buf0_dev: *const c_void,
        rx_buf1_dev: *const c_void,
        ctrl_dev: *mut NaiZiRdmaCtrl,
        out_h4_bf16: *mut c_void,
        next_hc_fn: *const c_float,
        next_hc_scale: *const c_float,
        next_hc_base: *const c_float,
        out_pre_next: *mut c_float,
        out_post_next: *mut c_float,
        out_comb_next: *mut c_float,
        in_pre_cur: *const c_float,
        next_norm_w_bf16: *const c_void,
        out_x_norm_bf16: *mut c_void,
        m_half: c_int, h: c_int,
        rms_eps: c_float, hc_eps: c_float, iters: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_rdma_kick_zerocopy(
        ctrl_dev: *mut NaiZiRdmaCtrl,
        tx_off_bytes: u64,
        num_elems: u32,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_rdma_finish_reduce_scatter_mhc_post_zerocopy(
        send_tx_off_bytes: u64,
        first_slice_rows: c_int,
        my_local_in_bf16: *const c_void,
        residual_h4_bf16: *const c_void,
        post_mix: *const c_float,
        comb_mix: *const c_float,
        rx_buf0_dev: *const c_void,
        rx_buf1_dev: *const c_void,
        ctrl_dev: *mut NaiZiRdmaCtrl,
        out_h4_bf16: *mut c_void,
        m_half: c_int, h: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_rdma_finish_reduce_scatter_mhc_post_and_next_pre_zerocopy(
        send_tx_off_bytes: u64,
        first_slice_rows: c_int,
        my_local_in_bf16: *const c_void,
        residual_h4_bf16: *const c_void,
        post_mix: *const c_float,
        comb_mix: *const c_float,
        rx_buf0_dev: *const c_void,
        rx_buf1_dev: *const c_void,
        ctrl_dev: *mut NaiZiRdmaCtrl,
        out_h4_bf16: *mut c_void,
        next_hc_fn: *const c_float,
        next_hc_scale: *const c_float,
        next_hc_base: *const c_float,
        out_pre_next: *mut c_float,
        out_post_next: *mut c_float,
        out_comb_next: *mut c_float,
        in_pre_cur: *const c_float,
        next_norm_w_bf16: *const c_void,
        out_x_norm_bf16: *mut c_void,
        m_half: c_int, h: c_int,
        rms_eps: c_float, hc_eps: c_float, iters: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_rdma_argmax_2rank(
        local_pairs: *const c_void,
        tx_buf0_dev: *mut c_void,
        tx_buf1_dev: *mut c_void,
        rx_buf0_dev: *const c_void,
        rx_buf1_dev: *const c_void,
        ctrl_dev: *mut NaiZiRdmaCtrl,
        out_global_ids: *mut i32,
        m: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_dspark_confidence_head(
        draft_hidden_bf16: *const c_void,
        prev_toks: *const i32,
        draft_ids: *const i32,
        markov_embed_bf16: *const c_void,
        conf_proj_f32: *const f32,
        out_conf_f32: *mut f32,
        b: c_int, blk_stride: c_int, k: c_int, h: c_int, markov_rank: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_argmax_extract_ids_1rank(
        local_pairs: *const c_void,
        out_global_ids: *mut i32,
        m: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_dspark_markov_step_1rank(
        base_logits_local: *const c_float,
        prev_toks: *const i32,
        markov_embed_bf16: *const c_void,
        markov_head_bf16: *const c_void,
        part_buf: *mut c_void,
        draft_out_ids: *mut i32,
        b: c_int, blk_stride: c_int, k: c_int, step_j: c_int,
        vocab_local: c_int, vocab_start: c_int, markov_rank: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_rdma_dspark_markov_step_2rank(
        base_logits_local: *const c_float,
        prev_toks: *const i32,
        markov_embed_bf16: *const c_void,
        markov_head_bf16: *const c_void,
        part_buf: *mut c_void,
        tx_buf0_dev: *mut c_void,
        tx_buf1_dev: *mut c_void,
        rx_buf0_dev: *const c_void,
        rx_buf1_dev: *const c_void,
        ctrl_dev: *mut NaiZiRdmaCtrl,
        sample_params_dev: *const DsparkSampleParams,
        draft_out_ids: *mut i32,
        out_top32_dev: *mut c_void,
        b: c_int, blk_stride: c_int, k: c_int, step_j: c_int,
        vocab_local: c_int, vocab_start: c_int, markov_rank: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_rdma_dspark_markov_tree_2rank(
        base_logits_local: *const c_float,
        prev_toks: *const i32,
        markov_embed_bf16: *const c_void,
        markov_head_bf16: *const c_void,
        part_buf: *mut c_void,
        tx_buf0_dev: *mut c_void,
        tx_buf1_dev: *mut c_void,
        rx_buf0_dev: *const c_void,
        rx_buf1_dev: *const c_void,
        ctrl_dev: *mut NaiZiRdmaCtrl,
        sample_params_dev: *const DsparkSampleParams,
        draft_out_ids: *mut i32,
        out_conf_f32: *mut c_float,
        out_top32_dev: *mut c_void,
        vocab_local: c_int, vocab_start: c_int, markov_rank: c_int, max_steps: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_dspark_confidence_head_tree(
        draft_hidden_bf16: *const c_void,
        prev_toks: *const i32,
        draft_ids: *const i32,
        markov_embed_bf16: *const c_void,
        conf_proj_f32: *const c_float,
        out_conf_f32: *mut c_float,
        h: c_int, markov_rank: c_int, k_tree: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_l2_prefetch_3ptrs(
        p0: *const c_void,
        b0: size_t,
        p1: *const c_void,
        b1: size_t,
        p2: *const c_void,
        b2: size_t,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_fp8_block32_mxfp8_prewarm_decode(max_m: c_int, max_n: c_int, max_k: c_int) -> c_int;
    pub fn naizi_fp8_block32_mxfp8_prewarm_prefill_sp4(stream: CudaStream) -> c_int;
    pub fn naizi_fp8_block32_mxfp8_prewarm_prefill_tp2(stream: CudaStream) -> c_int;
    pub fn naizi_fp8_block32_mxfp8_precache_wsf(
        w_scale_blk32: *const u8,
        n: c_int,
        k: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_fp8_block32_mxfp8_linear_bf16(
        x_bf16: *const c_void,
        w_fp8: *const u8,
        w_scale_blk32: *const u8,
        y_bf16: *mut c_void,
        m: c_int, n: c_int, k: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_fp8_block32_mxfp8_dual_linear_prequant_bf16(
        a_q: *const u8, a_sf_swz: *const u8,
        w1_fp8: *const u8, s1_blk32: *const u8, y1_bf16: *mut c_void, n1: c_int,
        w2_fp8: *const u8, s2_blk32: *const u8, y2_bf16: *mut c_void, n2: c_int,
        m: c_int, k: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_fp8_block32_mxfp8_swiglu_w2_bf16(
        gate_bf16: *const c_void,
        up_bf16: *const c_void,
        w2_fp8: *const u8,
        s2_blk32: *const u8,
        y_bf16: *mut c_void,
        m: c_int, n: c_int, k: c_int, swiglu_limit: c_float,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_fp8_block32_mxfp8_swiglu_w2_bf16_keep_act(
        gate_bf16_inout: *mut c_void,
        up_bf16: *const c_void,
        w2_fp8: *const u8,
        s2_blk32: *const u8,
        y_bf16: *mut c_void,
        m: c_int, n: c_int, k: c_int, swiglu_limit: c_float,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_fp8_block32_mxfp8_wqb_rope_to_mxfp8(
        qr_bf16: *const c_void,
        w_fp8: *const u8,
        w_scale_blk32: *const u8,
        positions: *const i32,
        inv_freqs: *const c_float,
        out_q_mxfp8_packed: *mut c_void,
        m: c_int, n: c_int, k: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_fp8_block32_mxfp8_grouped_wo_a_to_wo_b_bf16(
        a_mxfp8_packed: *const c_void,
        woa_fp8: *const u8, woa_scale_blk32: *const u8,
        wob_fp8: *const u8, wob_scale_blk32: *const u8,
        y_bf16: *mut c_void,
        m: c_int, g: c_int, k_g: c_int, n_g: c_int, n_b: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_fp8_block32_mxfp8_grouped_wo_a_prequant_bf16(
        a_mxfp8_packed: *const c_void,
        w_fp8: *const u8,
        w_scale_blk32: *const u8,
        y_bf16: *mut c_void,
        m: c_int, g: c_int, k_g: c_int, n_g: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_combine_f32_bf16_to_bf16(
        routed_f32: *const c_float,
        shared_bf16: *const c_void,
        out_bf16: *mut c_void,
        num_elems: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_add_bf16_inplace(
        dst_bf16: *mut c_void,
        src_bf16: *const c_void,
        num_elems: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_init_luts_on_current_device() -> c_int;
    pub fn naizi_fp8_linear_bf16(
        cublas: CublasHandle,
        x_bf16: *const c_void,
        w_fp8: *const u8,
        w_scale: *const u8,
        y_bf16: *mut c_void,
        scratch_bf16: *mut c_void,
        m: c_int, n: c_int, k: c_int,
        out_f32: c_int, accum_f32: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_rmsnorm_bf16(
        x_bf16: *const c_void, w_bf16: *const c_void, y_bf16: *mut c_void,
        m: c_int, d: c_int, eps: c_float, stream: CudaStream,
    ) -> c_int;
    pub fn naizi_expand_embed_mhc4_bf16(
        emb_bf16: *const c_void, out_h4_bf16: *mut c_void, out_pre_mix: *mut c_float,
        m: c_int, h: c_int, stream: CudaStream,
    ) -> c_int;
    pub fn naizi_prepack_hc_fn_bf16(
        hc_fn_f32: *const c_float,
        h: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_prepack_router_pack12_bf16(
        gate_w_bf16: *const c_void,
        num_experts: c_int,
        h: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_mhc_sinkhorn20_bf16(
        cublas: CublasHandle,
        h4_bf16: *const c_void, hc_fn_f32: *const c_float, hc_scale_f32: *const c_float, hc_base_f32: *const c_float,
        scratch_mix_25: *mut c_float,
        out_pre: *mut c_float, out_post: *mut c_float, out_comb: *mut c_float,
        m: c_int, h: c_int, rms_eps: c_float, hc_eps: c_float, iters: c_int, stream: CudaStream,
    ) -> c_int;
    pub fn naizi_mhc_pre_collapse_rmsnorm_bf16(
        h4_bf16: *const c_void, pre_mix: *const c_float, norm_w_bf16: *const c_void, out_bf16: *mut c_void,
        m: c_int, h: c_int, eps: c_float, stream: CudaStream,
    ) -> c_int;
    pub fn naizi_mhc_sinkhorn20_pre_rmsnorm_bf16(
        cublas: CublasHandle,
        h4_bf16: *const c_void, hc_fn_f32: *const c_float, hc_scale_f32: *const c_float, hc_base_f32: *const c_float,
        scratch_mix_25: *mut c_float,
        out_pre_next: *mut c_float, out_post: *mut c_float, out_comb: *mut c_float,
        in_pre_cur: *const c_float, norm_w_bf16: *const c_void, out_x_norm_bf16: *mut c_void,
        m: c_int, h: c_int, rms_eps: c_float, hc_eps: c_float, iters: c_int, stream: CudaStream,
    ) -> c_int;
    pub fn naizi_mhc_post_combine_bf16(
        residual_h4: *const c_void, sub_out_bf16: *const c_void, post_mix: *const c_float, comb_mix: *const c_float,
        out_h4: *mut c_void, m: c_int, h: c_int, stream: CudaStream,
    ) -> c_int;
    pub fn naizi_apply_rope_yarn_bf16(
        x_bf16: *mut c_void, positions: *const i32, inv_freqs: *const c_float,
        m: c_int, num_heads: c_int, head_dim: c_int, rope_dim: c_int, inverse: c_int, stream: CudaStream,
    ) -> c_int;
    pub fn naizi_csa2_tree_init(num_layers: c_int) -> c_int;
    pub fn naizi_csa2_tree_set(
        active: c_int, slot_id: c_int, base_pos: c_int, k_a: c_int, k_b: c_int,
        mask_16: *const u32, b_idx_16: *const i32, stream: CudaStream,
    ) -> c_int;
    pub fn naizi_csa2_tree_b_commit_bf16(
        win_ring_bf16: *mut c_void,
        kv_page_table: *const i32,
        pool_ckv_q: *mut u8, pool_ckv_sf: *mut u8,
        pool_ik_q: *mut u8, pool_ik_sf: *mut u8,
        even_ring_ckv_bf16: *mut c_void, even_ring_cgate_bf16: *mut c_void,
        carry_ckv_bf16: *mut c_void, carry_cgate_bf16: *mut c_void,
        slot_id: c_int, base_pos: c_int, b_offset: c_int, k_b_acc: c_int, new_len: c_int,
        num_layers: c_int, max_slots: c_int, max_pages: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_kv_win_commit_bf16(
        kv_win_bf16: *const c_void, slot_ids: *const i32, positions: *const i32,
        win_ring_bf16: *mut c_void, m: c_int, layer_id: c_int, num_layers: c_int, stream: CudaStream,
    ) -> c_int;
    pub fn naizi_csa2_ik_norm_rope_fp4_commit_bf16(
        ik_bf16: *const c_void, k_norm_bf16: *const c_void,
        slot_ids: *const i32, emit_cpos: *const i32, inv_freqs: *const c_float,
        kv_page_table: *const i32, pool_ik_q: *mut u8, pool_ik_sf: *mut u8,
        m: c_int, kv_src_idx: c_int, max_comp_len: c_int, max_pages: c_int, ratio: c_int,
        rms_eps: c_float, stream: CudaStream,
    ) -> c_int;
    pub fn naizi_csa2_kv_rope_fp4_commit_bf16(
        latent_bf16: *const c_void,
        slot_ids: *const i32, emit_cpos: *const i32, inv_freqs: *const c_float,
        kv_page_table: *const i32, pool_ckv_q: *mut u8, pool_ckv_sf: *mut u8,
        m: c_int, kv_src_idx: c_int, max_comp_len: c_int, max_pages: c_int, ratio: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_kv_pack_paged_fp4(
        kv_page_table: *const i32,
        pool_ckv_q: *const u8, pool_ckv_sf: *const u8,
        pool_ik_q: *const u8, pool_ik_sf: *const u8,
        dst_staging_dev: *mut u8,
        slot_id: c_int, max_pages: c_int,
        cl0: c_int, cl1: c_int, cl2: c_int, cl3: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_kv_unpack_paged_fp4(
        kv_page_table: *const i32,
        pool_ckv_q: *mut u8, pool_ckv_sf: *mut u8,
        pool_ik_q: *mut u8, pool_ik_sf: *mut u8,
        src_staging_dev: *const u8,
        slot_id: c_int, max_pages: c_int,
        cl0: c_int, cl1: c_int, cl2: c_int, cl3: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_csa2_flash_attn_qrope_bf16(
        q_bf16: *const c_void, kv_win_cur: *const c_void, win_ring_bf16: *const c_void,
        kv_page_table: *const i32, pool_ckv_q: *const u8, pool_ckv_sf: *const u8,
        topk_idxs: *const i32, attn_sink: *const c_float,
        slot_ids: *const i32, positions: *const i32, inv_freqs: *const c_float,
        out_bf16: *mut c_void, m: c_int, h_local: c_int, layer_id: c_int, num_layers: c_int,
        kv_src_idx: c_int, max_comp_len: c_int, max_pages: c_int, ratio: c_int, index_topk: c_int, swa_window: c_int,
        swa_min_pos: c_int, fuse_q_rope: c_int, stream: CudaStream,
    ) -> c_int;
    pub fn naizi_csa2_flash_attn_sp4_mxfp8_woa(
        q_bf16: *const c_void, kv_win_cur: *const c_void, win_ring_bf16: *const c_void,
        kv_page_table: *const i32, pool_ckv_q: *const u8, pool_ckv_sf: *const u8,
        topk_idxs: *const i32, attn_sink: *const c_float,
        slot_ids: *const i32, positions: *const i32, inv_freqs: *const c_float,
        out_woa_mxfp8_packed: *mut c_void, m: c_int, layer_id: c_int, num_layers: c_int,
        kv_src_idx: c_int, max_comp_len: c_int, max_pages: c_int, ratio: c_int, index_topk: c_int, swa_window: c_int,
        swa_min_pos: c_int, fuse_q_rope: c_int, stream: CudaStream,
    ) -> c_int;
    pub fn naizi_bf16_linear(
        cublas: CublasHandle, x_bf16: *const c_void, w_bf16: *const c_void, y_out: *mut c_void,
        m: c_int, n: c_int, k: c_int, out_f32: c_int, stream: CudaStream,
    ) -> c_int;
    pub fn naizi_engram_gate_add_bf16(
        h4_bf16: *mut c_void, kv_25600_bf16: *const c_void, q_weight_bf16: *const c_void, k_weight_bf16: *const c_void,
        m: c_int, h: c_int, eps: c_float, stream: CudaStream,
    ) -> c_int;
    pub fn naizi_engram_gate_add_split_bf16(
        h4_bf16: *mut c_void, kv_lo_bf16: *const c_void, kv_hi_bf16: *const c_void,
        q_weight_bf16: *const c_void, k_weight_bf16: *const c_void,
        m: c_int, h: c_int, eps: c_float, stream: CudaStream,
    ) -> c_int;
    pub fn naizi_engram_gate_add_split4_bf16(
        h4_bf16: *mut c_void, kv_all_bf16: *const c_void,
        q_weight_bf16: *const c_void, k_weight_bf16: *const c_void,
        m: c_int, h: c_int, eps: c_float, stream: CudaStream,
    ) -> c_int;
    pub fn naizi_csa2_compress_pool_bf16(
        ckv_bf16: *const c_void, cgate_bf16: *const c_void, norm_w_bf16: *const c_void,
        slot_ids: *const i32, positions: *const i32,
        carry_ckv: *mut c_void, carry_cgate: *mut c_void,
        even_ring_ckv: *mut c_void, even_ring_cgate: *mut c_void,
        out_latent_bf16: *mut c_void, out_emit_cpos: *mut i32,
        m: c_int, kv_src_idx: c_int, ratio: c_int, eps: c_float, stream: CudaStream,
    ) -> c_int;
    pub fn naizi_csa2_iota_topk_i32(
        positions: *const i32,
        out_topk_kv: *mut i32,
        m: c_int, max_comp_len: c_int, ratio: c_int, topk: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_csa2_indexer_topk_qrope_bf16(
        iq_bf16: *const c_void, iw_bf16: *const c_void,
        kv_page_table: *const i32, pool_ik_q: *const u8, pool_ik_sf: *const u8,
        slot_ids: *const i32, positions: *const i32, inv_freqs: *const c_float,
        scratch_scores_f32: *mut c_float, out_topk_kv: *mut i32, cand_block_mask: *mut u8,
        m: c_int, kv_src_idx: c_int, max_comp_len: c_int, max_pages: c_int, score_stride: c_int, ratio: c_int, topk: c_int,
        is_cand_src: c_int, use_cand_mask: c_int, cand_topk_blocks: c_int, cand_block_size: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_csa2_indexer_topk_bf16(
        iq_bf16: *const c_void, iw_bf16: *const c_void,
        kv_page_table: *const i32, pool_ik_q: *const u8, pool_ik_sf: *const u8,
        slot_ids: *const i32, positions: *const i32,
        scratch_scores_f32: *mut c_float, out_topk_kv: *mut i32, cand_block_mask: *mut u8,
        m: c_int, kv_src_idx: c_int, max_comp_len: c_int, max_pages: c_int, score_stride: c_int, ratio: c_int, topk: c_int,
        is_cand_src: c_int, use_cand_mask: c_int, cand_topk_blocks: c_int, cand_block_size: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_argmax_rows_f32(
        logits_f32: *const c_float, part_buf: *mut c_void, out_pairs: *mut c_void,
        m: c_int, vocab_local: c_int, vocab_start: c_int, stream: CudaStream,
    ) -> c_int;
    pub fn naizi_top64_rows_f32(
        logits_f32: *const c_float, out_pairs: *mut c_void,
        m: c_int, vocab_local: c_int, vocab_start: c_int, stream: CudaStream,
    ) -> c_int;
    pub fn naizi_capture_mhc_mean_tap_bf16(
        h4_bf16: *const c_void, taps_out_bf16: *mut c_void,
        m: c_int, tap_idx: c_int, h: c_int, stream: CudaStream,
    ) -> c_int;
    pub fn naizi_dspark_kv_norm_rope_qdq_scatter_bf16(
        kv_bf16: *mut c_void, kv_norm_w: *const c_void, positions: *const i32, inv_freqs: *const c_float,
        slot_ids: *const i32, dspark_win_kv: *mut c_void,
        count: c_int, eps: c_float, stream: CudaStream,
    ) -> c_int;
    pub fn naizi_dspark_prealloc_bidir_tc(max_md: c_int, stream: CudaStream) -> c_int;
    pub fn naizi_dspark_bidir_flash_attn_bf16(
        q_bf16: *const c_void, dspark_win_kv: *const c_void,
        slot_ids: *const i32, win_start: *const i32, win_count: *const i32,
        chain1_kv_bf16: *const c_void,
        draft_kv_bf16: *const c_void, attn_sink: *const c_float,
        draft_positions: *const i32, inv_freqs: *const c_float,
        out_bf16: *mut c_void, b: c_int, blk: c_int, h_local: c_int, stream: CudaStream,
    ) -> c_int;
    pub fn naizi_spec_win_ring_snapshot_bf16(
        win_ring: *const c_void, snap_buf: *mut c_void,
        slot_id: c_int, base_pos: c_int, snap_cnt: c_int, num_layers: c_int, stream: CudaStream,
    ) -> c_int;
    pub fn naizi_spec_win_ring_restore_bf16(
        snap_buf: *const c_void, win_ring: *mut c_void,
        slot_id: c_int, base_pos: c_int, new_len: c_int, restore_cnt: c_int, num_layers: c_int, stream: CudaStream,
    ) -> c_int;
    pub fn naizi_spec_carry_restore_bf16(
        even_ring_ckv: *const c_void, even_ring_cgate: *const c_void,
        carry_ckv: *mut c_void, carry_cgate: *mut c_void,
        slot_id: c_int, max_slots: c_int, new_len: c_int, stream: CudaStream,
    ) -> c_int;
    pub fn naizi_gather_rows_bf16(
        src_bf16: *const c_void, row_ids: *const i32, dst_bf16: *mut c_void,
        count: c_int, row_elems: c_int, stream: CudaStream,
    ) -> c_int;
    pub fn naizi_compact_blk_rows_bf16(
        src_bf16: *const c_void, dst_bf16: *mut c_void,
        b: c_int, blk: c_int, k: c_int, row_elems: c_int, stream: CudaStream,
    ) -> c_int;
    pub fn naizi_rdma_open(
        num_rails: c_int,
        dev_names: *const *const c_char,
        gid_indices: *const c_int,
        uma_host_ptr: *mut c_void,
        uma_bytes: size_t,
        rx0_offset: size_t,
        rx1_offset: size_t,
        out_local_eps: *mut NaiZiRailEndpoint,
    ) -> *mut NaiZiRdmaCtx;
    pub fn naizi_rdma_connect(
        ctx: *mut NaiZiRdmaCtx,
        remote_eps: *const NaiZiRailEndpoint,
    ) -> c_int;
    pub fn naizi_rdma_exchange(
        ctx: *mut NaiZiRdmaCtx,
        local_tx_offset: size_t,
        slot: u32,
        bytes: u32,
        seq: u32,
    ) -> c_int;
    pub fn naizi_rdma_onesided_write(
        ctx: *mut NaiZiRdmaCtx,
        local_offset: size_t,
        remote_offset: size_t,
        bytes: size_t,
    ) -> c_int;
    pub fn naizi_rdma_onesided_read(
        ctx: *mut NaiZiRdmaCtx,
        local_offset: size_t,
        remote_offset: size_t,
        bytes: size_t,
    ) -> c_int;
    pub fn naizi_rdma_close(ctx: *mut NaiZiRdmaCtx);
    pub fn naizi_uring_open(queue_depth: u32) -> *mut NaiZiUringCtx;
    pub fn naizi_uring_pread_batch(
        ctx: *mut NaiZiUringCtx,
        fd: c_int,
        offsets: *const u64,
        lengths: *const u32,
        bufs: *const *mut c_void,
        count: u32,
    ) -> c_int;
    pub fn naizi_uring_pread_batch_multifd(
        ctx: *mut NaiZiUringCtx,
        fds: *const c_int,
        offsets: *const u64,
        lengths: *const u32,
        bufs: *const *mut c_void,
        count: u32,
    ) -> c_int;
    pub fn naizi_uring_close(ctx: *mut NaiZiUringCtx);
    pub fn naizi_vision_encode_image_bf16(
        cublas: CublasHandle,
        w: *const VisionWeightsC,
        patches_bf16_host: *const c_void,
        n_vit_h: c_int,
        n_vit_w: c_int,
        out_aligner_bf16_host: *mut c_void,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_moe_router_sqrtsoftplus_topk6_vl(
        cublas: CublasHandle,
        x_bf16: *const c_void,
        gate_w_bf16: *const c_void,
        gate_bias: *const c_float,
        gate_bias_vl: *const c_float,
        image_mask: *const u8,
        scratch_logits_f32: *mut c_float,
        out_ids: *mut i32,
        out_weights: *mut c_float,
        m: c_int,
        h: c_int,
        num_experts: c_int,
        topk: c_int,
        route_scale: c_float,
        allow_prune: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_rdma_mesh_open(
        rank: c_int,
        world_size: c_int,
        num_rails: c_int,
        dev_names: *const *const c_char,
        gid_indices: *const c_int,
        uma_host_ptr: *mut c_void,
        uma_bytes: size_t,
        rx0_offset: size_t,
        rx1_offset: size_t,
        out_neighbor_eps: *mut NaiZiRailEndpoint,
    ) -> *mut NaiZiRdmaMeshCtx;
    pub fn naizi_rdma_mesh_connect(
        mesh: *mut NaiZiRdmaMeshCtx,
        remote_neighbor_eps: *const NaiZiRailEndpoint,
    ) -> c_int;
    pub fn naizi_rdma_mesh_ring_step(
        mesh: *mut NaiZiRdmaMeshCtx,
        local_tx_offset: size_t,
        recv_slot: u32,
        bytes: u32,
        seq: u32,
    ) -> c_int;
    pub fn naizi_rdma_mesh_allreduce_bf16(
        mesh: *mut NaiZiRdmaMeshCtx,
        data_offset: size_t,
        rx0_offset: size_t,
        rx1_offset: size_t,
        num_elems: u32,
        base_seq: u32,
    ) -> c_int;
    pub fn naizi_rdma_mesh_allgather(
        mesh: *mut NaiZiRdmaMeshCtx,
        base_offset: size_t,
        rx0_offset: size_t,
        rx1_offset: size_t,
        chunk_bytes: u32,
        base_seq: u32,
    ) -> c_int;
    pub fn naizi_rdma_probe_devices() -> c_int;
    pub fn naizi_rdma_mesh_close(mesh: *mut NaiZiRdmaMeshCtx);

    // ---- 4-Node Switchless Dual-Rail 800GbE Bidirectional Ring Transport ----
    pub fn naizi_ring4_open(
        rank: c_int,
        num_rails: c_int,
        prev_devs: *const *const c_char,
        prev_gids: *const c_int,
        next_devs: *const *const c_char,
        next_gids: *const c_int,
        uma_host_ptr: *mut c_void,
        uma_bytes: size_t,
        rx_prev0_off: size_t,
        rx_prev1_off: size_t,
        rx_next0_off: size_t,
        rx_next1_off: size_t,
        rx_opp0_off: size_t,
        rx_opp1_off: size_t,
        out_prev_eps: *mut NaiZiRailEndpoint,
        out_next_eps: *mut NaiZiRailEndpoint,
    ) -> *mut NaiZiRing4Ctx;
    pub fn naizi_ring4_connect(
        ctx: *mut NaiZiRing4Ctx,
        remote_prev_eps: *const NaiZiRailEndpoint,
        remote_next_eps: *const NaiZiRailEndpoint,
    ) -> c_int;
    pub fn naizi_ring4_exchange_2hop(
        ctx: *mut NaiZiRing4Ctx,
        tx_offset: size_t,
        rx_prev_offset: size_t,
        slot: u32,
        bytes: u32,
        seq: u32,
    ) -> c_int;
    pub fn naizi_ring4_allreduce_large_bf16(
        ctx: *mut NaiZiRing4Ctx,
        data_offset: size_t,
        rx_prev_offset: size_t,
        rx_next_offset: size_t,
        num_elems: u32,
        base_seq: u32,
    ) -> c_int;
    pub fn naizi_ring4_reduce_scatter_2hop(
        ctx: *mut NaiZiRing4Ctx,
        rs_tx_prev_off: size_t,
        rs_tx_next_off: size_t,
        rs_tx_opp_off: size_t,
        slot: u32,
        slice_bytes: u32,
        seq: u32,
    ) -> c_int;
    pub fn naizi_ring4_close(ctx: *mut NaiZiRing4Ctx);

    // ---- 4-Node GPU-Driven Ring4 Collectives (Blackwell sm_121a) ----
    pub fn naizi_ring4_prepack_hc_fn_bf16(hc_fn: *const c_float, h: c_int, stream: CudaStream) -> c_int;
    pub fn naizi_ring4_prepack_markov_head_fp4(m_head_bf16: *const c_void, vocab_local: c_int, markov_rank: c_int, stream: CudaStream) -> c_int;
    pub fn naizi_ring4_allreduce_bf16(
        local_in_bf16: *const c_void,
        tx0: *mut c_void, tx1: *mut c_void,
        rx_p0: *const c_void, rx_p1: *const c_void,
        rx_n0: *const c_void, rx_n1: *const c_void,
        rx_o0: *const c_void, rx_o1: *const c_void,
        ctrl_dev: *mut NaiZiRdmaCtrl,
        out_bf16: *mut c_void,
        num_elems: u32,
        max_payload_elems: u32,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_ring4_allreduce_mhc_post_and_pre_norm_small(
        local_in: *const c_void,
        input_is_f32: c_int,
        residual_h4_bf16: *const c_void,
        post_mix: *const c_float,
        comb_mix: *const c_float,
        in_pre_cur: *const c_float,
        next_norm_w_bf16: *const c_void,
        tx0: *mut c_void, tx1: *mut c_void,
        rx_p0: *const c_void, rx_p1: *const c_void,
        rx_n0: *const c_void, rx_n1: *const c_void,
        rx_o0: *const c_void, rx_o1: *const c_void,
        ctrl_dev: *mut NaiZiRdmaCtrl,
        out_h4_bf16: *mut c_void,
        out_x_norm_bf16: *mut c_void,
        m: c_int, h: c_int, rms_eps: c_float,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_ring4_allreduce_mhc_post(
        local_in: *const c_void,
        input_is_f32: c_int,
        residual_h4_bf16: *const c_void,
        post_mix: *const c_float,
        comb_mix: *const c_float,
        tx0: *mut c_void, tx1: *mut c_void,
        rx_p0: *const c_void, rx_p1: *const c_void,
        rx_n0: *const c_void, rx_n1: *const c_void,
        rx_o0: *const c_void, rx_o1: *const c_void,
        ctrl_dev: *mut NaiZiRdmaCtrl,
        out_h4_bf16: *mut c_void,
        m: c_int, h: c_int,
        max_payload_elems: u32,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_ring4_allreduce_mhc_post_and_next_pre(
        local_in: *const c_void,
        input_is_f32: c_int,
        residual_h4_bf16: *const c_void,
        post_mix: *const c_float,
        comb_mix: *const c_float,
        tx0: *mut c_void, tx1: *mut c_void,
        rx_p0: *const c_void, rx_p1: *const c_void,
        rx_n0: *const c_void, rx_n1: *const c_void,
        rx_o0: *const c_void, rx_o1: *const c_void,
        ctrl_dev: *mut NaiZiRdmaCtrl,
        out_h4_bf16: *mut c_void,
        next_hc_fn: *const c_float,
        next_hc_scale: *const c_float,
        next_hc_base: *const c_float,
        out_pre_next: *mut c_float,
        out_post_next: *mut c_float,
        out_comb_next: *mut c_float,
        in_pre_cur: *const c_float,
        next_norm_w_bf16: *const c_void,
        out_x_norm_bf16: *mut c_void,
        m: c_int, h: c_int,
        rms_eps: c_float, hc_eps: c_float, iters: c_int,
        max_payload_elems: u32,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_ring4_allgather_bf16(
        local_in_bf16: *const c_void,
        out_all_bf16: *mut c_void,
        tx0: *mut c_void, tx1: *mut c_void,
        rx_p0: *const c_void, rx_p1: *const c_void,
        rx_n0: *const c_void, rx_n1: *const c_void,
        rx_o0: *const c_void, rx_o1: *const c_void,
        ctrl_dev: *mut NaiZiRdmaCtrl,
        rank: c_int,
        chunk_elems: u32,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_ring4_allgather_qkv_unpack_norm_rope_bf16(
        local_in_bf16: *const c_void,
        tx0: *mut c_void, tx1: *mut c_void,
        rx_p0: *const c_void, rx_p1: *const c_void,
        rx_n0: *const c_void, rx_n1: *const c_void,
        rx_o0: *const c_void, rx_o1: *const c_void,
        ctrl_dev: *mut NaiZiRdmaCtrl,
        q_norm_bf16: *const c_void, kv_norm_bf16: *const c_void,
        positions: *const i32, freqs32: *const c_float,
        qr_out_bf16: *mut c_void, kv_out_bf16: *mut c_void,
        rank: c_int, m: c_int, n_qa: c_int, eps: c_float,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_ring4_allgather_4buf_begin(
        in0: *const c_void, b0: u32,
        in1: *const c_void, b1: u32,
        in2: *const c_void, b2: u32,
        in3: *const c_void, b3: u32,
        tx0: *mut c_void, tx1: *mut c_void,
        ctrl_dev: *mut NaiZiRdmaCtrl,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_ring4_allgather_4buf_finish(
        in0: *const c_void, b0: u32, out0: *mut c_void,
        in1: *const c_void, b1: u32, out1: *mut c_void,
        in2: *const c_void, b2: u32, out2: *mut c_void,
        in3: *const c_void, b3: u32, out3: *mut c_void,
        rx_p0: *const c_void, rx_p1: *const c_void,
        rx_n0: *const c_void, rx_n1: *const c_void,
        rx_o0: *const c_void, rx_o1: *const c_void,
        ctrl_dev: *mut NaiZiRdmaCtrl,
        rank: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_ring4_allgather_4buf(
        in0: *const c_void, b0: u32, out0: *mut c_void,
        in1: *const c_void, b1: u32, out1: *mut c_void,
        in2: *const c_void, b2: u32, out2: *mut c_void,
        in3: *const c_void, b3: u32, out3: *mut c_void,
        tx0: *mut c_void, tx1: *mut c_void,
        rx_p0: *const c_void, rx_p1: *const c_void,
        rx_n0: *const c_void, rx_n1: *const c_void,
        rx_o0: *const c_void, rx_o1: *const c_void,
        ctrl_dev: *mut NaiZiRdmaCtrl,
        rank: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_ring4_local_mhc_post_and_next_pre_mxfp4_tx(
        local_in_bf16: *const c_void,
        residual_h4_bf16: *const c_void,
        post_mix: *const c_float,
        comb_mix: *const c_float,
        out_h4_bf16: *mut c_void,
        next_hc_fn: *const c_float,
        next_hc_scale: *const c_float,
        next_hc_base: *const c_float,
        out_pre_next: *mut c_float,
        out_post_next: *mut c_float,
        out_comb_next: *mut c_float,
        in_pre_cur: *const c_float,
        next_norm_w_bf16: *const c_void,
        out_x_norm_bf16: *mut c_void,
        out_x_q4: *mut u8,
        out_x_sf: *mut u8,
        ag_tx0: *mut c_void,
        ag_tx1: *mut c_void,
        ag_ctrl: *const NaiZiRdmaCtrl,
        out_x_fp8: *mut u8,
        out_x_fp8_sf: *mut u8,
        m: c_int,
        h: c_int,
        rms_eps: c_float,
        hc_eps: c_float,
        iters: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_ring4_rs_mxfp8_signal_only(
        ctrl_dev: *mut NaiZiRdmaCtrl,
        rows: c_int, h: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_ring4_rs_bf16_signal_only(
        ctrl_dev: *mut NaiZiRdmaCtrl,
        rows: c_int, h: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_ring4_rs_mxfp8_wait_only(
        ctrl_dev: *const NaiZiRdmaCtrl,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_ring4_rs_mxfp8_mhc_post_slice(
        my_local_bf16: *const c_void,
        shared_my_bf16: *const c_void,
        residual_h4_bf16: *const c_void,
        post_mix: *const c_float,
        comb_mix: *const c_float,
        rx_p0: *const c_void, rx_p1: *const c_void,
        rx_n0: *const c_void, rx_n1: *const c_void,
        rx_o0: *const c_void, rx_o1: *const c_void,
        ctrl_dev: *const NaiZiRdmaCtrl,
        out_h4_bf16: *mut c_void,
        next_hc_fn: *const c_float,
        next_hc_scale: *const c_float,
        next_hc_base: *const c_float,
        out_pre_next: *mut c_float,
        out_post_next: *mut c_float,
        out_comb_next: *mut c_float,
        in_pre_cur: *const c_float,
        next_norm_w_bf16: *const c_void,
        out_x_norm_bf16: *mut c_void,
        out_x_fp8: *mut u8,
        out_x_fp8_sf: *mut u8,
        fp8_row_off: c_int,
        skip_bf16_x: c_int,
        rows: c_int, h: c_int,
        rms_eps: c_float, hc_eps: c_float, iters: c_int,
        slot_xor: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_ring4_rs_bf16_mhc_post_slice(
        my_local_bf16: *const c_void,
        shared_my_bf16: *const c_void,
        residual_h4_bf16: *const c_void,
        post_mix: *const c_float,
        comb_mix: *const c_float,
        rx_p0: *const c_void, rx_p1: *const c_void,
        rx_n0: *const c_void, rx_n1: *const c_void,
        rx_o0: *const c_void, rx_o1: *const c_void,
        ctrl_dev: *const NaiZiRdmaCtrl,
        out_h4_bf16: *mut c_void,
        next_hc_fn: *const c_float,
        next_hc_scale: *const c_float,
        next_hc_base: *const c_float,
        out_pre_next: *mut c_float,
        out_post_next: *mut c_float,
        out_comb_next: *mut c_float,
        in_pre_cur: *const c_float,
        next_norm_w_bf16: *const c_void,
        out_x_norm_bf16: *mut c_void,
        out_x_fp8: *mut u8,
        out_x_fp8_sf: *mut u8,
        fp8_row_off: c_int,
        skip_bf16_x: c_int,
        rows: c_int, h: c_int,
        rms_eps: c_float, hc_eps: c_float, iters: c_int,
        slot_xor: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_ring4_reduce_scatter_mhc_post_and_next_pre(
        local_all_bf16: *const c_void,
        shared_my_bf16: *const c_void,
        residual_h4_bf16: *const c_void,
        post_mix: *const c_float,
        comb_mix: *const c_float,
        rs_tx_prev: *mut c_void, rs_tx_next: *mut c_void, rs_tx_opp: *mut c_void,
        rx_p0: *const c_void, rx_p1: *const c_void,
        rx_n0: *const c_void, rx_n1: *const c_void,
        rx_o0: *const c_void, rx_o1: *const c_void,
        ctrl_dev: *mut NaiZiRdmaCtrl,
        out_h4_bf16: *mut c_void,
        next_hc_fn: *const c_float,
        next_hc_scale: *const c_float,
        next_hc_base: *const c_float,
        out_pre_next: *mut c_float,
        out_post_next: *mut c_float,
        out_comb_next: *mut c_float,
        in_pre_cur: *const c_float,
        next_norm_w_bf16: *const c_void,
        out_x_norm_bf16: *mut c_void,
        rank: c_int,
        m_q: c_int, h: c_int,
        rms_eps: c_float, hc_eps: c_float, iters: c_int,
        max_payload_elems: u32,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_ring4_argmax_4rank(
        local_pairs: *const c_void,
        tx0: *mut c_void, tx1: *mut c_void,
        rx_p0: *const c_void, rx_p1: *const c_void,
        rx_n0: *const c_void, rx_n1: *const c_void,
        rx_o0: *const c_void, rx_o1: *const c_void,
        ctrl_dev: *mut NaiZiRdmaCtrl,
        out_global_ids: *mut i32,
        m: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_ring4_dspark_markov_step_4rank(
        base_logits_local: *const c_float,
        prev_toks: *const i32,
        markov_embed_bf16: *const c_void,
        markov_head_bf16: *const c_void,
        part_buf: *mut c_void,
        tx0: *mut c_void, tx1: *mut c_void,
        rx_p0: *const c_void, rx_p1: *const c_void,
        rx_n0: *const c_void, rx_n1: *const c_void,
        rx_o0: *const c_void, rx_o1: *const c_void,
        ctrl_dev: *mut NaiZiRdmaCtrl,
        sample_params_dev: *const DsparkSampleParams,
        draft_out_ids: *mut i32,
        out_top32_dev: *mut c_void,
        b: c_int, blk_stride: c_int, k: c_int, step_j: c_int,
        vocab_local: c_int, vocab_start: c_int, markov_rank: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_ring4_dspark_markov_tree_4rank(
        base_logits_local: *const c_float,
        prev_toks: *const i32,
        markov_embed_bf16: *const c_void,
        markov_head_bf16: *const c_void,
        part_buf: *mut c_void,
        tx0: *mut c_void, tx1: *mut c_void,
        rx_p0: *const c_void, rx_p1: *const c_void,
        rx_n0: *const c_void, rx_n1: *const c_void,
        rx_o0: *const c_void, rx_o1: *const c_void,
        ctrl_dev: *mut NaiZiRdmaCtrl,
        sample_params_dev: *const DsparkSampleParams,
        draft_out_ids: *mut i32,
        out_conf_f32: *mut c_float,
        out_top32_dev: *mut c_void,
        vocab_local: c_int, vocab_start: c_int, markov_rank: c_int, max_steps: c_int,
        stream: CudaStream,
    ) -> c_int;

    // ---- Native Official Lossless MXFP8 + MXFP4 + BF16-Head Blackwell sm_121a Kernels ----
    pub fn naizi_mxfp8_ensure_static_scratch() -> c_int;
    pub fn naizi_mxfp4_prepack_s2_u64(
        s2_ptrs: *const *const u8,
        exp_count: c_int,
        hidden: c_int,
        inter: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_mxfp4_prepack_s13_u32(
        s1_ptrs: *const *const u8,
        s3_ptrs: *const *const u8,
        exp_count: c_int,
        hidden: c_int,
        inter: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_add_f32_inplace(
        dst_f32: *mut c_float,
        src_f32: *const c_float,
        num_elems: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_set_l2_persist_window(
        stream: CudaStream,
        base_ptr: *mut c_void,
        num_bytes: size_t,
        hit_ratio: c_float,
    ) -> c_int;
    pub fn naizi_mxfp8_linear_bf16_ex(
        x_bf16: *const c_void,
        w_fp8: *const u8,
        w_scale_blk32: *const u8,
        y_out: *mut c_void,
        m: c_int, n: c_int, k: c_int,
        out_f32: c_int, accum_f32: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_mxfp8_fused_qkv_bf16(
        x_bf16: *const c_void,
        wqa_fp8: *const u8, wqa_sc: *const u8, n_qa: c_int,
        wkv_fp8: *const u8, wkv_sc: *const u8, n_kv: c_int,
        out_qa_bf16: *mut c_void, out_kv_bf16: *mut c_void,
        m: c_int, k: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_mxfp8_grouped_wo_a_bf16(
        x_bf16: *const c_void,
        w_fp8: *const u8,
        w_scale_blk32: *const u8,
        y_bf16: *mut c_void,
        m: c_int, g: c_int, k_g: c_int, n_g: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_mxfp8_shared_mlp_to_f32(
        x_bf16: *const c_void,
        w1_fp8: *const u8, s1_blk32: *const u8,
        w3_fp8: *const u8, s3_blk32: *const u8,
        w2_fp8: *const u8, s2_blk32: *const u8,
        y_f32_out: *mut c_float,
        gate_tmp_bf16: *mut c_void,
        up_tmp_bf16: *mut c_void,
        m: c_int, hidden: c_int, inter: c_int, swiglu_limit: c_float,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_mxfp8_shared_mlp_to_bf16(
        x_bf16: *const c_void,
        w1_fp8: *const u8, s1_blk32: *const u8,
        w3_fp8: *const u8, s3_blk32: *const u8,
        w2_fp8: *const u8, s2_blk32: *const u8,
        y_bf16_out: *mut c_void,
        gate_tmp_bf16: *mut c_void,
        up_tmp_bf16: *mut c_void,
        m: c_int, hidden: c_int, inter: c_int, swiglu_limit: c_float,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_mxfp8_quant_bf16_to_mxfp8_rowmajor(
        x_bf16: *const c_void,
        q8_out: *mut u8,
        sf_out: *mut u8,
        m: c_int, k: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_mxfp4_moe_prequant_mxfp8_to_bf16(
        x_q8: *const u8,
        x_sf: *const u8,
        topk_ids: *const i32,
        topk_weights: *const c_float,
        w1_ptrs: *const *const u8, s1_ptrs: *const *const u8,
        w3_ptrs: *const *const u8, s3_ptrs: *const *const u8,
        w2_ptrs: *const *const u8, s2_ptrs: *const *const u8,
        y_bf16_out: *mut c_void,
        moe_group_scratch: *mut c_void,
        m: c_int, topk: c_int, hidden: c_int, inter: c_int,
        exp_start: c_int, exp_count: c_int,
        swiglu_limit: c_float,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_mxfp4_moe_prequant_mxfp8_w2_stage_split4(
        my_x_q8: *const u8,
        my_x_sf: *const u8,
        rx_p0: *const c_void, rx_p1: *const c_void,
        rx_n0: *const c_void, rx_n1: *const c_void,
        rx_o0: *const c_void, rx_o1: *const c_void,
        ctrl_dev: *const c_void,
        my_rank: c_int, m_q: c_int, sf_off: size_t, slot_xor: c_int,
        topk_ids: *const i32,
        w1_ptrs: *const *const u8, s1_ptrs: *const *const u8,
        w3_ptrs: *const *const u8, s3_ptrs: *const *const u8,
        w2_ptrs: *const *const u8, s2_ptrs: *const *const u8,
        moe_group_scratch: *mut c_void,
        m: c_int, topk: c_int, hidden: c_int, inter: c_int,
        exp_start: c_int, exp_count: c_int,
        swiglu_limit: c_float,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_mxfp4_moe_prequant_mxfp8_w2_banded_2half_rs_split4(
        my_x_q8: *const u8,
        my_x_sf: *const u8,
        rx_p0: *const c_void, rx_p1: *const c_void,
        rx_n0: *const c_void, rx_n1: *const c_void,
        rx_o0: *const c_void, rx_o1: *const c_void,
        ag_ctrl_dev: *const c_void,
        my_rank: c_int, m_q: c_int, sf_off: size_t, slot_xor: c_int,
        topk_ids: *const i32,
        topk_weights: *const c_float,
        w1_ptrs: *const *const u8, s1_ptrs: *const *const u8,
        w3_ptrs: *const *const u8, s3_ptrs: *const *const u8,
        w2_ptrs: *const *const u8, s2_ptrs: *const *const u8,
        moe_group_scratch: *mut c_void,
        my_local_bf16: *mut c_void,
        rs_tx_prev: *mut c_void, rs_tx_next: *mut c_void, rs_tx_opp: *mut c_void,
        rs_ctrl_dev: *const c_void,
        tx_half_bytes: size_t,
        h0: c_int, h1: c_int,
        m: c_int, topk: c_int, hidden: c_int, inter: c_int,
        exp_start: c_int, exp_count: c_int,
        swiglu_limit: c_float,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_mxfp4_moe_prequant_mxfp8_w2_stage(
        x_q8: *const u8,
        x_sf: *const u8,
        topk_ids: *const i32,
        w1_ptrs: *const *const u8, s1_ptrs: *const *const u8,
        w3_ptrs: *const *const u8, s3_ptrs: *const *const u8,
        w2_ptrs: *const *const u8, s2_ptrs: *const *const u8,
        moe_group_scratch: *mut c_void,
        m: c_int, topk: c_int, hidden: c_int, inter: c_int,
        exp_start: c_int, exp_count: c_int,
        swiglu_limit: c_float,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_mxfp4_moe_gather_to_rs_mxfp8_slice(
        moe_group_scratch: *const c_void,
        topk_weights: *const c_float,
        my_local_bf16: *mut c_void,
        rs_tx_prev: *mut c_void, rs_tx_next: *mut c_void, rs_tx_opp: *mut c_void,
        ctrl_dev: *const c_void,
        tx_half_bytes: size_t,
        rank: c_int, m_q: c_int, row_off: c_int, rows: c_int,
        topk: c_int, hidden: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_mxfp4_moe_gather_to_rs_bf16_slice(
        moe_group_scratch: *const c_void,
        topk_weights: *const c_float,
        my_local_bf16: *mut c_void,
        rs_tx_prev: *mut c_void, rs_tx_next: *mut c_void, rs_tx_opp: *mut c_void,
        ctrl_dev: *const c_void,
        tx_half_bytes: size_t,
        rank: c_int, m_q: c_int, row_off: c_int, rows: c_int,
        topk: c_int, hidden: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_mxfp4_moe_ep_batched_forward(
        x_bf16: *const c_void,
        topk_ids: *const i32,
        topk_weights: *const c_float,
        w1_ptrs: *const *const u8, s1_ptrs: *const *const u8,
        w3_ptrs: *const *const u8, s3_ptrs: *const *const u8,
        w2_ptrs: *const *const u8, s2_ptrs: *const *const u8,
        y_accum_f32: *mut c_float,
        gate_tmp_bf16: *mut c_void,
        moe_group_scratch: *mut c_void,
        m: c_int, topk: c_int, hidden: c_int, inter: c_int,
        exp_start: c_int, exp_count: c_int,
        swiglu_limit: c_float,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_bf16_head_linear_f32(
        cublas: CublasHandle,
        x_bf16: *const c_void,
        w_bf16: *const c_void,
        y_f32: *mut c_float,
        m: c_int, n: c_int, k: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_mxfp4_prepack_dspark_head(
        w_bf16: *const c_void,
        n: c_int, k: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_mxfp4_prepack_dspark_dense(
        w_fp8: *const u8,
        s_fp8: *const u8,
        n: c_int, k: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_mxfp4_draft_linear_bf16(
        x_bf16: *const c_void,
        w_fp8: *const u8,
        s_fp8: *const u8,
        y_bf16: *mut c_void,
        m: c_int, n: c_int, k: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_e4m3_lossless_prepack(
        w_fp8: *const u8,
        n: c_int, k: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_mxfp6_dspark_head_linear_f32(
        cublas: CublasHandle,
        x_bf16: *const c_void,
        w_bf16: *const c_void,
        y_f32: *mut c_float,
        m: c_int,
        n: c_int,
        k: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_mxfp4_dspark_head_linear_f32(
        cublas: CublasHandle,
        x_bf16: *const c_void,
        w_bf16: *const c_void,
        y_f32: *mut c_float,
        m: c_int, n: c_int, k: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_cert_head_rescore_top64_bf16(
        x_bf16: *const c_void,
        w_bf16: *const c_void,
        top64_pairs_8b: *const c_void,
        stage_pairs_8b: *mut c_void,
        out_local_pairs_8b: *mut c_void,
        m: c_int, v_local: c_int, k: c_int, vocab_off: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_unpack_4rank_cols_bf16(
        src_4rank_bf16: *const c_void,
        dst_bf16: *mut c_void,
        m: c_int, n_q: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_lora_add_sm121(
        x_bf16: *const c_void,
        a_t_bf16: *const c_void,
        b_t_bf16: *const c_void,
        lora_rows: *const u8,
        part_f32: *mut c_float,
        out_buf: *mut c_void,
        m: c_int,
        k: c_int,
        r: c_int,
        n: c_int,
        out_is_f32: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_csa2_flash_attn_tp2_exl3_woa_mxfp8(
        q_bf16: *const c_void, kv_win_cur: *const c_void, win_ring_bf16: *const c_void,
        kv_page_table: *const i32, pool_ckv_q: *const u8, pool_ckv_sf: *const u8,
        topk_idxs: *const i32, attn_sink: *const c_float,
        slot_ids: *const i32, positions: *const i32, inv_freqs: *const c_float,
        wo_a_suh_ptrs: *const *const c_void,
        out_woa_mxfp8_packed: *mut c_void, m: c_int, layer_id: c_int, num_layers: c_int,
        kv_src_idx: c_int, max_comp_len: c_int, max_pages: c_int, ratio: c_int, index_topk: c_int,
        swa_window: c_int, swa_min_pos: c_int, fuse_q_rope: c_int, stream: CudaStream,
    ) -> c_int;
    pub fn naizi_qkv_half_unpack_norm_rope_bf16(
        qkv_lo_bf16: *const c_void, qkv_hi_bf16: *const c_void,
        q_norm_bf16: *const c_void, kv_norm_bf16: *const c_void,
        positions: *const i32, freqs32: *const c_float,
        qr_out_bf16: *mut c_void, kv_out_bf16: *mut c_void,
        m: c_int, n_qa: c_int, eps: c_float, stream: CudaStream,
    ) -> c_int;
    pub fn naizi_clamped_swiglu_bf16(
        gate_bf16: *const c_void,
        up_bf16: *const c_void,
        out_bf16: *mut c_void,
        num_elems: c_int,
        limit: c_float,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_exl3_reconstruct_f16(
        trellis: *const u16,
        out_f16: *mut c_void,
        k: c_int,
        n: c_int,
        rate_x2: c_int,
        codebook: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_exl3_head_int3_init(
        trellis: *const u16,
        svh_f16: *const c_void,
        n: c_int,
        k: c_int,
        rate_x2: c_int,
        codebook: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_exl3_head_int3_linear(
        x_bf16: *const c_void,
        trellis: *const u16,
        suh_f16: *const c_void,
        svh_f16: *const c_void,
        logits_f32_out: *mut c_float,
        a_had_scratch_f16: *mut c_void,
        m: c_int,
        n: c_int,
        k: c_int,
        rate_x2: c_int,
        codebook: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_exl3_head_cert2_linear(
        x_bf16: *const c_void,
        trellis: *const u16,
        suh_f16: *const c_void,
        svh_f16: *const c_void,
        logits_f32_out: *mut c_float,
        a_had_scratch_f16: *mut c_void,
        m: c_int,
        n: c_int,
        k: c_int,
        rate_x2: c_int,
        codebook: c_int,
        top_k_mode: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_exl3_rmsnorm_pre_hadamard_bf16_to_f16(
        x_bf16: *const c_void,
        norm_w_bf16: *const c_void,
        suh_f16: *const c_void,
        out_f16: *mut c_void,
        m: c_int,
        k: c_int,
        eps: c_float,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_exl3_linear_prehad_ex(
        a_had_f16: *const c_void,
        trellis: *const u16,
        svh_f16: *const c_void,
        y_out: *mut c_void,
        splitk_f32_scratch: *mut c_float,
        m: c_int,
        n: c_int,
        k: c_int,
        rate_x2: c_int,
        codebook: c_int,
        out_f32: c_int,
        accum_f32: c_int,
        scale: c_float,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_exl3_linear_bf16_ex(
        x_bf16: *const c_void,
        trellis: *const u16,
        suh_f16: *const c_void,
        svh_f16: *const c_void,
        y_out: *mut c_void,
        a_had_scratch_f16: *mut c_void,
        splitk_f32_scratch: *mut c_float,
        m: c_int,
        n: c_int,
        k: c_int,
        rate_x2: c_int,
        codebook: c_int,
        out_f32: c_int,
        accum_f32: c_int,
        scale: c_float,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_exl3_linear_bf16(
        x_bf16: *const c_void,
        trellis: *const u16,
        suh_f16: *const c_void,
        svh_f16: *const c_void,
        y_out: *mut c_void,
        a_had_scratch_f16: *mut c_void,
        m: c_int,
        n: c_int,
        k: c_int,
        rate_x2: c_int,
        codebook: c_int,
        out_f32: c_int,
        accum_f32: c_int,
        scale: c_float,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_exl3_fused_qkv_bf16(
        x_bf16: *const c_void,
        wqa_trellis: *const u16, wqa_suh: *const c_void, wqa_svh: *const c_void, n_qa: c_int, rate_qa: c_int,
        wkv_trellis: *const u16, wkv_suh: *const c_void, wkv_svh: *const c_void, n_kv: c_int, rate_kv: c_int,
        qr_out_bf16: *mut c_void,
        kv_out_bf16: *mut c_void,
        a_had_scratch_f16: *mut c_void,
        splitk_f32_scratch: *mut c_float,
        m: c_int, k: c_int, codebook: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_exl3_fused_qkv_half_bf16(
        x_bf16: *const c_void,
        wqa_trellis: *const u16, wqa_suh: *const c_void, wqa_svh: *const c_void, n_qa: c_int, rate_qa: c_int,
        wkv_trellis: *const u16, wkv_suh: *const c_void, wkv_svh: *const c_void, n_kv: c_int, rate_kv: c_int,
        packed_half_out_bf16: *mut c_void,
        a_had_scratch_f16: *mut c_void,
        splitk_f32_scratch: *mut c_float,
        m: c_int, k: c_int, codebook: c_int, half_id: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_exl3_moe_ep2_batched_forward_v2(
        x_bf16: *const c_void,
        topk_ids: *const i32,
        topk_weights: *const c_float,
        w1_t: *const *const u16, w1_suh: *const *const c_void, w1_svh: *const *const c_void,
        w3_t: *const *const u16, w3_suh: *const *const c_void, w3_svh: *const *const c_void,
        w2_t: *const *const u16, w2_suh: *const *const c_void, w2_svh: *const *const c_void,
        y_accum_f32: *mut c_float,
        gate_tmp_bf16: *mut c_void,
        up_tmp_bf16: *mut c_void,
        moe_group_scratch: *mut c_void,
        splitk_f32_scratch: *mut c_float,
        m: c_int, topk: c_int,
        hidden: c_int, inter: c_int,
        exp_start: c_int, exp_count: c_int,
        rate_x2: c_int, codebook: c_int,
        swiglu_limit: c_float,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_exl3_moe_ep2_batched_forward_v2_defer_det(
        x_bf16: *const c_void,
        topk_ids: *const i32,
        topk_weights: *const c_float,
        w1_t: *const *const u16, w1_suh: *const *const c_void, w1_svh: *const *const c_void,
        w3_t: *const *const u16, w3_suh: *const *const c_void, w3_svh: *const *const c_void,
        w2_t: *const *const u16, w2_suh: *const *const c_void, w2_svh: *const *const c_void,
        y_accum_f32: *mut c_float,
        gate_tmp_bf16: *mut c_void,
        up_tmp_bf16: *mut c_void,
        moe_group_scratch: *mut c_void,
        m: c_int, topk: c_int,
        hidden: c_int, inter: c_int,
        exp_start: c_int, exp_count: c_int,
        rate_x2: c_int, codebook: c_int,
        swiglu_limit: c_float,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_exl3_moe_w2_det_reduce(
        topk_ids: *const i32,
        y_accum_f32: *mut c_float,
        m: c_int, topk: c_int,
        hidden: c_int, exp_start: c_int, exp_count: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_exl3_moe_ep2_batched_forward(
        x_bf16: *const c_void,
        topk_ids: *const i32,
        topk_weights: *const c_float,
        w1_t: *const *const u16, w1_suh: *const *const c_void, w1_svh: *const *const c_void,
        w3_t: *const *const u16, w3_suh: *const *const c_void, w3_svh: *const *const c_void,
        w2_t: *const *const u16, w2_suh: *const *const c_void, w2_svh: *const *const c_void,
        y_accum_f32: *mut c_float,
        gate_tmp_bf16: *mut c_void,
        up_tmp_bf16: *mut c_void,
        m: c_int, topk: c_int,
        hidden: c_int, inter: c_int,
        exp_start: c_int, exp_count: c_int,
        rate_x2: c_int, codebook: c_int,
        swiglu_limit: c_float,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_exl3_shared_mlp_to_f32_ex(
        x_bf16: *const c_void,
        w1_trellis: *const u16, w1_suh: *const c_void, w1_svh: *const c_void,
        w3_trellis: *const u16, w3_suh: *const c_void, w3_svh: *const c_void,
        w2_trellis: *const u16, w2_suh: *const c_void, w2_svh: *const c_void,
        y_f32_out: *mut f32,
        gate_tmp_bf16: *mut c_void,
        up_tmp_bf16: *mut c_void,
        a_had_scratch_f16: *mut c_void,
        splitk_f32_scratch: *mut f32,
        m: i32, hidden: i32, inter: i32,
        rate_x2: i32, codebook: i32,
        swiglu_limit: f32,
        stream: CudaStream,
    ) -> i32;
    pub fn naizi_exl3_shared_mlp_to_bf16_ex(
        x_bf16: *const c_void,
        w1_trellis: *const u16, w1_suh: *const c_void, w1_svh: *const c_void,
        w3_trellis: *const u16, w3_suh: *const c_void, w3_svh: *const c_void,
        w2_trellis: *const u16, w2_suh: *const c_void, w2_svh: *const c_void,
        y_bf16_out: *mut c_void,
        gate_tmp_bf16: *mut c_void,
        up_tmp_bf16: *mut c_void,
        m: i32, hidden: i32, inter: i32,
        rate_x2: i32, codebook: i32,
        swiglu_limit: f32,
        stream: CudaStream,
    ) -> i32;
    pub fn naizi_exl3_moe_ep2_batched_forward_bf16(
        x_bf16: *const c_void,
        topk_ids: *const i32,
        topk_weights: *const c_float,
        w1_t: *const *const u16, w1_suh: *const *const c_void, w1_svh: *const *const c_void,
        w3_t: *const *const u16, w3_suh: *const *const c_void, w3_svh: *const *const c_void,
        w2_t: *const *const u16, w2_suh: *const *const c_void, w2_svh: *const *const c_void,
        y_inout_bf16: *mut c_void,
        gate_tmp_bf16: *mut c_void,
        up_tmp_bf16: *mut c_void,
        m: c_int, topk: c_int,
        hidden: c_int, inter: c_int,
        exp_start: c_int, exp_count: c_int,
        rate_x2: c_int, codebook: c_int,
        swiglu_limit: c_float,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_exl3_moe_ep2_batched_forward_bf16_defer_gather(
        x_bf16: *const c_void,
        topk_ids: *const i32,
        topk_weights: *const c_float,
        w1_t: *const *const u16, w1_suh: *const *const c_void, w1_svh: *const *const c_void,
        w3_t: *const *const u16, w3_suh: *const *const c_void, w3_svh: *const *const c_void,
        w2_t: *const *const u16, w2_suh: *const *const c_void, w2_svh: *const *const c_void,
        y_inout_bf16: *mut c_void,
        gate_tmp_bf16: *mut c_void,
        up_tmp_bf16: *mut c_void,
        m: c_int, topk: c_int,
        hidden: c_int, inter: c_int,
        exp_start: c_int, exp_count: c_int,
        rate_x2: c_int, codebook: c_int,
        swiglu_limit: c_float,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_exl3_blackwell_moe_gather_bf16_range(
        y_inout_bf16: *mut c_void,
        topk_weights: *const c_float,
        total_slots: c_int,
        row_start: c_int,
        row_count: c_int,
        topk: c_int,
        hidden: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_exl3_shared_mlp_to_f32(
        x_bf16: *const c_void,
        w1_trellis: *const u16, w1_suh: *const c_void, w1_svh: *const c_void,
        w3_trellis: *const u16, w3_suh: *const c_void, w3_svh: *const c_void,
        w2_trellis: *const u16, w2_suh: *const c_void, w2_svh: *const c_void,
        y_f32_out: *mut f32,
        gate_tmp_bf16: *mut c_void,
        up_tmp_bf16: *mut c_void,
        splitk_f32_scratch: *mut f32,
        m: i32, hidden: i32, inter: i32,
        rate_x2: i32, codebook: i32,
        swiglu_limit: f32,
        stream: CudaStream,
    ) -> i32;
    pub fn naizi_exl3_blackwell_prefill_mode() -> c_int;
    pub fn naizi_exl3_blackwell_prewarm_tp2(stream: CudaStream) -> c_int;
    pub fn naizi_exl3_blackwell_grouped_wo_a_prequant(
        woa_packed_nvf4: *const c_void,
        trellis_ptrs: *const *const u16,
        svh_ptrs: *const *const c_void,
        wo_mid_bf16: *mut c_void,
        m: c_int, g: c_int, k_slice: c_int, n_slice: c_int,
        rate_x2: c_int, codebook: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_exl3_blackwell_grouped_wo_a_prequant_mxfp8(
        woa_packed_mxfp8: *const c_void,
        trellis_ptrs: *const *const u16,
        svh_ptrs: *const *const c_void,
        wo_mid_bf16: *mut c_void,
        m: c_int, g: c_int, k_slice: c_int, n_slice: c_int,
        rate_x2: c_int, codebook: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_exl3_grouped_wo_a_to_wob_prehad_ex(
        attn_out_bf16: *const c_void,
        trellis_ptrs: *const *const u16,
        suh_ptrs: *const *const c_void,
        svh_ptrs: *const *const c_void,
        wob_suh_f16: *const c_void,
        wob_ahad_out_f16: *mut c_void,
        a_had_scratch_f16: *mut c_void,
        splitk_f32_scratch: *mut c_float,
        m: c_int, g: c_int, k_slice: c_int, n_slice: c_int,
        rate_x2: c_int, codebook: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_exl3_grouped_wo_a_bf16_ex(
        attn_out_bf16: *const c_void,
        trellis_ptrs: *const *const u16,
        suh_ptrs: *const *const c_void,
        svh_ptrs: *const *const c_void,
        wo_mid_bf16: *mut c_void,
        a_had_scratch_f16: *mut c_void,
        splitk_f32_scratch: *mut c_float,
        m: c_int, g: c_int, k_slice: c_int, n_slice: c_int,
        rate_x2: c_int, codebook: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn naizi_exl3_grouped_wo_a_bf16(
        attn_out_bf16: *const c_void,
        trellis_ptrs: *const *const u16,
        suh_ptrs: *const *const c_void,
        svh_ptrs: *const *const c_void,
        wo_mid_bf16: *mut c_void,
        m: c_int, g: c_int, k_slice: c_int, n_slice: c_int,
        rate_x2: c_int, codebook: c_int,
        stream: CudaStream,
    ) -> c_int;
}

#[cfg(any(not(target_os = "linux"), naizi_stub_ffi))]
#[allow(non_snake_case)]
mod non_linux_stubs {
    use super::*;
    pub unsafe fn cudaSetDevice(_device: c_int) -> c_int { -99 }
    pub unsafe fn cudaMalloc(_dev_ptr: *mut *mut c_void, _size: size_t) -> c_int { -99 }
    pub unsafe fn cudaFree(_dev_ptr: *mut c_void) -> c_int { -99 }
    pub unsafe fn cudaMemset(_dev_ptr: *mut c_void, _value: c_int, _count: size_t) -> c_int { -99 }
    pub unsafe fn cudaMemsetAsync(_dev_ptr: *mut c_void, _value: c_int, _count: size_t, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn cudaMemcpy(_dst: *mut c_void, _src: *const c_void, _count: size_t, _kind: c_int) -> c_int { -99 }
    pub unsafe fn cudaMemcpyAsync(_dst: *mut c_void, _src: *const c_void, _count: size_t, _kind: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn cudaHostRegister(_ptr: *mut c_void, _size: size_t, _flags: u32) -> c_int { -99 }
    pub unsafe fn cudaHostUnregister(_ptr: *mut c_void) -> c_int { -99 }
    pub unsafe fn cudaHostGetDevicePointer(_p_device: *mut *mut c_void, _p_host: *mut c_void, _flags: u32) -> c_int { -99 }
    pub unsafe fn cudaMemGetInfo(_free: *mut size_t, _total: *mut size_t) -> c_int { -99 }
    pub unsafe fn cublasCreate_v2(_handle: *mut CublasHandle) -> c_int { -99 }
    pub unsafe fn cublasDestroy_v2(_handle: CublasHandle) -> c_int { -99 }
    pub unsafe fn cublasSetStream_v2(_handle: CublasHandle, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn cublasSetAtomicsMode(_handle: CublasHandle, _mode: c_int) -> c_int { -99 }
    pub unsafe fn cudaStreamCreate(_stream: *mut CudaStream) -> c_int { -99 }
    pub unsafe fn cudaStreamCreateWithFlags(_stream: *mut CudaStream, _flags: u32) -> c_int { -99 }
    pub unsafe fn cudaStreamDestroy(_stream: CudaStream) -> c_int { -99 }
    pub unsafe fn cudaStreamSynchronize(_stream: CudaStream) -> c_int { -99 }
    pub unsafe fn cudaStreamWaitEvent(_stream: CudaStream, _event: CudaEvent, _flags: u32) -> c_int { -99 }
    pub unsafe fn cudaEventCreate(_event: *mut CudaEvent) -> c_int { -99 }
    pub unsafe fn cudaEventCreateWithFlags(_event: *mut CudaEvent, _flags: u32) -> c_int { -99 }
    pub unsafe fn cudaEventDestroy(_event: CudaEvent) -> c_int { -99 }
    pub unsafe fn cudaEventRecord(_event: CudaEvent, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn cudaEventSynchronize(_event: CudaEvent) -> c_int { -99 }
    pub unsafe fn cudaStreamBeginCapture(_stream: CudaStream, _mode: c_int) -> c_int { -99 }
    pub unsafe fn cudaStreamEndCapture(_stream: CudaStream, _graph: *mut CudaGraph) -> c_int { -99 }
    pub unsafe fn cudaGraphInstantiateWithFlags(_graph_exec: *mut CudaGraphExec, _graph: CudaGraph, _flags: u64) -> c_int { -99 }
    pub unsafe fn cudaGraphLaunch(_graph_exec: CudaGraphExec, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn cudaGraphDestroy(_graph: CudaGraph) -> c_int { -99 }
    pub unsafe fn cudaGraphExecDestroy(_graph_exec: CudaGraphExec) -> c_int { -99 }
    pub unsafe fn cudaGetErrorString(_error: c_int) -> *const c_char { std::ptr::null() }
    pub unsafe fn naizi_uma_alloc_mapped(_bytes: size_t, _out_host_ptr: *mut *mut c_void, _out_dev_ptr: *mut *mut c_void) -> c_int { -99 }
    pub unsafe fn naizi_uma_free_mapped(_host_ptr: *mut c_void) -> c_int { -99 }
    pub unsafe fn naizi_rdma_allreduce_bf16(_local_in_bf16: *const c_void, _tx_buf0_dev: *mut c_void, _tx_buf1_dev: *mut c_void, _rx_buf0_dev: *const c_void, _rx_buf1_dev: *const c_void, _ctrl_dev: *mut NaiZiRdmaCtrl, _out_bf16: *mut c_void, _num_elems: u32, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_rdma_allreduce_mhc_post(_local_in: *const c_void, _input_is_f32: c_int, _residual_h4_bf16: *const c_void, _post_mix: *const c_float, _comb_mix: *const c_float, _tx_buf0_dev: *mut c_void, _tx_buf1_dev: *mut c_void, _rx_buf0_dev: *const c_void, _rx_buf1_dev: *const c_void, _ctrl_dev: *mut NaiZiRdmaCtrl, _out_h4_bf16: *mut c_void, _tmp_sub_bf16: *mut c_void, _m: c_int, _h: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_rdma_allreduce_mhc_post_and_next_pre(_local_in: *const c_void, _input_is_f32: c_int, _residual_h4_bf16: *const c_void, _post_mix: *const c_float, _comb_mix: *const c_float, _tx_buf0_dev: *mut c_void, _tx_buf1_dev: *mut c_void, _rx_buf0_dev: *const c_void, _rx_buf1_dev: *const c_void, _ctrl_dev: *mut NaiZiRdmaCtrl, _out_h4_bf16: *mut c_void, _next_hc_fn: *const c_float, _next_hc_scale: *const c_float, _next_hc_base: *const c_float, _out_pre_next: *mut c_float, _out_post_next: *mut c_float, _out_comb_next: *mut c_float, _in_pre_cur: *const c_float, _next_norm_w_bf16: *const c_void, _out_x_norm_bf16: *mut c_void, _m: c_int, _h: c_int, _rms_eps: c_float, _hc_eps: c_float, _iters: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_rdma_allreduce_engram_gate_add(_h4_bf16: *mut c_void, _local_kv_25600_bf16: *const c_void, _q_weight_bf16: *const c_void, _k_weight_bf16: *const c_void, _tx_buf0_dev: *mut c_void, _tx_buf1_dev: *mut c_void, _rx_buf0_dev: *const c_void, _rx_buf1_dev: *const c_void, _ctrl_dev: *mut NaiZiRdmaCtrl, _m: c_int, _h: c_int, _eps: c_float, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_rdma_allgather_i32(_local_in: *const i32, _peer_out: *mut i32, _tx_buf0_dev: *mut c_void, _tx_buf1_dev: *mut c_void, _rx_buf0_dev: *const c_void, _rx_buf1_dev: *const c_void, _ctrl_dev: *mut NaiZiRdmaCtrl, _count_i32: u32, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_rdma_allgather_bf16(_local_in_bf16: *const c_void, _peer_out_bf16: *mut c_void, _tx_buf0_dev: *mut c_void, _tx_buf1_dev: *mut c_void, _rx_buf0_dev: *const c_void, _rx_buf1_dev: *const c_void, _ctrl_dev: *mut NaiZiRdmaCtrl, _num_elems: u32, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_rdma_prepack_hc_fn_bf16(_hc_fn: *const c_float, _h: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_rdma_prepack_markov_head_fp4(_m_head_bf16: *const c_void, _vocab_local: c_int, _markov_rank: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_rdma_allgather_bf16_mxfp8(_local_in_bf16: *const c_void, _peer_out_bf16: *mut c_void, _tx_buf0_dev: *mut c_void, _tx_buf1_dev: *mut c_void, _rx_buf0_dev: *const c_void, _rx_buf1_dev: *const c_void, _ctrl_dev: *mut NaiZiRdmaCtrl, _rows: c_int, _cols: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_rdma_allgather_mxfp8_plus_raw_begin(_local_in_bf16: *const c_void, _rows: c_int, _cols: c_int, _raw1_src: *const c_void, _raw1_bytes: u32, _raw2_src: *const c_void, _raw2_bytes: u32, _tx_buf0_dev: *mut c_void, _tx_buf1_dev: *mut c_void, _ctrl_dev: *mut NaiZiRdmaCtrl, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_rdma_allgather_mxfp8_plus_raw_finish(_peer_out_bf16: *mut c_void, _rows: c_int, _cols: c_int, _raw1_dst: *mut c_void, _raw1_bytes: u32, _raw2_dst: *mut c_void, _raw2_bytes: u32, _rx_buf0_dev: *const c_void, _rx_buf1_dev: *const c_void, _ctrl_dev: *mut NaiZiRdmaCtrl, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_rdma_allreduce_mhc_post_and_pre_norm_small(_local_in: *const c_void, _input_is_f32: c_int, _residual_h4_bf16: *const c_void, _post_mix: *const c_float, _comb_mix: *const c_float, _in_pre_cur: *const c_float, _next_norm_w_bf16: *const c_void, _tx_buf0_dev: *mut c_void, _tx_buf1_dev: *mut c_void, _rx_buf0_dev: *const c_void, _rx_buf1_dev: *const c_void, _ctrl_dev: *mut NaiZiRdmaCtrl, _out_h4_bf16: *mut c_void, _out_x_norm_bf16: *mut c_void, _m: c_int, _h: c_int, _rms_eps: c_float, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_rdma_reduce_scatter_mhc_post(_send_local_in_bf16: *const c_void, _my_local_in_bf16: *const c_void, _residual_h4_bf16: *const c_void, _post_mix: *const c_float, _comb_mix: *const c_float, _tx_buf0_dev: *mut c_void, _tx_buf1_dev: *mut c_void, _rx_buf0_dev: *const c_void, _rx_buf1_dev: *const c_void, _ctrl_dev: *mut NaiZiRdmaCtrl, _out_h4_bf16: *mut c_void, _m_half: c_int, _h: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_rdma_reduce_scatter_mhc_post_and_next_pre(_send_local_in_bf16: *const c_void, _my_local_in_bf16: *const c_void, _residual_h4_bf16: *const c_void, _post_mix: *const c_float, _comb_mix: *const c_float, _tx_buf0_dev: *mut c_void, _tx_buf1_dev: *mut c_void, _rx_buf0_dev: *const c_void, _rx_buf1_dev: *const c_void, _ctrl_dev: *mut NaiZiRdmaCtrl, _out_h4_bf16: *mut c_void, _next_hc_fn: *const c_float, _next_hc_scale: *const c_float, _next_hc_base: *const c_float, _out_pre_next: *mut c_float, _out_post_next: *mut c_float, _out_comb_next: *mut c_float, _in_pre_cur: *const c_float, _next_norm_w_bf16: *const c_void, _out_x_norm_bf16: *mut c_void, _m_half: c_int, _h: c_int, _rms_eps: c_float, _hc_eps: c_float, _iters: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_rdma_kick_zerocopy(_ctrl_dev: *mut NaiZiRdmaCtrl, _tx_off_bytes: u64, _num_elems: u32, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_rdma_finish_reduce_scatter_mhc_post_zerocopy(_send_tx_off_bytes: u64, _first_slice_rows: c_int, _my_local_in_bf16: *const c_void, _residual_h4_bf16: *const c_void, _post_mix: *const c_float, _comb_mix: *const c_float, _rx_buf0_dev: *const c_void, _rx_buf1_dev: *const c_void, _ctrl_dev: *mut NaiZiRdmaCtrl, _out_h4_bf16: *mut c_void, _m_half: c_int, _h: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_rdma_finish_reduce_scatter_mhc_post_and_next_pre_zerocopy(_send_tx_off_bytes: u64, _first_slice_rows: c_int, _my_local_in_bf16: *const c_void, _residual_h4_bf16: *const c_void, _post_mix: *const c_float, _comb_mix: *const c_float, _rx_buf0_dev: *const c_void, _rx_buf1_dev: *const c_void, _ctrl_dev: *mut NaiZiRdmaCtrl, _out_h4_bf16: *mut c_void, _next_hc_fn: *const c_float, _next_hc_scale: *const c_float, _next_hc_base: *const c_float, _out_pre_next: *mut c_float, _out_post_next: *mut c_float, _out_comb_next: *mut c_float, _in_pre_cur: *const c_float, _next_norm_w_bf16: *const c_void, _out_x_norm_bf16: *mut c_void, _m_half: c_int, _h: c_int, _rms_eps: c_float, _hc_eps: c_float, _iters: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_rdma_argmax_2rank(_local_pairs: *const c_void, _tx_buf0_dev: *mut c_void, _tx_buf1_dev: *mut c_void, _rx_buf0_dev: *const c_void, _rx_buf1_dev: *const c_void, _ctrl_dev: *mut NaiZiRdmaCtrl, _out_global_ids: *mut i32, _m: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_dspark_confidence_head(_draft_hidden_bf16: *const c_void, _prev_toks: *const i32, _draft_ids: *const i32, _markov_embed_bf16: *const c_void, _conf_proj_f32: *const f32, _out_conf_f32: *mut f32, _b: c_int, _blk_stride: c_int, _k: c_int, _h: c_int, _markov_rank: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_argmax_extract_ids_1rank(_local_pairs: *const c_void, _out_global_ids: *mut i32, _m: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_dspark_markov_step_1rank(_base_logits_local: *const c_float, _prev_toks: *const i32, _markov_embed_bf16: *const c_void, _markov_head_bf16: *const c_void, _part_buf: *mut c_void, _draft_out_ids: *mut i32, _b: c_int, _blk_stride: c_int, _k: c_int, _step_j: c_int, _vocab_local: c_int, _vocab_start: c_int, _markov_rank: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_rdma_dspark_markov_step_2rank(_base_logits_local: *const c_float, _prev_toks: *const i32, _markov_embed_bf16: *const c_void, _markov_head_bf16: *const c_void, _part_buf: *mut c_void, _tx_buf0_dev: *mut c_void, _tx_buf1_dev: *mut c_void, _rx_buf0_dev: *const c_void, _rx_buf1_dev: *const c_void, _ctrl_dev: *mut NaiZiRdmaCtrl, _sample_params_dev: *const DsparkSampleParams, _draft_out_ids: *mut i32, _out_top32_dev: *mut c_void, _b: c_int, _blk_stride: c_int, _k: c_int, _step_j: c_int, _vocab_local: c_int, _vocab_start: c_int, _markov_rank: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_rdma_dspark_markov_tree_2rank(_base_logits_local: *const c_float, _prev_toks: *const i32, _markov_embed_bf16: *const c_void, _markov_head_bf16: *const c_void, _part_buf: *mut c_void, _tx_buf0_dev: *mut c_void, _tx_buf1_dev: *mut c_void, _rx_buf0_dev: *const c_void, _rx_buf1_dev: *const c_void, _ctrl_dev: *mut NaiZiRdmaCtrl, _sample_params_dev: *const DsparkSampleParams, _draft_out_ids: *mut i32, _out_conf_f32: *mut c_float, _out_top32_dev: *mut c_void, _vocab_local: c_int, _vocab_start: c_int, _markov_rank: c_int, _max_steps: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_dspark_confidence_head_tree(_draft_hidden_bf16: *const c_void, _prev_toks: *const i32, _draft_ids: *const i32, _markov_embed_bf16: *const c_void, _conf_proj_f32: *const c_float, _out_conf_f32: *mut c_float, _h: c_int, _markov_rank: c_int, _k_tree: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_l2_prefetch_3ptrs(_p0: *const c_void, _b0: size_t, _p1: *const c_void, _b1: size_t, _p2: *const c_void, _b2: size_t, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_fp8_block32_mxfp8_prewarm_decode(_max_m: c_int, _max_n: c_int, _max_k: c_int) -> c_int { -99 }
pub unsafe fn naizi_fp8_block32_mxfp8_prewarm_prefill_sp4(_stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_fp8_block32_mxfp8_prewarm_prefill_tp2(_stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_fp8_block32_mxfp8_precache_wsf(_w_scale_blk32: *const u8, _n: c_int, _k: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_fp8_block32_mxfp8_linear_bf16(_x_bf16: *const c_void, _w_fp8: *const u8, _w_scale_blk32: *const u8, _y_bf16: *mut c_void, _m: c_int, _n: c_int, _k: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_fp8_block32_mxfp8_dual_linear_prequant_bf16(_a_q: *const u8, _a_sf_swz: *const u8, _w1_fp8: *const u8, _s1_blk32: *const u8, _y1_bf16: *mut c_void, _n1: c_int, _w2_fp8: *const u8, _s2_blk32: *const u8, _y2_bf16: *mut c_void, _n2: c_int, _m: c_int, _k: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_fp8_block32_mxfp8_swiglu_w2_bf16(_gate_bf16: *const c_void, _up_bf16: *const c_void, _w2_fp8: *const u8, _s2_blk32: *const u8, _y_bf16: *mut c_void, _m: c_int, _n: c_int, _k: c_int, _swiglu_limit: c_float, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_fp8_block32_mxfp8_swiglu_w2_bf16_keep_act(_gate_bf16_inout: *mut c_void, _up_bf16: *const c_void, _w2_fp8: *const u8, _s2_blk32: *const u8, _y_bf16: *mut c_void, _m: c_int, _n: c_int, _k: c_int, _swiglu_limit: c_float, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_fp8_block32_mxfp8_wqb_rope_to_mxfp8(_qr_bf16: *const c_void, _w_fp8: *const u8, _w_scale_blk32: *const u8, _positions: *const i32, _inv_freqs: *const c_float, _out_q_mxfp8_packed: *mut c_void, _m: c_int, _n: c_int, _k: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_fp8_block32_mxfp8_grouped_wo_a_to_wo_b_bf16(_a_mxfp8_packed: *const c_void, _woa_fp8: *const u8, _woa_scale_blk32: *const u8, _wob_fp8: *const u8, _wob_scale_blk32: *const u8, _y_bf16: *mut c_void, _m: c_int, _g: c_int, _k_g: c_int, _n_g: c_int, _n_b: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_fp8_block32_mxfp8_grouped_wo_a_prequant_bf16(_a_mxfp8_packed: *const c_void, _w_fp8: *const u8, _w_scale_blk32: *const u8, _y_bf16: *mut c_void, _m: c_int, _g: c_int, _k_g: c_int, _n_g: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_combine_f32_bf16_to_bf16(_routed_f32: *const c_float, _shared_bf16: *const c_void, _out_bf16: *mut c_void, _num_elems: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_add_bf16_inplace(_dst_bf16: *mut c_void, _src_bf16: *const c_void, _num_elems: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_init_luts_on_current_device() -> c_int { -99 }
    pub unsafe fn naizi_fp8_linear_bf16(_cublas: CublasHandle, _x_bf16: *const c_void, _w_fp8: *const u8, _w_scale: *const u8, _y_bf16: *mut c_void, _scratch_bf16: *mut c_void, _m: c_int, _n: c_int, _k: c_int, _out_f32: c_int, _accum_f32: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_rmsnorm_bf16(_x_bf16: *const c_void, _w_bf16: *const c_void, _y_bf16: *mut c_void, _m: c_int, _d: c_int, _eps: c_float, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_expand_embed_mhc4_bf16(_emb_bf16: *const c_void, _out_h4_bf16: *mut c_void, _out_pre_mix: *mut c_float, _m: c_int, _h: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_prepack_hc_fn_bf16(_hc_fn_f32: *const c_float, _h: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_prepack_router_pack12_bf16(_gate_w_bf16: *const c_void, _num_experts: c_int, _h: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_mhc_sinkhorn20_bf16(_cublas: CublasHandle, _h4_bf16: *const c_void, _hc_fn_f32: *const c_float, _hc_scale_f32: *const c_float, _hc_base_f32: *const c_float, _scratch_mix_25: *mut c_float, _out_pre: *mut c_float, _out_post: *mut c_float, _out_comb: *mut c_float, _m: c_int, _h: c_int, _rms_eps: c_float, _hc_eps: c_float, _iters: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_mhc_pre_collapse_rmsnorm_bf16(_h4_bf16: *const c_void, _pre_mix: *const c_float, _norm_w_bf16: *const c_void, _out_bf16: *mut c_void, _m: c_int, _h: c_int, _eps: c_float, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_mhc_sinkhorn20_pre_rmsnorm_bf16(_cublas: CublasHandle, _h4_bf16: *const c_void, _hc_fn_f32: *const c_float, _hc_scale_f32: *const c_float, _hc_base_f32: *const c_float, _scratch_mix_25: *mut c_float, _out_pre_next: *mut c_float, _out_post: *mut c_float, _out_comb: *mut c_float, _in_pre_cur: *const c_float, _norm_w_bf16: *const c_void, _out_x_norm_bf16: *mut c_void, _m: c_int, _h: c_int, _rms_eps: c_float, _hc_eps: c_float, _iters: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_mhc_post_combine_bf16(_residual_h4: *const c_void, _sub_out_bf16: *const c_void, _post_mix: *const c_float, _comb_mix: *const c_float, _out_h4: *mut c_void, _m: c_int, _h: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_apply_rope_yarn_bf16(_x_bf16: *mut c_void, _positions: *const i32, _inv_freqs: *const c_float, _m: c_int, _num_heads: c_int, _head_dim: c_int, _rope_dim: c_int, _inverse: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_csa2_tree_init(_num_layers: c_int) -> c_int { -99 }
    pub unsafe fn naizi_csa2_tree_set(_active: c_int, _slot_id: c_int, _base_pos: c_int, _k_a: c_int, _k_b: c_int, _mask_16: *const u32, _b_idx_16: *const i32, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_csa2_tree_b_commit_bf16(_win_ring_bf16: *mut c_void, _kv_page_table: *const i32, _pool_ckv_q: *mut u8, _pool_ckv_sf: *mut u8, _pool_ik_q: *mut u8, _pool_ik_sf: *mut u8, _even_ring_ckv_bf16: *mut c_void, _even_ring_cgate_bf16: *mut c_void, _carry_ckv_bf16: *mut c_void, _carry_cgate_bf16: *mut c_void, _slot_id: c_int, _base_pos: c_int, _b_offset: c_int, _k_b_acc: c_int, _new_len: c_int, _num_layers: c_int, _max_slots: c_int, _max_pages: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_kv_win_commit_bf16(_kv_win_bf16: *const c_void, _slot_ids: *const i32, _positions: *const i32, _win_ring_bf16: *mut c_void, _m: c_int, _layer_id: c_int, _num_layers: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_csa2_ik_norm_rope_fp4_commit_bf16(_ik_bf16: *const c_void, _k_norm_bf16: *const c_void, _slot_ids: *const i32, _emit_cpos: *const i32, _inv_freqs: *const c_float, _kv_page_table: *const i32, _pool_ik_q: *mut u8, _pool_ik_sf: *mut u8, _m: c_int, _kv_src_idx: c_int, _max_comp_len: c_int, _max_pages: c_int, _ratio: c_int, _rms_eps: c_float, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_csa2_kv_rope_fp4_commit_bf16(_latent_bf16: *const c_void, _slot_ids: *const i32, _emit_cpos: *const i32, _inv_freqs: *const c_float, _kv_page_table: *const i32, _pool_ckv_q: *mut u8, _pool_ckv_sf: *mut u8, _m: c_int, _kv_src_idx: c_int, _max_comp_len: c_int, _max_pages: c_int, _ratio: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_kv_pack_paged_fp4(_kv_page_table: *const i32, _pool_ckv_q: *const u8, _pool_ckv_sf: *const u8, _pool_ik_q: *const u8, _pool_ik_sf: *const u8, _dst_staging_dev: *mut u8, _slot_id: c_int, _max_pages: c_int, _cl0: c_int, _cl1: c_int, _cl2: c_int, _cl3: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_kv_unpack_paged_fp4(_kv_page_table: *const i32, _pool_ckv_q: *mut u8, _pool_ckv_sf: *mut u8, _pool_ik_q: *mut u8, _pool_ik_sf: *mut u8, _src_staging_dev: *const u8, _slot_id: c_int, _max_pages: c_int, _cl0: c_int, _cl1: c_int, _cl2: c_int, _cl3: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_csa2_flash_attn_qrope_bf16(_q_bf16: *const c_void, _kv_win_cur: *const c_void, _win_ring_bf16: *const c_void, _kv_page_table: *const i32, _pool_ckv_q: *const u8, _pool_ckv_sf: *const u8, _topk_idxs: *const i32, _attn_sink: *const c_float, _slot_ids: *const i32, _positions: *const i32, _inv_freqs: *const c_float, _out_bf16: *mut c_void, _m: c_int, _h_local: c_int, _layer_id: c_int, _num_layers: c_int, _kv_src_idx: c_int, _max_comp_len: c_int, _max_pages: c_int, _ratio: c_int, _index_topk: c_int, _swa_window: c_int, _swa_min_pos: c_int, _fuse_q_rope: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_csa2_flash_attn_sp4_mxfp8_woa(_q_bf16: *const c_void, _kv_win_cur: *const c_void, _win_ring_bf16: *const c_void, _kv_page_table: *const i32, _pool_ckv_q: *const u8, _pool_ckv_sf: *const u8, _topk_idxs: *const i32, _attn_sink: *const c_float, _slot_ids: *const i32, _positions: *const i32, _inv_freqs: *const c_float, _out_woa_mxfp8_packed: *mut c_void, _m: c_int, _layer_id: c_int, _num_layers: c_int, _kv_src_idx: c_int, _max_comp_len: c_int, _max_pages: c_int, _ratio: c_int, _index_topk: c_int, _swa_window: c_int, _swa_min_pos: c_int, _fuse_q_rope: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_bf16_linear(_cublas: CublasHandle, _x_bf16: *const c_void, _w_bf16: *const c_void, _y_out: *mut c_void, _m: c_int, _n: c_int, _k: c_int, _out_f32: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_engram_gate_add_bf16(_h4_bf16: *mut c_void, _kv_25600_bf16: *const c_void, _q_weight_bf16: *const c_void, _k_weight_bf16: *const c_void, _m: c_int, _h: c_int, _eps: c_float, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_engram_gate_add_split_bf16(_h4_bf16: *mut c_void, _kv_lo_bf16: *const c_void, _kv_hi_bf16: *const c_void, _q_weight_bf16: *const c_void, _k_weight_bf16: *const c_void, _m: c_int, _h: c_int, _eps: c_float, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_engram_gate_add_split4_bf16(_h4_bf16: *mut c_void, _kv_all_bf16: *const c_void, _q_weight_bf16: *const c_void, _k_weight_bf16: *const c_void, _m: c_int, _h: c_int, _eps: c_float, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_csa2_compress_pool_bf16(_ckv_bf16: *const c_void, _cgate_bf16: *const c_void, _norm_w_bf16: *const c_void, _slot_ids: *const i32, _positions: *const i32, _carry_ckv: *mut c_void, _carry_cgate: *mut c_void, _even_ring_ckv: *mut c_void, _even_ring_cgate: *mut c_void, _out_latent_bf16: *mut c_void, _out_emit_cpos: *mut i32, _m: c_int, _kv_src_idx: c_int, _ratio: c_int, _eps: c_float, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_csa2_iota_topk_i32(_positions: *const i32, _out_topk_kv: *mut i32, _m: c_int, _max_comp_len: c_int, _ratio: c_int, _topk: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_csa2_indexer_topk_qrope_bf16(_iq_bf16: *const c_void, _iw_bf16: *const c_void, _kv_page_table: *const i32, _pool_ik_q: *const u8, _pool_ik_sf: *const u8, _slot_ids: *const i32, _positions: *const i32, _inv_freqs: *const c_float, _scratch_scores_f32: *mut c_float, _out_topk_kv: *mut i32, _cand_block_mask: *mut u8, _m: c_int, _kv_src_idx: c_int, _max_comp_len: c_int, _max_pages: c_int, _score_stride: c_int, _ratio: c_int, _topk: c_int, _is_cand_src: c_int, _use_cand_mask: c_int, _cand_topk_blocks: c_int, _cand_block_size: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_csa2_indexer_topk_bf16(_iq_bf16: *const c_void, _iw_bf16: *const c_void, _kv_page_table: *const i32, _pool_ik_q: *const u8, _pool_ik_sf: *const u8, _slot_ids: *const i32, _positions: *const i32, _scratch_scores_f32: *mut c_float, _out_topk_kv: *mut i32, _cand_block_mask: *mut u8, _m: c_int, _kv_src_idx: c_int, _max_comp_len: c_int, _max_pages: c_int, _score_stride: c_int, _ratio: c_int, _topk: c_int, _is_cand_src: c_int, _use_cand_mask: c_int, _cand_topk_blocks: c_int, _cand_block_size: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_argmax_rows_f32(_logits_f32: *const c_float, _part_buf: *mut c_void, _out_pairs: *mut c_void, _m: c_int, _vocab_local: c_int, _vocab_start: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_top64_rows_f32(_logits_f32: *const c_float, _out_pairs: *mut c_void, _m: c_int, _vocab_local: c_int, _vocab_start: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_capture_mhc_mean_tap_bf16(_h4_bf16: *const c_void, _taps_out_bf16: *mut c_void, _m: c_int, _tap_idx: c_int, _h: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_dspark_kv_norm_rope_qdq_scatter_bf16(_kv_bf16: *mut c_void, _kv_norm_w: *const c_void, _positions: *const i32, _inv_freqs: *const c_float, _slot_ids: *const i32, _dspark_win_kv: *mut c_void, _count: c_int, _eps: c_float, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_dspark_prealloc_bidir_tc(_max_md: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_dspark_bidir_flash_attn_bf16(_q_bf16: *const c_void, _dspark_win_kv: *const c_void, _slot_ids: *const i32, _win_start: *const i32, _win_count: *const i32, _chain1_kv_bf16: *const c_void, _draft_kv_bf16: *const c_void, _attn_sink: *const c_float, _draft_positions: *const i32, _inv_freqs: *const c_float, _out_bf16: *mut c_void, _b: c_int, _blk: c_int, _h_local: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_spec_win_ring_snapshot_bf16(_win_ring: *const c_void, _snap_buf: *mut c_void, _slot_id: c_int, _base_pos: c_int, _snap_cnt: c_int, _num_layers: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_spec_win_ring_restore_bf16(_snap_buf: *const c_void, _win_ring: *mut c_void, _slot_id: c_int, _base_pos: c_int, _new_len: c_int, _restore_cnt: c_int, _num_layers: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_spec_carry_restore_bf16(_even_ring_ckv: *const c_void, _even_ring_cgate: *const c_void, _carry_ckv: *mut c_void, _carry_cgate: *mut c_void, _slot_id: c_int, _max_slots: c_int, _new_len: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_gather_rows_bf16(_src_bf16: *const c_void, _row_ids: *const i32, _dst_bf16: *mut c_void, _count: c_int, _row_elems: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_compact_blk_rows_bf16(_src_bf16: *const c_void, _dst_bf16: *mut c_void, _b: c_int, _blk: c_int, _k: c_int, _row_elems: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_rdma_open(_num_rails: c_int, _dev_names: *const *const c_char, _gid_indices: *const c_int, _uma_host_ptr: *mut c_void, _uma_bytes: size_t, _rx0_offset: size_t, _rx1_offset: size_t, _out_local_eps: *mut NaiZiRailEndpoint) -> *mut NaiZiRdmaCtx { std::ptr::null_mut() }
    pub unsafe fn naizi_rdma_connect(_ctx: *mut NaiZiRdmaCtx, _remote_eps: *const NaiZiRailEndpoint) -> c_int { -99 }
    pub unsafe fn naizi_rdma_exchange(_ctx: *mut NaiZiRdmaCtx, _local_tx_offset: size_t, _slot: u32, _bytes: u32, _seq: u32) -> c_int { -99 }
    pub unsafe fn naizi_rdma_onesided_write(_ctx: *mut NaiZiRdmaCtx, _local_offset: size_t, _remote_offset: size_t, _bytes: size_t) -> c_int { -99 }
    pub unsafe fn naizi_rdma_onesided_read(_ctx: *mut NaiZiRdmaCtx, _local_offset: size_t, _remote_offset: size_t, _bytes: size_t) -> c_int { -99 }
    pub unsafe fn naizi_rdma_close(_ctx: *mut NaiZiRdmaCtx) {}
    pub unsafe fn naizi_uring_open(_queue_depth: u32) -> *mut NaiZiUringCtx { std::ptr::null_mut() }
    pub unsafe fn naizi_uring_pread_batch(_ctx: *mut NaiZiUringCtx, _fd: c_int, _offsets: *const u64, _lengths: *const u32, _bufs: *const *mut c_void, _count: u32) -> c_int { -99 }
    pub unsafe fn naizi_uring_pread_batch_multifd(_ctx: *mut NaiZiUringCtx, _fds: *const c_int, _offsets: *const u64, _lengths: *const u32, _bufs: *const *mut c_void, _count: u32) -> c_int { -99 }
    pub unsafe fn naizi_uring_close(_ctx: *mut NaiZiUringCtx) {}
    pub unsafe fn naizi_vision_encode_image_bf16(_cublas: CublasHandle, _w: *const VisionWeightsC, _patches_bf16_host: *const c_void, _n_vit_h: c_int, _n_vit_w: c_int, _out_aligner_bf16_host: *mut c_void, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_moe_router_sqrtsoftplus_topk6_vl(_cublas: CublasHandle, _x_bf16: *const c_void, _gate_w_bf16: *const c_void, _gate_bias: *const c_float, _gate_bias_vl: *const c_float, _image_mask: *const u8, _scratch_logits_f32: *mut c_float, _out_ids: *mut i32, _out_weights: *mut c_float, _m: c_int, _h: c_int, _num_experts: c_int, _topk: c_int, _route_scale: c_float, _allow_prune: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_rdma_mesh_open(_rank: c_int, _world_size: c_int, _num_rails: c_int, _dev_names: *const *const c_char, _gid_indices: *const c_int, _uma_host_ptr: *mut c_void, _uma_bytes: size_t, _rx0_offset: size_t, _rx1_offset: size_t, _out_neighbor_eps: *mut NaiZiRailEndpoint) -> *mut NaiZiRdmaMeshCtx { std::ptr::null_mut() }
    pub unsafe fn naizi_rdma_mesh_connect(_mesh: *mut NaiZiRdmaMeshCtx, _remote_neighbor_eps: *const NaiZiRailEndpoint) -> c_int { -99 }
    pub unsafe fn naizi_rdma_mesh_ring_step(_mesh: *mut NaiZiRdmaMeshCtx, _local_tx_offset: size_t, _recv_slot: u32, _bytes: u32, _seq: u32) -> c_int { -99 }
    pub unsafe fn naizi_rdma_mesh_allreduce_bf16(_mesh: *mut NaiZiRdmaMeshCtx, _data_offset: size_t, _rx0_offset: size_t, _rx1_offset: size_t, _num_elems: u32, _base_seq: u32) -> c_int { -99 }
    pub unsafe fn naizi_rdma_mesh_allgather(_mesh: *mut NaiZiRdmaMeshCtx, _base_offset: size_t, _rx0_offset: size_t, _rx1_offset: size_t, _chunk_bytes: u32, _base_seq: u32) -> c_int { -99 }
    pub unsafe fn naizi_rdma_probe_devices() -> c_int { 0 }
    pub unsafe fn naizi_rdma_mesh_close(_mesh: *mut NaiZiRdmaMeshCtx) {}
    pub unsafe fn naizi_ring4_open(_rank: c_int, _num_rails: c_int, _prev_devs: *const *const c_char, _prev_gids: *const c_int, _next_devs: *const *const c_char, _next_gids: *const c_int, _uma_host_ptr: *mut c_void, _uma_bytes: size_t, _rx_prev0_off: size_t, _rx_prev1_off: size_t, _rx_next0_off: size_t, _rx_next1_off: size_t, _rx_opp0_off: size_t, _rx_opp1_off: size_t, _out_prev_eps: *mut NaiZiRailEndpoint, _out_next_eps: *mut NaiZiRailEndpoint) -> *mut NaiZiRing4Ctx { std::ptr::null_mut() }
    pub unsafe fn naizi_ring4_connect(_ctx: *mut NaiZiRing4Ctx, _remote_prev_eps: *const NaiZiRailEndpoint, _remote_next_eps: *const NaiZiRailEndpoint) -> c_int { -99 }
    pub unsafe fn naizi_ring4_exchange_2hop(_ctx: *mut NaiZiRing4Ctx, _tx_offset: size_t, _rx_prev_offset: size_t, _slot: u32, _bytes: u32, _seq: u32) -> c_int { -99 }
    pub unsafe fn naizi_ring4_allreduce_large_bf16(_ctx: *mut NaiZiRing4Ctx, _data_offset: size_t, _rx_prev_offset: size_t, _rx_next_offset: size_t, _num_elems: u32, _base_seq: u32) -> c_int { -99 }
    pub unsafe fn naizi_ring4_reduce_scatter_2hop(_ctx: *mut NaiZiRing4Ctx, _rs_tx_prev_off: size_t, _rs_tx_next_off: size_t, _rs_tx_opp_off: size_t, _slot: u32, _slice_bytes: u32, _seq: u32) -> c_int { -99 }
    pub unsafe fn naizi_ring4_close(_ctx: *mut NaiZiRing4Ctx) {}
    pub unsafe fn naizi_ring4_prepack_hc_fn_bf16(_hc_fn: *const c_float, _h: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_ring4_prepack_markov_head_fp4(_m_head_bf16: *const c_void, _vocab_local: c_int, _markov_rank: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_ring4_allreduce_bf16(_local_in_bf16: *const c_void, _tx0: *mut c_void, _tx1: *mut c_void, _rx_p0: *const c_void, _rx_p1: *const c_void, _rx_n0: *const c_void, _rx_n1: *const c_void, _rx_o0: *const c_void, _rx_o1: *const c_void, _ctrl_dev: *mut NaiZiRdmaCtrl, _out_bf16: *mut c_void, _num_elems: u32, _max_payload_elems: u32, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_ring4_allreduce_mhc_post_and_pre_norm_small(_local_in: *const c_void, _input_is_f32: c_int, _residual_h4_bf16: *const c_void, _post_mix: *const c_float, _comb_mix: *const c_float, _in_pre_cur: *const c_float, _next_norm_w_bf16: *const c_void, _tx0: *mut c_void, _tx1: *mut c_void, _rx_p0: *const c_void, _rx_p1: *const c_void, _rx_n0: *const c_void, _rx_n1: *const c_void, _rx_o0: *const c_void, _rx_o1: *const c_void, _ctrl_dev: *mut NaiZiRdmaCtrl, _out_h4_bf16: *mut c_void, _out_x_norm_bf16: *mut c_void, _m: c_int, _h: c_int, _rms_eps: c_float, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_ring4_allreduce_mhc_post(_local_in: *const c_void, _input_is_f32: c_int, _residual_h4_bf16: *const c_void, _post_mix: *const c_float, _comb_mix: *const c_float, _tx0: *mut c_void, _tx1: *mut c_void, _rx_p0: *const c_void, _rx_p1: *const c_void, _rx_n0: *const c_void, _rx_n1: *const c_void, _rx_o0: *const c_void, _rx_o1: *const c_void, _ctrl_dev: *mut NaiZiRdmaCtrl, _out_h4_bf16: *mut c_void, _m: c_int, _h: c_int, _max_payload_elems: u32, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_ring4_allreduce_mhc_post_and_next_pre(_local_in: *const c_void, _input_is_f32: c_int, _residual_h4_bf16: *const c_void, _post_mix: *const c_float, _comb_mix: *const c_float, _tx0: *mut c_void, _tx1: *mut c_void, _rx_p0: *const c_void, _rx_p1: *const c_void, _rx_n0: *const c_void, _rx_n1: *const c_void, _rx_o0: *const c_void, _rx_o1: *const c_void, _ctrl_dev: *mut NaiZiRdmaCtrl, _out_h4_bf16: *mut c_void, _next_hc_fn: *const c_float, _next_hc_scale: *const c_float, _next_hc_base: *const c_float, _out_pre_next: *mut c_float, _out_post_next: *mut c_float, _out_comb_next: *mut c_float, _in_pre_cur: *const c_float, _next_norm_w_bf16: *const c_void, _out_x_norm_bf16: *mut c_void, _m: c_int, _h: c_int, _rms_eps: c_float, _hc_eps: c_float, _iters: c_int, _max_payload_elems: u32, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_ring4_allgather_bf16(_local_in_bf16: *const c_void, _out_all_bf16: *mut c_void, _tx0: *mut c_void, _tx1: *mut c_void, _rx_p0: *const c_void, _rx_p1: *const c_void, _rx_n0: *const c_void, _rx_n1: *const c_void, _rx_o0: *const c_void, _rx_o1: *const c_void, _ctrl_dev: *mut NaiZiRdmaCtrl, _rank: c_int, _chunk_elems: u32, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_ring4_allgather_qkv_unpack_norm_rope_bf16(_local_in_bf16: *const c_void, _tx0: *mut c_void, _tx1: *mut c_void, _rx_p0: *const c_void, _rx_p1: *const c_void, _rx_n0: *const c_void, _rx_n1: *const c_void, _rx_o0: *const c_void, _rx_o1: *const c_void, _ctrl_dev: *mut NaiZiRdmaCtrl, _q_norm_bf16: *const c_void, _kv_norm_bf16: *const c_void, _positions: *const i32, _freqs32: *const c_float, _qr_out_bf16: *mut c_void, _kv_out_bf16: *mut c_void, _rank: c_int, _m: c_int, _n_qa: c_int, _eps: c_float, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_ring4_allgather_4buf_begin(_in0: *const c_void, _b0: u32, _in1: *const c_void, _b1: u32, _in2: *const c_void, _b2: u32, _in3: *const c_void, _b3: u32, _tx0: *mut c_void, _tx1: *mut c_void, _ctrl_dev: *mut NaiZiRdmaCtrl, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_ring4_allgather_4buf_finish(_in0: *const c_void, _b0: u32, _out0: *mut c_void, _in1: *const c_void, _b1: u32, _out1: *mut c_void, _in2: *const c_void, _b2: u32, _out2: *mut c_void, _in3: *const c_void, _b3: u32, _out3: *mut c_void, _rx_p0: *const c_void, _rx_p1: *const c_void, _rx_n0: *const c_void, _rx_n1: *const c_void, _rx_o0: *const c_void, _rx_o1: *const c_void, _ctrl_dev: *mut NaiZiRdmaCtrl, _rank: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_ring4_allgather_4buf(_in0: *const c_void, _b0: u32, _out0: *mut c_void, _in1: *const c_void, _b1: u32, _out1: *mut c_void, _in2: *const c_void, _b2: u32, _out2: *mut c_void, _in3: *const c_void, _b3: u32, _out3: *mut c_void, _tx0: *mut c_void, _tx1: *mut c_void, _rx_p0: *const c_void, _rx_p1: *const c_void, _rx_n0: *const c_void, _rx_n1: *const c_void, _rx_o0: *const c_void, _rx_o1: *const c_void, _ctrl_dev: *mut NaiZiRdmaCtrl, _rank: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_ring4_local_mhc_post_and_next_pre_mxfp4_tx(_local_in_bf16: *const c_void, _residual_h4_bf16: *const c_void, _post_mix: *const c_float, _comb_mix: *const c_float, _out_h4_bf16: *mut c_void, _next_hc_fn: *const c_float, _next_hc_scale: *const c_float, _next_hc_base: *const c_float, _out_pre_next: *mut c_float, _out_post_next: *mut c_float, _out_comb_next: *mut c_float, _in_pre_cur: *const c_float, _next_norm_w_bf16: *const c_void, _out_x_norm_bf16: *mut c_void, _out_x_q4: *mut u8, _out_x_sf: *mut u8, _ag_tx0: *mut c_void, _ag_tx1: *mut c_void, _ag_ctrl: *const NaiZiRdmaCtrl, _out_x_fp8: *mut u8, _out_x_fp8_sf: *mut u8, _m: c_int, _h: c_int, _rms_eps: c_float, _hc_eps: c_float, _iters: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_ring4_rs_mxfp8_signal_only(_ctrl_dev: *mut NaiZiRdmaCtrl, _rows: c_int, _h: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_ring4_rs_bf16_signal_only(_ctrl_dev: *mut NaiZiRdmaCtrl, _rows: c_int, _h: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_ring4_rs_mxfp8_wait_only(_ctrl_dev: *const NaiZiRdmaCtrl, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_ring4_rs_mxfp8_mhc_post_slice(_my_local_bf16: *const c_void, _shared_my_bf16: *const c_void, _residual_h4_bf16: *const c_void, _post_mix: *const c_float, _comb_mix: *const c_float, _rx_p0: *const c_void, _rx_p1: *const c_void, _rx_n0: *const c_void, _rx_n1: *const c_void, _rx_o0: *const c_void, _rx_o1: *const c_void, _ctrl_dev: *const NaiZiRdmaCtrl, _out_h4_bf16: *mut c_void, _next_hc_fn: *const c_float, _next_hc_scale: *const c_float, _next_hc_base: *const c_float, _out_pre_next: *mut c_float, _out_post_next: *mut c_float, _out_comb_next: *mut c_float, _in_pre_cur: *const c_float, _next_norm_w_bf16: *const c_void, _out_x_norm_bf16: *mut c_void, _out_x_fp8: *mut u8, _out_x_fp8_sf: *mut u8, _fp8_row_off: c_int, _skip_bf16_x: c_int, _rows: c_int, _h: c_int, _rms_eps: c_float, _hc_eps: c_float, _iters: c_int, _slot_xor: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_ring4_rs_bf16_mhc_post_slice(_my_local_bf16: *const c_void, _shared_my_bf16: *const c_void, _residual_h4_bf16: *const c_void, _post_mix: *const c_float, _comb_mix: *const c_float, _rx_p0: *const c_void, _rx_p1: *const c_void, _rx_n0: *const c_void, _rx_n1: *const c_void, _rx_o0: *const c_void, _rx_o1: *const c_void, _ctrl_dev: *const NaiZiRdmaCtrl, _out_h4_bf16: *mut c_void, _next_hc_fn: *const c_float, _next_hc_scale: *const c_float, _next_hc_base: *const c_float, _out_pre_next: *mut c_float, _out_post_next: *mut c_float, _out_comb_next: *mut c_float, _in_pre_cur: *const c_float, _next_norm_w_bf16: *const c_void, _out_x_norm_bf16: *mut c_void, _out_x_fp8: *mut u8, _out_x_fp8_sf: *mut u8, _fp8_row_off: c_int, _skip_bf16_x: c_int, _rows: c_int, _h: c_int, _rms_eps: c_float, _hc_eps: c_float, _iters: c_int, _slot_xor: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_ring4_reduce_scatter_mhc_post_and_next_pre(_local_all_bf16: *const c_void, _shared_my_bf16: *const c_void, _residual_h4_bf16: *const c_void, _post_mix: *const c_float, _comb_mix: *const c_float, _rs_tx_prev: *mut c_void, _rs_tx_next: *mut c_void, _rs_tx_opp: *mut c_void, _rx_p0: *const c_void, _rx_p1: *const c_void, _rx_n0: *const c_void, _rx_n1: *const c_void, _rx_o0: *const c_void, _rx_o1: *const c_void, _ctrl_dev: *mut NaiZiRdmaCtrl, _out_h4_bf16: *mut c_void, _next_hc_fn: *const c_float, _next_hc_scale: *const c_float, _next_hc_base: *const c_float, _out_pre_next: *mut c_float, _out_post_next: *mut c_float, _out_comb_next: *mut c_float, _in_pre_cur: *const c_float, _next_norm_w_bf16: *const c_void, _out_x_norm_bf16: *mut c_void, _rank: c_int, _m_q: c_int, _h: c_int, _rms_eps: c_float, _hc_eps: c_float, _iters: c_int, _max_payload_elems: u32, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_ring4_argmax_4rank(_local_pairs: *const c_void, _tx0: *mut c_void, _tx1: *mut c_void, _rx_p0: *const c_void, _rx_p1: *const c_void, _rx_n0: *const c_void, _rx_n1: *const c_void, _rx_o0: *const c_void, _rx_o1: *const c_void, _ctrl_dev: *mut NaiZiRdmaCtrl, _out_global_ids: *mut i32, _m: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_ring4_dspark_markov_step_4rank(_base_logits_local: *const c_float, _prev_toks: *const i32, _markov_embed_bf16: *const c_void, _markov_head_bf16: *const c_void, _part_buf: *mut c_void, _tx0: *mut c_void, _tx1: *mut c_void, _rx_p0: *const c_void, _rx_p1: *const c_void, _rx_n0: *const c_void, _rx_n1: *const c_void, _rx_o0: *const c_void, _rx_o1: *const c_void, _ctrl_dev: *mut NaiZiRdmaCtrl, _sample_params_dev: *const DsparkSampleParams, _draft_out_ids: *mut i32, _out_top32_dev: *mut c_void, _b: c_int, _blk_stride: c_int, _k: c_int, _step_j: c_int, _vocab_local: c_int, _vocab_start: c_int, _markov_rank: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_ring4_dspark_markov_tree_4rank(_base_logits_local: *const c_float, _prev_toks: *const i32, _markov_embed_bf16: *const c_void, _markov_head_bf16: *const c_void, _part_buf: *mut c_void, _tx0: *mut c_void, _tx1: *mut c_void, _rx_p0: *const c_void, _rx_p1: *const c_void, _rx_n0: *const c_void, _rx_n1: *const c_void, _rx_o0: *const c_void, _rx_o1: *const c_void, _ctrl_dev: *mut NaiZiRdmaCtrl, _sample_params_dev: *const DsparkSampleParams, _draft_out_ids: *mut i32, _out_conf_f32: *mut c_float, _out_top32_dev: *mut c_void, _vocab_local: c_int, _vocab_start: c_int, _markov_rank: c_int, _max_steps: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_mxfp8_ensure_static_scratch() -> c_int { 0 }
    pub unsafe fn naizi_mxfp4_prepack_s2_u64(_s2_ptrs: *const *const u8, _exp_count: c_int, _hidden: c_int, _inter: c_int, _stream: CudaStream) -> c_int { 0 }
    pub unsafe fn naizi_mxfp4_prepack_s13_u32(_s1_ptrs: *const *const u8, _s3_ptrs: *const *const u8, _exp_count: c_int, _hidden: c_int, _inter: c_int, _stream: CudaStream) -> c_int { 0 }
    pub unsafe fn naizi_add_f32_inplace(_dst_f32: *mut c_float, _src_f32: *const c_float, _num_elems: c_int, _stream: CudaStream) -> c_int { 0 }
    pub unsafe fn naizi_set_l2_persist_window(_stream: CudaStream, _base_ptr: *mut c_void, _num_bytes: size_t, _hit_ratio: c_float) -> c_int { 0 }
    pub unsafe fn naizi_mxfp8_linear_bf16_ex(_x_bf16: *const c_void, _w_fp8: *const u8, _w_scale_blk32: *const u8, _y_out: *mut c_void, _m: c_int, _n: c_int, _k: c_int, _out_f32: c_int, _accum_f32: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_mxfp8_fused_qkv_bf16(_x_bf16: *const c_void, _wqa_fp8: *const u8, _wqa_sc: *const u8, _n_qa: c_int, _wkv_fp8: *const u8, _wkv_sc: *const u8, _n_kv: c_int, _out_qa_bf16: *mut c_void, _out_kv_bf16: *mut c_void, _m: c_int, _k: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_mxfp8_grouped_wo_a_bf16(_x_bf16: *const c_void, _w_fp8: *const u8, _w_scale_blk32: *const u8, _y_bf16: *mut c_void, _m: c_int, _g: c_int, _k_g: c_int, _n_g: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_mxfp8_shared_mlp_to_f32(_x_bf16: *const c_void, _w1_fp8: *const u8, _s1_blk32: *const u8, _w3_fp8: *const u8, _s3_blk32: *const u8, _w2_fp8: *const u8, _s2_blk32: *const u8, _y_f32_out: *mut c_float, _gate_tmp_bf16: *mut c_void, _up_tmp_bf16: *mut c_void, _m: c_int, _hidden: c_int, _inter: c_int, _swiglu_limit: c_float, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_mxfp8_shared_mlp_to_bf16(_x_bf16: *const c_void, _w1_fp8: *const u8, _s1_blk32: *const u8, _w3_fp8: *const u8, _s3_blk32: *const u8, _w2_fp8: *const u8, _s2_blk32: *const u8, _y_bf16_out: *mut c_void, _gate_tmp_bf16: *mut c_void, _up_tmp_bf16: *mut c_void, _m: c_int, _hidden: c_int, _inter: c_int, _swiglu_limit: c_float, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_mxfp8_quant_bf16_to_mxfp8_rowmajor(_x_bf16: *const c_void, _q8_out: *mut u8, _sf_out: *mut u8, _m: c_int, _k: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_mxfp4_moe_prequant_mxfp8_to_bf16(_x_q8: *const u8, _x_sf: *const u8, _topk_ids: *const i32, _topk_weights: *const c_float, _w1_ptrs: *const *const u8, _s1_ptrs: *const *const u8, _w3_ptrs: *const *const u8, _s3_ptrs: *const *const u8, _w2_ptrs: *const *const u8, _s2_ptrs: *const *const u8, _y_bf16_out: *mut c_void, _moe_group_scratch: *mut c_void, _m: c_int, _topk: c_int, _hidden: c_int, _inter: c_int, _exp_start: c_int, _exp_count: c_int, _swiglu_limit: c_float, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_mxfp4_moe_prequant_mxfp8_w2_stage_split4(_my_x_q8: *const u8, _my_x_sf: *const u8, _rx_p0: *const c_void, _rx_p1: *const c_void, _rx_n0: *const c_void, _rx_n1: *const c_void, _rx_o0: *const c_void, _rx_o1: *const c_void, _ctrl_dev: *const c_void, _my_rank: c_int, _m_q: c_int, _sf_off: size_t, _slot_xor: c_int, _topk_ids: *const i32, _w1_ptrs: *const *const u8, _s1_ptrs: *const *const u8, _w3_ptrs: *const *const u8, _s3_ptrs: *const *const u8, _w2_ptrs: *const *const u8, _s2_ptrs: *const *const u8, _moe_group_scratch: *mut c_void, _m: c_int, _topk: c_int, _hidden: c_int, _inter: c_int, _exp_start: c_int, _exp_count: c_int, _swiglu_limit: c_float, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_mxfp4_moe_prequant_mxfp8_w2_banded_2half_rs_split4(_my_x_q8: *const u8, _my_x_sf: *const u8, _rx_p0: *const c_void, _rx_p1: *const c_void, _rx_n0: *const c_void, _rx_n1: *const c_void, _rx_o0: *const c_void, _rx_o1: *const c_void, _ag_ctrl_dev: *const c_void, _my_rank: c_int, _m_q: c_int, _sf_off: size_t, _slot_xor: c_int, _topk_ids: *const i32, _topk_weights: *const c_float, _w1_ptrs: *const *const u8, _s1_ptrs: *const *const u8, _w3_ptrs: *const *const u8, _s3_ptrs: *const *const u8, _w2_ptrs: *const *const u8, _s2_ptrs: *const *const u8, _moe_group_scratch: *mut c_void, _my_local_bf16: *mut c_void, _rs_tx_prev: *mut c_void, _rs_tx_next: *mut c_void, _rs_tx_opp: *mut c_void, _rs_ctrl_dev: *const c_void, _tx_half_bytes: size_t, _h0: c_int, _h1: c_int, _m: c_int, _topk: c_int, _hidden: c_int, _inter: c_int, _exp_start: c_int, _exp_count: c_int, _swiglu_limit: c_float, _stream: CudaStream) -> c_int { -99 }
pub unsafe fn naizi_mxfp4_moe_prequant_mxfp8_w2_stage(_x_q8: *const u8, _x_sf: *const u8, _topk_ids: *const i32, _w1_ptrs: *const *const u8, _s1_ptrs: *const *const u8, _w3_ptrs: *const *const u8, _s3_ptrs: *const *const u8, _w2_ptrs: *const *const u8, _s2_ptrs: *const *const u8, _moe_group_scratch: *mut c_void, _m: c_int, _topk: c_int, _hidden: c_int, _inter: c_int, _exp_start: c_int, _exp_count: c_int, _swiglu_limit: c_float, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_mxfp4_moe_gather_to_rs_mxfp8_slice(_moe_group_scratch: *const c_void, _topk_weights: *const c_float, _my_local_bf16: *mut c_void, _rs_tx_prev: *mut c_void, _rs_tx_next: *mut c_void, _rs_tx_opp: *mut c_void, _ctrl_dev: *const c_void, _tx_half_bytes: size_t, _rank: c_int, _m_q: c_int, _row_off: c_int, _rows: c_int, _topk: c_int, _hidden: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_mxfp4_moe_gather_to_rs_bf16_slice(_moe_group_scratch: *const c_void, _topk_weights: *const c_float, _my_local_bf16: *mut c_void, _rs_tx_prev: *mut c_void, _rs_tx_next: *mut c_void, _rs_tx_opp: *mut c_void, _ctrl_dev: *const c_void, _tx_half_bytes: size_t, _rank: c_int, _m_q: c_int, _row_off: c_int, _rows: c_int, _topk: c_int, _hidden: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_mxfp4_moe_ep_batched_forward(_x_bf16: *const c_void, _topk_ids: *const i32, _topk_weights: *const c_float, _w1_ptrs: *const *const u8, _s1_ptrs: *const *const u8, _w3_ptrs: *const *const u8, _s3_ptrs: *const *const u8, _w2_ptrs: *const *const u8, _s2_ptrs: *const *const u8, _y_accum_f32: *mut c_float, _gate_tmp_bf16: *mut c_void, _moe_group_scratch: *mut c_void, _m: c_int, _topk: c_int, _hidden: c_int, _inter: c_int, _exp_start: c_int, _exp_count: c_int, _swiglu_limit: c_float, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_bf16_head_linear_f32(_cublas: CublasHandle, _x_bf16: *const c_void, _w_bf16: *const c_void, _y_f32: *mut c_float, _m: c_int, _n: c_int, _k: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_mxfp4_prepack_dspark_head(_w_bf16: *const c_void, _n: c_int, _k: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_mxfp4_prepack_dspark_dense(_w_fp8: *const u8, _s_fp8: *const u8, _n: c_int, _k: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_mxfp4_draft_linear_bf16(_x_bf16: *const c_void, _w_fp8: *const u8, _s_fp8: *const u8, _y_bf16: *mut c_void, _m: c_int, _n: c_int, _k: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_e4m3_lossless_prepack(_w_fp8: *const u8, _n: c_int, _k: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_mxfp6_dspark_head_linear_f32(_cublas: CublasHandle, _x_bf16: *const c_void, _w_bf16: *const c_void, _y_f32: *mut c_float, _m: c_int, _n: c_int, _k: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_mxfp4_dspark_head_linear_f32(_cublas: CublasHandle, _x_bf16: *const c_void, _w_bf16: *const c_void, _y_f32: *mut c_float, _m: c_int, _n: c_int, _k: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_cert_head_rescore_top64_bf16(_x_bf16: *const c_void, _w_bf16: *const c_void, _top64_pairs_8b: *const c_void, _stage_pairs_8b: *mut c_void, _out_local_pairs_8b: *mut c_void, _m: c_int, _v_local: c_int, _k: c_int, _vocab_off: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_unpack_4rank_cols_bf16(_src_4rank_bf16: *const c_void, _dst_bf16: *mut c_void, _m: c_int, _n_q: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_lora_add_sm121(_x_bf16: *const c_void, _a_t_bf16: *const c_void, _b_t_bf16: *const c_void, _lora_rows: *const u8, _part_f32: *mut c_float, _out_buf: *mut c_void, _m: c_int, _k: c_int, _r: c_int, _n: c_int, _out_is_f32: c_int, _stream: CudaStream) -> c_int { 0 }
    pub unsafe fn naizi_csa2_flash_attn_tp2_exl3_woa_mxfp8(_q_bf16: *const c_void, _kv_win_cur: *const c_void, _win_ring_bf16: *const c_void, _kv_page_table: *const i32, _pool_ckv_q: *const u8, _pool_ckv_sf: *const u8, _topk_idxs: *const i32, _attn_sink: *const c_float, _slot_ids: *const i32, _positions: *const i32, _inv_freqs: *const c_float, _wo_a_suh_ptrs: *const *const c_void, _out_woa_mxfp8_packed: *mut c_void, _m: c_int, _layer_id: c_int, _num_layers: c_int, _kv_src_idx: c_int, _max_comp_len: c_int, _max_pages: c_int, _ratio: c_int, _index_topk: c_int, _swa_window: c_int, _swa_min_pos: c_int, _fuse_q_rope: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_qkv_half_unpack_norm_rope_bf16(_qkv_lo_bf16: *const c_void, _qkv_hi_bf16: *const c_void, _q_norm_bf16: *const c_void, _kv_norm_bf16: *const c_void, _positions: *const i32, _freqs32: *const c_float, _qr_out_bf16: *mut c_void, _kv_out_bf16: *mut c_void, _m: c_int, _n_qa: c_int, _eps: c_float, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_clamped_swiglu_bf16(_gate_bf16: *const c_void, _up_bf16: *const c_void, _out_bf16: *mut c_void, _num_elems: c_int, _limit: c_float, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_exl3_reconstruct_f16(_trellis: *const u16, _out_f16: *mut c_void, _k: c_int, _n: c_int, _rate_x2: c_int, _codebook: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_exl3_head_int3_init(_trellis: *const u16, _svh_f16: *const c_void, _n: c_int, _k: c_int, _rate_x2: c_int, _codebook: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_exl3_head_int3_linear(_x_bf16: *const c_void, _trellis: *const u16, _suh_f16: *const c_void, _svh_f16: *const c_void, _logits_f32_out: *mut c_float, _a_had_scratch_f16: *mut c_void, _m: c_int, _n: c_int, _k: c_int, _rate_x2: c_int, _codebook: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_exl3_head_cert2_linear(_x_bf16: *const c_void, _trellis: *const u16, _suh_f16: *const c_void, _svh_f16: *const c_void, _logits_f32_out: *mut c_float, _a_had_scratch_f16: *mut c_void, _m: c_int, _n: c_int, _k: c_int, _rate_x2: c_int, _codebook: c_int, _top_k_mode: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_exl3_rmsnorm_pre_hadamard_bf16_to_f16(_x_bf16: *const c_void, _norm_w_bf16: *const c_void, _suh_f16: *const c_void, _out_f16: *mut c_void, _m: c_int, _k: c_int, _eps: c_float, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_exl3_linear_prehad_ex(_a_had_f16: *const c_void, _trellis: *const u16, _svh_f16: *const c_void, _y_out: *mut c_void, _splitk_f32_scratch: *mut c_float, _m: c_int, _n: c_int, _k: c_int, _rate_x2: c_int, _codebook: c_int, _out_f32: c_int, _accum_f32: c_int, _scale: c_float, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_exl3_linear_bf16_ex(_x_bf16: *const c_void, _trellis: *const u16, _suh_f16: *const c_void, _svh_f16: *const c_void, _y_out: *mut c_void, _a_had_scratch_f16: *mut c_void, _splitk_f32_scratch: *mut c_float, _m: c_int, _n: c_int, _k: c_int, _rate_x2: c_int, _codebook: c_int, _out_f32: c_int, _accum_f32: c_int, _scale: c_float, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_exl3_linear_bf16(_x_bf16: *const c_void, _trellis: *const u16, _suh_f16: *const c_void, _svh_f16: *const c_void, _y_out: *mut c_void, _a_had_scratch_f16: *mut c_void, _m: c_int, _n: c_int, _k: c_int, _rate_x2: c_int, _codebook: c_int, _out_f32: c_int, _accum_f32: c_int, _scale: c_float, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_exl3_fused_qkv_bf16(_x_bf16: *const c_void, _wqa_trellis: *const u16, _wqa_suh: *const c_void, _wqa_svh: *const c_void, _n_qa: c_int, _rate_qa: c_int, _wkv_trellis: *const u16, _wkv_suh: *const c_void, _wkv_svh: *const c_void, _n_kv: c_int, _rate_kv: c_int, _qr_out_bf16: *mut c_void, _kv_out_bf16: *mut c_void, _a_had_scratch_f16: *mut c_void, _splitk_f32_scratch: *mut c_float, _m: c_int, _k: c_int, _codebook: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_exl3_fused_qkv_half_bf16(_x_bf16: *const c_void, _wqa_trellis: *const u16, _wqa_suh: *const c_void, _wqa_svh: *const c_void, _n_qa: c_int, _rate_qa: c_int, _wkv_trellis: *const u16, _wkv_suh: *const c_void, _wkv_svh: *const c_void, _n_kv: c_int, _rate_kv: c_int, _packed_half_out_bf16: *mut c_void, _a_had_scratch_f16: *mut c_void, _splitk_f32_scratch: *mut c_float, _m: c_int, _k: c_int, _codebook: c_int, _half_id: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_exl3_moe_ep2_batched_forward_v2(_x_bf16: *const c_void, _topk_ids: *const i32, _topk_weights: *const c_float, _w1_t: *const *const u16, _w1_suh: *const *const c_void, _w1_svh: *const *const c_void, _w3_t: *const *const u16, _w3_suh: *const *const c_void, _w3_svh: *const *const c_void, _w2_t: *const *const u16, _w2_suh: *const *const c_void, _w2_svh: *const *const c_void, _y_accum_f32: *mut c_float, _gate_tmp_bf16: *mut c_void, _up_tmp_bf16: *mut c_void, _moe_group_scratch: *mut c_void, _splitk_f32_scratch: *mut c_float, _m: c_int, _topk: c_int, _hidden: c_int, _inter: c_int, _exp_start: c_int, _exp_count: c_int, _rate_x2: c_int, _codebook: c_int, _swiglu_limit: c_float, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_exl3_moe_ep2_batched_forward_v2_defer_det(_x_bf16: *const c_void, _topk_ids: *const i32, _topk_weights: *const c_float, _w1_t: *const *const u16, _w1_suh: *const *const c_void, _w1_svh: *const *const c_void, _w3_t: *const *const u16, _w3_suh: *const *const c_void, _w3_svh: *const *const c_void, _w2_t: *const *const u16, _w2_suh: *const *const c_void, _w2_svh: *const *const c_void, _y_accum_f32: *mut c_float, _gate_tmp_bf16: *mut c_void, _up_tmp_bf16: *mut c_void, _moe_group_scratch: *mut c_void, _m: c_int, _topk: c_int, _hidden: c_int, _inter: c_int, _exp_start: c_int, _exp_count: c_int, _rate_x2: c_int, _codebook: c_int, _swiglu_limit: c_float, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_exl3_moe_w2_det_reduce(_topk_ids: *const i32, _y_accum_f32: *mut c_float, _m: c_int, _topk: c_int, _hidden: c_int, _exp_start: c_int, _exp_count: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_exl3_moe_ep2_batched_forward(_x_bf16: *const c_void, _topk_ids: *const i32, _topk_weights: *const c_float, _w1_t: *const *const u16, _w1_suh: *const *const c_void, _w1_svh: *const *const c_void, _w3_t: *const *const u16, _w3_suh: *const *const c_void, _w3_svh: *const *const c_void, _w2_t: *const *const u16, _w2_suh: *const *const c_void, _w2_svh: *const *const c_void, _y_accum_f32: *mut c_float, _gate_tmp_bf16: *mut c_void, _up_tmp_bf16: *mut c_void, _m: c_int, _topk: c_int, _hidden: c_int, _inter: c_int, _exp_start: c_int, _exp_count: c_int, _rate_x2: c_int, _codebook: c_int, _swiglu_limit: c_float, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_exl3_shared_mlp_to_f32_ex(_x_bf16: *const c_void, _w1_trellis: *const u16, _w1_suh: *const c_void, _w1_svh: *const c_void, _w3_trellis: *const u16, _w3_suh: *const c_void, _w3_svh: *const c_void, _w2_trellis: *const u16, _w2_suh: *const c_void, _w2_svh: *const c_void, _y_f32_out: *mut f32, _gate_tmp_bf16: *mut c_void, _up_tmp_bf16: *mut c_void, _a_had_scratch_f16: *mut c_void, _splitk_f32_scratch: *mut f32, _m: i32, _hidden: i32, _inter: i32, _rate_x2: i32, _codebook: i32, _swiglu_limit: f32, _stream: CudaStream) -> i32 { -99 }
    pub unsafe fn naizi_exl3_shared_mlp_to_bf16_ex(_x_bf16: *const c_void, _w1_trellis: *const u16, _w1_suh: *const c_void, _w1_svh: *const c_void, _w3_trellis: *const u16, _w3_suh: *const c_void, _w3_svh: *const c_void, _w2_trellis: *const u16, _w2_suh: *const c_void, _w2_svh: *const c_void, _y_bf16_out: *mut c_void, _gate_tmp_bf16: *mut c_void, _up_tmp_bf16: *mut c_void, _m: i32, _hidden: i32, _inter: i32, _rate_x2: i32, _codebook: i32, _swiglu_limit: f32, _stream: CudaStream) -> i32 { -99 }
    pub unsafe fn naizi_exl3_moe_ep2_batched_forward_bf16(_x_bf16: *const c_void, _topk_ids: *const i32, _topk_weights: *const c_float, _w1_t: *const *const u16, _w1_suh: *const *const c_void, _w1_svh: *const *const c_void, _w3_t: *const *const u16, _w3_suh: *const *const c_void, _w3_svh: *const *const c_void, _w2_t: *const *const u16, _w2_suh: *const *const c_void, _w2_svh: *const *const c_void, _y_inout_bf16: *mut c_void, _gate_tmp_bf16: *mut c_void, _up_tmp_bf16: *mut c_void, _m: c_int, _topk: c_int, _hidden: c_int, _inter: c_int, _exp_start: c_int, _exp_count: c_int, _rate_x2: c_int, _codebook: c_int, _swiglu_limit: c_float, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_exl3_moe_ep2_batched_forward_bf16_defer_gather(_x_bf16: *const c_void, _topk_ids: *const i32, _topk_weights: *const c_float, _w1_t: *const *const u16, _w1_suh: *const *const c_void, _w1_svh: *const *const c_void, _w3_t: *const *const u16, _w3_suh: *const *const c_void, _w3_svh: *const *const c_void, _w2_t: *const *const u16, _w2_suh: *const *const c_void, _w2_svh: *const *const c_void, _y_inout_bf16: *mut c_void, _gate_tmp_bf16: *mut c_void, _up_tmp_bf16: *mut c_void, _m: c_int, _topk: c_int, _hidden: c_int, _inter: c_int, _exp_start: c_int, _exp_count: c_int, _rate_x2: c_int, _codebook: c_int, _swiglu_limit: c_float, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_exl3_blackwell_moe_gather_bf16_range(_y_inout_bf16: *mut c_void, _topk_weights: *const c_float, _total_slots: c_int, _row_start: c_int, _row_count: c_int, _topk: c_int, _hidden: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_exl3_shared_mlp_to_f32(_x_bf16: *const c_void, _w1_trellis: *const u16, _w1_suh: *const c_void, _w1_svh: *const c_void, _w3_trellis: *const u16, _w3_suh: *const c_void, _w3_svh: *const c_void, _w2_trellis: *const u16, _w2_suh: *const c_void, _w2_svh: *const c_void, _y_f32_out: *mut f32, _gate_tmp_bf16: *mut c_void, _up_tmp_bf16: *mut c_void, _splitk_f32_scratch: *mut f32, _m: i32, _hidden: i32, _inter: i32, _rate_x2: i32, _codebook: i32, _swiglu_limit: f32, _stream: CudaStream) -> i32 { -99 }
    pub unsafe fn naizi_exl3_blackwell_prefill_mode() -> c_int { -99 }
    pub unsafe fn naizi_exl3_blackwell_prewarm_tp2(_stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_exl3_blackwell_grouped_wo_a_prequant(_woa_packed_nvf4: *const c_void, _trellis_ptrs: *const *const u16, _svh_ptrs: *const *const c_void, _wo_mid_bf16: *mut c_void, _m: c_int, _g: c_int, _k_slice: c_int, _n_slice: c_int, _rate_x2: c_int, _codebook: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_exl3_blackwell_grouped_wo_a_prequant_mxfp8(_woa_packed_mxfp8: *const c_void, _trellis_ptrs: *const *const u16, _svh_ptrs: *const *const c_void, _wo_mid_bf16: *mut c_void, _m: c_int, _g: c_int, _k_slice: c_int, _n_slice: c_int, _rate_x2: c_int, _codebook: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_exl3_grouped_wo_a_to_wob_prehad_ex(_attn_out_bf16: *const c_void, _trellis_ptrs: *const *const u16, _suh_ptrs: *const *const c_void, _svh_ptrs: *const *const c_void, _wob_suh_f16: *const c_void, _wob_ahad_out_f16: *mut c_void, _a_had_scratch_f16: *mut c_void, _splitk_f32_scratch: *mut c_float, _m: c_int, _g: c_int, _k_slice: c_int, _n_slice: c_int, _rate_x2: c_int, _codebook: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_exl3_grouped_wo_a_bf16_ex(_attn_out_bf16: *const c_void, _trellis_ptrs: *const *const u16, _suh_ptrs: *const *const c_void, _svh_ptrs: *const *const c_void, _wo_mid_bf16: *mut c_void, _a_had_scratch_f16: *mut c_void, _splitk_f32_scratch: *mut c_float, _m: c_int, _g: c_int, _k_slice: c_int, _n_slice: c_int, _rate_x2: c_int, _codebook: c_int, _stream: CudaStream) -> c_int { -99 }
    pub unsafe fn naizi_exl3_grouped_wo_a_bf16(_attn_out_bf16: *const c_void, _trellis_ptrs: *const *const u16, _suh_ptrs: *const *const c_void, _svh_ptrs: *const *const c_void, _wo_mid_bf16: *mut c_void, _m: c_int, _g: c_int, _k_slice: c_int, _n_slice: c_int, _rate_x2: c_int, _codebook: c_int, _stream: CudaStream) -> c_int { -99 }
}

#[cfg(any(not(target_os = "linux"), naizi_stub_ffi))]
pub use non_linux_stubs::*;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuda_check_accepts_zero_and_formats_error() {
        assert!(cuda_check(0, "ok_op").is_ok());
        let err = cuda_check(2, "oom_op").unwrap_err().to_string();
        assert!(err.contains("oom_op"));
    }

    #[test]
    fn naizi_rdma_ctrl_alignment_is_64_bytes() {
        assert_eq!(std::mem::align_of::<NaiZiRdmaCtrl>(), 64);
        assert_eq!(std::mem::size_of::<NaiZiRdmaCtrl>(), 192);
        assert_eq!(std::mem::size_of::<NaiZiRailEndpoint>(), 48);
    }
}
