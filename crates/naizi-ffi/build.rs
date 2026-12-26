use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn detect_cuda_home() -> PathBuf {
    if let Ok(p) = env::var("CUDA_HOME") {
        let pb = PathBuf::from(p);
        if pb.join("bin/nvcc").exists() {
            return pb;
        }
    }
    for cand in [
        "/usr/local/cuda-13.4",
        "/usr/local/cuda-13.2",
        "/usr/local/cuda-13.0",
        "/usr/local/cuda",
    ] {
        let pb = PathBuf::from(cand);
        if pb.join("bin/nvcc").exists() {
            return pb;
        }
    }
    PathBuf::from("/usr/local/cuda")
}

fn main() {
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=NAIZI_ARCH");
    println!("cargo:rerun-if-env-changed=NAIZI_STUB_FFI");
    println!("cargo::rustc-check-cfg=cfg(naizi_stub_ffi)");

    // On non-Linux hosts or explicit GPU-less CI (`NAIZI_STUB_FFI=1`), skip native CUDA/IBV compilation
    // so `cargo test --workspace` runs all 100+ unit & HTTP integration tests in seconds without a GPU.
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("linux")
        || env::var("NAIZI_STUB_FFI").as_deref() == Ok("1")
    {
        println!("cargo:rustc-cfg=naizi_stub_ffi");
        return;
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR missing"));
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR missing"));
    let cuda_dir = manifest_dir.join("../../cuda");
    let cuda_home = detect_cuda_home();
    let nvcc = cuda_home.join("bin/nvcc");
    let cuda_inc = cuda_home.join("include");
    let cuda_lib = cuda_home.join("lib64");

    for hdr in [
        "naizi_rdma_ops.h",
        "naizi_mxfp8_cublaslt.h",
        "naizi_mxfp4_sm121.h",
        "naizi_exl3_sm121.h",
        "naizi_ops.h",
        "naizi_lora_sm121.h",
        "naizi_vision.h",
        "naizi_quant_dequant.cuh",
        "naizi_ibv_bridge.h",
        "naizi_ibv_bridge.c",
        "sm121/primitives.cuh",
        "sm121/mxfp8_linear.cuh",
        "sm121/e4m3_pack.cuh",
        "sm121/mxfp4_moe.cuh",
        "sm121/lm_head.cuh",
        "sm121/c_api.cuh",
        "csa2/kv_commit.cuh",
        "csa2/indexer.cuh",
        "csa2/flash_attn.cuh",
        "csa2/c_api.cuh",
    ] {
        println!("cargo:rerun-if-changed={}", cuda_dir.join(hdr).display());
    }

    // 1. Compile thin C bridge for libibverbs + liburing
    let c_src = cuda_dir.join("naizi_ibv_bridge.c");
    if c_src.exists() {
        let c_obj = out_dir.join("naizi_ibv_bridge.o");
        let status = Command::new("gcc")
            .args(["-O3", "-fPIC", "-march=native", "-Wall", "-I"])
            .arg(&cuda_dir)
            .arg("-c")
            .arg(&c_src)
            .arg("-o")
            .arg(&c_obj)
            .status()
            .expect("failed to invoke gcc for ibv bridge");
        assert!(status.success(), "gcc failed compiling naizi_ibv_bridge.c");

        let c_lib = out_dir.join("libnaizi_bridge.a");
        let status = Command::new("ar")
            .args(["rcs"])
            .arg(&c_lib)
            .arg(&c_obj)
            .status()
            .expect("failed to invoke ar");
        assert!(status.success(), "ar failed for bridge");

        println!("cargo:rustc-link-search=native={}", out_dir.display());
        println!("cargo:rustc-link-lib=static=naizi_bridge");
    }

    // 2. Compile CUDA sm_121a kernels
    let arch = env::var("NAIZI_ARCH").unwrap_or_else(|_| "sm_121a".to_string());
    let gencode_arg = if let Some(rest) = arch.strip_prefix("sm_") {
        format!("-gencode=arch=compute_{},code={}", rest, arch)
    } else {
        format!("-arch={}", arch)
    };
    let cu_files = [
        "naizi_rdma_sync.cu",
        "naizi_rdma_ring4.cu",
        "naizi_mxfp8_cublaslt.cu",
        "naizi_mxfp4_sm121.cu",
        "naizi_exl3_sm121.cu",
        "naizi_exl3_blackwell_prefill.cu",
        "naizi_fp8_sm80.cu",
        "naizi_norm_mhc_rope.cu",
        "naizi_csa2_attn.cu",
        "naizi_dspark.cu",
        "naizi_lora_sm121.cu",
        "naizi_vision.cu",
    ];

    let mut obj_files = Vec::new();
    for cu in &cu_files {
        let src = cuda_dir.join(cu);
        if !src.exists() {
            continue;
        }
        println!("cargo:rerun-if-changed={}", src.display());
        let obj = out_dir.join(cu.replace(".cu", ".o"));
        let status = Command::new(&nvcc)
            .args([
                "-O3",
                "-std=c++17",
                &gencode_arg,
                "--use_fast_math",
                "-Xcompiler",
                "-fPIC,-O3",
                "-I",
            ])
            .arg(&cuda_dir)
            .arg("-I")
            .arg(&cuda_inc)
            .arg("-c")
            .arg(&src)
            .arg("-o")
            .arg(&obj)
            .status()
            .expect("failed to invoke nvcc");
        assert!(status.success(), "nvcc failed compiling {}", cu);
        obj_files.push(obj);
    }

    if !obj_files.is_empty() {
        let lib = out_dir.join("libnaizi_cuda.a");
        let mut ar = Command::new("ar");
        ar.arg("rcs").arg(&lib);
        for o in &obj_files {
            ar.arg(o);
        }
        let status = ar.status().expect("failed to invoke ar");
        assert!(status.success(), "ar failed for cuda");

        println!("cargo:rustc-link-search=native={}", out_dir.display());
        println!("cargo:rustc-link-lib=static=naizi_cuda");
    }

    println!("cargo:rustc-link-search=native={}", cuda_lib.display());
    if Path::new("/usr/lib/aarch64-linux-gnu").exists() {
        println!("cargo:rustc-link-search=native=/usr/lib/aarch64-linux-gnu");
    }
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=cublas");
    println!("cargo:rustc-link-lib=dylib=cublasLt");
    println!("cargo:rustc-link-lib=dylib=ibverbs");
    if Path::new("/usr/lib/aarch64-linux-gnu/liburing.a").exists() {
        println!("cargo:rustc-link-lib=static=uring");
    } else {
        println!("cargo:rustc-link-lib=dylib=uring");
    }
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
