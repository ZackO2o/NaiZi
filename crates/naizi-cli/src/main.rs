//! NaiZi CLI — Unified Entry Point (`serve`, `worker --rank R --world-size N`, `rank1`, `bench`, `bake-lora`).

mod bake_lora;

use anyhow::{bail, Result};
use naizi_core::ParallelMode;
use naizi_engine::{
    default_ring4_rails_for_rank, run_worker_with_options, NaiZiEngine, Ring4Rails,
};
use naizi_serve::{run_http_server, ServerConfig};
use std::path::PathBuf;

fn arg_val(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

/// Enable strict reference-matching BF16 arithmetic across attention, Ring-4 collectives, and LM-head.
/// Must be called once on the main thread at process startup before CUDA or engine initialization.
fn apply_strict_mode() {
    const STRICT_ENVS: &[(&str, &str)] = &[
        ("NAIZI_STRICT_BF16_ATTN", "1"),
        ("NAIZI_SP4_WQB_FP8", "0"),
        ("NAIZI_SP4_FUSED_WOA", "0"),
        ("NAIZI_SP4_WOA_FP8", "0"),
        ("NAIZI_RING4_RS_FP8", "0"),
        ("NAIZI_R4_MXFP8_MIN_M", "0"),
        ("NAIZI_CERT_HEAD", "0"),
    ];
    for &(k, v) in STRICT_ENVS {
        std::env::set_var(k, v);
    }
    eprintln!(
        "[NaiZi Strict] Native BF16 attention (Q*K^T & P*V), BF16 Ring-4 collectives, and full-vocab BF16 LM-head enabled"
    );
}

fn parse_csv_rails(args: &[String], rail_flag: &str, gid_flag: &str, def_rails: &[String], def_gids: &[i32]) -> (Vec<String>, Vec<i32>) {
    let rails: Vec<String> = match arg_val(args, rail_flag) {
        Some(s) => s.split(',').filter(|x| !x.is_empty()).map(|x| x.to_string()).collect(),
        None => def_rails.to_vec(),
    };
    let gids: Vec<i32> = match arg_val(args, gid_flag) {
        Some(s) if s.trim().eq_ignore_ascii_case("auto") => vec![-1; rails.len().max(1)],
        Some(s) => s
            .split(',')
            .filter_map(|x| {
                let t = x.trim();
                if t.eq_ignore_ascii_case("auto") { Some(-1) } else { t.parse().ok() }
            })
            .collect(),
        None => def_gids.to_vec(),
    };
    (rails, gids)
}

fn parse_ring4_rails(args: &[String], rank: usize) -> Ring4Rails {
    let def = default_ring4_rails_for_rank(rank);
    let (prev_devs, prev_gids) = parse_csv_rails(args, "--prev-rails", "--prev-gids", &def.prev_devs, &def.prev_gids);
    let (next_devs, next_gids) = parse_csv_rails(args, "--next-rails", "--next-gids", &def.next_devs, &def.next_gids);
    Ring4Rails {
        prev_devs,
        prev_gids,
        next_devs,
        next_gids,
    }
}

fn parse_rails(args: &[String]) -> (Vec<String>, Vec<i32>) {
    let rails_str =
        arg_val(args, "--rails").unwrap_or_else(|| "rocep1s0f1,roceP2p1s0f1".to_string());
    let rails: Vec<String> = rails_str
        .split(',')
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string())
        .collect();
    let gid_str = arg_val(args, "--gids").unwrap_or_else(|| "auto".to_string());
    let gids: Vec<i32> = if gid_str.trim().eq_ignore_ascii_case("auto") {
        vec![-1; rails.len().max(1)]
    } else {
        gid_str
            .split(',')
            .filter_map(|s| {
                let t = s.trim();
                if t.eq_ignore_ascii_case("auto") {
                    Some(-1)
                } else {
                    t.parse().ok()
                }
            })
            .collect()
    };
    (rails, gids)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage:");
        eprintln!("  naizi probe                                                          # Auto-discover ConnectX-7 HCAs & RoCEv2 IPv4 GIDs");
        eprintln!("  naizi worker --rank 1 --world-size 2 --master 10.10.1.1 [--ctrl-port 29600] [--rdma-port 29500] [--gids auto] [--strict]");
        eprintln!("  naizi rank1 --master 10.10.1.1 [--ctrl-port 29600] [--rdma-port 29500] [--max-chunk 512] [--max-slots 8] [--max-comp-len 16384] [--strict]");
        eprintln!("  naizi bench --model-dir <path> [--engram-dir <path>] [--parallel tp1|tp2|tp4|tp8|pp2] [--dspark] [--verify-dspark] [--strict]");
        eprintln!("  naizi serve --model-dir <path> [--engram-dir <path>] [--parallel tp1|tp2|tp4|tp8|pp2] [--gids auto] [--port 8100] [--strict]");
        eprintln!("  naizi bake-lora --model-dir <path> [--engram-dir <path>] --output-base <path> [--layer-start 12] [--layer-end 34]");
        std::process::exit(1);
    }

    let sub = args[1].as_str();
    if sub != "probe" && has_flag(&args[2..], "--strict") {
        apply_strict_mode();
    }
    let (rails, gids) = parse_rails(&args[2..]);
    let ctrl_port: u16 = arg_val(&args[2..], "--ctrl-port")
        .and_then(|s| s.parse().ok())
        .unwrap_or(29600);
    let rdma_port: u16 = arg_val(&args[2..], "--rdma-port")
        .and_then(|s| s.parse().ok())
        .unwrap_or(29500);
    let max_chunk: usize = arg_val(&args[2..], "--max-chunk")
        .and_then(|s| s.parse().ok())
        .unwrap_or(512);
    let max_slots: usize = arg_val(&args[2..], "--max-slots")
        .and_then(|s| s.parse().ok())
        .unwrap_or(8);
    let max_comp_len: usize = arg_val(&args[2..], "--max-comp-len")
        .and_then(|s| s.parse().ok())
        .unwrap_or(16384);
    let parallel_mode = match arg_val(&args[2..], "--parallel").as_deref() {
        Some(s) => ParallelMode::parse(s)?,
        None => ParallelMode::Tp2,
    };
    if max_chunk == 0 || max_slots == 0 || max_comp_len == 0 {
        bail!("--max-chunk ({}), --max-slots ({}), and --max-comp-len ({}) must all be > 0", max_chunk, max_slots, max_comp_len);
    }
    if rails.len() != gids.len() {
        bail!("--rails count ({}) must match --gids count ({})", rails.len(), gids.len());
    }

    if sub != "probe" {
        if let Some((old_kb, new_kb)) = naizi_guard::clamp_gb10_min_free_kbytes(524_288) {
            eprintln!(
                "[NaiZi UMA Guard] Clamped drifted vm.min_free_kbytes: {} kB -> {} kB (prevents GB10 false OOM)",
                old_kb, new_kb
            );
        }
    }

    match sub {
        "probe" => {
            let active = naizi_fabric::probe_rdma_devices();
            println!("[NaiZi Probe] Active RoCEv2 ports detected: {}", active);
            Ok(())
        }
        "worker" => {
            let rank: usize = arg_val(&args[2..], "--rank")
                .and_then(|s| s.parse().ok())
                .unwrap_or(1);
            let world_size: usize = arg_val(&args[2..], "--world-size")
                .and_then(|s| s.parse().ok())
                .unwrap_or_else(|| {
                    if arg_val(&args[2..], "--parallel").is_some() {
                        parallel_mode.world_size()
                    } else {
                        2
                    }
                });
            if world_size == 0 || rank >= world_size {
                bail!("Invalid worker topology: --rank {} must be < --world-size {}", rank, world_size);
            }
            let master =
                arg_val(&args[2..], "--master").unwrap_or_else(|| "10.10.1.1".to_string());
            let ctrl_addr = format!("{}:{}", master, ctrl_port);
            let rdma_addr = format!("{}:{}", master, rdma_port);
            let model_dir = arg_val(&args[2..], "--model-dir").map(PathBuf::from);
            let engram_dir = if has_flag(&args[2..], "--no-engram") {
                None
            } else {
                arg_val(&args[2..], "--engram-dir")
                    .map(PathBuf::from)
                    .or_else(|| model_dir.clone())
            };
            let default_engram_mib = resolve_default_engram_cache_mib(world_size, read_linux_mem_available_mib());
            let engram_cache_mib: usize = arg_val(&args[2..], "--engram-cache-mib")
                .and_then(|s| s.parse().ok())
                .or_else(|| std::env::var("NAIZI_ENGRAM_CACHE_MB").ok().and_then(|s| s.parse().ok()))
                .unwrap_or(default_engram_mib);
            let load_dspark = !has_flag(&args[2..], "--no-dspark");
            let is_pp2_stage1 = parallel_mode == ParallelMode::Pp2;
            let r4 = if world_size == 4 {
                Some(parse_ring4_rails(&args[2..], rank))
            } else {
                None
            };
            run_worker_with_options(
                rank,
                world_size,
                &ctrl_addr,
                &rdma_addr,
                &rails,
                &gids,
                r4.as_ref(),
                model_dir.as_deref(),
                engram_dir.as_deref(),
                engram_cache_mib,
                load_dspark,
                is_pp2_stage1,
                max_chunk,
                max_slots,
                max_comp_len,
            )
        }
        "rank1" => {
            let master =
                arg_val(&args[2..], "--master").unwrap_or_else(|| "10.10.1.1".to_string());
            let ctrl_addr = format!("{}:{}", master, ctrl_port);
            let rdma_addr = format!("{}:{}", master, rdma_port);
            let model_dir = arg_val(&args[2..], "--model-dir").map(PathBuf::from);
            let engram_dir = if has_flag(&args[2..], "--no-engram") {
                None
            } else {
                arg_val(&args[2..], "--engram-dir")
                    .map(PathBuf::from)
                    .or_else(|| model_dir.clone())
            };
            let engram_cache_mib: usize = arg_val(&args[2..], "--engram-cache-mib")
                .and_then(|s| s.parse().ok())
                .or_else(|| std::env::var("NAIZI_ENGRAM_CACHE_MB").ok().and_then(|s| s.parse().ok()))
                .unwrap_or(512);
            let load_dspark = !has_flag(&args[2..], "--no-dspark");
            let is_pp2_stage1 = parallel_mode == ParallelMode::Pp2;
            run_worker_with_options(
                1,
                2,
                &ctrl_addr,
                &rdma_addr,
                &rails,
                &gids,
                None,
                model_dir.as_deref(),
                engram_dir.as_deref(),
                engram_cache_mib,
                load_dspark,
                is_pp2_stage1,
                max_chunk,
                max_slots,
                max_comp_len,
            )
        }
        "bench" => {
            let model_dir = PathBuf::from(
                arg_val(&args[2..], "--model-dir")
                    .unwrap_or_else(|| "/data/models/DeepSeek-V4.1-Flash-1214".to_string()),
            );
            let engram_dir = if has_flag(&args[2..], "--no-engram") {
                None
            } else {
                Some(PathBuf::from(
                    arg_val(&args[2..], "--engram-dir")
                        .unwrap_or_else(|| model_dir.to_string_lossy().into_owned()),
                ))
            };
            let bind_ip = arg_val(&args[2..], "--bind-ip")
                .or_else(|| arg_val(&args[2..], "--master"))
                .unwrap_or_else(|| "0.0.0.0".to_string());
            let ctrl_addr = format!("{}:{}", bind_ip, ctrl_port);
            let rdma_addr = format!("{}:{}", bind_ip, rdma_port);
            let max_tokens: usize = arg_val(&args[2..], "--max-tokens")
                .and_then(|s| s.parse().ok())
                .unwrap_or(96);
            let default_engram_mib = resolve_default_engram_cache_mib(parallel_mode.world_size(), read_linux_mem_available_mib());
            let engram_cache_mib: usize = arg_val(&args[2..], "--engram-cache-mib")
                .and_then(|s| s.parse().ok())
                .or_else(|| std::env::var("NAIZI_ENGRAM_CACHE_MB").ok().and_then(|s| s.parse().ok()))
                .unwrap_or(default_engram_mib);
            let use_graph = !has_flag(&args[2..], "--no-cuda-graph");
            let dspark = has_flag(&args[2..], "--dspark");
            let verify_dspark = has_flag(&args[2..], "--verify-dspark");
            let load_dspark = dspark || verify_dspark;
            let custom_prompt = arg_val(&args[2..], "--prompt");

            let r4 = if parallel_mode == ParallelMode::Tp4 {
                Some(parse_ring4_rails(&args[2..], 0))
            } else {
                None
            };
            let mut eng = NaiZiEngine::load_rank0_with_ring4(
                &model_dir,
                engram_dir.as_deref(),
                &ctrl_addr,
                &rdma_addr,
                &rails,
                &gids,
                r4.as_ref(),
                max_chunk,
                2,
                max_comp_len,
                use_graph,
                load_dspark,
                engram_cache_mib,
                parallel_mode,
            )?;

            let prompts: Vec<(&str, String)> = if let Some(p) = custom_prompt {
                vec![("custom", p)]
            } else {
                vec![
                    ("capital", "The capital of France is".to_string()),
                    ("math", "Question: What is 17 * 23? Answer step by step:\n".to_string()),
                    ("code", "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n".to_string()),
                    ("chinese", "请简明扼要地解释什么是量子纠缠：\n".to_string()),
                ]
            };

            for (name, text) in prompts {
                let enc = eng
                    .tokenizer
                    .encode(text.as_str(), false)
                    .map_err(|e| anyhow::anyhow!("{}", e))?;
                let mut ids = Vec::with_capacity(enc.get_ids().len() + 1);
                ids.push(eng.cfg.bos_token_id);
                for &id in enc.get_ids() {
                    ids.push(id as i32);
                }

                println!(
                    "\n==================== [{}] (prompt={} toks) ====================",
                    name,
                    ids.len()
                );
                if verify_dspark {
                    let (base_ids, pp_b, tg_b, e_b, g_b) = eng.generate_greedy(&ids, max_tokens)?;
                    let (dsp_ids, st) = eng.generate_dspark_greedy(&ids, max_tokens)?;
                    let exact_match = base_ids == dsp_ids;
                    let u32_ids: Vec<u32> = dsp_ids.iter().map(|&x| x as u32).collect();
                    let decoded = eng
                        .tokenizer
                        .decode(&u32_ids, true)
                        .map_err(|e| anyhow::anyhow!("{}", e))?;
                    println!("OUTPUT ({} toks):\n{}", dsp_ids.len(), decoded);
                    println!("PARITY: exact_match={}", exact_match);
                    println!(
                        "BASE:   Prefill = {:.1} tok/s | Decode = {:.2} tok/s (Engram {:.2} ms + GPU {:.2} ms)",
                        pp_b, tg_b, e_b, g_b
                    );
                    println!(
                        "DSPARK: Prefill = {:.1} tok/s | Decode = {:.2} tok/s | Accept = {:.2}/6.0 ({} steps)",
                        st.prefill_tps, st.decode_tps, st.mean_accept, st.steps
                    );
                } else if dspark {
                    let (dsp_ids, st) = eng.generate_dspark_greedy(&ids, max_tokens)?;
                    let u32_ids: Vec<u32> = dsp_ids.iter().map(|&x| x as u32).collect();
                    let decoded = eng
                        .tokenizer
                        .decode(&u32_ids, true)
                        .map_err(|e| anyhow::anyhow!("{}", e))?;
                    println!("OUTPUT ({} toks):\n{}", dsp_ids.len(), decoded);
                    println!(
                        "DSPARK: Prefill = {:.1} tok/s | Decode = {:.2} tok/s | Accept = {:.2}/6.0 ({} steps)",
                        st.prefill_tps, st.decode_tps, st.mean_accept, st.steps
                    );
                } else {
                    let (gen_ids, pp_tps, tg_tps, eng_ms, gpu_ms) =
                        eng.generate_greedy(&ids, max_tokens)?;
                    let u32_ids: Vec<u32> = gen_ids.iter().map(|&x| x as u32).collect();
                    let decoded = eng
                        .tokenizer
                        .decode(&u32_ids, true)
                        .map_err(|e| anyhow::anyhow!("{}", e))?;
                    println!("OUTPUT ({} toks):\n{}", gen_ids.len(), decoded);
                    println!(
                        "SPEED: Prefill = {:.1} tok/s | Decode = {:.2} tok/s ({:.2} ms/tok)",
                        pp_tps,
                        tg_tps,
                        eng_ms + gpu_ms
                    );
                }
            }
            Ok(())
        }
        "serve" => {
            let model_dir = PathBuf::from(
                arg_val(&args[2..], "--model-dir")
                    .unwrap_or_else(|| "/data/models/DeepSeek-V4.1-Flash-1214".to_string()),
            );
            let engram_dir = if has_flag(&args[2..], "--no-engram") {
                None
            } else {
                Some(PathBuf::from(
                    arg_val(&args[2..], "--engram-dir")
                        .unwrap_or_else(|| model_dir.to_string_lossy().into_owned()),
                ))
            };
            let bind_ip = arg_val(&args[2..], "--bind-ip")
                .or_else(|| arg_val(&args[2..], "--master"))
                .unwrap_or_else(|| "0.0.0.0".to_string());
            let ctrl_addr = format!("{}:{}", bind_ip, ctrl_port);
            let rdma_addr = format!("{}:{}", bind_ip, rdma_port);
            let host = arg_val(&args[2..], "--host").unwrap_or_else(|| "0.0.0.0".to_string());
            let port: u16 = arg_val(&args[2..], "--port")
                .and_then(|s| s.parse().ok())
                .unwrap_or(8100);
            let model_name = arg_val(&args[2..], "--model-name")
                .unwrap_or_else(|| naizi_guard::MODEL_OFFICIAL_ID.to_string());
            let lora_dir = if has_flag(&args[2..], "--no-lora") {
                None
            } else {
                arg_val(&args[2..], "--lora-dir")
                    .or_else(|| std::env::var("NAIZI_LORA_DIR").ok().filter(|s| !s.trim().is_empty()))
                    .map(PathBuf::from)
            };
            let default_engram_mib = resolve_default_engram_cache_mib(parallel_mode.world_size(), read_linux_mem_available_mib());
            let engram_cache_mib: usize = arg_val(&args[2..], "--engram-cache-mib")
                .and_then(|s| s.parse().ok())
                .or_else(|| std::env::var("NAIZI_ENGRAM_CACHE_MB").ok().and_then(|s| s.parse().ok()))
                .unwrap_or(default_engram_mib);
            let use_graph = !has_flag(&args[2..], "--no-cuda-graph");
            let enable_dspark = !has_flag(&args[2..], "--no-dspark");

            let r4 = if parallel_mode == ParallelMode::Tp4 {
                Some(parse_ring4_rails(&args[2..], 0))
            } else {
                None
            };
            let mut eng = NaiZiEngine::load_rank0_with_ring4(
                &model_dir,
                engram_dir.as_deref(),
                &ctrl_addr,
                &rdma_addr,
                &rails,
                &gids,
                r4.as_ref(),
                max_chunk,
                max_slots,
                max_comp_len,
                use_graph,
                enable_dspark,
                engram_cache_mib,
                parallel_mode,
            )?;
            if let Some(ref lp) = lora_dir {
                eng.swap_lora(Some(lp.as_path()))?;
            }
            let scfg = ServerConfig {
                host,
                port,
                model_name,
                enable_dspark,
            };
            let rt = tokio::runtime::Builder::new_multi_thread()
                .worker_threads(6)
                .enable_all()
                .build()?;
            rt.block_on(run_http_server(eng, scfg))
        }
        "bake-lora" => {
            let model_dir = PathBuf::from(
                arg_val(&args[2..], "--model-dir")
                    .unwrap_or_else(|| "/data/models/DeepSeek-V4.1-Flash-1214".to_string()),
            );
            let engram_dir = if has_flag(&args[2..], "--no-engram") {
                None
            } else {
                Some(PathBuf::from(
                    arg_val(&args[2..], "--engram-dir")
                        .unwrap_or_else(|| model_dir.to_string_lossy().into_owned()),
                ))
            };
            let output_base = PathBuf::from(
                arg_val(&args[2..], "--output-base")
                    .unwrap_or_else(|| "./naizi-orthogonal-uncensored-v1".to_string()),
            );
            let layer_start: usize = arg_val(&args[2..], "--layer-start")
                .and_then(|s| s.parse().ok())
                .unwrap_or(12);
            let layer_end: usize = arg_val(&args[2..], "--layer-end")
                .and_then(|s| s.parse().ok())
                .unwrap_or(34);
            let bind_ip = arg_val(&args[2..], "--bind-ip")
                .or_else(|| arg_val(&args[2..], "--master"))
                .unwrap_or_else(|| "0.0.0.0".to_string());
            let ctrl_addr = format!("{}:{}", bind_ip, ctrl_port);
            let rdma_addr = format!("{}:{}", bind_ip, rdma_port);
            let engram_cache_mib: usize = arg_val(&args[2..], "--engram-cache-mib")
                .and_then(|s| s.parse().ok())
                .unwrap_or(256);
            let r4 = if parallel_mode == ParallelMode::Tp4 {
                Some(parse_ring4_rails(&args[2..], 0))
            } else {
                None
            };
            let mut eng = NaiZiEngine::load_rank0_with_ring4(
                &model_dir,
                engram_dir.as_deref(),
                &ctrl_addr,
                &rdma_addr,
                &rails,
                &gids,
                r4.as_ref(),
                512,
                2,
                4096,
                false,
                false,
                engram_cache_mib,
                parallel_mode,
            )?;
            bake_lora::run_bake_lora(&mut eng, &output_base, layer_start, layer_end)
        }
        other => bail!("Unknown subcommand '{}'. Expected: probe | worker | rank1 | bench | serve | bake-lora", other),
    }
}

fn read_linux_mem_available_mib() -> Option<usize> {
    #[cfg(target_os = "linux")]
    {
        let txt = std::fs::read_to_string("/proc/meminfo").ok()?;
        for line in txt.lines() {
            if let Some(rest) = line.strip_prefix("MemAvailable:") {
                let kib: usize = rest.split_whitespace().next()?.parse().ok()?;
                return Some(kib / 1024);
            }
        }
        None
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// Dynamically promote idle GB10 UMA headroom above the strict TP4 resident safety floor into Engram HotCache.
/// Reserves `98 GiB` for TP4 weights/KV/Vision/scratch + OS headroom (`>= 14 GiB` free post-load on 124 GiB UMA).
fn resolve_default_engram_cache_mib(world_size: usize, mem_avail_mib: Option<usize>) -> usize {
    if world_size != 4 {
        return 512;
    }
    let Some(avail) = mem_avail_mib else {
        return 8192;
    };
    // On 124 GiB GB10 UMA before model load, avail is ~118-122 GiB -> promotes 14-16 GiB/node cleanly
    // while keeping ~14-15 GiB free UMA after weights + KV + Engram scales + ViT load.
    const TP4_SAFETY_FLOOR_MIB: usize = 104 * 1024;
    if avail <= TP4_SAFETY_FLOOR_MIB + 8192 {
        return 8192;
    }
    let promoted = avail.saturating_sub(TP4_SAFETY_FLOOR_MIB);
    (promoted & !1023).clamp(8192, 16384)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dynamic_uma_engram_cache_sizing_respects_safety_floor() {
        assert_eq!(resolve_default_engram_cache_mib(2, Some(120_000)), 512);
        assert_eq!(resolve_default_engram_cache_mib(4, None), 8192);
        assert_eq!(resolve_default_engram_cache_mib(4, Some(100_000)), 8192);
        // 122 GiB idle GB10 UMA -> promotes cleanly to 16 GiB/node (leaving ~14 GiB free post-load)
        assert_eq!(resolve_default_engram_cache_mib(4, Some(124_000)), 16384);
        assert_eq!(resolve_default_engram_cache_mib(4, Some(118_000)), 11264);
    }

    #[test]
    fn cli_arg_and_rails_parsing_defaults_and_overrides() {
        let empty: Vec<String> = Vec::new();
        let (rails, gids) = parse_rails(&empty);
        assert_eq!(rails, vec!["rocep1s0f1", "roceP2p1s0f1"]);
        assert_eq!(gids, vec![-1, -1]);

        let auto_mixed: Vec<String> = vec!["--gids".into(), "auto,3".into()];
        let (_, g_mix) = parse_rails(&auto_mixed);
        assert_eq!(g_mix, vec![-1, 3]);

        let custom: Vec<String> = vec![
            "--rails".into(),
            "mlx5_0,mlx5_1".into(),
            "--gids".into(),
            "1,2".into(),
            "--dspark".into(),
        ];
        let (r2, g2) = parse_rails(&custom);
        assert_eq!(r2, vec!["mlx5_0", "mlx5_1"]);
        assert_eq!(g2, vec![1, 2]);
        assert!(has_flag(&custom, "--dspark"));
        assert!(!has_flag(&custom, "--no-engram"));
        assert_eq!(arg_val(&custom, "--rails").as_deref(), Some("mlx5_0,mlx5_1"));
    }

    #[test]
    fn cli_parallel_mode_parsing_accepts_tp1_tp2_tp4_tp8_pp2() {
        assert_eq!(ParallelMode::parse("tp1").unwrap(), ParallelMode::Tp1);
        assert_eq!(ParallelMode::parse("tp2").unwrap(), ParallelMode::Tp2);
        assert_eq!(ParallelMode::parse("tp4").unwrap(), ParallelMode::Tp4);
        assert_eq!(ParallelMode::parse("tp8").unwrap(), ParallelMode::Tp8);
        assert_eq!(ParallelMode::parse("pp2").unwrap(), ParallelMode::Pp2);
        assert!(ParallelMode::parse("tp3").is_err());
    }

    #[test]
    fn cli_strict_flag_detection() {
        let with_strict: Vec<String> = vec!["--parallel".into(), "tp4".into(), "--strict".into()];
        let without_strict: Vec<String> = vec!["--parallel".into(), "tp4".into()];
        assert!(has_flag(&with_strict, "--strict"));
        assert!(!has_flag(&without_strict, "--strict"));
    }
}
