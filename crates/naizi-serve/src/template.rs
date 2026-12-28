//! DeepSeek-V4.1-Flash multimodal chat template, tool schema injection, and image span token expansion.

use crate::types::{ChatMessage, TOK_ASSISTANT, TOK_SYSTEM, TOK_THINK_END, TOK_THINK_START, TOK_USER};
use anyhow::Result;
use serde_json::{json, Value};

pub(crate) const IMG_SENTINEL: &str = "\u{E000}NAIZI_IMG\u{E001}";

pub(crate) fn parse_image_url_str(url: &str) -> Option<naizi_vision::ImageSource> {
    let u = url.trim();
    if u.starts_with("data:") {
        Some(naizi_vision::ImageSource::DataUrl(u.to_string()))
    } else if u.starts_with("http://") || u.starts_with("https://") {
        Some(naizi_vision::ImageSource::HttpUrl(u.to_string()))
    } else if !u.is_empty() {
        Some(naizi_vision::ImageSource::Base64(u.to_string()))
    } else {
        None
    }
}

/// Format a single tool call as DeepSeek-V4.1's native `<｜DSML｜invoke>` block, neutralizing
/// any injected control tokens inside parameter values before assembling the contiguous DSML block.
pub(crate) fn format_dsml_invoke(name: &str, args: &Value) -> String {
    let mut s = format!("<｜DSML｜invoke name=\"{}\">\n", name);
    if let Some(obj) = args.as_object() {
        for (k, v) in obj {
            let (is_str, raw_val) = match v {
                Value::String(sv) => (true, sv.clone()),
                other => (false, serde_json::to_string(other).unwrap_or_else(|_| "null".to_string())),
            };
            let safe_val = naizi_guard::neutralize_injected_control_tokens(&raw_val);
            s.push_str(&format!(
                "<｜DSML｜parameter name=\"{}\" string=\"{}\">{}</｜DSML｜parameter>\n",
                k,
                if is_str { "true" } else { "false" },
                safe_val
            ));
        }
    }
    s.push_str("</｜DSML｜invoke>");
    s
}

pub(crate) fn extract_content_text_and_images(
    v: &Value,
    mut images_out: Option<&mut Vec<naizi_vision::ImageSource>>,
) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Array(arr) => {
            let mut out = String::new();
            for item in arr {
                let btype = item.get("type").and_then(|x| x.as_str()).unwrap_or("");
                match btype {
                    "image_url" | "input_image" => {
                        let url_opt = item
                            .get("image_url")
                            .and_then(|iu| iu.as_str().or_else(|| iu.get("url").and_then(|u| u.as_str())))
                            .or_else(|| item.get("url").and_then(|u| u.as_str()));
                        if let Some(u) = url_opt {
                            if !u.trim().is_empty() {
                                if let Some(ref mut imgs) = images_out {
                                    if let Some(src) = parse_image_url_str(u) {
                                        imgs.push(src);
                                    }
                                }
                                out.push_str(IMG_SENTINEL);
                            }
                        }
                    }
                    "image" => {
                        if let Some(src_obj) = item.get("source") {
                            let stype = src_obj.get("type").and_then(|x| x.as_str()).unwrap_or("");
                            if stype == "base64" {
                                if let Some(data) = src_obj.get("data").and_then(|x| x.as_str()) {
                                    if let Some(ref mut imgs) = images_out {
                                        imgs.push(naizi_vision::ImageSource::Base64(data.to_string()));
                                    }
                                    out.push_str(IMG_SENTINEL);
                                }
                            } else if let Some(u) = src_obj.get("url").and_then(|x| x.as_str()) {
                                if !u.trim().is_empty() {
                                    if let Some(ref mut imgs) = images_out {
                                        if let Some(src) = parse_image_url_str(u) {
                                            imgs.push(src);
                                        }
                                    }
                                    out.push_str(IMG_SENTINEL);
                                }
                            }
                        } else if let Some(u) = item.get("url").and_then(|x| x.as_str()) {
                            if !u.trim().is_empty() {
                                if let Some(ref mut imgs) = images_out {
                                    if let Some(src) = parse_image_url_str(u) {
                                        imgs.push(src);
                                    }
                                }
                                out.push_str(IMG_SENTINEL);
                            }
                        }
                    }
                    "tool_use" => {
                        let name = item.get("name").and_then(|x| x.as_str()).unwrap_or("tool");
                        let inp = item.get("input").cloned().unwrap_or(json!({}));
                        out.push_str(&format!(
                            "\n<｜DSML｜function_calls>\n{}\n</｜DSML｜function_calls>",
                            format_dsml_invoke(name, &inp)
                        ));
                    }
                    "tool_result" => {
                        let cid = item.get("tool_use_id").and_then(|x| x.as_str()).unwrap_or("tool");
                        let c = item
                            .get("content")
                            .map(|cv| extract_content_text_and_images(cv, images_out.as_deref_mut()))
                            .unwrap_or_default();
                        out.push_str(&format!("\n<tool_response id=\"{}\">\n{}\n</tool_response>", cid, c));
                    }
                    "thinking" => {} //Do not feed prior thinking back into prompt
                    _ => {
                        if let Some(t) = item.get("text").and_then(|x| x.as_str()) {
                            out.push_str(t);
                        }
                    }
                }
            }
            out
        }
        _ => String::new(),
    }
}

pub(crate) fn collect_message_images(messages: &[ChatMessage]) -> Vec<naizi_vision::ImageSource> {
    let mut imgs = Vec::new();
    // Match exact traversal order of `format_deepseek_chat_tokens_with_effort`:
    // hoisted system/developer messages first, then remaining conversation messages.
    for m in messages {
        if m.role == "system" || m.role == "developer" {
            let _ = extract_content_text_and_images(&m.content, Some(&mut imgs));
        }
    }
    for m in messages {
        if m.role != "system" && m.role != "developer" {
            let _ = extract_content_text_and_images(&m.content, Some(&mut imgs));
        }
    }
    imgs
}

/// Chunk size threshold (8 KiB) for streaming `encode_fast` tokenization.
/// Avoids multi-hundred-MiB glibc arena spikes when encoding 1M-token prompts while
/// preserving bit-for-bit DeepSeek BPE token identity by cutting only after complete
/// `\r`/`\n` newline runs (an isolated split boundary in DeepSeek's regex pre-tokenizer).
const TOKENIZE_CHUNK_BYTES: usize = 32 * 1024;
const TOKEN_MEMO_MIN_BYTES: usize = 256;

#[inline]
fn hash_text_128(bytes: &[u8]) -> (u64, u64) {
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325 ^ (bytes.len() as u64);
    let mut h2: u64 = 0x9e37_79b9_7f4a_7c15 ^ ((bytes.len() as u64).rotate_left(29));
    let chunks = bytes.chunks_exact(8);
    let rem = chunks.remainder();
    for c in chunks {
        let w = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
        h1 = (h1 ^ w).wrapping_mul(0x1000_0000_01b3);
        h2 = (h2.rotate_left(13) ^ w).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    }
    for &b in rem {
        h1 = (h1 ^ (b as u64)).wrapping_mul(0x1000_0000_01b3);
        h2 = (h2.rotate_left(7) ^ (b as u64)).wrapping_mul(0x94d0_49bb_1331_11eb);
    }
    h1 ^= h1 >> 33;
    h2 ^= h2 >> 31;
    (h1, h2)
}

struct ChunkTokenMemoEntry {
    key: (u64, u64, usize),
    text: Box<str>,
    ids: Vec<i32>,
    bytes_used: usize,
    tick: u64,
}

/// Bounded exact-match chunk tokenization memo (`NAIZI_TOKEN_MEMO_MB`, default `24` MiB).
/// Eliminates ~700-1000 ms BPE re-tokenization on warm 128K-1M prefix replays and multi-turn
/// follow-ups while verifying exact byte equality (`entry.text == s`) for 0% collision risk.
struct NaiziChunkTokenMemo {
    max_bytes: usize,
    cur_bytes: usize,
    tick: u64,
    by_key: std::collections::HashMap<(u64, u64, usize), usize>,
    entries: Vec<Option<ChunkTokenMemoEntry>>,
    free_indices: Vec<usize>,
}

impl NaiziChunkTokenMemo {
    fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            cur_bytes: 0,
            tick: 0,
            by_key: std::collections::HashMap::new(),
            entries: Vec::new(),
            free_indices: Vec::new(),
        }
    }

    fn get(&mut self, s: &str) -> Option<Vec<i32>> {
        if self.max_bytes == 0 || s.len() < TOKEN_MEMO_MIN_BYTES || s.len() > TOKENIZE_CHUNK_BYTES * 2 {
            return None;
        }
        let (h1, h2) = hash_text_128(s.as_bytes());
        let key = (h1, h2, s.len());
        let &idx = self.by_key.get(&key)?;
        let e = self.entries.get_mut(idx)?.as_mut()?;
        if e.text.as_ref() != s {
            return None;
        }
        self.tick = self.tick.wrapping_add(1);
        e.tick = self.tick;
        Some(e.ids.clone())
    }

    fn insert(&mut self, s: &str, ids: &[i32]) {
        if self.max_bytes == 0 || s.len() < TOKEN_MEMO_MIN_BYTES || s.len() > TOKENIZE_CHUNK_BYTES * 2 {
            return;
        }
        let need = s.len() + ids.len() * std::mem::size_of::<i32>() + 64;
        if need > self.max_bytes / 2 {
            return;
        }
        let (h1, h2) = hash_text_128(s.as_bytes());
        let key = (h1, h2, s.len());
        if let Some(&idx) = self.by_key.get(&key) {
            if let Some(Some(e)) = self.entries.get_mut(idx) {
                if e.text.as_ref() == s {
                    self.tick = self.tick.wrapping_add(1);
                    e.tick = self.tick;
                    return;
                }
            }
        }
        while self.cur_bytes + need > self.max_bytes {
            let victim = self
                .entries
                .iter()
                .enumerate()
                .filter_map(|(i, o)| o.as_ref().map(|e| (i, e.tick)))
                .min_by_key(|&(_, t)| t)
                .map(|(i, _)| i);
            let Some(vi) = victim else { break; };
            if let Some(old) = self.entries[vi].take() {
                self.cur_bytes = self.cur_bytes.saturating_sub(old.bytes_used);
                if self.by_key.get(&old.key) == Some(&vi) {
                    self.by_key.remove(&old.key);
                }
                self.free_indices.push(vi);
            }
        }
        self.tick = self.tick.wrapping_add(1);
        let entry = ChunkTokenMemoEntry {
            key,
            text: s.to_string().into_boxed_str(),
            ids: ids.to_vec(),
            bytes_used: need,
            tick: self.tick,
        };
        let slot_idx = if let Some(fi) = self.free_indices.pop() {
            self.entries[fi] = Some(entry);
            fi
        } else {
            let idx = self.entries.len();
            self.entries.push(Some(entry));
            idx
        };
        self.cur_bytes += need;
        self.by_key.insert(key, slot_idx);
    }
}

fn global_chunk_token_memo() -> &'static std::sync::Mutex<NaiziChunkTokenMemo> {
    static MEMO: std::sync::OnceLock<std::sync::Mutex<NaiziChunkTokenMemo>> = std::sync::OnceLock::new();
    MEMO.get_or_init(|| {
        let mb = std::env::var("NAIZI_TOKEN_MEMO_MB")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(24)
            .min(128);
        std::sync::Mutex::new(NaiziChunkTokenMemo::new(mb * 1024 * 1024))
    })
}

pub(crate) fn encode_text_chunked_fast(
    tokenizer: &tokenizers::Tokenizer,
    txt: &str,
    ids: &mut Vec<i32>,
) -> Result<()> {
    if txt.is_empty() {
        return Ok(());
    }
    if txt.len() <= TOKENIZE_CHUNK_BYTES {
        if txt.len() >= TOKEN_MEMO_MIN_BYTES {
            if let Ok(mut guard) = global_chunk_token_memo().lock() {
                if let Some(cached) = guard.get(txt) {
                    ids.extend_from_slice(&cached);
                    return Ok(());
                }
            }
        }
        let enc = tokenizer.encode_fast(txt, false).map_err(|e| anyhow::anyhow!("{}", e))?;
        let out: Vec<i32> = enc.get_ids().iter().map(|&x| x as i32).collect();
        if txt.len() >= TOKEN_MEMO_MIN_BYTES {
            if let Ok(mut guard) = global_chunk_token_memo().lock() {
                guard.insert(txt, &out);
            }
        }
        ids.extend_from_slice(&out);
        return Ok(());
    }
    let bytes = txt.as_bytes();
    let mut slices: Vec<&str> = Vec::with_capacity((bytes.len() / TOKENIZE_CHUNK_BYTES) + 2);
    let mut start = 0usize;
    while start < bytes.len() {
        let rem = bytes.len() - start;
        if rem <= TOKENIZE_CHUNK_BYTES {
            slices.push(&txt[start..]);
            break;
        }
        let target = start + TOKENIZE_CHUNK_BYTES;
        let mut cut = None;
        // Prefer cutting right after a newline (and any contiguous \r/\n run) inside [start, target].
        if let Some(rel_nl) = bytes[start..target].iter().rposition(|&b| b == b'\n') {
            let mut pos = start + rel_nl + 1;
            while pos < bytes.len() && (bytes[pos] == b'\r' || bytes[pos] == b'\n') {
                pos += 1;
            }
            if pos > start {
                cut = Some(pos);
            }
        }
        // Fallback for giant single-line payloads: cut BEFORE last ASCII whitespace so BPE word-leading
        // spaces stay attached to the next token (matching single-shot tokenization). If a >32 KiB span
        // has neither newlines nor ASCII whitespace (e.g., minified single-line JSON or Base64), extend
        // forward to the next safe newline/whitespace boundary (or end) so we never split mid-token!
        let end = match cut {
            Some(c) => c,
            None => {
                if let Some(rel_ws) = bytes[start..target]
                    .iter()
                    .rposition(|&b| b == b' ' || b == b'\t')
                {
                    let pos = start + rel_ws;
                    if pos > start {
                        pos
                    } else {
                        bytes[target..]
                            .iter()
                            .position(|&b| b == b'\n' || b == b' ' || b == b'\t')
                            .map(|rel| {
                                let p = target + rel;
                                if bytes[p] == b'\n' { p + 1 } else { p }
                            })
                            .unwrap_or(bytes.len())
                    }
                } else {
                    bytes[target..]
                        .iter()
                        .position(|&b| b == b'\n' || b == b' ' || b == b'\t')
                        .map(|rel| {
                            let p = target + rel;
                            if bytes[p] == b'\n' { p + 1 } else { p }
                        })
                        .unwrap_or(bytes.len())
                }
            }
        };
        slices.push(&txt[start..end]);
        start = end;
    }
    let mut resolved: Vec<Option<Vec<i32>>> = vec![None; slices.len()];
    let mut miss_indices: Vec<usize> = Vec::new();
    if let Ok(mut guard) = global_chunk_token_memo().lock() {
        for (i, &s) in slices.iter().enumerate() {
            if let Some(hit) = guard.get(s) {
                resolved[i] = Some(hit);
            } else {
                miss_indices.push(i);
            }
        }
    } else {
        miss_indices.extend(0..slices.len());
    }
    if !miss_indices.is_empty() {
        // Global RAII worker-slot semaphore: caps process-wide extra tokenizer OS threads at 16
        // and runs chunk 0 on the calling thread, gracefully falling back serially under high concurrency.
        const MAX_GLOBAL_TOK_WORKERS: usize = 16;
        static GLOBAL_TOK_WORKERS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        struct TokPermit(usize);
        impl Drop for TokPermit {
            fn drop(&mut self) {
                if self.0 > 0 {
                    GLOBAL_TOK_WORKERS.fetch_sub(self.0, std::sync::atomic::Ordering::AcqRel);
                }
            }
        }
        let want_extra = if miss_indices.len() <= 2 {
            0
        } else {
            miss_indices.len().min(12).saturating_sub(1)
        };
        let mut granted = 0usize;
        if want_extra > 0 {
            let mut cur = GLOBAL_TOK_WORKERS.load(std::sync::atomic::Ordering::Acquire);
            loop {
                let avail = MAX_GLOBAL_TOK_WORKERS.saturating_sub(cur);
                let take = want_extra.min(avail);
                if take == 0 {
                    break;
                }
                match GLOBAL_TOK_WORKERS.compare_exchange_weak(
                    cur,
                    cur + take,
                    std::sync::atomic::Ordering::AcqRel,
                    std::sync::atomic::Ordering::Acquire,
                ) {
                    Ok(_) => {
                        granted = take;
                        break;
                    }
                    Err(actual) => cur = actual,
                }
            }
        }
        let _permit = TokPermit(granted);
        let computed: Vec<(usize, Vec<i32>)> = if granted == 0 {
            let mut out = Vec::with_capacity(miss_indices.len());
            for &mi in &miss_indices {
                let enc = tokenizer.encode_fast(slices[mi], false).map_err(|e| anyhow::anyhow!("{}", e))?;
                out.push((mi, enc.get_ids().iter().map(|&x| x as i32).collect()));
            }
            out
        } else {
            let n_workers = granted + 1;
            let per = (miss_indices.len() + n_workers - 1) / n_workers;
            let chunks: Vec<&[usize]> = miss_indices.chunks(per).collect();
            let slices_ref: &[&str] = &slices;
            let worker_res: Vec<Result<Vec<(usize, Vec<i32>)>>> = std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(chunks.len().saturating_sub(1));
                for chunk in chunks.iter().skip(1) {
                    handles.push(scope.spawn(move || -> Result<Vec<(usize, Vec<i32>)>> {
                        let mut local = Vec::with_capacity(chunk.len());
                        for &mi in *chunk {
                            let enc = tokenizer.encode_fast(slices_ref[mi], false).map_err(|e| anyhow::anyhow!("{}", e))?;
                            local.push((mi, enc.get_ids().iter().map(|&x| x as i32).collect()));
                        }
                        Ok(local)
                    }));
                }
                let first_res: Result<Vec<(usize, Vec<i32>)>> = (|| {
                    let mut local = Vec::with_capacity(chunks[0].len());
                    for &mi in chunks[0] {
                        let enc = tokenizer.encode_fast(slices_ref[mi], false).map_err(|e| anyhow::anyhow!("{}", e))?;
                        local.push((mi, enc.get_ids().iter().map(|&x| x as i32).collect()));
                    }
                    Ok(local)
                })();
                let mut out = Vec::with_capacity(chunks.len());
                out.push(first_res);
                for h in handles {
                    out.push(h.join().unwrap_or_else(|_| Err(anyhow::anyhow!("tokenizer worker panicked"))));
                }
                out
            });
            let mut flat = Vec::with_capacity(miss_indices.len());
            for r in worker_res {
                flat.extend(r?);
            }
            flat
        };
        if let Ok(mut guard) = global_chunk_token_memo().lock() {
            for (mi, toks) in &computed {
                guard.insert(slices[*mi], toks);
            }
        }
        for (mi, toks) in computed {
            resolved[mi] = Some(toks);
        }
    }

    let total_new: usize = resolved.iter().filter_map(|v| v.as_ref()).map(|v| v.len()).sum();
    ids.reserve(total_new);
    for r in resolved {
        if let Some(v) = r {
            ids.extend_from_slice(&v);
        }
    }
    Ok(())
}

pub(crate) fn push_tokenized_with_images(
    tokenizer: &tokenizers::Tokenizer,
    txt: &str,
    image_token_id: i32,
    prepared: &[naizi_vision::PreparedImage],
    img_cursor: &mut usize,
    ids: &mut Vec<i32>,
    spans_out: &mut Vec<(usize, naizi_vision::PreparedImage)>,
) -> Result<()> {
    if !txt.contains(IMG_SENTINEL) {
        return encode_text_chunked_fast(tokenizer, txt, ids);
    }
    let parts: Vec<&str> = txt.split(IMG_SENTINEL).collect();
    for (pi, part) in parts.iter().enumerate() {
        if !part.is_empty() {
            encode_text_chunked_fast(tokenizer, part, ids)?;
        }
        if pi + 1 < parts.len() {
            let idx = *img_cursor;
            if idx >= prepared.len() {
                anyhow::bail!("Image placeholder count exceeds prepared images ({})", prepared.len());
            }
            *img_cursor += 1;
            let pimg = prepared[idx].clone();
            let n_toks = pimg.total_llm_tokens();
            let span_start = ids.len();
            ids.resize(span_start + n_toks, image_token_id);
            spans_out.push((span_start, pimg));
        }
    }
    Ok(())
}

/// Parse a `NAIZI_DEFAULT_REASONING_EFFORT` string/int into DeepSeek-V4.1's `[1, 100]` effort scale.
pub(crate) fn parse_reasoning_effort_str(s: &str, fallback: u8) -> u8 {
    match s.trim().to_ascii_lowercase().as_str() {
        "minimal" | "low" => 50,
        "medium" | "high" | "none" => 75,
        "xhigh" | "max" => 100,
        "" => fallback,
        other => other.parse::<u64>().map(|v| v.clamp(1, 100) as u8).unwrap_or(fallback),
    }
}

/// Default in-template `Reasoning Effort` `[1, 100]` when a request omits `reasoning_effort`
/// (`NAIZI_DEFAULT_REASONING_EFFORT`, default `75`; set e.g. `50` to prevent open-ended overthinking).
pub(crate) fn default_reasoning_effort_budget() -> u8 {
    static DEFAULT_EFFORT: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *DEFAULT_EFFORT.get_or_init(|| {
        std::env::var("NAIZI_DEFAULT_REASONING_EFFORT")
            .ok()
            .map(|v| parse_reasoning_effort_str(&v, 75))
            .unwrap_or(75)
    })
}

/// Map DeepSeek-V4.1 `reasoning_effort` (string or int 1..=100) to the official upstream
/// `encoding/encoding.py` in-template budget `[1, 100]` (`low -> 50`, `medium/high -> 75`, `max -> 100`).
pub(crate) fn map_reasoning_effort_budget(effort: Option<&Value>) -> u8 {
    let fallback = default_reasoning_effort_budget();
    match effort {
        Some(Value::Number(n)) => n.as_u64().map(|v| v.clamp(1, 100) as u8).unwrap_or(fallback),
        Some(Value::String(s)) => parse_reasoning_effort_str(s, fallback),
        _ => fallback,
    }
}

pub(crate) fn format_deepseek_chat_tokens(
    tokenizer: &tokenizers::Tokenizer,
    bos_id: i32,
    eos_id: i32,
    image_token_id: i32,
    messages: &[ChatMessage],
    prepared_images: &[naizi_vision::PreparedImage],
    tools: Option<&Value>,
    tool_choice: Option<&Value>,
    response_format: Option<&Value>,
    enable_thinking: bool,
) -> Result<(Vec<i32>, Option<usize>, Vec<(usize, naizi_vision::PreparedImage)>)> {
    format_deepseek_chat_tokens_with_effort(
        tokenizer,
        bos_id,
        eos_id,
        image_token_id,
        messages,
        prepared_images,
        tools,
        tool_choice,
        response_format,
        enable_thinking,
        default_reasoning_effort_budget(),
    )
}

const NO_TOOLS_RUNTIME_NOTE: &str = "[Runtime Environment: No tools are provided for this API request. Do NOT call any tools or output any DSML (`<｜DSML｜ calls>`, `<｜DSML｜ invoke>`) or `<tool_call>` markup; answer the user directly in plain text or markdown.]";

fn no_tools_guard_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("NAIZI_NO_TOOLS_GUARD")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true)
    })
}

/// Detect whether a request with omitted `tools` carries tool/execution-agent directives in its
/// system/developer prompt or prior tool-call history. Ordinary chat/QA/benchmark prompts without
/// tool cues return `false` so their prompt tokens and prefix caches remain 100% untouched.
pub(crate) fn prompt_implies_tool_execution(messages: &[ChatMessage]) -> bool {
    const ASCII_CUES: &[&str] = &[
        "dsml",
        "<tool_call",
        "function_calls",
        "tool_use",
        "tool_call",
        "pwsh",
        "powershell",
        "bash",
        "shell",
        "terminal",
        "workspace",
        "workdir",
        "command",
        "execute",
        "glob",
        "grep",
        "read_file",
        "write_file",
        "edit_file",
        "run_command",
        "coding agent",
        "agent",
        "tools",
        "tool ",
        "tool.",
        "tool,",
        "tool:",
    ];
    const CJK_CUES: &[&str] = &["工具", "终端", "工作区", "命令", "执行", "调用"];
    for m in messages {
        if m.role == "tool" || m.tool_calls.as_ref().map_or(false, |v| !v.is_null()) {
            return true;
        }
        if m.role == "system" || m.role == "developer" {
            let t = extract_content_text_and_images(&m.content, None);
            if t.is_empty() {
                continue;
            }
            let lower = t.to_ascii_lowercase();
            if ASCII_CUES.iter().any(|k| lower.contains(k)) || CJK_CUES.iter().any(|k| t.contains(k)) {
                return true;
            }
        }
    }
    false
}

pub(crate) fn format_deepseek_chat_tokens_with_effort(
    tokenizer: &tokenizers::Tokenizer,
    bos_id: i32,
    eos_id: i32,
    image_token_id: i32,
    messages: &[ChatMessage],
    prepared_images: &[naizi_vision::PreparedImage],
    tools: Option<&Value>,
    tool_choice: Option<&Value>,
    response_format: Option<&Value>,
    enable_thinking: bool,
    effort_budget: u8,
) -> Result<(Vec<i32>, Option<usize>, Vec<(usize, naizi_vision::PreparedImage)>)> {
    if messages.is_empty() {
        anyhow::bail!("messages must not be empty");
    }
    let mut ids = Vec::with_capacity(256 + prepared_images.len() * 512);
    let mut spans_out: Vec<(usize, naizi_vision::PreparedImage)> = Vec::with_capacity(prepared_images.len());
    let mut img_cursor = 0usize;
    ids.push(bos_id);

    let mut sys_parts: Vec<String> = Vec::new();
    for m in messages {
        if m.role == "system" || m.role == "developer" {
            let t = extract_content_text_and_images(&m.content, None);
            if !t.is_empty() {
                sys_parts.push(t);
            }
        }
    }
    let tc_is_none = tool_choice
        .map(|v| {
            v.as_str().map(|s| s.eq_ignore_ascii_case("none")).unwrap_or(false)
                || v.get("type").and_then(|t| t.as_str()).map(|s| s.eq_ignore_ascii_case("none")).unwrap_or(false)
        })
        .unwrap_or(false);
    let non_empty_tools = tools.and_then(|ts| ts.as_array().filter(|a| !a.is_empty()).map(|_| ts));
    let mut turn_tool_directive: Option<String> = None;
    if tc_is_none && non_empty_tools.is_none() {
        sys_parts.push("Tool calling is DISABLED for this turn. Do NOT call any tools or output any `<tool_call>` or DSML tags; answer the user directly in plain text.".to_string());
    } else if let Some(ts) = non_empty_tools {
        // Keep the system Tools block 100% invariant across turns (even when tool_choice switches
        // between "auto", "required", named tool, and "none") so KV prefix caches hit 100%!
        let last_is_tool = messages
            .last()
            .map(|m| {
                m.role == "tool"
                    || m.content
                        .as_array()
                        .map(|blocks| blocks.iter().any(|b| b.get("type").and_then(|t| t.as_str()) == Some("tool_result")))
                        .unwrap_or(false)
            })
            .unwrap_or(false);
        if !tc_is_none {
            if let Some(tc) = tool_choice {
                let tc_type = tc.get("type").and_then(|t| t.as_str()).unwrap_or("");
                if (tc.as_str() == Some("required") || tc_type.eq_ignore_ascii_case("any")) && !last_is_tool {
                    turn_tool_directive = Some("\n\n[Note: You MUST call at least one declared tool now.]".to_string());
                } else if let Some(fn_name) = tc
                    .get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(|n| n.as_str())
                    .or_else(|| if tc_type.eq_ignore_ascii_case("tool") { tc.get("name").and_then(|n| n.as_str()) } else { None })
                {
                    if !last_is_tool {
                        turn_tool_directive = Some(format!("\n\n[Note: You MUST call the tool `{}` now.]", fn_name));
                    }
                }
            }
        }
        // Use ONLY DeepSeek-V4.1's native DSML syntax (never dual-format `<tool_call>` JSON) so multi-turn
        // coding agents never suffer JSON-vs-DSML split-brain or JSON-escaping failures on Windows/shell strings.
        sys_parts.push(format!(
            "You have access to the following tools:\nTo call a tool, use ONLY a tool name declared in Tools below (never invent a tool name like \"tool_call\"), using native DSML format:\n<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"DECLARED_TOOL_NAME\">\n<｜DSML｜parameter name=\"PARAM\" string=\"true\">VALUE</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜function_calls>\nSet string=\"true\" for string parameters and string=\"false\" for JSON numbers, booleans, arrays, or objects. When `<tool_response>` results are provided, use them to complete the task or call the next needed tool.\nTools:\n{}",
            serde_json::to_string(ts).unwrap_or_default()
        ));
    } else if no_tools_guard_enabled() && (tools.is_some() || prompt_implies_tool_execution(messages)) {
        // Explicit `tools: []` or coding-agent system prompts without declared `tools`: clarify at the
        // prompt layer so DeepSeek-V4.1 answers directly in plain text/markdown instead of emitting raw DSML.
        sys_parts.push(NO_TOOLS_RUNTIME_NOTE.to_string());
    }
    if let Some(rf) = response_format {
        let rtype = rf.get("type").and_then(|v| v.as_str()).unwrap_or("");
        if rtype == "json_object" {
            sys_parts.push("You MUST respond with a single valid JSON object only. Do not include markdown fences or extra prose.".to_string());
        } else if rtype == "json_schema" {
            let schema = rf.get("json_schema").map(|s| serde_json::to_string(s).unwrap_or_default()).unwrap_or_default();
            sys_parts.push(format!("You MUST respond with valid JSON matching this schema only (no markdown fences or extra prose):\n{}", schema));
        }
    }
    let mut shared_prefix_len: Option<usize> = None;
    let has_sys = !sys_parts.is_empty();
    if enable_thinking || has_sys {
        ids.push(TOK_SYSTEM);
        let mut sys_body = String::new();
        if enable_thinking {
            let b = effort_budget.clamp(1, 100);
            sys_body.push_str(&format!(
                "Reasoning Effort: {} (range 1-100, the higher the value, the more thorough the reasoning)\n\n",
                b
            ));
        }
        if has_sys {
            sys_body.push_str(&sys_parts.join("\n\n"));
        }
        if !sys_body.is_empty() {
            push_tokenized_with_images(tokenizer, &sys_body, image_token_id, prepared_images, &mut img_cursor, &mut ids, &mut spans_out)?;
        }
        // Record pure-text system prefix checkpoint even on multimodal requests (when no image appeared in system prompt),
        // enabling L2/L3 pre-image text prefix reuse across image swaps.
        if img_cursor == 0 && ids.len() >= 128 {
            shared_prefix_len = Some(ids.len() & !127);
        }
    }

    let mut mi = 0usize;
    let mut single_turn_doc_cp: Option<usize> = None;
    let mut saw_assistant_or_tool = false;
    while mi < messages.len() {
        let m = &messages[mi];
        match m.role.as_str() {
            "system" | "developer" => {
                mi += 1;
            }
            "user" => {
                ids.push(TOK_USER);
                let txt = naizi_guard::neutralize_injected_control_tokens(
                    &extract_content_text_and_images(&m.content, None),
                );
                // Generic Long-Document Q&A / RAG Shared-Prefix Checkpoint:
                // For long text-only user turns (>= 16 KiB) with a paragraph break (`\n\n`) near the tail
                // separating a reusable document/table from a short question, snapshot the exact even-aligned
                // document prefix so follow-up queries over the same document hit 99%+ CoW KV cache!
                let mut split_doc_at: Option<usize> = None;
                if prepared_images.is_empty() && txt.len() >= 16 * 1024 && !txt.contains(IMG_SENTINEL) {
                    let mut search_lo = txt.len().saturating_sub(2048);
                    while search_lo < txt.len() && !txt.is_char_boundary(search_lo) {
                        search_lo += 1;
                    }
                    let mut search_hi = txt.len().saturating_sub(8);
                    while search_hi > search_lo && !txt.is_char_boundary(search_hi) {
                        search_hi -= 1;
                    }
                    if search_hi > search_lo {
                        if let Some(rel) = txt[search_lo..search_hi].rfind("\n\n") {
                            let mut pos = search_lo + rel + 2;
                            while pos < txt.len() && matches!(txt.as_bytes()[pos], b'\r' | b'\n') {
                                pos += 1;
                            }
                            if pos >= 8192 && pos < txt.len() && txt.is_char_boundary(pos) {
                                split_doc_at = Some(pos);
                            }
                        }
                    }
                }
                if let Some(pos) = split_doc_at {
                    push_tokenized_with_images(tokenizer, &txt[..pos], image_token_id, prepared_images, &mut img_cursor, &mut ids, &mut spans_out)?;
                    let doc_cp = ids.len() & !127;
                    if doc_cp >= 128 {
                        shared_prefix_len = Some(shared_prefix_len.map_or(doc_cp, |old| old.max(doc_cp)));
                        if !saw_assistant_or_tool {
                            single_turn_doc_cp = Some(doc_cp);
                        }
                    }
                    push_tokenized_with_images(tokenizer, &txt[pos..], image_token_id, prepared_images, &mut img_cursor, &mut ids, &mut spans_out)?;
                } else {
                    push_tokenized_with_images(tokenizer, &txt, image_token_id, prepared_images, &mut img_cursor, &mut ids, &mut spans_out)?;
                }
                mi += 1;
            }
            "tool" => {
                saw_assistant_or_tool = true;
                single_turn_doc_cp = None;
                //Group consecutive tool responses into a single <｜User｜> turn so parallel tool_calls match cleanly!
                ids.push(TOK_USER);
                let mut combined = String::new();
                while mi < messages.len() && messages[mi].role == "tool" {
                    let tm = &messages[mi];
                    let name = tm.name.as_deref().or(tm.tool_call_id.as_deref()).unwrap_or("tool");
                    if !combined.is_empty() {
                        combined.push('\n');
                    }
                    let safe_tool_body = naizi_guard::neutralize_injected_control_tokens(
                        &extract_content_text_and_images(&tm.content, None),
                    );
                    combined.push_str(&format!(
                        "<tool_response name=\"{}\">\n{}\n</tool_response>",
                        name,
                        safe_tool_body
                    ));
                    mi += 1;
                }
                push_tokenized_with_images(tokenizer, &combined, image_token_id, prepared_images, &mut img_cursor, &mut ids, &mut spans_out)?;
            }
            "assistant" => {
                saw_assistant_or_tool = true;
                single_turn_doc_cp = None;
                if prepared_images.is_empty() && ids.len() >= 128 {
                    let pre_asst_cp = ids.len() & !127;
                    if pre_asst_cp >= 128 {
                        shared_prefix_len = Some(shared_prefix_len.map_or(pre_asst_cp, |old| old.max(pre_asst_cp)));
                    }
                }
                ids.push(TOK_ASSISTANT);
                let emit_hist_think_end = std::env::var("NAIZI_HISTORY_THINK_END")
                    .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
                    .unwrap_or(true);
                if emit_hist_think_end {
                    ids.push(TOK_THINK_END); //Exact match to DeepSeek-V4.1 Turn-1 token stream -> 100% KV prefix hit!
                }
                let mut txt = extract_content_text_and_images(&m.content, None);
                if let Some(tc) = &m.tool_calls {
                    if let Some(arr) = tc.as_array() {
                        if !arr.is_empty() {
                            // Literal-safe contiguous DSML re-encoding: neutralize injected control tokens inside
                            // every parameter value before appending onto `txt` so cross-boundary BPE merges stay exact.
                            if !txt.is_empty() {
                                txt.push('\n');
                            }
                            txt.push_str("<｜DSML｜function_calls>\n");
                            for item in arr {
                                let fn_obj = item.get("function").unwrap_or(item);
                                let name = fn_obj.get("name").and_then(|v| v.as_str()).unwrap_or("unknown");
                                let args_val = match fn_obj.get("arguments") {
                                    Some(Value::String(s)) => serde_json::from_str::<Value>(s).unwrap_or_else(|_| Value::String(s.clone())),
                                    Some(other) => other.clone(),
                                    None => json!({}),
                                };
                                txt.push_str(&format_dsml_invoke(name, &args_val));
                                txt.push('\n');
                            }
                            txt.push_str("</｜DSML｜function_calls>");
                        }
                    } else if !tc.is_null() {
                        let fn_obj = tc.get("function").unwrap_or(tc);
                        let name = fn_obj.get("name").and_then(|v| v.as_str()).unwrap_or("unknown");
                        let args_val = match fn_obj.get("arguments") {
                            Some(Value::String(s)) => serde_json::from_str::<Value>(s).unwrap_or_else(|_| Value::String(s.clone())),
                            Some(other) => other.clone(),
                            None => json!({}),
                        };
                        if !txt.is_empty() {
                            txt.push('\n');
                        }
                        txt.push_str("<｜DSML｜function_calls>\n");
                        txt.push_str(&format_dsml_invoke(name, &args_val));
                        txt.push_str("\n</｜DSML｜function_calls>");
                    }
                }
                if !txt.is_empty() {
                    push_tokenized_with_images(tokenizer, &txt, image_token_id, prepared_images, &mut img_cursor, &mut ids, &mut spans_out)?;
                }
                ids.push(eos_id);
                mi += 1;
            }
            _ => {
                mi += 1;
            }
        }
    }

    // Checkpoint multi-turn history (both thinking & non-thinking!) and Turn-1 thinking+tools
    // right before the final assistant turn so Turn N+1 hits 95%+ KV prefix cache even when
    // tool-call arguments re-serialize in canonical key order or thinking strips `<think>`.
    if (saw_assistant_or_tool || (enable_thinking && non_empty_tools.is_some()))
        && single_turn_doc_cp.is_none()
        && prepared_images.is_empty()
        && ids.len() >= 128
    {
        let pre_asst_cp = ids.len() & !127;
        if pre_asst_cp >= 128 {
            shared_prefix_len = Some(shared_prefix_len.map_or(pre_asst_cp, |old| old.max(pre_asst_cp)));
        }
    }

    // Append turn-level tool_choice directives AFTER conversation history so the entire
    // system + Tools + history KV prefix cache remains 100% intact across turns!
    if tc_is_none && non_empty_tools.is_some() {
        let note = "\n\n[Note: Tool calling is DISABLED for this turn. Do NOT call any tools or output any `<tool_call>` or DSML tags; answer directly in plain text.]";
        if let Ok(enc) = tokenizer.encode(note, false) {
            ids.extend(enc.get_ids().iter().map(|&id| id as i32));
        }
    } else if let Some(ref directive) = turn_tool_directive {
        if let Ok(enc) = tokenizer.encode(directive.as_str(), false) {
            ids.extend(enc.get_ids().iter().map(|&id| id as i32));
        }
    }

    ids.push(TOK_ASSISTANT);
    if enable_thinking {
        ids.push(TOK_THINK_START);
    } else {
        ids.push(TOK_THINK_END);
    }
    Ok((ids, shared_prefix_len, spans_out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parse_image_url_classifies_data_http_and_base64() {
        assert!(matches!(parse_image_url_str("data:image/png;base64,AAAA"), Some(naizi_vision::ImageSource::DataUrl(_))));
        assert!(matches!(parse_image_url_str("https://example.com/a.png"), Some(naizi_vision::ImageSource::HttpUrl(_))));
        assert!(matches!(parse_image_url_str("iVBORw0KGgo="), Some(naizi_vision::ImageSource::Base64(_))));
        assert!(parse_image_url_str("   ").is_none());
    }

    #[test]
    fn extract_content_collects_multi_image_sentinels_in_order() {
        let v = json!([
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA="}},
            {"type": "text", "text": " and "},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,BBB="}}
        ]);
        let mut imgs = Vec::new();
        let text = extract_content_text_and_images(&v, Some(&mut imgs));
        assert_eq!(imgs.len(), 2);
        assert_eq!(text.matches(IMG_SENTINEL).count(), 2);
    }

    #[test]
    fn chunked_encode_fast_matches_single_shot_across_multi_chunk_text() {
        let json = r#"{
            "version": "1.0",
            "model": {
                "type": "WordLevel",
                "vocab": {"<unk>":0,"hello":1,"world":2,"naizi":3,"gb10":4},
                "unk_token": "<unk>"
            },
            "pre_tokenizer": {"type": "Whitespace"}
        }"#;
        let tok = tokenizers::Tokenizer::from_bytes(json.as_bytes()).unwrap();
        let line = "hello world naizi gb10\n";
        let big = line.repeat(2400); // > 50 KiB -> forces multiple 32 KiB chunks
        assert!(big.len() > TOKENIZE_CHUNK_BYTES);
        let ref_ids: Vec<i32> = tok.encode(big.as_str(), false).unwrap().get_ids().iter().map(|&x| x as i32).collect();
        let mut chunked_ids = Vec::new();
        encode_text_chunked_fast(&tok, &big, &mut chunked_ids).unwrap();
        assert_eq!(chunked_ids, ref_ids);

        // Single-line minified JSON (>40 KiB, zero newlines, zero spaces): must stay bit-exact with scalar encode!
        let minified = "{\"k\":\"hello_world_naizi_gb10\"},".repeat(1600);
        assert!(minified.len() > TOKENIZE_CHUNK_BYTES);
        let ref_min: Vec<i32> = tok.encode(minified.as_str(), false).unwrap().get_ids().iter().map(|&x| x as i32).collect();
        let mut chunked_min = Vec::new();
        encode_text_chunked_fast(&tok, &minified, &mut chunked_min).unwrap();
        assert_eq!(chunked_min, ref_min);
    }

    #[test]
    fn reasoning_effort_budget_maps_official_strings_and_ints() {
        assert_eq!(map_reasoning_effort_budget(Some(&json!("low"))), 50);
        assert_eq!(map_reasoning_effort_budget(Some(&json!("minimal"))), 50);
        assert_eq!(map_reasoning_effort_budget(Some(&json!("medium"))), 75);
        assert_eq!(map_reasoning_effort_budget(Some(&json!("high"))), 75);
        assert_eq!(map_reasoning_effort_budget(Some(&json!("xhigh"))), 100);
        assert_eq!(map_reasoning_effort_budget(Some(&json!(""))), 75);
        assert_eq!(map_reasoning_effort_budget(Some(&json!("max"))), 100);
        assert_eq!(map_reasoning_effort_budget(Some(&json!(25))), 25);
        assert_eq!(map_reasoning_effort_budget(Some(&json!(999))), 100);
        assert_eq!(map_reasoning_effort_budget(None), default_reasoning_effort_budget());
        assert_eq!(parse_reasoning_effort_str("50", 75), 50);
        assert_eq!(parse_reasoning_effort_str("low", 75), 50);
        assert_eq!(parse_reasoning_effort_str("", 50), 50);
    }

    #[test]
    fn long_doc_user_prompt_sets_exact_bpe_shared_prefix_checkpoint() {
        let json = r#"{
            "version": "1.0",
            "model": {
                "type": "WordLevel",
                "vocab": {"<unk>":0,"foo":1,"bar":2,"naizi":3,"gb10":4},
                "unk_token": "<unk>"
            },
            "pre_tokenizer": {"type": "Whitespace"}
        }"#;
        let tok = tokenizers::Tokenizer::from_bytes(json.as_bytes()).unwrap();
        let doc = "foo bar naizi gb10\n".repeat(1000); // 19 KiB document
        let q1 = format!("{}\n\nfoo bar naizi gb10 foo", doc);
        let q2 = format!("{}\n\nbar foo gb10 naizi bar", doc);
        let m1 = vec![ChatMessage { role: "user".into(), content: json!(q1), name: None, tool_call_id: None, tool_calls: None }];
        let m2 = vec![ChatMessage { role: "user".into(), content: json!(q2), name: None, tool_call_id: None, tool_calls: None }];
        let (ids1, cp1, _) = format_deepseek_chat_tokens(&tok, 0, 1, 2, &m1, &[], None, None, None, true).unwrap();
        let (ids2, cp2, _) = format_deepseek_chat_tokens(&tok, 0, 1, 2, &m2, &[], None, None, None, true).unwrap();
        let cp = cp1.expect("expected long-doc shared prefix checkpoint");
        assert_eq!(cp1, cp2);
        assert_eq!(cp & 1, 0);
        assert!(cp >= 128 && cp < ids1.len() - 4);
        assert_eq!(ids1[..cp], ids2[..cp]);
    }

    #[test]
    fn long_chinese_doc_user_prompt_snaps_utf8_boundaries_without_panic() {
        let json = r#"{
            "version": "1.0",
            "model": {
                "type": "WordLevel",
                "vocab": {"<unk>":0,"测试":1,"问题":2,"内容":3},
                "unk_token": "<unk>"
            },
            "pre_tokenizer": {"type": "Whitespace"}
        }"#;
        let tok = tokenizers::Tokenizer::from_bytes(json.as_bytes()).unwrap();
        let mut doc = String::new();
        for _ in 0..2400 {
            doc.push_str("测试 内容 ");
        }
        doc.push_str("\n\n问题是什么？");
        assert!(doc.len() >= 16 * 1024);
        let msgs = vec![ChatMessage { role: "user".into(), content: json!(doc), name: None, tool_call_id: None, tool_calls: None }];
        let (ids, cp, _) = format_deepseek_chat_tokens(&tok, 0, 1, 2, &msgs, &[], None, None, None, false).unwrap();
        let cp = cp.expect("expected valid UTF-8 Chinese shared prefix checkpoint");
        assert_eq!(cp & 1, 0);
        assert!(cp >= 128 && cp < ids.len());
    }

    #[test]
    fn format_dsml_invoke_serializes_typed_parameters_verbatim() {
        let args = json!({
            "command": r#"Get-ChildItem -LiteralPath 'D:\My Dev\HyattToken'"#,
            "timeoutMs": 180000
        });
        let dsml = format_dsml_invoke("pwsh", &args);
        assert!(dsml.starts_with("<｜DSML｜invoke name=\"pwsh\">\n"));
        assert!(dsml.contains("<｜DSML｜parameter name=\"command\" string=\"true\">Get-ChildItem -LiteralPath 'D:\\My Dev\\HyattToken'</｜DSML｜parameter>"));
        assert!(dsml.contains("<｜DSML｜parameter name=\"timeoutMs\" string=\"false\">180000</｜DSML｜parameter>"));
        assert!(dsml.ends_with("</｜DSML｜invoke>"));
    }

    #[test]
    fn format_dsml_invoke_emits_pure_native_dsml_without_tool_call_conflict() {
        let dsml = format_dsml_invoke(
            "pwsh",
            &json!({"command": "pytest -q", "timeoutMs": 180000}),
        );
        assert!(dsml.starts_with("<｜DSML｜invoke name=\"pwsh\">"));
        assert!(dsml.contains("<｜DSML｜parameter name=\"command\" string=\"true\">pytest -q</｜DSML｜parameter>"));
        assert!(dsml.contains("<｜DSML｜parameter name=\"timeoutMs\" string=\"false\">180000</｜DSML｜parameter>"));
        assert!(dsml.ends_with("</｜DSML｜invoke>"));
        assert!(!dsml.contains("<tool_call>"));

        // Anthropic `tool_use` content block also serializes as native DSML
        let tu = json!([{"type": "tool_use", "id": "toolu_1", "name": "pwsh", "input": {"command": "dir"}}]);
        let rendered = extract_content_text_and_images(&tu, None);
        assert!(rendered.contains("<｜DSML｜function_calls>"));
        assert!(rendered.contains("<｜DSML｜invoke name=\"pwsh\">"));
        assert!(!rendered.contains("<tool_call>"));
    }

    #[test]
    fn no_tools_guard_targets_empty_tools_and_agent_prompts_without_touching_plain_chat() {
        let plain = vec![
            ChatMessage { role: "system".into(), content: json!("You are a helpful math tutor."), name: None, tool_call_id: None, tool_calls: None },
            ChatMessage { role: "user".into(), content: json!("What is 17 * 23?"), name: None, tool_call_id: None, tool_calls: None },
        ];
        assert!(!prompt_implies_tool_execution(&plain));

        let agent = vec![
            ChatMessage { role: "system".into(), content: json!("You are a coding agent with pwsh and glob tools."), name: None, tool_call_id: None, tool_calls: None },
            ChatMessage { role: "user".into(), content: json!("Run final checks."), name: None, tool_call_id: None, tool_calls: None },
        ];
        assert!(prompt_implies_tool_execution(&agent));

        let cjk_agent = vec![
            ChatMessage { role: "system".into(), content: json!("你负责检查工作区代码并执行命令汇报结果。"), name: None, tool_call_id: None, tool_calls: None },
            ChatMessage { role: "user".into(), content: json!("开始检查。"), name: None, tool_call_id: None, tool_calls: None },
        ];
        assert!(prompt_implies_tool_execution(&cjk_agent));
    }

    #[test]
    fn multi_turn_tool_choice_switches_preserve_system_prefix_and_advance_checkpoint() {
        let json = r#"{
            "version": "1.0",
            "model": {
                "type": "WordLevel",
                "vocab": {"<unk>":0,"sys":1,"usr":2,"tool":3,"ans":4},
                "unk_token": "<unk>"
            },
            "pre_tokenizer": {"type": "Whitespace"}
        }"#;
        let tok = tokenizers::Tokenizer::from_bytes(json.as_bytes()).unwrap();
        let tools = json!([{"type": "function", "function": {"name": "pwsh", "parameters": {"type": "object"}}}]);
        let sys_txt = "sys ".repeat(200);
        let m1 = vec![
            ChatMessage { role: "system".into(), content: json!(sys_txt), name: None, tool_call_id: None, tool_calls: None },
            ChatMessage { role: "user".into(), content: json!("usr ".repeat(160)), name: None, tool_call_id: None, tool_calls: None },
        ];
        let (ids_req, cp_req, _) = format_deepseek_chat_tokens(&tok, 0, 1, 2, &m1, &[], Some(&tools), Some(&json!("required")), None, false).unwrap();
        let (ids_none, cp_none, _) = format_deepseek_chat_tokens(&tok, 0, 1, 2, &m1, &[], Some(&tools), Some(&json!("none")), None, false).unwrap();
        let cp = cp_req.expect("system prefix checkpoint");
        assert_eq!(cp_req, cp_none);
        assert_eq!(ids_req[..cp], ids_none[..cp], "tool_choice switch must keep system+Tools prefix bit-identical!");

        // Turn 2 (non-thinking!) must advance checkpoint past Turn 1 + tool response
        let mut m2 = m1;
        m2.push(ChatMessage { role: "assistant".into(), content: json!(null), name: None, tool_call_id: None, tool_calls: Some(json!([{"id":"c1","type":"function","function":{"name":"pwsh","arguments":"{}"}}])) });
        m2.push(ChatMessage { role: "tool".into(), content: json!("tool ".repeat(160)), name: Some("pwsh".into()), tool_call_id: Some("c1".into()), tool_calls: None });
        let (_, cp2, _) = format_deepseek_chat_tokens(&tok, 0, 1, 2, &m2, &[], Some(&tools), Some(&json!("auto")), None, false).unwrap();
        assert!(cp2.unwrap_or(0) > cp, "multi-turn non-thinking agent must advance shared_prefix_len: {:?} vs {}", cp2, cp);
    }
}
