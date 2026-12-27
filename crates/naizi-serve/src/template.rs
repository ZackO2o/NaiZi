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

fn format_dsml_invoke(name: &str, args: &Value) -> String {
    let mut s = format!("<｜DSML｜invoke name=\"{}\">\n", name);
    if let Some(obj) = args.as_object() {
        for (k, v) in obj {
            let (is_str, raw_val) = match v {
                Value::String(sv) => (true, sv.clone()),
                other => (false, serde_json::to_string(other).unwrap_or_default()),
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
const TOKENIZE_CHUNK_BYTES: usize = 8 * 1024;

pub(crate) fn encode_text_chunked_fast(
    tokenizer: &tokenizers::Tokenizer,
    txt: &str,
    ids: &mut Vec<i32>,
) -> Result<()> {
    if txt.is_empty() {
        return Ok(());
    }
    if txt.len() <= TOKENIZE_CHUNK_BYTES {
        let enc = tokenizer.encode_fast(txt, false).map_err(|e| anyhow::anyhow!("{}", e))?;
        ids.extend(enc.get_ids().iter().map(|&x| x as i32));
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
    if slices.len() <= 2 {
        for s in slices {
            let enc = tokenizer.encode_fast(s, false).map_err(|e| anyhow::anyhow!("{}", e))?;
            ids.extend(enc.get_ids().iter().map(|&x| x as i32));
        }
        return Ok(());
    }
    // Global RAII worker-slot semaphore (PR #46.5): caps process-wide extra tokenizer OS threads at 16
    // and executes chunk 0 on the calling thread, gracefully falling back serially under high concurrency!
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
    let want_extra = slices.len().min(8).saturating_sub(1);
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
    if granted == 0 {
        for s in slices {
            let enc = tokenizer.encode_fast(s, false).map_err(|e| anyhow::anyhow!("{}", e))?;
            ids.extend(enc.get_ids().iter().map(|&x| x as i32));
        }
        return Ok(());
    }
    let n_workers = granted + 1;
    let per = (slices.len() + n_workers - 1) / n_workers;
    let chunks: Vec<&[&str]> = slices.chunks(per).collect();
    let mut results: Vec<Result<Vec<i32>>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(chunks.len().saturating_sub(1));
        for chunk in chunks.iter().skip(1) {
            handles.push(scope.spawn(move || -> Result<Vec<i32>> {
                let mut local = Vec::with_capacity(chunk.len() * (TOKENIZE_CHUNK_BYTES / 3));
                for &s in *chunk {
                    let enc = tokenizer.encode_fast(s, false).map_err(|e| anyhow::anyhow!("{}", e))?;
                    local.extend(enc.get_ids().iter().map(|&x| x as i32));
                }
                Ok(local)
            }));
        }
        // Run chunk 0 on the calling thread (saves 1 OS thread per request)
        let first_res: Result<Vec<i32>> = (|| {
            let mut local = Vec::with_capacity(chunks[0].len() * (TOKENIZE_CHUNK_BYTES / 3));
            for &s in chunks[0] {
                let enc = tokenizer.encode_fast(s, false).map_err(|e| anyhow::anyhow!("{}", e))?;
                local.extend(enc.get_ids().iter().map(|&x| x as i32));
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
    let total_new: usize = results.iter().filter_map(|r| r.as_ref().ok()).map(|v| v.len()).sum();
    ids.reserve(total_new);
    for r in results.drain(..) {
        ids.extend_from_slice(&r?);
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

/// Map DeepSeek-V4.1 `reasoning_effort` (string or int 1..=100) to the official upstream
/// `encoding/encoding.py` in-template budget `[1, 100]` (`low -> 50`, `medium/high -> 75`, `max -> 100`).
pub(crate) fn map_reasoning_effort_budget(effort: Option<&Value>) -> u8 {
    match effort {
        Some(Value::Number(n)) => n.as_u64().map(|v| v.clamp(1, 100) as u8).unwrap_or(75),
        Some(Value::String(s)) => match s.trim().to_ascii_lowercase().as_str() {
            "minimal" | "low" => 50,
            "medium" | "high" | "none" | "" => 75,
            "xhigh" | "max" => 100,
            other => other.parse::<u64>().map(|v| v.clamp(1, 100) as u8).unwrap_or(75),
        },
        _ => 75,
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
        75,
    )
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
    if let Some(ts) = tools {
        let tc_is_none = tool_choice
            .map(|v| {
                v.as_str().map(|s| s.eq_ignore_ascii_case("none")).unwrap_or(false)
                    || v.get("type").and_then(|t| t.as_str()).map(|s| s.eq_ignore_ascii_case("none")).unwrap_or(false)
            })
            .unwrap_or(false);
        if tc_is_none {
            sys_parts.push("Tool calling is DISABLED for this turn. Do NOT call any tools or output any `<tool_call>` or DSML tags; answer the user directly in plain text.".to_string());
        } else if let Some(arr) = ts.as_array() {
            if !arr.is_empty() {
                let mut tc_note = String::new();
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
                if let Some(tc) = tool_choice {
                    let tc_type = tc.get("type").and_then(|t| t.as_str()).unwrap_or("");
                    if (tc.as_str() == Some("required") || tc_type.eq_ignore_ascii_case("any")) && !last_is_tool {
                        tc_note = " You MUST call at least one tool now.".to_string();
                    } else if let Some(fn_name) = tc
                        .get("function")
                        .and_then(|f| f.get("name"))
                        .and_then(|n| n.as_str())
                        .or_else(|| if tc_type.eq_ignore_ascii_case("tool") { tc.get("name").and_then(|n| n.as_str()) } else { None })
                    {
                        if !last_is_tool {
                            tc_note = format!(" You MUST call the tool `{}` now.", fn_name);
                        }
                    }
                }
                sys_parts.push(format!(
                    "You have access to the following tools:{}\nTo call a tool, use ONLY a tool name declared in Tools below (never invent a tool name like \"tool_call\"), using native DSML format:\n<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"DECLARED_TOOL_NAME\">\n<｜DSML｜parameter name=\"PARAM\" string=\"true\">VALUE</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜function_calls>\nSet string=\"true\" for string parameters and string=\"false\" for JSON numbers, booleans, arrays, or objects. When `<tool_response>` results are provided, use them to complete the task or call the next needed tool.\nTools:\n{}",
                    tc_note,
                    serde_json::to_string(ts).unwrap_or_default()
                ));
            }
        }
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
        if prepared_images.is_empty() && ids.len() >= 256 {
            shared_prefix_len = Some(ids.len() & !127);
        }
    }

    let mut mi = 0usize;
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
                push_tokenized_with_images(tokenizer, &txt, image_token_id, prepared_images, &mut img_cursor, &mut ids, &mut spans_out)?;
                mi += 1;
            }
            "tool" => {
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
                ids.push(TOK_ASSISTANT);
                ids.push(TOK_THINK_END); //Exact match to DeepSeek-V4.1 Turn-1 token stream -> 100% KV prefix hit!
                let txt = extract_content_text_and_images(&m.content, None);
                if !txt.is_empty() {
                    push_tokenized_with_images(tokenizer, &txt, image_token_id, prepared_images, &mut img_cursor, &mut ids, &mut spans_out)?;
                }
                if let Some(tc) = &m.tool_calls {
                    if let Some(arr) = tc.as_array() {
                        if !arr.is_empty() {
                            // Literal-safe structural DSML re-encoding (PR #39):
                            // Encode structural DSML wrapper tags separately from parameter values and neutralize
                            // injected control/DSML look-alike tokens inside argument payloads!
                            let prefix = if txt.is_empty() { "<｜DSML｜function_calls>\n" } else { "\n<｜DSML｜function_calls>\n" };
                            encode_text_chunked_fast(tokenizer, prefix, &mut ids)?;
                            for item in arr {
                                let fn_obj = item.get("function").unwrap_or(item);
                                let name = fn_obj.get("name").and_then(|v| v.as_str()).unwrap_or("unknown");
                                let args_val = match fn_obj.get("arguments") {
                                    Some(Value::String(s)) => serde_json::from_str::<Value>(s).unwrap_or_else(|_| json!({})),
                                    Some(other) => other.clone(),
                                    None => json!({}),
                                };
                                encode_text_chunked_fast(tokenizer, &format!("<｜DSML｜invoke name=\"{}\">\n", name), &mut ids)?;
                                if let Some(obj) = args_val.as_object() {
                                    for (k, v) in obj {
                                        let (is_str, raw_val) = match v {
                                            Value::String(s) => (true, s.clone()),
                                            other => (false, serde_json::to_string(other).unwrap_or_default()),
                                        };
                                        let open_p = format!(
                                            "<｜DSML｜parameter name=\"{}\" string=\"{}\">",
                                            k,
                                            if is_str { "true" } else { "false" }
                                        );
                                        encode_text_chunked_fast(tokenizer, &open_p, &mut ids)?;
                                        let safe_val = naizi_guard::neutralize_injected_control_tokens(&raw_val);
                                        encode_text_chunked_fast(tokenizer, &safe_val, &mut ids)?;
                                        encode_text_chunked_fast(tokenizer, "</｜DSML｜parameter>\n", &mut ids)?;
                                    }
                                }
                                encode_text_chunked_fast(tokenizer, "</｜DSML｜invoke>\n", &mut ids)?;
                            }
                            encode_text_chunked_fast(tokenizer, "</｜DSML｜function_calls>", &mut ids)?;
                        }
                    } else if !tc.is_null() {
                        let fallback = format!("\n<tool_call>{}</tool_call>", tc);
                        encode_text_chunked_fast(tokenizer, &fallback, &mut ids)?;
                    }
                }
                ids.push(eos_id);
                mi += 1;
            }
            _ => {
                mi += 1;
            }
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
        assert_eq!(map_reasoning_effort_budget(None), 75);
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
}
