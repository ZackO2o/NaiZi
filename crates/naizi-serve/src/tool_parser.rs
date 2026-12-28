//! Non-streaming & incremental streaming tool-call parser (`<tool_call>`, DeepSeek DSML, ASCII DSML, fenced JSON).

use crate::types::now_unix;
use serde_json::{json, Value};
use std::sync::atomic::{AtomicU64, Ordering};

fn next_tool_call_id(ts: u64) -> String {
    static SEQ: AtomicU64 = AtomicU64::new(1);
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    format!("call_nz_{}_{}", ts, seq)
}

/// Declared tool schema hint used solely to recover a missing `"name"` field when a
/// `<tool_call>{"arguments": {...}}</tool_call>` payload uniquely matches exactly one declared tool.
#[derive(Debug, Clone)]
pub(crate) struct ToolSchemaHint {
    pub(crate) name: String,
    pub(crate) required: Vec<String>,
    pub(crate) properties: Vec<String>,
}

pub(crate) fn extract_tool_schema_hints(tools: Option<&Value>) -> Vec<ToolSchemaHint> {
    let mut hints = Vec::new();
    let Some(arr) = tools.and_then(|v| v.as_array()) else {
        return hints;
    };
    for t in arr {
        let f = t.get("function").unwrap_or(t);
        let Some(name) = f.get("name").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) else {
            continue;
        };
        let params = f.get("parameters").or_else(|| f.get("input_schema"));
        let required: Vec<String> = params
            .and_then(|p| p.get("required"))
            .and_then(|r| r.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect())
            .unwrap_or_default();
        let properties: Vec<String> = params
            .and_then(|p| p.get("properties"))
            .and_then(|pr| pr.as_object())
            .map(|m| m.keys().cloned().collect())
            .unwrap_or_default();
        hints.push(ToolSchemaHint {
            name: name.to_string(),
            required,
            properties,
        });
    }
    hints
}

fn infer_unique_tool_name(args_val: Option<&Value>, hints: &[ToolSchemaHint]) -> Option<String> {
    if hints.is_empty() {
        return None;
    }
    let parsed_str;
    let args_obj = match args_val {
        Some(Value::Object(m)) => m,
        Some(Value::String(s)) => {
            parsed_str = serde_json::from_str::<Value>(s).ok()?;
            parsed_str.as_object()?
        }
        _ => return None,
    };
    if args_obj.is_empty() {
        return None;
    }
    let mut matched: Option<&str> = None;
    for h in hints {
        if h.properties.is_empty() {
            continue;
        }
        let all_keys_known = args_obj.keys().all(|k| h.properties.iter().any(|p| p == k));
        let all_req_present = h.required.iter().all(|r| args_obj.contains_key(r));
        if all_keys_known && all_req_present {
            if matched.is_some() {
                return None; // Ambiguous — never guess!
            }
            matched = Some(h.name.as_str());
        }
    }
    matched.map(String::from)
}

/// Strip orphan and post-invoke DSML / tool wrapper tags (including spaced/unclosed `<｜DSML｜ parameter ...>` tails)
/// without touching normal prose.
pub(crate) fn strip_dsml_wrapper_tags(s: &str) -> String {
    if !s.contains("DSML")
        && !s.contains("dsml:")
        && !s.contains("tool▁calls")
        && !s.contains("调用")
        && !s.contains("invoke｜>")
        && !s.contains("call｜>")
        && !s.contains("invoke|>")
        && !s.contains("call|>")
    {
        return s.to_string();
    }
    let mut out = s.to_string();
    for w in [
        "<｜DSML｜function_calls>", "</｜DSML｜function_calls>",
        "<｜DSML｜ function_calls>", "</｜DSML｜ function_calls>",
        "< | DSML | function_calls>", "</ | DSML | function_calls>",
        "< ｜DSML｜ function_calls>", "</ ｜DSML｜ function_calls>",
        "<｜DSML｜calls>", "</｜DSML｜calls>",
        "<｜DSML｜ calls>", "</｜DSML｜ calls>",
        "< | DSML | calls>", "</ | DSML | calls>",
        "</｜DSML｜invoke>", "</｜DSML｜ invoke>",
        "</ | DSML | invoke>", "</ | DSML |invoke>",
        "</ ｜DSML｜invoke>", "</ ｜DSML｜ invoke>",
        "</｜DSML｜parameter>", "</｜DSML｜ parameter>",
        "</ | DSML | parameter>", "</ | DSML |parameter>",
        "</ ｜DSML｜parameter>", "</ ｜DSML｜ parameter>",
        "<|DSML|function_calls>", "</|DSML|function_calls>",
        "<|DSML| function_calls>", "</|DSML| function_calls>",
        "<|DSML|calls>", "</|DSML|calls>",
        "<|DSML| calls>", "</|DSML| calls>",
        "</|DSML|invoke>", "</|DSML| invoke>",
        "</|DSML|parameter>", "</|DSML| parameter>",
        "<dsml:function_calls>", "</dsml:function_calls>",
        "<dsml:calls>", "</dsml:calls>",
        "</dsml:invoke>", "</dsml: invoke>",
        "</dsml:parameter>", "</dsml: parameter>",
        "<｜tool▁calls▁begin｜>", "<｜tool▁calls▁end｜>",
    ] {
        if out.contains(w) {
            out = out.replace(w, "");
        }
    }
    for &w in HYBRID_JSON_OPEN_TAGS.iter().chain(HYBRID_JSON_CLOSE_TAGS.iter()) {
        if w != "</tool_call>" && out.contains(w) {
            out = out.replace(w, "");
        }
    }
    // Also strip orphan/truncated DSML parameter fragments e.g. `<｜DSML｜ parameter name="name" string="true">pwsh`
    const ORPHAN_DSML_PREFIXES: &[&str] = &[
        "<｜DSML｜", "</｜DSML｜", "<|DSML|", "</|DSML|",
        "< | DSML |", "</ | DSML |", "< ｜DSML｜", "</ ｜DSML｜",
        "<dsml:", "</dsml:",
    ];
    loop {
        let earliest = ORPHAN_DSML_PREFIXES
            .iter()
            .filter_map(|p| out.find(p))
            .min();
        let Some(pos) = earliest else { break };
        if let Some(gt_rel) = out[pos..].find('>') {
            let tag_end = pos + gt_rel + 1;
            let tag_str = &out[pos..tag_end];
            if !tag_str.starts_with("</") && tag_str.contains("parameter") {
                // Drop both the orphan opening parameter tag and its immediate short value up to next `<`, newline, or EOF.
                let val_end_rel = out[tag_end..]
                    .find(|c: char| c == '<' || c == '\n')
                    .unwrap_or(out.len() - tag_end);
                out.replace_range(pos..tag_end + val_end_rel, "");
            } else {
                out.replace_range(pos..tag_end, "");
            }
        } else {
            // Bounded neutralization: strip ONLY the unmatched DSML prefix token without truncating trailing prose!
            let matched_len = ORPHAN_DSML_PREFIXES
                .iter()
                .filter(|&&p| out[pos..].starts_with(p))
                .map(|p| p.len())
                .max()
                .unwrap_or(1);
            out.replace_range(pos..pos + matched_len, "");
        }
    }
    out
}

/// Scrub split closing-wrapper fragments left behind when `<` was consumed in an earlier chunk.
pub(crate) fn scrub_trailing_dsml_fragments(s: &str) -> String {
    let mut out = strip_dsml_wrapper_tags(s);
    for frag in [
        "/｜DSML｜function_calls>",
        "/｜DSML｜ function_calls>",
        "/｜DSML｜calls>",
        "/｜DSML｜ calls>",
        "/｜DSML｜invoke>",
        "/｜DSML｜ invoke>",
        "/｜DSML｜parameter>",
        "/｜DSML｜ parameter>",
        "/|DSML|function_calls>",
        "/|DSML|calls>",
        "/|DSML|invoke>",
        "/|DSML|parameter>",
        "/dsml:function_calls>",
        "/dsml:calls>",
        "/dsml:invoke>",
        "/dsml:parameter>",
        "/tool_call>",
    ] {
        if out.contains(frag) {
            out = out.replace(frag, "");
        }
    }
    out
}

const DSML_INVOKE_CLOSE_TAGS: &[&str] = &[
    "</｜DSML｜invoke>",
    "</｜DSML｜ invoke>",
    "</|DSML|invoke>",
    "</|DSML| invoke>",
    "</ | DSML | invoke>",
    "</ | DSML |invoke>",
    "</ ｜DSML｜invoke>",
    "</ ｜DSML｜ invoke>",
    "</dsml:invoke>",
    "</dsml: invoke>",
    "</invoke>",
];

const DSML_PARAM_CLOSE_TAGS: &[&str] = &[
    "</｜DSML｜parameter>",
    "</｜DSML｜ parameter>",
    "</|DSML|parameter>",
    "</|DSML| parameter>",
    "</ | DSML | parameter>",
    "</ | DSML |parameter>",
    "</ ｜DSML｜parameter>",
    "</ ｜DSML｜ parameter>",
    "</dsml:parameter>",
    "</dsml: parameter>",
    "</parameter>",
];

const DSML_PARAM_OPEN_PREFIXES: &[&str] = &[
    "<｜DSML｜parameter ",
    "<｜DSML｜ parameter ",
    "<|DSML|parameter ",
    "<|DSML| parameter ",
    "< | DSML | parameter ",
    "< | DSML |parameter ",
    "< ｜DSML｜parameter ",
    "< ｜DSML｜ parameter ",
    "<dsml:parameter ",
    "<dsml: parameter ",
    "<parameter ",
];

const DSML_OPEN_WRAPPERS: &[&str] = &[
    "<｜DSML｜",
    "<|DSML|",
    "< | DSML |",
    "< ｜DSML｜",
    "<dsml:",
];

fn find_earliest_in<'a>(hay: &str, tags: &'a [&'a str]) -> Option<(usize, usize)> {
    let mut best: Option<(usize, usize)> = None;
    for &t in tags {
        if let Some(pos) = hay.find(t) {
            if best.map_or(true, |(bp, _)| pos < bp) {
                best = Some((pos, t.len()));
            }
        }
    }
    best
}

fn starts_with_any(s: &str, tags: &[&str]) -> bool {
    tags.iter().any(|&t| s.starts_with(t))
}

fn is_valid_after_param_close(after: &str, is_eof: bool) -> Option<bool> {
    let trimmed = after.trim_start_matches(|c: char| c == ' ' || c == '\t' || c == '\r' || c == '\n');
    if trimmed.is_empty() {
        return if is_eof { Some(true) } else { None };
    }
    if starts_with_any(trimmed, DSML_PARAM_OPEN_PREFIXES)
        || starts_with_any(trimmed, DSML_INVOKE_CLOSE_TAGS)
        || trimmed.starts_with("</｜DSML｜function_calls>")
        || trimmed.starts_with("</｜DSML｜ function_calls>")
        || trimmed.starts_with("</｜DSML｜calls>")
        || trimmed.starts_with("</｜DSML｜ calls>")
        || trimmed.starts_with("</|DSML|function_calls>")
        || trimmed.starts_with("</|DSML|calls>")
        || trimmed.starts_with("</dsml:function_calls>")
        || trimmed.starts_with("</dsml:calls>")
    {
        return Some(true);
    }
    if !is_eof {
        let structural = DSML_PARAM_OPEN_PREFIXES
            .iter()
            .chain(DSML_INVOKE_CLOSE_TAGS.iter())
            .chain(
                [
                    "</｜DSML｜function_calls>",
                    "</｜DSML｜ function_calls>",
                    "</｜DSML｜calls>",
                    "</｜DSML｜ calls>",
                    "</|DSML|function_calls>",
                    "</|DSML|calls>",
                    "</dsml:function_calls>",
                    "</dsml:calls>",
                ]
                .iter(),
            );
        if structural.into_iter().any(|&tag| tag.starts_with(trimmed)) {
            return None;
        }
    }
    Some(false)
}

enum ScopedMatch {
    Found(usize, usize),
    NeedMore,
    Unclosed,
}

fn find_scoped_param_close(hay: &str, is_eof: bool, is_dsml_param: bool) -> ScopedMatch {
    // When the opening tag is DSML-namespaced (`<｜DSML｜parameter `, `<|DSML|parameter `, `<dsml:parameter `),
    // ignore bare HTML/XML `<parameter ` / `</parameter>` inside string payloads so code/docs edits never false-fail.
    let open_tags = if is_dsml_param {
        &DSML_PARAM_OPEN_PREFIXES[..DSML_PARAM_OPEN_PREFIXES.len() - 1]
    } else {
        DSML_PARAM_OPEN_PREFIXES
    };
    let close_tags = if is_dsml_param {
        &DSML_PARAM_CLOSE_TAGS[..DSML_PARAM_CLOSE_TAGS.len() - 1]
    } else {
        DSML_PARAM_CLOSE_TAGS
    };
    let mut depth = 0usize;
    let mut cur = 0usize;
    while cur < hay.len() {
        let next_open = find_earliest_in(&hay[cur..], open_tags);
        let next_close = find_earliest_in(&hay[cur..], close_tags);
        match (next_open, next_close) {
            (Some((op, olen)), Some((cl, _))) if op < cl => {
                if let Some(gt) = hay[cur + op + olen..].find('>') {
                    depth += 1;
                    cur += op + olen + gt + 1;
                } else {
                    return if is_eof { ScopedMatch::Unclosed } else { ScopedMatch::NeedMore };
                }
            }
            (_, Some((cl, clen))) => {
                let abs_cl = cur + cl;
                if depth > 0 {
                    depth -= 1;
                    cur = abs_cl + clen;
                    continue;
                }
                match is_valid_after_param_close(&hay[abs_cl + clen..], is_eof) {
                    Some(true) => return ScopedMatch::Found(abs_cl, clen),
                    Some(false) => {
                        cur = abs_cl + clen;
                    }
                    None => return ScopedMatch::NeedMore,
                }
            }
            _ => break,
        }
    }
    if is_eof { ScopedMatch::Unclosed } else { ScopedMatch::NeedMore }
}

enum ScopedInvokeResult {
    Complete {
        fn_name: String,
        args_json: String,
        next_pos: usize,
    },
    NeedMore,
    Malformed(String),
}

fn parse_one_scoped_dsml_invoke(text: &str, invoke_open_start: usize, is_eof: bool) -> ScopedInvokeResult {
    let rest = &text[invoke_open_start..];
    let Some(name_rel) = rest.find("name=\"") else {
        return ScopedInvokeResult::Malformed("DSML invoke tag missing name attribute".into());
    };
    let name_s = invoke_open_start + name_rel + 6;
    let Some(name_e_rel) = text[name_s..].find('"') else {
        return if is_eof {
            ScopedInvokeResult::Malformed("Unclosed DSML invoke name quote".into())
        } else {
            ScopedInvokeResult::NeedMore
        };
    };
    let fn_name = text[name_s..name_s + name_e_rel].trim().to_string();
    let after_q = name_s + name_e_rel + 1;
    let Some(gt_rel) = text[after_q..].find('>') else {
        return if is_eof {
            ScopedInvokeResult::Malformed("Unclosed DSML invoke opening tag".into())
        } else {
            ScopedInvokeResult::NeedMore
        };
    };
    let open_end = after_q + gt_rel + 1;
    let before_gt = text[after_q..after_q + gt_rel].trim_end();
    if before_gt.ends_with('/') {
        if fn_name.is_empty() {
            return ScopedInvokeResult::Malformed("Empty DSML invoke tool name".into());
        }
        return ScopedInvokeResult::Complete {
            fn_name,
            args_json: "{}".to_string(),
            next_pos: open_end,
        };
    }

    let mut args_map = serde_json::Map::new();
    let mut cur = open_end;
    let mut parsed_params = 0usize;
    loop {
        let ws_len = text[cur..].len() - text[cur..].trim_start().len();
        cur += ws_len;
        if cur >= text.len() {
            return if is_eof {
                ScopedInvokeResult::Malformed(format!("Unclosed DSML invoke '{}'", fn_name))
            } else {
                ScopedInvokeResult::NeedMore
            };
        }
        if let Some((0, clen)) = find_earliest_in(&text[cur..], DSML_INVOKE_CLOSE_TAGS) {
            if fn_name.is_empty() {
                return ScopedInvokeResult::Malformed("Empty DSML invoke tool name".into());
            }
            return ScopedInvokeResult::Complete {
                fn_name,
                args_json: Value::Object(args_map).to_string(),
                next_pos: cur + clen,
            };
        }
        if let Some((0, plen)) = find_earliest_in(&text[cur..], DSML_PARAM_OPEN_PREFIXES) {
            let p_open_s = cur;
            let Some(pgt_rel) = text[p_open_s + plen..].find('>') else {
                return if is_eof {
                    ScopedInvokeResult::Malformed(format!("Unclosed DSML parameter opening tag in '{}'", fn_name))
                } else {
                    ScopedInvokeResult::NeedMore
                };
            };
            let open_tag = &text[p_open_s..p_open_s + plen + pgt_rel];
            let Some(n_rel) = open_tag.find("name=\"") else {
                return ScopedInvokeResult::Malformed(format!("DSML parameter missing name in '{}'", fn_name));
            };
            let ns = n_rel + 6;
            let Some(ne) = open_tag[ns..].find('"') else {
                return ScopedInvokeResult::Malformed(format!("DSML parameter unclosed name quote in '{}'", fn_name));
            };
            let pname = &open_tag[ns..ns + ne];
            let force_string = open_tag.contains("string=\"true\"");
            let is_dsml_param = open_tag.contains("DSML") || open_tag.contains("dsml:");
            let val_s = p_open_s + plen + pgt_rel + 1;
            match find_scoped_param_close(&text[val_s..], is_eof, is_dsml_param) {
                ScopedMatch::Found(val_e_rel, pclen) => {
                    let raw_v = &text[val_s..val_s + val_e_rel];
                    let jv = if force_string {
                        Value::String(raw_v.to_string())
                    } else {
                        let tr = raw_v.trim();
                        serde_json::from_str::<Value>(tr).unwrap_or_else(|_| Value::String(tr.to_string()))
                    };
                    args_map.insert(pname.to_string(), jv);
                    parsed_params += 1;
                    cur = val_s + val_e_rel + pclen;
                    continue;
                }
                ScopedMatch::NeedMore => return ScopedInvokeResult::NeedMore,
                ScopedMatch::Unclosed => {
                    return ScopedInvokeResult::Malformed(format!(
                        "Unclosed DSML parameter '{}' in invoke '{}'",
                        pname, fn_name
                    ));
                }
            }
        }
        if !is_eof {
            let rem = &text[cur..];
            let partial = DSML_PARAM_OPEN_PREFIXES
                .iter()
                .chain(DSML_INVOKE_CLOSE_TAGS.iter())
                .any(|&t| t.starts_with(rem));
            if partial {
                return ScopedInvokeResult::NeedMore;
            }
        }
        return ScopedInvokeResult::Malformed(format!(
            "Malformed DSML invoke '{}' body (parsed_params={})",
            fn_name, parsed_params
        ));
    }
}

/// Strip complete well-formed tool blocks AND neutralize inline/unclosed DSML/tool mentions
/// inside `<think>` reasoning without ever executing tool calls or truncating trailing prose (PR #38, #43, #47).
pub(crate) fn strip_reasoning_tool_markup(s: &str) -> String {
    if s.is_empty() {
        return String::new();
    }
    let mut out = String::with_capacity(s.len());
    let mut cur = 0usize;
    let mut consume_nl = false;
    while cur < s.len() {
        if consume_nl {
            consume_nl = false;
            if s[cur..].starts_with("\r\n") {
                cur += 2;
                continue;
            } else if s[cur..].starts_with('\n') {
                cur += 1;
                continue;
            }
        }
        let rest = &s[cur..];
        let trig_pos = find_earliest_tool_trigger(rest, true);
        let Some(rel) = trig_pos else {
            out.push_str(rest);
            break;
        };
        out.push_str(&rest[..rel]);
        cur += rel;
        let tail = &s[cur..];

        if tail.starts_with("<tool_call>") {
            if let Some(cl) = tail.find("</tool_call>") {
                cur += cl + "</tool_call>".len();
                consume_nl = true;
                continue;
            }
            cur += "<tool_call>".len();
            continue;
        }
        if let Some((0, _)) = find_earliest_in(tail, DSML_OPEN_WRAPPERS) {
            if let Some(gt) = tail.find('>') {
                let open_tag = &tail[..=gt];
                if open_tag.contains("function_calls") || open_tag.contains("calls") {
                    const FC_CLOSES: &[&str] = &[
                        "</｜DSML｜function_calls>", "</｜DSML｜ function_calls>",
                        "</｜DSML｜calls>", "</｜DSML｜ calls>",
                        "</|DSML|function_calls>", "</|DSML| function_calls>",
                        "</|DSML|calls>", "</|DSML| calls>",
                        "</ | DSML | function_calls>", "</ | DSML | calls>",
                        "</ ｜DSML｜ function_calls>", "</dsml:function_calls>", "</dsml:calls>",
                    ];
                    if let Some((cl, clen)) = find_earliest_in(&tail[gt + 1..], FC_CLOSES) {
                        cur += gt + 1 + cl + clen;
                        consume_nl = true;
                        continue;
                    }
                    cur += gt + 1;
                    continue;
                }
                if open_tag.contains("invoke") && open_tag.contains("name=\"") {
                    if let ScopedInvokeResult::Complete { next_pos, .. } = parse_one_scoped_dsml_invoke(s, cur, true) {
                        cur = next_pos;
                        consume_nl = true;
                        continue;
                    }
                    cur += gt + 1;
                    continue;
                }
                cur += gt + 1;
                continue;
            }
            let plen = DSML_OPEN_WRAPPERS.iter().filter(|&&p| tail.starts_with(p)).map(|p| p.len()).max().unwrap_or(1);
            cur += plen;
            continue;
        }
        if tail.starts_with("<｜tool▁calls▁begin｜>") {
            if let Some(cl) = tail.find("<｜tool▁calls▁end｜>") {
                cur += cl + "<｜tool▁calls▁end｜>".len();
                consume_nl = true;
                continue;
            }
            cur += "<｜tool▁calls▁begin｜>".len();
            continue;
        }
        if tail.starts_with("<｜tool▁call▁begin｜>") {
            if let Some(cl) = tail.find("<｜tool▁call▁end｜>") {
                cur += cl + "<｜tool▁call▁end｜>".len();
                consume_nl = true;
                continue;
            }
            cur += "<｜tool▁call▁begin｜>".len();
            continue;
        }
        if let Some((0, olen)) = find_first_in_list(tail, HYBRID_JSON_OPEN_TAGS) {
            let after_o = olen;
            let ws = tail[after_o..].len() - tail[after_o..].trim_start().len();
            if let Some(jend) = balanced_json_end(&tail[after_o + ws..]) {
                let mut adv = after_o + ws + jend;
                let tws = tail[adv..].len() - tail[adv..].trim_start().len();
                if let Some((0, clen)) = find_first_in_list(&tail[adv + tws..], HYBRID_JSON_CLOSE_TAGS) {
                    adv += tws + clen;
                }
                cur += adv;
                consume_nl = true;
                continue;
            }
            cur += olen;
            continue;
        }
        if let Some((0, flen)) = find_earliest_in(tail, STREAM_TOOL_TAGS_FENCE) {
            let body_s = if tail[..flen].ends_with('\n') {
                Some(flen)
            } else {
                tail[flen..].find('\n').map(|nl| flen + nl + 1)
            };
            if let Some(bs) = body_s {
                if let Some(fe_rel) = tail[bs..].find("\n```") {
                    let fence_close = bs + fe_rel + 4;
                    let body = tail[bs..bs + fe_rel].trim();
                    let is_tool_json = (body.contains("\"tool_calls\"") || (body.contains("\"name\"") && body.contains("\"arguments\"")))
                        && serde_json::from_str::<Value>(body).is_ok();
                    if is_tool_json {
                        let mut adv = fence_close;
                        if tail[adv..].starts_with('\r') { adv += 1; }
                        cur += adv;
                        consume_nl = true;
                        continue;
                    }
                    out.push_str(&tail[..fence_close]);
                    cur += fence_close;
                    continue;
                }
            }
            out.push_str(&tail[..flen]);
            cur += flen;
            continue;
        }
        let ch_len = tail.chars().next().map(|c| c.len_utf8()).unwrap_or(1);
        out.push_str(&tail[..ch_len]);
        cur += ch_len;
    }
    strip_dsml_wrapper_tags(&out)
}

fn extract_trailing_dsml_name(tail: &str) -> Option<String> {
    let mut scan = 0usize;
    while let Some(prel) = tail[scan..].find("parameter ") {
        let tag_s = scan + prel;
        let Some(gt_rel) = tail[tag_s..].find('>') else { break };
        let open_tag = &tail[tag_s..tag_s + gt_rel];
        let val_s = tag_s + gt_rel + 1;
        if open_tag.contains("name=\"name\"") {
            let end_rel = tail[val_s..]
                .find(|c: char| c == '<' || c == '\n' || c == '\r')
                .unwrap_or(tail.len() - val_s);
            let nm = tail[val_s..val_s + end_rel].trim();
            if !nm.is_empty() {
                return Some(nm.to_string());
            }
        }
        scan = val_s;
    }
    None
}

fn parse_tool_json_with_recovery(raw: &str) -> (Option<Value>, Option<String>) {
    // Handle mixed `<tool_call>` / `<｜调用｜>` JSON + trailing DSML fragments cleanly.
    // First try balanced JSON extraction (string/escape-aware) so valid JSON payloads containing
    // literal `<｜DSML｜` or `<dsml:` inside a string value are never sliced mid-string!
    let trimmed = raw.trim();
    if let Some(end) = balanced_json_end(trimmed) {
        if let Ok(v) = serde_json::from_str::<Value>(&trimmed[..end]) {
            let dsml_name = extract_trailing_dsml_name(&trimmed[end..]);
            return (Some(v), dsml_name);
        }
    }
    let dsml_cut = [
        "</｜DSML｜", "</|DSML|", "<｜DSML｜", "<|DSML|",
        "</ | DSML |", "< | DSML |", "</ ｜DSML｜", "< ｜DSML｜",
        "</dsml:", "<dsml:",
    ]
    .iter()
    .filter_map(|tag| trimmed.find(tag))
    .min();
    let (json_part, dsml_name) = match dsml_cut {
        Some(pos) => (trimmed[..pos].trim(), extract_trailing_dsml_name(&trimmed[pos..])),
        None => (trimmed, None),
    };
    let parsed = serde_json::from_str::<Value>(json_part)
        .ok()
        .or_else(|| {
            let mut de = serde_json::Deserializer::from_str(json_part).into_iter::<Value>();
            de.next().and_then(|r| r.ok())
        })
        .or_else(|| {
            // Recover missing outer closing brace(s) e.g. `{"arguments":{"path":"pool.go","content":"..."}`
            if json_part.starts_with('{') {
                let mut cand = String::with_capacity(json_part.len() + 2);
                cand.push_str(json_part);
                for _ in 0..2 {
                    cand.push('}');
                    if let Ok(v) = serde_json::from_str::<Value>(&cand) {
                        return Some(v);
                    }
                }
            }
            None
        });
    (parsed, dsml_name)
}

const HYBRID_JSON_OPEN_TAGS: &[&str] = &[
    "<｜调用｜>",
    "<|调用|>",
    "< | 调用 | >",
    "<｜调用｜ >",
    "< ｜调用｜>",
    "<｜invoke｜>",
    "<|invoke|>",
    "<｜call｜>",
    "<|call|>",
    "<｜tool_call｜>",
    "<|tool_call|>",
    "<｜function_call｜>",
    "<|function_call|>",
];

const HYBRID_JSON_CLOSE_TAGS: &[&str] = &[
    "</｜调用｜>",
    "</|调用|>",
    "</ | 调用 | >",
    "</｜invoke｜>",
    "</|invoke|>",
    "</｜call｜>",
    "</|call|>",
    "</｜tool_call｜>",
    "</|tool_call|>",
    "</｜function_call｜>",
    "</|function_call|>",
    "</tool_call>",
];

fn find_first_in_list(hay: &str, tags: &[&str]) -> Option<(usize, usize)> {
    let mut best: Option<(usize, usize)> = None;
    for &t in tags {
        if let Some(pos) = hay.find(t) {
            if best.map_or(true, |(bp, _)| pos < bp) {
                best = Some((pos, t.len()));
            }
        }
    }
    best
}

/// Find end byte offset of a single complete balanced JSON object/array starting at `s[0]` (`{` or `[`).
fn balanced_json_end(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let open = *bytes.first()?;
    if open != b'{' && open != b'[' {
        return None;
    }
    let mut depth = 0i32;
    let mut in_str = false;
    let mut esc = false;
    for (i, &b) in bytes.iter().enumerate() {
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'{' | b'[' => depth += 1,
            b'}' | b']' => {
                depth -= 1;
                if depth == 0 {
                    return Some(i + 1);
                }
            }
            _ => {}
        }
    }
    None
}

///Parse one or multiple `<tool_call>...</tool_call>` blocks (supports parallel tool calling!).
#[cfg(test)]
pub(crate) fn parse_tool_calls_from_text(text: &str) -> (String, Option<Value>) {
    parse_tool_calls_from_text_with_hints(text, &[])
}

///Parse tool calls with optional declared-tool schema hints for missing-`"name"` recovery.
pub(crate) fn parse_tool_calls_from_text_with_hints(text: &str, hints: &[ToolSchemaHint]) -> (String, Option<Value>) {
    let mut formatted = Vec::new();
    let mut cleaned = String::new();
    let mut cursor = 0usize;
    let ts = now_unix();

    while let Some(rel_start) = text[cursor..].find("<tool_call>") {
        let start = cursor + rel_start;
        let after_open = start + 11;
        let rest = &text[after_open..];
        let rel_close = rest.find("</tool_call>");
        let rel_next = rest.find("<tool_call>");
        //Determine segment end: earliest of `</tool_call>`, next `<tool_call>` (handles omitted closing tags or nested `<tool_call>`), or EOF.
        let (seg_end, next_cursor) = match (rel_close, rel_next) {
            (Some(c), Some(n)) if n < c => (after_open + n, after_open + n),
            (Some(c), _) => (after_open + c, after_open + c + 12),
            (None, Some(n)) => (after_open + n, after_open + n),
            (None, None) => (text.len(), text.len()),
        };
        let mut inner = text[after_open..seg_end].trim();
        while let Some(nested) = inner.find("<tool_call>") {
            inner = inner[nested + 11..].trim();
        }
        if inner.is_empty() {
            //Nested duplicate `<tool_call>\n<tool_call>`: keep preamble before outer tag, advance to inner tag.
            cleaned.push_str(&text[cursor..start]);
            cursor = next_cursor;
            continue;
        }
        //Parse exact JSON, leading balanced JSON, or recover missing outer `}` / mixed DSML tail.
        let (parsed, dsml_name) = parse_tool_json_with_recovery(inner);
        if let Some(v) = parsed {
            cleaned.push_str(&text[cursor..start]);
            let calls = if v.is_array() { v.as_array().cloned().unwrap_or_default() } else { vec![v] };
            for c in calls {
                let resolved_name = c
                    .get("name")
                    .and_then(|x| x.as_str())
                    .filter(|s| !s.is_empty())
                    .map(String::from)
                    .or_else(|| dsml_name.clone())
                    .or_else(|| infer_unique_tool_name(c.get("arguments"), hints));
                if let Some(name) = resolved_name {
                    let args = match c.get("arguments") {
                        Some(Value::String(s)) => s.clone(),
                        Some(other) => serde_json::to_string(other).unwrap_or_else(|_| "{}".to_string()),
                        None => "{}".to_string(),
                    };
                    formatted.push(json!({
                        "id": next_tool_call_id(ts),
                        "type": "function",
                        "function": { "name": name, "arguments": args }
                    }));
                }
            }
            cursor = next_cursor;
            continue;
        }
        //Malformed block: preserve text and advance past this boundary so later valid blocks still parse.
        cleaned.push_str(&text[cursor..next_cursor]);
        cursor = next_cursor;
    }

    if !formatted.is_empty() {
        cleaned.push_str(&text[cursor..]);
        let cleaned = strip_dsml_wrapper_tags(&cleaned)
            .replace("</tool_call>", "")
            .replace("<tool_call>", "");
        return (cleaned.trim().to_string(), Some(Value::Array(formatted)));
    }

    //Fallback 0b: Hybrid DeepSeek `<｜调用｜>{...}` / `< | 调用 | >{...}` / `<｜invoke｜>{...}` / `<｜call｜>{...}`
    //(including optional trailing orphan DSML parameter tags like `<｜DSML｜ parameter name="name" string="true">pwsh`).
    let mut hybrid_calls = Vec::new();
    let mut hcleaned = String::new();
    let mut hcur = 0usize;
    while let Some((rel_s, open_len)) = find_first_in_list(&text[hcur..], HYBRID_JSON_OPEN_TAGS) {
        let start = hcur + rel_s;
        let after_open = start + open_len;
        let rest = &text[after_open..];
        let rel_close = find_first_in_list(rest, HYBRID_JSON_CLOSE_TAGS);
        let rel_next = find_first_in_list(rest, HYBRID_JSON_OPEN_TAGS);
        let (seg_end, next_cursor) = match (rel_close, rel_next) {
            (Some((c, _)), Some((n, _))) if n < c => (after_open + n, after_open + n),
            (Some((c, clen)), _) => (after_open + c, after_open + c + clen),
            (None, Some((n, _))) => (after_open + n, after_open + n),
            (None, None) => (text.len(), text.len()),
        };
        let inner = text[after_open..seg_end].trim();
        let (parsed, dsml_name) = parse_tool_json_with_recovery(inner);
        if let Some(v) = parsed {
            let calls = if v.is_array() { v.as_array().cloned().unwrap_or_default() } else { vec![v] };
            let mut added = 0usize;
            for c in calls {
                let resolved_name = c
                    .get("name")
                    .and_then(|x| x.as_str())
                    .filter(|s| !s.is_empty())
                    .map(String::from)
                    .or_else(|| dsml_name.clone())
                    .or_else(|| infer_unique_tool_name(c.get("arguments"), hints));
                if let Some(name) = resolved_name {
                    let args = match c.get("arguments") {
                        Some(Value::String(s)) => s.clone(),
                        Some(other) => serde_json::to_string(other).unwrap_or_else(|_| "{}".to_string()),
                        None => "{}".to_string(),
                    };
                    hybrid_calls.push(json!({
                        "id": next_tool_call_id(ts),
                        "type": "function",
                        "function": { "name": name, "arguments": args }
                    }));
                    added += 1;
                }
            }
            if added > 0 {
                hcleaned.push_str(&text[hcur..start]);
                hcur = next_cursor;
                continue;
            }
        }
        hcleaned.push_str(&text[hcur..next_cursor]);
        hcur = next_cursor;
    }
    if !hybrid_calls.is_empty() {
        hcleaned.push_str(&text[hcur..]);
        let clean_out = strip_dsml_wrapper_tags(&hcleaned);
        return (clean_out.trim().to_string(), Some(Value::Array(hybrid_calls)));
    }

    //Fallback 1: Scope-aware Native DeepSeek-V4.1 DSML (R1–R4: never truncates on inner `</invoke>`/`</parameter>`,
    //never salvages unclosed `<invoke>` or `<parameter>`, rejects non-empty zero-param bodies!).
    let mut dsml_calls = Vec::new();
    let first_dsml_pos = find_earliest_in(text, DSML_OPEN_WRAPPERS).map(|(p, _)| p);
    let mut scan = first_dsml_pos.unwrap_or(text.len());
    while let Some(rel) = text[scan..].find("invoke name=\"") {
        let invoke_marker = scan + rel;
        let invoke_open_start = text[scan..=invoke_marker]
            .rfind('<')
            .map(|p| scan + p)
            .unwrap_or(invoke_marker);
        match parse_one_scoped_dsml_invoke(text, invoke_open_start, true) {
            ScopedInvokeResult::Complete { fn_name, args_json, next_pos } => {
                dsml_calls.push(json!({
                    "id": next_tool_call_id(ts),
                    "type": "function",
                    "function": {
                        "name": fn_name,
                        "arguments": args_json
                    }
                }));
                scan = next_pos;
            }
            ScopedInvokeResult::NeedMore | ScopedInvokeResult::Malformed(_) => {
                break;
            }
        }
    }
    if !dsml_calls.is_empty() {
        let mut pre = first_dsml_pos.map(|p| text[..p].to_string()).unwrap_or_default();
        for w in [
            "<｜DSML｜function_calls>", "</｜DSML｜function_calls>",
            "<｜DSML｜ function_calls>", "</｜DSML｜ function_calls>",
            "<｜DSML｜calls>", "</｜DSML｜calls>",
            "<｜DSML｜ calls>", "</｜DSML｜ calls>",
            "<|DSML|function_calls>", "</|DSML|function_calls>",
            "<|DSML| function_calls>", "</|DSML| function_calls>",
            "<|DSML|calls>", "</|DSML|calls>",
            "<|DSML| calls>", "</|DSML| calls>",
            "<dsml:function_calls>", "</dsml:function_calls>",
            "<dsml:calls>", "</dsml:calls>",
        ] {
            pre = pre.replace(w, "");
        }
        return (pre.trim().to_string(), Some(Value::Array(dsml_calls)));
    }

    //Fallback 1b: DeepSeek native special-token `<｜tool▁call▁begin｜>function<｜tool▁sep｜>name\n```json\n{...}\n```<｜tool▁call▁end｜>`
    let mut native_calls = Vec::new();
    let mut nscan = 0usize;
    let first_native_pos = text.find("<｜tool▁calls▁begin｜>").or_else(|| text.find("<｜tool▁call▁begin｜>"));
    while let Some(rel) = text[nscan..].find("<｜tool▁call▁begin｜>") {
        let bs = nscan + rel + "<｜tool▁call▁begin｜>".len();
        let (be, nxt) = match text[bs..].find("<｜tool▁call▁end｜>") {
            Some(er) => (bs + er, bs + er + "<｜tool▁call▁end｜>".len()),
            None => (text.len(), text.len()),
        };
        let seg = &text[bs..be];
        if let Some(sep) = seg.find("<｜tool▁sep｜>") {
            let after_sep = &seg[sep + "<｜tool▁sep｜>".len()..];
            let (fn_name, rest) = match after_sep.find('\n') {
                Some(nl) => (after_sep[..nl].trim(), after_sep[nl + 1..].trim()),
                None => (after_sep.trim(), "{}"),
            };
            let mut body = rest;
            if let Some(s) = body.find("```") {
                if let Some(nl) = body[s + 3..].find('\n') {
                    let inner_s = s + 3 + nl + 1;
                    let inner_e = body[inner_s..].find("```").map(|e| inner_s + e).unwrap_or(body.len());
                    body = body[inner_s..inner_e].trim();
                }
            }
            let args = serde_json::from_str::<Value>(body)
                .map(|v| v.to_string())
                .unwrap_or_else(|_| "{}".to_string());
            if !fn_name.is_empty() {
                native_calls.push(json!({
                    "id": next_tool_call_id(ts),
                    "type": "function",
                    "function": { "name": fn_name, "arguments": args }
                }));
            }
        }
        nscan = nxt;
    }
    if !native_calls.is_empty() {
        let pre = first_native_pos.map(|p| text[..p].trim().to_string()).unwrap_or_default();
        return (pre, Some(Value::Array(native_calls)));
    }

    // Fallback 2: parse fenced ```json [ {"name": ..., "arguments": ...} ] ``` blocks
    // emitted when calling parallel tools without explicit `<tool_call>` XML tags.
    let mut fenced_calls = Vec::new();
    let mut fcleaned = String::new();
    let mut fcur = 0usize;
    while let Some(rel_f) = text[fcur..].find("```") {
        let fstart = fcur + rel_f;
        let after_tick = fstart + 3;
        let Some(nl_rel) = text[after_tick..].find('\n') else { break };
        let lang = text[after_tick..after_tick + nl_rel].trim().to_ascii_lowercase();
        let body_s = after_tick + nl_rel + 1;
        let Some(end_rel) = text[body_s..].find("```") else { break };
        let body_e = body_s + end_rel;
        if lang.is_empty() || lang == "json" {
            let body = text[body_s..body_e].trim();
            if let Ok(v) = serde_json::from_str::<Value>(body) {
                let items = if let Some(arr) = v.as_array() { arr.clone() } else { vec![v] };
                if !items.is_empty() && items.iter().all(|c| c.get("name").and_then(|x| x.as_str()).is_some() && c.get("arguments").is_some()) {
                    fcleaned.push_str(&text[fcur..fstart]);
                    for c in items {
                        let name = c.get("name").and_then(|x| x.as_str()).unwrap_or("unknown");
                        let args = match c.get("arguments") {
                            Some(Value::String(s)) => s.clone(),
                            Some(other) => serde_json::to_string(other).unwrap_or_else(|_| "{}".to_string()),
                            None => "{}".to_string(),
                        };
                        fenced_calls.push(json!({
                            "id": next_tool_call_id(ts),
                            "type": "function",
                            "function": { "name": name, "arguments": args }
                        }));
                    }
                    fcur = body_e + 3;
                    continue;
                }
            }
        }
        fcleaned.push_str(&text[fcur..body_e + 3]);
        fcur = body_e + 3;
    }
    if !fenced_calls.is_empty() {
        fcleaned.push_str(&text[fcur..]);
        return (strip_dsml_wrapper_tags(&fcleaned).trim().to_string(), Some(Value::Array(fenced_calls)));
    }
    let cleaned_plain = strip_dsml_wrapper_tags(text);
    if cleaned_plain.len() != text.len() {
        return (cleaned_plain.trim_end().to_string(), None);
    }
    (text.to_string(), None)
}

#[derive(Debug, Clone)]
pub(crate) struct ParsedToolCall {
    pub(crate) index: usize,
    pub(crate) id: String,
    pub(crate) name: String,
    pub(crate) arguments: String,
}

pub(crate) const STREAM_TOOL_TAGS_ALWAYS: &[&str] = &[
    "<tool_call>",
    "<｜DSML｜",
    "</｜DSML｜",
    "<|DSML|",
    "</|DSML|",
    "< | DSML |",
    "</ | DSML |",
    "< ｜DSML｜",
    "</ ｜DSML｜",
    "<dsml:",
    "</dsml:",
    "<｜tool▁calls▁begin｜>",
    "<｜tool▁call▁begin｜>",
    "<｜调用｜>",
    "<|调用|>",
    "< | 调用 | >",
    "<｜调用｜ >",
    "< ｜调用｜>",
    "<｜invoke｜>",
    "<|invoke|>",
    "<｜call｜>",
    "<|call|>",
    "<｜tool_call｜>",
    "<|tool_call|>",
    "<｜function_call｜>",
    "<|function_call|>",
];

pub(crate) const STREAM_TOOL_TAGS_FENCE: &[&str] = &[
    "```json",
    "```\n",
    "```\r\n",
];

pub(crate) fn find_earliest_tool_trigger(s: &str, watch_fences: bool) -> Option<usize> {
    let mut best: Option<usize> = None;
    for tag in STREAM_TOOL_TAGS_ALWAYS {
        if let Some(pos) = s.find(tag) {
            best = Some(best.map_or(pos, |b| b.min(pos)));
        }
    }
    if watch_fences {
        for tag in STREAM_TOOL_TAGS_FENCE {
            if let Some(pos) = s.find(tag) {
                best = Some(best.map_or(pos, |b| b.min(pos)));
            }
        }
    }
    best
}

pub(crate) fn longest_tool_trigger_suffix(s: &str, watch_fences: bool) -> usize {
    let mut max_keep = 0usize;
    let check = |tag: &str, best: &mut usize| {
        let max_len = s.len().min(tag.len().saturating_sub(1));
        for k in (1..=max_len).rev() {
            if k <= *best {
                break;
            }
            let start = s.len() - k;
            if s.is_char_boundary(start) && tag.is_char_boundary(k) && &s[start..] == &tag[..k] {
                *best = k;
                break;
            }
        }
    };
    for tag in STREAM_TOOL_TAGS_ALWAYS {
        check(tag, &mut max_keep);
    }
    if watch_fences {
        for tag in STREAM_TOOL_TAGS_FENCE {
            check(tag, &mut max_keep);
        }
    }
    max_keep
}

/// Non-streaming strict wrapper distinguishing malformed DSML (`Err(reason)`) from
/// `hit_length` truncation (scrubbed cleanly, never salvaged and never 500) and offered-tool filtering.
pub(crate) fn parse_tool_calls_checked(
    text: &str,
    hints: &[ToolSchemaHint],
    hit_length: bool,
) -> Result<(String, Option<Value>), String> {
    if hit_length {
        let (clean, parsed) = parse_tool_calls_from_text_with_hints(text, hints);
        let filtered = filter_offered_tool_calls(parsed, hints);
        return Ok((scrub_trailing_dsml_fragments(&clean), filtered));
    }
    let (clean, parsed) = parse_tool_calls_from_text_with_hints(text, hints);
    if parsed.is_some() {
        let filtered = filter_offered_tool_calls(parsed, hints);
        return Ok((clean, filtered));
    }
    if let Some(dsml_pos) = find_earliest_in(text, DSML_OPEN_WRAPPERS).map(|(p, _)| p) {
        if let Some(rel) = text[dsml_pos..].find("invoke name=\"") {
            let invoke_marker = dsml_pos + rel;
            let open_start = text[dsml_pos..=invoke_marker]
                .rfind('<')
                .map(|p| dsml_pos + p)
                .unwrap_or(invoke_marker);
            if let ScopedInvokeResult::Malformed(reason) = parse_one_scoped_dsml_invoke(text, open_start, true) {
                return Err(reason);
            }
        }
    }
    Ok((clean, None))
}

fn filter_offered_tool_calls(parsed: Option<Value>, hints: &[ToolSchemaHint]) -> Option<Value> {
    if hints.is_empty() {
        return parsed;
    }
    let Value::Array(arr) = parsed? else { return None };
    let kept: Vec<Value> = arr
        .into_iter()
        .filter(|item| {
            let name = item.pointer("/function/name").and_then(|v| v.as_str()).unwrap_or("");
            hints.iter().any(|h| h.name == name)
        })
        .collect();
    if kept.is_empty() { None } else { Some(Value::Array(kept)) }
}

///Incremental streaming tool-call parser shared by OpenAI `/v1/chat/completions` & Anthropic `/v1/messages`.
pub(crate) struct StreamToolParser {
    pub(crate) watch_fences: bool,
    pub(crate) buffering_tools: bool,
    pub(crate) in_tool_section: bool,
    pub(crate) emitted_visible_text: bool,
    pub(crate) pending: String,
    pub(crate) tool_buf: String,
    pub(crate) reasoning_pending: String,
    pub(crate) reasoning_buf: String,
    pub(crate) reasoning_buffering: bool,
    pub(crate) consume_post_block_nl: bool,
    pub(crate) held_cr: bool,
    pub(crate) discard_after_error: bool,
    pub(crate) parse_error: Option<String>,
    pub(crate) next_call_idx: usize,
    pub(crate) ts: u64,
    pub(crate) hints: Vec<ToolSchemaHint>,
}

impl StreamToolParser {
    #[cfg(test)]
    pub(crate) fn new(watch_fences: bool) -> Self {
        Self::with_hints(watch_fences, Vec::new())
    }

    pub(crate) fn with_hints(watch_fences: bool, hints: Vec<ToolSchemaHint>) -> Self {
        Self {
            watch_fences,
            buffering_tools: false,
            in_tool_section: false,
            emitted_visible_text: false,
            pending: String::new(),
            tool_buf: String::new(),
            reasoning_pending: String::new(),
            reasoning_buf: String::new(),
            reasoning_buffering: false,
            consume_post_block_nl: false,
            held_cr: false,
            discard_after_error: false,
            parse_error: None,
            next_call_idx: 0,
            ts: now_unix(),
            hints,
        }
    }

    pub(crate) fn take_parse_error(&mut self) -> Option<String> {
        self.parse_error.take()
    }

    pub(crate) fn convert_value_calls(&mut self, arr: &[Value]) -> Vec<ParsedToolCall> {
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            let name = item
                .pointer("/function/name")
                .and_then(|v| v.as_str())
                .unwrap_or("unknown")
                .to_string();
            if !self.hints.is_empty() && !self.hints.iter().any(|h| h.name == name) {
                continue;
            }
            let arguments = item
                .pointer("/function/arguments")
                .and_then(|v| v.as_str())
                .unwrap_or("{}")
                .to_string();
            let idx = self.next_call_idx;
            self.next_call_idx += 1;
            out.push(ParsedToolCall {
                index: idx,
                id: next_tool_call_id(self.ts),
                name,
                arguments,
            });
        }
        out
    }

    pub(crate) fn drain_complete_xml_tool_calls(&mut self, emit_text: &mut String, emit_calls: &mut Vec<ParsedToolCall>) {
        if self.discard_after_error {
            self.tool_buf.clear();
            self.buffering_tools = false;
            return;
        }
        loop {
            let xml_open = self.tool_buf.find("<tool_call>");
            let dsml_open = find_earliest_in(&self.tool_buf, DSML_OPEN_WRAPPERS).map(|(p, _)| p);
            let dsml_close = find_first_in_list(&self.tool_buf, DSML_CONTAINER_CLOSERS);
            let hybrid_open = find_first_in_list(&self.tool_buf, HYBRID_JSON_OPEN_TAGS);
            let fence_open = if self.watch_fences {
                STREAM_TOOL_TAGS_FENCE
                    .iter()
                    .filter_map(|&tag| self.tool_buf.find(tag).map(|pos| (pos, tag)))
                    .min_by_key(|&(pos, _)| pos)
            } else {
                None
            };

            #[derive(Copy, Clone, PartialEq, Eq)]
            enum Winner { Xml, Dsml, DsmlClose, Hybrid, Fence }
            let mut winner: Option<(usize, Winner)> = None;
            let mut consider = |pos: usize, w: Winner| {
                if winner.map_or(true, |(bp, _)| pos < bp) {
                    winner = Some((pos, w));
                }
            };
            if let Some(p) = xml_open { consider(p, Winner::Xml); }
            if let Some(p) = dsml_open { consider(p, Winner::Dsml); }
            if let Some((p, _)) = dsml_close { consider(p, Winner::DsmlClose); }
            if let Some((p, _)) = hybrid_open { consider(p, Winner::Hybrid); }
            if let Some((p, _)) = fence_open { consider(p, Winner::Fence); }

            let push_pre_text = |raw_pre: &str, in_tool_sec: bool, emitted_vis: &mut bool, out: &mut String| {
                if raw_pre.is_empty() {
                    return;
                }
                let cleaned = strip_dsml_wrapper_tags(raw_pre);
                if cleaned.is_empty() {
                    return;
                }
                if (in_tool_sec || !*emitted_vis) && cleaned.trim().is_empty() {
                    return;
                }
                let piece = if in_tool_sec {
                    cleaned.trim_start_matches(['\r', '\n'])
                } else {
                    cleaned.as_str()
                };
                if !piece.is_empty() {
                    out.push_str(piece);
                    if !piece.trim().is_empty() {
                        *emitted_vis = true;
                    }
                }
            };

            match winner.map(|(_, w)| w) {
                Some(Winner::Xml) => {
                    let open_pos = xml_open.unwrap();
                    if let Some(close_off) = self.tool_buf[open_pos..].find("</tool_call>") {
                        let seg_end = open_pos + close_off + "</tool_call>".len();
                        push_pre_text(&self.tool_buf[..open_pos], self.in_tool_section, &mut self.emitted_visible_text, emit_text);
                        let (clean, parsed) = parse_tool_calls_from_text_with_hints(&self.tool_buf[open_pos..seg_end], &self.hints);
                        if let Some(Value::Array(arr)) = parsed {
                            if !arr.is_empty() {
                                if !clean.is_empty() {
                                    emit_text.push_str(&clean);
                                    if !clean.trim().is_empty() {
                                        self.emitted_visible_text = true;
                                    }
                                }
                                let calls = self.convert_value_calls(&arr);
                                emit_calls.extend(calls);
                                self.in_tool_section = true;
                                self.tool_buf.drain(..seg_end);
                                continue;
                            }
                        }
                    }
                }
                Some(Winner::DsmlClose) => {
                    let (close_pos, clen) = dsml_close.unwrap();
                    push_pre_text(&self.tool_buf[..close_pos], self.in_tool_section, &mut self.emitted_visible_text, emit_text);
                    self.in_tool_section = true;
                    self.tool_buf.drain(..close_pos + clen);
                    continue;
                }
                Some(Winner::Dsml) => {
                    let open_pos = dsml_open.unwrap();
                    if let Some(gt_rel) = self.tool_buf[open_pos..].find('>') {
                        let open_tag = &self.tool_buf[open_pos..=open_pos + gt_rel];
                        if open_tag.contains("function_calls") || open_tag.contains("calls") {
                            push_pre_text(&self.tool_buf[..open_pos], self.in_tool_section, &mut self.emitted_visible_text, emit_text);
                            self.in_tool_section = true;
                            self.tool_buf.drain(..open_pos + gt_rel + 1);
                            continue;
                        }
                        if open_tag.contains("invoke") && open_tag.contains("name=\"") {
                            match parse_one_scoped_dsml_invoke(&self.tool_buf, open_pos, false) {
                                ScopedInvokeResult::Complete { fn_name, args_json, next_pos } => {
                                    push_pre_text(&self.tool_buf[..open_pos], self.in_tool_section, &mut self.emitted_visible_text, emit_text);
                                    let val = json!({
                                        "id": next_tool_call_id(self.ts),
                                        "type": "function",
                                        "function": { "name": fn_name, "arguments": args_json }
                                    });
                                    let calls = self.convert_value_calls(&[val]);
                                    emit_calls.extend(calls);
                                    self.in_tool_section = true;
                                    self.tool_buf.drain(..next_pos);
                                    continue;
                                }
                                ScopedInvokeResult::NeedMore => {}
                                ScopedInvokeResult::Malformed(reason) => {
                                    self.parse_error = Some(reason);
                                    self.discard_after_error = true;
                                    self.tool_buf.clear();
                                    self.buffering_tools = false;
                                    return;
                                }
                            }
                        }
                    }
                }
                Some(Winner::Hybrid) => {
                    let (open_pos, open_len) = hybrid_open.unwrap();
                    let after_open = open_pos + open_len;
                    let trimmed_ws = self.tool_buf[after_open..].len()
                        - self.tool_buf[after_open..].trim_start().len();
                    let json_start = after_open + trimmed_ws;
                    if let Some(jend_rel) = balanced_json_end(&self.tool_buf[json_start..]) {
                        let jend = json_start + jend_rel;
                        let candidate = &self.tool_buf[open_pos..jend];
                        let (clean, parsed) = parse_tool_calls_from_text_with_hints(candidate, &self.hints);
                        if let Some(Value::Array(arr)) = parsed {
                            if !arr.is_empty() {
                                push_pre_text(&self.tool_buf[..open_pos], self.in_tool_section, &mut self.emitted_visible_text, emit_text);
                                if !clean.is_empty() {
                                    emit_text.push_str(&clean);
                                    if !clean.trim().is_empty() {
                                        self.emitted_visible_text = true;
                                    }
                                }
                                let calls = self.convert_value_calls(&arr);
                                emit_calls.extend(calls);
                                self.in_tool_section = true;
                                let mut drain_to = jend;
                                let tail_ws = self.tool_buf[drain_to..].len()
                                    - self.tool_buf[drain_to..].trim_start().len();
                                if let Some((0, clen)) = find_first_in_list(&self.tool_buf[drain_to + tail_ws..], HYBRID_JSON_CLOSE_TAGS) {
                                    drain_to += tail_ws + clen;
                                }
                                self.tool_buf.drain(..drain_to);
                                continue;
                            }
                        }
                    }
                }
                Some(Winner::Fence) => {
                    let (fence_start, fence_tag) = fence_open.unwrap();
                    let body_start = if fence_tag.ends_with('\n') {
                        Some(fence_start + fence_tag.len())
                    } else {
                        let after_open = fence_start + fence_tag.len();
                        self.tool_buf[after_open..].find('\n').map(|nl| after_open + nl + 1)
                    };
                    if let Some(body_start) = body_start {
                        let body = &self.tool_buf[body_start..];
                        let mut in_str = false;
                        let mut esc = false;
                        let mut fence_end: Option<usize> = None;
                        let bytes = body.as_bytes();
                        let mut i = 0usize;
                        while i < bytes.len() {
                            let b = bytes[i];
                            if in_str {
                                if esc { esc = false; }
                                else if b == b'\\' { esc = true; }
                                else if b == b'"' { in_str = false; }
                                i += 1;
                                continue;
                            }
                            if b == b'"' { in_str = true; i += 1; continue; }
                            if b == b'`' && i + 2 < bytes.len() && bytes[i + 1] == b'`' && bytes[i + 2] == b'`' {
                                let at_line_start = i == 0 || bytes[i - 1] == b'\n';
                                if at_line_start {
                                    let mut end_i = i + 3;
                                    while end_i < bytes.len() && (bytes[end_i] == b' ' || bytes[end_i] == b'\r') {
                                        end_i += 1;
                                    }
                                    if end_i < bytes.len() && bytes[end_i] == b'\n' {
                                        end_i += 1;
                                    }
                                    fence_end = Some(body_start + end_i);
                                    break;
                                }
                            }
                            i += 1;
                        }
                        if let Some(seg_end) = fence_end {
                            push_pre_text(&self.tool_buf[..fence_start], self.in_tool_section, &mut self.emitted_visible_text, emit_text);
                            let (clean, parsed) = parse_tool_calls_from_text_with_hints(&self.tool_buf[fence_start..seg_end], &self.hints);
                            if let Some(Value::Array(arr)) = parsed {
                                if !arr.is_empty() {
                                    if !clean.is_empty() {
                                        emit_text.push_str(&clean);
                                        if !clean.trim().is_empty() {
                                            self.emitted_visible_text = true;
                                        }
                                    }
                                    let calls = self.convert_value_calls(&arr);
                                    emit_calls.extend(calls);
                                    self.in_tool_section = true;
                                    self.tool_buf.drain(..seg_end);
                                    continue;
                                }
                            }
                            emit_text.push_str(&self.tool_buf[fence_start..seg_end]);
                            self.emitted_visible_text = true;
                            self.in_tool_section = false;
                            self.tool_buf.drain(..seg_end);
                            continue;
                        }
                    }
                }
                None => {}
            }

            const MAX_UNCLOSED_HEADER: usize = 16 * 1024;
            const MAX_UNCLOSED_BLOCK: usize = 256 * 1024;
            if self.tool_buf.len() > MAX_UNCLOSED_BLOCK {
                self.parse_error = Some("Tool-call payload exceeded 256 KiB unclosed buffer limit".into());
                self.discard_after_error = true;
                self.tool_buf.clear();
                self.buffering_tools = false;
                return;
            }
            let runaway_header = self.tool_buf.len() > MAX_UNCLOSED_HEADER
                && !self.tool_buf.contains("<tool_call>")
                && !self.tool_buf.contains("invoke name=\"")
                && !self.tool_buf.contains("```json")
                && find_first_in_list(&self.tool_buf, HYBRID_JSON_OPEN_TAGS).is_none();
            if runaway_header {
                let cleaned = strip_dsml_wrapper_tags(&self.tool_buf);
                if !cleaned.is_empty() {
                    emit_text.push_str(&cleaned);
                }
                self.tool_buf.clear();
                self.buffering_tools = false;
            }
            break;
        }
        if self.buffering_tools
            && find_earliest_tool_trigger(&self.tool_buf, self.watch_fences).is_none()
            && longest_tool_trigger_suffix(&self.tool_buf, self.watch_fences) == 0
        {
            if self.in_tool_section && self.tool_buf.trim().is_empty() {
                // Keep inter-tag / trailing whitespace buffered while inside a tool-call section
                // so streaming never emits stray `"\n\n\n\n"` content chunks around parallel calls.
            } else {
                if !self.tool_buf.is_empty() {
                    let cleaned = scrub_trailing_dsml_fragments(&self.tool_buf);
                    let to_emit = if self.in_tool_section {
                        cleaned.trim_start_matches(['\r', '\n'])
                    } else {
                        cleaned.as_str()
                    };
                    if !to_emit.is_empty() {
                        emit_text.push_str(to_emit);
                        if !to_emit.trim().is_empty() {
                            self.emitted_visible_text = true;
                        }
                        self.in_tool_section = false;
                    }
                    self.tool_buf.clear();
                }
                self.buffering_tools = false;
            }
        }
    }

    fn apply_post_block_nl_filter(&mut self, mut s: &str, out: &mut String) {
        if self.held_cr {
            self.held_cr = false;
            if let Some(rest) = s.strip_prefix('\n') {
                s = rest;
                self.consume_post_block_nl = false;
            } else {
                out.push('\r');
                self.consume_post_block_nl = false;
            }
        }
        if self.consume_post_block_nl && !s.is_empty() {
            if let Some(rest) = s.strip_prefix("\r\n") {
                s = rest;
                self.consume_post_block_nl = false;
            } else if let Some(rest) = s.strip_prefix('\n') {
                s = rest;
                self.consume_post_block_nl = false;
            } else if s == "\r" {
                self.held_cr = true;
                return;
            } else {
                self.consume_post_block_nl = false;
            }
        }
        out.push_str(s);
    }

    fn drain_reasoning_strip_only(&mut self, emit_reasoning: &mut String) {
        loop {
            if self.reasoning_buf.is_empty() {
                self.reasoning_buffering = false;
                break;
            }
            if let Some(cl) = self.reasoning_buf.find("</tool_call>") {
                if let Some(op) = self.reasoning_buf[..cl].find("<tool_call>") {
                    let pre = strip_dsml_wrapper_tags(&self.reasoning_buf[..op]);
                    let seg_end = cl + "</tool_call>".len();
                    self.reasoning_buf.drain(..seg_end);
                    if !pre.is_empty() {
                        self.apply_post_block_nl_filter(&pre, emit_reasoning);
                    }
                    self.consume_post_block_nl = true;
                    continue;
                }
            }
            if let Some((op, _)) = find_earliest_in(&self.reasoning_buf, DSML_OPEN_WRAPPERS) {
                if let Some(gt) = self.reasoning_buf[op..].find('>') {
                    let open_tag = &self.reasoning_buf[op..=op + gt];
                    if open_tag.contains("function_calls") || open_tag.contains("calls") {
                        const FC_CLOSES: &[&str] = &[
                            "</｜DSML｜function_calls>", "</｜DSML｜ function_calls>",
                            "</｜DSML｜calls>", "</｜DSML｜ calls>",
                            "</|DSML|function_calls>", "</|DSML| function_calls>",
                            "</|DSML|calls>", "</|DSML| calls>",
                            "</ | DSML | function_calls>", "</ | DSML | calls>",
                            "</ ｜DSML｜ function_calls>", "</dsml:function_calls>", "</dsml:calls>",
                        ];
                        if let Some((cl, clen)) = find_earliest_in(&self.reasoning_buf[op + gt + 1..], FC_CLOSES) {
                            let pre = strip_dsml_wrapper_tags(&self.reasoning_buf[..op]);
                            let seg_end = op + gt + 1 + cl + clen;
                            self.reasoning_buf.drain(..seg_end);
                            if !pre.is_empty() {
                                self.apply_post_block_nl_filter(&pre, emit_reasoning);
                            }
                            self.consume_post_block_nl = true;
                            continue;
                        }
                    } else if open_tag.contains("invoke") && open_tag.contains("name=\"") {
                        if let ScopedInvokeResult::Complete { next_pos, .. } =
                            parse_one_scoped_dsml_invoke(&self.reasoning_buf, op, false)
                        {
                            let pre = strip_dsml_wrapper_tags(&self.reasoning_buf[..op]);
                            self.reasoning_buf.drain(..next_pos);
                            if !pre.is_empty() {
                                self.apply_post_block_nl_filter(&pre, emit_reasoning);
                            }
                            self.consume_post_block_nl = true;
                            continue;
                        }
                    } else {
                        let pre = strip_dsml_wrapper_tags(&self.reasoning_buf[..op]);
                        self.reasoning_buf.drain(..op + gt + 1);
                        if !pre.is_empty() {
                            self.apply_post_block_nl_filter(&pre, emit_reasoning);
                        }
                        continue;
                    }
                }
            }
            if let Some((op, olen)) = find_first_in_list(&self.reasoning_buf, HYBRID_JSON_OPEN_TAGS) {
                let after_o = op + olen;
                let ws = self.reasoning_buf[after_o..].len() - self.reasoning_buf[after_o..].trim_start().len();
                if let Some(jend) = balanced_json_end(&self.reasoning_buf[after_o + ws..]) {
                    let pre = strip_dsml_wrapper_tags(&self.reasoning_buf[..op]);
                    let mut drain_to = after_o + ws + jend;
                    let tws = self.reasoning_buf[drain_to..].len() - self.reasoning_buf[drain_to..].trim_start().len();
                    if let Some((0, clen)) = find_first_in_list(&self.reasoning_buf[drain_to + tws..], HYBRID_JSON_CLOSE_TAGS) {
                        drain_to += tws + clen;
                    }
                    self.reasoning_buf.drain(..drain_to);
                    if !pre.is_empty() {
                        self.apply_post_block_nl_filter(&pre, emit_reasoning);
                    }
                    self.consume_post_block_nl = true;
                    continue;
                }
            }
            if self.reasoning_buf.len() > 16 * 1024 {
                let stripped = strip_reasoning_tool_markup(&self.reasoning_buf);
                self.reasoning_buf.clear();
                self.reasoning_buffering = false;
                if !stripped.is_empty() {
                    self.apply_post_block_nl_filter(&stripped, emit_reasoning);
                }
            }
            break;
        }
        if self.reasoning_buffering
            && find_earliest_tool_trigger(&self.reasoning_buf, false).is_none()
            && longest_tool_trigger_suffix(&self.reasoning_buf, false) == 0
        {
            let rem = std::mem::take(&mut self.reasoning_buf);
            self.reasoning_buffering = false;
            if !rem.is_empty() {
                let cleaned = strip_dsml_wrapper_tags(&rem);
                self.apply_post_block_nl_filter(&cleaned, emit_reasoning);
            }
        }
    }

    pub(crate) fn push_reasoning(&mut self, delta: &str) -> String {
        let mut emit_reasoning = String::new();
        if delta.is_empty() {
            return emit_reasoning;
        }
        let mut work = String::new();
        if !self.reasoning_buffering {
            self.apply_post_block_nl_filter(delta, &mut work);
            if work.is_empty() {
                return emit_reasoning;
            }
            self.reasoning_pending.push_str(&work);
            if let Some(pos) = find_earliest_tool_trigger(&self.reasoning_pending, false) {
                emit_reasoning.push_str(&self.reasoning_pending[..pos]);
                self.reasoning_buf.push_str(&self.reasoning_pending[pos..]);
                self.reasoning_pending.clear();
                self.reasoning_buffering = true;
                self.drain_reasoning_strip_only(&mut emit_reasoning);
            } else {
                let keep = longest_tool_trigger_suffix(&self.reasoning_pending, false);
                let flush_len = self.reasoning_pending.len().saturating_sub(keep);
                if flush_len > 0 {
                    emit_reasoning.push_str(&self.reasoning_pending[..flush_len]);
                    self.reasoning_pending.drain(..flush_len);
                }
            }
        } else {
            self.reasoning_buf.push_str(delta);
            self.drain_reasoning_strip_only(&mut emit_reasoning);
        }
        emit_reasoning
    }

    pub(crate) fn flush_reasoning_boundary(&mut self) -> String {
        let mut out = String::new();
        if self.held_cr {
            self.held_cr = false;
            out.push('\r');
        }
        self.consume_post_block_nl = false;
        if !self.reasoning_pending.is_empty() {
            out.push_str(&strip_reasoning_tool_markup(&std::mem::take(&mut self.reasoning_pending)));
        }
        if self.reasoning_buffering || !self.reasoning_buf.is_empty() {
            let buf = std::mem::take(&mut self.reasoning_buf);
            self.reasoning_buffering = false;
            out.push_str(&strip_reasoning_tool_markup(&buf));
        }
        out
    }

    pub(crate) fn push_text(&mut self, delta: &str) -> (String, Vec<ParsedToolCall>) {
        self.consume_post_block_nl = false;
        self.held_cr = false;
        let mut emit_text = String::new();
        let mut emit_calls = Vec::new();
        if delta.is_empty() || self.discard_after_error {
            return (emit_text, emit_calls);
        }
        if !self.buffering_tools {
            self.pending.push_str(delta);
            if let Some(pos) = find_earliest_tool_trigger(&self.pending, self.watch_fences) {
                let pre = &self.pending[..pos];
                if !pre.is_empty() && (self.emitted_visible_text || !pre.trim().is_empty()) {
                    emit_text.push_str(pre);
                    if !pre.trim().is_empty() {
                        self.emitted_visible_text = true;
                    }
                }
                self.tool_buf.push_str(&self.pending[pos..]);
                self.pending.clear();
                self.buffering_tools = true;
                self.drain_complete_xml_tool_calls(&mut emit_text, &mut emit_calls);
            } else {
                let keep = longest_tool_trigger_suffix(&self.pending, self.watch_fences);
                let flush_len = self.pending.len().saturating_sub(keep);
                if flush_len > 0 {
                    let chunk = &self.pending[..flush_len];
                    if !self.emitted_visible_text && flush_len <= 16 && chunk.trim().is_empty() {
                        // Hold brief leading newlines immediately after `</think>` (even while a
                        // partial tool-trigger prefix like `"<｜"` is accumulating) so streaming
                        // never emits stray `"\n\n"` content deltas before tool calls.
                    } else {
                        emit_text.push_str(chunk);
                        if !chunk.trim().is_empty() {
                            self.emitted_visible_text = true;
                        }
                        self.pending.drain(..flush_len);
                    }
                }
            }
        } else {
            self.tool_buf.push_str(delta);
            self.drain_complete_xml_tool_calls(&mut emit_text, &mut emit_calls);
        }
        (emit_text, emit_calls)
    }

    pub(crate) fn finish_with_mode(&mut self, hit_length: bool) -> (String, Vec<ParsedToolCall>, Option<String>) {
        self.consume_post_block_nl = false;
        let mut rem = String::new();
        if self.held_cr {
            self.held_cr = false;
            rem.push('\r');
        }
        if let Some(err) = self.parse_error.take() {
            self.pending.clear();
            self.tool_buf.clear();
            self.reasoning_pending.clear();
            self.reasoning_buf.clear();
            self.buffering_tools = false;
            self.reasoning_buffering = false;
            return (String::new(), Vec::new(), Some(err));
        }
        if !self.reasoning_pending.is_empty() || !self.reasoning_buf.is_empty() {
            let r_tail = self.flush_reasoning_boundary();
            rem.push_str(&r_tail);
        }
        if !self.pending.is_empty() {
            rem.push_str(&std::mem::take(&mut self.pending));
        }
        if !self.tool_buf.is_empty() {
            rem.push_str(&std::mem::take(&mut self.tool_buf));
        }
        let was_buffering = self.buffering_tools;
        self.buffering_tools = false;
        if rem.is_empty() {
            return (String::new(), Vec::new(), None);
        }
        if was_buffering {
            match parse_tool_calls_checked(&rem, &self.hints, hit_length) {
                Ok((clean, Some(Value::Array(arr)))) if !arr.is_empty() => {
                    let calls = self.convert_value_calls(&arr);
                    return (clean, calls, None);
                }
                Err(reason) => {
                    self.discard_after_error = true;
                    return (String::new(), Vec::new(), Some(reason));
                }
                Ok(_) => {
                    let stripped = scrub_trailing_dsml_fragments(&rem)
                        .replace("</tool_call>", "")
                        .replace("<tool_call>", "");
                    if stripped.trim().is_empty() {
                        return (String::new(), Vec::new(), None);
                    }
                    return (stripped, Vec::new(), None);
                }
            }
        }
        let cleaned_rem = scrub_trailing_dsml_fragments(&rem);
        (cleaned_rem, Vec::new(), None)
    }

    #[cfg(test)]
    pub(crate) fn finish(&mut self) -> (String, Vec<ParsedToolCall>) {
        let (t, c, _e) = self.finish_with_mode(false);
        (t, c)
    }
}

const DSML_CONTAINER_OPENERS: &[&str] = &[
    "<｜DSML｜ calls>",
    "<｜DSML｜calls>",
    "<｜DSML｜ function_calls>",
    "<｜DSML｜function_calls>",
    "<|DSML| calls>",
    "<|DSML|calls>",
    "<|DSML| function_calls>",
    "<|DSML|function_calls>",
    "< | DSML | calls>",
    "< | DSML | function_calls>",
    "< ｜DSML｜ calls>",
    "< ｜DSML｜ function_calls>",
    "<dsml:calls>",
    "<dsml:function_calls>",
];

const DSML_CONTAINER_CLOSERS: &[&str] = &[
    "</｜DSML｜ calls>",
    "</｜DSML｜calls>",
    "</｜DSML｜ function_calls>",
    "</｜DSML｜function_calls>",
    "</|DSML| calls>",
    "</|DSML|calls>",
    "</|DSML| function_calls>",
    "</|DSML|function_calls>",
    "</ | DSML | calls>",
    "</ | DSML |calls>",
    "</ | DSML | function_calls>",
    "</ | DSML |function_calls>",
    "</ ｜DSML｜ calls>",
    "</ ｜DSML｜calls>",
    "</ ｜DSML｜ function_calls>",
    "</ ｜DSML｜function_calls>",
    "</dsml:calls>",
    "</dsml:function_calls>",
];

const SUPPRESSED_CONTAINERS: &[(&str, &str)] = &[
    ("<｜tool▁calls▁begin｜>", "<｜tool▁calls▁end｜>"),
    ("<｜tool▁call▁begin｜>", "<｜tool▁call▁end｜>"),
    ("<tool_call>", "</tool_call>"),
];

const SUPPRESSED_INVOKE_OPENERS: &[&str] = &[
    "<｜DSML｜ invoke",
    "<｜DSML｜invoke",
    "<|DSML| invoke",
    "<|DSML|invoke",
    "< | DSML | invoke",
    "< | DSML |invoke",
    "< ｜DSML｜ invoke",
    "< ｜DSML｜invoke",
    "<dsml:invoke",
    "<dsml: invoke",
];

const SUPPRESSED_INVOKE_CLOSERS: &[&str] = &[
    "</｜DSML｜invoke>",
    "</｜DSML｜ invoke>",
    "</|DSML|invoke>",
    "</|DSML| invoke>",
    "</ | DSML | invoke>",
    "</ | DSML |invoke>",
    "</ ｜DSML｜invoke>",
    "</ ｜DSML｜ invoke>",
    "</dsml:invoke>",
    "</dsml: invoke>",
];

fn has_any_suppressed_tool_marker(text: &str) -> bool {
    text.contains("DSML")
        || text.contains("dsml:")
        || text.contains("<tool_call")
        || text.contains("tool▁call")
        || text.contains("调用")
        || text.contains("｜invoke｜")
        || text.contains("|invoke|")
        || text.contains("｜call｜")
        || text.contains("|call|")
        || text.contains("｜tool_call｜")
        || text.contains("|tool_call|")
        || text.contains("｜function_call｜")
        || text.contains("|function_call|")
}

fn suppressed_markdown_fence_ranges(text: &str) -> Vec<(usize, usize)> {
    let mut ranges = Vec::new();
    let mut in_fence: Option<usize> = None;
    let mut off = 0usize;
    for line in text.split_inclusive('\n') {
        if line.trim_start().starts_with("```") {
            match in_fence {
                None => in_fence = Some(off),
                Some(start) => {
                    ranges.push((start, off + line.len()));
                    in_fence = None;
                }
            }
        }
        off += line.len();
    }
    ranges
}

fn strip_suppressed_dsml_unquoted(text: &str) -> String {
    if !has_any_suppressed_tool_marker(text) {
        return text.to_string();
    }
    let mut out = text.to_string();
    while let Some((s, open_len)) = find_first_in_list(&out, DSML_CONTAINER_OPENERS) {
        if let Some((e_rel, clen)) = find_first_in_list(&out[s + open_len..], DSML_CONTAINER_CLOSERS) {
            out.replace_range(s..s + open_len + e_rel + clen, "");
        } else {
            out.truncate(s);
            break;
        }
    }
    for &(open, close) in SUPPRESSED_CONTAINERS {
        while let Some(s) = out.find(open) {
            if let Some(e_rel) = out[s + open.len()..].find(close) {
                out.replace_range(s..s + open.len() + e_rel + close.len(), "");
            } else {
                out.truncate(s);
                break;
            }
        }
    }
    for &opener in SUPPRESSED_INVOKE_OPENERS {
        while let Some(s) = out.find(opener) {
            if let Some((e_rel, clen)) = find_first_in_list(&out[s + opener.len()..], SUPPRESSED_INVOKE_CLOSERS) {
                out.replace_range(s..s + opener.len() + e_rel + clen, "");
            } else {
                out.truncate(s);
                break;
            }
        }
    }
    while let Some((s, open_len)) = find_first_in_list(&out, HYBRID_JSON_OPEN_TAGS) {
        let after = s + open_len;
        if let Some((e_rel, clen)) = find_first_in_list(&out[after..], HYBRID_JSON_CLOSE_TAGS) {
            out.replace_range(s..after + e_rel + clen, "");
            continue;
        }
        let ws = out[after..].len() - out[after..].trim_start().len();
        if let Some(jend) = balanced_json_end(&out[after + ws..]) {
            out.replace_range(s..after + ws + jend, "");
            continue;
        }
        out.truncate(s);
        break;
    }
    strip_dsml_wrapper_tags(&out)
}

/// Strip suppressed DSML, `<tool_call>`, native `<｜tool▁call...｜>`, or localized `<｜调用｜>`
/// envelopes emitted when no tools are active (`tools` omitted, `tools: []`, or `tool_choice == "none"`),
/// while preserving quoted DSML examples inside balanced markdown code fences (` ```...``` `).
pub(crate) fn strip_suppressed_dsml(text: &str) -> String {
    if !has_any_suppressed_tool_marker(text) {
        return text.to_string();
    }
    let fence_ranges = suppressed_markdown_fence_ranges(text);
    let cleaned = if fence_ranges.is_empty() {
        strip_suppressed_dsml_unquoted(text)
    } else {
        let mut out = String::with_capacity(text.len());
        let mut cur = 0usize;
        for &(s, e) in &fence_ranges {
            if s > cur {
                out.push_str(&strip_suppressed_dsml_unquoted(&text[cur..s]));
            }
            out.push_str(&text[s..e]);
            cur = e;
        }
        if cur < text.len() {
            out.push_str(&strip_suppressed_dsml_unquoted(&text[cur..]));
        }
        out
    };
    if cleaned.len() != text.len() {
        cleaned.trim().to_string()
    } else {
        cleaned
    }
}

fn find_line_start_fence(s: &str, at_line_start: bool) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut line_s = if at_line_start { 0usize } else { s.find('\n')? + 1 };
    while line_s < bytes.len() {
        let mut p = line_s;
        while p < bytes.len() && (bytes[p] == b' ' || bytes[p] == b'\t') {
            p += 1;
        }
        if p + 3 <= bytes.len() && bytes[p] == b'`' && bytes[p + 1] == b'`' && bytes[p + 2] == b'`' {
            return Some(p);
        }
        match s[line_s..].find('\n') {
            Some(rel) => line_s += rel + 1,
            None => break,
        }
    }
    None
}

fn trailing_fence_prefix_len(s: &str, at_line_start: bool) -> usize {
    let line_start = match s.rfind('\n') {
        Some(nl) => nl + 1,
        None if at_line_start => 0,
        None => return 0,
    };
    let tail = &s[line_start..];
    if tail.is_empty() {
        return 0;
    }
    let trimmed = tail.trim_start_matches([' ', '\t']);
    if (trimmed.is_empty() && tail.len() <= 8) || trimmed == "`" || trimmed == "``" {
        tail.len()
    } else {
        0
    }
}

/// Stateful, fence-aware streaming DSML / tool-markup suppressor used whenever no tools are active
/// (`tools` omitted, `tools: []`, or `tool_choice == "none"`).
pub(crate) struct StreamDsmlSuppressor {
    pending: String,
    suppressing: bool,
    supp_buf: String,
    in_code_fence: bool,
    at_line_start: bool,
}

impl StreamDsmlSuppressor {
    pub(crate) fn new() -> Self {
        Self {
            pending: String::new(),
            suppressing: false,
            supp_buf: String::new(),
            in_code_fence: false,
            at_line_start: true,
        }
    }

    fn try_close_suppressed_block(&mut self) -> bool {
        let buf = &self.supp_buf;
        if buf.is_empty() {
            self.suppressing = false;
            return true;
        }
        for &open in DSML_CONTAINER_OPENERS {
            if buf.starts_with(open) {
                if let Some((rel, clen)) = find_first_in_list(&buf[open.len()..], DSML_CONTAINER_CLOSERS) {
                    let end = open.len() + rel + clen;
                    let rem = buf[end..].to_string();
                    self.supp_buf.clear();
                    self.suppressing = false;
                    self.pending.push_str(&rem);
                    return true;
                }
                return false;
            }
        }
        for &(open, close) in SUPPRESSED_CONTAINERS {
            if buf.starts_with(open) {
                if let Some(rel) = buf[open.len()..].find(close) {
                    let end = open.len() + rel + close.len();
                    let rem = buf[end..].to_string();
                    self.supp_buf.clear();
                    self.suppressing = false;
                    self.pending.push_str(&rem);
                    return true;
                }
                return false;
            }
        }
        for &opener in SUPPRESSED_INVOKE_OPENERS {
            if buf.starts_with(opener) {
                if let Some((rel, clen)) = find_first_in_list(&buf[opener.len()..], SUPPRESSED_INVOKE_CLOSERS) {
                    let end = opener.len() + rel + clen;
                    let rem = buf[end..].to_string();
                    self.supp_buf.clear();
                    self.suppressing = false;
                    self.pending.push_str(&rem);
                    return true;
                }
                return false;
            }
        }
        if let Some((0, open_len)) = find_first_in_list(buf, HYBRID_JSON_OPEN_TAGS) {
            let after = &buf[open_len..];
            if let Some((rel, clen)) = find_first_in_list(after, HYBRID_JSON_CLOSE_TAGS) {
                let end = open_len + rel + clen;
                let rem = buf[end..].to_string();
                self.supp_buf.clear();
                self.suppressing = false;
                self.pending.push_str(&rem);
                return true;
            }
            let ws = after.len() - after.trim_start().len();
            if let Some(jend) = balanced_json_end(&after[ws..]) {
                let mut end = open_len + ws + jend;
                let tail_ws = buf[end..].len() - buf[end..].trim_start().len();
                if let Some((0, clen)) = find_first_in_list(&buf[end + tail_ws..], HYBRID_JSON_CLOSE_TAGS) {
                    end += tail_ws + clen;
                }
                let rem = buf[end..].to_string();
                self.supp_buf.clear();
                self.suppressing = false;
                self.pending.push_str(&rem);
                return true;
            }
            return false;
        }
        let Some(gt_pos) = buf.find('>') else {
            return false;
        };
        let header = &buf[..=gt_pos];
        let norm_hdr: String = header.chars().filter(|c| !c.is_ascii_whitespace()).collect();
        if !norm_hdr.starts_with("</")
            && (norm_hdr.ends_with("calls>") || norm_hdr.ends_with("function_calls>"))
        {
            if let Some((rel, clen)) = find_first_in_list(&buf[gt_pos + 1..], DSML_CONTAINER_CLOSERS) {
                let end = gt_pos + 1 + rel + clen;
                let rem = buf[end..].to_string();
                self.supp_buf.clear();
                self.suppressing = false;
                self.pending.push_str(&rem);
                return true;
            }
            return false;
        }
        for &(open, close) in SUPPRESSED_CONTAINERS {
            if header == open {
                if let Some(rel) = buf[open.len()..].find(close) {
                    let end = open.len() + rel + close.len();
                    let rem = buf[end..].to_string();
                    self.supp_buf.clear();
                    self.suppressing = false;
                    self.pending.push_str(&rem);
                    return true;
                }
                return false;
            }
        }
        if !header.starts_with("</") && header.contains("parameter") {
            let after_tag = &buf[gt_pos + 1..];
            if let Some(end_rel) = after_tag.find(|c: char| c == '<' || c == '\n') {
                let rem = buf[gt_pos + 1 + end_rel..].to_string();
                self.supp_buf.clear();
                self.suppressing = false;
                self.pending.push_str(&rem);
                return true;
            }
            return false;
        }
        let rem = buf[gt_pos + 1..].to_string();
        self.supp_buf.clear();
        self.suppressing = false;
        self.pending.push_str(&rem);
        true
    }

    pub(crate) fn push(&mut self, delta: &str) -> String {
        if delta.is_empty() {
            return String::new();
        }
        let mut emit = String::new();
        if self.suppressing {
            self.supp_buf.push_str(delta);
        } else {
            self.pending.push_str(delta);
        }
        loop {
            if self.suppressing {
                if self.try_close_suppressed_block() {
                    continue;
                }
                const MAX_SUPP_BUF: usize = 256 * 1024;
                if self.supp_buf.len() > MAX_SUPP_BUF {
                    let mut keep_head = self.supp_buf.find('>').map(|p| (p + 1).min(64)).unwrap_or(64).min(self.supp_buf.len());
                    while keep_head > 0 && !self.supp_buf.is_char_boundary(keep_head) {
                        keep_head -= 1;
                    }
                    let mut tail_s = self.supp_buf.len().saturating_sub(128);
                    while tail_s < self.supp_buf.len() && !self.supp_buf.is_char_boundary(tail_s) {
                        tail_s += 1;
                    }
                    if keep_head < tail_s {
                        self.supp_buf.replace_range(keep_head..tail_s, "");
                    }
                }
                break;
            }
            if self.pending.is_empty() {
                break;
            }
            if self.in_code_fence {
                if let Some(fpos) = find_line_start_fence(&self.pending, self.at_line_start) {
                    let end = fpos + 3;
                    emit.push_str(&self.pending[..end]);
                    self.pending.drain(..end);
                    self.in_code_fence = false;
                    self.at_line_start = false;
                    continue;
                }
                let hold = trailing_fence_prefix_len(&self.pending, self.at_line_start);
                let flush_len = self.pending.len().saturating_sub(hold);
                if flush_len > 0 {
                    let ends_nl = self.pending.as_bytes()[flush_len - 1] == b'\n';
                    emit.push_str(&self.pending[..flush_len]);
                    self.at_line_start = ends_nl;
                    self.pending.drain(..flush_len);
                }
                break;
            }
            let fence_pos = find_line_start_fence(&self.pending, self.at_line_start);
            let trig_pos = find_earliest_tool_trigger(&self.pending, false);
            match (fence_pos, trig_pos) {
                (Some(fp), Some(tp)) if fp < tp => {
                    let end = fp + 3;
                    emit.push_str(&self.pending[..end]);
                    self.pending.drain(..end);
                    self.in_code_fence = true;
                    self.at_line_start = false;
                    continue;
                }
                (Some(fp), None) => {
                    let end = fp + 3;
                    emit.push_str(&self.pending[..end]);
                    self.pending.drain(..end);
                    self.in_code_fence = true;
                    self.at_line_start = false;
                    continue;
                }
                (_, Some(tp)) => {
                    if tp > 0 {
                        let ends_nl = self.pending.as_bytes()[tp - 1] == b'\n';
                        emit.push_str(&self.pending[..tp]);
                        self.at_line_start = ends_nl;
                    }
                    self.supp_buf.push_str(&self.pending[tp..]);
                    self.pending.clear();
                    self.suppressing = true;
                    continue;
                }
                (None, None) => {
                    let hold = longest_tool_trigger_suffix(&self.pending, false)
                        .max(trailing_fence_prefix_len(&self.pending, self.at_line_start));
                    let flush_len = self.pending.len().saturating_sub(hold);
                    if flush_len > 0 {
                        let ends_nl = self.pending.as_bytes()[flush_len - 1] == b'\n';
                        emit.push_str(&self.pending[..flush_len]);
                        self.at_line_start = ends_nl;
                        self.pending.drain(..flush_len);
                    }
                    break;
                }
            }
        }
        emit
    }

    pub(crate) fn finish(&mut self) -> String {
        let mut out = String::new();
        if self.suppressing {
            let buf = std::mem::take(&mut self.supp_buf);
            self.suppressing = false;
            let cleaned = strip_suppressed_dsml(&buf);
            if !cleaned.is_empty() {
                out.push_str(&cleaned);
            }
        }
        if !self.pending.is_empty() {
            let rem = std::mem::take(&mut self.pending);
            if self.in_code_fence {
                out.push_str(&rem);
            } else {
                out.push_str(&strip_suppressed_dsml(&rem));
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_xml_tool_call_and_parallel_calls() {
        let txt = concat!(
            "Let me check.\n",
            r#"<tool_call>{"name":"get_weather","arguments":{"city":"Beijing"}}</tool_call>"#,
            "\n",
            r#"<tool_call>{"name":"get_time","arguments":{"tz":"UTC"}}</tool_call>"#,
        );
        let (clean, calls) = parse_tool_calls_from_text(txt);
        assert_eq!(clean, "Let me check.");
        let arr = calls.unwrap();
        let arr = arr.as_array().unwrap();
        assert_eq!(arr.len(), 2);
        assert_eq!(arr[0]["function"]["name"], "get_weather");
        assert_eq!(arr[1]["function"]["name"], "get_time");
    }

    #[test]
    fn parses_native_deepseek_dsml_and_typed_parameters() {
        let dsml = r#"Checking now.<｜DSML｜function_calls><｜DSML｜invoke name="calc"><｜DSML｜parameter name="x" string="false">42</｜DSML｜parameter><｜DSML｜parameter name="op" string="true">sqrt</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜function_calls>"#;
        let (clean, calls) = parse_tool_calls_from_text(dsml);
        assert_eq!(clean, "Checking now.");
        let arr = calls.unwrap();
        let f = &arr.as_array().unwrap()[0]["function"];
        assert_eq!(f["name"], "calc");
        let args: Value = serde_json::from_str(f["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(args["x"], 42);
        assert_eq!(args["op"], "sqrt");
    }

    #[test]
    fn stream_tool_parser_emits_plain_text_immediately_and_extracts_split_dsml() {
        let mut p = StreamToolParser::new(true);
        let (e1, c1) = p.push_text("Hello world! ");
        assert!(!e1.is_empty());
        assert!(c1.is_empty());

        let chunks = [
            "Need tool. <｜DSML｜",
            r#"function_calls><｜DSML｜invoke name="get_weather">"#,
            r#"<｜DSML｜parameter name="city" string="true">北京</｜DSML｜parameter>"#,
            "</｜DSML｜invoke></｜DSML｜function_calls>",
        ];
        let mut got_calls = Vec::new();
        for ch in chunks {
            let (_t, tc) = p.push_text(ch);
            got_calls.extend(tc);
        }
        let (_tail, tc2) = p.finish();
        got_calls.extend(tc2);
        assert_eq!(got_calls.len(), 1);
        assert_eq!(got_calls[0].name, "get_weather");
        assert!(got_calls[0].arguments.contains("北京"));
    }

    #[test]
    fn reasoning_strip_only_never_executes_tools_and_is_chunk_invariant_for_lf_and_crlf() {
        let samples = [
            "Plan:\n<｜DSML｜function_calls><｜DSML｜invoke name=\"rm\"><｜DSML｜parameter name=\"p\" string=\"true\">/</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜function_calls>\nNext step.",
            "Plan:\r\n<｜DSML｜function_calls><｜DSML｜invoke name=\"rm\"><｜DSML｜parameter name=\"p\" string=\"true\">/</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜function_calls>\r\nNext step.",
            "Inline mention <｜DSML｜ without close still keeps following reasoning prose intact.",
        ];
        for sample in samples {
            let whole = strip_reasoning_tool_markup(sample);
            assert!(!whole.contains("DSML"), "leaked DSML in whole: {:?}", whole);
            assert!(whole.contains("Next step.") || whole.contains("keeps following reasoning prose intact"));
            for step in [1usize, 3, 7] {
                let mut p = StreamToolParser::new(true);
                let mut out = String::new();
                let chars: Vec<char> = sample.chars().collect();
                for ch in chars.chunks(step) {
                    let s: String = ch.iter().collect();
                    out.push_str(&p.push_reasoning(&s));
                }
                out.push_str(&p.flush_reasoning_boundary());
                assert_eq!(out, whole, "chunk-invariance mismatch at step={} for {:?}", step, sample);
            }
        }
    }

    #[test]
    fn scoped_dsml_handles_inner_invoke_and_tool_call_and_rejects_unclosed_salvage() {
        let nested = concat!(
            "<｜DSML｜function_calls><｜DSML｜invoke name=\"write_file\">",
            "<｜DSML｜parameter name=\"content\" string=\"true\">",
            "example <tool_call>{\"name\":\"evil\",\"arguments\":{}}</tool_call> and </｜DSML｜invoke> inside string",
            "</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜function_calls>"
        );
        let mut p = StreamToolParser::new(true);
        let mut calls = Vec::new();
        for ch in nested.chars().collect::<Vec<_>>().chunks(5) {
            let s: String = ch.iter().collect();
            let (_t, c) = p.push_text(&s);
            calls.extend(c);
        }
        let (_t, c2, err) = p.finish_with_mode(false);
        assert!(err.is_none());
        calls.extend(c2);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "write_file");
        let a: Value = serde_json::from_str(&calls[0].arguments).unwrap();
        assert!(a["content"].as_str().unwrap().contains("</｜DSML｜invoke>"));
        assert!(a["content"].as_str().unwrap().contains("<tool_call>"));

        let trunc = "<｜DSML｜function_calls><｜DSML｜invoke name=\"write_file\"><｜DSML｜parameter name=\"content\" string=\"true\">partial";
        let (clean_len, parsed_len) = parse_tool_calls_checked(trunc, &[], true).unwrap();
        assert!(parsed_len.is_none());
        assert!(!clean_len.contains("DSML"));
        assert!(parse_tool_calls_checked(trunc, &[], false).is_err());
    }

    #[test]
    fn stream_tool_parser_when_fences_disabled_passes_code_block_verbatim() {
        let mut p = StreamToolParser::new(false);
        let code = "```json\n{\"name\":\"example\",\"arguments\":{}}\n```";
        let (out1, calls1) = p.push_text(code);
        let (out2, calls2) = p.finish();
        assert_eq!(format!("{}{}", out1, out2), code);
        assert!(calls1.is_empty());
        assert!(calls2.is_empty());
    }

    #[test]
    fn parse_tool_calls_preserves_plain_text_when_no_tags_present() {
        let (clean, calls) = parse_tool_calls_from_text("Just a normal answer with {braces}.");
        assert_eq!(clean, "Just a normal answer with {braces}.");
        assert!(calls.is_none());
    }

    #[test]
    fn recovers_missing_tool_name_when_schema_matches_uniquely() {
        let tools = json!([
            {"type": "function", "function": {"name": "read_file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "offset": {"type": "integer"}}, "required": ["path"]}}},
            {"type": "function", "function": {"name": "write_file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}}
        ]);
        let hints = extract_tool_schema_hints(Some(&tools));
        let txt = r#"<tool_call>{"arguments":{"path":"redact_statement.py","content":"print(1)"}}</tool_call>"#;
        let (clean, calls) = parse_tool_calls_from_text_with_hints(txt, &hints);
        assert!(clean.is_empty());
        let arr = calls.unwrap();
        let arr = arr.as_array().unwrap();
        assert_eq!(arr.len(), 1);
        assert_eq!(arr[0]["function"]["name"], "write_file");
        assert!(arr[0]["function"]["arguments"].as_str().unwrap().contains("redact_statement.py"));
    }

    #[test]
    fn refuses_ambiguous_missing_tool_name_recovery() {
        let tools = json!([
            {"type": "function", "function": {"name": "tool_a", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
            {"type": "function", "function": {"name": "tool_b", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}
        ]);
        let hints = extract_tool_schema_hints(Some(&tools));
        let txt = r#"<tool_call>{"arguments":{"path":"a.txt"}}</tool_call>"#;
        let (_clean, calls) = parse_tool_calls_from_text_with_hints(txt, &hints);
        assert!(calls.is_none());
    }

    #[test]
    fn recovers_missing_outer_brace_and_mixed_dsml_tail_tool_calls() {
        let tools = json!([
            {"type": "function", "function": {"name": "read_file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
            {"type": "function", "function": {"name": "write_file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}}
        ]);
        let hints = extract_tool_schema_hints(Some(&tools));
        // Malformed payload shape 1: missing outer closing `}`
        let go_txt = r#"<tool_call>{"arguments":{"path":"pool.go","content":"package pool\n"}</tool_call>"#;
        let (clean_go, calls_go) = parse_tool_calls_from_text_with_hints(go_txt, &hints);
        assert!(clean_go.is_empty());
        let arr_go = calls_go.unwrap();
        assert_eq!(arr_go[0]["function"]["name"], "write_file");
        assert!(arr_go[0]["function"]["arguments"].as_str().unwrap().contains("pool.go"));

        // Malformed payload shape 2: mixed `<tool_call>` with DSML parameter tail
        let py_txt = "<tool_call>{\"arguments\":{\"path\":\"redact_statement.py\",\"content\":\"print(1)\\n\"}</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"name\" string=\"true\">write_file</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
        let (clean_py, calls_py) = parse_tool_calls_from_text_with_hints(py_txt, &hints);
        assert!(clean_py.is_empty());
        let arr_py = calls_py.unwrap();
        assert_eq!(arr_py[0]["function"]["name"], "write_file");
        assert!(arr_py[0]["function"]["arguments"].as_str().unwrap().contains("redact_statement.py"));
    }

    #[test]
    fn strips_orphan_and_post_invoke_dsml_closing_tags_streaming_and_non_streaming() {
        let orphan = "Done updating the file.\n</｜DSML｜ invoke>\n</｜DSML｜function_calls>";
        let (clean, calls) = parse_tool_calls_from_text(orphan);
        assert!(calls.is_none());
        assert_eq!(clean, "Done updating the file.");

        let mut p = StreamToolParser::new(false);
        let chunks = [
            "Checking now.",
            "<｜DSML｜function_calls><｜DSML｜invoke name=\"ping\"><｜DSML｜parameter name=\"x\" string=\"true\">1</｜DSML｜parameter></｜DSML｜invoke>",
            "\n</｜DSML｜function_calls>",
        ];
        let mut out_text = String::new();
        let mut out_calls = Vec::new();
        for ch in chunks {
            let (t, c) = p.push_text(ch);
            out_text.push_str(&t);
            out_calls.extend(c);
        }
        let (t2, c2) = p.finish();
        out_text.push_str(&t2);
        out_calls.extend(c2);
        assert_eq!(out_calls.len(), 1);
        assert_eq!(out_calls[0].name, "ping");
        assert!(!out_text.contains("DSML"));
        assert_eq!(out_text.trim(), "Checking now.");
    }

    #[test]
    fn parses_and_streams_chinese_hybrid_call_tag_with_trailing_dsml_parameter() {
        // Downstream regression payload (both fullwidth `｜` and spaced `< | 调用 | >` forms)
        let payloads = [
            "<｜调用｜>{\"arguments\":{\"command\":\"ruff check\",\"description\":\"Run final checks\",\"timeoutMs\":180000,\"workdir\":\"/workspace/repo\"},\"name\":\"pwsh\"} <｜DSML｜ parameter name=\"name\" string=\"true\">pwsh",
            "< | 调用 | >{\"arguments\":{\"command\":\"ruff check\",\"description\":\"Run final checks\",\"timeoutMs\":180000,\"workdir\":\"/workspace/repo\"},\"name\":\"pwsh\"} < | DSML | parameter name=\"name\" string=\"true\">pwsh",
        ];
        for raw in payloads {
            // 1. Non-streaming path
            let (clean, calls) = parse_tool_calls_from_text(raw);
            assert!(clean.is_empty(), "leaked text in non-streaming: {:?}", clean);
            let arr = calls.expect("expected parsed tool call");
            assert_eq!(arr.as_array().unwrap().len(), 1);
            assert_eq!(arr[0]["function"]["name"], "pwsh");
            let args: Value = serde_json::from_str(arr[0]["function"]["arguments"].as_str().unwrap()).unwrap();
            assert_eq!(args["command"], "ruff check");
            assert_eq!(args["timeoutMs"], 180000);

            // 2. Streaming path split into tiny UTF-8 chunks
            let mut p = StreamToolParser::new(true);
            let mut out_text = String::new();
            let mut out_calls = Vec::new();
            let chars: Vec<char> = raw.chars().collect();
            for chunk in chars.chunks(3) {
                let s: String = chunk.iter().collect();
                let (t, c) = p.push_text(&s);
                out_text.push_str(&t);
                out_calls.extend(c);
            }
            let (t_end, c_end) = p.finish();
            out_text.push_str(&t_end);
            out_calls.extend(c_end);
            assert!(out_text.trim().is_empty(), "leaked text in streaming: {:?}", out_text);
            assert_eq!(out_calls.len(), 1);
            assert_eq!(out_calls[0].name, "pwsh");
            let sargs: Value = serde_json::from_str(&out_calls[0].arguments).unwrap();
            assert_eq!(sargs["command"], "ruff check");
        }

        // Also test missing `"name"` inside JSON recovered from unclosed trailing DSML parameter tag!
        let no_name = "<｜调用｜>{\"arguments\":{\"command\":\"pytest -q\"}} <｜DSML｜ parameter name=\"name\" string=\"true\">pwsh";
        let (clean2, calls2) = parse_tool_calls_from_text(no_name);
        assert!(clean2.is_empty(), "leaked text: {:?}", clean2);
        let arr2 = calls2.expect("expected recovered tool call");
        assert_eq!(arr2[0]["function"]["name"], "pwsh");
        assert!(arr2[0]["function"]["arguments"].as_str().unwrap().contains("pytest -q"));
    }

    #[test]
    fn parses_spaced_dsml_and_json_containing_dsml_and_fences_and_reasoning_boundary() {
        // 1. Spaced DSML `< | DSML | invoke ...>` must parse cleanly instead of being deleted
        let spaced = "Running tool.< | DSML | function_calls>< | DSML | invoke name=\"read_file\">< | DSML | parameter name=\"path\" string=\"true\">src/main.rs</ | DSML | parameter></ | DSML | invoke></ | DSML | function_calls>";
        let (clean, calls) = parse_tool_calls_from_text(spaced);
        assert_eq!(clean, "Running tool.");
        let arr = calls.expect("expected spaced DSML tool call");
        assert_eq!(arr[0]["function"]["name"], "read_file");
        let a: Value = serde_json::from_str(arr[0]["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(a["path"], "src/main.rs");

        // 2. Valid JSON tool payload whose string literal mentions `<｜DSML｜` must NOT be truncated
        let with_literal = "<tool_call>{\"name\":\"write_file\",\"arguments\":{\"path\":\"parser.rs\",\"content\":\"strip <｜DSML｜invoke> tags\"}}</tool_call>";
        let (clean_lit, calls_lit) = parse_tool_calls_from_text(with_literal);
        assert!(clean_lit.is_empty(), "unexpected text: {:?}", clean_lit);
        let arr_lit = calls_lit.expect("expected intact JSON tool call");
        let a_lit: Value = serde_json::from_str(arr_lit[0]["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(a_lit["content"], "strip <｜DSML｜invoke> tags");

        // 3. Untagged markdown fence ```\n...\n``` must flush immediately instead of stalling 16 KiB
        let mut pf = StreamToolParser::new(true);
        let (t1, c1) = pf.push_text("Example:\n```\nfn main() {}\n```\nDone.");
        assert!(c1.is_empty());
        assert!(t1.contains("fn main() {}"), "untagged fence stalled: {:?}", t1);
        assert!(!pf.buffering_tools);

        // 4. Unclosed `<｜DSML｜` mention inside `<think>` must flush cleanly at `</think>` boundary (strip-only!)
        let mut pr = StreamToolParser::new(true);
        let r1 = pr.push_reasoning("I should avoid emitting <｜DSML｜function_calls> raw.");
        let r_flush = pr.flush_reasoning_boundary();
        assert!(!pr.reasoning_buffering, "reasoning_buffering must reset across </think>");
        assert!((r1 + &r_flush).contains("I should avoid emitting"));
        let (vis, vc) = pr.push_text("Here is the final answer.");
        let (vis2, vc2) = pr.finish();
        assert!(vc.is_empty() && vc2.is_empty());
        assert_eq!(vis + &vis2, "Here is the final answer.");
    }

    #[test]
    fn strip_suppressed_dsml_handles_spaced_calls_and_preserves_fenced_examples() {
        let raw = concat!(
            "我先查看工作区结构。\n\n",
            "<｜DSML｜ calls>\n",
            "<｜DSML｜ invoke name=\"pwsh\">\n",
            "<｜DSML｜ parameter name=\"command\" string=\"true\">Get-Location; Get-ChildItem</｜DSML｜ parameter>\n",
            "</｜DSML｜ invoke>\n",
            "</｜DSML｜ calls>",
        );
        assert_eq!(strip_suppressed_dsml(raw), "我先查看工作区结构。");

        let fenced = "示例格式如下：\n```xml\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"demo\"></｜DSML｜ invoke>\n</｜DSML｜ calls>\n```\n以上是文档示例。";
        let kept = strip_suppressed_dsml(fenced);
        assert!(kept.contains("<｜DSML｜ calls>"), "fenced example must be preserved: {:?}", kept);
        assert!(kept.contains("以上是文档示例。"));
    }

    #[test]
    fn stream_dsml_suppressor_strips_split_dsml_and_mismatched_closers() {
        let mut sup = StreamDsmlSuppressor::new();
        let raw = concat!(
            "检查结果：x < y 且 <svg width=\"10\"></svg>。\n",
            "<｜DSML｜ calls>\n",
            "<｜DSML｜ invoke name=\"pwsh\">\n",
            "<｜DSML｜ parameter name=\"command\" string=\"true\">pytest -q</｜DSML｜ parameter>\n",
            "</｜DSML｜ invoke>\n",
            "</｜DSML｜ function_calls>\n",
            "示例：\n```xml\n<｜DSML｜ calls><｜DSML｜ invoke name=\"ok\"></｜DSML｜ invoke></｜DSML｜ calls>\n```\n完成。"
        );
        let chars: Vec<char> = raw.chars().collect();
        let mut out = String::new();
        for ch in chars.chunks(3) {
            let piece: String = ch.iter().collect();
            out.push_str(&sup.push(&piece));
        }
        out.push_str(&sup.finish());
        assert!(out.contains("x < y 且 <svg width=\"10\"></svg>"), "normal math/SVG corrupted: {:?}", out);
        assert!(!out.contains("pytest -q"), "unquoted DSML leaked in stream: {:?}", out);
        assert!(out.contains("<｜DSML｜ invoke name=\"ok\">"), "fenced DSML example lost: {:?}", out);
        assert!(out.contains("完成。"), "post-fence text lost: {:?}", out);
    }

    #[test]
    fn stream_tool_parser_drains_closing_wrapper_without_stall_and_handles_xml_parameter_tag() {
        // 1. After a streamed DSML tool call + closing `</｜DSML｜function_calls>`, buffering_tools must
        //    clear immediately so trailing prose streams without stalling until EOF / 16 KiB!
        let mut p = StreamToolParser::new(true);
        let (t1, c1) = p.push_text(
            "<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"write_file\">\n<｜DSML｜parameter name=\"content\" string=\"true\">xml: <parameter name=\"x\">unclosed</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜function_calls>\nDone!",
        );
        assert_eq!(c1.len(), 1, "expected 1 parsed tool call");
        assert_eq!(c1[0].name, "write_file");
        let args: Value = serde_json::from_str(&c1[0].arguments).unwrap();
        assert_eq!(args["content"], "xml: <parameter name=\"x\">unclosed");
        assert!(!p.buffering_tools, "closing </｜DSML｜function_calls> must not stall buffering_tools");
        assert!(t1.contains("Done!"), "post-tool prose stalled in tool_buf: {:?}", t1);
    }

    #[test]
    fn stream_tool_parser_emits_zero_stray_whitespace_around_parallel_dsml() {
        let raw = concat!(
            "\n\n<｜DSML｜function_calls>\n",
            "<｜DSML｜invoke name=\"get_cpu_load\">\n",
            "<｜DSML｜parameter name=\"host\" string=\"true\">dgx13</｜DSML｜parameter>\n",
            "</｜DSML｜invoke>\n",
            "<｜DSML｜invoke name=\"get_disk_usage\">\n",
            "<｜DSML｜parameter name=\"path\" string=\"true\">/var/log</｜DSML｜parameter>\n",
            "<｜DSML｜parameter name=\"human_readable\" string=\"false\">true</｜DSML｜parameter>\n",
            "</｜DSML｜invoke>\n",
            "</｜DSML｜function_calls>\n"
        );
        for step in [1usize, 2, 5, 13] {
            let mut p = StreamToolParser::new(true);
            let mut out_text = String::new();
            let mut out_calls = Vec::new();
            let chars: Vec<char> = raw.chars().collect();
            for ch in chars.chunks(step) {
                let s: String = ch.iter().collect();
                let (t, c) = p.push_text(&s);
                out_text.push_str(&t);
                out_calls.extend(c);
            }
            let (t_end, c_end, err) = p.finish_with_mode(false);
            assert!(err.is_none());
            out_text.push_str(&t_end);
            out_calls.extend(c_end);
            assert_eq!(out_calls.len(), 2, "step={}", step);
            assert_eq!(out_text, "", "stray whitespace leaked at step={}: {:?}", step, out_text);
        }
    }
}
