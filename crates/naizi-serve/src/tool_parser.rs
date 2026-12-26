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
            out.truncate(pos);
            break;
        }
    }
    out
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

    //Fallback 1: Native DeepSeek-V4.1 DSML (`<｜DSML｜function_calls>`, `<｜DSML｜invoke name="...">`, `<dsml:invoke ...>`, ASCII `|DSML|`)
    //UTF-8 safe (uses exact matched tag `.len()`, respects `string="true"` vs `string="false"`, preserves clean pre-DSML prose!).
    let find_first_tag = |hay: &str, tags: &[&str]| -> Option<(usize, usize)> {
        let mut best: Option<(usize, usize)> = None;
        for &t in tags {
            if let Some(pos) = hay.find(t) {
                if best.map_or(true, |(bp, _)| pos < bp) {
                    best = Some((pos, t.len()));
                }
            }
        }
        best
    };
    const INVOKE_CLOSE_TAGS: &[&str] = &[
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
    const PARAM_CLOSE_TAGS: &[&str] = &[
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
    const DSML_OPEN_WRAPPERS: &[&str] = &[
        "<｜DSML｜",
        "<|DSML|",
        "< | DSML |",
        "< ｜DSML｜",
        "<dsml:",
    ];
    let mut dsml_calls = Vec::new();
    let first_dsml_pos = find_first_tag(text, DSML_OPEN_WRAPPERS).map(|(p, _)| p);
    let mut scan = first_dsml_pos.unwrap_or(text.len());
    while let Some(rel) = text[scan..].find("invoke name=\"") {
        let name_start = scan + rel + 13;
        let Some(name_end_rel) = text[name_start..].find('"') else { break };
        let fn_name = text[name_start..name_start + name_end_rel].trim();
        let after_quote = name_start + name_end_rel + 1;
        let Some(open_gt) = text[after_quote..].find('>') else { break };
        let body_start = after_quote + open_gt + 1;
        let (body_end, next_scan) = match find_first_tag(&text[body_start..], INVOKE_CLOSE_TAGS) {
            Some((end_rel, tag_len)) => (body_start + end_rel, body_start + end_rel + tag_len),
            None => match text[body_start..].find("invoke name=\"") {
                Some(nxt) => (body_start + nxt, body_start + nxt),
                None => (text.len(), text.len()),
            },
        };
        let body = &text[body_start..body_end];
        let mut args_map = serde_json::Map::new();
        let mut pscan = 0usize;
        while let Some(prel) = body[pscan..].find("parameter ") {
            let tag_s = pscan + prel;
            let Some(gt_rel) = body[tag_s..].find('>') else { break };
            let open_tag = &body[tag_s..tag_s + gt_rel];
            let Some(n_rel) = open_tag.find("name=\"") else {
                pscan = tag_s + gt_rel + 1;
                continue;
            };
            let ns = n_rel + 6;
            let Some(ne) = open_tag[ns..].find('"') else {
                pscan = tag_s + gt_rel + 1;
                continue;
            };
            let pname = &open_tag[ns..ns + ne];
            let force_string = open_tag.contains("string=\"true\"");
            let val_s = tag_s + gt_rel + 1;
            let (val_e_rel, pclose_len) = match find_first_tag(&body[val_s..], PARAM_CLOSE_TAGS) {
                Some(pair) => pair,
                None => {
                    // Recover unclosed trailing parameter value up to the next DSML tag or end of invoke body.
                    let next_tag = body[val_s..].find('<').unwrap_or(body.len() - val_s);
                    (next_tag, 0)
                }
            };
            let raw_v = &body[val_s..val_s + val_e_rel];
            let jv = if force_string {
                Value::String(raw_v.to_string())
            } else {
                let tr = raw_v.trim();
                serde_json::from_str::<Value>(tr).unwrap_or_else(|_| Value::String(tr.to_string()))
            };
            args_map.insert(pname.to_string(), jv);
            pscan = val_s + val_e_rel + pclose_len;
        }
        if !fn_name.is_empty() {
            dsml_calls.push(json!({
                "id": next_tool_call_id(ts),
                "type": "function",
                "function": {
                    "name": fn_name,
                    "arguments": Value::Object(args_map).to_string()
                }
            }));
        }
        scan = next_scan;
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

///Incremental streaming tool-call parser shared by OpenAI `/v1/chat/completions` & Anthropic `/v1/messages`.
///Streams normal prose with zero delay, intercepts `<tool_call>`, DSML, and (when `tools` present) fenced JSON
///without leaking markup into `delta.content`, and emits incremental `tool_calls` / `tool_use` blocks!
pub(crate) struct StreamToolParser {
    pub(crate) watch_fences: bool,
    pub(crate) buffering_tools: bool,
    pub(crate) pending: String,
    pub(crate) tool_buf: String,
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
            pending: String::new(),
            tool_buf: String::new(),
            next_call_idx: 0,
            ts: now_unix(),
            hints,
        }
    }

    pub(crate) fn convert_value_calls(&mut self, arr: &[Value]) -> Vec<ParsedToolCall> {
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            let name = item
                .pointer("/function/name")
                .and_then(|v| v.as_str())
                .unwrap_or("unknown")
                .to_string();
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
        loop {
            //1. Complete `<tool_call>...</tool_call>` block
            if let Some(close_rel) = self.tool_buf.find("</tool_call>") {
                if self.tool_buf[..close_rel].contains("<tool_call>") {
                    let seg_end = close_rel + "</tool_call>".len();
                    let (clean, parsed) = parse_tool_calls_from_text_with_hints(&self.tool_buf[..seg_end], &self.hints);
                    if let Some(Value::Array(arr)) = parsed {
                        if !arr.is_empty() {
                            if !clean.is_empty() {
                                emit_text.push_str(&clean);
                            }
                            let calls = self.convert_value_calls(&arr);
                            emit_calls.extend(calls);
                            self.tool_buf.drain(..seg_end);
                            continue;
                        }
                    }
                }
            }
            //2. Complete DSML `<...invoke name="...">...</...invoke>` block (supports spaced `</｜DSML｜ invoke>` too!)
            let dsml_close = [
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
            ]
            .iter()
            .filter_map(|t| self.tool_buf.find(t).map(|p| (p, t.len())))
            .min_by_key(|&(p, _)| p);
            if let Some((close_rel, clen)) = dsml_close {
                if self.tool_buf[..close_rel].contains("invoke name=\"") {
                    let seg_end = close_rel + clen;
                    let (clean, parsed) = parse_tool_calls_from_text(&self.tool_buf[..seg_end]);
                    if let Some(Value::Array(arr)) = parsed {
                        if !arr.is_empty() {
                            if !clean.is_empty() {
                                emit_text.push_str(&clean);
                            }
                            let calls = self.convert_value_calls(&arr);
                            emit_calls.extend(calls);
                            self.tool_buf.drain(..seg_end);
                            continue;
                        }
                    }
                }
            }
            //2b. Complete hybrid `<｜调用｜>{...}` / `< | 调用 | >{...}` / `<｜invoke｜>{...}` balanced JSON call
            if let Some((open_pos, open_len)) = find_first_in_list(&self.tool_buf, HYBRID_JSON_OPEN_TAGS) {
                let after_open = open_pos + open_len;
                let trimmed_ws = self.tool_buf[after_open..].len()
                    - self.tool_buf[after_open..].trim_start().len();
                let json_start = after_open + trimmed_ws;
                if let Some(jend_rel) = balanced_json_end(&self.tool_buf[json_start..]) {
                    let jend = json_start + jend_rel;
                    // Only drain mid-stream if the JSON already carries a resolvable tool name (or schema match);
                    // otherwise hold until `finish()` so a trailing `<｜DSML｜ parameter name="name">` can supply it!
                    let candidate = &self.tool_buf[open_pos..jend];
                    let (clean, parsed) = parse_tool_calls_from_text_with_hints(candidate, &self.hints);
                    if let Some(Value::Array(arr)) = parsed {
                        if !arr.is_empty() {
                            if open_pos > 0 {
                                let pre = strip_dsml_wrapper_tags(&self.tool_buf[..open_pos]);
                                if !pre.is_empty() {
                                    emit_text.push_str(&pre);
                                }
                            }
                            if !clean.is_empty() {
                                emit_text.push_str(&clean);
                            }
                            let calls = self.convert_value_calls(&arr);
                            emit_calls.extend(calls);
                            // Also consume an immediately-following closing tag if present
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
            //3. Complete fenced ```json / ```\n / ```\r\n block: parse tool call OR release non-tool markdown immediately!
            if self.watch_fences {
                let earliest_fence = STREAM_TOOL_TAGS_FENCE
                    .iter()
                    .filter_map(|&tag| self.tool_buf.find(tag).map(|pos| (pos, tag)))
                    .min_by_key(|&(pos, _)| pos);
                if let Some((fence_start, fence_tag)) = earliest_fence {
                    let body_start = if fence_tag.ends_with('\n') {
                        Some(fence_start + fence_tag.len())
                    } else {
                        let after_open = fence_start + fence_tag.len();
                        self.tool_buf[after_open..].find('\n').map(|nl| after_open + nl + 1)
                    };
                    if let Some(body_start) = body_start {
                        let body = &self.tool_buf[body_start..];
                        // Scan JSON string/escape state so ``` inside a string literal never prematurely closes the fence.
                        let mut in_str = false;
                        let mut esc = false;
                        let mut fence_end: Option<usize> = None;
                        let bytes = body.as_bytes();
                        let mut i = 0usize;
                        while i < bytes.len() {
                            let b = bytes[i];
                            if in_str {
                                if esc {
                                    esc = false;
                                } else if b == b'\\' {
                                    esc = true;
                                } else if b == b'"' {
                                    in_str = false;
                                }
                                i += 1;
                                continue;
                            }
                            if b == b'"' {
                                in_str = true;
                                i += 1;
                                continue;
                            }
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
                            let (clean, parsed) = parse_tool_calls_from_text_with_hints(&self.tool_buf[..seg_end], &self.hints);
                            if let Some(Value::Array(arr)) = parsed {
                                if !arr.is_empty() {
                                    if !clean.is_empty() {
                                        emit_text.push_str(&clean);
                                    }
                                    let calls = self.convert_value_calls(&arr);
                                    emit_calls.extend(calls);
                                    self.tool_buf.drain(..seg_end);
                                    continue;
                                }
                            }
                            // Normal markdown code/JSON block (not a tool call) — flush verbatim immediately!
                            emit_text.push_str(&self.tool_buf[..seg_end]);
                            self.tool_buf.drain(..seg_end);
                            continue;
                        }
                    }
                }
            }
            //4. Runaway silent-buffer safety cap (16 KiB unclosed header / 256 KiB unclosed block)
            const MAX_UNCLOSED_HEADER: usize = 16 * 1024;
            const MAX_UNCLOSED_BLOCK: usize = 256 * 1024;
            let runaway = self.tool_buf.len() > MAX_UNCLOSED_BLOCK
                || (self.tool_buf.len() > MAX_UNCLOSED_HEADER
                    && !self.tool_buf.contains("<tool_call>")
                    && !self.tool_buf.contains("invoke name=\"")
                    && !self.tool_buf.contains("```json")
                    && find_first_in_list(&self.tool_buf, HYBRID_JSON_OPEN_TAGS).is_none());
            if runaway {
                let cleaned = strip_dsml_wrapper_tags(&self.tool_buf);
                if !cleaned.is_empty() {
                    emit_text.push_str(&cleaned);
                }
                self.tool_buf.clear();
                self.buffering_tools = false;
            }
            break;
        }
        // Reset buffering once all complete tool blocks are drained and no new tool trigger/prefix remains.
        if self.buffering_tools
            && find_earliest_tool_trigger(&self.tool_buf, self.watch_fences).is_none()
            && longest_tool_trigger_suffix(&self.tool_buf, self.watch_fences) == 0
        {
            if !self.tool_buf.is_empty() {
                let cleaned = strip_dsml_wrapper_tags(&self.tool_buf);
                if !cleaned.is_empty() {
                    emit_text.push_str(&cleaned);
                }
                self.tool_buf.clear();
            }
            self.buffering_tools = false;
        }
    }

    /// Intercepts DSML / `<tool_call>` emitted while still inside thinking mode (before `</think>`),
    /// streaming clean reasoning text immediately while diverting tool markup into structured `tool_calls`.
    pub(crate) fn push_reasoning(&mut self, delta: &str) -> (String, Vec<ParsedToolCall>) {
        let mut emit_reasoning = String::new();
        let mut emit_calls = Vec::new();
        if delta.is_empty() {
            return (emit_reasoning, emit_calls);
        }
        if !self.buffering_tools {
            self.pending.push_str(delta);
            if let Some(pos) = find_earliest_tool_trigger(&self.pending, false) {
                emit_reasoning.push_str(&self.pending[..pos]);
                self.tool_buf.push_str(&self.pending[pos..]);
                self.pending.clear();
                self.buffering_tools = true;
                self.drain_complete_xml_tool_calls(&mut emit_reasoning, &mut emit_calls);
            } else {
                let keep = longest_tool_trigger_suffix(&self.pending, false);
                let flush_len = self.pending.len().saturating_sub(keep);
                if flush_len > 0 {
                    emit_reasoning.push_str(&self.pending[..flush_len]);
                    self.pending.drain(..flush_len);
                }
            }
        } else {
            self.tool_buf.push_str(delta);
            self.drain_complete_xml_tool_calls(&mut emit_reasoning, &mut emit_calls);
        }
        (emit_reasoning, emit_calls)
    }

    /// Flush any buffered reasoning text or unfinished tool markup at the `</think>` boundary so
    /// reasoning-phase mentions of `<｜DSML｜` / `<tool_call>` never stall or leak into visible content!
    pub(crate) fn flush_reasoning_boundary(&mut self) -> (String, Vec<ParsedToolCall>) {
        if self.buffering_tools {
            let mut emit_r = String::new();
            let mut emit_calls = Vec::new();
            let buf = std::mem::take(&mut self.tool_buf);
            self.buffering_tools = false;
            if !buf.is_empty() {
                let (clean, parsed) = parse_tool_calls_from_text_with_hints(&buf, &self.hints);
                if let Some(Value::Array(arr)) = parsed {
                    if !arr.is_empty() {
                        emit_r = clean;
                        emit_calls = self.convert_value_calls(&arr);
                        return (emit_r, emit_calls);
                    }
                }
                emit_r = strip_dsml_wrapper_tags(&buf);
            }
            (emit_r, emit_calls)
        } else if !self.pending.is_empty() {
            (std::mem::take(&mut self.pending), Vec::new())
        } else {
            (String::new(), Vec::new())
        }
    }

    pub(crate) fn push_text(&mut self, delta: &str) -> (String, Vec<ParsedToolCall>) {
        let mut emit_text = String::new();
        let mut emit_calls = Vec::new();
        if delta.is_empty() {
            return (emit_text, emit_calls);
        }
        if !self.buffering_tools {
            self.pending.push_str(delta);
            if let Some(pos) = find_earliest_tool_trigger(&self.pending, self.watch_fences) {
                emit_text.push_str(&self.pending[..pos]);
                self.tool_buf.push_str(&self.pending[pos..]);
                self.pending.clear();
                self.buffering_tools = true;
                self.drain_complete_xml_tool_calls(&mut emit_text, &mut emit_calls);
            } else {
                let keep = longest_tool_trigger_suffix(&self.pending, self.watch_fences);
                let flush_len = self.pending.len().saturating_sub(keep);
                if flush_len > 0 {
                    emit_text.push_str(&self.pending[..flush_len]);
                    self.pending.drain(..flush_len);
                }
            }
        } else {
            self.tool_buf.push_str(delta);
            self.drain_complete_xml_tool_calls(&mut emit_text, &mut emit_calls);
        }
        (emit_text, emit_calls)
    }

    pub(crate) fn finish(&mut self) -> (String, Vec<ParsedToolCall>) {
        let mut rem = String::new();
        if !self.pending.is_empty() {
            rem.push_str(&self.pending);
            self.pending.clear();
        }
        if !self.tool_buf.is_empty() {
            rem.push_str(&self.tool_buf);
            self.tool_buf.clear();
        }
        if rem.is_empty() {
            return (String::new(), Vec::new());
        }
        if self.buffering_tools {
            let (clean, parsed) = parse_tool_calls_from_text_with_hints(&rem, &self.hints);
            if let Some(Value::Array(arr)) = parsed {
                if !arr.is_empty() {
                    let calls = self.convert_value_calls(&arr);
                    return (clean, calls);
                }
            }
            // Strip orphan & post-invoke DSML/XML closing wrapper tags cleanly (both with and without prior calls).
            let stripped = strip_dsml_wrapper_tags(&rem)
                .replace("</tool_call>", "")
                .replace("<tool_call>", "");
            if stripped.trim().is_empty() {
                return (String::new(), Vec::new());
            }
            if stripped.len() != rem.len() {
                return (stripped, Vec::new());
            }
        }
        let cleaned_rem = strip_dsml_wrapper_tags(&rem);
        (cleaned_rem, Vec::new())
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

        // Feed DSML split across multibyte UTF-8 chunks inside reasoning
        let chunks = [
            "Need tool. <｜DSML｜",
            r#"function_calls><｜DSML｜invoke name="get_weather">"#,
            r#"<｜DSML｜parameter name="city" string="true">北京</｜DSML｜parameter>"#,
            "</｜DSML｜invoke></｜DSML｜function_calls>",
        ];
        let mut got_calls = Vec::new();
        for ch in chunks {
            let (_r, tc) = p.push_reasoning(ch);
            got_calls.extend(tc);
        }
        let (_tail, tc2) = p.finish();
        got_calls.extend(tc2);
        assert_eq!(got_calls.len(), 1);
        assert_eq!(got_calls[0].name, "get_weather");
        assert!(got_calls[0].arguments.contains("北京"));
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

        // 4. Unclosed `<｜DSML｜` mention inside `<think>` must flush cleanly at `</think>` boundary
        let mut pr = StreamToolParser::new(true);
        let (r1, rc1) = pr.push_reasoning("I should avoid emitting <｜DSML｜function_calls> raw.");
        assert!(rc1.is_empty());
        assert!(pr.buffering_tools);
        let (r_flush, rc_flush) = pr.flush_reasoning_boundary();
        assert!(rc_flush.is_empty());
        assert!(!pr.buffering_tools, "buffering_tools must reset across </think>");
        assert!((r1 + &r_flush).contains("I should avoid emitting"));
        let (vis, vc) = pr.push_text("Here is the final answer.");
        let (vis2, vc2) = pr.finish();
        assert!(vc.is_empty() && vc2.is_empty());
        assert_eq!(vis + &vis2, "Here is the final answer.");
    }
}
