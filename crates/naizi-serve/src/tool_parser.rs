//! Non-streaming & incremental streaming tool-call parser (`<tool_call>`, DeepSeek DSML, ASCII DSML, fenced JSON).

use crate::types::now_unix;
use serde_json::{json, Value};

///Parse one or multiple `<tool_call>...</tool_call>` blocks (supports parallel tool calling!).
pub(crate) fn parse_tool_calls_from_text(text: &str) -> (String, Option<Value>) {
    let mut formatted = Vec::new();
    let mut cleaned = String::new();
    let mut cursor = 0usize;
    let mut call_idx = 0usize;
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
        //Parse either exact JSON or a leading balanced JSON object/array (in case trailing prose follows an unclosed tag).
        let parsed = serde_json::from_str::<Value>(inner).ok().or_else(|| {
            let mut de = serde_json::Deserializer::from_str(inner).into_iter::<Value>();
            de.next().and_then(|r| r.ok())
        });
        if let Some(v) = parsed {
            cleaned.push_str(&text[cursor..start]);
            let calls = if v.is_array() { v.as_array().cloned().unwrap_or_default() } else { vec![v] };
            for c in calls {
                if let Some(name) = c.get("name").and_then(|x| x.as_str()) {
                    let args = match c.get("arguments") {
                        Some(Value::String(s)) => s.clone(),
                        Some(other) => serde_json::to_string(other).unwrap_or_else(|_| "{}".to_string()),
                        None => "{}".to_string(),
                    };
                    formatted.push(json!({
                        "id": format!("call_nz_{}_{}", ts, call_idx),
                        "type": "function",
                        "function": { "name": name, "arguments": args }
                    }));
                    call_idx += 1;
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
        let cleaned = cleaned.replace("</tool_call>", "").replace("<tool_call>", "");
        return (cleaned.trim().to_string(), Some(Value::Array(formatted)));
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
        "</dsml:invoke>",
        "</dsml: invoke>",
        "</invoke>",
    ];
    const PARAM_CLOSE_TAGS: &[&str] = &[
        "</｜DSML｜parameter>",
        "</｜DSML｜ parameter>",
        "</|DSML|parameter>",
        "</|DSML| parameter>",
        "</dsml:parameter>",
        "</dsml: parameter>",
        "</parameter>",
    ];
    const DSML_OPEN_WRAPPERS: &[&str] = &[
        "<｜DSML｜",
        "<|DSML|",
        "<dsml:",
    ];
    let mut dsml_calls = Vec::new();
    let mut scan = 0usize;
    let first_dsml_pos = find_first_tag(text, DSML_OPEN_WRAPPERS).map(|(p, _)| p);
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
            let Some((val_e_rel, pclose_len)) = find_first_tag(&body[val_s..], PARAM_CLOSE_TAGS) else { break };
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
                "id": format!("call_nz_{}_{}", ts, dsml_calls.len()),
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
                    "id": format!("call_nz_{}_{}", ts, native_calls.len()),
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

    //Fallback 2 (): parse fenced ```json [ {"name": ..., "arguments": ...} ] ``` blocks
    //that DeepSeek-V4.1-Flash occasionally emits when calling parallel tools without `<tool_call>` tags.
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
                            "id": format!("call_nz_{}_{}", ts, fenced_calls.len()),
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
        return (fcleaned.trim().to_string(), Some(Value::Array(fenced_calls)));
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
    "<|DSML|",
    "<dsml:",
    "<｜tool▁calls▁begin｜>",
    "<｜tool▁call▁begin｜>",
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
}

impl StreamToolParser {
    pub(crate) fn new(watch_fences: bool) -> Self {
        Self {
            watch_fences,
            buffering_tools: false,
            pending: String::new(),
            tool_buf: String::new(),
            next_call_idx: 0,
            ts: now_unix(),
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
                id: format!("call_nz_{}_{}", self.ts, idx),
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
            //2. Complete DSML `<...invoke name="...">...</...invoke>` block (supports spaced `</｜DSML｜ invoke>` too!)
            let dsml_close = [
                "</｜DSML｜invoke>",
                "</｜DSML｜ invoke>",
                "</|DSML|invoke>",
                "</|DSML| invoke>",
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
            break;
        }
    }

    ///Intercepts DSML / `<tool_call>` emitted while still inside thinking mode (before `</think>`),
    ///streaming clean reasoning text immediately while diverting tool markup into structured `tool_calls`!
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
            let mut dummy_txt = String::new();
            self.tool_buf.push_str(delta);
            self.drain_complete_xml_tool_calls(&mut dummy_txt, &mut emit_calls);
        }
        (emit_reasoning, emit_calls)
    }

    ///Flush any buffered non-tool reasoning suffix when transitioning from thinking -> normal content.
    pub(crate) fn flush_reasoning_boundary(&mut self) -> String {
        if !self.buffering_tools && !self.pending.is_empty() {
            std::mem::take(&mut self.pending)
        } else {
            String::new()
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
            let (clean, parsed) = parse_tool_calls_from_text(&rem);
            if let Some(Value::Array(arr)) = parsed {
                if !arr.is_empty() {
                    let calls = self.convert_value_calls(&arr);
                    return (clean, calls);
                }
            }
            //Only stray whitespace/closing tags left after incremental emission? Drop cleanly!
            let mut stripped = rem.replace("</tool_call>", "").replace("<tool_call>", "");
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
                "<｜tool▁calls▁begin｜>", "<｜tool▁calls▁end｜>",
            ] {
                stripped = stripped.replace(w, "");
            }
            if self.next_call_idx > 0 && stripped.trim().is_empty() {
                return (String::new(), Vec::new());
            }
        }
        (rem, Vec::new())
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
}
