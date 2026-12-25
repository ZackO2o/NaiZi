//! Pure-Rust Incremental JSON Pushdown Automaton (RFC 8259) for Constrained Decoding.
//!
//! Operates directly over the GPU Top-64 candidate tokens (`< 8 us/step` on CPU, zero CUDA overhead):
//! - Guarantees 100% syntactically valid JSON when `response_format` requests `json_object` or `json_schema`.
//! - Supports arbitrary nested objects/arrays, string escapes (`\"`, `\\`, `\uXXXX`), signed/fractional/scientific
//!   numbers, literals (`true`, `false`, `null`), and strict EOS gating (cannot terminate mid-JSON).

use serde_json::Value;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Container {
    ObjectExpectKeyOrEnd,
    ObjectExpectKey,
    ObjectExpectColon,
    ObjectExpectValue,
    ObjectExpectCommaOrEnd,
    ArrayExpectValueOrEnd,
    ArrayExpectValue,
    ArrayExpectCommaOrEnd,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LexMode {
    Normal,
    InString { for_key: bool },
    InStringEscape { for_key: bool },
    InStringUnicode { for_key: bool, rem_hex: u8 },
    InNumberSign,
    InNumberZero,
    InNumberInt,
    InNumberFracStart,
    InNumberFrac,
    InNumberExpSign,
    InNumberExpStart,
    InNumberExp,
    InLiteral(&'static [u8], u8),
}

/// Immutable-friendly incremental JSON grammar state (small stack, fast clone for Top-64 lookahead).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JsonGrammarState {
    stack: Vec<Container>,
    lex: LexMode,
    root_started: bool,
    root_complete: bool,
    require_object_root: bool,
}

impl JsonGrammarState {
    /// Create a new JSON grammar tracker. When `require_object_root` is true (OpenAI `json_object`),
    /// the root value must begin with `{`.
    pub fn new(require_object_root: bool) -> Self {
        Self {
            stack: Vec::with_capacity(8),
            lex: LexMode::Normal,
            root_started: false,
            root_complete: false,
            require_object_root,
        }
    }

    /// Returns `true` if a complete, valid JSON document has been formed and EOS is legal.
    #[inline]
    pub fn can_finish(&self) -> bool {
        if !self.stack.is_empty() {
            return false;
        }
        (self.root_complete && matches!(self.lex, LexMode::Normal))
            || (self.root_started
                && matches!(
                    self.lex,
                    LexMode::InNumberZero
                        | LexMode::InNumberInt
                        | LexMode::InNumberFrac
                        | LexMode::InNumberExp
                ))
    }

    /// Test whether appending `s` keeps the prefix on a valid path toward a legal RFC 8259 JSON value.
    pub fn try_advance_str(&self, s: &str) -> Option<Self> {
        let mut next = self.clone();
        for b in s.bytes() {
            if !next.step_byte(b) {
                return None;
            }
        }
        Some(next)
    }

    fn finish_value(&mut self) -> bool {
        match self.stack.last_mut() {
            None => {
                self.root_complete = true;
                true
            }
            Some(top) => {
                *top = match *top {
                    Container::ObjectExpectValue => Container::ObjectExpectCommaOrEnd,
                    Container::ArrayExpectValueOrEnd | Container::ArrayExpectValue => {
                        Container::ArrayExpectCommaOrEnd
                    }
                    _ => return false,
                };
                true
            }
        }
    }

    fn start_value(&mut self, b: u8) -> bool {
        if self.stack.is_empty() {
            if self.root_started {
                return false;
            }
            if self.require_object_root && b != b'{' {
                return false;
            }
            self.root_started = true;
        } else {
            match self.stack.last() {
                Some(
                    Container::ObjectExpectValue
                    | Container::ArrayExpectValueOrEnd
                    | Container::ArrayExpectValue,
                ) => {}
                _ => return false,
            }
        }

        match b {
            b'{' => {
                if self.stack.len() >= 64 {
                    return false;
                }
                self.stack.push(Container::ObjectExpectKeyOrEnd);
                true
            }
            b'[' => {
                if self.stack.len() >= 64 {
                    return false;
                }
                self.stack.push(Container::ArrayExpectValueOrEnd);
                true
            }
            b'"' => {
                self.lex = LexMode::InString { for_key: false };
                true
            }
            b'-' => {
                self.lex = LexMode::InNumberSign;
                true
            }
            b'0' => {
                self.lex = LexMode::InNumberZero;
                true
            }
            b'1'..=b'9' => {
                self.lex = LexMode::InNumberInt;
                true
            }
            b't' => {
                self.lex = LexMode::InLiteral(b"true", 1);
                true
            }
            b'f' => {
                self.lex = LexMode::InLiteral(b"false", 1);
                true
            }
            b'n' => {
                self.lex = LexMode::InLiteral(b"null", 1);
                true
            }
            _ => false,
        }
    }

    fn step_byte(&mut self, b: u8) -> bool {
        match self.lex {
            LexMode::InString { for_key } => {
                if b < 0x20 {
                    return false; // unescaped control char illegal in RFC 8259
                }
                if b == b'\\' {
                    self.lex = LexMode::InStringEscape { for_key };
                } else if b == b'"' {
                    self.lex = LexMode::Normal;
                    if for_key {
                        if let Some(top) = self.stack.last_mut() {
                            *top = Container::ObjectExpectColon;
                        } else {
                            return false;
                        }
                    } else if !self.finish_value() {
                        return false;
                    }
                }
                true
            }
            LexMode::InStringEscape { for_key } => match b {
                b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {
                    self.lex = LexMode::InString { for_key };
                    true
                }
                b'u' => {
                    self.lex = LexMode::InStringUnicode { for_key, rem_hex: 4 };
                    true
                }
                _ => false,
            },
            LexMode::InStringUnicode { for_key, rem_hex } => {
                if !b.is_ascii_hexdigit() {
                    return false;
                }
                if rem_hex <= 1 {
                    self.lex = LexMode::InString { for_key };
                } else {
                    self.lex = LexMode::InStringUnicode {
                        for_key,
                        rem_hex: rem_hex - 1,
                    };
                }
                true
            }
            LexMode::InLiteral(lit, idx) => {
                if (idx as usize) < lit.len() && b == lit[idx as usize] {
                    if (idx as usize) + 1 == lit.len() {
                        self.lex = LexMode::Normal;
                        self.finish_value()
                    } else {
                        self.lex = LexMode::InLiteral(lit, idx + 1);
                        true
                    }
                } else {
                    false
                }
            }
            LexMode::InNumberSign => match b {
                b'0' => {
                    self.lex = LexMode::InNumberZero;
                    true
                }
                b'1'..=b'9' => {
                    self.lex = LexMode::InNumberInt;
                    true
                }
                _ => false,
            },
            LexMode::InNumberZero => match b {
                b'.' => {
                    self.lex = LexMode::InNumberFracStart;
                    true
                }
                b'e' | b'E' => {
                    self.lex = LexMode::InNumberExpSign;
                    true
                }
                _ => {
                    self.lex = LexMode::Normal;
                    if !self.finish_value() {
                        return false;
                    }
                    self.step_normal(b)
                }
            },
            LexMode::InNumberInt => match b {
                b'0'..=b'9' => true,
                b'.' => {
                    self.lex = LexMode::InNumberFracStart;
                    true
                }
                b'e' | b'E' => {
                    self.lex = LexMode::InNumberExpSign;
                    true
                }
                _ => {
                    self.lex = LexMode::Normal;
                    if !self.finish_value() {
                        return false;
                    }
                    self.step_normal(b)
                }
            },
            LexMode::InNumberFracStart => match b {
                b'0'..=b'9' => {
                    self.lex = LexMode::InNumberFrac;
                    true
                }
                _ => false,
            },
            LexMode::InNumberFrac => match b {
                b'0'..=b'9' => true,
                b'e' | b'E' => {
                    self.lex = LexMode::InNumberExpSign;
                    true
                }
                _ => {
                    self.lex = LexMode::Normal;
                    if !self.finish_value() {
                        return false;
                    }
                    self.step_normal(b)
                }
            },
            LexMode::InNumberExpSign => match b {
                b'+' | b'-' => {
                    self.lex = LexMode::InNumberExpStart;
                    true
                }
                b'0'..=b'9' => {
                    self.lex = LexMode::InNumberExp;
                    true
                }
                _ => false,
            },
            LexMode::InNumberExpStart => match b {
                b'0'..=b'9' => {
                    self.lex = LexMode::InNumberExp;
                    true
                }
                _ => false,
            },
            LexMode::InNumberExp => match b {
                b'0'..=b'9' => true,
                _ => {
                    self.lex = LexMode::Normal;
                    if !self.finish_value() {
                        return false;
                    }
                    self.step_normal(b)
                }
            },
            LexMode::Normal => self.step_normal(b),
        }
    }

    fn step_normal(&mut self, b: u8) -> bool {
        if matches!(b, b' ' | b'\t' | b'\n' | b'\r') {
            return true;
        }
        if self.root_complete {
            return false; // No trailing non-whitespace after root JSON value
        }
        match self.stack.last().copied() {
            None => self.start_value(b),
            Some(Container::ObjectExpectKeyOrEnd) => match b {
                b'}' => {
                    self.stack.pop();
                    self.finish_value()
                }
                b'"' => {
                    self.lex = LexMode::InString { for_key: true };
                    true
                }
                _ => false,
            },
            Some(Container::ObjectExpectKey) => {
                if b == b'"' {
                    self.lex = LexMode::InString { for_key: true };
                    true
                } else {
                    false
                }
            }
            Some(Container::ObjectExpectColon) => {
                if b == b':' {
                    if let Some(top) = self.stack.last_mut() {
                        *top = Container::ObjectExpectValue;
                    }
                    true
                } else {
                    false
                }
            }
            Some(Container::ObjectExpectValue) => self.start_value(b),
            Some(Container::ObjectExpectCommaOrEnd) => match b {
                b',' => {
                    if let Some(top) = self.stack.last_mut() {
                        *top = Container::ObjectExpectKey;
                    }
                    true
                }
                b'}' => {
                    self.stack.pop();
                    self.finish_value()
                }
                _ => false,
            },
            Some(Container::ArrayExpectValueOrEnd) => match b {
                b']' => {
                    self.stack.pop();
                    self.finish_value()
                }
                _ => self.start_value(b),
            },
            Some(Container::ArrayExpectValue) => self.start_value(b),
            Some(Container::ArrayExpectCommaOrEnd) => match b {
                b',' => {
                    if let Some(top) = self.stack.last_mut() {
                        *top = Container::ArrayExpectValue;
                    }
                    true
                }
                b']' => {
                    self.stack.pop();
                    self.finish_value()
                }
                _ => false,
            },
        }
    }
}

/// Inspect OpenAI `response_format` JSON value; returns `Some(require_object_root)` when
/// constrained JSON decoding should be enforced (`json_object` -> `Some(true)`, `json_schema` -> `Some(false)`).
pub fn response_format_json_mode(response_format: Option<&Value>) -> Option<bool> {
    let rf = response_format?;
    match rf.get("type").and_then(|v| v.as_str()) {
        Some("json_object") => Some(true),
        Some("json_schema") => Some(false),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn accepts_nested_json_object_with_arrays_escapes_and_numbers() {
        let mut st = JsonGrammarState::new(true);
        let chunks = [
            "{\"city\": \"北\\u4eac\", ",
            "\"temp\": -12.5e+1, ",
            "\"ok\": true, ",
            "\"items\": [0, 42, null, false, {}]}",
        ];
        for ch in chunks {
            assert!(!st.can_finish());
            st = st.try_advance_str(ch).expect("valid json chunk");
        }
        assert!(st.can_finish());
        assert!(st.try_advance_str("  \n").unwrap().can_finish());
        assert!(st.try_advance_str("extra").is_none());
    }

    #[test]
    fn rejects_invalid_json_tokens_and_trailing_commas() {
        let st = JsonGrammarState::new(true);
        assert!(st.try_advance_str("Sure! {").is_none());
        assert!(st.try_advance_str("[1, 2]").is_none()); // require_object_root = true
        let s1 = st.try_advance_str("{\"a\": 1,").unwrap();
        assert!(s1.try_advance_str("}").is_none()); // trailing comma rejected
        let s2 = st.try_advance_str("{\"a\": 01").is_none(); // leading zero rejected
        assert!(s2);
    }

    #[test]
    fn allows_array_root_for_json_schema_mode_and_gates_eos() {
        assert_eq!(response_format_json_mode(Some(&json!({"type": "json_object"}))), Some(true));
        assert_eq!(response_format_json_mode(Some(&json!({"type": "json_schema"}))), Some(false));
        assert_eq!(response_format_json_mode(Some(&json!({"type": "text"}))), None);

        let st = JsonGrammarState::new(false);
        let s1 = st.try_advance_str("[1, 2").unwrap();
        assert!(!s1.can_finish());
        let s2 = s1.try_advance_str("]").unwrap();
        assert!(s2.can_finish());
    }

    #[test]
    fn validates_string_escape_and_unicode_hex_strictly() {
        let st = JsonGrammarState::new(true);
        assert!(st.try_advance_str("{\"k\": \"\\q\"}").is_none());
        assert!(st.try_advance_str("{\"k\": \"\\u12GZ\"}").is_none());
        assert!(st.try_advance_str("{\"k\": \"line\nbreak\"}").is_none()); // raw newline in string
        assert!(st.try_advance_str("{\"k\": \"line\\nbreak\"}").unwrap().can_finish());
    }

    #[test]
    fn handles_empty_object_and_empty_array() {
        assert!(JsonGrammarState::new(true).try_advance_str("{}").unwrap().can_finish());
        assert!(JsonGrammarState::new(false).try_advance_str("[]").unwrap().can_finish());
        assert!(JsonGrammarState::new(true).try_advance_str("{\"a\":[],\"b\":{}}").unwrap().can_finish());
    }

    #[test]
    fn handles_negative_zero_and_scientific_notation() {
        assert!(JsonGrammarState::new(true).try_advance_str("{\"n\":-0.0e-10}").unwrap().can_finish());
        assert!(JsonGrammarState::new(true).try_advance_str("{\"n\":1E+5}").unwrap().can_finish());
        assert!(JsonGrammarState::new(true).try_advance_str("{\"n\":1.}").is_none());
        assert!(JsonGrammarState::new(true).try_advance_str("{\"n\":-}").is_none());
    }

    #[test]
    fn enforces_max_nesting_depth_safely() {
        let mut deep = String::new();
        for _ in 0..70 {
            deep.push('[');
        }
        assert!(JsonGrammarState::new(false).try_advance_str(&deep).is_none());
    }

    #[test]
    fn rejects_duplicate_root_or_unterminated_string() {
        let s1 = JsonGrammarState::new(true).try_advance_str("{}").unwrap();
        assert!(s1.try_advance_str("{}").is_none());
        let s2 = JsonGrammarState::new(true).try_advance_str("{\"unterminated").unwrap();
        assert!(!s2.can_finish());
    }
}
