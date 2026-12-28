//! Fail-closed JSON Schema and Tool Definition validators for OpenAI & Anthropic API entrypoints.

use serde_json::{Map, Value};

/// Structured API validation failure carrying exact error code and parameter name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SchemaValidationError {
    pub code: &'static str,
    pub param: &'static str,
    pub message: String,
}

impl SchemaValidationError {
    pub fn invalid_schema(param: &'static str, msg: impl Into<String>) -> Self {
        Self {
            code: "invalid_json_schema",
            param,
            message: msg.into(),
        }
    }

    pub fn invalid_param(param: &'static str, msg: impl Into<String>) -> Self {
        Self {
            code: "invalid_parameter",
            param,
            message: msg.into(),
        }
    }
}

const MAX_SCHEMA_DEPTH: usize = 32;
const MAX_REF_DEPTH: usize = 8;

const ALLOWED_KEYWORDS: &[&str] = &[
    "$schema",
    "$id",
    "$defs",
    "definitions",
    "$ref",
    "title",
    "description",
    "default",
    "examples",
    "type",
    "nullable",
    "enum",
    "const",
    "properties",
    "required",
    "additionalProperties",
    "minProperties",
    "maxProperties",
    "items",
    "minItems",
    "maxItems",
    "uniqueItems",
    "anyOf",
    "oneOf",
    "allOf",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
    "minLength",
    "maxLength",
    "pattern",
    "format",
];

fn lookup_local_ref<'a>(root: &'a Map<String, Value>, pointer: &str) -> Result<&'a Value, String> {
    let rest = pointer
        .strip_prefix("#/")
        .ok_or_else(|| format!("Unsupported external or non-root $ref '{}'", pointer))?;
    let mut parts = rest.split('/');
    let container = parts.next().unwrap_or("");
    if container != "$defs" && container != "definitions" {
        return Err(format!(
            "Unsupported $ref root '#/{}' (only '#/$defs/...' and '#/definitions/...' are supported)",
            container
        ));
    }
    let mut cur = root
        .get(container)
        .ok_or_else(|| format!("Unresolved $ref '{}': missing '{}'", pointer, container))?;
    let mut had_segment = false;
    for raw_seg in parts {
        had_segment = true;
        let seg = raw_seg.replace("~1", "/").replace("~0", "~");
        cur = cur
            .as_object()
            .and_then(|o| o.get(&seg))
            .ok_or_else(|| format!("Unresolved $ref '{}': missing segment '{}'", pointer, seg))?;
    }
    if !had_segment {
        return Err(format!("Incomplete $ref '{}'", pointer));
    }
    Ok(cur)
}

fn validate_schema_node(
    node: &Value,
    root: &Map<String, Value>,
    depth: usize,
    ref_stack: &mut Vec<String>,
) -> Result<(), String> {
    if depth > MAX_SCHEMA_DEPTH {
        return Err(format!("JSON schema nesting exceeds maximum depth {}", MAX_SCHEMA_DEPTH));
    }
    let Some(obj) = node.as_object() else {
        return Err("JSON schema node must be a JSON object".to_string());
    };

    for (k, v) in obj {
        if !ALLOWED_KEYWORDS.contains(&k.as_str()) {
            return Err(format!("Unsupported JSON schema keyword '{}'", k));
        }
        match k.as_str() {
            "$ref" => {
                let ptr = v
                    .as_str()
                    .ok_or_else(|| "$ref must be a string".to_string())?;
                if ref_stack.len() >= MAX_REF_DEPTH {
                    return Err(format!("$ref expansion exceeds maximum depth {}", MAX_REF_DEPTH));
                }
                if ref_stack.iter().any(|p| p == ptr) {
                    return Err(format!("Cyclic $ref detected at '{}'", ptr));
                }
                let target = lookup_local_ref(root, ptr)?;
                ref_stack.push(ptr.to_string());
                let res = validate_schema_node(target, root, depth + 1, ref_stack);
                ref_stack.pop();
                res?;
            }
            "type" => match v {
                Value::String(s) => {
                    if !matches!(
                        s.as_str(),
                        "object" | "array" | "string" | "number" | "integer" | "boolean" | "null"
                    ) {
                        return Err(format!("Invalid JSON schema type '{}'", s));
                    }
                }
                Value::Array(arr) if !arr.is_empty() => {
                    for item in arr {
                        let s = item
                            .as_str()
                            .ok_or_else(|| "JSON schema type array elements must be strings".to_string())?;
                        if !matches!(
                            s,
                            "object" | "array" | "string" | "number" | "integer" | "boolean" | "null"
                        ) {
                            return Err(format!("Invalid JSON schema type '{}'", s));
                        }
                    }
                }
                _ => return Err("JSON schema 'type' must be a valid type string or non-empty string array".to_string()),
            },
            "properties" => {
                if let Some(ty) = obj.get("type") {
                    let allows_obj = match ty {
                        Value::String(s) => s == "object",
                        Value::Array(arr) => arr.iter().any(|x| x.as_str() == Some("object")),
                        _ => false,
                    };
                    if !allows_obj {
                        return Err("'properties' requires schema type to include 'object'".to_string());
                    }
                }
                let props = v
                    .as_object()
                    .ok_or_else(|| "'properties' must be a JSON object".to_string())?;
                for (_pname, pschema) in props {
                    validate_schema_node(pschema, root, depth + 1, ref_stack)?;
                }
            }
            "required" => {
                let arr = v
                    .as_array()
                    .ok_or_else(|| "'required' must be an array of strings".to_string())?;
                for item in arr {
                    if !item.is_string() {
                        return Err("'required' entries must be strings".to_string());
                    }
                }
            }
            "additionalProperties" => match v {
                Value::Bool(_) => {}
                Value::Object(_) => validate_schema_node(v, root, depth + 1, ref_stack)?,
                _ => return Err("'additionalProperties' must be a boolean or schema object".to_string()),
            },
            "items" => {
                if !v.is_object() {
                    return Err("'items' must be a schema object".to_string());
                }
                validate_schema_node(v, root, depth + 1, ref_stack)?;
            }
            "anyOf" | "oneOf" | "allOf" => {
                let arr = v
                    .as_array()
                    .ok_or_else(|| format!("'{}' must be a non-empty array of schemas", k))?;
                if arr.is_empty() {
                    return Err(format!("'{}' must be non-empty", k));
                }
                for sub in arr {
                    validate_schema_node(sub, root, depth + 1, ref_stack)?;
                }
            }
            "enum" => {
                let arr = v
                    .as_array()
                    .ok_or_else(|| "'enum' must be a non-empty array".to_string())?;
                if arr.is_empty() {
                    return Err("'enum' must be non-empty".to_string());
                }
            }
            "$defs" | "definitions" => {
                let defs = v
                    .as_object()
                    .ok_or_else(|| format!("'{}' must be an object", k))?;
                for (_dname, dschema) in defs {
                    if !dschema.is_object() {
                        return Err(format!("Entries in '{}' must be schema objects", k));
                    }
                }
            }
            _ => {}
        }
    }
    Ok(())
}

/// Validate a standalone JSON schema object strictly (fail-closed).
pub fn validate_strict_json_schema(schema: &Value, param: &'static str) -> Result<(), SchemaValidationError> {
    let Some(root) = schema.as_object() else {
        return Err(SchemaValidationError::invalid_schema(
            param,
            "JSON schema must be a JSON object",
        ));
    };
    let mut ref_stack = Vec::new();
    validate_schema_node(schema, root, 0, &mut ref_stack)
        .map_err(|msg| SchemaValidationError::invalid_schema(param, msg))
}

/// Fail-closed validation of OpenAI `response_format`.
/// Returns:
/// - `Ok(None)` for `{"type": "text"}`
/// - `Ok(Some(true))` for `{"type": "json_object"}` (require root object)
/// - `Ok(Some(false))` for validated `{"type": "json_schema", "json_schema": {"schema": {...}}}`
pub fn validate_response_format_strict(
    response_format: Option<&Value>,
) -> Result<Option<bool>, SchemaValidationError> {
    let Some(rf) = response_format else {
        return Ok(None);
    };
    let Some(obj) = rf.as_object() else {
        return Err(SchemaValidationError::invalid_param(
            "response_format",
            "response_format must be a JSON object",
        ));
    };
    let Some(ty) = obj.get("type").and_then(|v| v.as_str()) else {
        return Err(SchemaValidationError::invalid_param(
            "response_format.type",
            "response_format.type must be one of 'text', 'json_object', or 'json_schema'",
        ));
    };
    match ty {
        "text" => Ok(None),
        "json_object" => Ok(Some(true)),
        "json_schema" => {
            let js = obj.get("json_schema").and_then(|v| v.as_object()).ok_or_else(|| {
                SchemaValidationError::invalid_schema(
                    "response_format.json_schema",
                    "response_format type 'json_schema' requires a 'json_schema' object",
                )
            })?;
            let schema = js.get("schema").ok_or_else(|| {
                SchemaValidationError::invalid_schema(
                    "response_format.json_schema.schema",
                    "response_format.json_schema is missing required 'schema' object",
                )
            })?;
            validate_strict_json_schema(schema, "response_format.json_schema.schema")?;
            Ok(Some(false))
        }
        other => Err(SchemaValidationError::invalid_param(
            "response_format.type",
            format!("Unsupported response_format.type '{}'", other),
        )),
    }
}

/// Fail-closed validation of OpenAI Responses API `text: {"format": ...}`.
pub fn validate_responses_text_format(
    text: Option<&Value>,
) -> Result<Option<bool>, SchemaValidationError> {
    let Some(t) = text else {
        return Ok(None);
    };
    let Some(tobj) = t.as_object() else {
        return Err(SchemaValidationError::invalid_param(
            "text",
            "text must be a JSON object",
        ));
    };
    let Some(fmt) = tobj.get("format") else {
        return Ok(None);
    };
    let Some(fobj) = fmt.as_object() else {
        return Err(SchemaValidationError::invalid_param(
            "text.format",
            "text.format must be a JSON object",
        ));
    };
    let Some(ty) = fobj.get("type").and_then(|v| v.as_str()) else {
        return Err(SchemaValidationError::invalid_param(
            "text.format.type",
            "text.format.type must be one of 'text', 'json_object', or 'json_schema'",
        ));
    };
    match ty {
        "text" => Ok(None),
        "json_object" => Ok(Some(true)),
        "json_schema" => {
            let (schema, param) = if let Some(s) = fobj.get("schema") {
                (s, "text.format.schema")
            } else if let Some(s) = fobj.get("json_schema").and_then(|v| v.get("schema")) {
                (s, "text.format.json_schema.schema")
            } else {
                let param = if fobj.contains_key("json_schema") {
                    "text.format.json_schema.schema"
                } else {
                    "text.format.schema"
                };
                return Err(SchemaValidationError::invalid_schema(
                    param,
                    "text.format type 'json_schema' requires a 'schema' object",
                ));
            };
            validate_strict_json_schema(schema, param)?;
            Ok(Some(false))
        }
        other => Err(SchemaValidationError::invalid_param(
            "text.format.type",
            format!("Unsupported text.format.type '{}'", other),
        )),
    }
}

/// Fail-closed per-element validation of OpenAI or Anthropic `tools` arrays.
pub fn validate_tools_array_strict(
    tools: Option<&Value>,
    anthropic: bool,
) -> Result<(), SchemaValidationError> {
    let Some(tv) = tools else {
        return Ok(());
    };
    let Some(arr) = tv.as_array() else {
        return Err(SchemaValidationError::invalid_param(
            "tools",
            "tools must be a JSON array",
        ));
    };
    for (idx, item) in arr.iter().enumerate() {
        let Some(obj) = item.as_object() else {
            return Err(SchemaValidationError::invalid_param(
                "tools",
                format!("tools[{}] must be a JSON object", idx),
            ));
        };
        if anthropic {
            let name = obj.get("name").and_then(|v| v.as_str()).unwrap_or("").trim();
            if name.is_empty() {
                return Err(SchemaValidationError::invalid_param(
                    "tools",
                    format!("tools[{}].name must be a non-empty string", idx),
                ));
            }
            if let Some(inp) = obj.get("input_schema") {
                if !inp.is_object() {
                    return Err(SchemaValidationError::invalid_param(
                        "tools",
                        format!("tools[{}].input_schema must be a JSON object", idx),
                    ));
                }
            }
        } else {
            let ty = obj.get("type").and_then(|v| v.as_str()).unwrap_or("");
            if !ty.is_empty() && ty != "function" {
                return Err(SchemaValidationError::invalid_param(
                    "tools",
                    format!("tools[{}].type '{}' is unsupported (expected 'function')", idx, ty),
                ));
            }
            let fn_obj = obj.get("function").and_then(|v| v.as_object());
            let name = fn_obj
                .and_then(|f| f.get("name").and_then(|v| v.as_str()))
                .or_else(|| obj.get("name").and_then(|v| v.as_str()))
                .unwrap_or("")
                .trim();
            if name.is_empty() {
                return Err(SchemaValidationError::invalid_param(
                    "tools",
                    format!("tools[{}] must specify a non-empty function name", idx),
                ));
            }
            if let Some(params) = fn_obj.and_then(|f| f.get("parameters")).or_else(|| obj.get("parameters")) {
                if !params.is_object() {
                    return Err(SchemaValidationError::invalid_param(
                        "tools",
                        format!("tools[{}].parameters must be a JSON object", idx),
                    ));
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn rejects_missing_or_invalid_response_format_schema_with_invalid_json_schema() {
        let e1 = validate_response_format_strict(Some(&json!({"type": "json_schema"}))).unwrap_err();
        assert_eq!(e1.code, "invalid_json_schema");
        let e2 = validate_response_format_strict(Some(&json!({"type": "json_schema", "json_schema": {"name": "x"}}))).unwrap_err();
        assert_eq!(e2.code, "invalid_json_schema");
        let e3 = validate_response_format_strict(Some(&json!({"type": "json_schema", "json_schema": {"schema": 123}}))).unwrap_err();
        assert_eq!(e3.code, "invalid_json_schema");
        let e4 = validate_response_format_strict(Some(&json!({"type": "bogus"}))).unwrap_err();
        assert_eq!(e4.code, "invalid_parameter");
    }

    #[test]
    fn resolves_local_defs_ref_and_rejects_cycles_and_unsupported_keywords() {
        let ok = json!({
            "type": "json_schema",
            "json_schema": {
                "name": "person",
                "schema": {
                    "type": "object",
                    "$defs": {
                        "addr": { "type": "object", "properties": { "city": { "type": "string" } }, "required": ["city"] }
                    },
                    "properties": { "home": { "$ref": "#/$defs/addr" } },
                    "required": ["home"],
                    "additionalProperties": false
                }
            }
        });
        assert_eq!(validate_response_format_strict(Some(&ok)).unwrap(), Some(false));

        let cyc = json!({
            "type": "json_schema",
            "json_schema": {
                "schema": {
                    "$defs": { "a": { "$ref": "#/$defs/b" }, "b": { "$ref": "#/$defs/a" } },
                    "$ref": "#/$defs/a"
                }
            }
        });
        assert_eq!(validate_response_format_strict(Some(&cyc)).unwrap_err().code, "invalid_json_schema");

        let bad_kw = json!({
            "type": "json_schema",
            "json_schema": { "schema": { "type": "object", "patternProperties": { "^x": { "type": "string" } } } }
        });
        assert_eq!(validate_response_format_strict(Some(&bad_kw)).unwrap_err().code, "invalid_json_schema");
    }

    #[test]
    fn validates_responses_text_format_and_tools_elements() {
        assert_eq!(
            validate_responses_text_format(Some(&json!({"format": {"type": "json_schema"}}))).unwrap_err().code,
            "invalid_json_schema"
        );
        let nested_err = validate_responses_text_format(Some(&json!({
            "format": {"type": "json_schema", "json_schema": {"schema": {"type": "bogus"}}}
        })))
        .unwrap_err();
        assert_eq!(nested_err.code, "invalid_json_schema");
        assert_eq!(nested_err.param, "text.format.json_schema.schema");
        assert_eq!(
            validate_responses_text_format(Some(&json!({"format": {"type": "json_schema", "schema": {"type": "object"}}}))).unwrap(),
            Some(false)
        );
        assert!(validate_tools_array_strict(Some(&json!([{"type": "function", "function": {"name": "ls"}}])), false).is_ok());
        assert!(validate_tools_array_strict(Some(&json!([{"type": "function", "function": {"name": ""}}])), false).is_err());
        assert!(validate_tools_array_strict(Some(&json!("not_array")), false).is_err());

        // Non-object type paired with properties must fail closed
        let bad_type_props = json!({
            "type": "json_schema",
            "json_schema": {
                "schema": { "type": "string", "properties": { "a": { "type": "string" } } }
            }
        });
        assert_eq!(validate_response_format_strict(Some(&bad_type_props)).unwrap_err().code, "invalid_json_schema");
    }
}
