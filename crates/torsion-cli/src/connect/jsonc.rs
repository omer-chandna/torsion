//! Reading and setting one member of a JSON or JSONC file (comments and trailing commas allowed) without
//! disturbing the rest of its text.

use jsonc_parser::ParseOptions;
use jsonc_parser::cst::{CstInputValue, CstRootNode};
use serde_json::Value;

/// The value at `keys` (object keys from the root), `None` when a key is missing. Empty text reads as `{}`.
pub fn get(text: &str, keys: &[&str]) -> Result<Option<Value>, String> {
    let text = text.strip_prefix(BOM).unwrap_or(text);
    if text.trim().is_empty() {
        return Ok(None);
    }
    let root: Value = jsonc_parser::parse_to_serde_value(text, &ParseOptions::default())
        .map_err(|e| e.to_string())?;
    Ok(keys.iter().try_fold(&root, |v, k| v.get(*k)).cloned())
}

/// `text` with the member at `keys` set to `value`, creating missing parent objects. Empty text is `{}`.
pub fn set(text: &str, keys: &[&str], value: &Value) -> Result<String, String> {
    let (bom, text) = split_bom(text);
    let (last, parents) = keys.split_last().ok_or("no key to set")?;
    let text = if text.trim().is_empty() { "{}\n" } else { text };
    let root = CstRootNode::parse(text, &ParseOptions::default()).map_err(|e| e.to_string())?;
    let mut obj = root
        .object_value()
        .ok_or("the file does not hold a JSON object")?;
    for key in parents {
        obj = obj
            .object_value_or_create(key)
            .ok_or_else(|| format!("`{key}` is not an object"))?;
    }
    match obj.get(last) {
        Some(prop) => prop.set_value(input(value)),
        None => {
            obj.append(last, input(value));
        }
    }
    Ok(format!("{bom}{root}"))
}

/// A UTF-8 byte-order mark, which some Windows editors put first; it is kept, and the JSON after it edited.
const BOM: &str = "\u{feff}";

fn split_bom(text: &str) -> (&str, &str) {
    match text.strip_prefix(BOM) {
        Some(rest) => (BOM, rest),
        None => ("", text),
    }
}

fn input(v: &Value) -> CstInputValue {
    match v {
        Value::Null => CstInputValue::Null,
        Value::Bool(b) => CstInputValue::Bool(*b),
        Value::Number(n) => CstInputValue::Number(n.to_string()),
        Value::String(s) => CstInputValue::String(s.clone()),
        Value::Array(a) => CstInputValue::Array(a.iter().map(input).collect()),
        Value::Object(o) => {
            CstInputValue::Object(o.iter().map(|(k, v)| (k.clone(), input(v))).collect())
        }
    }
}

/// `text` without the member at `keys`; unchanged when it is absent.
pub fn remove(text: &str, keys: &[&str]) -> Result<String, String> {
    let (bom, body) = split_bom(text);
    let (last, parents) = keys.split_last().ok_or("no key to remove")?;
    let root = CstRootNode::parse(body, &ParseOptions::default()).map_err(|e| e.to_string())?;
    let Some(mut obj) = root.object_value() else {
        return Ok(text.to_string());
    };
    for key in parents {
        match obj.object_value(key) {
            Some(o) => obj = o,
            None => return Ok(text.to_string()),
        }
    }
    match obj.get(last) {
        Some(prop) => {
            prop.remove();
            Ok(format!("{bom}{root}"))
        }
        None => Ok(text.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn jsonc_set_keeps_comments() {
        let src = "{\n  // my theme\n  \"theme\": \"dark\", /* keep */\n}\n";
        let out = set(src, &["provider", "torsion"], &json!({"name": "Torsion"})).unwrap();
        assert!(
            out.contains("// my theme") && out.contains("/* keep */"),
            "{out}"
        );
        assert_eq!(
            get(&out, &["provider", "torsion", "name"]).unwrap(),
            Some(json!("Torsion"))
        );
        assert_eq!(get(&out, &["theme"]).unwrap(), Some(json!("dark")));
    }

    #[test]
    fn jsonc_set_replaces_an_existing_member() {
        let once = set("{}", &["a", "b"], &json!({"x": 1})).unwrap();
        let twice = set(&once, &["a", "b"], &json!({"y": 2})).unwrap();
        assert_eq!(get(&twice, &["a", "b"]).unwrap(), Some(json!({"y": 2})));
        assert_eq!(get(&twice, &["a"]).unwrap(), Some(json!({"b": {"y": 2}})));
    }

    #[test]
    fn jsonc_set_on_empty_text_creates_an_object() {
        let out = set("", &["a", "b"], &json!(1)).unwrap();
        assert_eq!(get(&out, &["a", "b"]).unwrap(), Some(json!(1)));
        let out = set("  \n", &["a"], &json!(true)).unwrap();
        assert_eq!(get(&out, &["a"]).unwrap(), Some(json!(true)));
    }

    #[test]
    fn jsonc_set_refuses_a_non_object_parent() {
        let err = set("{\"provider\": 3}", &["provider", "torsion"], &json!({})).unwrap_err();
        assert!(err.contains("provider"), "{err}");
    }

    #[test]
    fn jsonc_get_on_invalid_text_is_an_error() {
        assert!(get("{", &["a"]).is_err());
        assert!(set("{", &["a"], &json!(1)).is_err());
    }

    #[test]
    fn jsonc_get_missing_is_none() {
        assert_eq!(get("{\"a\": {}}", &["a", "b"]).unwrap(), None);
        assert_eq!(get("", &["a"]).unwrap(), None);
    }

    #[test]
    fn jsonc_set_keeps_other_members_text_exactly() {
        let src =
            "{\n  \"$schema\": \"https://opencode.ai/config.json\",\n  \"model\": \"x/y\"\n}\n";
        let out = set(src, &["provider", "torsion"], &json!({"name": "T"})).unwrap();
        assert!(
            out.starts_with(
                "{\n  \"$schema\": \"https://opencode.ai/config.json\",\n  \"model\": \"x/y\""
            ),
            "{out}"
        );
    }

    #[test]
    fn jsonc_remove_drops_one_member_and_keeps_the_rest() {
        let src = "{\n  // c\n  \"theme\": \"dark\",\n  \"provider\": { \"torsion\": {}, \"other\": 1 }\n}\n";
        let out = remove(src, &["provider", "torsion"]).unwrap();
        assert!(out.contains("// c"), "{out}");
        assert_eq!(get(&out, &["provider"]).unwrap(), Some(json!({"other": 1})));
        assert_eq!(get(&out, &["theme"]).unwrap(), Some(json!("dark")));
        assert_eq!(remove(&out, &["nope", "x"]).unwrap(), out);
    }

    #[test]
    fn a_byte_order_mark_is_kept_and_the_json_after_it_edited() {
        let text = "\u{feff}{\n  \"a\": 1\n}\n";
        assert_eq!(get(text, &["a"]).unwrap(), Some(json!(1)));
        let set_text = set(text, &["b"], &json!(2)).unwrap();
        assert!(set_text.starts_with('\u{feff}'), "{set_text:?}");
        assert_eq!(get(&set_text, &["b"]).unwrap(), Some(json!(2)));
        assert_eq!(remove(&set_text, &["b"]).unwrap(), text);
    }
}
