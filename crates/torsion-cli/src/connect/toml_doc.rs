//! Comment-preserving TOML get/set/remove over `toml_edit` for `~/.codex/config.toml`.
//!
//! Top-level keys inserted into a document that already has `[table]` headers are placed before
//! the first table header so Codex parses them at the root table.

use serde_json::Value;
use toml_edit::{DocumentMut, Item, Table, Value as TomlValue};

/// Reads the value at `keys` from TOML `text`, converted to [`serde_json::Value`].
pub fn get(text: &str, keys: &[&str]) -> Result<Option<Value>, String> {
    if text.trim().is_empty() {
        return Ok(None);
    }
    let doc: DocumentMut = text.parse().map_err(|e| format!("invalid TOML: {e}"))?;
    let mut item: &Item = doc.as_item();
    for k in keys {
        let Some(next) = item.get(k) else {
            return Ok(None);
        };
        item = next;
    }
    item_to_json(item).map(Some)
}

/// Sets `keys` in TOML `text` to `value`, preserving unrelated tables, keys, and comments.
pub fn set(text: &str, keys: &[&str], value: &Value) -> Result<String, String> {
    if keys.is_empty() {
        return Err("empty TOML key path".into());
    }
    let mut doc: DocumentMut = if text.trim().is_empty() {
        DocumentMut::new()
    } else {
        text.parse().map_err(|e| format!("invalid TOML: {e}"))?
    };

    if keys.len() == 1 {
        let key = keys[0];
        let new_item = json_to_item(value)?;
        if doc.as_table().contains_key(key) {
            doc[key] = new_item;
        } else {
            insert_root_before_tables(&mut doc, key, new_item);
        }
        return Ok(doc.to_string());
    }

    let (parents, leaf) = keys.split_at(keys.len() - 1);
    let mut table = doc.as_table_mut();
    for &p in parents {
        if !table.contains_key(p) {
            let mut sub = Table::new();
            sub.set_implicit(true);
            table.insert(p, Item::Table(sub));
        }
        table = table[p]
            .as_table_mut()
            .ok_or_else(|| format!("`{p}` is not a TOML table"))?;
    }
    let new_item = json_to_item(value)?;
    table.insert(leaf[0], new_item);
    Ok(doc.to_string())
}

/// Removes `keys` from TOML `text` if present, preserving surrounding comments and tables.
pub fn remove(text: &str, keys: &[&str]) -> Result<String, String> {
    if keys.is_empty() || text.trim().is_empty() {
        return Ok(text.to_string());
    }
    let mut doc: DocumentMut = text.parse().map_err(|e| format!("invalid TOML: {e}"))?;
    let (parents, leaf) = keys.split_at(keys.len() - 1);
    let mut table = doc.as_table_mut();
    for &p in parents {
        let Some(sub) = table.get_mut(p).and_then(Item::as_table_mut) else {
            return Ok(text.to_string());
        };
        table = sub;
    }
    table.remove(leaf[0]);
    Ok(doc.to_string())
}

/// Inserts a new key into the root table ahead of any `[table]` or `[[array_of_tables]]` headers
/// while preserving all existing comments and formatting.
fn insert_root_before_tables(doc: &mut DocumentMut, key: &str, item: Item) {
    let root = doc.as_table_mut();
    let has_table = root
        .iter()
        .any(|(_, it)| it.is_table() || it.is_array_of_tables());
    if !has_table {
        root.insert(key, item);
        return;
    }
    // Rebuild root table entries so the new scalar sits right before the first table header,
    // keeping every existing key's decor/comments intact.
    let mut rebuilt = Table::new();
    rebuilt.decor_mut().clone_from(root.decor());
    let mut inserted = false;
    let existing: Vec<(toml_edit::Key, Item)> = root
        .iter()
        .map(|(k, v)| (root.key(k).unwrap().clone(), v.clone()))
        .collect();
    for (k, v) in existing {
        if !inserted && (v.is_table() || v.is_array_of_tables()) {
            rebuilt.insert(key, item.clone());
            inserted = true;
        }
        rebuilt.insert_formatted(&k, v);
    }
    if !inserted {
        rebuilt.insert(key, item);
    }
    *root = rebuilt;
}

fn item_to_json(item: &Item) -> Result<Value, String> {
    match item {
        Item::Value(v) => value_to_json(v),
        Item::Table(t) => table_to_json(t),
        Item::ArrayOfTables(arr) => {
            let mut out = Vec::with_capacity(arr.len());
            for t in arr.iter() {
                out.push(table_to_json(t)?);
            }
            Ok(Value::Array(out))
        }
        Item::None => Ok(Value::Null),
    }
}

fn table_to_json(t: &Table) -> Result<Value, String> {
    let mut map = serde_json::Map::new();
    for (k, v) in t.iter() {
        map.insert(k.to_string(), item_to_json(v)?);
    }
    Ok(Value::Object(map))
}

fn value_to_json(v: &TomlValue) -> Result<Value, String> {
    match v {
        TomlValue::String(s) => Ok(Value::String(s.value().clone())),
        TomlValue::Integer(i) => Ok(Value::from(*i.value())),
        TomlValue::Float(f) => serde_json::Number::from_f64(*f.value())
            .map(Value::Number)
            .ok_or_else(|| "non-finite TOML float".into()),
        TomlValue::Boolean(b) => Ok(Value::Bool(*b.value())),
        TomlValue::Array(a) => {
            let mut out = Vec::with_capacity(a.len());
            for elem in a.iter() {
                out.push(value_to_json(elem)?);
            }
            Ok(Value::Array(out))
        }
        TomlValue::InlineTable(t) => {
            let mut map = serde_json::Map::new();
            for (k, v) in t.iter() {
                map.insert(k.to_string(), value_to_json(v)?);
            }
            Ok(Value::Object(map))
        }
        TomlValue::Datetime(dt) => Ok(Value::String(dt.value().to_string())),
    }
}

fn json_to_item(v: &Value) -> Result<Item, String> {
    match v {
        Value::Object(map) => {
            let mut t = Table::new();
            for (k, val) in map {
                t.insert(k, json_to_item(val)?);
            }
            Ok(Item::Table(t))
        }
        _ => Ok(Item::Value(json_to_value(v)?)),
    }
}

fn json_to_value(v: &Value) -> Result<TomlValue, String> {
    match v {
        Value::String(s) => Ok(TomlValue::from(s.as_str())),
        Value::Bool(b) => Ok(TomlValue::from(*b)),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Ok(TomlValue::from(i))
            } else if let Some(f) = n.as_f64() {
                Ok(TomlValue::from(f))
            } else {
                Err(format!("unsupported TOML number: {n}"))
            }
        }
        Value::Array(arr) => {
            let mut out = toml_edit::Array::new();
            for elem in arr {
                out.push(json_to_value(elem)?);
            }
            Ok(TomlValue::Array(out))
        }
        Value::Object(map) => {
            let mut t = toml_edit::InlineTable::new();
            for (k, val) in map {
                t.insert(k, json_to_value(val)?);
            }
            Ok(TomlValue::InlineTable(t))
        }
        Value::Null => Err("TOML does not support null values".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn root_key_inserts_before_existing_tables_and_preserves_comments() {
        let src = "# User config\n[features]\nfoo = true # keep me\n\n[mcp_servers.docs]\ncommand = \"npx\"\n";
        let out = set(src, &["model_provider"], &json!("torsion")).unwrap();
        let out = set(
            &out,
            &["model_providers", "torsion"],
            &json!({
                "name": "Torsion",
                "base_url": "http://127.0.0.1:8090/codex",
                "wire_api": "responses",
                "requires_openai_auth": true,
                "supports_websockets": false,
            }),
        )
        .unwrap();
        assert!(out.contains("# User config"), "{out}");
        assert!(out.contains("# keep me"), "{out}");

        // Parse with standard `toml` crate to verify `model_provider` is at root, not under `[features]`.
        let parsed: toml::Value = toml::from_str(&out).unwrap();
        assert_eq!(parsed["model_provider"].as_str(), Some("torsion"));
        assert_eq!(parsed["features"]["foo"].as_bool(), Some(true));
        assert!(parsed["features"].get("model_provider").is_none());
        assert_eq!(
            parsed["model_providers"]["torsion"]["base_url"].as_str(),
            Some("http://127.0.0.1:8090/codex")
        );
        assert_eq!(
            get(&out, &["model_provider"]).unwrap(),
            Some(json!("torsion"))
        );
    }

    #[test]
    fn remove_cleans_up_inserted_keys_preserving_others() {
        let src = "model = \"gpt-5.2-codex\"\n\n[features]\nfoo = true\n";
        let with_p = set(src, &["model_provider"], &json!("torsion")).unwrap();
        let with_t = set(
            &with_p,
            &["model_providers", "torsion"],
            &json!({"name": "Torsion"}),
        )
        .unwrap();
        let stripped = remove(&with_t, &["model_provider"]).unwrap();
        let stripped = remove(&stripped, &["model_providers", "torsion"]).unwrap();
        let stripped = remove(&stripped, &["model_providers"]).unwrap();
        assert_eq!(get(&stripped, &["model_provider"]).unwrap(), None);
        assert_eq!(get(&stripped, &["model_providers"]).unwrap(), None);
        assert_eq!(
            get(&stripped, &["model"]).unwrap(),
            Some(json!("gpt-5.2-codex"))
        );
        assert_eq!(
            get(&stripped, &["features", "foo"]).unwrap(),
            Some(json!(true))
        );
    }
}
