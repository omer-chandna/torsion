//! Applies a connection's [`Edit`]s, keeps the originals of every file it touches, and undoes them.
//!
//! Layout: `<dir>/<key>/manifest.json` and `<dir>/<key>/before/<n>` (the original of entry `n`). One entry per
//! key: the first connect records each file's original; later connects add only files not yet recorded and
//! refresh what was written, so undo always returns to the state before the first connect. A file "is ours"
//! when it is in the manifest and its current SHA-256 is the one recorded after Torsion's last write.

use super::{Edit, Meta, agent_of, block, jsonc};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

pub struct Store {
    dir: PathBuf,
}

#[derive(Debug, PartialEq)]
pub enum Outcome {
    Unchanged,
    Applied { changed: Vec<PathBuf> },
}

#[derive(Debug, Default, PartialEq)]
pub struct UndoReport {
    pub restored: Vec<PathBuf>,
    pub kept: Vec<(PathBuf, String)>,
}

#[derive(Debug)]
pub enum ConnectError {
    Conflict {
        path: PathBuf,
        detail: String,
    },
    NotConnected,
    Parse {
        path: PathBuf,
        detail: String,
    },
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
}

impl std::fmt::Display for ConnectError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ConnectError::Conflict { path, detail } => write!(f, "{}: {detail}", path.display()),
            ConnectError::NotConnected => write!(f, "not connected"),
            ConnectError::Parse { path, detail } => write!(f, "{}: {detail}", path.display()),
            ConnectError::Io { path, source } => write!(f, "{}: {source}", path.display()),
        }
    }
}

impl std::error::Error for ConnectError {}

impl Store {
    pub fn new(dir: PathBuf) -> Store {
        Store { dir }
    }

    pub fn connect(
        &self,
        key: &str,
        edits: &[Edit],
        meta: &Meta,
        force: bool,
    ) -> Result<Outcome, ConnectError> {
        let agent = agent_of(key);
        let mut manifest = self.load(key)?;
        // Plan every edit against the text as earlier edits leave it, then check, then write.
        let mut planned: Vec<(PathBuf, Option<String>, String)> = Vec::new(); // path, on disk, new text
        for edit in edits {
            let path = edit.path();
            let idx = planned.iter().position(|(p, _, _)| p == path);
            let (disk, current) = match idx {
                Some(i) => (planned[i].1.clone(), Some(planned[i].2.clone())),
                None => {
                    let d = read_text(path)?;
                    (d.clone(), d)
                }
            };
            let ours = manifest.is_ours(path, disk.as_deref());
            let text = current.clone().unwrap_or_default();
            let new = match edit {
                Edit::File { contents, .. } => {
                    if current.as_deref() != Some(contents.as_str())
                        && current.is_some()
                        && !ours
                        && !force
                    {
                        return Err(conflict(
                            path,
                            "a file torsion connect did not write is already there",
                        ));
                    }
                    contents.clone()
                }
                Edit::JsonMember { keys, value, .. } => {
                    let keys: Vec<&str> = keys.iter().map(String::as_str).collect();
                    let parse = |detail: String| ConnectError::Parse {
                        path: path.clone(),
                        detail,
                    };
                    let existing = jsonc::get(&text, &keys).map_err(parse)?;
                    let our_member = manifest.member(path, &keys).map(|m| &m.written);
                    if existing.as_ref() == Some(value) {
                        text.clone()
                    } else {
                        if existing.is_some() && !ours && existing.as_ref() != our_member && !force
                        {
                            return Err(conflict(
                                path,
                                &format!("`{}` is already set to something else", keys.join(".")),
                            ));
                        }
                        jsonc::set(&text, &keys, value).map_err(parse)?
                    }
                }
                Edit::Block { body, .. } => block::upsert(&text, agent, body),
            };
            match idx {
                Some(i) => planned[i].2 = new,
                None => planned.push((path.clone(), disk, new)),
            }
        }
        let changed: Vec<&(PathBuf, Option<String>, String)> = planned
            .iter()
            .filter(|(_, disk, new)| disk.as_deref() != Some(new.as_str()))
            .collect();
        if changed.is_empty() {
            return Ok(Outcome::Unchanged);
        }
        let kdir = self.dir.join(key);
        for (path, disk, new) in &changed {
            let tainted = manifest.entries.iter().any(|e| &e.path == path)
                && !manifest.is_ours(path, disk.as_deref());
            if !manifest.entries.iter().any(|e| &e.path == path) {
                let before = match disk {
                    Some(text) => {
                        let name = manifest.entries.len().to_string();
                        write_atomic(&kdir.join("before").join(&name), text)?;
                        Some(name)
                    }
                    None => None,
                };
                manifest.entries.push(Entry {
                    path: path.clone(),
                    existed: disk.is_some(),
                    before,
                    after_sha256: String::new(),
                    block: false,
                    whole: false,
                    members: Vec::new(),
                    tainted: false,
                });
            }
            write_atomic(path, new)?;
            let entry = manifest
                .entries
                .iter_mut()
                .find(|e| &e.path == path)
                .expect("just added");
            entry.after_sha256 = sha256(new);
            entry.tainted |= tainted;
            let disk_text = disk.clone().unwrap_or_default();
            for edit in edits.iter().filter(|e| e.path() == path) {
                match edit {
                    Edit::File { .. } => entry.whole = true,
                    Edit::Block { .. } => entry.block = true,
                    Edit::JsonMember { keys, value, .. } => {
                        match entry.members.iter_mut().find(|m| &m.keys == keys) {
                            Some(m) => m.written = value.clone(),
                            None => {
                                let k: Vec<&str> = keys.iter().map(String::as_str).collect();
                                let existed = (0..k.len())
                                    .take_while(|&i| {
                                        matches!(jsonc::get(&disk_text, &k[..=i]), Ok(Some(_)))
                                    })
                                    .count();
                                entry.members.push(Member {
                                    keys: keys.clone(),
                                    before: jsonc::get(&disk_text, &k).ok().flatten(),
                                    written: value.clone(),
                                    existed,
                                });
                            }
                        }
                    }
                }
            }
        }
        manifest.meta = Some(meta.clone());
        self.save(key, &manifest)?;
        Ok(Outcome::Applied {
            changed: changed.iter().map(|(p, _, _)| p.clone()).collect(),
        })
    }

    pub fn undo(&self, key: &str) -> Result<UndoReport, ConnectError> {
        let mut manifest = self.load(key)?;
        if manifest.meta.is_none() {
            return Err(ConnectError::NotConnected);
        }
        let agent = agent_of(key).to_string();
        let kdir = self.dir.join(key);
        let mut report = UndoReport::default();
        let mut kept = Vec::new();
        for entry in std::mem::take(&mut manifest.entries) {
            let current = read_text(&entry.path)?;
            let unchanged =
                current.as_deref().map(sha256).as_deref() == Some(entry.after_sha256.as_str());
            if unchanged && !entry.tainted {
                match &entry.before {
                    Some(name) => {
                        let original = std::fs::read_to_string(kdir.join("before").join(name))
                            .map_err(|e| io(&kdir.join("before").join(name), e))?;
                        write_atomic(&entry.path, &original)?;
                    }
                    None => std::fs::remove_file(&entry.path).map_err(|e| io(&entry.path, e))?,
                }
                report.restored.push(entry.path.clone());
            } else if let (false, Some(text)) = (entry.whole, current.as_deref())
                && let Some(rest) = entry.surgical(text, &agent)
            {
                if !entry.existed && is_empty_doc(&rest) {
                    std::fs::remove_file(&entry.path).map_err(|e| io(&entry.path, e))?;
                } else if rest != text {
                    write_atomic(&entry.path, &rest)?;
                }
                report.restored.push(entry.path.clone());
            } else if current.is_none() && !entry.existed {
                report.restored.push(entry.path.clone());
            } else {
                report.kept.push((
                    entry.path.clone(),
                    "changed since torsion connect wrote it".to_string(),
                ));
                kept.push(entry);
            }
        }
        if kept.is_empty() {
            std::fs::remove_dir_all(&kdir).map_err(|e| io(&kdir, e))?;
        } else {
            manifest.entries = kept;
            self.save(key, &manifest)?;
        }
        Ok(report)
    }

    pub fn status(&self, key: &str) -> Option<Meta> {
        self.load(key).ok()?.meta
    }

    /// Every live connection, sorted by key.
    pub fn list(&self) -> Vec<(String, Meta)> {
        let Ok(dir) = std::fs::read_dir(&self.dir) else {
            return Vec::new();
        };
        let mut out: Vec<(String, Meta)> = dir
            .filter_map(|e| e.ok()?.file_name().into_string().ok())
            .filter_map(|k| self.status(&k).map(|m| (k, m)))
            .collect();
        out.sort_by(|a, b| a.0.cmp(&b.0));
        out
    }

    fn load(&self, key: &str) -> Result<Manifest, ConnectError> {
        let path = self.dir.join(key).join("manifest.json");
        match std::fs::read_to_string(&path) {
            Ok(text) => serde_json::from_str(&text).map_err(|e| ConnectError::Parse {
                path,
                detail: e.to_string(),
            }),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Manifest::default()),
            Err(e) => Err(io(&path, e)),
        }
    }

    fn save(&self, key: &str, m: &Manifest) -> Result<(), ConnectError> {
        let path = self.dir.join(key).join("manifest.json");
        let text = serde_json::to_string_pretty(m).expect("a manifest serializes");
        write_atomic(&path, &text)
    }
}

#[derive(Serialize, Deserialize, Default)]
struct Manifest {
    meta: Option<Meta>,
    entries: Vec<Entry>,
}

#[derive(Serialize, Deserialize)]
struct Entry {
    path: PathBuf,
    existed: bool,
    /// File name under `before/` of the original, when the file existed.
    before: Option<String>,
    after_sha256: String,
    /// A marked block was written into this file.
    block: bool,
    /// The whole file is Torsion's (an [`Edit::File`]).
    #[serde(default)]
    whole: bool,
    /// JSON members Torsion set in this file.
    #[serde(default)]
    members: Vec<Member>,
    /// Torsion rewrote the file over changes it did not make, so `before` is no longer the whole story and
    /// undo must take out only Torsion's own parts.
    #[serde(default)]
    tainted: bool,
}

#[derive(Serialize, Deserialize)]
struct Member {
    keys: Vec<String>,
    /// The value before Torsion's first write, `None` when absent.
    before: Option<serde_json::Value>,
    /// What Torsion last wrote.
    written: serde_json::Value,
    /// How many leading keys existed before Torsion's first write (the parents it created are removed on undo).
    existed: usize,
}

impl Entry {
    /// `text` with only Torsion's members and block taken out; `None` when the user changed one of Torsion's
    /// members, so the file is left alone.
    fn surgical(&self, text: &str, agent: &str) -> Option<String> {
        let mut text = text.to_string();
        for m in &self.members {
            let k: Vec<&str> = m.keys.iter().map(String::as_str).collect();
            let now = jsonc::get(&text, &k).ok()?;
            if now.as_ref() == Some(&m.written) {
                text = match &m.before {
                    Some(v) => jsonc::set(&text, &k, v).ok()?,
                    None => {
                        let mut t = jsonc::remove(&text, &k).ok()?;
                        for depth in (m.existed..k.len().saturating_sub(1)).rev() {
                            if jsonc::get(&t, &k[..=depth]).ok()? == Some(serde_json::json!({})) {
                                t = jsonc::remove(&t, &k[..=depth]).ok()?;
                            }
                        }
                        t
                    }
                };
            } else if now != m.before {
                return None;
            }
        }
        if self.block
            && let Some(rest) = block::remove(&text, agent)
        {
            text = rest;
        }
        Some(text)
    }
}

/// Nothing left worth keeping in a file Torsion created: empty text or an empty JSON object.
fn is_empty_doc(text: &str) -> bool {
    text.trim().is_empty()
        || matches!(jsonc::get(text, &[]), Ok(Some(v)) if v == serde_json::json!({}))
}

impl Manifest {
    fn member(&self, path: &Path, keys: &[&str]) -> Option<&Member> {
        self.entries
            .iter()
            .filter(|e| e.path == path)
            .flat_map(|e| &e.members)
            .find(|m| m.keys.iter().map(String::as_str).eq(keys.iter().copied()))
    }

    fn is_ours(&self, path: &Path, disk: Option<&str>) -> bool {
        let Some(text) = disk else { return false };
        self.entries
            .iter()
            .any(|e| e.path == path && e.after_sha256 == sha256(text))
    }
}

fn sha256(text: &str) -> String {
    Sha256::digest(text.as_bytes())
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn conflict(path: &Path, detail: &str) -> ConnectError {
    ConnectError::Conflict {
        path: path.to_path_buf(),
        detail: detail.to_string(),
    }
}

fn io(path: &Path, source: std::io::Error) -> ConnectError {
    ConnectError::Io {
        path: path.to_path_buf(),
        source,
    }
}

/// The file's text, `None` when it does not exist.
fn read_text(path: &Path) -> Result<Option<String>, ConnectError> {
    match std::fs::read_to_string(path) {
        Ok(t) => Ok(Some(t)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(io(path, e)),
    }
}

/// Writes through a temp file in the same directory, then renames it over `path`.
fn write_atomic(path: &Path, text: &str) -> Result<(), ConnectError> {
    let parent = path.parent().unwrap_or(Path::new("."));
    std::fs::create_dir_all(parent).map_err(|e| io(parent, e))?;
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let tmp = parent.join(format!(".{name}.torsion-{}.tmp", std::process::id()));
    std::fs::write(&tmp, text).map_err(|e| io(&tmp, e))?;
    std::fs::rename(&tmp, path).map_err(|e| io(path, e))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::connect::{Scope, key};
    use serde_json::json;
    use std::fs;
    use tempfile::TempDir;

    struct T {
        _tmp: TempDir,
        store: Store,
        home: PathBuf,
    }

    fn setup() -> T {
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path().join("home Hé");
        fs::create_dir_all(&home).unwrap();
        let store = Store::new(tmp.path().join("store"));
        T {
            _tmp: tmp,
            store,
            home,
        }
    }

    fn meta(t: &T, model: &str) -> Meta {
        Meta {
            model: model.into(),
            port: 8090,
            ctx: 32768,
            scope: t.home.clone(),
        }
    }

    fn edits(home: &Path, model: &str) -> Vec<Edit> {
        vec![
            Edit::JsonMember {
                path: home.join("conf.json"),
                keys: vec!["provider".into(), "torsion".into()],
                value: json!({ "model": model }),
            },
            Edit::File {
                path: home.join("agents").join("coder.md"),
                contents: format!("model: {model}\n"),
            },
            Edit::Block {
                path: home.join("AGENTS.md"),
                body: format!("Use the coder ({model}).\n"),
            },
        ]
    }

    fn read(p: &Path) -> Option<Vec<u8>> {
        fs::read(p).ok()
    }

    fn snapshot(home: &Path) -> Vec<Option<Vec<u8>>> {
        ["conf.json", "agents/coder.md", "AGENTS.md"]
            .iter()
            .map(|f| read(&home.join(f)))
            .collect()
    }

    #[test]
    fn connect_then_undo_is_byte_identical() {
        let t = setup();
        fs::write(
            t.home.join("conf.json"),
            "{\r\n  // mine\r\n  \"theme\": \"dark\",\r\n}",
        )
        .unwrap();
        let before = snapshot(&t.home);
        let out = t
            .store
            .connect("opencode", &edits(&t.home, "m1"), &meta(&t, "m1"), false)
            .unwrap();
        assert!(
            matches!(out, Outcome::Applied { ref changed } if changed.len() == 3),
            "{out:?}"
        );
        assert!(
            fs::read_to_string(t.home.join("conf.json"))
                .unwrap()
                .contains("// mine")
        );
        let rep = t.store.undo("opencode").unwrap();
        assert!(rep.kept.is_empty(), "{rep:?}");
        assert_eq!(rep.restored.len(), 3);
        assert_eq!(snapshot(&t.home), before);
        assert!(!t.home.join("agents/coder.md").exists() && !t.home.join("AGENTS.md").exists());
    }

    #[test]
    fn undo_is_byte_identical() {
        let t = setup();
        fs::write(t.home.join("AGENTS.md"), "x\r\ny").unwrap();
        t.store
            .connect("opencode", &edits(&t.home, "m1"), &meta(&t, "m1"), false)
            .unwrap();
        assert!(
            fs::read_to_string(t.home.join("AGENTS.md"))
                .unwrap()
                .contains("torsion-connect:begin opencode")
        );
        t.store.undo("opencode").unwrap();
        assert_eq!(read(&t.home.join("AGENTS.md")).unwrap(), b"x\r\ny");
    }

    #[test]
    fn second_identical_connect_is_unchanged() {
        let t = setup();
        t.store
            .connect("opencode", &edits(&t.home, "m1"), &meta(&t, "m1"), false)
            .unwrap();
        let manifest = t.store.dir.join("opencode").join("manifest.json");
        let m1 = fs::read(&manifest).unwrap();
        let out = t
            .store
            .connect("opencode", &edits(&t.home, "m1"), &meta(&t, "m1"), false)
            .unwrap();
        assert_eq!(out, Outcome::Unchanged);
        assert_eq!(fs::read(&manifest).unwrap(), m1);
    }

    #[test]
    fn reconnect_updates_in_place_and_undo_returns_to_original() {
        let t = setup();
        fs::write(t.home.join("conf.json"), "{\"theme\": \"dark\"}\n").unwrap();
        let before = snapshot(&t.home);
        t.store
            .connect("opencode", &edits(&t.home, "m1"), &meta(&t, "m1"), false)
            .unwrap();
        let out = t
            .store
            .connect("opencode", &edits(&t.home, "m2"), &meta(&t, "m2"), false)
            .unwrap();
        assert!(matches!(out, Outcome::Applied { .. }), "{out:?}");
        assert_eq!(
            fs::read_to_string(t.home.join("agents/coder.md")).unwrap(),
            "model: m2\n"
        );
        let agents = fs::read_to_string(t.home.join("AGENTS.md")).unwrap();
        assert_eq!(
            agents.matches("torsion-connect:begin").count(),
            1,
            "{agents}"
        );
        assert_eq!(t.store.status("opencode").unwrap().model, "m2");
        assert_eq!(fs::read_dir(&t.store.dir).unwrap().count(), 1);
        t.store.undo("opencode").unwrap();
        assert_eq!(snapshot(&t.home), before);
    }

    #[test]
    fn foreign_file_is_a_conflict_and_nothing_is_written() {
        let t = setup();
        fs::create_dir_all(t.home.join("agents")).unwrap();
        fs::write(t.home.join("agents/coder.md"), "my own agent\n").unwrap();
        let err = t
            .store
            .connect("opencode", &edits(&t.home, "m1"), &meta(&t, "m1"), false)
            .unwrap_err();
        match err {
            ConnectError::Conflict { path, .. } => assert!(path.ends_with("agents/coder.md")),
            e => panic!("{e:?}"),
        }
        assert!(!t.home.join("conf.json").exists() && !t.home.join("AGENTS.md").exists());
        assert!(t.store.status("opencode").is_none());
        assert_eq!(
            fs::read_to_string(t.home.join("agents/coder.md")).unwrap(),
            "my own agent\n"
        );
    }

    #[test]
    fn foreign_json_member_is_a_conflict_unless_forced() {
        let t = setup();
        let original = "{ \"provider\": { \"torsion\": { \"x\": 1 } } }\n";
        fs::write(t.home.join("conf.json"), original).unwrap();
        let err = t
            .store
            .connect("opencode", &edits(&t.home, "m1"), &meta(&t, "m1"), false)
            .unwrap_err();
        assert!(matches!(err, ConnectError::Conflict { .. }), "{err:?}");
        let out = t
            .store
            .connect("opencode", &edits(&t.home, "m1"), &meta(&t, "m1"), true)
            .unwrap();
        assert!(matches!(out, Outcome::Applied { .. }));
        t.store.undo("opencode").unwrap();
        assert_eq!(
            fs::read_to_string(t.home.join("conf.json")).unwrap(),
            original
        );
    }

    #[test]
    fn adding_a_member_to_a_users_file_is_not_a_conflict() {
        let t = setup();
        fs::write(
            t.home.join("conf.json"),
            "{ \"provider\": { \"other\": {} } }\n",
        )
        .unwrap();
        let out = t
            .store
            .connect("opencode", &edits(&t.home, "m1"), &meta(&t, "m1"), false)
            .unwrap();
        assert!(matches!(out, Outcome::Applied { .. }));
    }

    #[test]
    fn invalid_json_is_a_parse_error() {
        let t = setup();
        fs::write(t.home.join("conf.json"), "{").unwrap();
        let err = t
            .store
            .connect("opencode", &edits(&t.home, "m1"), &meta(&t, "m1"), false)
            .unwrap_err();
        assert!(matches!(err, ConnectError::Parse { .. }), "{err:?}");
        assert!(!t.home.join("AGENTS.md").exists());
    }

    #[test]
    fn undo_keeps_a_file_the_user_changed() {
        let t = setup();
        t.store
            .connect("opencode", &edits(&t.home, "m1"), &meta(&t, "m1"), false)
            .unwrap();
        fs::write(t.home.join("agents/coder.md"), "model: m1\nmy tweak\n").unwrap();
        let rep = t.store.undo("opencode").unwrap();
        assert_eq!(rep.kept.len(), 1, "{rep:?}");
        assert!(rep.kept[0].0.ends_with("agents/coder.md"));
        assert!(rep.kept[0].1.contains("changed since"), "{}", rep.kept[0].1);
        assert_eq!(
            fs::read_to_string(t.home.join("agents/coder.md")).unwrap(),
            "model: m1\nmy tweak\n"
        );
        assert!(!t.home.join("conf.json").exists());
        assert!(
            t.store.status("opencode").is_some(),
            "the kept entry stays in the store"
        );
    }

    #[test]
    fn undo_removes_only_the_block_when_the_user_edited_around_it() {
        let t = setup();
        fs::write(t.home.join("AGENTS.md"), "# Mine\n").unwrap();
        t.store
            .connect("opencode", &edits(&t.home, "m1"), &meta(&t, "m1"), false)
            .unwrap();
        let edited = format!(
            "{}\nMore of mine.\n",
            fs::read_to_string(t.home.join("AGENTS.md")).unwrap()
        );
        fs::write(t.home.join("AGENTS.md"), &edited).unwrap();
        let rep = t.store.undo("opencode").unwrap();
        assert!(rep.kept.is_empty(), "{rep:?}");
        let now = fs::read_to_string(t.home.join("AGENTS.md")).unwrap();
        assert!(
            !now.contains("torsion-connect")
                && now.contains("# Mine")
                && now.contains("More of mine."),
            "{now}"
        );
        assert!(t.store.status("opencode").is_none());
    }

    #[test]
    fn undo_without_connect_is_not_connected() {
        let t = setup();
        assert!(matches!(
            t.store.undo("opencode"),
            Err(ConnectError::NotConnected)
        ));
    }

    #[test]
    fn status_reports_meta_while_connected_and_none_after_undo() {
        let t = setup();
        assert!(t.store.status("opencode").is_none());
        t.store
            .connect("opencode", &edits(&t.home, "m1"), &meta(&t, "m1"), false)
            .unwrap();
        assert_eq!(t.store.status("opencode"), Some(meta(&t, "m1")));
        t.store.undo("opencode").unwrap();
        assert!(t.store.status("opencode").is_none());
    }

    #[test]
    fn user_and_project_connections_are_separate() {
        let t = setup();
        let proj = t.home.join("proj");
        fs::create_dir_all(&proj).unwrap();
        let ku = key(
            "opencode",
            &Scope::User {
                home: t.home.clone(),
            },
        );
        let kp = key("opencode", &Scope::Project { dir: proj.clone() });
        assert_ne!(ku, kp);
        assert!(
            kp.starts_with("opencode@") && kp.len() == "opencode@".len() + 12,
            "{kp}"
        );
        t.store
            .connect(&ku, &edits(&t.home, "m1"), &meta(&t, "m1"), false)
            .unwrap();
        t.store
            .connect(&kp, &edits(&proj, "m1"), &meta(&t, "m1"), false)
            .unwrap();
        t.store.undo(&kp).unwrap();
        assert!(!proj.join("conf.json").exists());
        assert!(t.home.join("conf.json").exists());
        assert!(t.store.status(&ku).is_some());
    }

    #[test]
    fn list_returns_every_live_connection() {
        let t = setup();
        assert!(t.store.list().is_empty());
        let proj = t.home.join("proj");
        let kp = key("opencode", &Scope::Project { dir: proj.clone() });
        t.store
            .connect(&kp, &edits(&proj, "m2"), &meta(&t, "m2"), false)
            .unwrap();
        t.store
            .connect("opencode", &edits(&t.home, "m1"), &meta(&t, "m1"), false)
            .unwrap();
        let keys: Vec<String> = t.store.list().into_iter().map(|(k, _)| k).collect();
        assert_eq!(keys, vec!["opencode".to_string(), kp]);
    }

    #[test]
    fn reconnect_after_a_user_edit_elsewhere_keeps_the_users_edit_on_undo() {
        let t = setup();
        t.store
            .connect("opencode", &edits(&t.home, "m1"), &meta(&t, "m1"), false)
            .unwrap();
        let conf = t.home.join("conf.json");
        let edited = jsonc::set(
            &fs::read_to_string(&conf).unwrap(),
            &["theme"],
            &json!("dark"),
        )
        .unwrap();
        fs::write(&conf, edited).unwrap();
        let out = t
            .store
            .connect("opencode", &edits(&t.home, "m2"), &meta(&t, "m2"), false)
            .unwrap();
        assert!(
            matches!(out, Outcome::Applied { .. }),
            "our own member is not a conflict: {out:?}"
        );
        let rep = t.store.undo("opencode").unwrap();
        assert!(rep.kept.is_empty(), "{rep:?}");
        let text = fs::read_to_string(&conf).unwrap();
        assert_eq!(
            jsonc::get(&text, &["theme"]).unwrap(),
            Some(json!("dark")),
            "{text}"
        );
        assert_eq!(jsonc::get(&text, &["provider"]).unwrap(), None, "{text}");
    }

    #[test]
    fn undo_removes_our_member_when_the_user_edited_elsewhere_in_the_file() {
        let t = setup();
        fs::write(
            t.home.join("conf.json"),
            "{ \"provider\": { \"other\": {} } }\n",
        )
        .unwrap();
        t.store
            .connect("opencode", &edits(&t.home, "m1"), &meta(&t, "m1"), false)
            .unwrap();
        let conf = t.home.join("conf.json");
        let edited = jsonc::set(
            &fs::read_to_string(&conf).unwrap(),
            &["theme"],
            &json!("dark"),
        )
        .unwrap();
        fs::write(&conf, edited).unwrap();
        let rep = t.store.undo("opencode").unwrap();
        assert!(rep.kept.is_empty(), "{rep:?}");
        let text = fs::read_to_string(&conf).unwrap();
        assert_eq!(
            jsonc::get(&text, &["provider"]).unwrap(),
            Some(json!({"other": {}})),
            "{text}"
        );
        assert_eq!(jsonc::get(&text, &["theme"]).unwrap(), Some(json!("dark")));
    }

    #[test]
    fn undo_keeps_a_json_file_whose_torsion_member_the_user_changed() {
        let t = setup();
        t.store
            .connect("opencode", &edits(&t.home, "m1"), &meta(&t, "m1"), false)
            .unwrap();
        let conf = t.home.join("conf.json");
        let edited = jsonc::set(
            &fs::read_to_string(&conf).unwrap(),
            &["provider", "torsion"],
            &json!({"model": "mine"}),
        )
        .unwrap();
        fs::write(&conf, &edited).unwrap();
        let rep = t.store.undo("opencode").unwrap();
        assert_eq!(rep.kept.len(), 1, "{rep:?}");
        assert_eq!(fs::read_to_string(&conf).unwrap(), edited);
    }
}
