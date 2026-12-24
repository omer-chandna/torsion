//! Applies a connection's [`Edit`]s, keeps the originals of every file it touches, and undoes them.
//!
//! Layout: `<dir>/<key>/manifest.json` and `<dir>/<key>/before/<n>` (the original of entry `n`). One entry per
//! key: the first connect records each file's original; later connects add only files not yet recorded and
//! refresh what was written, so undo always returns to the state before the first connect. A file "is ours"
//! when it is in the manifest and its current SHA-256 is the one recorded after Torsion's last write.

use super::{Edit, Meta, agent_of, block, jsonc, toml_doc};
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
                Edit::TomlMember {
                    keys,
                    value,
                    allow_overwrite,
                    ..
                } => {
                    let keys: Vec<&str> = keys.iter().map(String::as_str).collect();
                    let parse = |detail: String| ConnectError::Parse {
                        path: path.clone(),
                        detail,
                    };
                    let existing = toml_doc::get(&text, &keys).map_err(parse)?;
                    let our_member = manifest.toml_member(path, &keys).map(|m| &m.written);
                    let allowed = existing
                        .as_ref()
                        .is_some_and(|v| allow_overwrite.contains(v));
                    if existing.as_ref() == Some(value) {
                        text.clone()
                    } else {
                        if existing.is_some()
                            && !ours
                            && existing.as_ref() != our_member
                            && !allowed
                            && !force
                        {
                            return Err(conflict(
                                path,
                                &format!("`{}` is already set to something else", keys.join(".")),
                            ));
                        }
                        toml_doc::set(&text, &keys, value).map_err(parse)?
                    }
                }
                Edit::Block { body, .. } => {
                    if block::damaged(&text, agent) {
                        return Err(ConnectError::Parse {
                            path: path.clone(),
                            detail: "the torsion-connect block's end marker is missing; fix or remove the \
                                     block by hand"
                                .to_string(),
                        });
                    }
                    block::upsert(&text, agent, body)
                }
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
            if manifest.meta.is_some() && manifest.meta.as_ref() != Some(meta) {
                manifest.meta = Some(meta.clone());
                self.save(key, &manifest)?;
                return Ok(Outcome::Applied {
                    changed: Vec::new(),
                });
            }
            return Ok(Outcome::Unchanged);
        }
        let kdir = self.dir.join(key);
        // First record every change and back up every original, touching no file of the user's: a failure here
        // leaves their files as they were.
        for (path, disk, new) in &changed {
            let known = manifest.entries.iter().any(|e| &e.path == path);
            let tainted = known && !manifest.is_ours(path, disk.as_deref());
            if !known {
                let before = match disk {
                    Some(text) => {
                        let name = manifest.next_backup_name(&kdir);
                        write_atomic(&kdir.join("before").join(&name), text, Mode::Private)?;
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
                    toml_members: Vec::new(),
                    tainted: false,
                    created_dirs: missing_dirs(path),
                });
            }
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
                    Edit::TomlMember { keys, value, .. } => {
                        match entry.toml_members.iter_mut().find(|m| &m.keys == keys) {
                            Some(m) => m.written = value.clone(),
                            None => {
                                let k: Vec<&str> = keys.iter().map(String::as_str).collect();
                                let existed = (0..k.len())
                                    .take_while(|&i| {
                                        matches!(toml_doc::get(&disk_text, &k[..=i]), Ok(Some(_)))
                                    })
                                    .count();
                                entry.toml_members.push(Member {
                                    keys: keys.clone(),
                                    before: toml_doc::get(&disk_text, &k).ok().flatten(),
                                    written: value.clone(),
                                    existed,
                                });
                            }
                        }
                    }
                }
            }
        }
        // Then write; if a write or the manifest fails, put back what was already written, so no change is left
        // that undo does not know about.
        let mut written: Vec<&(PathBuf, Option<String>, String)> = Vec::new();
        let mut result = Ok(());
        for change in &changed {
            if let Err(e) = write_atomic(&change.0, &change.2, Mode::Keep) {
                result = Err(e);
                break;
            }
            written.push(change);
        }
        if result.is_ok() {
            manifest.meta = Some(meta.clone());
            result = self.save(key, &manifest);
        }
        if let Err(e) = result {
            for (path, disk, _) in written {
                let _ = match disk {
                    Some(text) => write_atomic(path, text, Mode::Keep),
                    None => std::fs::remove_file(path).map_err(|e| io(path, e)),
                };
                if let Some(entry) = manifest.entries.iter().find(|e| &e.path == path) {
                    remove_empty_dirs(&entry.created_dirs);
                }
            }
            return Err(e);
        }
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
        let mut removed_dirs: Vec<PathBuf> = Vec::new();
        for entry in std::mem::take(&mut manifest.entries) {
            let current = read_text(&entry.path)?;
            let unchanged =
                current.as_deref().map(sha256).as_deref() == Some(entry.after_sha256.as_str());
            let original = match &entry.before {
                Some(name) => {
                    let backup = kdir.join("before").join(name);
                    Some(std::fs::read_to_string(&backup).map_err(|e| io(&backup, e))?)
                }
                None => None,
            };
            if current == original {
                // Already as it was before the first connect (or still absent).
                report.restored.push(entry.path.clone());
            } else if unchanged && !entry.tainted {
                match &original {
                    Some(text) => write_atomic(&entry.path, text, Mode::Keep)?,
                    None => {
                        std::fs::remove_file(&entry.path).map_err(|e| io(&entry.path, e))?;
                        removed_dirs.extend(entry.created_dirs.iter().cloned());
                    }
                }
                report.restored.push(entry.path.clone());
            } else if let (false, Some(text)) = (entry.whole, current.as_deref())
                && let Some(rest) = entry.surgical(text, &agent)
            {
                if !entry.existed && is_empty_doc(&rest) {
                    std::fs::remove_file(&entry.path).map_err(|e| io(&entry.path, e))?;
                    removed_dirs.extend(entry.created_dirs.iter().cloned());
                } else if rest != text {
                    write_atomic(&entry.path, &rest, Mode::Keep)?;
                }
                report.restored.push(entry.path.clone());
            } else {
                let mut reason = "changed since torsion connect wrote it".to_string();
                if let Some(name) = &entry.before {
                    let backup = kdir.join("before").join(name);
                    reason.push_str(&format!(
                        "; the file as it was before is in {}",
                        backup.display()
                    ));
                }
                report.kept.push((entry.path.clone(), reason));
                kept.push(entry);
            }
        }
        remove_empty_dirs(&removed_dirs);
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
        write_atomic(&path, &text, Mode::Private)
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
    /// TOML members Torsion set in this file.
    #[serde(default)]
    toml_members: Vec<Member>,
    /// Torsion rewrote the file over changes it did not make, so `before` is no longer the whole story and
    /// undo must take out only Torsion's own parts.
    #[serde(default)]
    tainted: bool,
    /// Directories that did not exist before connect wrote this file, deepest first; undo removes them if empty.
    #[serde(default)]
    created_dirs: Vec<PathBuf>,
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
        for m in &self.toml_members {
            let k: Vec<&str> = m.keys.iter().map(String::as_str).collect();
            let now = toml_doc::get(&text, &k).ok()?;
            if now.as_ref() == Some(&m.written) {
                text = match &m.before {
                    Some(v) => toml_doc::set(&text, &k, v).ok()?,
                    None => {
                        let mut t = toml_doc::remove(&text, &k).ok()?;
                        for depth in (m.existed..k.len().saturating_sub(1)).rev() {
                            if toml_doc::get(&t, &k[..=depth]).ok()? == Some(serde_json::json!({}))
                            {
                                t = toml_doc::remove(&t, &k[..=depth]).ok()?;
                            }
                        }
                        t
                    }
                };
            } else if now != m.before {
                return None;
            }
        }
        if self.block {
            if block::damaged(&text, agent) {
                return None;
            }
            if let Some(rest) = block::remove(&text, agent) {
                text = rest;
            }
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
    /// A backup file name no entry uses and no file under `before/` has, so a backup is never overwritten.
    fn next_backup_name(&self, kdir: &Path) -> String {
        let mut n = self
            .entries
            .iter()
            .filter_map(|e| e.before.as_deref()?.parse::<u64>().ok())
            .map(|n| n + 1)
            .max()
            .unwrap_or(0);
        while kdir.join("before").join(n.to_string()).exists() {
            n += 1;
        }
        n.to_string()
    }

    fn member(&self, path: &Path, keys: &[&str]) -> Option<&Member> {
        self.entries
            .iter()
            .filter(|e| e.path == path)
            .flat_map(|e| &e.members)
            .find(|m| m.keys.iter().map(String::as_str).eq(keys.iter().copied()))
    }

    fn toml_member(&self, path: &Path, keys: &[&str]) -> Option<&Member> {
        self.entries
            .iter()
            .filter(|e| e.path == path)
            .flat_map(|e| &e.toml_members)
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

/// The ancestors of `path` that do not exist yet, deepest first.
fn missing_dirs(path: &Path) -> Vec<PathBuf> {
    path.ancestors()
        .skip(1)
        .take_while(|d| !d.as_os_str().is_empty() && !d.exists())
        .map(Path::to_path_buf)
        .collect()
}

/// Removes each directory that is empty, deepest first; one that is not empty (or gone) is left as it is.
fn remove_empty_dirs(dirs: &[PathBuf]) {
    let mut dirs = dirs.to_vec();
    dirs.sort_by_key(|d| std::cmp::Reverse(d.components().count()));
    dirs.dedup();
    for d in dirs {
        let _ = std::fs::remove_dir(d);
    }
}

/// How [`write_atomic`] sets the new file's permissions.
#[derive(Clone, Copy, PartialEq)]
enum Mode {
    /// The file's current permissions, or the default for a new file.
    Keep,
    /// Readable by its owner only (Torsion's backups and manifest, which can hold a user's secrets).
    Private,
}

/// The file a chain of symlinks at `path` ends at (or would be created at); `path` itself when it is no symlink.
fn resolve_symlinks(path: &Path) -> PathBuf {
    let mut p = path.to_path_buf();
    for _ in 0..40 {
        match std::fs::read_link(&p) {
            Ok(target) if target.is_absolute() => p = target,
            Ok(target) => p = p.parent().unwrap_or(Path::new(".")).join(target),
            Err(_) => break,
        }
    }
    p
}

/// Writes through a temp file in the same directory as the file `path` names (following symlinks, so a link
/// into a dotfiles directory stays a link), keeping the file's permissions, then renames it into place.
fn write_atomic(path: &Path, text: &str, mode: Mode) -> Result<(), ConnectError> {
    use std::io::Write;
    let target = resolve_symlinks(path);
    let parent = target.parent().unwrap_or(Path::new("."));
    std::fs::create_dir_all(parent).map_err(|e| io(parent, e))?;
    let name = target
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let tmp = parent.join(format!(".{name}.torsion-{}.tmp", std::process::id()));
    let existing = std::fs::metadata(&target).ok();
    let write = || -> std::io::Result<()> {
        let _ = std::fs::remove_file(&tmp);
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            // Owner-only until the final permissions are set, so a secret is never readable by others.
            opts.mode(if mode == Mode::Keep && existing.is_none() {
                0o666
            } else {
                0o600
            });
        }
        let mut f = opts.open(&tmp)?;
        f.write_all(text.as_bytes())?;
        drop(f);
        #[cfg(unix)]
        if let (Mode::Keep, Some(m)) = (mode, &existing) {
            std::fs::set_permissions(&tmp, m.permissions())?;
        }
        // On Windows the new file takes the permissions its directory passes on (ACLs are not copied).
        #[cfg(not(unix))]
        let _ = (mode, &existing);
        std::fs::rename(&tmp, &target)
    };
    write().map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        io(&target, e)
    })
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
            upstream: None,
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
        let ku = key("opencode", &Scope::user(t.home.clone()));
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

    #[cfg(unix)]
    #[test]
    fn connect_and_undo_write_through_symlinks() {
        let t = setup();
        let dots = t.home.join("dotfiles");
        fs::create_dir_all(&dots).unwrap();
        fs::write(dots.join("conf.json"), "{\n  \"theme\": \"dark\"\n}\n").unwrap();
        fs::write(dots.join("AGENTS.md"), "# Mine\n").unwrap();
        std::os::unix::fs::symlink(dots.join("conf.json"), t.home.join("conf.json")).unwrap();
        std::os::unix::fs::symlink("dotfiles/AGENTS.md", t.home.join("AGENTS.md")).unwrap();
        t.store
            .connect("opencode", &edits(&t.home, "m"), &meta(&t, "m"), false)
            .unwrap();
        for f in ["conf.json", "AGENTS.md"] {
            assert!(
                fs::symlink_metadata(t.home.join(f))
                    .unwrap()
                    .file_type()
                    .is_symlink(),
                "{f}"
            );
        }
        assert!(
            fs::read_to_string(dots.join("conf.json"))
                .unwrap()
                .contains("torsion")
        );
        assert!(
            fs::read_to_string(dots.join("AGENTS.md"))
                .unwrap()
                .contains("Use the coder")
        );
        t.store.undo("opencode").unwrap();
        assert!(
            fs::symlink_metadata(t.home.join("conf.json"))
                .unwrap()
                .file_type()
                .is_symlink()
        );
        assert_eq!(
            fs::read_to_string(dots.join("AGENTS.md")).unwrap(),
            "# Mine\n"
        );
    }

    #[cfg(unix)]
    #[test]
    fn connect_keeps_a_files_mode_and_backups_are_private() {
        use std::os::unix::fs::PermissionsExt;
        let t = setup();
        let conf = t.home.join("conf.json");
        fs::write(&conf, "{ \"apiKey\": \"sk-secret\" }").unwrap();
        fs::set_permissions(&conf, fs::Permissions::from_mode(0o600)).unwrap();
        t.store
            .connect("opencode", &edits(&t.home, "m"), &meta(&t, "m"), false)
            .unwrap();
        let mode = |p: &Path| fs::metadata(p).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode(&conf), 0o600);
        let kdir = t.store.dir.join("opencode");
        assert_eq!(mode(&kdir.join("manifest.json")), 0o600);
        for b in fs::read_dir(kdir.join("before")).unwrap() {
            assert_eq!(mode(&b.unwrap().path()), 0o600);
        }
        t.store.undo("opencode").unwrap();
        assert_eq!(mode(&conf), 0o600);
    }

    #[test]
    fn a_failed_connect_leaves_every_file_as_it_was() {
        let t = setup();
        fs::write(t.home.join("AGENTS.md"), "# Mine\n").unwrap();
        let before = snapshot(&t.home);
        // The backup of AGENTS.md cannot be written: `before` is a file.
        let kdir = t.store.dir.join("opencode");
        fs::create_dir_all(&kdir).unwrap();
        fs::write(kdir.join("before"), "").unwrap();
        let err = t
            .store
            .connect("opencode", &edits(&t.home, "m"), &meta(&t, "m"), false)
            .unwrap_err();
        assert!(matches!(err, ConnectError::Io { .. }), "{err}");
        assert_eq!(snapshot(&t.home), before);
        assert!(t.store.status("opencode").is_none());
    }

    #[test]
    fn undo_counts_a_file_already_back_to_its_original_as_restored() {
        let t = setup();
        fs::create_dir_all(t.home.join("agents")).unwrap();
        fs::write(t.home.join("agents/coder.md"), "mine\n").unwrap();
        t.store
            .connect("opencode", &edits(&t.home, "m"), &meta(&t, "m"), true)
            .unwrap();
        fs::write(t.home.join("agents/coder.md"), "mine\n").unwrap();
        let rep = t.store.undo("opencode").unwrap();
        assert!(rep.kept.is_empty(), "{rep:?}");
    }

    #[test]
    fn backup_names_never_collide_after_a_partial_undo() {
        let t = setup();
        let coder = t.home.join("agents/coder.md");
        fs::create_dir_all(coder.parent().unwrap()).unwrap();
        fs::write(&coder, "MINE\n").unwrap();
        fs::write(t.home.join("conf.json"), "{}").unwrap();
        // Entry 0 is conf.json, entry 1 the forced-over coder.md.
        t.store
            .connect("opencode", &edits(&t.home, "m"), &meta(&t, "m"), true)
            .unwrap();
        fs::write(&coder, "model: m\nedited\n").unwrap();
        let rep = t.store.undo("opencode").unwrap();
        assert_eq!(rep.kept.len(), 1, "{rep:?}");
        assert!(rep.kept[0].1.contains("before"), "{rep:?}");
        fs::write(t.home.join("conf.json"), "{ \"x\": 1 }").unwrap();
        t.store
            .connect("opencode", &edits(&t.home, "m"), &meta(&t, "m"), true)
            .unwrap();
        let manifest: Manifest = serde_json::from_str(
            &fs::read_to_string(t.store.dir.join("opencode/manifest.json")).unwrap(),
        )
        .unwrap();
        let names: Vec<&String> = manifest
            .entries
            .iter()
            .filter_map(|e| e.before.as_ref())
            .collect();
        let mut unique = names.clone();
        unique.dedup();
        assert_eq!(names.len(), unique.len(), "{names:?}");
        let coder_entry = manifest.entries.iter().find(|e| e.path == coder).unwrap();
        let backup = t
            .store
            .dir
            .join("opencode/before")
            .join(coder_entry.before.as_ref().unwrap());
        assert_eq!(fs::read_to_string(backup).unwrap(), "MINE\n");
    }

    #[test]
    fn undo_keeps_a_file_whose_block_end_marker_is_gone() {
        let t = setup();
        fs::write(t.home.join("AGENTS.md"), "# Mine\n").unwrap();
        t.store
            .connect("opencode", &edits(&t.home, "m"), &meta(&t, "m"), false)
            .unwrap();
        let text = fs::read_to_string(t.home.join("AGENTS.md")).unwrap();
        let broken = text.replace("<!-- torsion-connect:end opencode -->", "") + "more\n";
        fs::write(t.home.join("AGENTS.md"), &broken).unwrap();
        let rep = t.store.undo("opencode").unwrap();
        assert!(
            rep.kept.iter().any(|(p, _)| p.ends_with("AGENTS.md")),
            "{rep:?}"
        );
        assert_eq!(
            fs::read_to_string(t.home.join("AGENTS.md")).unwrap(),
            broken
        );
        // And a reconnect refuses to add a second block.
        let err = t
            .store
            .connect("opencode", &edits(&t.home, "m"), &meta(&t, "m"), false)
            .unwrap_err();
        assert!(err.to_string().contains("end marker"), "{err}");
    }

    #[test]
    fn undo_removes_the_directories_connect_created() {
        let t = setup();
        let edits = vec![Edit::File {
            path: t.home.join("a/b/coder.md"),
            contents: "x\n".into(),
        }];
        fs::create_dir_all(t.home.join("a")).unwrap();
        fs::write(t.home.join("a/keep.txt"), "").unwrap();
        t.store
            .connect("opencode", &edits, &meta(&t, "m"), false)
            .unwrap();
        // Something of the user's lands in b after connect: b stays.
        t.store.undo("opencode").unwrap();
        assert!(!t.home.join("a/b").exists());
        assert!(t.home.join("a/keep.txt").exists());
    }
}
