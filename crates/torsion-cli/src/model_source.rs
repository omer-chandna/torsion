//! Which model a request's `model` field names, and which engine runs it.

use crate::commands::models;
use crate::config::Config;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};
use torsion_catalog::Catalog;
use torsion_gguf::GgufFile;
use torsion_server::{ModelSource, ModelSpec, Route, ServeError, Unusable};
use torsion_sys::engine::{EngineDesc, builtin_engines};
use torsion_sys::plugin::{CudaPlugin, PluginError};

/// A model found on disk, under every name it answers to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Entry {
    /// The name `torsion models` prints.
    pub name: String,
    pub path: PathBuf,
    pub architecture: String,
    pub complete: bool,
    /// Catalog ids (`qwen4-35b-a3b`, `qwen4-35b-a3b:q6_k`) of a model that was downloaded from the
    /// catalog.
    pub aliases: Vec<String>,
}

impl Entry {
    /// What to call this model to pick it out: its catalog id with the quant, else its path.
    fn label(&self) -> String {
        self.aliases
            .iter()
            .find(|a| a.contains(':'))
            .cloned()
            .unwrap_or_else(|| self.path.display().to_string())
    }
}

/// The engines this build can run, and why the GPU ones are missing when they are.
pub struct Engines {
    list: Vec<EngineDesc>,
    plugin_error: Option<PluginError>,
}

impl Engines {
    /// The CUDA plugin's engines first, then the built-in ones.
    pub fn load() -> Self {
        let mut list = Vec::new();
        let mut plugin_error = None;
        match CudaPlugin::load() {
            Ok(p) => list.extend(p.engines()),
            Err(e) => plugin_error = Some(e),
        }
        list.extend(builtin_engines());
        Engines { list, plugin_error }
    }

    #[cfg(test)]
    fn new(list: Vec<EngineDesc>, plugin_error: Option<PluginError>) -> Self {
        Engines { list, plugin_error }
    }

    /// The first engine that runs `architecture`, else why there is none: no engine runs it, or
    /// the one that would (a GPU architecture) is in the missing CUDA plugin.
    pub fn for_architecture(&self, architecture: &str) -> Result<EngineDesc, (Unusable, String)> {
        if let Some(d) = self
            .list
            .iter()
            .find(|d| d.architectures().iter().any(|a| a == architecture))
        {
            return Ok(d.clone());
        }
        let mut msg = format!("no engine runs the architecture `{architecture}`");
        // The architectures a plugin engine serves: only for these does the plugin matter.
        let gpu = matches!(architecture, "qwen35" | "qwen4exp");
        match &self.plugin_error {
            Some(e) if gpu => {
                msg.push_str(&format!(": {}", plugin_message(e)));
            }
            _ => {
                let have: Vec<String> = self.list.iter().map(EngineDesc::name).collect();
                msg.push_str(&format!(" (engines: {})", have.join(", ")));
            }
        }
        let kind = if gpu && self.plugin_error.is_some() {
            Unusable::NoEngine
        } else {
            Unusable::UnsupportedArchitecture
        };
        Err((kind, msg))
    }
}

/// `e`, with where the plugin is looked for and how to get it.
fn plugin_message(e: &PluginError) -> String {
    plugin_message_for(e, cfg!(target_os = "macos"))
}

/// [`plugin_message`] for macOS (`macos`), which has no CUDA to build for, or another system.
fn plugin_message_for(e: &PluginError, macos: bool) -> String {
    if macos {
        return "CUDA is not available on macOS, so this build has no GPU engines".into();
    }
    const BUILD: &str =
        "build torsion with `--features cuda` (and the CUDA toolkit) to get the GPU engines";
    match e {
        PluginError::NotBuilt => {
            let lib = if cfg!(windows) {
                "torsion_cuda.dll"
            } else if cfg!(target_os = "macos") {
                "libtorsion_cuda.dylib"
            } else {
                "libtorsion_cuda.so"
            };
            let looked = std::env::current_exe()
                .ok()
                .and_then(|x| x.parent().map(|d| d.join(lib)))
                .unwrap_or_else(|| PathBuf::from(lib));
            format!(
                "this build has no CUDA support, so it would look for the plugin at {}; {BUILD}",
                looked.display()
            )
        }
        PluginError::NotFound(_) => format!("{e}; {BUILD}"),
        other => format!(
            "{other}; if the plugin is there, check the NVIDIA driver and cuBLAS (`torsion hw`)"
        ),
    }
}

/// A request makes the source scan the disk at most this often.
const RESCAN_EVERY: Duration = Duration::from_secs(5);

pub struct CliModelSource {
    scan: Box<dyn Fn() -> Vec<Entry> + Send + Sync>,
    /// Scanning opens every GGUF on the machine and takes about a second, so it happens once at
    /// construction, and again for a request only when the name is not known or its model looks
    /// stale, at most once per [`RESCAN_EVERY`].
    state: Mutex<Scanned>,
    engines: Engines,
    clock: Box<dyn Fn() -> Instant + Send + Sync>,
}

struct Scanned {
    /// What the last scan found.
    entries: Vec<Entry>,
    /// When a request last made the source scan.
    last_rescan: Option<Instant>,
}

impl CliModelSource {
    /// Models from this machine's discovery roots and configuration, engines from the built-in
    /// set and the CUDA plugin.
    pub fn from_config(cfg: Config, catalog: Catalog) -> Self {
        let scan = scanner(cfg, catalog, |w| eprintln!("warning: {w}"));
        Self::new(Box::new(scan), Engines::load())
    }

    pub fn new(scan: Box<dyn Fn() -> Vec<Entry> + Send + Sync>, engines: Engines) -> Self {
        let entries = scan();
        Self {
            scan,
            state: Mutex::new(Scanned {
                entries,
                last_rescan: None,
            }),
            engines,
            clock: Box::new(Instant::now),
        }
    }

    #[cfg(test)]
    fn with_clock(mut self, clock: Box<dyn Fn() -> Instant + Send + Sync>) -> Self {
        self.clock = clock;
        self
    }

    /// Why no GPU engine is available, if that is so.
    pub fn plugin_note(&self) -> Option<String> {
        self.engines.plugin_error.as_ref().map(plugin_message)
    }

    fn state(&self) -> std::sync::MutexGuard<'_, Scanned> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn cached(&self) -> Vec<Entry> {
        self.state().entries.clone()
    }

    fn rescan(&self) -> Vec<Entry> {
        let found = (self.scan)();
        self.state().entries = found.clone();
        found
    }

    /// A fresh scan, unless a request made one less than [`RESCAN_EVERY`] ago.
    fn rescan_if_due(&self) -> Option<Vec<Entry>> {
        let now = (self.clock)();
        {
            let mut st = self.state();
            if st
                .last_rescan
                .is_some_and(|t| now.saturating_duration_since(t) < RESCAN_EVERY)
            {
                return None;
            }
            st.last_rescan = Some(now);
        }
        Some(self.rescan())
    }

    fn spec(&self, name: &str, path: &Path, architecture: &str) -> Result<ModelSpec, ServeError> {
        let engine = self
            .engines
            .for_architecture(architecture)
            .map_err(|(kind, m)| ServeError::Unusable(kind, format!("{name}: {m}")))?;
        Ok(ModelSpec {
            name: name.to_string(),
            gguf: path.to_path_buf(),
            engine,
        })
    }
}

/// Scans with `cfg` and `catalog`. Only the first scan, at startup, passes discovery's warnings to
/// `warn`: a rescan finds the same unreadable files and would repeat them.
fn scanner(
    cfg: Config,
    catalog: Catalog,
    warn: impl Fn(String) + Send + Sync + 'static,
) -> impl Fn() -> Vec<Entry> + Send + Sync {
    let first = AtomicBool::new(true);
    move || {
        let loud = first.swap(false, Ordering::SeqCst);
        scan(&cfg, &catalog, &mut |w| {
            if loud {
                warn(w)
            }
        })
    }
}

fn scan(cfg: &Config, catalog: &Catalog, warn: &mut dyn FnMut(String)) -> Vec<Entry> {
    models::discover_local_with(cfg, warn)
        .iter()
        .map(|m| {
            let mut aliases = Vec::new();
            if let Some((c, q)) = models::catalog_match(m, catalog) {
                aliases.push(format!("{}:{}", c.id, q.name));
                aliases.push(c.id.clone());
            }
            Entry {
                name: models::display_name(m),
                path: m.path.clone(),
                architecture: m.architecture.clone(),
                complete: m.complete,
                aliases,
            }
        })
        .collect()
}

/// The entries `name` picks out: an exact name, alias or path, else a case-insensitive name or
/// alias.
fn matches<'a>(found: &'a [Entry], name: &str) -> Vec<&'a Entry> {
    let by = |same: &dyn Fn(&str) -> bool| -> Vec<&Entry> {
        found
            .iter()
            .filter(|e| same(&e.name) || e.aliases.iter().any(|a| same(a)))
            .collect()
    };
    let at = Path::new(name);
    let hits: Vec<&Entry> = found.iter().filter(|e| e.path == at).collect();
    if !hits.is_empty() {
        return hits;
    }
    let hits = by(&|n| n == name);
    if hits.is_empty() {
        by(&|n| n.eq_ignore_ascii_case(name))
    } else {
        hits
    }
}

/// `name` as the path of a GGUF file to serve: an absolute local path ending in `.gguf` (any
/// case), else `None`. Decided from the string alone, before any filesystem call, so a request
/// cannot make the server open a share or a device. On Windows (`windows`) that is a drive-letter
/// path (`C:\` or `C:/`), never UNC (`\\server\share`, `//server/share`), a device or verbatim
/// path (`\\.\`, `\\?\`, `\??\`) or a stream (`file.gguf:x`); elsewhere a path that starts with
/// one `/`.
fn local_gguf_path(name: &str, windows: bool) -> Option<&Path> {
    let b = name.as_bytes();
    let absolute = if windows {
        b.len() > 3
            && b[0].is_ascii_alphabetic()
            && b[1] == b':'
            && matches!(b[2], b'\\' | b'/')
            && !b[2..].contains(&b':')
    } else {
        b.first() == Some(&b'/') && b.get(1) != Some(&b'/')
    };
    let gguf = b.len() > 5 && b[b.len() - 5..].eq_ignore_ascii_case(b".gguf");
    (absolute && gguf).then(|| Path::new(name))
}

fn unknown(name: &str) -> ServeError {
    ServeError::UnknownModel(name.to_string())
}

impl ModelSource for CliModelSource {
    fn resolve(&self, name: &str) -> Result<ModelSpec, ServeError> {
        // Only this decides whether the request's string reaches the filesystem.
        let path = local_gguf_path(name, cfg!(windows));
        let mut found = self.cached();
        let hits = matches(&found, name);
        // Not known: a model pulled since the last scan may be there now. Known but incomplete, or
        // its file gone: the download may have finished, or a re-pull replaced the file.
        let miss = hits.is_empty() && !path.is_some_and(Path::is_file);
        let stale = hits.iter().any(|e| !e.complete || !e.path.is_file());
        if (miss || stale)
            && let Some(fresh) = self.rescan_if_due()
        {
            found = fresh;
        }
        let hits = matches(&found, name);
        if hits.len() > 1 {
            let candidates: Vec<String> = hits.iter().map(|e| e.label()).collect();
            return Err(ServeError::Ambiguous(format!(
                "model `{name}` matches {} models; name one of: {}",
                hits.len(),
                candidates.join(", ")
            )));
        }
        let entry = hits.first().copied();
        if let Some(e) = entry {
            if !e.complete {
                return Err(ServeError::Unusable(
                    Unusable::Incomplete,
                    format!(
                        "{name}: the model is incomplete (a shard is missing); finish the \
                         download with `torsion pull`"
                    ),
                ));
            }
            return self.spec(&e.name, &e.path, &e.architecture);
        }
        if let Some(path) = path
            && path.is_file()
        {
            let gguf = GgufFile::open(path).map_err(|e| {
                ServeError::Unusable(
                    Unusable::NotGguf,
                    format!("{name}: not a readable GGUF: {e}"),
                )
            })?;
            let arch = gguf.architecture().ok_or_else(|| {
                ServeError::Unusable(
                    Unusable::NotGguf,
                    format!("{name}: the GGUF has no general.architecture"),
                )
            })?;
            return self.spec(name, path, arch);
        }
        Err(unknown(name))
    }

    /// `Local` for every name `resolve` would try here, incomplete models and GGUF paths included
    /// (the engine thread says what is wrong with them); from the last scan, never a new one.
    fn route(&self, name: &str) -> Route {
        if !matches(&self.cached(), name).is_empty()
            || local_gguf_path(name, cfg!(windows)).is_some()
        {
            Route::Local
        } else {
            Route::Upstream
        }
    }

    /// Complete models that an engine here runs: what a request can name and get an answer.
    fn list(&self) -> Vec<String> {
        let found: Vec<Entry> = self
            .cached()
            .into_iter()
            .filter(|e| e.complete && self.engines.for_architecture(&e.architecture).is_ok())
            .collect();
        let mut names: Vec<String> = Vec::new();
        for e in &found {
            // Two files can share a display name; the catalog id tells them apart and resolves.
            let clash = found.iter().filter(|o| o.name == e.name).count() > 1;
            let name = match e.aliases.first() {
                Some(alias) if clash => alias.clone(),
                _ => e.name.clone(),
            };
            if !names.contains(&name) {
                names.push(name);
            }
        }
        names
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use torsion_gguf::Value;
    use torsion_gguf::testutil::GgufBuilder;
    use torsion_server::Unusable;

    fn toy_gguf(dir: &Path, file: &str, arch: &str) -> PathBuf {
        let path = dir.join(file);
        let bytes = GgufBuilder::new()
            .kv("general.architecture", Value::String(arch.into()))
            .build();
        std::fs::write(&path, bytes).unwrap();
        path
    }

    fn entry(name: &str, path: &Path, arch: &str, aliases: &[&str]) -> Entry {
        Entry {
            name: name.into(),
            path: path.to_path_buf(),
            architecture: arch.into(),
            complete: true,
            aliases: aliases.iter().map(|s| s.to_string()).collect(),
        }
    }

    fn source(entries: Vec<Entry>, plugin_error: Option<PluginError>) -> CliModelSource {
        CliModelSource::new(
            Box::new(move || entries.clone()),
            Engines::new(builtin_engines(), plugin_error),
        )
    }

    type Shared<T> = std::sync::Arc<std::sync::Mutex<T>>;

    /// A source whose scanner counts its calls and returns what `entries` holds at the time, and
    /// whose clock is `clock`.
    fn counting_source(
        entries: Shared<Vec<Entry>>,
        clock: Shared<Instant>,
    ) -> (
        CliModelSource,
        std::sync::Arc<std::sync::atomic::AtomicUsize>,
    ) {
        let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let seen = calls.clone();
        let s = CliModelSource::new(
            Box::new(move || {
                seen.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                entries.lock().unwrap().clone()
            }),
            Engines::new(builtin_engines(), None),
        )
        .with_clock(Box::new(move || *clock.lock().unwrap()));
        (s, calls)
    }

    fn shared<T>(v: T) -> Shared<T> {
        std::sync::Arc::new(std::sync::Mutex::new(v))
    }

    fn count(calls: &std::sync::atomic::AtomicUsize) -> usize {
        calls.load(std::sync::atomic::Ordering::SeqCst)
    }

    #[test]
    fn route_uses_the_cached_list_and_never_rescans() {
        let dir = tempfile::tempdir().unwrap();
        let path = toy_gguf(dir.path(), "m.gguf", "toy");
        let mut half = entry("half:1b", &path, "toy", &[]);
        half.complete = false;
        let entries = shared(vec![entry("toy-model:1b", &path, "toy", &["cat:q4"]), half]);
        let (s, calls) = counting_source(entries, shared(Instant::now()));
        let after_new = count(&calls);
        assert_eq!(s.route("claude-opus-5-5"), Route::Upstream);
        assert_eq!(s.route("toy-model:1b"), Route::Local);
        assert_eq!(s.route("CAT:Q4"), Route::Local);
        // Not listed (incomplete), but local: the engine thread explains what is wrong with it.
        assert_eq!(s.route("half:1b"), Route::Local);
        assert_eq!(s.route(path.to_str().unwrap()), Route::Local);
        assert_eq!(count(&calls), after_new);
    }

    #[test]
    fn repeated_resolves_of_a_known_name_do_not_rescan() {
        let dir = tempfile::tempdir().unwrap();
        let path = toy_gguf(dir.path(), "m.gguf", "toy");
        let entries = shared(vec![entry("toy-model:1b", &path, "toy", &["cat:q4"])]);
        let (s, calls) = counting_source(entries, shared(Instant::now()));
        let after_new = count(&calls);
        for _ in 0..3 {
            s.resolve("toy-model:1b").unwrap();
            s.resolve("cat:q4").unwrap();
            s.list();
        }
        assert_eq!(count(&calls), after_new);
    }

    #[test]
    fn a_miss_rescans_once_and_finds_a_model_added_since() {
        let dir = tempfile::tempdir().unwrap();
        let path = toy_gguf(dir.path(), "m.gguf", "toy");
        let entries = shared(Vec::new());
        let clock = shared(Instant::now());
        let (s, calls) = counting_source(entries.clone(), clock.clone());
        let before = count(&calls);
        assert!(matches!(
            s.resolve("late"),
            Err(ServeError::UnknownModel(_))
        ));
        assert_eq!(count(&calls), before + 1);
        // pulled while the server runs
        entries
            .lock()
            .unwrap()
            .push(entry("late", &path, "toy", &[]));
        *clock.lock().unwrap() += RESCAN_EVERY;
        assert_eq!(s.resolve("late").unwrap().gguf, path);
        assert_eq!(count(&calls), before + 2);
        assert_eq!(s.list(), vec!["late".to_string()]);
        s.resolve("late").unwrap();
        assert_eq!(count(&calls), before + 2);
    }

    /// Unknown names cannot make the server scan the disk more than once per `RESCAN_EVERY`:
    /// inside that window they are answered from what the last scan found.
    #[test]
    fn miss_rescans_are_rate_limited() {
        let dir = tempfile::tempdir().unwrap();
        let path = toy_gguf(dir.path(), "m.gguf", "toy");
        let entries = shared(Vec::new());
        let clock = shared(Instant::now());
        let (s, calls) = counting_source(entries.clone(), clock.clone());
        let before = count(&calls);
        s.resolve("a").unwrap_err();
        assert_eq!(count(&calls), before + 1);
        entries
            .lock()
            .unwrap()
            .push(entry("late", &path, "toy", &[]));
        for name in ["b", "c", "late"] {
            assert!(matches!(s.resolve(name), Err(ServeError::UnknownModel(_))));
        }
        assert_eq!(count(&calls), before + 1);
        *clock.lock().unwrap() += RESCAN_EVERY;
        assert_eq!(s.resolve("late").unwrap().gguf, path);
        assert_eq!(count(&calls), before + 2);
    }

    /// A hit that is incomplete, or whose file is gone (Ollama prunes the old blob after a
    /// re-pull), is checked once against a fresh scan.
    #[test]
    fn a_stale_hit_rescans_once() {
        let dir = tempfile::tempdir().unwrap();
        let old = toy_gguf(dir.path(), "old.gguf", "toy");
        let new = toy_gguf(dir.path(), "new.gguf", "toy");
        let mut half = entry("half", &new, "toy", &[]);
        half.complete = false;
        let entries = shared(vec![half, entry("moved", &old, "toy", &[])]);
        let clock = shared(Instant::now());
        let (s, calls) = counting_source(entries.clone(), clock.clone());
        let before = count(&calls);
        // The download finished and the re-pull pruned the old blob.
        std::fs::remove_file(&old).unwrap();
        *entries.lock().unwrap() = vec![
            entry("half", &new, "toy", &[]),
            entry("moved", &new, "toy", &[]),
        ];
        assert_eq!(s.resolve("half").unwrap().gguf, new);
        assert_eq!(count(&calls), before + 1);
        assert_eq!(s.resolve("moved").unwrap().gguf, new);
        assert_eq!(count(&calls), before + 1);

        // Incomplete in the cache and on disk: refused. Inside the window since the rescan above,
        // asking again answers from the cache; after it, one more scan.
        let mut half = entry("half", &new, "toy", &[]);
        half.complete = false;
        *entries.lock().unwrap() = vec![half];
        s.rescan();
        let err = |s: &CliModelSource| match s.resolve("half") {
            Err(ServeError::Unusable(Unusable::Incomplete, _)) => {}
            other => panic!("{other:?}"),
        };
        let before = count(&calls);
        err(&s);
        err(&s);
        assert_eq!(count(&calls), before);
        *clock.lock().unwrap() += RESCAN_EVERY;
        err(&s);
        assert_eq!(count(&calls), before + 1);
    }

    /// Discovery warns about files it cannot read when the server starts, not on every rescan.
    #[test]
    fn discovery_warnings_print_only_at_startup() {
        use crate::config::Config;
        let tmp = tempfile::tempdir().unwrap();
        let empty = |n: &str| {
            let d = tmp.path().join(n);
            std::fs::create_dir_all(&d).unwrap();
            d
        };
        let models = empty("models");
        std::fs::write(models.join("junk.gguf"), b"not a gguf").unwrap();
        let mut cfg = Config::default();
        cfg.paths.models_dir = Some(models);
        cfg.paths.ollama_dir = Some(empty("ollama"));
        cfg.paths.lmstudio_dirs = vec![empty("lmstudio")];
        cfg.paths.hf_hub_dir = Some(empty("hf"));
        cfg.paths.llama_cpp_dir = Some(empty("llama"));
        let warnings = shared(Vec::<String>::new());
        let sink = warnings.clone();
        let s = CliModelSource::new(
            Box::new(scanner(cfg, Catalog { models: Vec::new() }, move |w| {
                sink.lock().unwrap().push(w)
            })),
            Engines::new(builtin_engines(), None),
        );
        let seen = warnings.lock().unwrap().clone();
        assert_eq!(seen.len(), 1, "{seen:?}");
        assert!(seen[0].contains("junk.gguf"), "{seen:?}");
        s.resolve("nope").unwrap_err();
        s.rescan();
        let seen = warnings.lock().unwrap().clone();
        assert_eq!(seen.len(), 1, "{seen:?}");
    }

    #[test]
    fn resolves_a_discovered_name_to_its_engine() {
        let dir = tempfile::tempdir().unwrap();
        let path = toy_gguf(dir.path(), "m.gguf", "toy");
        let s = source(vec![entry("toy-model:1b", &path, "toy", &[])], None);
        let spec = s.resolve("toy-model:1b").unwrap();
        assert_eq!(spec.name, "toy-model:1b");
        assert_eq!(spec.gguf, path);
        assert_eq!(spec.engine.name(), "toy");
        assert_eq!(s.list(), vec!["toy-model:1b".to_string()]);
    }

    #[test]
    fn resolves_catalog_ids_of_downloaded_models() {
        let dir = tempfile::tempdir().unwrap();
        let path = toy_gguf(dir.path(), "m.gguf", "toy");
        let s = source(
            vec![entry("m", &path, "toy", &["cat-model:q6_k", "cat-model"])],
            None,
        );
        assert_eq!(s.resolve("cat-model:q6_k").unwrap().gguf, path);
        assert_eq!(s.resolve("cat-model").unwrap().gguf, path);
    }

    #[test]
    fn resolves_a_gguf_path_by_its_architecture() {
        let dir = tempfile::tempdir().unwrap();
        let path = toy_gguf(dir.path(), "free.gguf", "toy");
        let s = source(Vec::new(), None);
        let spec = s.resolve(path.to_str().unwrap()).unwrap();
        assert_eq!(spec.gguf, path);
        assert_eq!(spec.engine.name(), "toy");
    }

    #[test]
    fn a_path_model_must_be_an_absolute_local_gguf_path() {
        for ok in [r"C:\models\m.gguf", "c:/models/m.GGUF", r"D:\a b\m.Gguf"] {
            assert_eq!(
                local_gguf_path(ok, true),
                Some(Path::new(ok)),
                "windows: {ok}"
            );
        }
        for bad in [
            r"\\server\share\m.gguf",
            "//server/share/m.gguf",
            r"\\?\C:\models\m.gguf",
            r"\\.\C:\models\m.gguf",
            r"\\?\UNC\server\share\m.gguf",
            r"\??\C:\models\m.gguf",
            "C:m.gguf",
            r"\models\m.gguf",
            "/models/m.gguf",
            "m.gguf",
            r".\m.gguf",
            r"..\m.gguf",
            r"C:\models\m.bin",
            r"C:\models\m.gguf.part",
            r"C:\models\sha256-c7f6915f",
            r"C:\",
            "",
        ] {
            assert_eq!(local_gguf_path(bad, true), None, "windows: {bad}");
        }
        for ok in ["/models/m.gguf", "/m.GGUF"] {
            assert_eq!(
                local_gguf_path(ok, false),
                Some(Path::new(ok)),
                "unix: {ok}"
            );
        }
        for bad in [
            "m.gguf",
            "./m.gguf",
            "../m.gguf",
            "//server/share/m.gguf",
            r"C:\models\m.gguf",
            "/models/m.bin",
            "/models/sha256-c7f6915f",
            "",
        ] {
            assert_eq!(local_gguf_path(bad, false), None, "unix: {bad}");
        }
    }

    /// A UNC path would make Windows open an SMB connection (and offer the user's NTLM hash); it
    /// is refused before any filesystem call, so this host (which never resolves) is not tried.
    #[test]
    fn unc_and_device_paths_are_unknown_models() {
        let s = source(Vec::new(), None);
        for name in [
            r"\\torsion-test.invalid\share\m.gguf",
            r"\\?\UNC\torsion-test.invalid\share\m.gguf",
            r"\\.\torsion-test-device\m.gguf",
            "//torsion-test.invalid/share/m.gguf",
        ] {
            let err = s.resolve(name).unwrap_err();
            assert_eq!(err, ServeError::UnknownModel(name.into()));
            assert!(err.to_string().contains("absolute"), "{err}");
        }
    }

    #[test]
    fn relative_and_non_gguf_paths_are_refused_even_when_the_file_exists() {
        let cwd = std::env::current_dir().unwrap();
        let dir = tempfile::tempdir_in(&cwd).unwrap();
        toy_gguf(dir.path(), "m.gguf", "toy");
        let rel = Path::new(dir.path().file_name().unwrap()).join("m.gguf");
        assert!(
            rel.is_file(),
            "{} exists relative to the cwd",
            rel.display()
        );
        let s = source(Vec::new(), None);
        for name in [
            rel.to_str().unwrap().to_string(),
            format!("./{}", rel.to_str().unwrap()),
        ] {
            assert_eq!(
                s.resolve(&name).unwrap_err(),
                ServeError::UnknownModel(name.clone())
            );
        }
        for file in ["m.bin", "blob", "m.gguf.part"] {
            let path = toy_gguf(dir.path(), file, "toy");
            let name = path.to_str().unwrap();
            assert_eq!(
                s.resolve(name).unwrap_err(),
                ServeError::UnknownModel(name.into()),
                "{file}"
            );
        }
    }

    /// Discovered models answer to their path too, whatever its extension (Ollama blobs have
    /// none): discovery already found the file, so no request string reaches the filesystem.
    #[test]
    fn a_discovered_model_resolves_by_its_path() {
        let dir = tempfile::tempdir().unwrap();
        let blob = toy_gguf(dir.path(), "sha256-0123abcd", "toy");
        let s = source(vec![entry("blob-model:9b", &blob, "toy", &[])], None);
        let spec = s.resolve(blob.to_str().unwrap()).unwrap();
        assert_eq!((spec.name.as_str(), spec.gguf), ("blob-model:9b", blob));
    }

    #[test]
    fn unknown_name_is_an_unknown_model_error() {
        let s = source(Vec::new(), None);
        assert_eq!(
            s.resolve("nope").unwrap_err(),
            ServeError::UnknownModel("nope".into())
        );
    }

    #[test]
    fn a_missing_plugin_message_names_the_path_and_the_feature() {
        let dir = tempfile::tempdir().unwrap();
        let path = toy_gguf(dir.path(), "q.gguf", "qwen35");
        let missing = dir.path().join("torsion_cuda.dll");
        let s = source(
            vec![entry("q", &path, "qwen35", &[])],
            Some(PluginError::NotFound(missing.clone())),
        );
        let msg = s.resolve("q").unwrap_err().to_string();
        assert!(msg.contains("qwen35"), "{msg}");
        if cfg!(target_os = "macos") {
            assert!(msg.contains("CUDA is not available on macOS"), "{msg}");
        } else {
            assert!(msg.contains(&missing.display().to_string()), "{msg}");
            assert!(msg.contains("--features cuda"), "{msg}");
        }
    }

    /// Only the architectures a plugin engine serves get the CUDA hint; for others, more GPU
    /// support would not help.
    #[test]
    fn an_architecture_no_plugin_serves_gets_no_cuda_hint() {
        let dir = tempfile::tempdir().unwrap();
        let path = toy_gguf(dir.path(), "q.gguf", "llama");
        let s = source(
            vec![entry("q", &path, "llama", &[])],
            Some(PluginError::NotBuilt),
        );
        let msg = s.resolve("q").unwrap_err().to_string();
        assert!(
            msg.contains("`llama`") && msg.contains("engines: toy"),
            "{msg}"
        );
        assert!(!msg.contains("cuda"), "{msg}");
    }

    /// macOS has no CUDA: the hint says so instead of suggesting a CUDA build.
    #[test]
    fn on_macos_the_hint_says_cuda_is_not_available() {
        for e in [
            PluginError::NotBuilt,
            PluginError::NotFound(PathBuf::from("libtorsion_cuda.dylib")),
        ] {
            let msg = plugin_message_for(&e, true);
            assert!(msg.contains("CUDA is not available on macOS"), "{msg}");
            assert!(!msg.contains("--features cuda"), "{msg}");
            assert!(plugin_message_for(&e, false).contains("--features cuda"));
        }
    }

    #[test]
    fn a_build_without_cuda_says_where_it_looks_and_how_to_build() {
        let dir = tempfile::tempdir().unwrap();
        let path = toy_gguf(dir.path(), "q.gguf", "qwen35");
        let s = source(
            vec![entry("q", &path, "qwen35", &[])],
            Some(PluginError::NotBuilt),
        );
        let msg = s.resolve("q").unwrap_err().to_string();
        if cfg!(target_os = "macos") {
            assert!(msg.contains("CUDA is not available on macOS"), "{msg}");
        } else {
            assert!(msg.contains("torsion_cuda"), "{msg}");
            assert!(msg.contains("--features cuda"), "{msg}");
        }
    }

    #[test]
    fn same_named_files_are_listed_by_catalog_id() {
        let dir = tempfile::tempdir().unwrap();
        let a = toy_gguf(dir.path(), "a.gguf", "toy");
        let b = toy_gguf(dir.path(), "b.gguf", "toy");
        let s = source(
            vec![
                entry("Same", &a, "toy", &["m:q4", "m"]),
                entry("Same", &b, "toy", &["m:q6", "m"]),
                entry("other", &a, "toy", &[]),
            ],
            None,
        );
        assert_eq!(s.list(), vec!["m:q4", "m:q6", "other"]);
        assert_eq!(s.resolve("m:q6").unwrap().gguf, b);
    }

    #[test]
    fn a_name_shared_by_two_quants_is_ambiguous() {
        let dir = tempfile::tempdir().unwrap();
        let a = toy_gguf(dir.path(), "a.gguf", "toy");
        let b = toy_gguf(dir.path(), "b.gguf", "toy");
        let s = source(
            vec![
                entry("Cat", &a, "toy", &["cat:q4_k_m", "cat"]),
                entry("Cat", &b, "toy", &["cat:q6_k", "cat"]),
            ],
            None,
        );
        for name in ["cat", "Cat", "CAT"] {
            let err = s.resolve(name).unwrap_err();
            assert!(matches!(err, ServeError::Ambiguous(_)), "{name}: {err:?}");
            let msg = err.to_string();
            assert!(msg.contains("cat:q4_k_m"), "{msg}");
            assert!(msg.contains("cat:q6_k"), "{msg}");
        }
        assert_eq!(s.resolve("cat:q6_k").unwrap().gguf, b);
    }

    #[test]
    fn a_case_insensitive_collision_is_ambiguous_and_lists_paths_without_ids() {
        let dir = tempfile::tempdir().unwrap();
        let a = toy_gguf(dir.path(), "a.gguf", "toy");
        let b = toy_gguf(dir.path(), "b.gguf", "toy");
        let s = source(
            vec![entry("Foo", &a, "toy", &[]), entry("foo", &b, "toy", &[])],
            None,
        );
        // Each exact name is fine; a third spelling collides.
        assert_eq!(s.resolve("Foo").unwrap().gguf, a);
        assert_eq!(s.resolve("foo").unwrap().gguf, b);
        let msg = s.resolve("FOO").unwrap_err().to_string();
        assert!(msg.contains(&a.display().to_string()), "{msg}");
        assert!(msg.contains(&b.display().to_string()), "{msg}");
    }

    /// `/v1/models` lists only what a request can run: complete models with an engine here.
    #[test]
    fn list_shows_only_models_an_engine_here_runs() {
        let dir = tempfile::tempdir().unwrap();
        let path = toy_gguf(dir.path(), "m.gguf", "toy");
        let s = source(
            vec![
                entry("runs", &path, "toy", &[]),
                entry("odd", &path, "nope", &[]),
                entry("gpu", &path, "qwen35", &[]),
            ],
            Some(PluginError::NotBuilt),
        );
        assert_eq!(s.list(), vec!["runs".to_string()]);
    }

    /// A model that cannot run here is refused with what is wrong, so the server answers 400 with
    /// that `code` and clients do not retry.
    #[test]
    fn permanent_model_problems_have_their_own_kind() {
        let dir = tempfile::tempdir().unwrap();
        let path = toy_gguf(dir.path(), "m.gguf", "toy");
        let mut half = entry("half", &path, "toy", &[]);
        half.complete = false;
        let s = source(
            vec![
                half,
                entry("odd", &path, "nope", &[]),
                entry("gpu", &path, "qwen35", &[]),
            ],
            Some(PluginError::NotBuilt),
        );
        let kind = |name: &str| match s.resolve(name) {
            Err(ServeError::Unusable(k, _)) => k,
            other => panic!("{name}: {other:?}"),
        };
        assert_eq!(kind("half"), Unusable::Incomplete);
        assert_eq!(kind("odd"), Unusable::UnsupportedArchitecture);
        assert_eq!(kind("gpu"), Unusable::NoEngine);

        let junk = dir.path().join("junk.gguf");
        std::fs::write(&junk, b"not a gguf").unwrap();
        assert_eq!(kind(junk.to_str().unwrap()), Unusable::NotGguf);
        let bare = dir.path().join("bare.gguf");
        std::fs::write(&bare, GgufBuilder::new().build()).unwrap();
        assert_eq!(kind(bare.to_str().unwrap()), Unusable::NotGguf);
    }

    #[test]
    fn an_incomplete_model_is_not_listed_and_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let path = toy_gguf(dir.path(), "m.gguf", "toy");
        let mut e = entry("half", &path, "toy", &[]);
        e.complete = false;
        let s = source(vec![e], None);
        assert!(s.list().is_empty());
        let msg = s.resolve("half").unwrap_err().to_string();
        assert!(msg.contains("incomplete"), "{msg}");
    }

    /// Real discovery: fixture GGUFs in an isolated models folder, found through `Config` and
    /// the catalog, as `torsion models` finds them.
    #[test]
    fn real_discovery_resolves_what_torsion_models_prints() {
        use crate::config::Config;
        use torsion_catalog::{Catalog, CatalogFile, CatalogModel, CatalogQuant, WeightBreakdown};

        let tmp = tempfile::tempdir().unwrap();
        let empty = |n: &str| {
            let d = tmp.path().join(n);
            std::fs::create_dir_all(&d).unwrap();
            d
        };
        let models = empty("models");
        let fixture = |file: &str, extra: &str| {
            let path = models.join(file);
            let bytes = GgufBuilder::new()
                .kv("general.architecture", Value::String("toy".into()))
                .kv("general.name", Value::String("Toy Cat".into()))
                .kv("general.padding", Value::String(extra.into()))
                .build();
            std::fs::write(&path, &bytes).unwrap();
            (path, bytes.len() as u64)
        };
        let (p4, n4) = fixture("toy-cat-q4.gguf", "");
        let (p6, n6) = fixture("toy-cat-q6.gguf", "xxxxxxxxxxxxxxxxxxxx");
        let quant = |name: &str, file: &str, size: u64| CatalogQuant {
            name: name.into(),
            label: name.to_uppercase(),
            repo: "r".into(),
            revision: "main".into(),
            files: vec![CatalogFile {
                path: file.into(),
                size,
                sha256: String::new(),
            }],
            weights: WeightBreakdown::default(),
        };
        let catalog = Catalog {
            models: vec![CatalogModel {
                id: "toy-cat".into(),
                family: "toy".into(),
                architecture: "toy".into(),
                engine: "toy".into(),
                license: "mit".into(),
                max_context: 4096,
                kv_bytes_per_token_fp16: 1,
                experts: 0,
                experts_per_token: 0,
                quants: vec![
                    quant("q4_k_m", "toy-cat-q4.gguf", n4),
                    quant("q6_k", "toy-cat-q6.gguf", n6),
                ],
            }],
        };
        let mut cfg = Config::default();
        cfg.paths.models_dir = Some(models.clone());
        cfg.paths.ollama_dir = Some(empty("ollama"));
        cfg.paths.lmstudio_dirs = vec![empty("lmstudio")];
        cfg.paths.hf_hub_dir = Some(empty("hf"));
        cfg.paths.llama_cpp_dir = Some(empty("llama"));

        let s = CliModelSource::new(
            Box::new(move || scan(&cfg, &catalog, &mut |_| {})),
            Engines::new(builtin_engines(), None),
        );
        assert_eq!(s.list(), vec!["toy-cat:q4_k_m", "toy-cat:q6_k"]);
        let q6 = s.resolve("toy-cat:q6_k").unwrap();
        assert_eq!(q6.gguf, p6);
        assert_eq!(q6.engine.name(), "toy");
        assert_eq!(s.resolve("toy-cat:q4_k_m").unwrap().gguf, p4);
        // The name `torsion models` prints is shared by both quants.
        let msg = s.resolve("Toy Cat").unwrap_err().to_string();
        assert!(
            msg.contains("toy-cat:q4_k_m") && msg.contains("toy-cat:q6_k"),
            "{msg}"
        );
        assert!(matches!(
            s.resolve("toy-cat").unwrap_err(),
            ServeError::Ambiguous(_)
        ));
        assert_eq!(
            s.resolve("nope").unwrap_err(),
            ServeError::UnknownModel("nope".into())
        );
    }
}
