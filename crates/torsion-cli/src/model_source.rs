//! Which model a request's `model` field names, and which engine runs it.

use crate::commands::models;
use crate::config::Config;
use std::path::{Path, PathBuf};
use torsion_catalog::Catalog;
use torsion_gguf::GgufFile;
use torsion_server::{ModelSource, ModelSpec, ServeError};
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

    /// The first engine that runs `architecture`.
    pub fn for_architecture(&self, architecture: &str) -> Result<EngineDesc, String> {
        if let Some(d) = self
            .list
            .iter()
            .find(|d| d.architectures().iter().any(|a| a == architecture))
        {
            return Ok(d.clone());
        }
        let mut msg = format!("no engine runs the architecture `{architecture}`");
        match &self.plugin_error {
            Some(e) => {
                msg.push_str(&format!(": {}", plugin_message(e)));
            }
            None => {
                let have: Vec<String> = self.list.iter().map(EngineDesc::name).collect();
                msg.push_str(&format!(" (engines: {})", have.join(", ")));
            }
        }
        Err(msg)
    }
}

/// `e`, with where the plugin is looked for and how to get it.
fn plugin_message(e: &PluginError) -> String {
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

pub struct CliModelSource {
    scan: Box<dyn Fn() -> Vec<Entry> + Send + Sync>,
    engines: Engines,
}

impl CliModelSource {
    /// Models from this machine's discovery roots and configuration, engines from the built-in
    /// set and the CUDA plugin.
    pub fn from_config(cfg: Config, catalog: Catalog) -> Self {
        let scan = move || scan(&cfg, &catalog);
        Self::new(Box::new(scan), Engines::load())
    }

    pub fn new(scan: Box<dyn Fn() -> Vec<Entry> + Send + Sync>, engines: Engines) -> Self {
        Self { scan, engines }
    }

    /// Why no GPU engine is available, if that is so.
    pub fn plugin_note(&self) -> Option<String> {
        self.engines.plugin_error.as_ref().map(plugin_message)
    }

    fn spec(&self, name: &str, path: &Path, architecture: &str) -> Result<ModelSpec, ServeError> {
        let engine = self
            .engines
            .for_architecture(architecture)
            .map_err(|m| ServeError::Load(format!("{name}: {m}")))?;
        Ok(ModelSpec {
            name: name.to_string(),
            gguf: path.to_path_buf(),
            engine,
        })
    }
}

fn scan(cfg: &Config, catalog: &Catalog) -> Vec<Entry> {
    models::discover_local(cfg)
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

fn unknown(name: &str) -> ServeError {
    ServeError::UnknownModel(name.to_string())
}

impl ModelSource for CliModelSource {
    fn resolve(&self, name: &str) -> Result<ModelSpec, ServeError> {
        let found = (self.scan)();
        let by = |same: &dyn Fn(&str) -> bool| {
            found
                .iter()
                .find(|e| same(&e.name) || e.aliases.iter().any(|a| same(a)))
        };
        let entry = by(&|n| n == name).or_else(|| by(&|n| n.eq_ignore_ascii_case(name)));
        if let Some(e) = entry {
            if !e.complete {
                return Err(ServeError::Load(format!(
                    "{name}: the model is incomplete (a shard is missing); finish the download \
                     with `torsion pull`"
                )));
            }
            return self.spec(&e.name, &e.path, &e.architecture);
        }
        let path = Path::new(name);
        if path.is_file() {
            let gguf = GgufFile::open(path)
                .map_err(|e| ServeError::Load(format!("{name}: not a readable GGUF: {e}")))?;
            let arch = gguf.architecture().ok_or_else(|| {
                ServeError::Load(format!("{name}: the GGUF has no general.architecture"))
            })?;
            return self.spec(name, path, arch);
        }
        Err(unknown(name))
    }

    fn list(&self) -> Vec<String> {
        let found: Vec<Entry> = (self.scan)().into_iter().filter(|e| e.complete).collect();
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
        assert!(msg.contains(&missing.display().to_string()), "{msg}");
        assert!(msg.contains("--features cuda"), "{msg}");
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
        assert!(msg.contains("torsion_cuda"), "{msg}");
        assert!(msg.contains("--features cuda"), "{msg}");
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
}
