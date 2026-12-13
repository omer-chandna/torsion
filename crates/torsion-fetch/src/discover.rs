//! Discovery of GGUF models already on the machine.

use crate::env::env_path;
use serde::Deserialize;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use torsion_gguf::{GgufFile, GgufModel};
use walkdir::WalkDir;

const OLLAMA_MODEL_LAYER: &str = "application/vnd.ollama.image.model";

/// Where a local model was found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LocalSource {
    Torsion,
    Ollama { name: String },
    LmStudio,
    HuggingFaceCache { repo: String },
    LlamaCpp,
}

impl LocalSource {
    fn rank(&self) -> u8 {
        match self {
            LocalSource::Torsion => 0,
            LocalSource::Ollama { .. } => 1,
            LocalSource::LmStudio => 2,
            LocalSource::HuggingFaceCache { .. } => 3,
            LocalSource::LlamaCpp => 4,
        }
    }
}

/// A GGUF model found on disk. Split models are listed once, from shard 1.
#[derive(Debug, Clone)]
pub struct LocalModel {
    pub path: PathBuf,
    pub source: LocalSource,
    pub architecture: String,
    pub name: Option<String>,
    pub quant: String,
    /// Sum of the shards that are present.
    pub total_bytes: u64,
    pub shard_count: usize,
    /// False when a shard of a split model is missing.
    pub complete: bool,
}

/// The folders to search.
#[derive(Debug, Clone)]
pub struct DiscoveryRoots {
    pub torsion_models: PathBuf,
    pub ollama: Option<PathBuf>,
    pub lmstudio: Vec<PathBuf>,
    pub hf_hub: Option<PathBuf>,
    pub llama_cpp: Option<PathBuf>,
}

impl DiscoveryRoots {
    /// The conventional locations for the current user.
    pub fn default_for_user(torsion_models: &Path) -> Self {
        Self::from_env(torsion_models, dirs::home_dir().as_deref(), &env_path)
    }

    /// The conventional locations given `home` and an environment lookup
    /// (unset or empty variables must give `None`). Reads nothing itself, so
    /// it is testable; on Windows the llama.cpp default comes from
    /// `LOCALAPPDATA`, else `<home>/AppData/Local`.
    pub fn from_env(
        torsion_models: &Path,
        home: Option<&Path>,
        env: &dyn Fn(&str) -> Option<PathBuf>,
    ) -> Self {
        let under_home = |rel: &str| home.map(|h| h.join(rel));
        let ollama = env("OLLAMA_MODELS").or_else(|| under_home(".ollama/models"));
        let lmstudio = [
            under_home(".lmstudio/models"),
            under_home(".cache/lm-studio/models"),
        ]
        .into_iter()
        .flatten()
        .collect();
        let hf_hub = env("HF_HUB_CACHE")
            .or_else(|| env("HF_HOME").map(|p| p.join("hub")))
            .or_else(|| under_home(".cache/huggingface/hub"));
        let llama_cpp = env("LLAMA_CACHE").or_else(|| {
            if cfg!(windows) {
                env("LOCALAPPDATA")
                    .or_else(|| under_home("AppData/Local"))
                    .map(|p| p.join("llama.cpp"))
            } else {
                under_home(".cache/llama.cpp")
            }
        });
        Self {
            torsion_models: torsion_models.to_path_buf(),
            ollama,
            lmstudio,
            hf_hub,
            llama_cpp,
        }
    }
}

/// llama.cpp's name for a `general.file_type` value.
pub fn ftype_name(file_type: u32) -> &'static str {
    match file_type {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        7 => "Q8_0",
        8 => "Q5_0",
        9 => "Q5_1",
        10 => "Q2_K",
        11 => "Q3_K_S",
        12 => "Q3_K_M",
        13 => "Q3_K_L",
        14 => "Q4_K_S",
        15 => "Q4_K_M",
        16 => "Q5_K_S",
        17 => "Q5_K_M",
        18 => "Q6_K",
        19 => "IQ2_XXS",
        20 => "IQ2_XS",
        21 => "Q2_K_S",
        22 => "IQ3_XS",
        23 => "IQ3_XXS",
        24 => "IQ1_S",
        25 => "IQ4_NL",
        26 => "IQ3_S",
        27 => "IQ3_M",
        28 => "IQ2_S",
        29 => "IQ2_M",
        30 => "IQ4_XS",
        31 => "IQ1_M",
        32 => "BF16",
        _ => "unknown",
    }
}

#[derive(Deserialize)]
struct Manifest {
    #[serde(default)]
    layers: Vec<Layer>,
}

#[derive(Deserialize)]
struct Layer {
    #[serde(rename = "mediaType")]
    media_type: String,
    digest: String,
}

struct Ctx<'a> {
    warn: &'a mut dyn FnMut(String),
    seen: HashSet<PathBuf>,
    warned: HashSet<PathBuf>,
    out: Vec<LocalModel>,
}

impl Ctx<'_> {
    fn warn_once(&mut self, key: &Path, msg: String) {
        if self.warned.insert(key.to_path_buf()) {
            (self.warn)(msg);
        }
    }

    /// Inspect `path` (shard 1 for split models) and record it.
    fn add(&mut self, path: &Path, source: LocalSource) {
        let key = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        if self.seen.contains(&key) {
            return;
        }
        let file = match GgufFile::open(path) {
            Ok(f) => f,
            Err(e) => {
                self.warn_once(&key, format!("skipping {}: {e}", path.display()));
                return;
            }
        };
        if let Some(t) = file.get("general.type")
            && t.as_str() != Some("model")
        {
            return;
        }
        self.seen.insert(key);
        let file_len = |p: &Path| std::fs::metadata(p).map(|m| m.len()).ok();
        let (shard_count, total_bytes, complete) = match GgufModel::split_paths(path) {
            Some(shards) => {
                let sizes: Vec<Option<u64>> = shards.iter().map(|p| file_len(p)).collect();
                let mut complete = sizes.iter().all(Option::is_some);
                if complete && let Err(e) = GgufModel::open(path) {
                    // All shard files exist, but they do not form one model.
                    complete = false;
                    self.warn_once(
                        path,
                        format!("split model {} is inconsistent: {e}", path.display()),
                    );
                }
                (shards.len(), sizes.iter().flatten().sum(), complete)
            }
            None => {
                // A plain name, but the header may say this is one shard of several.
                let declared = file.get("split.count").and_then(|v| v.as_u64());
                let complete = declared.is_none_or(|n| n <= 1);
                if !complete {
                    self.warn_once(
                        path,
                        format!(
                            "{} declares split.count {} but is not named <prefix>-NNNNN-of-MMMMM.gguf",
                            path.display(),
                            declared.unwrap_or(0)
                        ),
                    );
                }
                (1, file_len(path).unwrap_or(0), complete)
            }
        };
        self.out.push(LocalModel {
            path: path.to_path_buf(),
            source,
            architecture: file.architecture().unwrap_or("unknown").to_string(),
            name: file
                .get("general.name")
                .and_then(|v| v.as_str())
                .map(str::to_string),
            quant: file
                .get("general.file_type")
                .and_then(|v| v.as_u64())
                .and_then(|v| u32::try_from(v).ok())
                .map_or("unknown", ftype_name)
                .to_string(),
            total_bytes,
            shard_count,
            complete,
        });
    }

    fn scan_gguf_root(&mut self, root: &Path, source: impl Fn(&Path) -> LocalSource) {
        for entry in WalkDir::new(root)
            .follow_links(true)
            .sort_by_file_name()
            .into_iter()
            .flatten()
        {
            let path = entry.path();
            if !entry.file_type().is_file() {
                continue;
            }
            let is_gguf = path
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
            if !is_gguf {
                continue;
            }
            if let Some(shards) = GgufModel::split_paths(path)
                && shards[0] != path
            {
                // A later shard: listed through shard 1, unless that is gone.
                if !shards[0].exists() {
                    let first = shards[0].clone();
                    self.warn_once(
                        &first,
                        format!("split model is missing its first shard {}", first.display()),
                    );
                }
                continue;
            }
            let src = source(path);
            self.add(path, src);
        }
    }

    fn scan_ollama(&mut self, root: &Path) {
        let manifests = root.join("manifests");
        for entry in WalkDir::new(&manifests)
            .follow_links(true)
            .sort_by_file_name()
            .into_iter()
            .flatten()
        {
            if !entry.file_type().is_file() {
                continue;
            }
            let path = entry.path();
            let parts: Vec<String> = match path.strip_prefix(&manifests) {
                Ok(rel) => rel
                    .components()
                    .map(|c| c.as_os_str().to_string_lossy().into_owned())
                    .collect(),
                Err(_) => continue,
            };
            // Ollama keeps manifests at exactly <registry>/<namespace>/<model>/<tag>;
            // anything at another depth is not a manifest and is skipped silently.
            let [_registry, namespace, model, tag] = parts.as_slice() else {
                continue;
            };
            let manifest = read_bounded(path)
                .and_then(|b| serde_json::from_slice::<Manifest>(&b).map_err(|e| e.to_string()));
            let manifest = match manifest {
                Ok(m) => m,
                Err(e) => {
                    (self.warn)(format!("skipping manifest {}: {e}", path.display()));
                    continue;
                }
            };
            let Some(layer) = manifest
                .layers
                .iter()
                .find(|l| l.media_type == OLLAMA_MODEL_LAYER)
            else {
                (self.warn)(format!(
                    "skipping manifest {}: no model layer",
                    path.display()
                ));
                continue;
            };
            let Some(hex) = layer
                .digest
                .strip_prefix("sha256:")
                .filter(|h| !h.is_empty() && h.bytes().all(|b| b.is_ascii_hexdigit()))
            else {
                (self.warn)(format!(
                    "skipping manifest {}: bad digest {:?}",
                    path.display(),
                    layer.digest
                ));
                continue;
            };
            let blob = root.join("blobs").join(format!("sha256-{hex}"));
            if !blob.is_file() {
                (self.warn)(format!(
                    "skipping manifest {}: missing blob {}",
                    path.display(),
                    blob.display()
                ));
                continue;
            }
            let name = if namespace == "library" {
                format!("{model}:{tag}")
            } else {
                format!("{namespace}/{model}:{tag}")
            };
            self.add(&blob, LocalSource::Ollama { name });
        }
    }
}

const MAX_MANIFEST_BYTES: u64 = 1024 * 1024;

fn read_bounded(path: &Path) -> Result<Vec<u8>, String> {
    let len = std::fs::metadata(path).map_err(|e| e.to_string())?.len();
    if len > MAX_MANIFEST_BYTES {
        return Err(format!("manifest is too large ({len} bytes)"));
    }
    std::fs::read(path).map_err(|e| e.to_string())
}

fn hf_repo(path: &Path) -> LocalSource {
    let repo = path
        .components()
        .filter_map(|c| c.as_os_str().to_str())
        .find_map(|c| c.strip_prefix("models--"))
        .map(|r| r.replacen("--", "/", 1))
        .unwrap_or_default();
    LocalSource::HuggingFaceCache { repo }
}

/// List the GGUF models under `roots`. Problems with individual files are
/// reported through `warn` (each names the file) and never abort discovery.
pub fn discover(roots: &DiscoveryRoots, warn: &mut dyn FnMut(String)) -> Vec<LocalModel> {
    let mut ctx = Ctx {
        warn,
        seen: HashSet::new(),
        warned: HashSet::new(),
        out: Vec::new(),
    };
    ctx.scan_gguf_root(&roots.torsion_models, |_| LocalSource::Torsion);
    if let Some(root) = &roots.ollama {
        ctx.scan_ollama(root);
    }
    if let Some(root) = &roots.hf_hub {
        ctx.scan_gguf_root(root, hf_repo);
    }
    for root in &roots.lmstudio {
        ctx.scan_gguf_root(root, |_| LocalSource::LmStudio);
    }
    if let Some(root) = &roots.llama_cpp {
        ctx.scan_gguf_root(root, |_| LocalSource::LlamaCpp);
    }
    let mut out = ctx.out;
    out.sort_by(|a, b| (a.source.rank(), &a.path).cmp(&(b.source.rank(), &b.path)));
    out
}
