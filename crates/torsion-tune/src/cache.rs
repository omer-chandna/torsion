//! The tuning cache: one JSON file per [`Key`], named by its hash.
//!
//! A result is found again only under the same key: the model, the engine and the parts of the machine that
//! decide which settings are fastest. No result can make the output wrong, because no setting changes a bit of
//! it; one from other conditions is only out of date, and `torsion tune --force` measures again. That is the
//! risk with what the key leaves out:
//! - the context length and the free VRAM and RAM, which differ at every start: a key with them would hardly
//!   ever be found again;
//! - the drive the model is on, whose speed decides whether reading ahead helps.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{ErrorKind, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use torsion_gguf::GgufModel;
use torsion_hw::HardwareProfile;
use torsion_plan::ModelLayout;
use torsion_sys::engine::{EngineDesc, Tunable};

use crate::sweep::{has_settings, is_swept};

/// What a tuning result belongs to.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Key {
    /// [`ModelId::fingerprint`].
    pub model: String,
    /// Name and backend, `qwen4exp/cuda`.
    pub engine: String,
    /// The engine's tunables with their ranges and defaults: an engine whose defaults have changed must be
    /// measured again, also between two builds of one version.
    pub tunables: String,
    pub gpu: String,
    pub driver: String,
    /// Brand and physical cores: experts are computed on it.
    pub cpu: String,
    /// Physical RAM, which decides how many experts are read from the files.
    pub ram_gib: u64,
    pub torsion: String,
}

impl Key {
    pub fn new(model: &ModelId, engine: &EngineDesc, hw: &HardwareProfile) -> Self {
        let tunables: Vec<String> = engine
            .tunables()
            .iter()
            .map(|t| format!("{}={} [{}, {}]", t.name, t.default, t.min, t.max))
            .collect();
        let gpu = hw.gpus.first();
        Self {
            model: model.fingerprint.clone(),
            engine: format!("{}/{}", engine.name(), engine.backend()),
            tunables: tunables.join(", "),
            gpu: gpu.map_or("none".into(), |g| {
                format!("{}, {} MiB", g.name, g.vram_total_bytes >> 20)
            }),
            driver: gpu.map_or("none".into(), |g| g.driver_version.clone()),
            cpu: format!("{}, {} cores", hw.cpu.brand.trim(), hw.cpu.physical_cores),
            // Rounded: what the system reports varies by a few MB.
            ram_gib: (hw.ram.total_bytes as f64 / (1u64 << 30) as f64).round() as u64,
            torsion: env!("CARGO_PKG_VERSION").into(),
        }
    }

    /// The file of this key's result in `dir`.
    pub fn path(&self, dir: &Path) -> PathBuf {
        let json = serde_json::to_vec(self).expect("a key of strings and numbers");
        dir.join(format!("{}.json", hex(&Sha256::digest(json))))
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// What a tuning result says about a model without naming it or where it is.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelId {
    pub fingerprint: String,
    /// Layers with routed experts and experts per layer; `None` for a model without any.
    pub experts: Option<(usize, usize)>,
}

const SAMPLES: u64 = 64;
const SAMPLE_BYTES: u64 = 4096;

impl ModelId {
    /// Reads the headers and 64 blocks of each file, never all of it: the sizes and types of the tensors tell
    /// models and quantizations apart, the blocks two sets of weights of the same shape.
    pub fn read(gguf: &Path) -> Result<Self, String> {
        let show = |e: &dyn std::fmt::Display| format!("{}: {e}", gguf.display());
        let model = GgufModel::open(gguf).map_err(|e| show(&e))?;
        let layout = ModelLayout::from_gguf(&model).map_err(|e| show(&e))?;
        let mut h = Sha256::new();
        for t in &model.tensors {
            h.update(format!(
                "{} {:?} {} {} {}\n",
                t.info.name,
                t.info.dims,
                t.info.ggml_type.id(),
                t.shard,
                t.file_offset
            ));
        }
        for (path, len) in model.shards.iter().zip(&model.shard_sizes) {
            h.update(len.to_le_bytes());
            sample(path, *len, &mut h).map_err(|e| show(&e))?;
        }
        Ok(Self {
            fingerprint: hex(&h.finalize()),
            experts: layout.map(|l| (l.n_moe_layers as usize, l.n_experts as usize)),
        })
    }
}

/// Hashes blocks spread evenly over a file, the first and the last included.
fn sample(path: &Path, len: u64, h: &mut Sha256) -> std::io::Result<()> {
    let mut f = File::open(path)?;
    let mut block = Vec::new();
    for i in 0..SAMPLES {
        let last = len.saturating_sub(SAMPLE_BYTES);
        let at = (u128::from(last) * u128::from(i) / u128::from(SAMPLES - 1)) as u64;
        f.seek(SeekFrom::Start(at))?;
        block.clear();
        f.by_ref().take(SAMPLE_BYTES).read_to_end(&mut block)?;
        h.update(&block);
    }
    Ok(())
}

/// A tuning result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Tuned {
    pub key: Key,
    /// The settings that differ from the engine's defaults.
    pub tunables: BTreeMap<String, i32>,
    /// By layer and expert: how many passes of the calibration used it.
    pub expert_uses: Vec<Vec<u64>>,
    /// Measured with these settings on the calibration prompts.
    pub decode_tok_s: f64,
    /// Seconds since 1970.
    pub created: u64,
}

impl Tuned {
    /// Why this cannot be a result of this version for the engine and model it is used with.
    fn check(&self, tunables: &[Tunable], experts: Option<(usize, usize)>) -> Result<(), String> {
        for (name, value) in &self.tunables {
            // Not merely one the engine has: some of those are for tests or say how much memory to take.
            let t = tunables
                .iter()
                .find(|t| t.name == *name && is_swept(name))
                .ok_or_else(|| format!("`{name}` is not a setting that is tuned"))?;
            if !(t.min..=t.max).contains(value) {
                return Err(format!("{name} = {value} is outside {}..{}", t.min, t.max));
            }
        }
        let (layers, per_layer) = experts.unwrap_or((0, 0));
        if self.expert_uses.len() != layers || self.expert_uses.iter().any(|l| l.len() != per_layer)
        {
            return Err(format!(
                "its expert uses are not those of {layers} layers of {per_layer} experts"
            ));
        }
        if !(self.decode_tok_s.is_finite() && self.decode_tok_s > 0.0) {
            return Err(format!("{} tok/s is not a speed", self.decode_tok_s));
        }
        Ok(())
    }

    /// The uses by `layer * experts + expert`, as the planner takes them.
    pub fn flat_uses(&self) -> Vec<u64> {
        self.expert_uses.concat()
    }

    /// `name value, ...`, or that they are the defaults.
    pub fn settings(&self) -> String {
        if self.tunables.is_empty() {
            return "the defaults".into();
        }
        let s: Vec<String> = self
            .tunables
            .iter()
            .map(|(k, v)| format!("{k} {v}"))
            .collect();
        s.join(", ")
    }
}

/// The result stored for `key` in `dir`, or `None` if there is none. An error says why the file there is
/// not used.
pub fn load(
    dir: &Path,
    key: &Key,
    tunables: &[Tunable],
    experts: Option<(usize, usize)>,
) -> Result<Option<Tuned>, String> {
    let path = key.path(dir);
    let ignored = |why: String| format!("ignoring the tuning result {}: {why}", path.display());
    let bytes = match std::fs::read(&path) {
        Ok(b) => b,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(ignored(e.to_string())),
    };
    let t: Tuned =
        serde_json::from_slice(&bytes).map_err(|e| ignored(format!("it is damaged ({e})")))?;
    if t.key != *key {
        return Err(ignored("it belongs to something else".into()));
    }
    t.check(tunables, experts).map_err(ignored)?;
    Ok(Some(t))
}

/// The result stored in `dir` for the model at `gguf` on this engine and machine, as [`load`]. Asks for the
/// hardware and reads the model only if there may be one.
pub fn find(
    dir: &Path,
    gguf: &Path,
    engine: &EngineDesc,
    hw: &dyn Fn() -> HardwareProfile,
) -> Result<Option<Tuned>, String> {
    let tunables = engine.tunables();
    if !has_settings(&tunables) || !dir.is_dir() {
        return Ok(None);
    }
    let id = ModelId::read(gguf)?;
    load(dir, &Key::new(&id, engine, &hw()), &tunables, id.experts)
}

/// Stores a result in place of an earlier one: a temporary file, then a rename.
pub fn save(dir: &Path, t: &Tuned) -> std::io::Result<PathBuf> {
    let path = t.key.path(dir);
    let mut json = serde_json::to_vec(t).map_err(std::io::Error::other)?;
    json.push(b'\n');
    torsion_hw::write_atomic(&path, &json)?;
    Ok(path)
}

/// For [`Tuned::created`].
pub fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}
