//! The user configuration file (`config.toml`).

use anyhow::{Context, Result, anyhow, bail};
use hyperburn_catalog::{FitFilter, known_quants, quant_rank};
use serde::{Deserialize, Serialize};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::time::Duration;

const GB: u64 = 1_000_000_000;
const MB: u64 = 1_000_000;
const DEFAULT_RAM_SAFETY_GB: f64 = 2.0;

/// Every key accepted by `config set` / `config get`.
pub const KEYS: &[&str] = &[
    "recommend.quant",
    "recommend.min_quant",
    "recommend.max_quant",
    "recommend.fit",
    "recommend.min_speed",
    "recommend.family",
    "recommend.license",
    "recommend.min_ctx",
    "paths.models_dir",
    "paths.ollama_dir",
    "paths.lmstudio_dirs",
    "paths.hf_hub_dir",
    "paths.llama_cpp_dir",
    "memory.ram_safety_gb",
    "serve.port",
    "serve.ctx",
    "serve.kv",
    "serve.idle_timeout",
    "serve.keep_ram",
    "serve.keep_ssd",
    "connect.accept_feature_loss",
    "connect.anthropic_upstream",
    "connect.codex_upstream",
];

/// `hyperburn serve`'s port, context, KV mode and idle unload timeout when neither a flag nor the config sets them.
pub const DEFAULT_SERVE_PORT: u16 = 8090;
pub const DEFAULT_SERVE_CTX: u64 = 32768;
pub const DEFAULT_SERVE_KV: &str = "auto";
pub const DEFAULT_SERVE_IDLE_SECS: u64 = 3600;

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(default)]
pub struct RecommendConfig {
    /// A quant name, or `any` for no quant filter.
    pub quant: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_quant: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_quant: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fit: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_speed: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub family: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub license: Option<String>,
    /// As typed: `32768`, `128K`, `1M`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_ctx: Option<String>,
}

impl Default for RecommendConfig {
    fn default() -> Self {
        RecommendConfig {
            quant: "q6_k".into(),
            min_quant: None,
            max_quant: None,
            fit: None,
            min_speed: None,
            family: None,
            license: None,
            min_ctx: None,
        }
    }
}

#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq)]
#[serde(default)]
pub struct PathsConfig {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub models_dir: Option<PathBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ollama_dir: Option<PathBuf>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub lmstudio_dirs: Vec<PathBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hf_hub_dir: Option<PathBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub llama_cpp_dir: Option<PathBuf>,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(default)]
pub struct MemoryConfig {
    /// RAM kept free of model data, in decimal gigabytes.
    pub ram_safety_gb: f64,
}

impl Default for MemoryConfig {
    fn default() -> Self {
        MemoryConfig {
            ram_safety_gb: DEFAULT_RAM_SAFETY_GB,
        }
    }
}

/// Defaults shared by `hyperburn serve`, `hyperburn service` and `hyperburn connect`, so they agree.
#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq)]
#[serde(default)]
pub struct ServeConfig {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub port: Option<u16>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ctx: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kv: Option<String>,
    /// Unload the loaded model after this long without requests, e.g. `15m`, `1h`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub idle_timeout: Option<String>,
    /// RAM for the conversations that are not in the engine, as [`KeepRam`] reads it: `auto`, `off`, `1.5GB`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub keep_ram: Option<String>,
    /// Disk budget for conversations kept on the SSD, as [`KeepSsd`] reads it: `off` (default) or a size such as
    /// `20GB`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub keep_ssd: Option<String>,
}

/// Parses a decimal or binary byte size (`1.5GB`, `512MiB`, bare number in GB).
fn parse_byte_size(value: &str) -> Option<u64> {
    let units = [("gib", 1 << 30), ("mib", 1 << 20), ("gb", GB), ("mb", MB)];
    let (number, unit) = units
        .iter()
        .find_map(|(name, bytes)| Some((value.strip_suffix(name)?, *bytes)))
        .unwrap_or((value, GB));
    let bytes = number.trim().parse::<f64>().map(|n| n * unit as f64);
    match bytes {
        Ok(n) if (0.0..1e18).contains(&n) => Some(n as u64),
        _ => None,
    }
}

/// RAM for kept conversations: a size in bytes, 0 for `off`, or `None` for `auto`, which leaves it to the planner.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KeepRam(pub Option<u64>);

impl FromStr for KeepRam {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        let value = s.trim().to_ascii_lowercase();
        match value.as_str() {
            "auto" => return Ok(Self(None)),
            "off" => return Ok(Self(Some(0))),
            _ => {}
        }
        parse_byte_size(&value).map(|n| Self(Some(n))).ok_or_else(|| {
            format!(
                "invalid size '{s}' for conversations (use auto, off, or a size such as 1.5GB or 512MiB)"
            )
        })
    }
}

/// Disk budget for kept conversations on the SSD: 0 for `off` (default) or a size in bytes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KeepSsd(pub u64);

impl FromStr for KeepSsd {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        let value = s.trim().to_ascii_lowercase();
        if value == "off" {
            return Ok(Self(0));
        }
        parse_byte_size(&value).map(Self).ok_or_else(|| {
            format!(
                "invalid size '{s}' for conversations on disk (use off, or a size such as 20GB or 512MiB)"
            )
        })
    }
}

/// `hyperburn connect` and the forwarding it sets up.
#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq)]
#[serde(default)]
pub struct ConnectConfig {
    /// Connect Claude Code without asking about the features it loses behind a gateway.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub accept_feature_loss: Option<bool>,
    /// Where `hyperburn serve` forwards Claude Code's own traffic [default: https://api.anthropic.com].
    #[serde(skip_serializing_if = "Option::is_none")]
    pub anthropic_upstream: Option<String>,
    /// Where `hyperburn serve` forwards Codex's own traffic [default: https://chatgpt.com/backend-api/codex,
    /// or https://api.openai.com/v1 when connected with `--api-key`].
    #[serde(skip_serializing_if = "Option::is_none")]
    pub codex_upstream: Option<String>,
}

#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq)]
#[serde(default)]
pub struct Config {
    pub recommend: RecommendConfig,
    pub paths: PathsConfig,
    pub memory: MemoryConfig,
    pub serve: ServeConfig,
    pub connect: ConnectConfig,
}

/// Parses an upstream base URL: `http://` or `https://`, a host, an optional port and path (a gateway may serve
/// Anthropic's API under one), and no query, fragment or user info. A trailing `/` is dropped.
pub fn parse_upstream(s: &str) -> Result<String> {
    let url = s.trim().trim_end_matches('/');
    let rest = url
        .strip_prefix("https://")
        .or_else(|| url.strip_prefix("http://"));
    let authority = rest.map(|r| r.split('/').next().unwrap_or(r));
    match (rest, authority) {
        (Some(rest), Some(authority))
            if !authority.is_empty()
                && !authority.contains('@')
                && !rest.contains(['?', '#'])
                && !rest.chars().any(char::is_whitespace) =>
        {
            Ok(url.to_string())
        }
        _ => bail!(
            "invalid upstream '{s}' (use http:// or https:// with a host, e.g. https://api.anthropic.com)"
        ),
    }
}

/// Fails unless `s` is `any` or a quant Hyperburn knows; the error lists the known names.
pub fn check_quant(s: &str) -> Result<()> {
    if s.trim().eq_ignore_ascii_case("any") || quant_rank(s).is_some() {
        return Ok(());
    }
    bail!(
        "unknown quant '{s}'; known quants: {} (or 'any')",
        known_quants().join(", ")
    )
}

/// Parses a positive duration with a unit suffix: `30s`, `15m`, `1h`, `2d`, `1w`.
pub fn parse_duration(s: &str) -> Result<Duration> {
    let err = || {
        anyhow!(
            "invalid duration '{s}'; use a positive number followed by s, m, h, d or w (e.g. 15m, 1h)"
        )
    };
    let trimmed = s.trim();
    let (digits, unit) = trimmed
        .len()
        .checked_sub(1)
        .and_then(|i| trimmed.split_at_checked(i))
        .ok_or_else(err)?;
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return Err(err());
    }
    let n: u64 = digits.parse().map_err(|_| err())?;
    if n == 0 {
        return Err(err());
    }
    let mult: u64 = match unit.to_ascii_lowercase().as_str() {
        "s" => 1,
        "m" => 60,
        "h" => 3600,
        "d" => 86_400,
        "w" => 7 * 86_400,
        _ => return Err(err()),
    };
    let secs = n.checked_mul(mult).ok_or_else(err)?;
    Ok(Duration::from_secs(secs))
}

/// Parses a context length: a plain integer, or a `K`/`M` suffix (`128K` is 131072).
pub fn parse_ctx(s: &str) -> Result<u64> {
    let t = s.trim().to_ascii_lowercase();
    let (digits, mult) = if let Some(d) = t.strip_suffix('k') {
        (d, 1u64 << 10)
    } else if let Some(d) = t.strip_suffix('m') {
        (d, 1u64 << 20)
    } else {
        (t.as_str(), 1)
    };
    digits
        .trim()
        .parse::<u64>()
        .ok()
        .and_then(|n| n.checked_mul(mult))
        .ok_or_else(|| anyhow!("invalid context length '{s}' (use a number, 128K or 1M)"))
}

pub fn parse_fit(s: &str) -> Result<FitFilter> {
    FitFilter::from_str(s).map_err(|e| anyhow!(e))
}

pub fn parse_speed(s: &str) -> Result<f64> {
    s.trim()
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite() && *v >= 0.0)
        .ok_or_else(|| anyhow!("invalid speed '{s}' (expected a non-negative number)"))
}

/// The dotted keys in `text` that [`KEYS`] does not list (misspellings, removed keys).
/// Text that is not valid TOML has none; loading reports that error.
pub fn unknown_keys(text: &str) -> Vec<String> {
    fn walk(prefix: &str, table: &toml::Table, out: &mut Vec<String>) {
        for (k, v) in table {
            let key = if prefix.is_empty() {
                k.clone()
            } else {
                format!("{prefix}.{k}")
            };
            match v {
                toml::Value::Table(t) if !KEYS.contains(&key.as_str()) => walk(&key, t, out),
                _ if KEYS.contains(&key.as_str()) => {}
                _ => out.push(key),
            }
        }
    }
    let mut out = Vec::new();
    if let Ok(table) = text.parse::<toml::Table>() {
        walk("", &table, &mut out);
    }
    out
}

/// `p` made absolute against the current directory, without touching the file system.
fn absolute(p: &str) -> Result<PathBuf> {
    std::path::absolute(p).with_context(|| format!("making '{p}' absolute"))
}

impl Config {
    /// A missing file gives the defaults.
    pub fn load(path: &Path) -> Result<Config> {
        match std::fs::read_to_string(path) {
            Ok(text) => {
                toml::from_str(&text).with_context(|| format!("reading {}", path.display()))
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Config::default()),
            Err(e) => Err(e).with_context(|| format!("reading {}", path.display())),
        }
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("creating {}", parent.display()))?;
        }
        let text = toml::to_string_pretty(self)?;
        // Write beside the file, then rename over it, so a crash never leaves a half-written config.
        let mut tmp_name = path.file_name().unwrap_or_default().to_os_string();
        tmp_name.push(format!(".{}.tmp", std::process::id()));
        let tmp = path.with_file_name(tmp_name);
        let result = (|| -> Result<()> {
            let mut f = std::fs::File::create(&tmp)
                .with_context(|| format!("creating {}", tmp.display()))?;
            f.write_all(text.as_bytes())
                .with_context(|| format!("writing {}", tmp.display()))?;
            // Flush to disk before the rename, so a power loss cannot leave an empty config.
            f.sync_all()
                .with_context(|| format!("syncing {}", tmp.display()))?;
            drop(f);
            std::fs::rename(&tmp, path).with_context(|| format!("replacing {}", path.display()))
        })();
        if result.is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
        result
    }

    /// Sets `key`; the value `none` clears it (`recommend.quant` is cleared to `any`).
    pub fn set(&mut self, key: &str, value: &str) -> Result<()> {
        let value = value.trim();
        let none = value.eq_ignore_ascii_case("none");
        let opt = |v: &str| (!none).then(|| v.to_string());
        let opt_path = |v: &str| -> Result<Option<PathBuf>> {
            if none {
                Ok(None)
            } else {
                absolute(v).map(Some)
            }
        };
        match key {
            "recommend.quant" => {
                if none {
                    self.recommend.quant = "any".into();
                } else {
                    check_quant(value)?;
                    self.recommend.quant = value.into();
                }
            }
            "recommend.min_quant" | "recommend.max_quant" => {
                if !none {
                    check_quant(value)?;
                }
                if key == "recommend.min_quant" {
                    self.recommend.min_quant = opt(value);
                } else {
                    self.recommend.max_quant = opt(value);
                }
            }
            "recommend.fit" => {
                if !none {
                    parse_fit(value)?;
                }
                self.recommend.fit = opt(value);
            }
            "recommend.min_speed" => {
                self.recommend.min_speed = if none {
                    None
                } else {
                    Some(parse_speed(value)?)
                };
            }
            "recommend.family" => self.recommend.family = opt(value),
            "recommend.license" => self.recommend.license = opt(value),
            "recommend.min_ctx" => {
                if !none {
                    parse_ctx(value)?;
                }
                self.recommend.min_ctx = opt(value);
            }
            "paths.models_dir" => self.paths.models_dir = opt_path(value)?,
            "paths.ollama_dir" => self.paths.ollama_dir = opt_path(value)?,
            "paths.hf_hub_dir" => self.paths.hf_hub_dir = opt_path(value)?,
            "paths.llama_cpp_dir" => self.paths.llama_cpp_dir = opt_path(value)?,
            "paths.lmstudio_dirs" => {
                self.paths.lmstudio_dirs = if none {
                    Vec::new()
                } else {
                    value
                        .split(',')
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(absolute)
                        .collect::<Result<_>>()?
                };
            }
            "memory.ram_safety_gb" => {
                self.memory.ram_safety_gb = if none {
                    DEFAULT_RAM_SAFETY_GB
                } else {
                    parse_speed(value)
                        .map_err(|_| anyhow!("invalid size '{value}' (expected GB, e.g. 2.0)"))?
                };
            }
            "serve.port" => {
                self.serve.port = if none {
                    None
                } else {
                    let port: u16 = value
                        .parse()
                        .map_err(|_| anyhow!("invalid port '{value}'"))?;
                    if port == 0 {
                        bail!("invalid port '0' (use 1-65535)");
                    }
                    Some(port)
                };
            }
            "serve.ctx" => {
                self.serve.ctx = if none {
                    None
                } else {
                    match parse_ctx(value)? {
                        0 => bail!("invalid context length '0'"),
                        n => Some(n),
                    }
                };
            }
            "serve.kv" => {
                if !none {
                    value
                        .parse::<hyperburn_server::KvMode>()
                        .map_err(|e| anyhow!(e))?;
                }
                self.serve.kv = opt(value);
            }
            "serve.idle_timeout" => {
                if none {
                    self.serve.idle_timeout = None;
                } else {
                    parse_duration(value)?;
                    self.serve.idle_timeout = Some(value.trim().to_ascii_lowercase());
                }
            }
            "serve.keep_ram" => {
                if !none {
                    value.parse::<KeepRam>().map_err(|e| anyhow!(e))?;
                }
                self.serve.keep_ram = opt(value);
            }
            "serve.keep_ssd" => {
                if !none {
                    value.parse::<KeepSsd>().map_err(|e| anyhow!(e))?;
                }
                self.serve.keep_ssd = opt(value);
            }
            "connect.accept_feature_loss" => {
                self.connect.accept_feature_loss = match value.to_ascii_lowercase().as_str() {
                    _ if none => None,
                    "true" => Some(true),
                    "false" => Some(false),
                    _ => bail!("invalid value '{value}' (use true or false)"),
                };
            }
            "connect.anthropic_upstream" => {
                self.connect.anthropic_upstream = if none {
                    None
                } else {
                    Some(parse_upstream(value)?)
                };
            }
            "connect.codex_upstream" => {
                self.connect.codex_upstream = if none {
                    None
                } else {
                    Some(parse_upstream(value)?)
                };
            }
            _ => bail!("unknown key '{key}'"),
        }
        Ok(())
    }

    /// The current value of `key`, `None` when unset or unknown (see [`KEYS`]).
    pub fn get(&self, key: &str) -> Option<String> {
        let path = |p: &Option<PathBuf>| p.as_ref().map(|p| p.display().to_string());
        match key {
            "recommend.quant" => Some(self.recommend.quant.clone()),
            "recommend.min_quant" => self.recommend.min_quant.clone(),
            "recommend.max_quant" => self.recommend.max_quant.clone(),
            "recommend.fit" => self.recommend.fit.clone(),
            "recommend.min_speed" => self.recommend.min_speed.map(|v| v.to_string()),
            "recommend.family" => self.recommend.family.clone(),
            "recommend.license" => self.recommend.license.clone(),
            "recommend.min_ctx" => self.recommend.min_ctx.clone(),
            "paths.models_dir" => path(&self.paths.models_dir),
            "paths.ollama_dir" => path(&self.paths.ollama_dir),
            "paths.hf_hub_dir" => path(&self.paths.hf_hub_dir),
            "paths.llama_cpp_dir" => path(&self.paths.llama_cpp_dir),
            "paths.lmstudio_dirs" => (!self.paths.lmstudio_dirs.is_empty()).then(|| {
                self.paths
                    .lmstudio_dirs
                    .iter()
                    .map(|p| p.display().to_string())
                    .collect::<Vec<_>>()
                    .join(",")
            }),
            "memory.ram_safety_gb" => Some(self.memory.ram_safety_gb.to_string()),
            "serve.port" => self.serve.port.map(|v| v.to_string()),
            "serve.ctx" => self.serve.ctx.map(|v| v.to_string()),
            "serve.kv" => self.serve.kv.clone(),
            "serve.idle_timeout" => self.serve.idle_timeout.clone(),
            "serve.keep_ram" => self.serve.keep_ram.clone(),
            "serve.keep_ssd" => self.serve.keep_ssd.clone(),
            "connect.accept_feature_loss" => {
                self.connect.accept_feature_loss.map(|v| v.to_string())
            }
            "connect.anthropic_upstream" => self.connect.anthropic_upstream.clone(),
            "connect.codex_upstream" => self.connect.codex_upstream.clone(),
            _ => None,
        }
    }

    pub fn serve_port(&self) -> u16 {
        self.serve.port.unwrap_or(DEFAULT_SERVE_PORT)
    }

    pub fn serve_ctx(&self) -> u64 {
        self.serve.ctx.unwrap_or(DEFAULT_SERVE_CTX)
    }

    pub fn serve_kv(&self) -> &str {
        self.serve.kv.as_deref().unwrap_or(DEFAULT_SERVE_KV)
    }

    pub fn serve_idle_timeout(&self) -> Result<Duration> {
        match &self.serve.idle_timeout {
            Some(raw) => parse_duration(raw),
            None => Ok(Duration::from_secs(DEFAULT_SERVE_IDLE_SECS)),
        }
    }

    pub fn serve_keep_ram(&self) -> Result<KeepRam> {
        let Some(raw) = &self.serve.keep_ram else {
            return Ok(KeepRam::default());
        };
        raw.parse()
            .map_err(|e| anyhow!("config `serve.keep_ram`: {e}"))
    }

    pub fn serve_keep_ssd(&self) -> Result<KeepSsd> {
        let Some(raw) = &self.serve.keep_ssd else {
            return Ok(KeepSsd::default());
        };
        raw.parse()
            .map_err(|e| anyhow!("config `serve.keep_ssd`: {e}"))
    }

    /// The RAM safety margin in bytes (decimal GB).
    pub fn ram_safety_bytes(&self) -> u64 {
        (self.memory.ram_safety_gb * 1e9) as u64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults() {
        let c = Config::default();
        assert_eq!(c.get("recommend.quant").as_deref(), Some("q6_k"));
        assert_eq!(c.get("memory.ram_safety_gb").as_deref(), Some("2"));
        assert_eq!(c.ram_safety_bytes(), 2_000_000_000);
    }

    #[test]
    fn ctx_suffixes() {
        assert_eq!(parse_ctx("128K").unwrap(), 131_072);
        assert_eq!(parse_ctx("1m").unwrap(), 1_048_576);
        assert_eq!(parse_ctx("4096").unwrap(), 4096);
        assert!(parse_ctx("x").is_err());
        assert!(parse_ctx("").is_err());
    }

    #[test]
    fn none_clears_and_round_trips_through_toml() {
        let mut c = Config::default();
        c.set("recommend.family", "qwen4").unwrap();
        c.set("paths.lmstudio_dirs", "a, b").unwrap();
        let text = toml::to_string_pretty(&c).unwrap();
        let back: Config = toml::from_str(&text).unwrap();
        assert_eq!(back, c);
        c.set("recommend.family", "none").unwrap();
        assert_eq!(c.get("recommend.family"), None);
    }

    #[test]
    fn unknown_keys_are_dotted_and_known_ones_pass() {
        let text = "[recommend]\nquantt = \"x\"\nfit = \"any\"\n[paths]\nlmstudio_dirs = [\"a\"]\n\
                    [extra]\nk = 1\n[extra.deep]\nz = 2\nroot = true\n";
        assert_eq!(
            unknown_keys(text),
            [
                "extra.deep.root",
                "extra.deep.z",
                "extra.k",
                "recommend.quantt"
            ]
        );
        assert!(unknown_keys("not = = toml [").is_empty());
        assert!(unknown_keys(&toml::to_string_pretty(&Config::default()).unwrap()).is_empty());
    }

    #[test]
    fn serve_keys_default_set_and_validate() {
        let mut c = Config::default();
        assert_eq!(
            (c.serve_port(), c.serve_ctx(), c.serve_kv()),
            (8090, 32768, "auto")
        );
        c.set("serve.port", "8123").unwrap();
        c.set("serve.ctx", "80K").unwrap();
        c.set("serve.kv", "kv8").unwrap();
        c.set("serve.idle_timeout", "15M").unwrap();
        assert_eq!(
            (c.serve_port(), c.serve_ctx(), c.serve_kv()),
            (8123, 81920, "kv8")
        );
        assert_eq!(c.get("serve.ctx").as_deref(), Some("81920"));
        assert_eq!(c.get("serve.idle_timeout").as_deref(), Some("15m"));
        assert_eq!(c.serve_idle_timeout().unwrap(), Duration::from_secs(900));
        assert!(c.set("serve.kv", "kv3").is_err());
        assert!(c.set("serve.port", "99999").is_err());
        assert!(c.set("serve.port", "0").is_err());
        assert!(c.set("serve.ctx", "0").is_err());
        for bad in ["0s", "0m", "10", "m", "-5m", "1y", ""] {
            assert!(c.set("serve.idle_timeout", bad).is_err(), "{bad}");
        }
        c.set("serve.kv", "none").unwrap();
        c.set("serve.idle_timeout", "none").unwrap();
        assert_eq!(c.serve_kv(), "auto");
        assert_eq!(c.serve_idle_timeout().unwrap(), Duration::from_secs(3600));
    }

    #[test]
    fn keep_ram_is_auto_off_or_a_size() {
        let mut c = Config::default();
        assert_eq!(c.serve_keep_ram().unwrap(), KeepRam(None));
        for (value, bytes) in [
            ("auto", None),
            ("off", Some(0)),
            ("0", Some(0)),
            ("1", Some(1_000_000_000)),
            ("1.5", Some(1_500_000_000)),
            ("1.5GB", Some(1_500_000_000)),
            ("1GiB", Some(1 << 30)),
            ("512 MiB", Some(512 << 20)),
            ("800mb", Some(800_000_000)),
        ] {
            c.set("serve.keep_ram", value).unwrap();
            assert_eq!(c.serve_keep_ram().unwrap(), KeepRam(bytes), "{value}");
            assert_eq!(c.get("serve.keep_ram").as_deref(), Some(value));
        }
        let text = toml::to_string_pretty(&c).unwrap();
        assert!(unknown_keys(&text).is_empty(), "{text}");
        for bad in ["", "much", "-1", "1TB", "GB", "inf", "NaN", "1e300"] {
            assert!(c.set("serve.keep_ram", bad).is_err(), "{bad}");
        }
        c.set("serve.keep_ram", "none").unwrap();
        assert_eq!(c.get("serve.keep_ram"), None);
        // A hand-written config is checked when it is used.
        c.serve.keep_ram = Some("much".into());
        let e = c.serve_keep_ram().unwrap_err().to_string();
        assert!(e.contains("serve.keep_ram") && e.contains("much"), "{e}");
    }

    #[test]
    fn keep_ssd_is_off_or_a_size() {
        let mut c = Config::default();
        assert_eq!(c.serve_keep_ssd().unwrap(), KeepSsd(0));
        for (value, bytes) in [
            ("off", 0),
            ("0", 0),
            ("20GB", 20_000_000_000),
            ("20GiB", 20 << 30),
            ("512MiB", 512 << 20),
            ("500mb", 500_000_000),
            ("10", 10_000_000_000),
        ] {
            c.set("serve.keep_ssd", value).unwrap();
            assert_eq!(c.serve_keep_ssd().unwrap(), KeepSsd(bytes), "{value}");
            assert_eq!(c.get("serve.keep_ssd").as_deref(), Some(value));
        }
        let text = toml::to_string_pretty(&c).unwrap();
        assert!(unknown_keys(&text).is_empty(), "{text}");
        for bad in ["", "auto", "much", "-1", "1TB", "GB", "inf", "NaN"] {
            assert!(c.set("serve.keep_ssd", bad).is_err(), "{bad}");
        }
        c.set("serve.keep_ssd", "none").unwrap();
        assert_eq!(c.get("serve.keep_ssd"), None);
        assert_eq!(c.serve_keep_ssd().unwrap(), KeepSsd(0));
        c.serve.keep_ssd = Some("auto".into());
        let e = c.serve_keep_ssd().unwrap_err().to_string();
        assert!(e.contains("serve.keep_ssd") && e.contains("auto"), "{e}");
    }

    #[test]
    fn connect_keys_set_get_and_validate() {
        let mut c = Config::default();
        assert_eq!(c.get("connect.accept_feature_loss"), None);
        assert_eq!(c.get("connect.anthropic_upstream"), None);
        assert_eq!(c.get("connect.codex_upstream"), None);
        c.set(
            "connect.codex_upstream",
            "https://chatgpt.com/backend-api/codex/",
        )
        .unwrap();
        assert_eq!(
            c.get("connect.codex_upstream").as_deref(),
            Some("https://chatgpt.com/backend-api/codex")
        );
        assert!(c.set("connect.codex_upstream", "ftp://bad").is_err());
        c.set("connect.codex_upstream", "none").unwrap();
        assert_eq!(c.get("connect.codex_upstream"), None);
        c.set("connect.accept_feature_loss", "true").unwrap();
        assert_eq!(c.connect.accept_feature_loss, Some(true));
        assert_eq!(
            c.get("connect.accept_feature_loss").as_deref(),
            Some("true")
        );
        c.set(
            "connect.anthropic_upstream",
            "https://llm.corp.example:8443/",
        )
        .unwrap();
        assert_eq!(
            c.get("connect.anthropic_upstream").as_deref(),
            Some("https://llm.corp.example:8443")
        );
        // Gateways often serve Anthropic's API under a path.
        c.set(
            "connect.anthropic_upstream",
            "https://gw.corp/v1/acct/gw/anthropic/",
        )
        .unwrap();
        assert_eq!(
            c.get("connect.anthropic_upstream").as_deref(),
            Some("https://gw.corp/v1/acct/gw/anthropic")
        );
        c.set("connect.anthropic_upstream", "http://localhost:9000")
            .unwrap();
        for bad in ["yes", "1", ""] {
            assert!(c.set("connect.accept_feature_loss", bad).is_err(), "{bad}");
        }
        for bad in [
            "llm.corp.example",
            "ftp://x",
            "https://",
            "https:///anthropic",
            "https://x?a=b",
            "https://u:p@x",
            "https://x#f",
        ] {
            assert!(c.set("connect.anthropic_upstream", bad).is_err(), "{bad}");
        }
        assert_eq!(
            c.get("connect.anthropic_upstream").as_deref(),
            Some("http://localhost:9000")
        );
        let text = toml::to_string_pretty(&c).unwrap();
        assert!(unknown_keys(&text).is_empty(), "{text}");
        assert_eq!(toml::from_str::<Config>(&text).unwrap(), c);
        c.set("connect.anthropic_upstream", "none").unwrap();
        c.set("connect.accept_feature_loss", "none").unwrap();
        assert_eq!(c.connect, ConnectConfig::default());
    }

    #[test]
    fn unknown_key_and_quant_fail() {
        let mut c = Config::default();
        let e = c.set("nope", "1").unwrap_err().to_string();
        assert_eq!(e, "unknown key 'nope'");
        assert!(c.set("recommend.quant", "zzz").is_err());
        assert!(c.set("recommend.quant", "any").is_ok());
    }
}
