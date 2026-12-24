//! The user configuration file (`config.toml`).

use anyhow::{Context, Result, anyhow, bail};
use serde::{Deserialize, Serialize};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use torsion_catalog::{FitFilter, known_quants, quant_rank};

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
    "connect.accept_feature_loss",
    "connect.anthropic_upstream",
    "connect.codex_upstream",
];

/// `torsion serve`'s port, context and KV mode when neither a flag nor the config sets them.
pub const DEFAULT_SERVE_PORT: u16 = 8090;
pub const DEFAULT_SERVE_CTX: u64 = 32768;
pub const DEFAULT_SERVE_KV: &str = "fp16";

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

/// Defaults shared by `torsion serve` and `torsion connect`, so the two agree.
#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq)]
#[serde(default)]
pub struct ServeConfig {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub port: Option<u16>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ctx: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kv: Option<String>,
}

/// `torsion connect` and the forwarding it sets up.
#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq)]
#[serde(default)]
pub struct ConnectConfig {
    /// Connect Claude Code without asking about the features it loses behind a gateway.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub accept_feature_loss: Option<bool>,
    /// Where `torsion serve` forwards Claude Code's own traffic [default: https://api.anthropic.com].
    #[serde(skip_serializing_if = "Option::is_none")]
    pub anthropic_upstream: Option<String>,
    /// Where `torsion serve` forwards Codex's own traffic [default: https://chatgpt.com/backend-api/codex,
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

/// Fails unless `s` is `any` or a quant Torsion knows; the error lists the known names.
pub fn check_quant(s: &str) -> Result<()> {
    if s.trim().eq_ignore_ascii_case("any") || quant_rank(s).is_some() {
        return Ok(());
    }
    bail!(
        "unknown quant '{s}'; known quants: {} (or 'any')",
        known_quants().join(", ")
    )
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
                        .parse::<torsion_server::KvMode>()
                        .map_err(|e| anyhow!(e))?;
                }
                self.serve.kv = opt(value);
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
            (8090, 32768, "fp16")
        );
        c.set("serve.port", "8123").unwrap();
        c.set("serve.ctx", "80K").unwrap();
        c.set("serve.kv", "kv8").unwrap();
        assert_eq!(
            (c.serve_port(), c.serve_ctx(), c.serve_kv()),
            (8123, 81920, "kv8")
        );
        assert_eq!(c.get("serve.ctx").as_deref(), Some("81920"));
        assert!(c.set("serve.kv", "kv3").is_err());
        assert!(c.set("serve.port", "99999").is_err());
        assert!(c.set("serve.port", "0").is_err());
        assert!(c.set("serve.ctx", "0").is_err());
        c.set("serve.kv", "none").unwrap();
        assert_eq!(c.serve_kv(), "fp16");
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
