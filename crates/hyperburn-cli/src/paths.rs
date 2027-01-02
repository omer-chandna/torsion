//! Where Hyperburn keeps its configuration, caches and downloaded models.
//!
//! With `HYPERBURN_HOME` (or legacy `TORSION_HOME`) set, everything lives under it. Otherwise on
//! Windows the small config file is in the roaming `%APPDATA%\hyperburn` while the large data
//! (models, `hw.json`) is in `%LOCALAPPDATA%\hyperburn`, because roaming profiles sync and models
//! must not; elsewhere everything is in `~/.hyperburn`. When a Hyperburn directory does not exist
//! yet and the corresponding legacy `torsion` directory already exists, Hyperburn falls back to
//! reading from the legacy directory automatically.

use std::path::{Path, PathBuf};

/// The data and config locations, resolved from explicit inputs.
#[derive(Debug, PartialEq, Eq)]
struct Layout {
    config: PathBuf,
    hw_cache: PathBuf,
    models: PathBuf,
    connect: PathBuf,
    profiles: PathBuf,
    usage: PathBuf,
    tune: PathBuf,
    logs: PathBuf,
    service: PathBuf,
    conversations: PathBuf,
}

struct Inputs {
    hyperburn_home: Option<PathBuf>,
    legacy_home: Option<PathBuf>,
    windows: bool,
    config_dir: Option<PathBuf>,
    data_local_dir: Option<PathBuf>,
    home_dir: Option<PathBuf>,
}

fn under(base: &Path) -> Layout {
    Layout {
        config: base.join("config.toml"),
        hw_cache: base.join("hw.json"),
        models: base.join("models"),
        connect: base.join("connect"),
        profiles: base.join("profiles"),
        usage: base.join("usage.jsonl"),
        tune: base.join("tune"),
        logs: base.join("logs"),
        service: base.join("service"),
        conversations: base.join("conversations"),
    }
}

/// Picks `primary` unless it does not exist yet and `legacy` does.
fn prefer_or_legacy(primary: PathBuf, legacy: PathBuf, exists: &dyn Fn(&Path) -> bool) -> PathBuf {
    if !exists(&primary) && exists(&legacy) {
        legacy
    } else {
        primary
    }
}

fn layout_with(i: Inputs, exists: &dyn Fn(&Path) -> bool) -> Layout {
    if let Some(h) = i.hyperburn_home.or(i.legacy_home) {
        return under(&h);
    }
    if i.windows
        && let (Some(config), Some(local)) = (&i.config_dir, &i.data_local_dir)
    {
        let data_root = prefer_or_legacy(local.join("hyperburn"), local.join("torsion"), exists);
        let config_root =
            prefer_or_legacy(config.join("hyperburn"), config.join("torsion"), exists);
        let data = under(&data_root);
        return Layout {
            config: config_root.join("config.toml"),
            ..data
        };
    }
    let home = i.home_dir.unwrap_or_else(|| PathBuf::from("."));
    let root = prefer_or_legacy(home.join(".hyperburn"), home.join(".torsion"), exists);
    under(&root)
}

fn env_dir(name: &str) -> Option<PathBuf> {
    std::env::var_os(name)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

fn current() -> Layout {
    layout_with(
        Inputs {
            hyperburn_home: env_dir("HYPERBURN_HOME"),
            legacy_home: env_dir("TORSION_HOME"),
            windows: cfg!(windows),
            config_dir: dirs::config_dir(),
            data_local_dir: dirs::data_local_dir(),
            home_dir: dirs::home_dir(),
        },
        &Path::exists,
    )
}

/// The legacy `~/.torsion/models` (or `%LOCALAPPDATA%\torsion\models`) folder when distinct from
/// the active models directory, so previously downloaded models remain discoverable after a
/// Hyperburn directory is created.
pub fn legacy_models_dir() -> Option<PathBuf> {
    if env_dir("HYPERBURN_HOME").is_some() || env_dir("TORSION_HOME").is_some() {
        return None;
    }
    let legacy = if cfg!(windows) {
        dirs::data_local_dir().map(|d| d.join("torsion").join("models"))
    } else {
        dirs::home_dir().map(|h| h.join(".torsion").join("models"))
    }?;
    (legacy != default_models_dir()).then_some(legacy)
}

pub fn config_path() -> PathBuf {
    current().config
}

pub fn hw_cache_path() -> PathBuf {
    current().hw_cache
}

pub fn default_models_dir() -> PathBuf {
    current().models
}

/// Where `hyperburn connect` keeps its backups: on the data side, never in a roaming profile.
pub fn connect_dir() -> PathBuf {
    current().connect
}

/// Where isolated agent worker profiles (e.g. T3 Code and Orca OpenCode/Claude profiles) live:
/// on the data side, separate from `connect/` backup manifests.
pub fn profiles_dir() -> PathBuf {
    current().profiles
}

/// Where `hyperburn tune` keeps its results.
pub fn tune_dir() -> PathBuf {
    current().tune
}

/// Where `hyperburn serve` appends per-request token counts: on the data side, beside `connect/`.
pub fn usage_path() -> PathBuf {
    current().usage
}

/// Where `hyperburn service` stores its metadata and PID file: on the data side, never roaming.
pub fn service_dir() -> PathBuf {
    current().service
}

/// Where `hyperburn service` writes server logs: on the data side, beside `service/`.
pub fn service_log_path() -> PathBuf {
    current().logs.join("serve.log")
}

/// Where opt-in SSD-persisted conversations live (`serve.keep_ssd`): on the data side, never roaming.
pub fn conversations_dir() -> PathBuf {
    current().conversations
}

/// The explicit `HYPERBURN_HOME` (or legacy `TORSION_HOME`) override when set in the environment.
pub fn explicit_home_env() -> Option<PathBuf> {
    env_dir("HYPERBURN_HOME").or_else(|| env_dir("TORSION_HOME"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn inputs(hyperburn_home: Option<&str>, legacy_home: Option<&str>, windows: bool) -> Inputs {
        Inputs {
            hyperburn_home: hyperburn_home.map(PathBuf::from),
            legacy_home: legacy_home.map(PathBuf::from),
            windows,
            config_dir: Some(PathBuf::from("/u/AppData/Roaming")),
            data_local_dir: Some(PathBuf::from("/u/AppData/Local")),
            home_dir: Some(PathBuf::from("/u")),
        }
    }

    #[test]
    fn windows_default_keeps_config_roaming_and_data_local() {
        let l = layout_with(inputs(None, None, true), &|_| false);
        assert_eq!(
            l.config,
            Path::new("/u/AppData/Roaming/hyperburn/config.toml")
        );
        assert_eq!(l.hw_cache, Path::new("/u/AppData/Local/hyperburn/hw.json"));
        assert_eq!(l.models, Path::new("/u/AppData/Local/hyperburn/models"));
        assert_eq!(l.connect, Path::new("/u/AppData/Local/hyperburn/connect"));
        assert_eq!(l.profiles, Path::new("/u/AppData/Local/hyperburn/profiles"));
        assert_eq!(l.usage, Path::new("/u/AppData/Local/hyperburn/usage.jsonl"));
        assert_eq!(l.logs, Path::new("/u/AppData/Local/hyperburn/logs"));
        assert_eq!(l.service, Path::new("/u/AppData/Local/hyperburn/service"));
        assert_eq!(
            l.conversations,
            Path::new("/u/AppData/Local/hyperburn/conversations")
        );
    }

    #[test]
    fn windows_falls_back_to_legacy_torsion_dirs_when_hyperburn_absent() {
        let l = layout_with(inputs(None, None, true), &|p| {
            p == Path::new("/u/AppData/Roaming/torsion")
                || p == Path::new("/u/AppData/Local/torsion")
        });
        assert_eq!(
            l.config,
            Path::new("/u/AppData/Roaming/torsion/config.toml")
        );
        assert_eq!(l.models, Path::new("/u/AppData/Local/torsion/models"));

        // Once a Hyperburn dir exists, it takes precedence independently of the other root.
        let split = layout_with(inputs(None, None, true), &|p| {
            p == Path::new("/u/AppData/Roaming/hyperburn")
                || p == Path::new("/u/AppData/Roaming/torsion")
                || p == Path::new("/u/AppData/Local/torsion")
        });
        assert_eq!(
            split.config,
            Path::new("/u/AppData/Roaming/hyperburn/config.toml")
        );
        assert_eq!(split.models, Path::new("/u/AppData/Local/torsion/models"));
    }

    #[test]
    fn hyperburn_home_overrides_everything_and_torsion_home_falls_back() {
        for windows in [true, false] {
            let l = layout_with(inputs(Some("/hb"), Some("/legacy"), windows), &|_| true);
            assert_eq!(l.config, Path::new("/hb/config.toml"));
            assert_eq!(l.hw_cache, Path::new("/hb/hw.json"));
            assert_eq!(l.models, Path::new("/hb/models"));
            assert_eq!(l.connect, Path::new("/hb/connect"));
            assert_eq!(l.profiles, Path::new("/hb/profiles"));
            assert_eq!(l.usage, Path::new("/hb/usage.jsonl"));

            let legacy = layout_with(inputs(None, Some("/legacy"), windows), &|_| true);
            assert_eq!(legacy.config, Path::new("/legacy/config.toml"));
            assert_eq!(legacy.models, Path::new("/legacy/models"));
        }
    }

    #[test]
    fn unix_default_is_dot_hyperburn_with_legacy_dot_torsion_fallback() {
        let fresh = layout_with(inputs(None, None, false), &|_| false);
        assert_eq!(fresh.config, Path::new("/u/.hyperburn/config.toml"));
        assert_eq!(fresh.hw_cache, Path::new("/u/.hyperburn/hw.json"));
        assert_eq!(fresh.models, Path::new("/u/.hyperburn/models"));
        assert_eq!(fresh.connect, Path::new("/u/.hyperburn/connect"));
        assert_eq!(fresh.profiles, Path::new("/u/.hyperburn/profiles"));
        assert_eq!(fresh.usage, Path::new("/u/.hyperburn/usage.jsonl"));

        let legacy = layout_with(inputs(None, None, false), &|p| {
            p == Path::new("/u/.torsion")
        });
        assert_eq!(legacy.config, Path::new("/u/.torsion/config.toml"));
        assert_eq!(legacy.models, Path::new("/u/.torsion/models"));

        let both = layout_with(inputs(None, None, false), &|_| true);
        assert_eq!(both.config, Path::new("/u/.hyperburn/config.toml"));
        assert_eq!(both.models, Path::new("/u/.hyperburn/models"));
    }
}
