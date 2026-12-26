//! Where Torsion keeps its configuration, caches and downloaded models.
//!
//! With `TORSION_HOME` set, everything lives under it. Otherwise on Windows
//! the small config file is in the roaming `%APPDATA%\torsion` while the large
//! data (models, `hw.json`) is in `%LOCALAPPDATA%\torsion`, because roaming
//! profiles sync and models must not; elsewhere everything is in `~/.torsion`.

use std::path::{Path, PathBuf};

/// The data and config locations, resolved from explicit inputs.
#[derive(Debug, PartialEq, Eq)]
struct Layout {
    config: PathBuf,
    hw_cache: PathBuf,
    models: PathBuf,
    connect: PathBuf,
    usage: PathBuf,
    tune: PathBuf,
}

struct Inputs {
    torsion_home: Option<PathBuf>,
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
        usage: base.join("usage.jsonl"),
        tune: base.join("tune"),
    }
}

fn layout(i: Inputs) -> Layout {
    if let Some(h) = i.torsion_home {
        return under(&h);
    }
    if i.windows
        && let (Some(config), Some(local)) = (&i.config_dir, &i.data_local_dir)
    {
        let data = under(&local.join("torsion"));
        return Layout {
            config: config.join("torsion").join("config.toml"),
            ..data
        };
    }
    under(
        &i.home_dir
            .unwrap_or_else(|| PathBuf::from("."))
            .join(".torsion"),
    )
}

fn current() -> Layout {
    layout(Inputs {
        torsion_home: std::env::var_os("TORSION_HOME")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from),
        windows: cfg!(windows),
        config_dir: dirs::config_dir(),
        data_local_dir: dirs::data_local_dir(),
        home_dir: dirs::home_dir(),
    })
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

/// Where `torsion connect` keeps its backups: on the data side, never in a roaming profile.
pub fn connect_dir() -> PathBuf {
    current().connect
}

/// Where `torsion tune` keeps its results.
pub fn tune_dir() -> PathBuf {
    current().tune
}

/// Where `torsion serve` appends per-request token counts: on the data side, beside `connect/`.
pub fn usage_path() -> PathBuf {
    current().usage
}

#[cfg(test)]
mod tests {
    use super::*;

    fn inputs(torsion_home: Option<&str>, windows: bool) -> Inputs {
        Inputs {
            torsion_home: torsion_home.map(PathBuf::from),
            windows,
            config_dir: Some(PathBuf::from("/u/AppData/Roaming")),
            data_local_dir: Some(PathBuf::from("/u/AppData/Local")),
            home_dir: Some(PathBuf::from("/u")),
        }
    }

    #[test]
    fn windows_default_keeps_config_roaming_and_data_local() {
        let l = layout(inputs(None, true));
        assert_eq!(
            l.config,
            Path::new("/u/AppData/Roaming/torsion/config.toml")
        );
        assert_eq!(l.hw_cache, Path::new("/u/AppData/Local/torsion/hw.json"));
        assert_eq!(l.models, Path::new("/u/AppData/Local/torsion/models"));
        assert_eq!(l.connect, Path::new("/u/AppData/Local/torsion/connect"));
        assert_eq!(l.usage, Path::new("/u/AppData/Local/torsion/usage.jsonl"));
    }

    #[test]
    fn torsion_home_overrides_everything() {
        for windows in [true, false] {
            let l = layout(inputs(Some("/t"), windows));
            assert_eq!(l.config, Path::new("/t/config.toml"));
            assert_eq!(l.hw_cache, Path::new("/t/hw.json"));
            assert_eq!(l.models, Path::new("/t/models"));
            assert_eq!(l.connect, Path::new("/t/connect"));
            assert_eq!(l.usage, Path::new("/t/usage.jsonl"));
        }
    }

    #[test]
    fn unix_default_is_dot_torsion() {
        let l = layout(inputs(None, false));
        assert_eq!(l.config, Path::new("/u/.torsion/config.toml"));
        assert_eq!(l.hw_cache, Path::new("/u/.torsion/hw.json"));
        assert_eq!(l.models, Path::new("/u/.torsion/models"));
        assert_eq!(l.connect, Path::new("/u/.torsion/connect"));
        assert_eq!(l.usage, Path::new("/u/.torsion/usage.jsonl"));
    }
}
