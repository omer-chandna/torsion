//! The settings an engine is created with: its defaults, over them what `torsion tune` has stored, and over
//! that what the user asked for.
//!
//! Shared by `torsion serve` and `torsion bench`.

use std::path::Path;

use torsion_hw::HardwareProfile;
use torsion_sys::engine::{EngineDesc, Tunable};
use torsion_tune::cache::{Tuned, find};
use torsion_tune::sweep::has_settings;

/// What to create an engine with.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Settings {
    /// One value per tunable; empty = the defaults.
    pub values: Vec<i32>,
    /// For the placement: how often the tuning run used each expert.
    pub expert_uses: Option<Vec<u64>>,
    /// What the user should know: which stored result is used, or how to get one.
    pub notes: Vec<String>,
}

/// The settings of `engine` for the model at `gguf`, called `name`. `tune_dir` is where tuning results are;
/// `None` leaves them out. `given` is what the user has set, by name, and an error if the engine does not
/// take it. A stored result that cannot be used is a note, never an error.
pub fn settings(
    engine: &EngineDesc,
    name: &str,
    gguf: &Path,
    hw: &dyn Fn() -> HardwareProfile,
    tune_dir: Option<&Path>,
    given: &[(String, i32)],
) -> Result<Settings, String> {
    let tunables = engine.tunables();
    let mut notes = Vec::new();
    let mut stored = None;
    if let Some(dir) = tune_dir.filter(|_| has_settings(&tunables)) {
        stored = find(dir, gguf, engine, hw).unwrap_or_else(|why| {
            notes.push(format!("warning: {why}"));
            None
        });
        notes.push(match &stored {
            Some(t) => format!(
                "settings from `torsion tune`: {} ({:.1} tok/s measured)",
                t.settings(),
                t.decode_tok_s
            ),
            None => format!(
                "using the default settings; `torsion tune {name}` measures which are fastest on this machine"
            ),
        });
    }
    let values = values(&tunables, stored.as_ref(), given)
        .map_err(|e| format!("engine `{}` {e}", engine.name()))?;
    Ok(Settings {
        values,
        expert_uses: stored.map(|t| t.flat_uses()).filter(|u| !u.is_empty()),
        notes,
    })
}

/// The margin of free RAM in `given`, in bytes: what to plan the RAM tier with, in place of the configured one.
/// The placement hands the engine the margin it was planned with.
pub fn ram_margin(given: &[(String, i32)]) -> Option<u64> {
    let mut set = given.iter().rev();
    let (_, mib) = set.find(|(name, _)| name == "ram_margin_mib")?;
    u64::try_from(*mib).ok().map(|mib| mib << 20)
}

fn values(
    tunables: &[Tunable],
    stored: Option<&Tuned>,
    given: &[(String, i32)],
) -> Result<Vec<i32>, String> {
    let stored = stored.into_iter().flat_map(|t| &t.tunables);
    let set: Vec<(&String, i32)> = stored
        .map(|(n, v)| (n, *v))
        .chain(given.iter().map(|(n, v)| (n, *v)))
        .collect();
    if set.is_empty() {
        return Ok(Vec::new());
    }
    let mut values: Vec<i32> = tunables.iter().map(|t| t.default).collect();
    for (name, value) in set {
        let i = tunables
            .iter()
            .position(|t| t.name == *name)
            .ok_or_else(|| format!("has no setting `{name}`"))?;
        let (min, max) = (tunables[i].min, tunables[i].max);
        if !(min..=max).contains(&value) {
            return Err(format!("takes {name} in {min}..={max}, not {value}"));
        }
        values[i] = value;
    }
    Ok(values)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use torsion_gguf::testutil::GgufBuilder;
    use torsion_gguf::{GgmlType, Value};
    use torsion_hw::{CpuInfo, RamInfo};
    use torsion_sys::engine::TunableKind;
    use torsion_tune::cache::{Key, ModelId, save};

    fn tunables() -> Vec<Tunable> {
        ["kv8", "cpu_threads", "lookahead"]
            .map(|name| Tunable {
                name: name.into(),
                kind: TunableKind::Int,
                min: 0,
                max: 8,
                default: 1,
            })
            .to_vec()
    }

    fn stored() -> Tuned {
        Tuned {
            key: Key {
                model: String::new(),
                engine: String::new(),
                tunables: String::new(),
                gpu: String::new(),
                driver: String::new(),
                cpu: String::new(),
                ram_gib: 0,
                torsion: String::new(),
            },
            tunables: BTreeMap::from([("cpu_threads".into(), 6), ("lookahead".into(), 0)]),
            expert_uses: Vec::new(),
            decode_tok_s: 1.0,
            created: 0,
        }
    }

    #[test]
    fn what_the_user_sets_wins_over_a_stored_result() {
        let ts = tunables();
        assert_eq!(values(&ts, None, &[]), Ok(vec![]));
        assert_eq!(values(&ts, Some(&stored()), &[]), Ok(vec![1, 6, 0]));
        let given = [("cpu_threads".to_string(), 3), ("kv8".to_string(), 0)];
        assert_eq!(values(&ts, Some(&stored()), &given), Ok(vec![0, 3, 0]));
        assert_eq!(values(&ts, None, &given), Ok(vec![0, 3, 1]));
    }

    #[test]
    fn a_setting_the_engine_does_not_take_is_an_error() {
        let ts = tunables();
        let e = values(&ts, None, &[("speed".into(), 1)]).unwrap_err();
        assert!(e.contains("`speed`"), "{e}");
        let e = values(&ts, None, &[("kv8".into(), 9)]).unwrap_err();
        assert!(e.contains("0..=8"), "{e}");
    }

    /// What `serve` and `bench` do with a stored result: they create the engine with it, on the machine it was
    /// measured on and on no other.
    #[test]
    fn a_stored_result_reaches_the_engine() {
        let dir = tempfile::tempdir().unwrap();
        let gguf = dir.path().join("m.gguf");
        let model = GgufBuilder::new()
            .kv("general.architecture", Value::String("toy-greedy".into()))
            .tensor("t", &[32, 32], GgmlType::F32);
        std::fs::write(&gguf, model.build()).unwrap();
        let mut engines = torsion_sys::engine::builtin_engines().into_iter();
        let toy = engines.find(|d| d.name() == "toy_greedy").unwrap();
        let hw = |cores| HardwareProfile {
            os: "x".into(),
            arch: "x".into(),
            cpu: CpuInfo {
                vendor: "x".into(),
                brand: "x".into(),
                physical_cores: cores,
                logical_cores: cores,
                features: vec![],
            },
            ram: RamInfo {
                total_bytes: 1 << 35,
                available_bytes: 1 << 34,
            },
            gpus: vec![],
            notes: vec![],
            measured: None,
        };
        let mut t = stored();
        t.key = Key::new(&ModelId::read(&gguf).unwrap(), &toy, &hw(6));
        t.tunables = BTreeMap::from([("cpu_threads".into(), 6)]);
        let results = dir.path().join("tune");
        save(&results, &t).unwrap();
        let get = |cores, dir, given: &[(String, i32)]| {
            settings(&toy, "m", &gguf, &|| hw(cores), dir, given).unwrap()
        };
        let results = Some(results.as_path());

        let s = get(6, results, &[]);
        assert_eq!(s.values, [6]);
        assert!(s.notes[0].contains("cpu_threads 6"), "{:?}", s.notes);
        assert_eq!(get(6, results, &[("cpu_threads".into(), 3)]).values, [3]);
        assert_eq!(get(6, None, &[]), Settings::default());
        let s = get(8, results, &[]);
        assert!(s.values.is_empty());
        assert!(s.notes[0].contains("torsion tune m"), "{:?}", s.notes);
    }

    /// A RAM margin the user sets is the one the RAM tier is planned with, also if it is the default.
    #[test]
    fn a_given_ram_margin_is_the_placements() {
        let given = |v: &[(&str, i32)]| -> Option<u64> {
            let given: Vec<(String, i32)> = v.iter().map(|(n, v)| ((*n).into(), *v)).collect();
            ram_margin(&given)
        };
        assert_eq!(given(&[("cpu_threads", 3)]), None);
        assert_eq!(given(&[("ram_margin_mib", 1908)]), Some(1908 << 20));
        let twice = [("ram_margin_mib", 1908), ("ram_margin_mib", 0)];
        assert_eq!(
            given(&twice),
            Some(0),
            "the last one counts, as for all settings"
        );
    }

    /// An engine without settings to tune is created as always, with nothing said about tuning.
    #[test]
    fn an_engine_with_nothing_to_tune_gets_no_note() {
        let toy = torsion_sys::engine::builtin_engines().remove(0);
        let dir = tempfile::tempdir().unwrap();
        let s = settings(
            &toy,
            "m",
            Path::new("none.gguf"),
            &|| panic!("the hardware does not matter"),
            Some(dir.path()),
            &[],
        );
        assert_eq!(s, Ok(Settings::default()));
    }
}
