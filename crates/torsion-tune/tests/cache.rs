//! What is stored, under which key, and what is not believed when it is read back.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use torsion_gguf::testutil::GgufBuilder;
use torsion_gguf::{GgmlType, Value};
use torsion_hw::{CpuInfo, GpuBackend, GpuInfo, HardwareProfile, RamInfo};
use torsion_sys::engine::{EngineDesc, Tunable, TunableKind, builtin_engines};
use torsion_tune::cache::{Key, ModelId, Tuned, find, load, save};

const EXPERTS: Option<(usize, usize)> = Some((2, 3));

fn key() -> Key {
    Key {
        model: "abc".into(),
        engine: "toy/cpu".into(),
        tunables: "cpu_threads=0 [0, 16]".into(),
        gpu: "GPU, 8188 MiB".into(),
        driver: "610.1".into(),
        cpu: "CPU, 6 cores".into(),
        ram_gib: 32,
        torsion: "0.1.0".into(),
    }
}

fn tunables() -> Vec<Tunable> {
    ["cpu_threads", "stage_threads"]
        .map(|name| Tunable {
            name: name.into(),
            kind: TunableKind::Int,
            min: 0,
            max: 16,
            default: 0,
        })
        .to_vec()
}

fn tuned() -> Tuned {
    Tuned {
        key: key(),
        tunables: BTreeMap::from([("cpu_threads".into(), 6)]),
        expert_uses: vec![vec![1, 2, 3], vec![4, 5, 6]],
        decode_tok_s: 43.5,
        created: 1_800_000_000,
    }
}

fn hardware() -> HardwareProfile {
    HardwareProfile {
        os: "x".into(),
        arch: "x".into(),
        cpu: CpuInfo {
            vendor: "x".into(),
            brand: "CPU".into(),
            physical_cores: 6,
            logical_cores: 12,
            features: vec![],
        },
        ram: RamInfo {
            total_bytes: 32 << 30,
            available_bytes: 20 << 30,
        },
        gpus: vec![GpuInfo {
            index: 0,
            backend: GpuBackend::Cuda,
            name: "GPU".into(),
            compute_capability: (8, 9),
            vram_total_bytes: 8188 << 20,
            vram_free_bytes: Some(7 << 30),
            sm_count: 1,
            mem_bus_width_bits: 1,
            mem_clock_khz: 1,
            pcie_gen: None,
            pcie_width: None,
            driver_version: "610.1".into(),
        }],
        notes: vec![],
        measured: None,
    }
}

/// The toy engine called `name`. `toy_greedy` has a setting that is tuned, `cpu_threads`.
fn toy(name: &str) -> EngineDesc {
    let mut all = builtin_engines().into_iter();
    all.find(|d| d.name() == name).unwrap()
}

fn get(dir: &Path, k: &Key) -> Result<Option<Tuned>, String> {
    load(dir, k, &tunables(), EXPERTS)
}

fn files(dir: &Path) -> Vec<PathBuf> {
    std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect()
}

#[test]
fn a_result_comes_back() {
    let dir = tempfile::tempdir().unwrap();
    let d = dir.path().join("tune");
    assert_eq!(get(&d, &key()), Ok(None));
    let path = save(&d, &tuned()).unwrap();
    assert_eq!(get(&d, &key()), Ok(Some(tuned())));
    assert_eq!(files(&d), std::slice::from_ref(&path));
    let name = path.file_name().unwrap().to_str().unwrap();
    assert_eq!(name.len(), 64 + ".json".len());
    assert_eq!(tuned().flat_uses(), [1, 2, 3, 4, 5, 6]);

    let mut better = tuned();
    better.decode_tok_s = 50.0;
    save(&d, &better).unwrap();
    assert_eq!(get(&d, &key()), Ok(Some(better)));
    assert_eq!(files(&d).len(), 1);
}

#[test]
fn anything_else_in_the_key_misses() {
    let dir = tempfile::tempdir().unwrap();
    save(dir.path(), &tuned()).unwrap();
    let changes: [fn(&mut Key); 8] = [
        |k| k.model = "abd".into(),
        |k| k.engine = "toy/cuda".into(),
        |k| k.tunables = "cpu_threads=1 [0, 16]".into(),
        |k| k.gpu = "GPU, 12282 MiB".into(),
        |k| k.driver = "610.2".into(),
        |k| k.cpu = "CPU, 8 cores".into(),
        |k| k.ram_gib = 64,
        |k| k.torsion = "0.1.1".into(),
    ];
    for change in changes {
        let mut k = key();
        change(&mut k);
        assert_eq!(get(dir.path(), &k), Ok(None), "{k:?}");
    }
}

type Change = fn(&mut HardwareProfile);

/// What a result depends on, and what differs from one start to the next.
const OTHER_MACHINE: [Change; 6] = [
    |h| h.gpus[0].driver_version = "610.2".into(),
    |h| h.gpus[0].name = "GPU Ti".into(),
    |h| h.gpus[0].vram_total_bytes = 12282 << 20,
    |h| h.cpu.brand = "CPU 2".into(),
    |h| h.cpu.physical_cores = 8,
    |h| h.ram.total_bytes = 64 << 30,
];
const SAME_MACHINE: [Change; 4] = [
    |h| h.gpus[0].vram_free_bytes = Some(1 << 30),
    |h| h.ram.available_bytes = 1 << 30,
    |h| h.ram.total_bytes -= 100 << 20,
    |h| h.notes.push("something".into()),
];

#[test]
fn a_key_is_of_the_model_the_engine_and_the_machine() {
    let id = |s: &str| ModelId {
        fingerprint: s.into(),
        experts: None,
    };
    let engine = toy("toy_greedy");
    let k = Key::new(&id("abc"), &engine, &hardware());
    assert_eq!(
        k,
        Key {
            engine: "toy_greedy/cpu".into(),
            torsion: env!("CARGO_PKG_VERSION").into(),
            ..key()
        }
    );
    assert_ne!(k, Key::new(&id("abd"), &engine, &hardware()));
    assert_ne!(k, Key::new(&id("abc"), &toy("toy"), &hardware()));
    for (changes, same) in [(&OTHER_MACHINE[..], false), (&SAME_MACHINE[..], true)] {
        for (i, change) in changes.iter().enumerate() {
            let mut hw = hardware();
            change(&mut hw);
            let other = Key::new(&id("abc"), &engine, &hw);
            assert_eq!(k == other, same, "{i}: {other:?}");
        }
    }
    // A machine without a GPU has a key too.
    let mut hw = hardware();
    hw.gpus.clear();
    assert_eq!(Key::new(&id("abc"), &engine, &hw).gpu, "none");
}

#[test]
fn a_stored_result_is_found_for_its_model_engine_and_machine() {
    let dir = tempfile::tempdir().unwrap();
    let results = dir.path().join("tune");
    let gguf = model(dir.path(), "a.gguf", "t", None);
    let engine = toy("toy_greedy");
    let find = |gguf: &Path, engine: &EngineDesc, hw: HardwareProfile| {
        find(&results, gguf, engine, &|| hw.clone())
    };
    assert_eq!(find(&gguf, &engine, hardware()), Ok(None));
    let mut t = tuned();
    t.key = Key::new(&ModelId::read(&gguf).unwrap(), &engine, &hardware());
    t.expert_uses.clear();
    save(&results, &t).unwrap();
    assert_eq!(find(&gguf, &engine, hardware()), Ok(Some(t)));
    for (changes, same) in [(&OTHER_MACHINE[..], false), (&SAME_MACHINE[..], true)] {
        for change in changes {
            let mut hw = hardware();
            change(&mut hw);
            let found = find(&gguf, &engine, hw).unwrap();
            assert_eq!(found.is_some(), same);
        }
    }
    let other = model(dir.path(), "b.gguf", "u", None);
    assert_eq!(find(&other, &engine, hardware()), Ok(None));
    assert_eq!(find(&gguf, &toy("toy"), hardware()), Ok(None));
}

#[test]
fn a_damaged_file_is_ignored_with_a_warning() {
    let dir = tempfile::tempdir().unwrap();
    let path = save(dir.path(), &tuned()).unwrap();
    let good = std::fs::read(&path).unwrap();
    for bad in [&b""[..], b"{", b"[]", &good[..good.len() / 2], b"\xff\xfe"] {
        std::fs::write(&path, bad).unwrap();
        let e = get(dir.path(), &key()).unwrap_err();
        assert!(e.starts_with("ignoring the tuning result"), "{e}");
    }
}

#[test]
fn a_result_that_cannot_be_right_is_ignored() {
    let dir = tempfile::tempdir().unwrap();
    type Change = fn(&mut Tuned);
    let cases: [(&str, Change); 9] = [
        ("outside", |t| {
            t.tunables.insert("cpu_threads".into(), 17);
        }),
        ("outside", |t| {
            t.tunables.insert("cpu_threads".into(), -1);
        }),
        // Not one the engine has, and one it has that is not tuned.
        ("lookahead", |t| {
            t.tunables.insert("lookahead".into(), 1);
        }),
        ("stage_threads", |t| {
            t.tunables.insert("stage_threads".into(), 1);
        }),
        ("2 layers of 3", |t| {
            t.expert_uses.pop();
        }),
        ("2 layers of 3", |t| {
            t.expert_uses[1].push(1);
        }),
        ("2 layers of 3", |t| t.expert_uses.clear()),
        ("not a speed", |t| t.decode_tok_s = 0.0),
        ("not a speed", |t| t.decode_tok_s = -3.0),
    ];
    for (why, change) in cases {
        let mut t = tuned();
        change(&mut t);
        save(dir.path(), &t).unwrap();
        let e = get(dir.path(), &key()).unwrap_err();
        assert!(e.contains(why), "{e}");
    }
    // A file of another key under this one's name.
    let mut t = tuned();
    t.key.driver = "1".into();
    let other = save(dir.path(), &t).unwrap();
    std::fs::rename(other, key().path(dir.path())).unwrap();
    assert!(get(dir.path(), &key()).is_err());
}

/// Saving never writes into the old result: a finished new file takes its name. So a write that is
/// interrupted leaves the old one whole. A second name of the old file shows what became of it.
#[test]
fn a_new_result_replaces_the_old_one_whole() {
    let dir = tempfile::tempdir().unwrap();
    let path = save(dir.path(), &tuned()).unwrap();
    let before = std::fs::read(&path).unwrap();
    let elsewhere = tempfile::tempdir_in(dir.path()).unwrap();
    let old = elsewhere.path().join("old");
    std::fs::hard_link(&path, &old).unwrap();
    let mut better = tuned();
    better.decode_tok_s = 50.0;
    assert_eq!(save(dir.path(), &better).unwrap(), path);
    assert_eq!(get(dir.path(), &key()), Ok(Some(better)));
    assert_eq!(std::fs::read(&old).unwrap(), before);
    // The file it was written to first is gone.
    let files = std::fs::read_dir(dir.path()).unwrap();
    let files = files.filter(|f| f.as_ref().unwrap().path().is_file());
    assert_eq!(files.count(), 1);
}

fn model(dir: &Path, name: &str, tensor: &str, change: Option<usize>) -> PathBuf {
    let mut bytes = GgufBuilder::new()
        .kv("general.architecture", Value::String("toy".into()))
        .tensor(tensor, &[32, 4096], GgmlType::F32)
        .build();
    if let Some(at) = change {
        let n = bytes.len();
        bytes[n - at] ^= 1;
    }
    let path = dir.join(name);
    std::fs::write(&path, bytes).unwrap();
    path
}

#[test]
fn the_fingerprint_is_of_the_content() {
    let dir = tempfile::tempdir().unwrap();
    let id = |p: &Path| ModelId::read(p).unwrap();
    let a = id(&model(dir.path(), "a.gguf", "t", None));
    assert_eq!(a.experts, None);
    assert_eq!(a, id(&model(dir.path(), "moved.gguf", "t", None)));
    assert_ne!(a, id(&model(dir.path(), "b.gguf", "u", None)));
    assert_ne!(a, id(&model(dir.path(), "c.gguf", "t", Some(1))));
    assert!(ModelId::read(&dir.path().join("none.gguf")).is_err());
}

#[test]
fn a_result_names_nobody() {
    let dir = tempfile::tempdir().unwrap();
    let gguf = model(dir.path(), "secret-name.gguf", "t", None);
    let mut t = tuned();
    t.key.model = ModelId::read(&gguf).unwrap().fingerprint;
    let json = std::fs::read_to_string(save(dir.path(), &t).unwrap()).unwrap();
    assert!(!json.contains("secret-name"));
}

#[test]
fn the_calibration_prompts_are_not_those_of_the_benchmark() {
    let c = torsion_tune::calibration();
    assert!(c.n_gen > 0 && c.prompts.len() >= 2);
    let bench = include_str!("../../../bench/data/coding_prompts.json");
    for p in &c.prompts {
        let text = p.messages[0]["content"].as_str().unwrap();
        assert!(!bench.contains(text), "{}", p.name);
    }
}
