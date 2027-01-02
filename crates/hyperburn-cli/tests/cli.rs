use assert_cmd::Command;
use hyperburn_gguf::testutil::GgufBuilder;
use hyperburn_gguf::{GgmlType, Value};
use predicates::prelude::*;
use sha2::{Digest, Sha256};
use std::fs;
use std::path::{Path, PathBuf};
use tempfile::TempDir;

/// A temp dir plus a `HYPERBURN_HOME` inside it whose path has a space and a non-ASCII letter.
struct Env {
    tmp: TempDir,
    home: PathBuf,
}

impl Env {
    fn new() -> Env {
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path().join("Hyperburn Hé");
        Env { tmp, home }
    }

    fn empty_dir(&self, name: &str) -> PathBuf {
        let d = self.tmp.path().join(name);
        fs::create_dir_all(&d).unwrap();
        d
    }

    /// Point every model-discovery config key at its own empty temp dir,
    /// except `keep`, which the caller sets to its fixture root.
    fn isolate_model_roots(&self, keep: &str) {
        for key in [
            "paths.ollama_dir",
            "paths.lmstudio_dirs",
            "paths.hf_hub_dir",
            "paths.llama_cpp_dir",
        ] {
            if key == keep {
                continue;
            }
            self.cmd()
                .args(["config", "set", key])
                .arg(self.empty_dir(&format!("cfg-{key}")))
                .assert()
                .success();
        }
    }

    /// `hyperburn models --json` as parsed rows.
    fn models_json(&self) -> Vec<serde_json::Value> {
        let out = self
            .cmd()
            .args(["models", "--json"])
            .assert()
            .success()
            .get_output()
            .stdout
            .clone();
        serde_json::from_slice(&out).unwrap()
    }

    fn cmd(&self) -> Command {
        let mut c = Command::cargo_bin("hyperburn").unwrap();
        c.env("HYPERBURN_HOME", &self.home)
            .env("HF_TOKEN", "")
            .env("HF_HOME", self.tmp.path().join("hf"))
            .env("HYPERBURN_DISK_FREE", "2000000000000")
            // Discovery must never scan the real user's model folders.
            .env("OLLAMA_MODELS", self.empty_dir("env-ollama"))
            .env("LLAMA_CACHE", self.empty_dir("env-llama"))
            .env("HF_HUB_CACHE", self.empty_dir("env-hf-hub"))
            .env_remove("HYPERBURN_HW_PROFILE")
            .env_remove("HYPERBURN_CATALOG")
            .env_remove("HYPERBURN_AGENT_HOME")
            .env_remove("TORSION_HOME")
            .env_remove("TORSION_HW_PROFILE")
            .env_remove("TORSION_CATALOG")
            .env_remove("TORSION_DISK_FREE")
            .env_remove("TORSION_AGENT_HOME")
            .env_remove("HF_ENDPOINT");
        c
    }
}

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

#[test]
fn version_flag_prints_package_and_native_abi_version() {
    Command::cargo_bin("hyperburn")
        .unwrap()
        .arg("--version")
        .assert()
        .success()
        .stdout(predicates::str::starts_with(format!(
            "hyperburn {} (native abi 7)",
            env!("CARGO_PKG_VERSION")
        )));
}

#[test]
fn legacy_torsion_home_env_fallback_works() {
    let tmp = tempfile::tempdir().unwrap();
    let legacy = tmp.path().join("legacy-home");
    Command::cargo_bin("hyperburn")
        .unwrap()
        .env_remove("HYPERBURN_HOME")
        .env("TORSION_HOME", &legacy)
        .args(["config", "path"])
        .assert()
        .success()
        .stdout(format!("{}\n", legacy.join("config.toml").display()));
}

#[test]
fn config_set_then_get_round_trips() {
    let e = Env::new();
    e.cmd()
        .args(["config", "set", "recommend.quant", "q5_k_m"])
        .assert()
        .success();
    e.cmd()
        .args(["config", "get", "recommend.quant"])
        .assert()
        .success()
        .stdout("q5_k_m\n");
    assert!(e.home.join("config.toml").is_file());
    e.cmd()
        .args(["config", "path"])
        .assert()
        .success()
        .stdout(predicate::str::contains("config.toml"));
}

#[test]
fn config_set_rejects_unknown_key() {
    let e = Env::new();
    e.cmd()
        .args(["config", "set", "recommend.bogus", "1"])
        .assert()
        .failure()
        .stderr(predicate::str::contains("unknown key"));
}

#[test]
fn config_set_rejects_unknown_quant_listing_known_ones() {
    let e = Env::new();
    e.cmd()
        .args(["config", "set", "recommend.quant", "q9_z"])
        .assert()
        .failure()
        .stderr(predicate::str::contains("Q6_K"));
}

fn recommend_json(e: &Env, extra: &[&str]) -> serde_json::Value {
    let out = e
        .cmd()
        .env("HYPERBURN_HW_PROFILE", fixture("rtx4060.json"))
        .args(["recommend", "--json"])
        .args(extra)
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    serde_json::from_slice(&out).unwrap()
}

#[test]
fn recommend_json_defaults_to_q6k() {
    let e = Env::new();
    let v = recommend_json(&e, &[]);
    let rows = v.as_array().unwrap();
    assert!(!rows.is_empty());
    for r in rows {
        assert_eq!(r["quant_name"], "Q6_K");
        assert_ne!(r["fit"], "doesn't fit");
    }
    assert_eq!(rows[0]["model_id"], "qwen4-35b-a3b");
}

#[test]
fn recommend_quant_any_lists_three_qwen4_quants() {
    let e = Env::new();
    let v = recommend_json(&e, &["--quant", "any"]);
    let rows: Vec<_> = v
        .as_array()
        .unwrap()
        .iter()
        .filter(|r| r["model_id"] == "qwen4-35b-a3b")
        .collect();
    assert_eq!(rows.len(), 3);
}

#[test]
fn recommend_table_has_header_and_footer() {
    let e = Env::new();
    e.cmd()
        .env("HYPERBURN_HW_PROFILE", fixture("rtx4060.json"))
        .arg("recommend")
        .assert()
        .success()
        .stdout(predicate::str::contains("MODEL          QUANT"))
        .stdout(predicate::str::contains("EST. SPEED"))
        .stdout(predicate::str::contains(
            "* estimate; replaced by measured numbers after `hyperburn tune`",
        ));
}

#[test]
fn recommend_with_no_gpu_says_nothing_matches() {
    let e = Env::new();
    e.cmd()
        .env("HYPERBURN_HW_PROFILE", fixture("no_gpu.json"))
        .arg("recommend")
        .assert()
        .success()
        .stdout(predicate::str::contains(
            "No NVIDIA GPU detected (see `hyperburn hw`); v1 engines need an NVIDIA GPU.",
        ))
        .stdout(predicate::str::contains("No models match"));
}

#[test]
fn recommend_json_without_gpu_notes_on_stderr_and_keeps_stdout_clean() {
    let e = Env::new();
    let out = e
        .cmd()
        .env("HYPERBURN_HW_PROFILE", fixture("no_gpu.json"))
        .args(["recommend", "--json"])
        .assert()
        .success()
        .stderr(predicate::str::contains("No NVIDIA GPU detected"))
        .get_output()
        .stdout
        .clone();
    serde_json::from_slice::<serde_json::Value>(&out).unwrap();
}

#[test]
fn recommend_with_a_gpu_prints_no_gpu_note() {
    let e = Env::new();
    e.cmd()
        .env("HYPERBURN_HW_PROFILE", fixture("rtx4060.json"))
        .arg("recommend")
        .assert()
        .success()
        .stdout(predicate::str::contains("No NVIDIA GPU").not())
        .stderr(predicate::str::contains("No NVIDIA GPU").not());
}

#[test]
fn recommend_rejects_unknown_quant_listing_known_ones() {
    let e = Env::new();
    e.cmd()
        .env("HYPERBURN_HW_PROFILE", fixture("rtx4060.json"))
        .args(["recommend", "--quant", "q9_z"])
        .assert()
        .failure()
        .stderr(predicate::str::contains("Q4_K_M"));
}

#[test]
fn recommend_min_ctx_accepts_suffixes() {
    let e = Env::new();
    e.cmd()
        .env("HYPERBURN_HW_PROFILE", fixture("rtx4060.json"))
        .args(["recommend", "--min-ctx", "1M", "--json"])
        .assert()
        .success();
    e.cmd()
        .env("HYPERBURN_HW_PROFILE", fixture("rtx4060.json"))
        .args(["recommend", "--min-ctx", "128k", "--json"])
        .assert()
        .success();
}

#[test]
fn hw_prints_machine_and_pcie_link() {
    let e = Env::new();
    e.cmd()
        .env("HYPERBURN_HW_PROFILE", fixture("rtx4060.json"))
        .arg("hw")
        .assert()
        .success()
        .stdout(predicate::str::contains("RTX 4060"))
        .stdout(predicate::str::contains("PCIe 4.0 x8"))
        .stdout(predicate::str::contains("8.9"));
}

#[test]
fn hw_warns_but_works_with_a_malformed_config() {
    let e = Env::new();
    std::fs::create_dir_all(&e.home).unwrap();
    std::fs::write(e.home.join("config.toml"), "this is = = not toml [").unwrap();
    for extra in [&[][..], &["--json"][..]] {
        e.cmd()
            .env("HYPERBURN_HW_PROFILE", fixture("rtx4060.json"))
            .arg("hw")
            .args(extra)
            .assert()
            .success()
            .stderr(predicate::str::contains("warning:"));
    }
}

#[test]
fn hw_without_gpu_reports_note_and_succeeds() {
    let e = Env::new();
    e.cmd()
        .env("HYPERBURN_HW_PROFILE", fixture("no_gpu.json"))
        .arg("hw")
        .assert()
        .success()
        .stdout(predicate::str::contains("No NVIDIA GPU or driver"))
        .stdout(predicate::str::contains("NVIDIA driver not found"));
}

fn write_model(path: &Path, arch: &str, name: &str) -> usize {
    let data = GgufBuilder::new()
        .kv("general.architecture", Value::String(arch.into()))
        .kv("general.name", Value::String(name.into()))
        .kv("general.file_type", Value::U32(15))
        .tensor("t", &[32], GgmlType::F32)
        .build();
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, &data).unwrap();
    data.len()
}

#[test]
fn models_lists_ollama_model_from_configured_dir() {
    let e = Env::new();
    let ollama = e.tmp.path().join("ollama");
    let hex = "ab".repeat(32);
    let n = write_model(
        &ollama.join(format!("blobs/sha256-{hex}")),
        "qwen35",
        "Qwen3.5 9B",
    );
    let manifest = format!(
        r#"{{"layers":[{{"mediaType":"application/vnd.ollama.image.model","digest":"sha256:{hex}","size":{n}}}]}}"#
    );
    let mp = ollama.join("manifests/registry.ollama.ai/library/qwen3.5/9b");
    fs::create_dir_all(mp.parent().unwrap()).unwrap();
    fs::write(mp, manifest).unwrap();
    e.isolate_model_roots("paths.ollama_dir");
    e.cmd()
        .args(["config", "set", "paths.ollama_dir"])
        .arg(&ollama)
        .assert()
        .success();
    e.cmd()
        .arg("models")
        .assert()
        .success()
        .stdout(predicate::str::contains("NAME"));
    let rows = e.models_json();
    assert_eq!(rows.len(), 1, "{rows:?}");
    assert_eq!(rows[0]["name"], "qwen3.5:9b");
    assert_eq!(rows[0]["source"], "ollama");
    assert_eq!(rows[0]["status"], "untested");
}

#[test]
fn models_marks_unknown_architecture_unsupported_and_json_works() {
    let e = Env::new();
    let dir = e.tmp.path().join("llama");
    write_model(&dir.join("x.gguf"), "llama", "Tiny");
    e.isolate_model_roots("paths.llama_cpp_dir");
    e.cmd()
        .args(["config", "set", "paths.llama_cpp_dir"])
        .arg(&dir)
        .assert()
        .success();
    let rows = e.models_json();
    assert_eq!(rows.len(), 1, "{rows:?}");
    assert_eq!(rows[0]["name"], "Tiny");
    assert_eq!(rows[0]["source"], "llama.cpp");
    assert_eq!(rows[0]["status"], "unsupported");
}

#[test]
fn pull_unknown_model_lists_catalog_ids() {
    let e = Env::new();
    e.cmd()
        .args(["pull", "nope:q4"])
        .assert()
        .failure()
        .stderr(predicate::str::contains("qwen4-35b-a3b"))
        .stderr(predicate::str::starts_with("error:"));
}

#[test]
fn pull_downloads_from_hf_endpoint() {
    let e = Env::new();
    let body: Vec<u8> = (0..5000u32).map(|i| (i % 251) as u8).collect();
    let sha = format!("{:x}", Sha256::digest(&body));
    let catalog = format!(
        r#"[[models]]
id = "tiny"
family = "tiny"
architecture = "llama"
engine = "llama"
license = "mit"
max_context = 32768
kv_bytes_per_token_fp16 = 1024
experts = 0
experts_per_token = 0

[[models.quants]]
name = "Q4_K_M"
label = "Q4_K_M"
repo = "acme/tiny-GGUF"
revision = "abc123"

[[models.quants.files]]
path = "tiny-Q4_K_M.gguf"
size = {size}
sha256 = "{sha}"

[models.quants.weights]
dense_bytes = 5000
expert_bytes = 0
table_bytes = 0
"#,
        size = body.len()
    );
    let cat_path = e.tmp.path().join("catalog.toml");
    fs::write(&cat_path, catalog).unwrap();

    let server = tiny_http::Server::http("127.0.0.1:0").unwrap();
    let port = server.server_addr().to_ip().unwrap().port();
    let served = body.clone();
    let t = std::thread::spawn(move || {
        let req = server.recv().unwrap();
        assert_eq!(req.url(), "/acme/tiny-GGUF/resolve/abc123/tiny-Q4_K_M.gguf");
        req.respond(tiny_http::Response::from_data(served)).unwrap();
    });

    let assert = e
        .cmd()
        .env("HYPERBURN_CATALOG", &cat_path)
        .env("HF_ENDPOINT", format!("http://127.0.0.1:{port}"))
        .args(["pull", "tiny:q4_k_m"])
        .assert()
        .success()
        .stdout(predicate::str::contains("tiny-Q4_K_M.gguf"));
    t.join().unwrap();
    drop(assert);
    let file = e
        .home
        .join("models")
        .join("acme__tiny-GGUF")
        .join("tiny-Q4_K_M.gguf");
    assert_eq!(fs::read(file).unwrap(), body);
}

fn two_file_catalog(sizes: [usize; 2]) -> String {
    format!(
        r#"[[models]]
id = "duo"
family = "duo"
architecture = "llama"
engine = "llama"
license = "mit"
max_context = 32768
kv_bytes_per_token_fp16 = 1024
experts = 0
experts_per_token = 0

[[models.quants]]
name = "Q4_K_M"
label = "Q4_K_M"
repo = "acme/duo-GGUF"
revision = "abc123"

[[models.quants.files]]
path = "duo-00001-of-00002.gguf"
size = {a}
sha256 = "{z}"

[[models.quants.files]]
path = "duo-00002-of-00002.gguf"
size = {b}
sha256 = "{z}"

[models.quants.weights]
dense_bytes = {t}
expert_bytes = 0
table_bytes = 0
"#,
        a = sizes[0],
        b = sizes[1],
        t = sizes[0] + sizes[1],
        z = "0".repeat(64)
    )
}

#[test]
fn pull_checks_space_for_the_whole_quant_before_any_request() {
    let e = Env::new();
    let cat_path = e.tmp.path().join("catalog.toml");
    fs::write(&cat_path, two_file_catalog([5000, 5000])).unwrap();
    // Nothing listens on the endpoint: a request would be a network error.
    let free = (1u64 << 30) + 5000 + 100; // room for one file plus the spare, not both
    e.cmd()
        .env("HYPERBURN_CATALOG", &cat_path)
        .env("HF_ENDPOINT", "http://127.0.0.1:1")
        .env("HYPERBURN_DISK_FREE", free.to_string())
        .args(["pull", "duo:q4_k_m"])
        .assert()
        .failure()
        .stderr(predicate::str::contains("not enough disk space"));
    assert!(!e.home.join("models").join("acme__duo-GGUF").exists());
}

#[test]
fn hw_measure_reports_why_the_disk_could_not_be_measured() {
    let e = Env::new();
    fs::create_dir_all(&e.home).unwrap();
    let blocker = e.tmp.path().join("blocker");
    fs::write(&blocker, b"x").unwrap();
    let models = blocker.join("models");
    e.cmd()
        .args(["config", "set", "paths.models_dir"])
        .arg(&models)
        .assert()
        .success();
    let out = e.cmd().args(["hw", "--measure"]).assert().success();
    let stdout = String::from_utf8(out.get_output().stdout.clone()).unwrap();
    let line = stdout
        .lines()
        .find(|l| l.contains("Disk:"))
        .expect("a Disk line");
    assert!(line.contains("not measured ("), "{line}");
    assert!(line.contains("blocker"), "{line}");
    assert!(!line.contains("1 GiB or more"), "{line}");
}

#[test]
fn hw_measure_creates_a_missing_models_dir_and_measures_the_disk() {
    let e = Env::new();
    let out = e.cmd().args(["hw", "--measure"]).assert().success();
    let stdout = String::from_utf8(out.get_output().stdout.clone()).unwrap();
    let line = stdout.lines().find(|l| l.contains("Disk:")).unwrap();
    assert!(line.contains("sequential"), "{line}");
    assert!(e.home.join("models").is_dir());
}

#[test]
fn hw_shows_measured_h2d_next_to_the_link_and_warns_when_it_trails() {
    let e = Env::new();
    let out = e
        .cmd()
        .env("HYPERBURN_HW_PROFILE", fixture("rtx4060_slow_link.json"))
        .arg("hw")
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let text = String::from_utf8(out).unwrap();
    let gpu_line = text.lines().find(|l| l.starts_with("GPU 0:")).unwrap();
    assert!(gpu_line.contains("PCIe 4.0 x8"), "{gpu_line}");
    assert!(gpu_line.contains("3.3 GB/s"), "{gpu_line}");
    assert!(
        text.contains(
            "GPU 0: measured host\u{2192}GPU copy 3.3 GB/s is well below this PCIe link's 15.8 GB/s \u{2014} the card may be in a chipset-connected slot, sharing lanes with an M.2 drive, or limited by a BIOS PCIe setting."
        ),
        "{text}"
    );
}

#[test]
fn hw_does_not_warn_when_measured_h2d_is_near_the_link() {
    let e = Env::new();
    e.cmd()
        .env("HYPERBURN_HW_PROFILE", fixture("rtx4060_healthy_link.json"))
        .arg("hw")
        .assert()
        .success()
        .stdout(predicate::str::contains(
            "(measured host\u{2192}GPU 14.0 GB/s)",
        ))
        .stdout(predicate::str::contains("well below").not());
}

#[test]
fn hw_without_measurements_prints_no_link_comparison() {
    let e = Env::new();
    e.cmd()
        .env("HYPERBURN_HW_PROFILE", fixture("rtx4060.json"))
        .arg("hw")
        .assert()
        .success()
        .stdout(predicate::str::contains("well below").not())
        .stdout(predicate::str::contains("measured host").not());
}

#[test]
fn min_speed_rejects_bad_values() {
    let e = Env::new();
    for bad in ["-1", "NaN", "inf"] {
        e.cmd()
            .env("HYPERBURN_HW_PROFILE", fixture("rtx4060.json"))
            .args(["recommend", "--min-speed", bad])
            .assert()
            .failure()
            .stderr(predicate::str::contains("invalid speed"));
    }
}

#[test]
fn pull_unknown_quant_of_known_model() {
    let e = Env::new();
    e.cmd()
        .args(["pull", "qwen4-35b-a3b:q8_0"])
        .assert()
        .failure()
        .stderr(predicate::str::contains("has no quant 'q8_0'"))
        .stderr(predicate::str::contains("UD-Q6_K, UD-Q5_K_M, UD-Q4_K_M"));
}

/// The ENGINE cell of the first table row (the last column).
fn first_engine_cell(e: &Env, profile: &str, extra: &[&str]) -> String {
    let out = e
        .cmd()
        .env("HYPERBURN_HW_PROFILE", fixture(profile))
        .arg("recommend")
        .args(extra)
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let text = String::from_utf8(out).unwrap();
    let row = text
        .lines()
        .find(|l| l.starts_with("qwen4-35b-a3b"))
        .unwrap_or_else(|| panic!("no row in:\n{text}"));
    row.split_whitespace().last().unwrap().to_string()
}

#[test]
fn engine_column_follows_the_gpu_backend() {
    let e = Env::new();
    assert_eq!(first_engine_cell(&e, "rtx4060.json", &[]), "qwen4exp/cuda");
    assert_eq!(
        first_engine_cell(&e, "no_gpu.json", &["--fit", "any"]),
        "qwen4exp"
    );
}

#[test]
fn unknown_config_keys_warn_once_and_commands_still_succeed() {
    let e = Env::new();
    fs::create_dir_all(&e.home).unwrap();
    fs::write(
        e.home.join("config.toml"),
        "[recommend]\nquantt = \"q4_k_m\"\n",
    )
    .unwrap();
    let out = e
        .cmd()
        .env("HYPERBURN_HW_PROFILE", fixture("rtx4060.json"))
        .arg("recommend")
        .assert()
        .success()
        .stderr(predicate::str::contains("warning:"))
        .get_output()
        .stderr
        .clone();
    let stderr = String::from_utf8(out).unwrap();
    assert_eq!(stderr.matches("recommend.quantt").count(), 1, "{stderr}");
    assert!(stderr.contains("unknown key 'recommend.quantt' ignored"));
    e.cmd().args(["config", "path"]).assert().success();
}

#[test]
fn config_set_warns_that_unknown_keys_are_removed() {
    let e = Env::new();
    fs::create_dir_all(&e.home).unwrap();
    let file = e.home.join("config.toml");
    fs::write(&file, "[recommend]\nquantt = \"q4_k_m\"\n").unwrap();
    let out = e
        .cmd()
        .args(["config", "set", "recommend.quant", "q4_k_m"])
        .assert()
        .success()
        .get_output()
        .stderr
        .clone();
    let stderr = String::from_utf8(out).unwrap();
    assert!(
        stderr.contains("unknown key 'recommend.quantt' will be removed when the file is saved"),
        "{stderr}"
    );
    assert!(!fs::read_to_string(&file).unwrap().contains("quantt"));
}

#[test]
fn config_save_is_atomic() {
    let e = Env::new();
    e.cmd()
        .args(["config", "set", "recommend.family", "qwen4"])
        .assert()
        .success();
    e.cmd()
        .args(["config", "set", "recommend.family", "qwen5"])
        .assert()
        .success();
    assert!(e.home.join("config.toml").is_file());
    let leftovers: Vec<_> = fs::read_dir(&e.home)
        .unwrap()
        .map(|f| f.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|n| n.starts_with("config.toml.") && n.ends_with(".tmp"))
        .collect();
    assert!(leftovers.is_empty(), "{leftovers:?}");
}

#[test]
fn config_set_stores_absolute_paths() {
    let e = Env::new();
    let cwd = e.empty_dir("cwd");
    e.cmd()
        .current_dir(&cwd)
        .args(["config", "set", "paths.models_dir", "rel/dir"])
        .assert()
        .success();
    let out = e
        .cmd()
        .args(["config", "get", "paths.models_dir"])
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let got = String::from_utf8(out).unwrap();
    let got = got.trim();
    assert!(Path::new(got).is_absolute(), "{got}");
    assert!(
        got.ends_with("rel/dir") || got.ends_with("rel\\dir"),
        "{got}"
    );

    // Every entry of a list is made absolute, and `none` still clears.
    e.cmd()
        .current_dir(&cwd)
        .args(["config", "set", "paths.lmstudio_dirs", "a, b/c"])
        .assert()
        .success();
    let out = e
        .cmd()
        .args(["config", "get", "paths.lmstudio_dirs"])
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let got = String::from_utf8(out).unwrap();
    for p in got.trim().split(',') {
        assert!(Path::new(p).is_absolute(), "{p}");
    }
    e.cmd()
        .args(["config", "set", "paths.lmstudio_dirs", "none"])
        .assert()
        .success();
    e.cmd()
        .args(["config", "get", "paths.lmstudio_dirs"])
        .assert()
        .stdout("none\n");
}

#[test]
fn min_ctx_help_explains_it_hides_rows_that_do_not_fit() {
    let e = Env::new();
    e.cmd()
        .args(["recommend", "--help"])
        .assert()
        .success()
        .stdout(predicate::str::contains(
            "rows that don't fit have no context and are hidden by this filter",
        ));
}

#[test]
fn serve_help_lists_flags() {
    let out = Command::cargo_bin("hyperburn")
        .unwrap()
        .args(["serve", "--help"])
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let text = String::from_utf8(out).unwrap();
    for flag in ["--host", "--port", "--ctx", "--kv"] {
        assert!(text.contains(flag), "serve --help lacks {flag}:\n{text}");
    }
    for default in ["127.0.0.1", "8090", "32768", "fp16"] {
        assert!(text.contains(default), "no default {default}:\n{text}");
    }
}

#[test]
fn serve_takes_no_model_argument() {
    Command::cargo_bin("hyperburn")
        .unwrap()
        .args(["serve", "some-model"])
        .assert()
        .failure();
}

/// 192.0.2.1 (TEST-NET-1) is on no interface, so the bind fails after the warning.
#[test]
fn serve_warns_when_the_host_is_not_loopback() {
    let e = Env::new();
    e.isolate_model_roots("");
    e.cmd()
        .args(["serve", "--host", "192.0.2.1", "--port", "0"])
        .timeout(std::time::Duration::from_secs(60))
        .assert()
        .failure()
        .stderr(predicate::str::contains(
            "warning: --host 192.0.2.1 is not a loopback address",
        ));
}

#[test]
fn bench_unknown_model_errors_with_hint() {
    let e = Env::new();
    e.isolate_model_roots("");
    e.cmd()
        .args(["bench", "no-such-model"])
        .assert()
        .failure()
        .stderr(predicate::str::contains("unknown model `no-such-model`"))
        .stderr(predicate::str::contains("hyperburn models"));
}

#[test]
fn bench_help_lists_flags() {
    Command::cargo_bin("hyperburn")
        .unwrap()
        .args(["bench", "--help"])
        .assert()
        .success()
        .stdout(predicate::str::contains("--suite"))
        .stdout(predicate::str::contains("--text"))
        .stdout(predicate::str::contains("--reps"))
        .stdout(predicate::str::contains("--output"))
        .stdout(predicate::str::contains("--untuned"))
        .stdout(predicate::str::contains("--set"))
        .stdout(predicate::str::contains("its text repeats itself"));
}

#[test]
fn bench_refuses_a_setting_that_is_not_a_number() {
    let e = Env::new();
    e.cmd()
        .args(["bench", "m", "--set", "cpu_threads"])
        .assert()
        .failure()
        .stderr(predicate::str::contains("expected NAME=NUMBER"));
}

/// Both are said before a model is looked for.
#[test]
fn bench_reads_a_text_only_where_the_prompts_come_from_one() {
    let e = Env::new();
    e.isolate_model_roots("");
    let text = e.empty_dir("texts").join("notes.txt");
    let run = |suite: &str| {
        let mut cmd = e.cmd();
        cmd.args(["bench", "no-such-model", "--suite", suite, "--text"])
            .arg(&text);
        cmd.assert().failure()
    };
    run("agent").stderr(predicate::str::contains("notes.txt"));
    fs::write(&text, "a text").unwrap();
    for suite in ["coding", "edit"] {
        run(suite).stderr(predicate::str::contains("`agent`, `session` and `long`"));
    }
    for suite in ["agent", "session", "long"] {
        run(suite).stderr(predicate::str::contains("unknown model"));
    }
    fs::write(&text, b"not UTF-8: \xff").unwrap();
    run("agent")
        .stderr(predicate::str::contains("notes.txt"))
        .stderr(predicate::str::contains("valid UTF-8"));
}

/// Loading a model may take long, and its tokenizer alone tells how many tokens a text has.
#[test]
fn bench_says_that_a_text_is_too_short_before_it_loads_the_model() {
    let e = Env::new();
    e.isolate_model_roots("");
    let gguf = e.empty_dir("toy").join("toy.gguf");
    // Two special tokens, and one for each byte: the character that stands for it in such a vocabulary.
    let bytes = ('!'..='~')
        .chain('\u{a1}'..='\u{ac}')
        .chain('\u{ae}'..='\u{143}');
    let tokens: Vec<_> = ["<|im_start|>", "<|im_end|>"]
        .map(String::from)
        .into_iter()
        .chain(bytes.map(String::from))
        .map(Value::String)
        .collect();
    let types = (0..tokens.len()).map(|i| Value::I32(if i < 2 { 3 } else { 1 }));
    let template =
        "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}";
    let toy = GgufBuilder::new()
        .kv("general.architecture", Value::String("toy".into()))
        .kv("tokenizer.ggml.model", Value::String("gpt2".into()))
        .kv("tokenizer.ggml.pre", Value::String("qwen35".into()))
        .kv("tokenizer.ggml.token_type", Value::Array(types.collect()))
        .kv("tokenizer.ggml.tokens", Value::Array(tokens))
        .kv("tokenizer.ggml.merges", Value::Array(vec![]))
        .kv("tokenizer.ggml.eos_token_id", Value::U32(1))
        .kv("tokenizer.chat_template", Value::String(template.into()));
    fs::write(&gguf, toy.build()).unwrap();
    let text = e.empty_dir("texts").join("notes.txt");
    fs::write(&text, "a text").unwrap();
    // `<|im_start|>user`, a newline, the text, `<|im_end|>` and a newline: 14 tokens. `long` takes what the context
    // has room for.
    for (suite, ctx, needed) in [
        ("agent", "8192", 7044),
        ("session", "32768", 17198),
        ("long", "512", 320),
        ("long", "32768", 32000),
    ] {
        e.cmd()
            .arg("bench")
            .arg(&gguf)
            .args(["--suite", suite, "--ctx", ctx, "--text"])
            .arg(&text)
            .assert()
            .failure()
            .stdout(predicate::str::contains("loaded in").not())
            .stderr(predicate::str::contains(format!(
                "the text has 14 tokens, and the suite needs {needed}"
            )));
    }
}

/// An engine that has nothing to tune: the command says so, succeeds, and stores nothing.
#[test]
fn tune_says_when_there_is_nothing_to_tune() {
    let e = Env::new();
    e.isolate_model_roots("");
    let gguf = e.empty_dir("toy").join("toy.gguf");
    let toy = GgufBuilder::new().kv("general.architecture", Value::String("toy".into()));
    fs::write(&gguf, toy.build()).unwrap();
    e.cmd()
        .arg("tune")
        .arg(&gguf)
        .assert()
        .success()
        .stdout(predicate::str::contains("Nothing to tune"));
    assert!(!e.home.join("tune").exists());
}

#[test]
fn tune_unknown_model_errors_with_hint() {
    let e = Env::new();
    e.isolate_model_roots("");
    e.cmd()
        .args(["tune", "no-such-model"])
        .assert()
        .failure()
        .stderr(predicate::str::contains("unknown model `no-such-model`"));
}

// ------------------------------------------------------------------------------- hyperburn connect

/// An `Env` plus a home for agent configs whose path has a space and a non-ASCII letter.
fn connect_env() -> (Env, PathBuf) {
    let e = Env::new();
    e.isolate_model_roots("");
    let home = e.tmp.path().join("agent Hé");
    fs::create_dir_all(&home).unwrap();
    (e, home)
}

fn connect(e: &Env, home: &Path, args: &[&str]) -> assert_cmd::assert::Assert {
    e.cmd()
        .env("HYPERBURN_AGENT_HOME", home)
        .env_remove("XDG_CONFIG_HOME")
        .env_remove("CLAUDE_CONFIG_DIR")
        .env_remove("CODEX_HOME")
        .env_remove("T3CODE_HOME")
        .arg("connect")
        .args(args)
        .assert()
}

fn stderr(a: &assert_cmd::assert::Assert) -> String {
    String::from_utf8_lossy(&a.get_output().stderr).into_owned()
}

fn stdout(a: &assert_cmd::assert::Assert) -> String {
    String::from_utf8_lossy(&a.get_output().stdout).into_owned()
}

#[test]
fn connect_opencode_writes_three_files_and_undo_removes_them() {
    let (e, home) = connect_env();
    let a = connect(&e, &home, &["opencode", "--model", "qwen35-9b:q4_k_m"]).success();
    let out = stdout(&a);
    let conf = home.join(".config/opencode");
    for f in ["opencode.json", "agents/hyperburn-coder.md", "AGENTS.md"] {
        assert!(conf.join(f).is_file(), "{f} missing");
    }
    assert_eq!(out.matches('✓').count(), 3, "{out}");
    assert!(out.contains("hyperburn connect opencode --undo"), "{out}");
    let json = fs::read_to_string(conf.join("opencode.json")).unwrap();
    assert!(
        json.contains("\"baseURL\": \"http://127.0.0.1:8090/v1\""),
        "{json}"
    );
    connect(&e, &home, &["opencode", "--undo"]).success();
    for f in ["opencode.json", "agents/hyperburn-coder.md", "AGENTS.md"] {
        assert!(!conf.join(f).exists(), "{f} still there");
    }
    assert!(!e.home.join("connect").join("opencode").exists());
}

#[test]
fn connect_undo_jsonc_roundtrip() {
    let (e, home) = connect_env();
    let conf = home.join(".config/opencode");
    fs::create_dir_all(&conf).unwrap();
    let jsonc = "{\n  // my settings\n  \"theme\": \"dark\", /* keep */\n}\n";
    fs::write(conf.join("opencode.jsonc"), jsonc).unwrap();
    fs::write(conf.join("AGENTS.md"), "# My rules\r\nBe brief.").unwrap();
    connect(&e, &home, &["opencode", "--model", "m"]).success();
    let during = fs::read_to_string(conf.join("opencode.jsonc")).unwrap();
    assert!(
        during.contains("// my settings") && during.contains("\"hyperburn\""),
        "{during}"
    );
    assert!(!conf.join("opencode.json").exists());
    connect(&e, &home, &["opencode", "--undo"]).success();
    assert_eq!(
        fs::read_to_string(conf.join("opencode.jsonc")).unwrap(),
        jsonc
    );
    assert_eq!(
        fs::read(conf.join("AGENTS.md")).unwrap(),
        b"# My rules\r\nBe brief."
    );
}

#[test]
fn connect_twice_says_already_connected() {
    let (e, home) = connect_env();
    connect(&e, &home, &["opencode", "--model", "m"]).success();
    let a = connect(&e, &home, &["opencode", "--model", "m"]).success();
    assert!(stdout(&a).contains("already connected"), "{}", stdout(&a));
}

#[test]
fn connect_conflict_exits_1_and_names_force() {
    let (e, home) = connect_env();
    let agents = home.join(".config/opencode/agents");
    fs::create_dir_all(&agents).unwrap();
    fs::write(agents.join("hyperburn-coder.md"), "mine\n").unwrap();
    connect(&e, &home, &["opencode", "--model", "m"])
        .failure()
        .code(1)
        .stderr(
            predicate::str::contains("hyperburn-coder.md").and(predicate::str::contains("--force")),
        );
    assert_eq!(
        fs::read_to_string(agents.join("hyperburn-coder.md")).unwrap(),
        "mine\n"
    );
    connect(&e, &home, &["opencode", "--model", "m", "--force"]).success();
    connect(&e, &home, &["opencode", "--undo"]).success();
    assert_eq!(
        fs::read_to_string(agents.join("hyperburn-coder.md")).unwrap(),
        "mine\n"
    );
}

#[test]
fn connect_without_a_model_says_what_to_do() {
    let (e, home) = connect_env();
    connect(&e, &home, &["opencode"]).failure().code(1).stderr(
        predicate::str::contains("hyperburn pull").and(predicate::str::contains("--model")),
    );
    assert!(!home.join(".config").exists());
}

#[test]
fn connect_status_lists_opencode() {
    let (e, home) = connect_env();
    let before = stdout(&connect(&e, &home, &["--status"]).success());
    assert!(
        before.contains("opencode") && before.contains("not connected"),
        "{before}"
    );
    connect(
        &e,
        &home,
        &["opencode", "--model", "qwen35-9b:q4_k_m", "--port", "1"],
    )
    .success();
    let after = stdout(&connect(&e, &home, &["--status"]).success());
    let row = after
        .lines()
        .find(|l| l.starts_with("opencode"))
        .unwrap_or_else(|| panic!("{after}"));
    for cell in ["user", "qwen35-9b:q4_k_m", "32768", "down"] {
        assert!(row.contains(cell), "{cell} not in {row}");
    }
    assert!(row.split_whitespace().any(|c| c == "1"), "{row}");
}

#[test]
fn connect_uses_serve_config_defaults() {
    let (e, home) = connect_env();
    e.cmd()
        .args(["config", "set", "serve.port", "8123"])
        .assert()
        .success();
    e.cmd()
        .args(["config", "set", "serve.ctx", "80K"])
        .assert()
        .success();
    e.cmd()
        .args(["config", "set", "serve.kv", "kv8"])
        .assert()
        .success();
    e.cmd()
        .args(["config", "get", "serve.kv"])
        .assert()
        .success()
        .stdout("kv8\n");
    e.cmd()
        .args(["config", "set", "serve.kv", "kv3"])
        .assert()
        .failure();
    connect(&e, &home, &["opencode", "--model", "m"]).success();
    let json = fs::read_to_string(home.join(".config/opencode/opencode.json")).unwrap();
    assert!(json.contains("127.0.0.1:8123/v1"), "{json}");
    assert!(json.contains("\"context\": 81920"), "{json}");
}

#[test]
fn connect_project_scope_writes_into_the_current_dir() {
    let (e, home) = connect_env();
    let proj = e.empty_dir("my proj");
    e.cmd()
        .env("HYPERBURN_AGENT_HOME", &home)
        .env_remove("XDG_CONFIG_HOME")
        .current_dir(&proj)
        .args(["connect", "opencode", "--model", "m", "--project"])
        .assert()
        .success();
    assert!(proj.join("opencode.json").is_file());
    assert!(proj.join(".opencode/agents/hyperburn-coder.md").is_file());
    assert!(!home.join(".config").exists());
    e.cmd()
        .env("HYPERBURN_AGENT_HOME", &home)
        .env_remove("XDG_CONFIG_HOME")
        .current_dir(&proj)
        .args(["connect", "opencode", "--undo", "--project"])
        .assert()
        .success();
    assert!(!proj.join("opencode.json").exists());
}

#[test]
fn undo_when_not_connected_exits_1() {
    let (e, home) = connect_env();
    connect(&e, &home, &["opencode", "--undo"])
        .failure()
        .code(1)
        .stderr(predicate::str::contains("opencode is not connected"));
}

#[test]
fn connect_follows_xdg_config_home() {
    let (e, home) = connect_env();
    let xdg = e.empty_dir("xdg cfg");
    e.cmd()
        .env("HYPERBURN_AGENT_HOME", &home)
        .env("XDG_CONFIG_HOME", &xdg)
        .args(["connect", "opencode", "--model", "m"])
        .assert()
        .success();
    assert!(xdg.join("opencode/opencode.json").is_file());
    assert!(xdg.join("opencode/agents/hyperburn-coder.md").is_file());
    assert!(!home.join(".config").exists());
}

#[test]
fn connect_refuses_a_context_too_small_for_the_coder() {
    let (e, home) = connect_env();
    connect(&e, &home, &["opencode", "--model", "m", "--ctx", "0"])
        .failure()
        .stderr(predicate::str::contains("too small"));
    assert!(!home.join(".config").exists());
}

#[test]
fn connect_claude_code_writes_three_files_and_undo_restores() {
    let (e, home) = connect_env();
    let a = connect(
        &e,
        &home,
        &["claude-code", "--model", "qwen35-9b:q4_k_m", "--yes"],
    )
    .success();
    let (out, err) = (stdout(&a), stderr(&a));
    let claude = home.join(".claude");
    for f in ["settings.json", "agents/hyperburn-coder.md", "CLAUDE.md"] {
        assert!(claude.join(f).is_file(), "{f} missing");
    }
    assert_eq!(out.matches('✓').count(), 3, "{out}");
    assert!(
        out.contains("hyperburn connect claude-code --undo"),
        "{out}"
    );
    assert!(out.contains("pass through to Anthropic unchanged"), "{out}");
    assert!(err.contains("settings sync"), "{err}");
    assert!(err.contains("remote control"), "{err}");
    let settings: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(claude.join("settings.json")).unwrap()).unwrap();
    assert_eq!(
        settings,
        serde_json::json!({"env": {"ANTHROPIC_BASE_URL": "http://127.0.0.1:8090",
                                   "CLAUDE_CODE_MAX_CONTEXT_TOKENS": "32768"}})
    );
    let agent = fs::read_to_string(claude.join("agents/hyperburn-coder.md")).unwrap();
    assert!(agent.contains("\nmodel: \"qwen35-9b:q4_k_m\"\n"), "{agent}");
    connect(&e, &home, &["claude-code", "--undo"]).success();
    for f in ["settings.json", "agents/hyperburn-coder.md", "CLAUDE.md"] {
        assert!(!claude.join(f).exists(), "{f} still there");
    }
}

#[test]
fn connect_claude_code_keeps_existing_settings() {
    let (e, home) = connect_env();
    let claude = home.join(".claude");
    fs::create_dir_all(&claude).unwrap();
    let mine = "{\n  \"env\": {\n    \"MY_VAR\": \"1\"\n  },\n  \"permissions\": {\"allow\": [\"Bash(ls:*)\"]},\n  \
                \"hooks\": {\"Stop\": [{\"hooks\": [{\"type\": \"command\", \"command\": \"echo hi\"}]}]}\n}\n";
    fs::write(claude.join("settings.json"), mine).unwrap();
    fs::write(claude.join("CLAUDE.md"), "# Mine\r\nBe brief.").unwrap();
    connect(&e, &home, &["claude-code", "--model", "m", "--yes"]).success();
    let during: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(claude.join("settings.json")).unwrap()).unwrap();
    let before: serde_json::Value = serde_json::from_str(mine).unwrap();
    assert_eq!(during["env"]["MY_VAR"], "1");
    assert_eq!(during["env"]["ANTHROPIC_BASE_URL"], "http://127.0.0.1:8090");
    assert_eq!(during["permissions"], before["permissions"]);
    assert_eq!(during["hooks"], before["hooks"]);
    assert_eq!(during["env"].as_object().unwrap().len(), 3);
    connect(&e, &home, &["claude-code", "--undo"]).success();
    assert_eq!(
        fs::read_to_string(claude.join("settings.json")).unwrap(),
        mine
    );
    assert_eq!(
        fs::read(claude.join("CLAUDE.md")).unwrap(),
        b"# Mine\r\nBe brief."
    );
}

#[test]
fn connect_claude_code_refuses_a_foreign_base_url() {
    let (e, home) = connect_env();
    let claude = home.join(".claude");
    fs::create_dir_all(&claude).unwrap();
    let mine = r#"{"env": {"ANTHROPIC_BASE_URL": "https://llm.corp.example"}}"#;
    fs::write(claude.join("settings.json"), mine).unwrap();
    connect(&e, &home, &["claude-code", "--model", "m", "--yes"])
        .failure()
        .code(1)
        .stderr(
            predicate::str::contains("--force")
                .and(predicate::str::contains("connect.anthropic_upstream"))
                .and(predicate::str::contains("ANTHROPIC_BASE_URL")),
        );
    assert_eq!(
        fs::read_to_string(claude.join("settings.json")).unwrap(),
        mine
    );
    assert!(!claude.join("agents").exists());
}

#[test]
fn connect_claude_code_without_a_terminal_needs_yes() {
    let (e, home) = connect_env();
    connect(&e, &home, &["claude-code", "--model", "m"])
        .failure()
        .code(1)
        .stderr(
            predicate::str::contains("settings sync")
                .and(predicate::str::contains("remote control"))
                .and(predicate::str::contains("--yes")),
        );
    assert!(!home.join(".claude").exists());
}

#[test]
fn accept_feature_loss_skips_the_question() {
    let (e, home) = connect_env();
    e.cmd()
        .args(["config", "set", "connect.accept_feature_loss", "true"])
        .assert()
        .success();
    let a = connect(&e, &home, &["claude-code", "--model", "m"]).success();
    let err = stderr(&a);
    assert!(err.contains("settings sync"), "{err}");
    assert!(err.contains("remote control"), "{err}");
    assert!(!err.contains("Continue without them?"), "{err}");
    assert!(home.join(".claude/settings.json").is_file());
}

#[test]
fn connect_claude_code_follows_claude_config_dir() {
    let (e, home) = connect_env();
    let dir = e.empty_dir("claude cfg");
    e.cmd()
        .env("HYPERBURN_AGENT_HOME", &home)
        .env_remove("XDG_CONFIG_HOME")
        .env("CLAUDE_CONFIG_DIR", &dir)
        .args(["connect", "claude-code", "--model", "m", "--yes"])
        .assert()
        .success();
    assert!(dir.join("settings.json").is_file());
    assert!(dir.join("agents/hyperburn-coder.md").is_file());
    assert!(dir.join("CLAUDE.md").is_file());
    assert!(!home.join(".claude").exists());
}

#[test]
fn status_lists_both_agents() {
    let (e, home) = connect_env();
    let before = stdout(&connect(&e, &home, &["--status"]).success());
    for agent in ["opencode", "claude-code"] {
        let row = before
            .lines()
            .find(|l| l.starts_with(agent))
            .unwrap_or_else(|| panic!("{before}"));
        assert!(row.contains("not connected"), "{row}");
    }
    connect(
        &e,
        &home,
        &["claude-code", "--model", "m", "--yes", "--port", "1"],
    )
    .success();
    let after = stdout(&connect(&e, &home, &["--status"]).success());
    let row = after
        .lines()
        .find(|l| l.starts_with("claude-code"))
        .unwrap_or_else(|| panic!("{after}"));
    assert!(row.contains("user") && row.contains(" m "), "{row}");
    assert!(
        after
            .lines()
            .any(|l| l.starts_with("opencode") && l.contains("not connected")),
        "{after}"
    );
}

#[test]
fn serve_reads_a_context_with_a_suffix() {
    let e = Env::new();
    e.cmd()
        .args(["serve", "--ctx", "80Q", "--port", "1"])
        .assert()
        .failure()
        .stderr(predicate::str::contains("invalid context length"));
}

#[test]
fn connect_claude_code_reconnect_omits_restart_hint() {
    let (e, home) = connect_env();
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port().to_string();
    let first = stdout(
        &connect(
            &e,
            &home,
            &["claude-code", "--model", "m1", "--port", &port, "--yes"],
        )
        .success(),
    );
    assert!(
        first.contains("restart hyperburn serve so it starts forwarding"),
        "{first}"
    );
    let second = stdout(
        &connect(
            &e,
            &home,
            &["claude-code", "--model", "m2", "--port", &port, "--yes"],
        )
        .success(),
    );
    assert!(
        !second.contains("restart hyperburn serve"),
        "reconnect should not ask to restart serve: {second}"
    );
    drop(listener);
}

#[test]
fn usage_table_and_json() {
    let e = Env::new();
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs();
    let lines = [
        serde_json::json!({
            "ts": now - 60,
            "agent": "claude-code",
            "model": "qwen35-9b:q4_k_m",
            "served": "local",
            "input": 10_000,
            "cache_read": 50_000,
            "cache_write": 0,
            "output": 4_200
        }),
        serde_json::json!({
            "ts": now - 30,
            "agent": "claude-code",
            "model": "claude-opus-5-5",
            "served": "upstream",
            "input": 500,
            "cache_read": 20_000,
            "cache_write": 1_500,
            "output": 800
        }),
        serde_json::json!({
            "ts": now - 20,
            "agent": "claude-code",
            "model": "claude-sonnet-5-5",
            "served": "upstream",
            "input": 100,
            "cache_read": 1_000,
            "cache_write": 200,
            "output": 50
        }),
        serde_json::json!({
            "ts": now - 10,
            "agent": "opencode",
            "model": "qwen35-9b:q4_k_m",
            "served": "local",
            "input": 3_000,
            "cache_read": 1_000,
            "cache_write": 0,
            "output": 900
        }),
    ]
    .iter()
    .map(|v| v.to_string())
    .collect::<Vec<_>>()
    .join("\n");
    fs::create_dir_all(&e.home).unwrap();
    fs::write(e.home.join("usage.jsonl"), format!("{lines}\n")).unwrap();

    let out = stdout(&e.cmd().args(["usage", "--since", "1h"]).assert().success());
    let header = out.lines().next().unwrap();
    for col in [
        "AGENT",
        "LOCAL OUT",
        "LOCAL IN",
        "LOCAL CACHED",
        "FRONTIER OUT",
        "FRONTIER IN",
        "FRONTIER CACHED",
    ] {
        assert!(header.contains(col), "missing {col} in {header}");
    }
    let cc_row = out
        .lines()
        .find(|l| l.starts_with("claude-code"))
        .unwrap_or_else(|| panic!("{out}"));
    let cc_cells: Vec<&str> = cc_row.split_whitespace().collect();
    assert_eq!(
        cc_cells,
        [
            "claude-code",
            "4,200",
            "10,000",
            "50,000",
            "850",
            "2,300",
            "21,000"
        ]
    );
    let oc_row = out
        .lines()
        .find(|l| l.starts_with("opencode"))
        .unwrap_or_else(|| panic!("{out}"));
    let oc_cells: Vec<&str> = oc_row.split_whitespace().collect();
    assert_eq!(
        oc_cells,
        ["opencode", "900", "3,000", "1,000", "-", "-", "-"]
    );

    let raw_json = stdout(
        &e.cmd()
            .args(["usage", "--since", "1h", "--json"])
            .assert()
            .success(),
    );
    let parsed: serde_json::Value = serde_json::from_str(&raw_json).unwrap();
    let arr = parsed.as_array().unwrap();
    assert_eq!(arr.len(), 2);
    assert_eq!(arr[0]["agent"], "claude-code");
    assert_eq!(arr[0]["local"]["output"], 4_200);
    assert_eq!(arr[0]["frontier"]["output"], 850);
    assert_eq!(arr[0]["frontier"]["input"], 600);
    assert_eq!(arr[0]["frontier"]["cache_write"], 1_700);
    assert_eq!(arr[0]["frontier"]["cache_read"], 21_000);
    assert_eq!(arr[1]["agent"], "opencode");
    assert!(arr[1]["frontier"].is_null());

    let by_model = stdout(&e.cmd().args(["usage", "--models"]).assert().success());
    assert!(by_model.lines().next().unwrap().contains("MODEL"));
    assert_eq!(by_model.lines().count(), 5); // header + 3 claude-code models + 1 opencode model
    assert!(by_model.contains("claude-opus-5-5"));
    assert!(by_model.contains("claude-sonnet-5-5"));
}

#[test]
fn connect_opencode_sends_the_agent_header() {
    let (e, home) = connect_env();
    connect(&e, &home, &["opencode", "--model", "m"]).success();
    let path = home.join(".config/opencode/opencode.json");
    let v: serde_json::Value = serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
    assert_eq!(
        v["provider"]["hyperburn"]["options"]["headers"],
        serde_json::json!({"X-Hyperburn-Agent": "opencode"})
    );
    connect(&e, &home, &["opencode", "--undo"]).success();
    assert!(!path.exists());
}

#[test]
fn usage_with_no_log_says_so() {
    let e = Env::new();
    let out = stdout(&e.cmd().args(["usage"]).assert().success());
    assert_eq!(out.trim(), "no usage recorded");
    let since_out = stdout(&e.cmd().args(["usage", "--since", "7d"]).assert().success());
    assert_eq!(since_out.trim(), "no usage recorded in the last 7d");
    let json_out = stdout(&e.cmd().args(["usage", "--json"]).assert().success());
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&json_out).unwrap(),
        serde_json::json!([])
    );
}

#[test]
fn usage_rejects_a_bad_since() {
    let e = Env::new();
    e.cmd()
        .args(["usage", "--since", "7y"])
        .assert()
        .failure()
        .code(2)
        .stderr(predicate::str::contains("s, m, h, d or w"));
}

#[test]
fn connect_codex_writes_provider_agent_and_block_preserving_comments() {
    let (e, home) = connect_env();
    let codex = home.join(".codex");
    fs::create_dir_all(&codex).unwrap();
    let mine = "# Personal Codex config\nmodel = \"gpt-5.2-codex\" # keep this comment\n\n[features]\nmulti_agent = true\n\n[mcp_servers.docs]\ncommand = \"npx\"\n";
    fs::write(codex.join("config.toml"), mine).unwrap();
    fs::write(codex.join("AGENTS.md"), "# Mine\nKeep diffs small.\n").unwrap();

    let a = connect(&e, &home, &["codex", "--model", "qwen35-9b:q4_k_m"]).success();
    let out = stdout(&a);
    assert_eq!(out.matches('✓').count(), 3, "{out}");
    assert!(out.contains("hyperburn connect codex --undo"), "{out}");
    assert!(
        out.contains("https://chatgpt.com/backend-api/codex"),
        "{out}"
    );

    let cfg_text = fs::read_to_string(codex.join("config.toml")).unwrap();
    assert!(cfg_text.contains("# Personal Codex config"), "{cfg_text}");
    assert!(cfg_text.contains("# keep this comment"), "{cfg_text}");
    let parsed: toml::Value = toml::from_str(&cfg_text).unwrap();
    assert_eq!(parsed["model"].as_str(), Some("gpt-5.2-codex"));
    assert_eq!(parsed["model_provider"].as_str(), Some("hyperburn"));
    assert_eq!(parsed["features"]["multi_agent"].as_bool(), Some(true));
    assert_eq!(
        parsed["mcp_servers"]["docs"]["command"].as_str(),
        Some("npx")
    );
    let prov = &parsed["model_providers"]["hyperburn"];
    assert_eq!(prov["name"].as_str(), Some("Hyperburn"));
    assert_eq!(
        prov["base_url"].as_str(),
        Some("http://127.0.0.1:8090/codex")
    );
    assert_eq!(prov["wire_api"].as_str(), Some("responses"));
    assert_eq!(prov["requires_openai_auth"].as_bool(), Some(true));
    assert_eq!(prov["supports_websockets"].as_bool(), Some(false));

    let agent_text = fs::read_to_string(codex.join("agents/hyperburn-coder.toml")).unwrap();
    let agent: toml::Value = toml::from_str(&agent_text).unwrap();
    assert_eq!(agent["name"].as_str(), Some("hyperburn-coder"));
    assert_eq!(agent["model"].as_str(), Some("qwen35-9b:q4_k_m"));
    assert!(
        agent["developer_instructions"]
            .as_str()
            .unwrap()
            .contains("hyperburn-coder")
    );

    let agents_md = fs::read_to_string(codex.join("AGENTS.md")).unwrap();
    assert!(
        agents_md.contains("# Mine\nKeep diffs small."),
        "{agents_md}"
    );
    assert!(
        agents_md.contains("<!-- hyperburn-connect:begin codex -->")
            && agents_md.contains("<!-- hyperburn-connect:end codex -->"),
        "{agents_md}"
    );
}

#[test]
fn connect_codex_undo_is_byte_identical() {
    // 1. Pre-existing config.toml (with CRLF and comments) + AGENTS.md.
    let (e, home) = connect_env();
    let codex = home.join(".codex");
    fs::create_dir_all(&codex).unwrap();
    let orig_cfg = b"# Mine\r\nmodel_provider = \"openai\"\r\n\r\n[features]\r\nx = 1\r\n";
    let orig_md = b"# Notes\r\nBe careful.";
    fs::write(codex.join("config.toml"), orig_cfg).unwrap();
    fs::write(codex.join("AGENTS.md"), orig_md).unwrap();

    connect(&e, &home, &["codex", "--model", "m"]).success();
    connect(&e, &home, &["codex", "--undo"]).success();
    assert_eq!(fs::read(codex.join("config.toml")).unwrap(), orig_cfg);
    assert_eq!(fs::read(codex.join("AGENTS.md")).unwrap(), orig_md);
    assert!(!codex.join("agents/hyperburn-coder.toml").exists());

    // 2. Clean home where no files existed before connect.
    let (e2, home2) = connect_env();
    let codex2 = home2.join(".codex");
    connect(&e2, &home2, &["codex", "--model", "m"]).success();
    assert!(codex2.join("config.toml").is_file());
    assert!(codex2.join("agents/hyperburn-coder.toml").is_file());
    assert!(codex2.join("AGENTS.md").is_file());
    connect(&e2, &home2, &["codex", "--undo"]).success();
    assert!(!codex2.join("config.toml").exists());
    assert!(!codex2.join("agents/hyperburn-coder.toml").exists());
    assert!(!codex2.join("AGENTS.md").exists());
}

#[test]
fn connect_codex_refuses_foreign_model_provider_naming_codex_upstream() {
    let (e, home) = connect_env();
    let codex = home.join(".codex");
    fs::create_dir_all(&codex).unwrap();
    let mine = "model_provider = \"corp-gateway\"\n\n[model_providers.corp-gateway]\nbase_url = \"https://llm.corp.example/v1\"\n";
    fs::write(codex.join("config.toml"), mine).unwrap();

    connect(&e, &home, &["codex", "--model", "m"])
        .failure()
        .code(1)
        .stderr(
            predicate::str::contains("--force")
                .and(predicate::str::contains("connect.codex_upstream"))
                .and(predicate::str::contains("model_provider")),
        );
    assert_eq!(fs::read_to_string(codex.join("config.toml")).unwrap(), mine);
    assert!(!codex.join("agents").exists());

    // --force overwrites, and --undo restores byte-identically.
    connect(&e, &home, &["codex", "--model", "m", "--force"]).success();
    let after: toml::Value =
        toml::from_str(&fs::read_to_string(codex.join("config.toml")).unwrap()).unwrap();
    assert_eq!(after["model_provider"].as_str(), Some("hyperburn"));
    connect(&e, &home, &["codex", "--undo"]).success();
    assert_eq!(fs::read_to_string(codex.join("config.toml")).unwrap(), mine);
}

#[test]
fn connect_codex_api_key_flag_selects_openai_api_upstream() {
    let (e, home) = connect_env();
    let a = connect(&e, &home, &["codex", "--model", "m", "--api-key"]).success();
    let out = stdout(&a);
    assert!(out.contains("https://api.openai.com/v1"), "{out}");

    // Manifest records the OpenAI API upstream so `hyperburn serve` selects it automatically.
    let manifest: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(e.home.join("connect/codex/manifest.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(
        manifest["meta"]["upstream"].as_str(),
        Some("https://api.openai.com/v1")
    );

    // CODEX_HOME override is also respected.
    let (e2, home2) = connect_env();
    let custom = e2.empty_dir("codex cfg");
    e2.cmd()
        .env("HYPERBURN_AGENT_HOME", &home2)
        .env_remove("XDG_CONFIG_HOME")
        .env_remove("CLAUDE_CONFIG_DIR")
        .env("CODEX_HOME", &custom)
        .args(["connect", "codex", "--model", "m", "--api-key"])
        .assert()
        .success();
    assert!(custom.join("config.toml").is_file());
    assert!(custom.join("agents/hyperburn-coder.toml").is_file());
    assert!(custom.join("AGENTS.md").is_file());
    assert!(!home2.join(".codex").exists());
}

#[test]
fn connect_codex_project_writes_project_agent_and_agents_md() {
    let (e, home) = connect_env();
    let proj = e.empty_dir("my repo");
    e.cmd()
        .current_dir(&proj)
        .env("HYPERBURN_AGENT_HOME", &home)
        .env_remove("XDG_CONFIG_HOME")
        .env_remove("CLAUDE_CONFIG_DIR")
        .env_remove("CODEX_HOME")
        .args(["connect", "codex", "--model", "m", "--project"])
        .assert()
        .success();

    // User-level config.toml holds model_providers.hyperburn (Codex ignores model_provider in project config).
    assert!(home.join(".codex/config.toml").is_file());
    assert!(!proj.join(".codex/config.toml").exists());
    // Agent and AGENTS.md are project-local.
    assert!(proj.join(".codex/agents/hyperburn-coder.toml").is_file());
    assert!(proj.join("AGENTS.md").is_file());
    assert!(!home.join(".codex/agents/hyperburn-coder.toml").exists());
    assert!(!home.join(".codex/AGENTS.md").exists());

    // Undo restores everything cleanly.
    e.cmd()
        .current_dir(&proj)
        .env("HYPERBURN_AGENT_HOME", &home)
        .env_remove("XDG_CONFIG_HOME")
        .env_remove("CLAUDE_CONFIG_DIR")
        .env_remove("CODEX_HOME")
        .args(["connect", "codex", "--project", "--undo"])
        .assert()
        .success();
    assert!(!home.join(".codex/config.toml").exists());
    assert!(!proj.join(".codex/agents/hyperburn-coder.toml").exists());
    assert!(!proj.join("AGENTS.md").exists());
}

#[test]
fn connect_status_lists_codex_alongside_claude_code_and_opencode() {
    let (e, home) = connect_env();
    let before = stdout(&connect(&e, &home, &["--status"]).success());
    for agent in ["opencode", "claude-code", "codex"] {
        let row = before
            .lines()
            .find(|l| l.starts_with(agent))
            .unwrap_or_else(|| panic!("{before}"));
        assert!(row.contains("not connected"), "{row}");
    }
    connect(&e, &home, &["codex", "--model", "m", "--port", "1"]).success();
    let after = stdout(&connect(&e, &home, &["--status"]).success());
    let row = after
        .lines()
        .find(|l| l.starts_with("codex"))
        .unwrap_or_else(|| panic!("{after}"));
    assert!(row.contains("user") && row.contains(" m "), "{row}");
    assert!(
        after
            .lines()
            .any(|l| l.starts_with("claude-code") && l.contains("not connected")),
        "{after}"
    );
    assert!(
        after
            .lines()
            .any(|l| l.starts_with("opencode") && l.contains("not connected")),
        "{after}"
    );
}

#[test]
fn usage_reports_codex_local_and_frontier_rows() {
    let e = Env::new();
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs();
    let lines = [
        serde_json::json!({
            "ts": now - 60, "agent": "codex", "model": "gpt-5.2-codex",
            "served": "upstream", "input": 350, "cache_read": 650, "cache_write": 0, "output": 90
        }),
        serde_json::json!({
            "ts": now - 30, "agent": "codex", "model": "qwen35-9b:q4_k_m",
            "served": "local", "input": 400, "cache_read": 1200, "cache_write": 0, "output": 500
        }),
    ];
    let log: String = lines.iter().map(|v| format!("{v}\n")).collect();
    fs::create_dir_all(&e.home).unwrap();
    fs::write(e.home.join("usage.jsonl"), log).unwrap();

    let table = stdout(&e.cmd().args(["usage", "--since", "1h"]).assert().success());
    let row = table
        .lines()
        .find(|l| l.starts_with("codex"))
        .unwrap_or_else(|| panic!("{table}"));
    assert!(row.contains("500") && row.contains("90"), "{row}");

    let json_out = stdout(
        &e.cmd()
            .args(["usage", "--since", "1h", "--models", "--json"])
            .assert()
            .success(),
    );
    let parsed: serde_json::Value = serde_json::from_str(&json_out).unwrap();
    let arr = parsed.as_array().unwrap();
    assert_eq!(arr.len(), 2, "{parsed}");
    assert!(
        arr.iter().any(|r| r["agent"] == "codex"
            && r["model"] == "gpt-5.2-codex"
            && r["frontier"]["output"] == 90
            && r["frontier"]["input"] == 350
            && r["frontier"]["cache_read"] == 650),
        "{parsed}"
    );
    assert!(
        arr.iter().any(|r| r["agent"] == "codex"
            && r["model"] == "qwen35-9b:q4_k_m"
            && r["local"]["output"] == 500),
        "{parsed}"
    );
}

#[test]
fn service_help_lists_subcommands_and_hides_supervisor() {
    let e = Env::new();
    let out = stdout(&e.cmd().args(["service", "--help"]).assert().success());
    for sub in [
        "install",
        "start",
        "stop",
        "restart",
        "status",
        "logs",
        "uninstall",
    ] {
        assert!(out.contains(sub), "missing `{sub}` in:\n{out}");
    }
    assert!(
        !out.contains("_run"),
        "internal `_run` subcommand must stay hidden:\n{out}"
    );

    let install_help = stdout(
        &e.cmd()
            .args(["service", "install", "--help"])
            .assert()
            .success(),
    );
    assert!(install_help.contains("--idle-timeout"), "{install_help}");
    assert!(install_help.contains("--no-start"), "{install_help}");
    assert!(
        !install_help.contains("--host"),
        "background service must stay loopback-only:\n{install_help}"
    );

    let serve_help = stdout(&e.cmd().args(["serve", "--help"]).assert().success());
    assert!(serve_help.contains("--idle-timeout"), "{serve_help}");
}

#[test]
fn config_serve_idle_timeout_validates_and_clears() {
    let e = Env::new();
    e.cmd()
        .args(["config", "set", "serve.idle_timeout", "15M"])
        .assert()
        .success();
    let got = stdout(
        &e.cmd()
            .args(["config", "get", "serve.idle_timeout"])
            .assert()
            .success(),
    );
    assert_eq!(got.trim(), "15m");

    e.cmd()
        .args(["config", "set", "serve.idle_timeout", "0s"])
        .assert()
        .failure();
    e.cmd()
        .args(["config", "set", "serve.idle_timeout", "none"])
        .assert()
        .success();
    let cleared = stdout(
        &e.cmd()
            .args(["config", "get", "serve.idle_timeout"])
            .assert()
            .success(),
    );
    assert_eq!(cleared.trim(), "none");
}

#[test]
fn service_status_logs_and_lifecycle_when_not_installed() {
    let e = Env::new();
    // Pick an unlikely unused port so status never collides with a live dev server on 8090.
    e.cmd()
        .args(["config", "set", "serve.port", "18943"])
        .assert()
        .success();

    let status = stdout(&e.cmd().args(["service", "status"]).assert().success());
    assert!(status.contains("service:  not installed"), "{status}");
    assert!(status.contains("127.0.0.1:18943"), "{status}");

    let log_path = stdout(
        &e.cmd()
            .args(["service", "logs", "--path"])
            .assert()
            .success(),
    );
    assert_eq!(
        Path::new(log_path.trim()),
        e.home.join("logs").join("serve.log")
    );

    e.cmd()
        .args(["service", "logs"])
        .assert()
        .success()
        .stderr(predicate::str::contains("no service log yet"));

    fs::create_dir_all(e.home.join("logs")).unwrap();
    let lines: String = (1..=20).map(|i| format!("line-{i}\n")).collect();
    fs::write(e.home.join("logs").join("serve.log"), lines).unwrap();
    let tail = stdout(
        &e.cmd()
            .args(["service", "logs", "--tail", "3"])
            .assert()
            .success(),
    );
    assert_eq!(tail, "line-18\nline-19\nline-20\n");

    for action in ["start", "stop", "restart"] {
        e.cmd()
            .args(["service", action])
            .assert()
            .failure()
            .stderr(predicate::str::contains("not installed"));
    }

    let uninstall = stdout(&e.cmd().args(["service", "uninstall"]).assert().success());
    assert!(uninstall.contains("not installed"), "{uninstall}");
}

#[test]
fn connect_t3code_writes_isolated_opencode_settings_and_undo_restores() {
    let (e, home) = connect_env();
    let t3_dir = home.join(".t3").join("userdata");
    fs::create_dir_all(&t3_dir).unwrap();
    let orig_settings = "{\n  // keep my t3 comment\n  \"enablePreviewTunnel\": false\n}\n";
    fs::write(t3_dir.join("settings.json"), orig_settings).unwrap();

    let a = connect(
        &e,
        &home,
        &["t3code", "--model", "qwen4-35b-a3b:Q4_K_M", "--port", "1"],
    )
    .success();
    let out = stdout(&a);
    assert!(
        out.contains("providerInstances") || out.contains("hyperburn/qwen4-35b-a3b:Q4_K_M"),
        "{out}"
    );
    assert!(out.contains("enablePreviewTunnel"), "{out}");

    // Isolated OpenCode config is locked to enabled_providers=["hyperburn"] with timeout=false.
    let oc_path = e
        .home
        .join("profiles")
        .join("t3code")
        .join("config")
        .join("opencode")
        .join("opencode.json");
    let oc: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&oc_path).unwrap()).unwrap();
    assert_eq!(oc["enabled_providers"], serde_json::json!(["hyperburn"]));
    assert_eq!(oc["model"], "hyperburn/qwen4-35b-a3b:Q4_K_M");
    assert_eq!(oc["provider"]["hyperburn"]["options"]["timeout"], false);
    assert_eq!(
        oc["provider"]["hyperburn"]["options"]["headers"]["X-Hyperburn-Agent"],
        "t3code"
    );

    // T3 settings.json keeps the user's comment and registers providerInstances.hyperburn.
    let settings_raw = fs::read_to_string(t3_dir.join("settings.json")).unwrap();
    assert!(
        settings_raw.contains("// keep my t3 comment"),
        "{settings_raw}"
    );
    assert!(
        settings_raw.contains("\"driver\": \"opencode\""),
        "{settings_raw}"
    );
    assert!(
        settings_raw.contains("\"OPENCODE_DISABLE_MODELS_FETCH\""),
        "{settings_raw}"
    );

    // Global ~/.claude/CLAUDE.md gets the t3code delegation block without touching settings.json.
    let claude_md = fs::read_to_string(home.join(".claude").join("CLAUDE.md")).unwrap();
    assert!(claude_md.contains("delegate_task"), "{claude_md}");
    assert!(!home.join(".claude").join("settings.json").exists());

    // --status lists t3code connected.
    let status = stdout(&connect(&e, &home, &["--status"]).success());
    let row = status
        .lines()
        .find(|l| l.starts_with("t3code"))
        .unwrap_or_else(|| panic!("{status}"));
    assert!(
        row.contains("qwen4-35b-a3b:Q4_K_M") && row.contains("down"),
        "{row}"
    );

    // --undo restores settings.json byte-identically and removes generated files.
    connect(&e, &home, &["t3code", "--undo"]).success();
    assert_eq!(
        fs::read_to_string(t3_dir.join("settings.json")).unwrap(),
        orig_settings
    );
    assert!(!oc_path.exists());
    assert!(!home.join(".claude").join("CLAUDE.md").exists());
}

#[test]
fn connect_t3code_respects_t3code_home_and_min_ctx() {
    let (e, home) = connect_env();
    let custom_t3 = e.empty_dir("custom_t3");
    let run_t3 = |args: &[&str]| {
        e.cmd()
            .env("HYPERBURN_AGENT_HOME", &home)
            .env_remove("XDG_CONFIG_HOME")
            .env_remove("CLAUDE_CONFIG_DIR")
            .env_remove("CODEX_HOME")
            .env("T3CODE_HOME", &custom_t3)
            .args(args)
            .assert()
    };

    // Context below 16384 is refused for OpenCode v2's ~6K prefix; --project is refused on t3code.
    connect(&e, &home, &["t3code", "--model", "m", "--project"]).failure();
    run_t3(&["connect", "t3code", "--model", "m", "--ctx", "8192"])
        .failure()
        .stderr(predicate::str::contains("16384"));

    // Existing foreign providerInstances.hyperburn refuses without --force, succeeds with --force,
    // and --undo restores the original settings.json byte-identically.
    let ud = custom_t3.join("userdata");
    fs::create_dir_all(&ud).unwrap();
    let foreign =
        "{\n  \"providerInstances\": {\n    \"hyperburn\": { \"driver\": \"custom\" }\n  }\n}\n";
    fs::write(ud.join("settings.json"), foreign).unwrap();
    run_t3(&["connect", "t3code", "--model", "m", "--port", "1"])
        .failure()
        .stderr(predicate::str::contains("--force"));
    run_t3(&[
        "connect", "t3code", "--model", "m", "--port", "1", "--force",
    ])
    .success();
    assert!(ud.join("settings.json").is_file());
    assert!(!home.join(".t3").exists());
    run_t3(&["connect", "t3code", "--undo"]).success();
    assert_eq!(
        fs::read_to_string(ud.join("settings.json")).unwrap(),
        foreign
    );
}

#[test]
fn connect_t3code_coexists_with_claude_code_on_shared_claude_md() {
    let (e, home) = connect_env();
    fs::create_dir_all(home.join(".claude")).unwrap();
    let mine = "# My instructions\nKeep responses concise.\n";
    fs::write(home.join(".claude").join("CLAUDE.md"), mine).unwrap();

    connect(
        &e,
        &home,
        &["claude-code", "--model", "m", "--port", "1", "--yes"],
    )
    .success();
    connect(&e, &home, &["t3code", "--model", "m", "--port", "1"]).success();
    let both = fs::read_to_string(home.join(".claude").join("CLAUDE.md")).unwrap();
    assert!(
        both.contains("hyperburn-connect:begin claude-code"),
        "{both}"
    );
    assert!(both.contains("hyperburn-connect:begin t3code"), "{both}");

    // Undo claude-code first: t3code block and user text remain intact.
    connect(&e, &home, &["claude-code", "--undo"]).success();
    let after_cc = fs::read_to_string(home.join(".claude").join("CLAUDE.md")).unwrap();
    assert!(!after_cc.contains("claude-code"), "{after_cc}");
    assert!(
        after_cc.contains("hyperburn-connect:begin t3code"),
        "{after_cc}"
    );
    assert!(after_cc.contains("# My instructions"), "{after_cc}");

    // Undo t3code: restores user's original CLAUDE.md byte-identically.
    connect(&e, &home, &["t3code", "--undo"]).success();
    assert_eq!(
        fs::read_to_string(home.join(".claude").join("CLAUDE.md")).unwrap(),
        mine
    );
}

#[test]
fn connect_orca_prepares_isolated_profiles_and_undo_removes_them() {
    let (e, home) = connect_env();
    // --project is rejected on orca; --claude-profile is rejected on opencode.
    connect(&e, &home, &["orca", "--model", "m", "--project"]).failure();
    connect(&e, &home, &["opencode", "--model", "m", "--claude-profile"]).failure();

    let a = connect(
        &e,
        &home,
        &["orca", "--model", "qwen4-35b-a3b:Q4_K_M", "--port", "1"],
    )
    .success();
    let out = stdout(&a);
    assert!(out.contains("customAcpAgents"), "{out}");
    assert!(out.contains("orca orchestration worker-start"), "{out}");
    assert!(!out.contains("customCliAgents"), "{out}");

    let oc_path = e
        .home
        .join("profiles")
        .join("orca")
        .join("opencode")
        .join("opencode.json");
    let oc: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&oc_path).unwrap()).unwrap();
    assert_eq!(oc["enabled_providers"], serde_json::json!(["hyperburn"]));
    assert_eq!(oc["provider"]["hyperburn"]["options"]["timeout"], false);
    assert_eq!(
        oc["provider"]["hyperburn"]["options"]["headers"]["X-Hyperburn-Agent"],
        "orca"
    );
    assert!(!home.join(".claude").exists());

    connect(&e, &home, &["orca", "--undo"]).success();
    assert!(!oc_path.exists());

    // Toggle --claude-profile off -> on -> off against a live dummy listener to verify
    // restart hints and cleanup of previously managed isolated Claude profile files.
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port_str = listener.local_addr().unwrap().port().to_string();

    connect(
        &e,
        &home,
        &[
            "orca",
            "--model",
            "qwen4-35b-a3b:Q4_K_M",
            "--port",
            &port_str,
        ],
    )
    .success();
    let iso_claude = e.home.join("profiles").join("orca").join("claude");
    assert!(!iso_claude.join("settings.json").exists());

    // Toggle ON while already connected: creates isolated Claude files and prints restart hint.
    let on = connect(
        &e,
        &home,
        &[
            "orca",
            "--model",
            "qwen4-35b-a3b:Q4_K_M",
            "--port",
            &port_str,
            "--claude-profile",
            "--yes",
        ],
    )
    .success();
    let out_on = stdout(&on);
    assert!(out_on.contains("customCliAgents"), "{out_on}");
    assert!(out_on.contains("CLAUDE_CONFIG_DIR"), "{out_on}");
    assert!(out_on.contains("starts forwarding"), "{out_on}");
    assert!(iso_claude.join("settings.json").is_file());
    assert!(
        iso_claude
            .join("agents")
            .join("hyperburn-coder.md")
            .is_file()
    );
    assert!(iso_claude.join("CLAUDE.md").is_file());
    assert!(!home.join(".claude").exists());

    // Toggle OFF: cleanly removes isolated Claude profile files and advises stopping forwarding.
    let off = connect(
        &e,
        &home,
        &[
            "orca",
            "--model",
            "qwen4-35b-a3b:Q4_K_M",
            "--port",
            &port_str,
        ],
    )
    .success();
    let out_off = stdout(&off);
    assert!(out_off.contains("stop Anthropic forwarding"), "{out_off}");
    assert!(!iso_claude.join("settings.json").exists());
    assert!(
        !iso_claude
            .join("agents")
            .join("hyperburn-coder.md")
            .exists()
    );
    assert!(!iso_claude.join("CLAUDE.md").exists());
    assert!(oc_path.is_file());
    drop(listener);

    connect(&e, &home, &["orca", "--undo"]).success();
    assert!(!oc_path.exists());
}

#[test]
fn usage_reports_t3code_and_orca_rows() {
    let e = Env::new();
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs();
    let lines = [
        serde_json::json!({
            "ts": now - 40, "agent": "t3code", "model": "Qwen4-35B-A3B",
            "served": "local", "input": 120, "cache_read": 6000, "cache_write": 0, "output": 340
        }),
        serde_json::json!({
            "ts": now - 20, "agent": "orca", "model": "Qwen4-35B-A3B",
            "served": "local", "input": 95, "cache_read": 4200, "cache_write": 0, "output": 210
        }),
    ];
    let log: String = lines.iter().map(|v| format!("{v}\n")).collect();
    fs::create_dir_all(&e.home).unwrap();
    fs::write(e.home.join("usage.jsonl"), log).unwrap();

    let table = stdout(&e.cmd().args(["usage", "--since", "1h"]).assert().success());
    assert!(
        table
            .lines()
            .any(|l| l.starts_with("t3code") && l.contains("340")),
        "{table}"
    );
    assert!(
        table
            .lines()
            .any(|l| l.starts_with("orca") && l.contains("210")),
        "{table}"
    );

    let json_out = stdout(
        &e.cmd()
            .args(["usage", "--since", "1h", "--models", "--json"])
            .assert()
            .success(),
    );
    let arr: serde_json::Value = serde_json::from_str(&json_out).unwrap();
    let rows = arr.as_array().unwrap();
    assert_eq!(rows.len(), 2, "{arr}");
    assert!(
        rows.iter()
            .any(|r| r["agent"] == "t3code" && r["local"]["output"] == 340),
        "{arr}"
    );
    assert!(
        rows.iter()
            .any(|r| r["agent"] == "orca" && r["local"]["output"] == 210),
        "{arr}"
    );
}

#[test]
fn conversations_command_lists_clears_and_help_warns_unencrypted() {
    let e = Env::new();
    // Help text for serve and conversations must state conversations on disk are unencrypted and how to delete them.
    let serve_help = stdout(&e.cmd().args(["serve", "--help"]).assert().success());
    assert!(
        serve_help.contains("unencrypted")
            && serve_help.contains("hyperburn conversations --clear"),
        "{serve_help}"
    );
    let conv_help = stdout(&e.cmd().args(["conversations", "--help"]).assert().success());
    assert!(
        conv_help.contains("unencrypted") && conv_help.contains("--clear"),
        "{conv_help}"
    );

    // Config accepts serve.keep_ssd = 20GB and off, rejects auto.
    e.cmd()
        .args(["config", "set", "serve.keep_ssd", "20GB"])
        .assert()
        .success();
    let val = stdout(
        &e.cmd()
            .args(["config", "get", "serve.keep_ssd"])
            .assert()
            .success(),
    );
    assert_eq!(val.trim(), "20GB");
    e.cmd()
        .args(["config", "set", "serve.keep_ssd", "auto"])
        .assert()
        .failure();

    // Empty listing does not create the conversations directory.
    let conv_dir = e.home.join("conversations");
    let empty = stdout(&e.cmd().args(["conversations"]).assert().success());
    assert!(empty.contains("0 kept conversations"), "{empty}");
    assert!(!conv_dir.exists());

    // Populate one valid conversation via KeptFiles and verify listing and --clear.
    use hyperburn_sys::engine::Engine;
    let model_file = e.tmp.path().join("toy.gguf");
    fs::write(&model_file, b"GGUF-toy").unwrap();
    let mut eng = hyperburn_sys::engine::builtin_engines()
        .into_iter()
        .find(|d| d.name() == "toy")
        .unwrap()
        .create(&model_file, 4096, &[])
        .unwrap();
    let stamp =
        hyperburn_runtime::ModelStamp::from_files(std::slice::from_ref(&model_file)).unwrap();
    let kf = hyperburn_runtime::KeptFiles::open(
        conv_dir.clone(),
        16 << 20,
        stamp,
        eng.info().state_format.clone(),
    )
    .with_disk_probe(|_| {
        Some(hyperburn_runtime::DiskSpace {
            free_bytes: 100_000_000_000,
            total_bytes: 500_000_000_000,
        })
    });
    let mut cache =
        hyperburn_runtime::PrefixCache::new(eng.info().n_snapshot_slots).with_kept_files(kf);
    let prompt: Vec<i32> = (0..1500).map(|i| (i * 7 + 1) % 64).collect();
    let req = hyperburn_runtime::GenRequest {
        prompt: &prompt,
        max_new: 8,
        stop: &[],
        reuse: None,
        sampling: None,
    };
    cache
        .generate(&mut eng, &req, &[], &mut |_| {
            std::ops::ControlFlow::Continue(())
        })
        .unwrap();
    cache.save_current(&mut eng).unwrap();

    let listed = stdout(&e.cmd().args(["conversations"]).assert().success());
    assert!(
        listed.contains("1 kept conversation,")
            && listed.contains("1507")
            && listed.contains("ago"),
        "{listed}"
    );
    let cleared = stdout(
        &e.cmd()
            .args(["conversations", "--clear"])
            .assert()
            .success(),
    );
    assert!(cleared.contains("deleted 1 kept conversation"), "{cleared}");
    let after = stdout(&e.cmd().args(["conversations"]).assert().success());
    assert!(after.contains("0 kept conversations"), "{after}");
}
