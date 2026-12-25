use std::path::{Path, PathBuf};
use std::process::Command;

const MIN_CUDA: (u32, u32) = (12, 8);

/// Toolkit root: `TORSION_CUDA_PATH`, then `CUDA_PATH`.
fn cuda_root() -> PathBuf {
    for var in ["TORSION_CUDA_PATH", "CUDA_PATH"] {
        println!("cargo:rerun-if-env-changed={var}");
    }
    ["TORSION_CUDA_PATH", "CUDA_PATH"]
        .iter()
        .find_map(|v| std::env::var_os(v).filter(|p| !p.is_empty()))
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            panic!(
                "the `cuda` feature needs a CUDA {}.{}+ toolkit: set TORSION_CUDA_PATH (or CUDA_PATH) to its folder",
                MIN_CUDA.0, MIN_CUDA.1
            )
        })
}

/// Reads `release X.Y` from `nvcc --version`.
fn nvcc_version(nvcc: &Path) -> (u32, u32) {
    let out = Command::new(nvcc)
        .arg("--version")
        .output()
        .unwrap_or_else(|e| panic!("cannot run {}: {e}", nvcc.display()));
    let text = String::from_utf8_lossy(&out.stdout);
    let rest = text
        .split("release ")
        .nth(1)
        .unwrap_or_else(|| panic!("cannot parse `{} --version`: {text}", nvcc.display()));
    let ver = rest
        .split(|c: char| c == ',' || c.is_whitespace())
        .next()
        .unwrap_or("");
    let mut parts = ver.split('.').map(|p| p.parse::<u32>());
    match (parts.next(), parts.next()) {
        (Some(Ok(major)), Some(Ok(minor))) => (major, minor),
        _ => panic!(
            "cannot parse CUDA version {ver:?} from `{} --version`",
            nvcc.display()
        ),
    }
}

/// Resolves and checks the toolkit; returns (root, nvcc).
fn resolve_toolkit() -> (PathBuf, PathBuf) {
    let root = cuda_root();
    let exe = if cfg!(windows) { "nvcc.exe" } else { "nvcc" };
    let nvcc = root.join("bin").join(exe);
    assert!(
        nvcc.is_file(),
        "no nvcc at {}: TORSION_CUDA_PATH / CUDA_PATH must name a CUDA toolkit folder",
        nvcc.display()
    );
    let found = nvcc_version(&nvcc);
    if found < MIN_CUDA {
        panic!(
            "nvcc older than {}.{}: found CUDA {}.{} at {}; set TORSION_CUDA_PATH to a CUDA {}.{}+ toolkit",
            MIN_CUDA.0,
            MIN_CUDA.1,
            found.0,
            found.1,
            root.display(),
            MIN_CUDA.0,
            MIN_CUDA.1
        );
    }
    (root, nvcc)
}

/// Copies the built plugin into the profile folder (`target/<profile>/`, next to
/// `torsion`) and returns that folder.
fn publish_plugin(install: &Path) -> PathBuf {
    let name = if cfg!(windows) {
        "torsion_cuda.dll"
    } else if cfg!(target_os = "macos") {
        "libtorsion_cuda.dylib"
    } else {
        "libtorsion_cuda.so"
    };
    let built = ["bin", "lib"]
        .iter()
        .map(|d| install.join(d).join(name))
        .find(|p| p.is_file())
        .unwrap_or_else(|| panic!("CMake did not install {name} under {}", install.display()));
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR"));
    // OUT_DIR is <target>/<profile>/build/.../out; test executables also live under
    // <profile>/build/, so the loader falls back to this folder for them.
    let profile_dir = out_dir
        .ancestors()
        .find(|p| p.file_name().is_some_and(|n| n == "build"))
        .and_then(Path::parent)
        .expect("OUT_DIR is inside <target>/<profile>/build")
        .to_path_buf();
    std::fs::copy(&built, profile_dir.join(name))
        .unwrap_or_else(|e| panic!("copy {name} to {}: {e}", profile_dir.display()));
    profile_dir
}

fn main() {
    // CMake's project(VERSION) accepts numeric components only, so pass the
    // pre-release-free triple separately from the full Cargo version.
    let numeric_version = format!(
        "{}.{}.{}",
        env!("CARGO_PKG_VERSION_MAJOR"),
        env!("CARGO_PKG_VERSION_MINOR"),
        env!("CARGO_PKG_VERSION_PATCH")
    );
    let profile = if std::env::var("PROFILE").as_deref() == Ok("release") {
        "Release"
    } else {
        "RelWithDebInfo"
    };
    let cuda = std::env::var_os("CARGO_FEATURE_CUDA").is_some();
    let mut cfg = cmake::Config::new("../../native");
    cfg.define("TORSION_VERSION", numeric_version)
        .define("TORSION_VERSION_FULL", env!("CARGO_PKG_VERSION"))
        .define("TORSION_CUDA", if cuda { "ON" } else { "OFF" })
        // Rust always links the release CRT on MSVC; a Debug native build would mix in MSVCRTD.
        // So never use "Debug": RelWithDebInfo keeps debug info with the release CRT (/MD).
        .profile(profile);

    if cuda {
        let (root, nvcc) = resolve_toolkit();
        println!("cargo:rerun-if-env-changed=TORSION_CUDA_ARCHS");
        let archs = std::env::var("TORSION_CUDA_ARCHS").unwrap_or_else(|_| "native".to_string());
        cfg.generator("Ninja")
            .define("CUDAToolkit_ROOT", &root)
            .define("CMAKE_CUDA_COMPILER", &nvcc)
            .define("TORSION_CUDA_ARCHS", archs);
        if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
            // Ninja does not run inside a developer prompt: import the cl.exe environment.
            let target = std::env::var("TARGET").expect("TARGET");
            let cl = cc::windows_registry::find_tool(&target, "cl.exe")
                .expect("MSVC build tools not found (needed to build the CUDA plugin)");
            for (k, v) in cl.get_envs() {
                cfg.env(k, v);
            }
        }
        println!(
            "cargo:rustc-env=TORSION_CUDA_BIN_DIR={}",
            root.join("bin").display()
        );
    }
    let dst = cfg.build();
    if cuda {
        let dir = publish_plugin(&dst);
        println!("cargo:rustc-env=TORSION_CUDA_PLUGIN_DIR={}", dir.display());
    }

    println!(
        "cargo:rustc-link-search=native={}",
        dst.join("lib").display()
    );
    println!("cargo:rustc-link-lib=static=torsion_native");

    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_env = std::env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    match (target_os.as_str(), target_env.as_str()) {
        (_, "msvc") => {}
        ("macos", _) | ("ios", _) => println!("cargo:rustc-link-lib=c++"),
        _ => {
            println!("cargo:rustc-link-lib=stdc++");
            println!("cargo:rustc-link-lib=m");
            if target_os == "linux" {
                // Threads: a library of its own before glibc 2.34.
                println!("cargo:rustc-link-lib=pthread");
            }
        }
    }

    println!("cargo:rerun-if-changed=../../native");
}
