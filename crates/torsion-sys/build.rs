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
    let dst = cmake::Config::new("../../native")
        .define("TORSION_VERSION", numeric_version)
        .define("TORSION_VERSION_FULL", env!("CARGO_PKG_VERSION"))
        .define("TORSION_CUDA", "OFF")
        // Rust always links the release CRT on MSVC; a Debug native build would mix in MSVCRTD.
        // So never use "Debug": RelWithDebInfo keeps debug info with the release CRT (/MD).
        .profile(profile)
        .build();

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
        _ => println!("cargo:rustc-link-lib=stdc++"),
    }

    println!("cargo:rerun-if-changed=../../native");
}
