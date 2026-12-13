#[test]
fn version_flag_prints_package_version() {
    assert_cmd::Command::cargo_bin("torsion")
        .unwrap()
        .arg("--version")
        .assert()
        .success()
        .stdout(predicates::str::starts_with(format!(
            "torsion {}",
            env!("CARGO_PKG_VERSION")
        )));
}
