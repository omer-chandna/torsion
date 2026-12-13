# Contributing to Torsion

## Workflow

- Branch from `main`. Name branches with a prefix: `feat/`, `fix/`, `docs/` or `perf/`
  (for example `feat/m2-cuda-kernels`).
- Use [conventional commit](https://www.conventionalcommits.org/) messages
  (`feat:`, `fix:`, `docs:`, `perf:`, `build:`, `test:`, `refactor:`, `chore:`).
- One concern per commit.
- Open pull requests into `main`. CI must be green before merging.
- Pull requests that touch GPU code must paste GPU test results into the PR description,
  since CI runners have no GPU.

## Checks

CI runs these on Linux, Windows and macOS:

```
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

Tests never touch the real network.

## Test hooks

These environment variables exist so tests and developers can control the environment:

| Variable | Purpose |
| --- | --- |
| `TORSION_HOME` | Overrides the Torsion config and data directory. |
| `TORSION_HW_PROFILE` | Path to a JSON hardware profile that replaces detection; the measurement cache is ignored. |
| `TORSION_CATALOG` | Path to a TOML catalog that replaces the embedded one. |
| `TORSION_DISK_FREE` | Free disk space in bytes, replacing the real value (download space checks and `recommend`). |
| `HF_ENDPOINT` | Overrides the Hugging Face download endpoint (tests point it at a local server). |

Tests that run the CLI also set `HF_TOKEN=""` and `HF_HOME` to a temp directory, so a real Hugging Face token never reaches a test server.

## License

By contributing you agree that your contributions are licensed under the Apache License 2.0.
