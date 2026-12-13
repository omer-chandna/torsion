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
| `TORSION_HW_PROFILE` | Substitutes a hardware profile for the detected machine. |
| `TORSION_CATALOG` | Substitutes a model catalog for the embedded one. |
| `HF_ENDPOINT` | Overrides the Hugging Face download endpoint (tests point it at a local server). |

## License

By contributing you agree that your contributions are licensed under the Apache License 2.0.
