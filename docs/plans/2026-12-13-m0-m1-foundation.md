# Torsion M0 + M1 (Foundation: scaffolding, hardware, catalog) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A `torsion` binary that builds on Windows, Linux and macOS with its native C++ library, detects and
measures the machine (`torsion hw`), recommends catalog models with fit class, speed estimate and context
(`torsion recommend`), lists local GGUFs (`torsion models`), and downloads catalog models resumably with hash checks
(`torsion pull`).

**Architecture:** Cargo workspace of focused crates (spec §6.1). The native library is built by `torsion-sys`'s
`build.rs` through CMake and exposed over a C ABI. M1 has no engines yet; the recommendation logic is a simplified
preview of the placement planner (spec §6.4) that the M3 planner replaces. Deferred out of this plan: refreshing
the catalog from the repo's `main` branch (spec §5) — the catalog is embedded only, until a later milestone adds
models to it.

**Tech Stack:** Rust (edition 2024, toolchain pinned in `rust-toolchain.toml`), C++17 + CMake ≥ 3.24, clap,
serde/serde_json/toml, thiserror/anyhow, sysinfo, raw-cpuid, libloading, dirs, reqwest (blocking, rustls), sha2,
indicatif, tiny_http (tests), assert_cmd/predicates/tempfile (tests). Crate versions: latest stable at
implementation time, locked by `Cargo.lock` (committed).

**Spec:** `docs/specs/2026-12-12-torsion-design.md` (milestones M0 and M1 in §8; details in §2, §3, §5, §6.1-6.4).

## Global Constraints

- Platforms: Windows x64 and Linux x64 are the v1 targets; macOS must build and pass CPU tests in CI.
- Users need the NVIDIA driver only, never the CUDA toolkit: NVIDIA detection loads the driver libraries at runtime.
- No telemetry. Network access only for downloads the user asked for (`pull`) and the dev-only catalog scan.
- Config file: `~/.torsion/config.toml` on Linux/macOS, `%APPDATA%\torsion\config.toml` on Windows; `TORSION_HOME`
  overrides the directory.
- Default recommend filter: `--quant q6_k`; all filters adjustable by flag and persisted with
  `torsion config set recommend.<key> <value>`.
- RAM budget = RAM available at load time minus a 2 GB safety margin (configurable).
- Fit class names exactly: `gpu`, `gpu+ram`, `gpu+ram+ssd`, `doesn't fit` (hidden unless `--fit any`).
- Context: largest power of two that fits, never below 32K.
- Catalog: Qwen4 35B-A3B from `unsloth/Qwen4-35B-A3B-GGUF` at revision `3260a77d6f04ad2a5b227b1915b6a1d148140fad`,
  quants `UD-Q6_K` (target), `UD-Q5_K_M`, `UD-Q4_K_M`.
- SDLC: work on branch `feat/m0-m1-foundation` from `main` (after the spec/plan PR merges); conventional commit
  messages, one concern per commit; **no AI co-author trailers**; PR into `main` with CI green.
- CI: `cargo fmt --all --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`
  on `ubuntu-latest`, `windows-latest`, `macos-latest`. Tests never touch the real network.
- License: Apache-2.0.

## Review Focus

- **No NVIDIA GPU or driver** (CI runners, AMD-only or Intel-only PCs, Macs): `torsion hw` and `recommend` must
  work, report no GPU with a note, and recommend nothing GPU-bound instead of crashing. Tests in Task 5 and Task 11.
- **Corrupt, truncated or non-model files in model folders** (Ollama license/projector blobs, half-downloaded
  files, random `.gguf`s): skipped with a warning, never a panic, never a huge allocation. Tests in Task 3 and Task 8.
- **Interrupted downloads** (network drop, Ctrl-C, server ignoring `Range`): the `.part` file survives and the next
  `pull` resumes; a bad hash deletes the part. Tests in Task 7.
- **Split models with a missing or mismatched shard**: a clear error naming the missing file; discovery lists the
  model as incomplete. Tests in Task 4 and Task 8.
- **Low free RAM or VRAM** (available RAM below the 2 GB margin, VRAM smaller than the dense weights): budgets
  saturate at zero instead of underflowing, and the model is `doesn't fit`. Tests in Task 10.

---

### Task 1: Workspace, CLI skeleton, CI, license

**Files:**
- Create: `Cargo.toml`, `rust-toolchain.toml`, `.gitignore`, `.gitattributes`, `LICENSE`, `CONTRIBUTING.md`,
  `crates/torsion-cli/Cargo.toml`, `crates/torsion-cli/src/main.rs`, `crates/torsion-cli/tests/cli.rs`,
  `.github/workflows/ci.yml`
- Modify: `README.md` (build-from-source section)

**Interfaces:**
- Produces: binary `torsion` (package `torsion-cli`), clap derive `Cli` with subcommands added by later tasks;
  workspace `[workspace.package] version = "0.1.0", edition = "2024", license = "Apache-2.0"`.

- [ ] **Step 1: Prerequisites.** Run `rustup update stable`; install CMake ≥ 3.24 and Ninja
  (`winget install Kitware.CMake Ninja-build.Ninja`). Expected: `cargo --version` ≥ 1.85, `cmake --version` ≥ 3.24.
  Write the installed rustc version into `rust-toolchain.toml` (`channel = "1.xx.y"`, components `rustfmt`, `clippy`).
- [ ] **Step 2: Write the failing test** in `crates/torsion-cli/tests/cli.rs`:

```rust
#[test]
fn version_flag_prints_package_version() {
    assert_cmd::Command::cargo_bin("torsion").unwrap()
        .arg("--version").assert().success()
        .stdout(predicates::str::starts_with(format!("torsion {}", env!("CARGO_PKG_VERSION"))));
}
```

- [ ] **Step 3: Run it.** `cargo test -p torsion-cli` → FAIL (no binary / no `main`).
- [ ] **Step 4: Implement** the workspace (`resolver = "3"`, members `crates/*`), `main.rs` with a clap `Cli`
  (`#[command(name = "torsion", version)]`) and no subcommands yet. `.gitattributes`: `* text=auto eol=lf`,
  `*.ps1 text eol=crlf`, `*.gguf binary`. `.gitignore`: `/target`, `*.part`. `LICENSE`: Apache-2.0 text.
  `CONTRIBUTING.md`: branch names (`feat/ fix/ docs/ perf/`), conventional commits, one concern per commit, PRs into
  `main` with CI green, GPU test results pasted into GPU PRs, test hooks (`TORSION_HOME`, `TORSION_HW_PROFILE`,
  `TORSION_CATALOG`, `HF_ENDPOINT`). CI workflow per Global Constraints (setup action that honors
  `rust-toolchain.toml`).
- [ ] **Step 5: Verify.** `cargo test --workspace`, `cargo fmt --all --check`,
  `cargo clippy --workspace --all-targets -- -D warnings` → all pass.
- [ ] **Step 6: Commit** `build: cargo workspace, CLI skeleton, CI and license`.

### Task 2: Native library built by cargo through CMake

**Files:**
- Create: `native/CMakeLists.txt`, `native/include/torsion/engine.h`, `native/core/version.cpp`,
  `crates/torsion-sys/Cargo.toml`, `crates/torsion-sys/build.rs`, `crates/torsion-sys/src/lib.rs`
- Modify: `crates/torsion-cli/src/main.rs`, `crates/torsion-cli/tests/cli.rs`

**Interfaces:**
- Produces (C): `#define TORSION_ABI_VERSION 1u`; `uint32_t torsion_abi_version(void);`
  `const char *torsion_native_version(void);` (returns the version CMake received as `TORSION_VERSION`).
- Produces (Rust, `torsion-sys`): `pub fn abi_version() -> u32`, `pub fn native_version() -> &'static str`.

- [ ] **Step 1: Write the failing tests** (unit tests in `torsion-sys/src/lib.rs`):

```rust
#[test] fn abi_version_matches_header() { assert_eq!(abi_version(), 1); }
#[test] fn native_version_is_package_version() { assert_eq!(native_version(), env!("CARGO_PKG_VERSION")); }
```

  and change the CLI test's expected prefix to `format!("torsion {} (native abi 1)", env!("CARGO_PKG_VERSION"))`.
- [ ] **Step 2: Run** `cargo test --workspace` → FAIL (crate missing).
- [ ] **Step 3: Implement.** CMake: `project(torsion_native VERSION ${TORSION_VERSION} LANGUAGES CXX)`, C++17,
  `option(TORSION_CUDA "Build the CUDA backend" OFF)` (unused until M2), `add_library(torsion_native STATIC
  core/version.cpp)`, install to `lib/`. `build.rs`: `cmake::Config::new("../../native")` with
  `TORSION_VERSION=$CARGO_PKG_VERSION`, `TORSION_CUDA=OFF`; link `static=torsion_native`; link the C++ runtime
  (`stdc++` on Linux, `c++` on macOS, nothing on MSVC); `rerun-if-changed=../../native`. The CLI's version string
  becomes `"{pkg} (native abi {abi})"` via clap's `version = ...` built at startup.
- [ ] **Step 4: Verify** `cargo test --workspace` → PASS on Windows locally; push the branch and confirm CI is green
  on all three OSes.
- [ ] **Step 5: Commit** `build(native): C ABI static library built from build.rs via CMake`.

### Task 3: GGUF parser (single file)

**Files:**
- Create: `crates/torsion-gguf/Cargo.toml`, `src/lib.rs`, `src/types.rs`, `src/value.rs`, `src/reader.rs`,
  `src/error.rs`, `src/testutil.rs` (behind feature `testutil`), `tests/parse.rs`

**Interfaces:**
- Produces:
  - `pub enum GgmlType { F32, F16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K, IQ2_XXS,
    IQ2_XS, IQ3_XXS, IQ1_S, IQ4_NL, IQ3_S, IQ2_S, IQ4_XS, I8, I16, I32, I64, F64, IQ1_M, BF16, TQ1_0, TQ2_0, MXFP4,
    Unknown(u32) }` with `from_id(u32) -> Self`, `id(&self) -> u32`, `block_size(&self) -> Option<u64>`,
    `type_size(&self) -> Option<u64>`, `name(&self) -> &'static str`.
  - `pub enum Value { U8(u8), I8(i8), U16(u16), I16(i16), U32(u32), I32(i32), F32(f32), Bool(bool), String(String),
    U64(u64), I64(i64), F64(f64), Array(Vec<Value>) }` with `as_u64`, `as_i64`, `as_f64`, `as_str`, `as_bool`,
    `as_array` (all `-> Option<_>`; integer accessors accept any integer variant that fits).
  - `pub struct TensorInfo { pub name: String, pub dims: Vec<u64>, pub ggml_type: GgmlType, pub offset: u64 }` with
    `n_elements(&self) -> u64`, `n_bytes(&self) -> Option<u64>`.
  - `pub struct GgufFile { pub version: u32, pub metadata: BTreeMap<String, Value>, pub tensors: Vec<TensorInfo>,
    pub alignment: u64, pub data_offset: u64 }` with `read<R: Read + Seek>(r: &mut R, file_len: u64) -> Result<Self,
    GgufError>`, `open(path: &Path) -> Result<Self, GgufError>`, `get(&self, key: &str) -> Option<&Value>`,
    `architecture(&self) -> Option<&str>`, `arch_u64(&self, suffix: &str) -> Option<u64>` (reads
    `"{architecture}.{suffix}"`).
  - `pub enum GgufError { Io(io::Error), BadMagic([u8; 4]), UnsupportedVersion(u32), Truncated { at: u64 },
    TooLarge { what: &'static str, len: u64 }, InvalidUtf8 { at: u64 }, UnknownValueType(u32), BadAlignment(u64),
    BadSplit(String) }` (thiserror).
  - `testutil::GgufBuilder` (feature `testutil`): `new()`, `kv(key, Value)`, `tensor(name, dims, GgmlType)`,
    `build() -> Vec<u8>` (v3, tensor data zero-filled and laid out contiguously at the alignment).

Type table (block elements / bytes): F32 1/4, F16 1/2, BF16 1/2, Q4_0 32/18, Q4_1 32/20, Q5_0 32/22, Q5_1 32/24,
Q8_0 32/34, Q8_1 32/36, Q2_K 256/84, Q3_K 256/110, Q4_K 256/144, Q5_K 256/176, Q6_K 256/210, Q8_K 256/292,
IQ2_XXS 256/66, IQ2_XS 256/74, IQ3_XXS 256/98, IQ1_S 256/50, IQ4_NL 32/18, IQ3_S 256/110, IQ2_S 256/82,
IQ4_XS 256/136, IQ1_M 256/56, TQ1_0 256/54, TQ2_0 256/66, MXFP4 32/17, I8 1/1, I16 1/2, I32 1/4, I64 1/8, F64 1/8.
IDs follow ggml (`F32=0 … BF16=30, TQ1_0=34, TQ2_0=35, MXFP4=39`). Versions 2 and 3 accepted. Before allocating a
string or array, its declared length is checked against the bytes left in the file (`TooLarge`).
`general.alignment` (default 32) must be a non-zero power of two; `data_offset` is the end of the tensor-info
table rounded up to it.

- [ ] **Step 1: Write the failing tests** in `tests/parse.rs` (using `GgufBuilder`):

```rust
#[test] fn parses_metadata_of_every_value_type()        // round-trips all 13 Value kinds incl. Array(Vec<String>)
#[test] fn computes_data_offset_with_default_alignment() // data_offset % 32 == 0 and == align_up(header_len, 32)
#[test] fn honors_general_alignment()                    // general.alignment = U32(64) → data_offset % 64 == 0
#[test] fn tensor_byte_sizes_match_ggml() {
    assert_eq!(t(GgmlType::Q6_K, &[2048, 512]).n_bytes(), Some(860_160));
    assert_eq!(t(GgmlType::Q8_0, &[128, 160_003_584]).n_bytes(), Some(21_760_487_424));
    assert_eq!(t(GgmlType::Q4_K, &[2048, 256]).n_bytes(), Some(294_912));
    assert_eq!(t(GgmlType::Q5_K, &[2048, 512]).n_bytes(), Some(720_896));
    assert_eq!(t(GgmlType::BF16, &[10]).n_bytes(), Some(20));
    assert_eq!(t(GgmlType::Unknown(99), &[256]).n_bytes(), None);
}
#[test] fn rejects_bad_magic()                 // b"GGML..." → Err(BadMagic(*b"GGML"))
#[test] fn rejects_version_1()                 // → Err(UnsupportedVersion(1))
#[test] fn every_truncation_is_an_error_not_a_panic() // for n in 0..full.len(): read(&full[..n]) is Err
#[test] fn huge_declared_array_length_is_rejected()   // array len u64::MAX / 2 → Err(TooLarge { .. })
#[test] #[ignore] fn reads_real_model_header()       // env TORSION_TEST_GGUF: architecture().is_some(), !tensors.is_empty()
```

- [ ] **Step 2: Run** `cargo test -p torsion-gguf` → FAIL.
- [ ] **Step 3: Implement** the types, `Value`, reader and builder per the Interfaces block. Enable the builder for
  the crate's own integration tests with a self dev-dependency
  (`[dev-dependencies] torsion-gguf = { path = ".", features = ["testutil"] }`), so plain `cargo test --workspace`
  runs them.
- [ ] **Step 4: Verify** the tests pass; run the ignored test against the local Ollama blob of Qwen3.8 9B
  (`TORSION_TEST_GGUF=<blob path> cargo test -p torsion-gguf -- --ignored`) → PASS, architecture `qwen35`.
- [ ] **Step 5: Commit** `feat(gguf): GGUF v2/v3 header, metadata and tensor-info parser`.

### Task 4: Split (multi-shard) GGUF models

**Files:**
- Create: `crates/torsion-gguf/src/model.rs`, `crates/torsion-gguf/tests/split.rs`
- Modify: `crates/torsion-gguf/src/lib.rs`, `src/testutil.rs` (add `kv` helpers for `split.*`)

**Interfaces:**
- Consumes: `GgufFile`, `TensorInfo`, `GgufError::BadSplit` (Task 3).
- Produces: `pub struct ShardTensor { pub info: TensorInfo, pub shard: usize, pub file_offset: u64 }`;
  `pub struct GgufModel { pub shards: Vec<PathBuf>, pub shard_sizes: Vec<u64>, pub header: GgufFile, pub tensors:
  Vec<ShardTensor> }` with `open(path: &Path) -> Result<Self, GgufError>`, `split_paths(path: &Path) ->
  Option<Vec<PathBuf>>`, `total_bytes(&self) -> u64`, `tensor(&self, name: &str) -> Option<&ShardTensor>`,
  `architecture(&self) -> Option<&str>`.

Rules: a split file name ends in `-NNNNN-of-MMMMM.gguf` (5 digits each); `open` accepts any shard and resolves all
of them; shard i (0-based) must have `split.no == i` and `split.count == M`; `header` is shard 0's file; the sum of
tensor counts must equal shard 0's `split.tensors.count` when present; `file_offset = shard.data_offset +
info.offset`. A non-split file is a one-shard model.

- [ ] **Step 1: Write the failing tests:**

```rust
#[test] fn opens_two_shard_model_from_either_shard()   // same tensors.len() and shards.len() == 2 from both paths
#[test] fn missing_shard_is_reported_by_name()         // Err(BadSplit(msg)) where msg contains "00002-of-00002"
#[test] fn shard_with_wrong_split_no_is_rejected()     // shard 2 claims split.no = 0 → Err(BadSplit(_))
#[test] fn tensor_offsets_are_absolute_per_shard()     // file_offset == shards' data_offset + info.offset
#[test] fn single_file_is_a_one_shard_model()
```

- [ ] **Step 2: Run** → FAIL. **Step 3: Implement** `model.rs`. **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat(gguf): open split models across shards`.

### Task 5: Hardware detection

**Files:**
- Create: `crates/torsion-hw/Cargo.toml`, `src/lib.rs`, `src/profile.rs`, `src/cpu.rs`, `src/memory.rs`,
  `src/nvidia.rs`, `tests/detect.rs`

**Interfaces:**
- Produces (all `Serialize, Deserialize, Clone, Debug, PartialEq`):
  - `pub struct HardwareProfile { pub os: String, pub arch: String, pub cpu: CpuInfo, pub ram: RamInfo, pub gpus:
    Vec<GpuInfo>, pub notes: Vec<String>, pub measured: Option<Measurements> }` (`Measurements` from Task 6;
    `None` here).
  - `pub struct CpuInfo { pub vendor: String, pub brand: String, pub physical_cores: u32, pub logical_cores: u32,
    pub features: Vec<String> }`. Feature names: `avx2`, `fma`, `f16c`, `avx512f`, `avx512bw`, `avx512vl`,
    `avx512_vnni`, `avx512_bf16`, `amx_int8` (x86_64), `neon`, `dotprod` (aarch64).
  - `pub struct RamInfo { pub total_bytes: u64, pub available_bytes: u64 }`.
  - `pub enum GpuBackend { Cuda }`; `pub struct GpuInfo { pub index: u32, pub backend: GpuBackend, pub name: String,
    pub compute_capability: (u32, u32), pub vram_total_bytes: u64, pub vram_free_bytes: Option<u64>, pub sm_count:
    u32, pub mem_bus_width_bits: u32, pub mem_clock_khz: u32, pub pcie_gen: Option<u32>, pub pcie_width:
    Option<u32>, pub driver_version: String }` with `theoretical_bandwidth(&self) -> f64` (bytes/s =
    `2 × mem_clock_khz × 1000 × bus_bits / 8`) and `pcie_bandwidth(&self) -> Option<f64>` (per-lane GB/s: gen1 0.25,
    gen2 0.5, gen3 0.985, gen4 1.969, gen5 3.938, gen6 7.563; × width × 1e9).
  - `pub trait NvidiaApi { fn devices(&self) -> Result<Vec<GpuInfo>, HwError>; }`, `pub struct DriverNvidia;`,
    `pub enum HwError { DriverNotFound, Driver(String), Io(io::Error) }`.
  - `pub fn detect() -> HardwareProfile` (uses `DriverNvidia`), `pub fn detect_with(nv: &dyn NvidiaApi) ->
    HardwareProfile`.

`DriverNvidia` loads `nvcuda.dll` / `libcuda.so.1` with libloading: `cuInit(0)`, `cuDriverGetVersion`,
`cuDeviceGetCount`, `cuDeviceGet`, `cuDeviceGetName`, `cuDeviceTotalMem_v2`, `cuDeviceGetAttribute` with
`MULTIPROCESSOR_COUNT = 16`, `MEMORY_CLOCK_RATE = 36`, `GLOBAL_MEMORY_BUS_WIDTH = 37`, `COMPUTE_CAPABILITY_MAJOR =
75`, `COMPUTE_CAPABILITY_MINOR = 76`, and `cuDeviceGetPCIBusId`. Then NVML (`nvml.dll` from System32, else
`C:\Program Files\NVIDIA Corporation\NVSMI\nvml.dll`; `libnvidia-ml.so.1`), matched by PCI bus id:
`nvmlDeviceGetMemoryInfo` (free), `nvmlDeviceGetMaxPcieLinkGeneration` / `nvmlDeviceGetMaxPcieLinkWidth`
(device-and-system maximum, so an idle link does not under-report), `nvmlSystemGetDriverVersion`, and
`nvmlDeviceGetMaxClockInfo(NVML_CLOCK_MEM = 2)` (MHz) when attribute 36 returns 0. NVML missing → the CUDA fields
only. Driver missing → `HwError::DriverNotFound` → empty `gpus` and the note `"NVIDIA driver not found"`. CPU via
raw-cpuid / `is_aarch64_feature_detected!`; cores, brand and RAM via sysinfo.

- [ ] **Step 1: Write the failing tests** in `tests/detect.rs`:

```rust
#[test] fn profile_without_nvidia_driver_has_no_gpus_and_a_note() // fake → Err(DriverNotFound); gpus.is_empty(); notes contains "NVIDIA driver not found"
#[test] fn theoretical_bandwidth_of_rtx_4060() // mem_clock_khz 8_501_000, bus 128 → (272.03e9 ± 0.1%)
#[test] fn pcie_bandwidth_gen4_x8()            // → 15.752e9 ± 0.1%
#[test] fn real_detection_is_sane()            // logical >= physical >= 1; ram.total > 0; available <= total; !brand.is_empty()
#[test] fn profile_round_trips_through_json()
#[test] #[ignore] fn prints_local_profile()   // prints detect() as JSON
```

- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS.
- [ ] **Step 5: Local check.** `cargo test -p torsion-hw -- --ignored --nocapture` on the author's machine shows
  `NVIDIA GeForce RTX 4060`, compute capability (8, 9), ~8 GB VRAM, `pcie_gen` 4 and `pcie_width` 8, `avx512f` in
  CPU features, RAM ≈ 31 GiB.
- [ ] **Step 6: Commit** `feat(hw): CPU, RAM and NVIDIA GPU detection without the CUDA toolkit`.

### Task 6: Direct-I/O reader and hardware measurements

**Files:**
- Create: `crates/torsion-stream/Cargo.toml`, `src/lib.rs`, `src/aligned.rs`, `src/direct.rs`, `tests/direct.rs`;
  `crates/torsion-hw/src/measure.rs`, `crates/torsion-hw/src/cache.rs`, `crates/torsion-hw/tests/measure.rs`
- Modify: `crates/torsion-hw/src/lib.rs`, `src/nvidia.rs` (driver-API copies for the GPU benchmark)

**Interfaces:**
- Produces (`torsion-stream`): `pub const DIRECT_ALIGN: usize = 4096;` `pub struct AlignedBuf` with `new(len:
  usize) -> Self` (len rounded up to 4096, pointer 4096-aligned), `as_slice`, `as_mut_slice`, `len`;
  `pub struct DirectFile` with `open(path: &Path) -> io::Result<Self>`, `len(&self) -> u64`,
  `read_aligned(&self, offset: u64, buf: &mut AlignedBuf) -> io::Result<usize>` (offset must be a multiple of 4096;
  short read at EOF), `read_range<'a>(&self, offset: u64, len: usize, scratch: &'a mut AlignedBuf) ->
  io::Result<&'a [u8]>` (expands to alignment, returns exactly the requested bytes or fewer at EOF).
  Platform: Windows `FILE_FLAG_NO_BUFFERING (0x2000_0000)` + `FileExt::seek_read`; Linux `O_DIRECT` +
  `FileExt::read_at`; macOS `fcntl(F_NOCACHE, 1)` + `read_at`. Read-only.
- Produces (`torsion-hw`): `pub struct Measurements { pub measured_at_unix: u64, pub disk: Option<DiskMeasurement>,
  pub ram_copy_bytes_per_s: f64, pub gpus: Vec<GpuMeasurement> }`; `pub struct DiskMeasurement { pub path: PathBuf,
  pub seq_read_bytes_per_s: f64, pub rand_read_bytes_per_s: f64 }`; `pub struct GpuMeasurement { pub index: u32,
  pub h2d_pinned_bytes_per_s: f64, pub d2d_bytes_per_s: f64 }`;
  `pub fn measure_disk(dir: &Path, budget: Duration) -> io::Result<DiskMeasurement>`;
  `pub fn measure_ram(threads: usize, budget: Duration) -> f64`;
  `pub fn measure_gpu(index: u32) -> Result<GpuMeasurement, HwError>`;
  `pub fn fingerprint(p: &HardwareProfile) -> String` (CPU brand | RAM total in GiB rounded | each GPU name + driver);
  `pub fn load_or_measure(cache: &Path, profile: &HardwareProfile, models_dir: &Path, force: bool, budget: Duration)
  -> Result<Measurements, HwError>` (cache JSON `{ "fingerprint": .., "measurements": .. }`; reused when the
  fingerprint matches and `force` is false).

Benchmarks: disk uses the largest existing `*.gguf` ≥ 1 GiB under `models_dir`, otherwise writes
`models_dir/.torsion-bench.tmp` (1 GiB) and deletes it afterwards; sequential = 4 MiB reads from 4 threads in
interleaved stripes; random = 2 MiB reads at random 4 KiB-aligned offsets from 4 threads; each half gets half the
budget (default 2 s each). RAM = threaded copy of a 512 MiB buffer per physical core group. GPU = driver API
(`cuCtxCreate`, `cuMemAllocHost` 256 MiB, `cuMemAlloc`, 8 timed `cuMemcpyHtoD`; 4 timed `cuMemcpyDtoD` of 1 GiB
counted as 2 × bytes).

- [ ] **Step 1: Write the failing tests:**

```rust
// torsion-stream/tests/direct.rs — pattern file: byte i = (i * 31 + 7) % 251, length 1 MiB + 123
#[test] fn read_range_returns_exact_bytes_at_unaligned_offsets() // offsets {0,1,4095,4096,5000,len-10} × lens {1,100,8192,10}
#[test] fn read_past_end_is_short_not_error()
#[test] fn aligned_buf_is_aligned()                               // as_slice().as_ptr() as usize % 4096 == 0
// torsion-hw/tests/measure.rs
#[test] fn disk_measurement_on_temp_dir_is_positive_and_cleans_up() // budget 200 ms; both rates > 0; no .torsion-bench.tmp left
#[test] fn ram_measurement_is_positive()
#[test] fn cache_is_reused_when_fingerprint_matches()   // cached ram_copy 1.0 → load_or_measure(force=false) returns 1.0
#[test] fn cache_is_refreshed_when_fingerprint_changes() // different fingerprint → value != 1.0
#[test] #[ignore] fn gpu_copy_bandwidth_on_local_gpu()  // author machine: h2d > 10e9 (PCIe 4.0 x8), d2d > 200e9
```

- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS (and the ignored GPU test locally).
- [ ] **Step 5: Commit** `feat(stream,hw): direct-I/O reader and cached hardware measurements`.

### Task 7: Hugging Face downloads and remote headers

**Files:**
- Create: `crates/torsion-fetch/Cargo.toml`, `src/lib.rs`, `src/hf.rs`, `src/download.rs`, `src/remote.rs`,
  `tests/support/mod.rs` (tiny_http server), `tests/download.rs`

**Interfaces:**
- Consumes: `GgufFile::read`, `GgufError::Truncated` (Task 3).
- Produces:
  - `pub struct HfFile { pub repo: String, pub revision: String, pub path: String, pub size: u64, pub sha256: String }`
    with `url(&self, endpoint: &str) -> String` = `{endpoint}/{repo}/resolve/{revision}/{path}`.
  - `pub struct Downloader` with `new() -> Result<Self, FetchError>` (endpoint from `HF_ENDPOINT`, default
    `https://huggingface.co`; token from `HF_TOKEN`, else `<HF_HOME or ~/.cache/huggingface>/token`; the
    `Authorization: Bearer` header is sent only to the endpoint's host), `with_endpoint(self, &str) -> Self`,
    `with_space_fn(self, fn(&Path) -> io::Result<u64>) -> Self`,
    `download(&self, file: &HfFile, dest_dir: &Path, on: &mut dyn FnMut(Progress)) -> Result<PathBuf, FetchError>`,
    `hf_tree(&self, repo: &str, revision: &str, dir: &str) -> Result<Vec<HfFile>, FetchError>`
    (`GET {endpoint}/api/models/{repo}/tree/{revision}/{dir}`; size and sha256 from each entry's `lfs`).
  - `pub enum Progress { Started { total: u64, resumed_from: u64 }, Advanced { bytes: u64 }, Verifying, Done }`.
  - `pub fn read_remote_header(dl: &Downloader, url: &str) -> Result<GgufFile, FetchError>`: ranged GET of the first
    8 MiB, doubling up to 256 MiB while parsing fails with `Truncated`.
  - `pub enum FetchError { Http { status: u16, url: String }, Network(String), Io(io::Error), HashMismatch { path:
    PathBuf, expected: String, actual: String }, InsufficientSpace { needed: u64, available: u64 },
    Gguf(GgufError) }`.

Download rules: destination `dest_dir/<repo with "/" → "__">/<path>`; data goes to `<dest>.part`; an existing part
is re-hashed and resumed with `Range: bytes=<n>-`; a `200` reply to a range request restarts from zero; before any
request, free space (`with_space_fn`, default from the filesystem) must be ≥ `size − part_len + 1 GiB`, else
`InsufficientSpace`; on completion the SHA-256 must equal `sha256`, else the part is deleted and `HashMismatch`
returned; on success the part is renamed to `<dest>`. An existing `<dest>` with the right size is returned without
downloading.

- [ ] **Step 1: Write the failing tests** (local server serves a 3 MiB pattern file with `Range` support, counts
  requests, records `Range` headers, and can drop the connection after N bytes or ignore `Range`):

```rust
#[test] fn downloads_and_verifies_sha256()
#[test] fn resumes_from_partial_file_with_range_request()   // pre-written 1 MiB part → server saw "bytes=1048576-"
#[test] fn interrupted_download_keeps_part_and_resumes()    // drop at 1.5 MiB → Err(Network); part exists; retry → Ok, hash ok
#[test] fn hash_mismatch_deletes_part()
#[test] fn insufficient_space_fails_before_any_request()    // space fn → 10 bytes; server request count == 0
#[test] fn server_ignoring_range_restarts_cleanly()         // final file equals the pattern
#[test] fn read_remote_header_grows_range_until_parse()     // 10 MiB header (large string array) → Ok; ≥ 2 requests
#[test] fn hf_tree_reads_size_and_sha256_from_lfs()          // fixture JSON → HfFile values
```

- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat(fetch): resumable verified Hugging Face downloads and remote GGUF headers`.

### Task 8: Local model discovery

**Files:**
- Create: `crates/torsion-fetch/src/discover.rs`, `crates/torsion-fetch/tests/discover.rs`
- Modify: `crates/torsion-fetch/src/lib.rs`, `crates/torsion-fetch/Cargo.toml` (dev-dep `torsion-gguf` with
  feature `testutil`)

**Interfaces:**
- Consumes: `GgufModel::open` (Task 4), `GgufBuilder` (Task 3, tests).
- Produces:
  - `pub enum LocalSource { Torsion, Ollama { name: String }, LmStudio, HuggingFaceCache { repo: String }, LlamaCpp }`
  - `pub struct LocalModel { pub path: PathBuf, pub source: LocalSource, pub architecture: String, pub name:
    Option<String>, pub quant: String, pub total_bytes: u64, pub shard_count: usize, pub complete: bool }`
  - `pub struct DiscoveryRoots { pub torsion_models: PathBuf, pub ollama: Option<PathBuf>, pub lmstudio:
    Vec<PathBuf>, pub hf_hub: Option<PathBuf>, pub llama_cpp: Option<PathBuf> }` with
    `default_for_user(torsion_models: &Path) -> Self`.
  - `pub fn discover(roots: &DiscoveryRoots, warn: &mut dyn FnMut(String)) -> Vec<LocalModel>`
  - `pub fn ftype_name(file_type: u32) -> &'static str` (llama.cpp `general.file_type`: 0 F32, 1 F16, 2 Q4_0,
    3 Q4_1, 7 Q8_0, 8 Q5_0, 9 Q5_1, 10 Q2_K, 11 Q3_K_S, 12 Q3_K_M, 13 Q3_K_L, 14 Q4_K_S, 15 Q4_K_M, 16 Q5_K_S,
    17 Q5_K_M, 18 Q6_K, 19 IQ2_XXS, 20 IQ2_XS, 21 Q2_K_S, 22 IQ3_XS, 23 IQ3_XXS, 24 IQ1_S, 25 IQ4_NL, 26 IQ3_S,
    27 IQ3_M, 28 IQ2_S, 29 IQ2_M, 30 IQ4_XS, 31 IQ1_M, 32 BF16; else `"unknown"`).

Default roots: Ollama `OLLAMA_MODELS` or `~/.ollama/models`; LM Studio `~/.lmstudio/models` and
`~/.cache/lm-studio/models`; HF `HF_HUB_CACHE`, else `HF_HOME/hub`, else `~/.cache/huggingface/hub`; llama.cpp
`LLAMA_CACHE`, else `%LOCALAPPDATA%\llama.cpp` (Windows) / `~/.cache/llama.cpp`. Ollama: each manifest
`manifests/<registry>/<namespace>/<model>/<tag>` → the layer with media type `application/vnd.ollama.image.model`
→ `blobs/sha256-<hex>`; name `<model>:<tag>` for namespace `library`, else `<namespace>/<model>:<tag>`. Other roots:
recursive `*.gguf` (case-insensitive); skip `*.part`; a split model is listed once (from shard 1) with
`complete = false` if a shard is missing; skip files whose `general.type` is present and not `"model"` (projectors,
adapters); unparseable files produce one warning each and are skipped; duplicates by canonical path are listed once.

- [ ] **Step 1: Write the failing tests:**

```rust
#[test] fn finds_ollama_model_through_manifest() // → source Ollama { name: "qwen3.5:9b" }, architecture "qwen35", quant "Q4_K_M" (file_type 15)
#[test] fn finds_split_model_once_and_marks_incomplete_when_shard_missing()
#[test] fn skips_junk_and_partial_files_with_warnings() // random-bytes .gguf + truncated GGUF → 2 warnings; .gguf.part ignored silently; none listed
#[test] fn skips_projector_files()                     // general.type = "mmproj" → not listed
#[test] fn ftype_names_match_llama_cpp()               // 15 → "Q4_K_M", 18 → "Q6_K", 32 → "BF16", 999 → "unknown"
```

- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat(fetch): discover local GGUFs from Ollama, LM Studio, HF cache and llama.cpp`.

### Task 9: Model catalog and weight classification

**Files:**
- Create: `crates/torsion-catalog/Cargo.toml`, `catalog.toml`, `src/lib.rs`, `src/schema.rs`, `src/classify.rs`,
  `src/quant.rs`, `src/scan.rs`, `examples/scan.rs`, `tests/catalog.rs`

**Interfaces:**
- Consumes: `TensorInfo`, `GgufModel` (Tasks 3-4); `Downloader`, `hf_tree`, `read_remote_header` (Task 7).
- Produces:
  - `pub enum WeightClass { Dense, Expert, Table }`; `pub fn classify_tensor(name: &str) -> WeightClass`: names
    containing `_exps.` → `Expert`; `token_embd.weight` and `per_layer_token_embd.weight` → `Table`; everything else
    → `Dense`.
  - `#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Default)] pub struct WeightBreakdown { pub
    dense_bytes: u64, pub expert_bytes: u64, pub table_bytes: u64 }` and
    `pub fn breakdown<'a>(tensors: impl IntoIterator<Item = &'a TensorInfo>) -> WeightBreakdown`.
  - `pub struct Catalog { pub models: Vec<CatalogModel> }`; `pub struct CatalogModel { pub id: String, pub family:
    String, pub architecture: String, pub engine: String, pub license: String, pub max_context: u64, pub
    kv_bytes_per_token_fp16: u64, pub experts: u32, pub experts_per_token: u32, pub quants: Vec<CatalogQuant> }`;
    `pub struct CatalogQuant { pub name: String, pub label: String, pub repo: String, pub revision: String, pub files:
    Vec<CatalogFile>, pub weights: WeightBreakdown }` with `total_bytes(&self) -> u64`; `pub struct CatalogFile {
    pub path: String, pub size: u64, pub sha256: String }`.
  - `impl Catalog { pub fn builtin() -> Self; pub fn parse(s: &str) -> Result<Self, CatalogError>; pub fn load(path:
    &Path) -> Result<Self, CatalogError>; pub fn find(&self, spec: &str) -> Option<(&CatalogModel,
    &CatalogQuant)> }` — `spec` is `<id>:<quant>`, case-insensitive, quant matched by name or label.
  - `pub fn normalize_quant(s: &str) -> String` (uppercase, strip a leading `UD-`); `pub fn quant_rank(s: &str) ->
    Option<u32>` with order `IQ1_S < IQ1_M < IQ2_XXS < IQ2_XS < IQ2_S < IQ2_M < Q2_K < Q3_K_S < IQ3_XXS < IQ3_S <
    Q3_K_M < Q3_K_L < IQ4_XS < IQ4_NL < Q4_0 < Q4_K_S < Q4_K_M < Q5_K_S < Q5_K_M < Q6_K < Q8_0 < BF16 < F16 < F32`.
  - `pub fn scan_hf(dl: &Downloader, repo: &str, revision: &str, files: &[String]) -> Result<CatalogQuant,
    CatalogError>` (sizes and sha256 from `hf_tree`, breakdown from each shard's remote header).

`catalog.toml` entry `qwen4-35b-a3b`: family `qwen4`, architecture `qwen4exp`, engine `qwen4exp`, license
`apache-2.0`, max_context 1048576, kv_bytes_per_token_fp16 22528 (11 KV layers × 2 heads × 256 × K,V × 2 bytes),
experts 256, experts_per_token 8, repo `unsloth/Qwen4-35B-A3B-GGUF`, revision
`3260a77d6f04ad2a5b227b1915b6a1d148140fad`, quants (`name` / `label` / files with size and sha256):

| name | label | file | size | sha256 |
|---|---|---|---:|---|
| Q6_K | UD-Q6_K | `UD-Q6_K/Qwen4-35B-A3B-UD-Q6_K-00001-of-00002.gguf` | 29186981984 | `7a514ffeccea084e8e3713aac9b63f0df1d14c39b2aa806b845ae2645d4d550a` |
| | | `UD-Q6_K/Qwen4-35B-A3B-UD-Q6_K-00002-of-00002.gguf` | 21760487616 | `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e` |
| Q5_K_M | UD-Q5_K_M | `UD-Q5_K_M/Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf` | 27017822816 | `c771c1adb2327a9948a272853e727b2e416a2e8f05b1f2dd4dfc73a9cb05db5d` |
| | | `UD-Q5_K_M/Qwen4-35B-A3B-UD-Q5_K_M-00002-of-00002.gguf` | 15360344256 | `936673997e4764f046df6db5b59875c26b2b7cd0dfeb4e369458b02bb9c2f25e` |
| Q4_K_M | UD-Q4_K_M | `UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf` | 23664328800 | `d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433` |
| | | `UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf` | 11520258240 | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |

Each quant's `weights` table is produced by `cargo run -p torsion-catalog --example scan -- <repo> <revision>
<file>...` (prints the `[weights]` TOML) and pasted in.

- [ ] **Step 1: Write the failing tests:**

```rust
#[test] fn classify_tensor_examples() // blk.3.ffn_down_exps.weight, blk.40.ffn_gate_exps.weight → Expert;
                                      // per_layer_token_embd.weight, token_embd.weight → Table;
                                      // blk.0.ffn_down_shexp.weight, output.weight, blk.0.ffn_gate_inp.weight → Dense
#[test] fn quant_rank_orders_by_bits() // Q4_K_M < Q5_K_M < Q6_K < Q8_0; rank("ud-q6_k") == rank("Q6_K")
#[test] fn find_accepts_case_and_label() // find("Qwen4-35B-A3B:UD-Q6_K") and find("qwen4-35b-a3b:q6_k") → same quant
#[test] fn qwen4_q6k_matches_the_published_files() // sizes [29_186_981_984, 21_760_487_616], label "UD-Q6_K"
#[test] fn builtin_catalog_is_consistent() // every sha256 is 64 hex chars; weights sum <= total_bytes and >= 99% of it
#[test] fn scan_reads_breakdown_from_remote_headers() // local server: 2-shard synthetic model + tree JSON → exact sums
```

- [ ] **Step 2: Run** → FAIL. **Step 3: Implement**; run the scan example against Hugging Face for the three quants
  and paste the output into `catalog.toml`. **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat(catalog): built-in model catalog with weight breakdowns`.

### Task 10: Recommendation (fit, context, speed estimate, filters)

**Files:**
- Create: `crates/torsion-catalog/src/recommend.rs`, `src/estimate.rs`, `tests/recommend.rs`
- Modify: `crates/torsion-catalog/src/lib.rs`, `Cargo.toml` (dep `torsion-hw`)

**Interfaces:**
- Consumes: `HardwareProfile`, `GpuInfo::theoretical_bandwidth`, `Measurements` (Tasks 5-6); `Catalog` (Task 9).
- Produces:
  - `pub enum FitClass { Gpu, GpuRam, GpuRamSsd, DoesntFit }` (ordered as listed; `Display`: `gpu`, `gpu+ram`,
    `gpu+ram+ssd`, `doesn't fit`; serde uses the same strings).
  - `pub enum FitFilter { Gpu, GpuRam, GpuRamSsd, Any }` (default `GpuRamSsd`: show everything except `doesn't fit`;
    `Gpu` shows only `gpu`, `GpuRam` shows `gpu` and `gpu+ram`), `FromStr` from `gpu`, `gpu+ram`, `gpu+ram+ssd`,
    `any`.
  - `pub struct Filters { pub quant: Option<String>, pub min_quant: Option<String>, pub max_quant: Option<String>,
    pub fit: FitFilter, pub min_speed: Option<f64>, pub family: Option<String>, pub license: Option<String>,
    pub min_ctx: Option<u64> }` (`quant: None` = any).
  - `pub struct Budget { pub vram_bytes: u64, pub ram_bytes: u64, pub disk_free_bytes: u64, pub gpu_bw: f64, pub
    ram_bw: f64, pub ssd_bw: f64 }` with `from_profile(p: &HardwareProfile, disk_free_bytes: u64, ram_safety_bytes:
    u64) -> Budget`.
  - `pub struct Placement { pub expert_vram: u64, pub expert_ram: u64, pub expert_ssd: u64 }`.
  - `pub struct Recommendation { pub model_id: String, pub quant_name: String, pub quant_label: String, pub
    size_bytes: u64, pub fit: FitClass, pub est_tok_s: Option<f64>, pub context: u64, pub engine: String, pub
    placement: Placement }` (Serialize).
  - `pub fn plan_preview(m: &CatalogModel, q: &CatalogQuant, b: &Budget) -> (FitClass, Placement, u64)` and
    `pub fn estimate_tok_s(m: &CatalogModel, q: &CatalogQuant, p: &Placement, b: &Budget) -> f64`.
  - `pub fn recommend(c: &Catalog, b: &Budget, f: &Filters) -> Vec<Recommendation>`, sorted by fit class, then
    `est_tok_s` descending.

Pinned rules (document them in `estimate.rs`'s module doc; replaced by the M3 planner and measured numbers):
- `Budget::from_profile`: VRAM = first GPU's `vram_free_bytes`, else `vram_total − 600 MiB`, 0 with no GPU;
  RAM = `available − ram_safety` saturating at 0; `gpu_bw = 0.8 × theoretical_bandwidth`; `ram_bw = 0.7 ×
  measured ram copy` or `40e9` if unmeasured; `ssd_bw` = measured sequential read or `3e9`.
- Scratch reserve 768 MiB; `kv(c) = c × kv_bytes_per_token_fp16`. Placement and estimate are computed at 32768
  context. Dense must fit: `dense + 768 MiB + kv(32768) ≤ vram`, else `DoesntFit`.
- Context column = largest power of two `c` in `[32768, max_context]` with
  `dense + 768 MiB + kv(c) + min(1 GiB, expert_bytes) ≤ vram`.
- Experts, exclusive tiers at 32K: `expert_vram = min(expert, vram − dense − 768 MiB − kv(32768))`, then RAM up to
  `ram_bytes`, the rest SSD. Fit: no RAM and no SSD share → `gpu`; no SSD share → `gpu+ram`; else `gpu+ram+ssd`
  if `disk_free_bytes ≥ total_bytes`, else `doesn't fit`. Dense models (`expert_bytes == 0`) are `gpu` or
  `doesn't fit`. Table bytes do not affect fit (spec §5).
- Estimate (plain decode, labeled as an estimate): `epb = expert_bytes × experts_per_token / experts`;
  `t = dense/gpu_bw + epb × (vram_share/gpu_bw + ram_share/ram_bw + ssd_share/ssd_bw)`, shares = tier bytes /
  expert bytes; `tok/s = 1/t`; `None` for `doesn't fit`.

- [ ] **Step 1: Write the failing tests** (synthetic model "moe": dense 2 GiB, experts 20 GiB, tables 4 GiB,
  256 experts, 8 per token, kv 16384 B/token, max_context 1 Mi; budget: VRAM 8 GiB, RAM 16 GiB, disk 100 GiB,
  gpu_bw 200e9, ram_bw 40e9, ssd_bw 4e9):

```rust
#[test] fn moe_fits_in_gpu_and_ram() // fit GpuRam; placement (4.75 GiB, 15.25 GiB, 0); context 262_144; est 41.107 ± 0.01
#[test] fn moe_spills_to_ssd_with_8_gib_ram() // ram 8 GiB → GpuRamSsd; placement (4.75, 8, 7.25) GiB; est 12.648 ± 0.01
#[test] fn moe_without_room_for_dense_weights_does_not_fit() // vram 2.5 GiB → DoesntFit, est None; hidden unless FitFilter::Any
#[test] fn dense_model_is_gpu_or_does_not_fit()   // dense 5 GiB, no experts: vram 8 GiB → Gpu; vram 4 GiB → DoesntFit
#[test] fn ram_budget_saturates_at_zero()          // available 1 GiB, safety 2 GiB → ram_bytes == 0
#[test] fn no_gpu_means_moe_does_not_fit()          // profile with gpus = [] → vram 0 → DoesntFit
#[test] fn default_quant_filter_keeps_only_q6k()   // quant Some("q6_k") on a 3-quant model → only Q6_K rows
#[test] fn min_quant_filter_uses_rank()            // quant None, min_quant q5_k_m → Q5_K_M and Q6_K, not Q4_K_M
#[test] fn min_speed_family_and_ctx_filters()
#[test] fn rows_sort_by_fit_then_speed()
```

- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat(catalog): recommendation with fit classes, context and speed estimate`.

### Task 11: Config and CLI commands

**Files:**
- Create: `crates/torsion-cli/src/paths.rs`, `src/config.rs`, `src/table.rs`, `src/commands/mod.rs`,
  `src/commands/{hw,recommend,models,pull,config}.rs`, `crates/torsion-cli/tests/fixtures/rtx4060.json`,
  `tests/fixtures/no_gpu.json`
- Modify: `crates/torsion-cli/src/main.rs`, `Cargo.toml`, `tests/cli.rs`, `README.md` (Quickstart for `hw`,
  `recommend`, `models`, `pull`, `config`)

**Interfaces:**
- Consumes: everything above.
- Produces:
  - `paths::torsion_home() -> PathBuf` (`TORSION_HOME`, else Windows `dirs::config_dir()/torsion`, else
    `~/.torsion`), `config_path()`, `hw_cache_path()` (`home/hw.json`), `default_models_dir()` (`home/models`).
  - `Config { recommend: RecommendConfig, paths: PathsConfig, memory: MemoryConfig }` (serde, TOML) with
    `load(&Path) -> anyhow::Result<Config>` (missing file → defaults), `save(&self, &Path)`,
    `set(&mut self, key: &str, value: &str) -> anyhow::Result<()>`, `get(&self, key: &str) -> Option<String>`.
    Keys: `recommend.{quant, min_quant, max_quant, fit, min_speed, family, license, min_ctx}`,
    `paths.{models_dir, ollama_dir, lmstudio_dirs, hf_hub_dir, llama_cpp_dir}`, `memory.ram_safety_gb`; value
    `none` clears a key; unknown key → error `unknown key '<key>'`. Defaults: `recommend.quant = "q6_k"`,
    `memory.ram_safety_gb = 2.0`.
  - Commands: `hw [--measure] [--json]`; `recommend [--quant <q|any>] [--min-quant] [--max-quant] [--fit]
    [--min-speed] [--family] [--license] [--min-ctx <n|128K|1M>] [--json]` (flags override config);
    `models [--json]`; `pull <model>:<quant>`; `config set <key> <value>`, `config get <key>`, `config path`.
  - Test hooks: `TORSION_HW_PROFILE=<json>` replaces detection; `TORSION_CATALOG=<toml>` replaces the built-in
    catalog; `HF_ENDPOINT` redirects downloads.

Output: `recommend` prints the spec §5 table (`MODEL QUANT SIZE FIT EST. SPEED CONTEXT ENGINE`; size as decimal GB
with one decimal, `51.0G`; speed `~41 tok/s*`; context `32K`/`256K`/`1M`) and the footer `* estimate; replaced by
measured numbers after \`torsion tune\``; with no rows it prints `No models match these filters. Try --fit any or
--quant any.` `models` prints `NAME SOURCE ARCH QUANT SIZE STATUS` with status `catalog` (first-shard file name and
total size match a catalog quant), `untested` (architecture `qwen35` or `qwen4exp`), `unsupported`, or
`incomplete`. `hw` prints OS, CPU (brand, cores, features), RAM, each GPU (name, compute capability, VRAM,
bandwidth, `PCIe 4.0 x8`, driver), notes, and cached measurements if any; `--measure` runs and caches them.
`pull` shows an indicatif progress bar per file and prints the final path; an unknown spec fails listing catalog
ids.

- [ ] **Step 1: Write the failing tests** in `tests/cli.rs` (each with `TORSION_HOME` = a temp dir whose path
  contains a space and a non-ASCII character, e.g. `Torsion Hé`):

```rust
#[test] fn config_set_then_get_round_trips()        // set recommend.quant q5_k_m → get prints "q5_k_m"; config.toml exists
#[test] fn config_set_rejects_unknown_key()          // failure; stderr contains "unknown key"
#[test] fn recommend_json_defaults_to_q6k()          // rtx4060.json → every quant_name == "Q6_K"; first model_id "qwen4-35b-a3b"; fit != "doesn't fit"
#[test] fn recommend_quant_any_lists_three_qwen4_quants()
#[test] fn recommend_with_no_gpu_says_nothing_matches() // no_gpu.json → stdout contains "No models match"
#[test] fn models_lists_ollama_model_from_configured_dir() // paths.ollama_dir → fixture → "qwen3.5:9b" and "untested"
#[test] fn pull_unknown_model_lists_catalog_ids()    // failure; stderr contains "qwen4-35b-a3b"
#[test] fn pull_downloads_from_hf_endpoint()         // TORSION_CATALOG tiny catalog + local server → file exists, hash ok
```

  `rtx4060.json`: RTX 4060, cc (8, 9), VRAM 8,585,216,000 total / 7,600,000,000 free, bus 128, mem clock 8,501,000
  kHz, PCIe 4 x8; Ryzen 5 7600X, 6 physical / 12 logical, `avx2`, `avx512f`, `avx512_vnni`; RAM 33,393,000,000
  total / 24,000,000,000 available; no measurements.
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** `cargo test --workspace` → PASS.
- [ ] **Step 5: Verify on the author's machine:** `cargo run --release -p torsion-cli -- hw --measure` (expect the RTX
  4060, PCIe 4.0 x8, ~272 GB/s theoretical, H2D 10-14 GB/s, NVMe sequential several GB/s);
  `torsion recommend` (Qwen4 Q6_K row, fit `gpu+ram` or `gpu+ram+ssd`); `torsion recommend --quant any`;
  `torsion models` (Ollama and LM Studio models listed). Paste the outputs into the PR description.
- [ ] **Step 6: Commit** `feat(cli): hw, recommend, models, pull and config commands`.

### Task 12: Milestone wrap-up

- [ ] **Step 1:** `cargo fmt --all --check`, `cargo clippy --workspace --all-targets -- -D warnings`,
  `cargo test --workspace` → all pass locally; CI green on all three OSes.
- [ ] **Step 2:** Open the PR `feat/m0-m1-foundation` → `main` with the Task 11 outputs; use
  superpowers:finishing-a-development-branch.
