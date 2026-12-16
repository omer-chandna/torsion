# Torsion M1 Hardening (deferred review fixes) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fix every minor finding that the M0+M1 task reviews and the final whole-branch review deferred, so the
foundation is solid before M2 engine work starts.

**Architecture:** No new subsystems. Each task fixes one crate's deferred findings in place, with tests that pin the
fixed behavior. Two small public API changes ripple into the CLI in the same task: `NvidiaApi::devices` reports
per-device errors (Task 4), and `Budget::from_profile` loses the unused disk-space argument (Task 9). Items carried
to the M3/M4 plans (expert slice ranges, overlapped I/O / IoRing, per-volume and D2H measurements, a planner using
measured H2D, re-deriving the spec targets for the author's PCIe 3.0 x4 link) are out of scope.

**Tech Stack:** Rust 2024 (rustc 1.100.1), reqwest 0.12.28 blocking + rustls, C++17/CMake for the native library.

**Spec:** `docs/specs/2026-12-12-torsion-design.md` (with `docs/plans/2026-12-13-m0-m1-foundation.md`, the plan these
fixes complete)

## Global Constraints

- Platforms: Windows x64 and Linux x64 are the v1 targets; macOS must build and pass CPU tests in CI.
- Users need the NVIDIA driver only, never the CUDA toolkit: NVIDIA detection loads the driver libraries at runtime.
- No telemetry. Network access only for downloads the user asked for (`pull`) and the dev-only catalog scan.
- Config file: `~/.torsion/config.toml` on Linux/macOS, `%APPDATA%\torsion\config.toml` on Windows; `TORSION_HOME`
  overrides the directory. Models and `hw.json` live in `%LOCALAPPDATA%\torsion` on Windows.
- Fit class names exactly: `gpu`, `gpu+ram`, `gpu+ram+ssd`, `doesn't fit`. Free disk space does not affect fit.
- SDLC: branch `fix/m1-hardening` from `main`; conventional commit messages, one concern per commit; **no AI co-author
  trailers or AI attribution anywhere**.
- CI: `cargo fmt --all --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`
  on `ubuntu-latest`, `windows-latest`, `macos-latest`. Tests never touch the real network.
- Tests must not write more than 64 MiB of temp data each or allocate more than 64 MiB for benchmarks.
- License: Apache-2.0.

## Review Focus

- **A download that stalls mid-file** (dead peer, Wi-Fi drop without a reset): `pull` fails within the read
  timeout with a network error and keeps the `.part`, instead of hanging forever. Test in Task 6.
- **Two `torsion pull` runs for the same model at once**: the second refuses with a clear "already downloading"
  error and the first is unaffected. Test in Task 6.
- **File systems that accept direct I/O at open but reject it at read** (some network and FUSE file systems): the
  benchmark and streaming reads fall back to buffered reads with correct bytes, and the measurement says so. Tests
  in Task 3 and Task 5.
- **Multi-GPU or half-broken GPU setups** (one device failing a query, or a driver with no device): every working GPU
  is still listed and the note says what failed. Tests in Task 4.
- **Hand-edited `config.toml`** (a misspelled key, a relative path): a warning names the unknown key, and paths set
  through `config set` are stored absolute. Tests in Task 10.

---

### Task 1: Native build hygiene

**Files:**
- Modify: `crates/torsion-sys/build.rs`, `crates/torsion-sys/Cargo.toml`, `native/CMakeLists.txt`
- Test: `crates/torsion-sys/src/lib.rs` (unit test)

**Interfaces:**
- Consumes: nothing new.
- Produces: unchanged `torsion_sys::native_version()`, which still returns `CARGO_PKG_VERSION` exactly.

- [ ] **Step 1: Test.** Add `native_version_is_the_crate_version` asserting
  `torsion_sys::native_version() == env!("CARGO_PKG_VERSION")` (skip if an equivalent test already exists).
- [ ] **Step 2: Pre-release versions.** CMake's `project(VERSION)` accepts only numeric components, so a Cargo
  version such as `0.2.0-alpha.1` breaks the build. `build.rs` passes `TORSION_VERSION` =
  `{CARGO_PKG_VERSION_MAJOR}.{CARGO_PKG_VERSION_MINOR}.{CARGO_PKG_VERSION_PATCH}` and `TORSION_VERSION_FULL` =
  `CARGO_PKG_VERSION`. `CMakeLists.txt` defaults `TORSION_VERSION_FULL` to `TORSION_VERSION` and uses it for
  `TORSION_VERSION_STRING`. Verify: `cmake -S native -B <scratch> -G Ninja -DTORSION_VERSION=0.2.0
  -DTORSION_VERSION_FULL=0.2.0-alpha.1` configures without error.
- [ ] **Step 3: `links` key.** Add `links = "torsion_native"` to `[package]` in `crates/torsion-sys/Cargo.toml`.
- [ ] **Step 4: Native debug info.** Replace the forced `.profile("Release")` with: Cargo `PROFILE` `release` →
  `Release`, anything else → `RelWithDebInfo`. Both use the release CRT (`/MD`) on MSVC, so keep the comment that
  explains why `Debug` is never used.
- [ ] **Step 5: Verify.** `cargo build --workspace` and `cargo build --workspace --release` succeed, and
  `cargo test -p torsion-sys -p torsion-cli` passes.
- [ ] **Step 6: Commit** each concern separately (`build(sys): ...`).

### Task 2: GGUF parser and model

**Files:**
- Modify: `crates/torsion-gguf/src/{reader.rs,model.rs,error.rs,testutil.rs}`
- Test: `crates/torsion-gguf/tests/{parse.rs,split.rs}`

**Interfaces:**
- Produces: new `GgufError::DuplicateKey(String)` (message `duplicate metadata key {0}`); `GgufModel::tensor(name)`
  is O(1); `GgufModel::header.tensors` is empty after `open` (documented on the field: tensor infos of every shard,
  shard 0's included, live in `GgufModel::tensors`).

- [ ] **Step 1: Write the failing tests.**
  - `duplicate_metadata_key_is_rejected`: two `general.name` keys → `Err(GgufError::DuplicateKey(k))` with
    `k == "general.name"`.
  - `duplicate_tensor_name_is_rejected`: two tensors named `w` in one file → `Err(GgufError::BadTensor(m))` with
    `m` containing `duplicate tensor name`.
  - `duplicate_tensor_across_shards_is_rejected`: shards 1 and 2 both hold `a` → `Err(GgufError::BadSplit(m))`
    with `m` containing `a`.
  - `aligned_huge_offset_is_outside_the_file`: one F32 tensor whose offset is `u64::MAX - u64::MAX % 32`
    (aligned, so the alignment rule passes) → `BadTensor` containing `outside the file`. Craft the bytes by
    patching the builder's output.
  - `missing_middle_shard_is_named`: `m-00001-of-00003.gguf` and `m-00003-of-00003.gguf` present →
    `BadSplit` containing `missing shard 2 of 3` and `m-00002-of-00003.gguf`.
  - `split_count_on_a_plain_name_is_rejected`: `model.gguf` carrying `split.count = 2` → `BadSplit` containing
    `split.count`.
  - `single_shard_name_without_split_keys_opens_as_one_file`: `m-00001-of-00001.gguf` with no `split.*` keys →
    `Ok`, one shard, tensors listed. The same name *with* wrong `split.*` keys still fails as today.
  - `model_header_does_not_duplicate_tensors`: after `open`, `header.tensors.is_empty()` and `tensors.len()`
    equals the number written.
  - `builder_handles_zero_alignment`: `GgufBuilder` with `general.alignment = U32(0)` builds without panicking,
    and the reader returns `BadAlignment(0)` for it.
  - `builder_rejects_mixed_type_arrays`: `#[should_panic(expected = "one element type")]` on an array holding
    `U32` and `String`.
- [ ] **Step 2: Run them.** `cargo test -p torsion-gguf`: the new tests fail.
- [ ] **Step 3: Implement.**
  - Reader: reject a repeated metadata key with `DuplicateKey`, and a repeated tensor name with `BadTensor`.
  - Model: build a private `HashMap<String, usize>` name index during `open`, and reject a name already in it with
    `BadSplit`. Move each shard's `tensors` out of its `GgufFile` (`std::mem::take`) instead of cloning.
  - A file whose name is not split-shaped but whose `split.count` is above 1 → `BadSplit("<name> declares
    split.count N but is not named <prefix>-NNNNN-of-MMMMM.gguf")`.
  - A one-shard split name with no `split.count` key opens like a plain file.
  - Testutil: compute the layout with alignment 32 when the declared value is 0 or not a power of two, while still
    writing the declared value. Panic on an array mixing element types with a message containing
    `GGUF arrays hold one element type`.
- [ ] **Step 4: Verify.** `cargo test -p torsion-gguf -p torsion-fetch -p torsion-catalog` passes.
- [ ] **Step 5: Commit** (`fix(gguf): ...`, one concern each: duplicates, split naming, model storage and index,
  test builder).

### Task 3: Direct-I/O reads

**Files:**
- Modify: `crates/torsion-stream/src/{direct.rs,aligned.rs}`
- Test: `crates/torsion-stream/tests/direct.rs`, plus unit tests in `direct.rs`

**Interfaces:**
- Produces: `AlignedBuf::try_new(len: usize) -> io::Result<AlignedBuf>`, which gives `ErrorKind::OutOfMemory` when
  the layout overflows or allocation fails (`new` keeps its signature and panics through `try_new`).
  `DirectFile::is_direct()` can turn false after a read-time fallback.

- [ ] **Step 1: Write the failing tests.**
  - `read_range_with_huge_len_returns_the_tail`: `read_range(100, usize::MAX, &mut scratch)` on the pattern file
    returns exactly bytes `100..file_len`, without aborting.
  - `read_range_past_the_end_is_empty`: `read_range(u64::MAX - 10, 100, ..)` → `Ok(&[])`.
  - `try_new_reports_impossible_sizes`: `AlignedBuf::try_new(usize::MAX)` → `Err` with kind `OutOfMemory`.
  - Unit test `einval_at_read_time_falls_back_to_buffered`: through a `#[cfg(test)]` seam, make the first direct
    read fail with EINVAL (Unix) / OS error 87 (Windows). The bytes returned are still correct, `is_direct()` is
    then false, and later reads succeed.
- [ ] **Step 2: Run them.** `cargo test -p torsion-stream`: they fail or abort.
- [ ] **Step 3: Implement.**
  - `DirectFile` keeps its path. When a direct read fails with EINVAL / `ERROR_INVALID_PARAMETER` (87), it opens
    the path once without direct I/O (`OnceLock<File>`), retries the read there, and serves every later read from
    the buffered handle (`AtomicBool` behind `is_direct`).
  - `offset + done` uses `checked_add`; overflow → `InvalidInput("read offset overflows")`.
  - `read_range` clamps `len` to `self.len().saturating_sub(offset)` before sizing `scratch`, returns an empty
    slice without allocating when `offset >= len`, and grows `scratch` through `try_new`.
- [ ] **Step 4: Verify.** `cargo test -p torsion-stream -p torsion-hw` passes.
- [ ] **Step 5: Commit** (`fix(stream): ...`).

### Task 4: Hardware detection

**Files:**
- Modify: `crates/torsion-hw/src/{profile.rs,lib.rs,nvidia.rs,cpu.rs}`
- Test: `crates/torsion-hw/tests/{detect.rs,dll_search.rs}`

**Interfaces:**
- Produces: `NvidiaApi::devices(&self) -> Result<Vec<Result<GpuInfo, HwError>>, HwError>`. The outer error means
  the driver is unusable; an inner error is one device that failed, and its message names the device index
  (`device 1: cuDeviceGetAttribute(memory clock) failed with CUDA_ERROR_...`).

- [ ] **Step 1: Write the failing tests** (in `detect.rs`, with a fake `NvidiaApi`).
  - `one_failing_gpu_keeps_the_others`: fake returns `[Ok(rtx_4060), Err(Driver("device 1: boom"))]` → `gpus.len()
    == 1`, and one note contains `device 1: boom`.
  - `driver_without_devices_notes_no_gpu`: `Ok(vec![])` → notes == `["no NVIDIA GPU found"]`.
  - `driver_error_is_noted`: `Err(Driver("x"))` → no GPUs and a note containing `x`.
  - Unit test in `nvidia.rs` `no_device_result_is_named`: `cu_check(100, "cuInit")` → an error message containing
    `CUDA_ERROR_NO_DEVICE`.
  - x86 unit test in `cpu.rs` `features_respect_os_support`: every feature `arch_info` reports is also reported by
    `std::arch::is_x86_feature_detected!` for the same name (map `avx512_vnni`→`avx512vnni`,
    `avx512_bf16`→`avx512bf16`; skip `amx_int8`).
- [ ] **Step 2: Run them.** `cargo test -p torsion-hw`: compile or assertion failures.
- [ ] **Step 3: Implement.**
  - Per-device errors: `DriverNvidia::devices` returns them per device. `detect_with` lists the good devices and
    turns each bad one into a note `NVIDIA GPU skipped: <error>`.
  - `cuInit` or `cuDeviceGetCount` returning `CUDA_ERROR_NO_DEVICE` (100) → `Ok(vec![])`.
  - `cu_check` names the common codes (2 `CUDA_ERROR_OUT_OF_MEMORY`, 3 `CUDA_ERROR_NOT_INITIALIZED`,
    35 `CUDA_ERROR_INSUFFICIENT_DRIVER`, 100 `CUDA_ERROR_NO_DEVICE`, 999 `CUDA_ERROR_UNKNOWN`) and keeps the
    number for others.
  - Replace the one wide `unsafe` block in `devices()` with small blocks around each FFI call, each with a
    `SAFETY:` comment.
  - CPU features: use `std::arch::is_x86_feature_detected!`, which also checks that the OS saves the register
    state (XCR0), for every listed feature that macro knows on rustc 1.100. For `amx_int8`, if the macro does not
    support it on stable, require the cpuid bit plus OSXSAVE and XCR0 bits 17 and 18 (`_xgetbv(0)`).
  - `dll_search.rs`: remove a stale planted `nvcuda.dll` at test start instead of asserting, and delete the planted
    file in a `Drop` guard so a panic cannot leave it behind.
- [ ] **Step 4: Verify.** `cargo test --workspace` passes. On the author's machine,
  `cargo run -p torsion-cli -- hw` still lists the RTX 4060 and the same CPU features as before (`avx2 fma f16c
  avx512f avx512bw avx512vl avx512_vnni avx512_bf16`).
- [ ] **Step 5: Commit** (`fix(hw): ...`, one concern each).

### Task 5: Measurements and measurement cache

**Files:**
- Modify: `crates/torsion-hw/src/{measure.rs,cache.rs,nvidia.rs,lib.rs}`, `crates/torsion-cli/src/commands/{hw.rs,mod.rs}`
- Test: `crates/torsion-hw/tests/measure.rs`, `crates/torsion-cli/tests/cli.rs`

**Interfaces:**
- Produces:
  - `pub struct MeasureOptions { pub budget: Duration, pub disk_bench_bytes: u64, pub ram_bench_bytes: usize }`,
    whose `Default` is 2 s budget, 1 GiB disk file and 512 MiB RAM buffers. Check the CLI's current budget and use
    the same value.
  - `pub struct Measured { pub measurements: Measurements, pub cache_warning: Option<String> }`.
  - `load_or_measure(cache: &Path, profile: &HardwareProfile, models_dir: &Path, force: bool, opts:
    &MeasureOptions) -> Result<Measured, HwError>`.
  - `measure_disk(dir: &Path, opts: &MeasureOptions) -> io::Result<DiskMeasurement>`.
  - `measure_ram(threads: usize, opts: &MeasureOptions) -> f64`.
  - `DiskMeasurement` gains `#[serde(default)] pub direct: bool`.
  - All of these are re-exported from `torsion_hw`.

- [ ] **Step 1: Write the failing tests** (every test passes small `MeasureOptions`: 0.2 s, 64 MiB disk, 16 MiB RAM).
  - `disk_measurement_records_direct_io`: `measure_disk` on a temp dir → `direct == DirectFile::open(..).is_direct()`
    for a file on that dir.
  - `cached_disk_for_another_models_dir_is_ignored`: a matching cache whose `disk.path` is outside `models_dir`
    → `load_cached(cache, profile, models_dir)` returns `disk: None` and a `disk_error` containing `another folder`;
    with `disk.path` under `models_dir` the disk figure is returned unchanged.
  - `cache_hit_measures_a_missing_disk`: a matching cache with `disk: None` → `load_or_measure(.., force=false, ..)`
    returns `disk: Some(_)`, writes it to the cache, and keeps the cached RAM figure.
  - `corrupt_cache_is_replaced`: cache file containing `not json` → measures, then the cache parses.
  - `cache_write_failure_keeps_the_measurements`: cache path whose parent is a regular file → `Ok(Measured)` with
    `cache_warning.is_some()`.
  - `stale_bench_file_is_cleaned_up`: a pre-existing `.torsion-bench.tmp` in the dir → after `measure_disk` no
    `.torsion-bench*` file remains.
  - CLI `hw_measure_warns_when_cache_cannot_be_saved` (only if a test hook makes it reachable without a GPU;
    otherwise cover it with the library test above and say so in the report).
- [ ] **Step 2: Run them.** They fail to compile or fail.
- [ ] **Step 3: Implement.**
  - `direct` is true only when every reader handle reports `is_direct()` after the runs. `torsion hw` prints
    `(buffered read, page cache may inflate this)` after the disk line when it is false.
  - `load_cached(cache: &Path, profile: &HardwareProfile, models_dir: &Path) -> Option<Measurements>`: a cached
    disk figure whose `path` is not under `models_dir` is dropped (`disk: None`, `disk_error: Some("measured for
    another folder; run `torsion hw --measure`")`), so `recommend` never uses another drive's speed after
    `paths.models_dir` changes. Update the CLI caller.
  - Cache hit without `force` (`torsion hw --measure` always forces today; the library path must still be right):
    re-measure only the disk (when `disk` is `None` or its path is not under `models_dir`) and any profile GPU
    missing from `gpus`, then rewrite the cache when anything changed.
  - A failed cache write → `cache_warning = Some("could not save measurements to <path>: <error>")`. `torsion hw
    --measure` prints it as `warning: ...` on stderr.
  - Make the cache temp file name unique: `<name>.<pid>.<nanos>.<counter>.tmp`, with a process-wide `AtomicU64`.
  - `measure_ram`: a panicking copy thread re-raises its panic (`resume_unwind`) instead of counting 0 bytes.
    `timed_threads` joins every thread and then returns the first error.
  - Bench file: remove a leftover `.torsion-bench.tmp` before writing, and delete the bench file as soon as every
    reader handle is open. On Unix that unlinks it. On Windows `DirectFile` handles share delete access (std's
    default share mode), so the file becomes delete-pending and disappears when the handles close, even if the
    process is killed. Keep the `TempFile` guard for the write phase.
  - `measure_copies`: the success path releases the context, device buffers and pinned buffer explicitly
    (`fn release(self) -> Result<(), HwError>`, checking each `CUresult`). `Drop` stays as the error-path cleanup,
    with a comment that it cannot report failures.
  - Update the CLI call sites, with the CLI passing `MeasureOptions::default()`.
- [ ] **Step 4: Verify.** `cargo test --workspace` passes. On the author's machine, `cargo run -p torsion-cli --
  hw --measure --force` prints `Disk:` with a GB/s figure and leaves no `.torsion-bench*` file in the models dir.
- [ ] **Step 5: Commit** (`fix(hw): ...` / `test(hw): ...`, one concern each).

### Task 6: Download robustness

**Files:**
- Modify: `crates/torsion-fetch/src/{download.rs,lib.rs}`, `crates/torsion-cli/src/commands/pull.rs`
- Test: `crates/torsion-fetch/tests/download.rs`

**Interfaces:**
- Produces:
  - `Downloader::with_read_timeout(self, Duration) -> Self`; the default is 60 s.
  - `Progress::Rehashing { done: u64, total: u64 }`.
  - `FetchError::Busy(PathBuf)`, with the message `another torsion pull is downloading {path}`.

- [ ] **Step 1: Write the failing tests** (local `tiny_http` servers as today).
  - `stalled_server_times_out_and_keeps_the_part`: the server sends headers and 1 KiB, then sleeps 5 s. With
    `with_read_timeout(1 s)` the call returns `FetchError::Network` in under 4 s, and the `.part` holds 1 KiB.
  - `resume_with_wrong_content_range_restarts`: `.part` of 1000 bytes, and the server answers 206 with
    `Content-Range: bytes 0-…/N` → the downloader restarts with a plain GET, and the file verifies.
  - `malformed_content_range_restarts`: 206 with `Content-Range: garbage` → same outcome.
  - `oversized_body_is_cut_at_size`: the server sends the file plus 100 extra bytes → `Ok`, and the file length
    equals `size`.
  - `oversized_part_is_discarded`: `.part` longer than `size` → fresh download, `Ok`.
  - `complete_part_is_verified_without_a_request`: `.part` equal to the file → `Ok`, and the server saw 0
    requests.
  - `complete_part_with_bad_hash_is_deleted`: → `HashMismatch`, and the part is gone.
  - `range_not_satisfiable_is_reported`: 416 → `Http { status: 416, .. }`, and the part is kept.
  - `rehash_reports_progress`: a 3 MiB part → at least one `Rehashing` event before `Started`.
  - `concurrent_download_of_the_same_file_is_refused`: hold the lock file with `File::try_lock` in the test →
    `Err(FetchError::Busy(_))`.
  - `check_space_needs_no_spare_when_nothing_remains`: every file already complete and a space fn returning 0 →
    `Ok`.
  - `remaining_bytes_ignores_an_oversized_part`: `.part` longer than `size` → `remaining_bytes == size`.
  - Remove the dead `let _ = &a_data;`.
- [ ] **Step 2: Run them.** They fail.
- [ ] **Step 3: Implement.**
  - The client uses `.timeout(read_timeout)`. In reqwest 0.12.28 the blocking client applies this to the wait for
    response headers and to each body `read`, not to the whole transfer, so a long download is never cut off. Write
    a comment saying so.
  - On 206, parse `Content-Range: bytes S-E/T`. If it is missing or malformed, or `S != part_len`, or
    `T != size`, truncate the part and retry once with a plain GET; a second mismatch is a `Network` error.
  - Write at most `size - written` bytes and stop reading at `size`; the hash then decides.
  - While re-hashing a part, emit `Rehashing` every 64 MiB and at the end. `pull` shows `checking partial
    download` with the bar at `done/total`.
  - Lock `<dest>.lock` with `std::fs::File::try_lock` for the whole call (`WouldBlock` → `Busy`), and remove it
    after success (best effort).
  - `check_space`: when everything is already present, return `Ok` without asking for free space.
    `remaining_bytes` counts a part longer than `size` as 0 progress.
- [ ] **Step 4: Verify.** `cargo test -p torsion-fetch -p torsion-cli` passes.
- [ ] **Step 5: Commit** (`fix(fetch): ...`, one concern each). Record in the report that the stall timeout
  supersedes the M0+M1 ruling that disabled reqwest's timeout.

### Task 7: Hugging Face listing, URLs and token scope

**Files:**
- Modify: `crates/torsion-fetch/src/{hf.rs,download.rs}`
- Test: `crates/torsion-fetch/tests/download.rs`

**Interfaces:**
- Produces: `HfFile::url` percent-encodes. `hf_tree` follows pagination. Tokens are scoped to the endpoint's exact
  origin.

- [ ] **Step 1: Write the failing tests.**
  - `token_needs_the_same_scheme_and_port`: endpoint `http://127.0.0.1:A` with a token; a file URL on
    `http://127.0.0.1:B` gets no `Authorization` header. Endpoint `https://h` and URL `http://h/x` → none. The same
    origin still gets the header.
  - `paths_are_percent_encoded`: a path `dir/a b#c.gguf` → the server sees `/repo/resolve/rev/dir/a%20b%23c.gguf`.
    A revision `refs/pr/1` is sent as `refs%2Fpr%2F1`.
  - `hf_tree_follows_next_links`: page 1 returns `Link: <{endpoint}/api/...&cursor=2>; rel="next"` → entries from
    both pages. A `next` link to another origin is not followed, and stops with what was collected.
  - `windows_device_names_and_trailing_dots_are_rejected`: paths `CON`, `nul.gguf`, `com1.txt`, `lpt9`, `a./b`,
    `x ` → `UnsafePath` on every OS. `console.gguf` and `a.b/c` are still accepted.
- [ ] **Step 2: Run them.** They fail.
- [ ] **Step 3: Implement.** Build URLs with `reqwest::Url` and `path_segments_mut().push(..)` for each segment
  of repo and path, and push the revision as one segment. Follow `rel="next"` links up to 100 pages, same-origin
  only. Compare scheme, host and port (`port_or_known_default`) to attach the token. In `check_segments`, reject
  reserved device names (`CON PRN AUX NUL COM1-COM9 LPT1-LPT9`, case-insensitive, with or without an extension) and
  segments ending in `.` or a space.
- [ ] **Step 4: Verify.** `cargo test -p torsion-fetch -p torsion-catalog` passes.
- [ ] **Step 5: Commit** (`fix(fetch): ...`, one concern each).

### Task 8: Model discovery and shared environment helpers

**Files:**
- Create: `crates/torsion-fetch/src/env.rs`
- Modify: `crates/torsion-fetch/src/{discover.rs,download.rs,lib.rs}`, `crates/torsion-cli/src/commands/mod.rs`
- Test: `crates/torsion-fetch/tests/discover.rs`

**Interfaces:**
- Produces:
  - `torsion_fetch::env_path(key: &str) -> Option<PathBuf>`: unset or empty → `None`.
  - `torsion_fetch::hf_home() -> Option<PathBuf>`: `HF_HOME`, else `~/.cache/huggingface`.
  - `DiscoveryRoots::from_env(torsion_models: &Path, home: Option<&Path>, env: &dyn Fn(&str) -> Option<PathBuf>)
    -> DiscoveryRoots`. `default_for_user` calls it with the real environment.

- [ ] **Step 1: Write the failing tests.**
  - `env_precedence`: with `from_env` and a fake env:
    - `HF_HUB_CACHE` beats `HF_HOME/hub`, which beats `~/.cache/huggingface/hub`.
    - `OLLAMA_MODELS` beats `~/.ollama/models`.
    - `LLAMA_CACHE` beats the platform default.
  - `ollama_hostile_digest_is_skipped`: a manifest whose model-layer digest is `sha256:../../x` → skipped with one
    warning, and nothing outside `blobs/` is read.
  - `ollama_manifest_without_model_layer_is_skipped_silently`.
  - `ollama_wrong_depth_manifest_is_skipped_silently`. Add a code comment saying why: Ollama keeps manifests at
    exactly `host/namespace/model/tag`.
  - `symlink_loop_does_not_hang` (`#[cfg(unix)]`): a dir symlinked to its parent → `discover` returns.
  - `single_shard_split_name_is_complete`: `m-00001-of-00001.gguf` without `split.*` keys → `complete == true`.
  - `plain_name_with_split_count_is_incomplete`: `m.gguf` with `split.count = 2` → `complete == false`, and one
    warning.
  - Extend `skips_junk_and_partial_files_with_warnings` to assert the exact warning count.
- [ ] **Step 2: Run them.** They fail.
- [ ] **Step 3: Implement.**
  - Move `env_path` and the HF home lookup into `env.rs`. Use them from `discover.rs`, `download.rs`
    (`token_from_env`) and the CLI's `commands/mod.rs`, deleting the duplicates.
  - Mark a plain-named file with `split.count > 1` incomplete, with a warning.
  - The single-shard case follows from Task 2's `GgufModel::open` change.
- [ ] **Step 4: Verify.** `cargo test --workspace` passes.
- [ ] **Step 5: Commit** (`refactor(fetch): ...`, `fix(fetch): ...`, `test(fetch): ...`).

### Task 9: Catalog, estimates and recommend

**Files:**
- Modify:
  - `crates/torsion-catalog/src/{scan.rs,estimate.rs,recommend.rs,schema.rs,lib.rs}`
  - `crates/torsion-cli/src/commands/{recommend.rs,mod.rs}`
  - `CONTRIBUTING.md`
- Test: `crates/torsion-catalog/tests/{catalog.rs,recommend.rs}`, unit tests in `scan.rs`

**Interfaces:**
- Produces:
  - `Budget::from_profile(p: &HardwareProfile, ram_safety_bytes: u64) -> Budget`; the `disk_free_bytes` field is
    removed.
  - New `CatalogError::MissingHash(String)`.

- [ ] **Step 1: Write the failing tests.**
  - `zero_measured_bandwidth_uses_defaults`: measured RAM copy 0.0 and disk seq read 0.0 → `ram_bw == 40e9` and
    `ssd_bw == 3e9` (the unmeasured defaults); the same for NaN and negative values.
  - `zero_estimate_is_none`: a budget with `gpu_bw = 0.0` → every non-`DoesntFit` row has `est_tok_s == None`.
  - `whole_moe_on_gpu_is_gpu_fit`: a budget with ample VRAM → `FitClass::Gpu` and placement all VRAM.
  - `context_grows_with_spare_vram`: two budgets differing by `kv(65536) - kv(32768)` VRAM → contexts 32768 and
    65536.
  - `unranked_quant_is_excluded_by_bounds`: a catalog quant named `IQ2_XXS` (no rank) → excluded when `min_quant`
    or `max_quant` is set, included otherwise.
  - (The deferred test "SSD share with disk_free < total gives doesn't fit" is obsolete: free disk space no longer
    affects fit.)
  - Replace `quant_rank_orders_by_bits` with one that asserts the full order of `known_quants()`.
  - `qwen4_q6k_matches_the_published_files`: also assert `repo == "unsloth/Qwen4-35B-A3B-GGUF"`, `revision ==
    "3260a77d6f04ad2a5b227b1915b6a1d148140fad"`, and each file's 64-hex `sha256` (copy the values from
    `catalog.toml`).
  - `find_trims_the_id`: `find(" qwen4-35b-a3b :q6_k")` → `Some`.
  - `scan.rs` unit tests, `names_from`:
    - `dir/Model-UD-Q6_K-00001-of-00002.gguf` → `("Q6_K", "UD-Q6_K")`
    - `Model-Q4_K_M.gguf` → `("Q4_K_M", "Q4_K_M")`
    - `x-of-y.gguf`, `ab-of-00002.gguf` and a non-ASCII `é-of-1.gguf` do not panic.
  - Empty `sha256` in a tree entry → `Err(CatalogError::MissingHash(path))`.
  - The scan test joins its server thread.
- [ ] **Step 2: Run them.** They fail.
- [ ] **Step 3: Implement.**
  - A measured RAM copy or disk read that is not finite and positive is treated as unmeasured. `recommend` maps an
    estimate that is not finite and positive to `None`.
  - Remove `disk_free_bytes`. The CLI's `recommend` no longer queries free space; delete `disk_free_near` if
    nothing else uses it.
  - `scan.rs`: `saturating_add`, panic-free `names_from` (no `i - 6` slicing; work on the `-NNNNN-of-MMMMM` suffix
    with `strip_suffix` / `rsplit_once` on char boundaries), and reject an empty `sha256`.
  - `find` trims the id.
  - Add field docs on `Filters`, `Budget` and `Placement`.
  - `CONTRIBUTING.md`: `TORSION_DISK_FREE` affects download space checks only.
- [ ] **Step 4: Verify.** `cargo test --workspace` passes.
- [ ] **Step 5: Commit** (`fix(catalog): ...`, `test(catalog): ...`, `docs: ...`).

### Task 10: CLI polish

**Files:**
- Modify:
  - `crates/torsion-cli/src/{config.rs,commands/mod.rs,commands/recommend.rs,commands/pull.rs,commands/models.rs,commands/config.rs}`
  - `crates/torsion-hw/src/profile.rs`
- Test: `crates/torsion-cli/tests/cli.rs`, unit tests in `config.rs` and `models.rs`

**Interfaces:**
- Produces:
  - `GpuBackend::as_str(&self) -> &'static str` (`Cuda` → `"cuda"`).
  - `config::unknown_keys(text: &str) -> Vec<String>`, which returns dotted keys not in `KEYS`.
  - `config::parse_speed` becomes `pub` and is the clap `value_parser` for `--min-speed`.

- [ ] **Step 1: Write the failing tests.**
  - `min_speed_rejects_bad_values`: `recommend --min-speed -1`, `NaN` and `inf` each exit non-zero, with stderr
    containing `invalid speed`.
  - `pull_unknown_quant_of_known_model`: `pull qwen4-35b-a3b:q8_0` → stderr contains `has no quant 'q8_0'` and
    lists `UD-Q6_K, UD-Q5_K_M, UD-Q4_K_M` (the labels in catalog order).
  - `engine_column_follows_the_gpu_backend`: with the RTX 4060 fixture the ENGINE cell is `qwen4exp/cuda`. With a
    no-GPU fixture and `--fit any`, it is `qwen4exp`.
  - `unknown_config_keys_warn`: a `config.toml` with `[recommend] quantt = "q4_k_m"` → any command prints
    `warning:` and `recommend.quantt` on stderr and still succeeds.
  - `config_set_stores_absolute_paths`: `config set paths.models_dir rel/dir` (cwd = temp dir) → `config get
    paths.models_dir` prints an absolute path ending in `rel/dir` (or `rel\dir`).
  - `config_save_is_atomic`: after `config set`, no `config.toml.*.tmp` remains next to `config.toml`.
  - `models.rs` unit test `status_precedence`: an incomplete catalog model → `incomplete`; a complete catalog model
    → `catalog`; an unknown supported architecture → `untested`; an unsupported one → `unsupported`.
- [ ] **Step 2: Run them.** They fail.
- [ ] **Step 3: Implement.**
  - `pull`: when the model id matches but the quant does not, the error is `model '<id>' has no quant '<q>';
    available: <labels>`.
  - The ENGINE cell is `{engine}/{backend}` from the first GPU, or `{engine}` without one.
  - `commands::load_config` prints `warning: <config path>: unknown key '<k>' ignored` for each unknown key.
  - `Config::save` writes `<file>.<pid>.tmp`, then renames it over the file.
  - `config set paths.*` stores `std::path::absolute(value)`. For `lmstudio_dirs` that applies to each entry, and
    `none` still clears.
  - The `--min-ctx` help text gains: `rows that don't fit have no context and are hidden by this filter`.
- [ ] **Step 4: Verify.** `cargo fmt --all --check`, `cargo clippy --workspace --all-targets -- -D warnings` and
  `cargo test --workspace` all pass.
- [ ] **Step 5: Commit** (`fix(cli): ...`, one concern each).
