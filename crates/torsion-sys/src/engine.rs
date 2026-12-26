//! Safe view of the engine C ABI (`native/include/torsion/engine.h`).
//!
//! An [`EngineDesc`] describes one engine (the built-in CPU toy engine, or one from the CUDA
//! plugin) and creates [`NativeEngine`] instances. Anything obtained from a plugin keeps the
//! plugin library alive, so the library is never unloaded while an engine exists.

use std::cell::Cell;
use std::ffi::{CStr, CString, c_char, c_void};
use std::fmt;
use std::marker::PhantomData;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::ptr;
use std::sync::Arc;
use std::time::Duration;

use libloading::Library;

use crate::io::{HostIo, Placement, Request};

/// Most columns in one round (`target[16]` / `draft[16]`).
pub const MAX_ROUND_COLS: usize = 16;

/// Kinds reported by [`Engine::profile`].
pub const PROFILE_KINDS: usize = 8;

// ---------------------------------------------------------------------------------------------
// C layout

#[repr(C)]
struct RawTunable {
    name: *const c_char,
    kind: i32,
    min: i32,
    max: i32,
    def: i32,
    enum_names: *const *const c_char,
}

#[repr(C)]
#[derive(Default)]
struct RawModelInfo {
    vocab: i32,
    n_layers: i32,
    d_model: i32,
    max_seq: i32,
    has_mtp: i32,
    max_cols: i32,
    n_snapshot_slots: i32,
    vram_bytes: u64,
}

#[repr(C)]
struct RawSnap {
    pos: i32,
    slot: i32,
}

#[repr(C)]
struct RawRoundIn {
    g: i32,
    kind: i32,
    k: i32,
    k_mtp: i32,
    lookup: *const i32,
}

#[repr(C)]
struct RawRoundOut {
    k: i32,
    gate_rejected: i32,
    target: [i32; MAX_ROUND_COLS],
    draft: [i32; MAX_ROUND_COLS],
    first_ms: f32,
    chain_ms: f32,
    verify_ms: f32,
}

#[repr(C)]
struct RawHostIo {
    ctx: *mut c_void,
    read_at: unsafe extern "C" fn(*mut c_void, i32, u64, u64, *mut c_void) -> RawStatus,
    submit: unsafe extern "C" fn(*mut c_void, i32, u64, u64, *mut c_void, u64) -> RawStatus,
    poll: unsafe extern "C" fn(*mut c_void, i32, *mut RawReadDone, i32, *mut i32) -> RawStatus,
    cancel: unsafe extern "C" fn(*mut c_void),
}

#[repr(C)]
struct RawReadDone {
    tag: u64,
    status: RawStatus,
}

#[repr(C)]
struct RawPlacement {
    vram_expert_bytes: u64,
    ram_expert_bytes: u64,
    ram_pageable_bytes: u64,
    expert_tier: *const u8,
    n_moe_layers: i32,
    n_experts: i32,
    files: *const *const c_char,
    n_files: i32,
}

#[repr(C)]
struct RawExpertStats {
    hits: [u64; 3],
    bytes_in: [u64; 3],
    stall_ms: f64,
    cpu_ms: f64,
    cpu_uses: u64,
    promoted: u64,
    lookahead_runs: u64,
    predicted: u64,
    predicted_used: u64,
    direct_reads: u64,
    file_waits: u64,
    file_wait_ms: f64,
    ram_pinned_bytes: u64,
    ram_pageable_bytes: u64,
    n_layers: i32,
    n_experts: i32,
    layer_hits: *mut u64,
    expert_uses: *mut u64,
}

#[repr(C)]
struct RawEngine {
    _private: [u8; 0],
}

type RawStatus = i32;

#[repr(C)]
struct RawDesc {
    name: *const c_char,
    backend: *const c_char,
    architectures: *const *const c_char,
    n_architectures: i32,
    min_compute: i32,
    tunables: *const RawTunable,
    n_tunables: i32,
    vram_bytes: unsafe extern "C" fn(
        *const c_char,
        i32,
        *const i32,
        *const RawPlacement,
        *mut u64,
    ) -> RawStatus,
    create: unsafe extern "C" fn(
        *const c_char,
        i32,
        *const i32,
        *const RawPlacement,
        *const RawHostIo,
        *mut *mut RawEngine,
        *mut RawModelInfo,
    ) -> RawStatus,
    destroy: unsafe extern "C" fn(*mut RawEngine),
    prefill: unsafe extern "C" fn(
        *mut RawEngine,
        *const i32,
        i32,
        i32,
        *const RawSnap,
        i32,
        *mut i32,
        *mut f32,
    ) -> RawStatus,
    forward: unsafe extern "C" fn(*mut RawEngine, *const i32, i32, i32, *mut i32) -> RawStatus,
    round: unsafe extern "C" fn(*mut RawEngine, *const RawRoundIn, *mut RawRoundOut) -> RawStatus,
    commit: unsafe extern "C" fn(*mut RawEngine, i32) -> RawStatus,
    snapshot: unsafe extern "C" fn(*mut RawEngine, i32) -> RawStatus,
    restore: unsafe extern "C" fn(*mut RawEngine, i32) -> RawStatus,
    drop_slot: unsafe extern "C" fn(*mut RawEngine, i32) -> RawStatus,
    profile: unsafe extern "C" fn(*mut RawEngine, *mut f32, *mut i32, i32) -> RawStatus,
    /// NULL: the engine has no expert statistics (`Status::Unsupported`).
    expert_stats: Option<unsafe extern "C" fn(*mut RawEngine, *mut RawExpertStats) -> RawStatus>,
    /// NULL: tunables are for create only (`Status::Unsupported`).
    set_tunables: Option<unsafe extern "C" fn(*mut RawEngine, *const i32) -> RawStatus>,
}

type LastErrorFn = unsafe extern "C" fn() -> *const c_char;
type EnginesFn = unsafe extern "C" fn(*mut i32) -> *const RawDesc;

unsafe extern "C" {
    fn torsion_last_error() -> *const c_char;
    fn torsion_builtin_engines(n: *mut i32) -> *const RawDesc;
}

// ---------------------------------------------------------------------------------------------
// Errors

/// Failure status of an engine call (`torsion_status` other than `TORSION_OK`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    Invalid,
    Oom,
    Device,
    Io,
    Unsupported,
    /// A status code this host does not know.
    Unknown(i32),
}

impl Status {
    pub(crate) fn from_raw(raw: i32) -> Self {
        match raw {
            1 => Self::Invalid,
            2 => Self::Oom,
            3 => Self::Device,
            4 => Self::Io,
            5 => Self::Unsupported,
            other => Self::Unknown(other),
        }
    }
}

/// An engine call failed: its status and the engine's message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineError {
    pub status: Status,
    pub message: String,
}

impl EngineError {
    fn host(status: Status, message: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
        }
    }
}

impl fmt::Display for EngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "engine error ({:?}): {}", self.status, self.message)
    }
}

impl std::error::Error for EngineError {}

// ---------------------------------------------------------------------------------------------
// Plain data

/// What the engine reports about a created model (`torsion_model_info`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelInfo {
    pub vocab: usize,
    pub n_layers: usize,
    pub d_model: usize,
    pub max_seq: usize,
    pub has_mtp: bool,
    /// Most columns one `forward` or `round` call takes.
    pub max_cols: usize,
    pub n_snapshot_slots: usize,
    pub vram_bytes: u64,
}

/// A snapshot taken during prefill: the prefix `[0, pos)` goes into `slot`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Snap {
    pub pos: usize,
    pub slot: usize,
}

/// Result of [`Engine::prefill`].
#[derive(Debug, Clone, PartialEq)]
pub struct Prefill {
    /// Argmax after the last column.
    pub first: i32,
    /// The last column's logits (`vocab` floats) when asked for.
    pub logits: Option<Vec<f32>>,
}

/// Where a round's drafts come from (`TORSION_ROUND_*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RoundKind {
    Mtp,
    Lookup,
    LookupGated,
}

impl RoundKind {
    fn raw(self) -> i32 {
        match self {
            Self::Mtp => 0,
            Self::Lookup => 1,
            Self::LookupGated => 2,
        }
    }
}

/// One speculative round (`torsion_round_in`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RoundIn {
    /// The last chosen token, not yet fed to the engine.
    pub g: i32,
    pub kind: RoundKind,
    /// Lookup drafts to use (`lookup.len()` must be at least `k`).
    pub k: usize,
    /// MTP drafts to make.
    pub k_mtp: usize,
    pub lookup: Vec<i32>,
}

/// Outcome of a round (`torsion_round_out`); `target` and `draft` hold `k + 1` entries.
#[derive(Debug, Clone, PartialEq)]
pub struct RoundOut {
    pub k: usize,
    pub gate_rejected: bool,
    /// `target[i]`: argmax of column `i`.
    pub target: Vec<i32>,
    /// `draft[i]`: token fed at column `i` (`draft[0]` is `g`).
    pub draft: Vec<i32>,
    pub first_ms: f32,
    pub chain_ms: f32,
    pub verify_ms: f32,
}

/// What kind of value a tunable takes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TunableKind {
    Int,
    Bool,
    /// Value `i` is `names[i]`.
    Enum(Vec<String>),
}

/// Expert traffic since create (`torsion_expert_stats`); index `i` of an array is tier `i`
/// (`TIER_VRAM`, `TIER_RAM`, `TIER_FILE`).
///
/// A prefill may read its prompt a second time if experts took too long to come. The counts of uses
/// (`hits`, `layer_hits`, `cpu_uses`, `expert_uses`) are then those of the second time alone; all
/// others are of what was really done.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ExpertStats {
    /// Uses (one per column and chosen expert) by the tier the expert was found in, wherever it was
    /// then computed.
    pub hits: [u64; 3],
    /// Bytes copied from RAM to VRAM, and bytes read from the files.
    pub bytes_in: [u64; 3],
    /// Time the GPU's compute stream stood still for experts: waiting for their copies, for the
    /// host to find, read or schedule them, or for the CPU to compute them.
    pub stall_ms: f64,
    /// Time the CPU spent computing experts, file reads excluded.
    pub cpu_ms: f64,
    /// Uses computed on the CPU, a part of the sum of `hits`.
    pub cpu_uses: u64,
    /// Experts copied to VRAM in the background, for later tokens.
    pub promoted: u64,
    /// Layers in which the GPU predicted the experts of later ones.
    pub lookahead_runs: u64,
    /// Experts read from the files because they were predicted for a layer.
    pub predicted: u64,
    /// Of those, chosen by that layer.
    pub predicted_used: u64,
    /// Experts read from the files because a layer had chosen them.
    pub direct_reads: u64,
    /// Experts the host still waited for after it had computed all others of their layer.
    pub file_waits: u64,
    /// The time it waited for them.
    pub file_wait_ms: f64,
    /// Pinned memory the RAM tier got, at most [`Placement::ram_expert_bytes`].
    pub ram_pinned_bytes: u64,
    /// Ordinary memory the RAM tier got, at most [`Placement::ram_pageable_bytes`].
    pub ram_pageable_bytes: u64,
    /// Hits per layer and tier.
    pub layer_hits: Vec<[u64; 3]>,
    /// Experts per layer, the row length of `expert_uses`.
    pub n_experts: usize,
    /// `[layer * n_experts + expert]`: how many passes used the expert, each counted once however many
    /// of its columns chose it.
    pub expert_uses: Vec<u64>,
}

impl ExpertStats {
    /// One line about the RAM tier as allocated.
    pub fn ram_tier(&self) -> String {
        format!(
            "RAM tier allocated: {} MiB pinned, {} MiB ordinary memory",
            self.ram_pinned_bytes >> 20,
            self.ram_pageable_bytes >> 20
        )
    }

    /// One line about the experts read from the files while decoding, and how well they were
    /// predicted.
    pub fn file_reads(&self) -> String {
        let percent = |part: u64, of: u64| 100.0 * part as f64 / of.max(1) as f64;
        let needed = self.predicted_used + self.direct_reads;
        format!(
            "file reads: {needed} experts needed, {:.1}% of them predicted; {} read ahead, {:.1}% of them used; \
             waited for {} experts, {:.1} ms",
            percent(self.predicted_used, needed),
            self.predicted,
            percent(self.predicted_used, self.predicted),
            self.file_waits,
            self.file_wait_ms
        )
    }
}

/// A knob the engine exposes (`torsion_tunable`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tunable {
    pub name: String,
    pub kind: TunableKind,
    pub min: i32,
    pub max: i32,
    pub default: i32,
}

// ---------------------------------------------------------------------------------------------
// Engine trait

/// The operations every engine offers. See `engine.h` for the exact contracts.
pub trait Engine {
    fn info(&self) -> &ModelInfo;
    /// `tokens` is the whole sequence; columns `[start, len)` are computed. `start == 0` resets
    /// the engine; otherwise the caller has just restored a slot holding `[0, start)`, and
    /// `tokens[..start]` must equal the sequence the engine holds.
    fn prefill(
        &mut self,
        tokens: &[i32],
        start: usize,
        snaps: &[Snap],
        want_logits: bool,
    ) -> Result<Prefill, EngineError>;
    /// Plain greedy over `tokens` at `pos..`: the argmax per column (reference only). `pos` must be
    /// the committed end; going back means `restore`.
    fn forward(&mut self, tokens: &[i32], pos: usize) -> Result<Vec<i32>, EngineError>;
    fn round(&mut self, r: &RoundIn) -> Result<RoundOut, EngineError>;
    /// `n` = accepted drafts + 1; required after every `round`.
    fn commit(&mut self, n: usize) -> Result<(), EngineError>;
    fn snapshot(&mut self, slot: usize) -> Result<(), EngineError>;
    /// The next pass must be `prefill` (start = the slot's position) or `forward`; a `round`
    /// before either is `Status::Invalid`. Fails with `Status::Invalid` once the KV cache no
    /// longer holds the slot's prefix (a later pass rewrote part of it).
    fn restore(&mut self, slot: usize) -> Result<(), EngineError>;
    fn drop_slot(&mut self, slot: usize) -> Result<(), EngineError>;
    /// `(total ms, count)` per profile kind ([`PROFILE_KINDS`] entries).
    fn profile(&mut self) -> Result<Vec<(f32, i32)>, EngineError>;
    /// Expert statistics; `Status::Unsupported` for an engine without experts.
    fn expert_stats(&mut self) -> Result<ExpertStats, EngineError> {
        Err(EngineError::host(
            Status::Unsupported,
            "this engine has no expert statistics",
        ))
    }
    /// Makes of this engine what `create` would have made with these tunables (one value per tunable, or
    /// none for the defaults), without loading the model again: it holds no sequence and its expert
    /// caches are as they were after `create`. `Status::Invalid` for a value out of range and
    /// `Status::Unsupported` if only `create` can set one of those that differ: nothing has changed then,
    /// and it keeps its sequence. After any other error it holds no sequence, runs with the old tunables
    /// or the new ones, and may lack experts in its caches: slower, but not wrong.
    fn set_tunables(&mut self, _values: &[i32]) -> Result<(), EngineError> {
        Err(EngineError::host(
            Status::Unsupported,
            "this engine takes tunables only when it is created",
        ))
    }
}

// ---------------------------------------------------------------------------------------------
// Descriptors

unsafe extern "C" fn no_last_error() -> *const c_char {
    ptr::null()
}

/// Safe view of one engine descriptor. Cheap to clone; holds the plugin library (if any) alive.
#[derive(Clone)]
pub struct EngineDesc {
    raw: *const RawDesc,
    last_error: LastErrorFn,
    /// The plugin this descriptor came from; `None` for built-in engines.
    _lib: Option<Arc<Library>>,
}

// SAFETY: a descriptor is immutable static data plus function pointers into code that
// stays loaded for as long as `_lib` (or the executable) lives; the engine functions
// taking a descriptor are required to be callable from any thread.
unsafe impl Send for EngineDesc {}
// SAFETY: as above; nothing behind `raw` is ever mutated.
unsafe impl Sync for EngineDesc {}

impl fmt::Debug for EngineDesc {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EngineDesc")
            .field("name", &self.name())
            .field("backend", &self.backend())
            .finish()
    }
}

fn cstr(p: *const c_char) -> String {
    if p.is_null() {
        return String::new();
    }
    // SAFETY: the engine contract says descriptor strings are static NUL-terminated.
    unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
}

impl EngineDesc {
    fn d(&self) -> &RawDesc {
        // SAFETY: `raw` points at a descriptor that outlives `self` (static, or kept
        // alive by `_lib`).
        unsafe { &*self.raw }
    }

    pub fn name(&self) -> String {
        cstr(self.d().name)
    }

    pub fn backend(&self) -> String {
        cstr(self.d().backend)
    }

    /// GGUF architectures the engine can run.
    pub fn architectures(&self) -> Vec<String> {
        let d = self.d();
        (0..d.n_architectures.max(0) as usize)
            // SAFETY: the array holds `n_architectures` string pointers.
            .map(|i| cstr(unsafe { *d.architectures.add(i) }))
            .collect()
    }

    /// Minimum compute capability (e.g. 80 for sm_80); 0 when it does not apply.
    pub fn min_compute(&self) -> i32 {
        self.d().min_compute
    }

    pub fn tunables(&self) -> Vec<Tunable> {
        let d = self.d();
        (0..d.n_tunables.max(0) as usize)
            .map(|i| {
                // SAFETY: the array holds `n_tunables` entries.
                let t = unsafe { &*d.tunables.add(i) };
                let kind = match t.kind {
                    0 => TunableKind::Int,
                    1 => TunableKind::Bool,
                    _ => TunableKind::Enum(
                        (0..=(t.max - t.min).max(0) as usize)
                            // SAFETY: an enum tunable has `max + 1` names.
                            .map(|j| cstr(unsafe { *t.enum_names.add(j) }))
                            .collect(),
                    ),
                };
                Tunable {
                    name: cstr(t.name),
                    kind,
                    min: t.min,
                    max: t.max,
                    default: t.def,
                }
            })
            .collect()
    }

    fn error(&self, status: RawStatus) -> EngineError {
        // SAFETY: returns a thread-local NUL-terminated string valid until the next call.
        let msg = cstr(unsafe { (self.last_error)() });
        EngineError {
            status: Status::from_raw(status),
            message: if msg.is_empty() {
                "no error message".to_string()
            } else {
                msg
            },
        }
    }

    fn check(&self, status: RawStatus) -> Result<(), EngineError> {
        if status == 0 {
            Ok(())
        } else {
            Err(self.error(status))
        }
    }

    /// `tunables` as the engine reads them: NULL (empty: the defaults) or one value per
    /// tunable. Any other length is refused here, because the engine would read past it.
    fn tunables_ptr(&self, tunables: &[i32]) -> Result<*const i32, EngineError> {
        let n = self.d().n_tunables.max(0) as usize;
        if !tunables.is_empty() && tunables.len() != n {
            return Err(EngineError::host(
                Status::Invalid,
                format!(
                    "{} tunable values for engine {}, which has {n} tunables",
                    tunables.len(),
                    self.name()
                ),
            ));
        }
        Ok(slice_ptr(tunables))
    }

    /// VRAM the engine would need for this model and context length. `tunables` holds one
    /// value per [`EngineDesc::tunables`] entry, or nothing for the defaults.
    pub fn vram_bytes(
        &self,
        gguf: &Path,
        max_seq: usize,
        tunables: &[i32],
    ) -> Result<u64, EngineError> {
        self.vram_bytes_with(gguf, max_seq, tunables, None)
    }

    /// [`EngineDesc::vram_bytes`] with a placement: the VRAM needed besides
    /// `placement.vram_expert_bytes`.
    pub fn vram_bytes_with(
        &self,
        gguf: &Path,
        max_seq: usize,
        tunables: &[i32],
        placement: Option<&Placement>,
    ) -> Result<u64, EngineError> {
        let path = c_path(gguf)?;
        let max_seq = to_i32(max_seq, "max_seq")?;
        let tunables = self.tunables_ptr(tunables)?;
        let backing = placement.map(RawPlacementBacking::new).transpose()?;
        let mut out = 0u64;
        // SAFETY: `path` is NUL-terminated, `tunables` is NULL or holds one value per tunable
        // (`tunables_ptr`), the placement (if any) is backed by `backing` and `out` is a valid u64.
        let st = unsafe {
            (self.d().vram_bytes)(
                path.as_ptr(),
                max_seq,
                tunables,
                backing.as_ref().map_or(ptr::null(), |b| &raw const b.raw),
                &mut out,
            )
        };
        self.check(st)?;
        Ok(out)
    }

    /// Loads `gguf` and creates an engine with room for `max_seq` positions. `tunables` as in
    /// [`EngineDesc::vram_bytes`]. An engine type may limit how many instances live at once:
    /// `qwen35` allows one per process, so drop one before creating the next (`engine.h`).
    pub fn create(
        &self,
        gguf: &Path,
        max_seq: usize,
        tunables: &[i32],
    ) -> Result<NativeEngine, EngineError> {
        self.create_with(gguf, max_seq, tunables, None, None)
    }

    /// [`EngineDesc::create`] for engines with experts: `placement` says how much VRAM and RAM the
    /// experts get and where each starts, `io` reads what stays in the files. The engine keeps `io`
    /// (and the placement's backing arrays) alive until it is dropped. Do not give an `io` to two
    /// engines that live at the same time: they would take each other's completions.
    pub fn create_with(
        &self,
        gguf: &Path,
        max_seq: usize,
        tunables: &[i32],
        placement: Option<&Placement>,
        io: Option<Arc<dyn HostIo>>,
    ) -> Result<NativeEngine, EngineError> {
        let path = c_path(gguf)?;
        let max_seq = to_i32(max_seq, "max_seq")?;
        let tunables = self.tunables_ptr(tunables)?;
        let backing = placement.map(RawPlacementBacking::new).transpose()?;
        let io_ctx = io.map(IoCtxOwner::new);
        let raw_io = io_ctx.as_ref().map(|c| RawHostIo {
            ctx: c.as_ptr(),
            read_at: read_at_trampoline,
            submit: submit_trampoline,
            poll: poll_trampoline,
            cancel: cancel_trampoline,
        });
        let mut raw: *mut RawEngine = ptr::null_mut();
        let mut info = RawModelInfo::default();
        // SAFETY: arguments as in `vram_bytes_with`; the host io's ctx points at `io_ctx`, which
        // the engine keeps alive until it is destroyed; `raw` and `info` are valid out-parameters.
        let st = unsafe {
            (self.d().create)(
                path.as_ptr(),
                max_seq,
                tunables,
                backing.as_ref().map_or(ptr::null(), |b| &raw const b.raw),
                raw_io.as_ref().map_or(ptr::null(), |r| r as *const _),
                &mut raw,
                &mut info,
            )
        };
        self.check(st)?;
        if raw.is_null() {
            return Err(EngineError::host(
                Status::Invalid,
                "engine create returned no engine",
            ));
        }
        let info = ModelInfo {
            vocab: info.vocab.max(0) as usize,
            n_layers: info.n_layers.max(0) as usize,
            d_model: info.d_model.max(0) as usize,
            max_seq: info.max_seq.max(0) as usize,
            has_mtp: info.has_mtp != 0,
            max_cols: info.max_cols.max(0) as usize,
            n_snapshot_slots: info.n_snapshot_slots.max(0) as usize,
            vram_bytes: info.vram_bytes,
        };
        Ok(NativeEngine {
            desc: self.clone(),
            raw,
            info,
            _io: io_ctx,
            _placement: backing,
            _not_sync: PhantomData,
        })
    }
}

/// What the host io's `ctx` points at.
struct IoCtx {
    io: Arc<dyn HostIo>,
}

/// Owns the [`IoCtx`] an engine's host io points at. It holds the pointer `Box::leak` gave, not
/// the `Box`, so moving the owner (into [`NativeEngine`]) never invalidates the pointer the engine
/// keeps; it frees the context on drop, after the engine is destroyed.
struct IoCtxOwner(ptr::NonNull<IoCtx>);

impl IoCtxOwner {
    fn new(io: Arc<dyn HostIo>) -> Self {
        Self(ptr::NonNull::from(Box::leak(Box::new(IoCtx { io }))))
    }

    fn as_ptr(&self) -> *mut c_void {
        self.0.as_ptr().cast()
    }
}

impl Drop for IoCtxOwner {
    fn drop(&mut self) {
        // SAFETY: the pointer came from `Box::leak` in `new` and is freed exactly once, here.
        drop(unsafe { Box::from_raw(self.0.as_ptr()) });
    }
}

/// `torsion_host_io.read_at`. Never unwinds into the engine: a panic is a `TORSION_ERR_IO`.
unsafe extern "C" fn read_at_trampoline(
    ctx: *mut c_void,
    file: i32,
    offset: u64,
    len: u64,
    dst: *mut c_void,
) -> RawStatus {
    let run = || -> RawStatus {
        if ctx.is_null() || (dst.is_null() && len != 0) {
            return 1;
        }
        let Ok(len) = usize::try_from(len) else {
            return 1;
        };
        // `from_raw_parts_mut` needs the byte length to fit an isize.
        if len > isize::MAX as usize {
            return 1;
        }
        if len == 0 {
            return 0;
        }
        // SAFETY: `ctx` is the `IoCtx` the host passed to create, alive until the engine is
        // destroyed; `dst` holds `len` writable bytes by the `read_at` contract.
        let (ctx, dst) = unsafe {
            (
                &*ctx.cast::<IoCtx>(),
                std::slice::from_raw_parts_mut(dst.cast::<u8>(), len),
            )
        };
        read_status(&ctx.io.read_at(file, offset, dst))
    };
    catch_unwind(AssertUnwindSafe(run)).unwrap_or(4)
}

/// The `torsion_status` of a read.
fn read_status(r: &std::io::Result<()>) -> RawStatus {
    match r {
        Ok(()) => 0,
        Err(e) if e.kind() == std::io::ErrorKind::InvalidInput => 1,
        Err(_) => 4,
    }
}

/// `torsion_host_io.submit`. A panic is a refusal with `TORSION_ERR_IO`.
unsafe extern "C" fn submit_trampoline(
    ctx: *mut c_void,
    file: i32,
    offset: u64,
    len: u64,
    dst: *mut c_void,
    tag: u64,
) -> RawStatus {
    let run = || -> RawStatus {
        if ctx.is_null() || (dst.is_null() && len != 0) {
            return 1;
        }
        let (Ok(file), Ok(len)) = (usize::try_from(file), usize::try_from(len)) else {
            return 1;
        };
        // No object is larger than an isize.
        if len > isize::MAX as usize {
            return 1;
        }
        let request = Request {
            file,
            offset,
            len,
            dst: dst.cast(),
            tag,
        };
        // SAFETY: `ctx` as in `read_at_trampoline`; the engine leaves `dst` alone for as long as
        // `HostIo::submit` asks, by the `submit` contract in `engine.h`.
        read_status(&unsafe { (*ctx.cast::<IoCtx>()).io.submit(request) })
    };
    catch_unwind(AssertUnwindSafe(run)).unwrap_or(4)
}

/// `torsion_host_io.poll`. A panic is a `TORSION_ERR_IO`.
unsafe extern "C" fn poll_trampoline(
    ctx: *mut c_void,
    wait_ms: i32,
    done: *mut RawReadDone,
    cap: i32,
    n: *mut i32,
) -> RawStatus {
    if n.is_null() {
        return 1;
    }
    // SAFETY: `n` is a valid out-parameter by the `poll` contract.
    unsafe { *n = 0 };
    let run = || -> RawStatus {
        let (Ok(max), Ok(wait_ms)) = (usize::try_from(cap), u64::try_from(wait_ms)) else {
            return 1;
        };
        if ctx.is_null() || (done.is_null() && max != 0) {
            return 1;
        }
        let mut out = Vec::new();
        // SAFETY: `ctx` as in `read_at_trampoline`.
        let io = unsafe { &(*ctx.cast::<IoCtx>()).io };
        io.poll(&mut out, max, Duration::from_millis(wait_ms));
        assert!(out.len() <= max, "the host returned too many completions");
        for (i, c) in out.iter().enumerate() {
            let raw = RawReadDone {
                tag: c.tag,
                status: if c.result.is_ok() { 0 } else { 4 },
            };
            // SAFETY: `done` has room for `cap` entries by the `poll` contract, and `i < cap`.
            unsafe { done.add(i).write(raw) };
        }
        // SAFETY: as above. The length is at most `cap`.
        unsafe { *n = out.len() as i32 };
        0
    };
    catch_unwind(AssertUnwindSafe(run)).unwrap_or(4)
}

/// `torsion_host_io.cancel`. A panic aborts the process: the engine takes the return as the promise
/// that its buffers are no longer written to.
unsafe extern "C" fn cancel_trampoline(ctx: *mut c_void) {
    if ctx.is_null() {
        return;
    }
    // SAFETY: `ctx` as in `read_at_trampoline`.
    let io = unsafe { &(*ctx.cast::<IoCtx>()).io };
    if catch_unwind(AssertUnwindSafe(|| io.cancel())).is_err() {
        std::process::abort();
    }
}

/// A placement in C layout plus the arrays it points into.
struct RawPlacementBacking {
    raw: RawPlacement,
    _tier: Vec<u8>,
    _paths: Vec<CString>,
    _ptrs: Vec<*const c_char>,
}

impl RawPlacementBacking {
    fn new(p: &Placement) -> Result<Self, EngineError> {
        p.validate()
            .map_err(|m| EngineError::host(Status::Invalid, format!("placement: {m}")))?;
        let paths = p
            .files
            .iter()
            .map(|f| c_path(f))
            .collect::<Result<Vec<_>, _>>()?;
        let ptrs: Vec<*const c_char> = paths.iter().map(|c| c.as_ptr()).collect();
        let tier = p.expert_tier.clone();
        let raw = RawPlacement {
            vram_expert_bytes: p.vram_expert_bytes,
            ram_expert_bytes: p.ram_expert_bytes,
            ram_pageable_bytes: p.ram_pageable_bytes,
            expert_tier: if tier.is_empty() {
                ptr::null()
            } else {
                tier.as_ptr()
            },
            n_moe_layers: to_i32(p.n_moe_layers, "n_moe_layers")?,
            n_experts: to_i32(p.n_experts, "n_experts")?,
            files: if ptrs.is_empty() {
                ptr::null()
            } else {
                ptrs.as_ptr()
            },
            n_files: to_i32(ptrs.len(), "file count")?,
        };
        Ok(Self {
            raw,
            _tier: tier,
            _paths: paths,
            _ptrs: ptrs,
        })
    }
}

fn slice_ptr(s: &[i32]) -> *const i32 {
    if s.is_empty() {
        ptr::null()
    } else {
        s.as_ptr()
    }
}

fn to_i32(v: usize, what: &str) -> Result<i32, EngineError> {
    i32::try_from(v)
        .map_err(|_| EngineError::host(Status::Invalid, format!("{what} {v} does not fit in i32")))
}

fn c_path(p: &Path) -> Result<CString, EngineError> {
    let s = p.to_str().ok_or_else(|| {
        EngineError::host(
            Status::Invalid,
            format!("path {} is not valid UTF-8", p.display()),
        )
    })?;
    CString::new(s)
        .map_err(|_| EngineError::host(Status::Invalid, format!("path {s:?} contains a NUL byte")))
}

fn collect(
    f: unsafe extern "C" fn(*mut i32) -> *const RawDesc,
    last_error: LastErrorFn,
    lib: Option<&Arc<Library>>,
) -> Vec<EngineDesc> {
    let mut n = 0i32;
    // SAFETY: the export writes the descriptor count to `n` and returns that many descriptors.
    let first = unsafe { f(&mut n) };
    if first.is_null() {
        return Vec::new();
    }
    (0..n.max(0) as usize)
        .map(|i| EngineDesc {
            // SAFETY: `first` points at `n` consecutive descriptors.
            raw: unsafe { first.add(i) },
            last_error,
            _lib: lib.cloned(),
        })
        .collect()
}

/// The engines built into the static library (the CPU toy engine).
pub fn builtin_engines() -> Vec<EngineDesc> {
    collect(torsion_builtin_engines, torsion_last_error, None)
}

/// Engines of a loaded plugin. Each descriptor keeps the plugin library loaded.
pub(crate) fn plugin_engines(lib: &Arc<Library>) -> Vec<EngineDesc> {
    // SAFETY: both symbols have the C signatures declared in `engine.h`; the function
    // pointers are only used while a clone of `lib` is held (in the descriptor).
    let (engines, last_error) = unsafe {
        let engines = lib
            .get::<EnginesFn>(b"torsion_plugin_engines\0")
            .map(|s| *s);
        let last_error = lib
            .get::<LastErrorFn>(b"torsion_last_error\0")
            .map(|s| *s)
            .unwrap_or(no_last_error);
        (engines, last_error)
    };
    match engines {
        Ok(f) => collect(f, last_error, Some(lib)),
        Err(_) => Vec::new(),
    }
}

// ---------------------------------------------------------------------------------------------
// Engine instance

/// A live engine instance. `Send` (it can move to another thread) but not `Sync`.
pub struct NativeEngine {
    /// Keeps the plugin library loaded for as long as the engine lives.
    desc: EngineDesc,
    raw: *mut RawEngine,
    info: ModelInfo,
    /// What the engine's host io points at; dropped after `destroy`.
    _io: Option<IoCtxOwner>,
    /// The placement's arrays (the engine copies what it keeps during create; held anyway).
    _placement: Option<RawPlacementBacking>,
    _not_sync: PhantomData<Cell<()>>,
}

// SAFETY: an engine instance has no thread affinity (the ABI forbids thread-local state
// tied to creation); it is used from one thread at a time because it is not `Sync`.
unsafe impl Send for NativeEngine {}

impl Drop for NativeEngine {
    fn drop(&mut self) {
        // SAFETY: `raw` came from this descriptor's `create` and is destroyed exactly once.
        unsafe { (self.desc.d().destroy)(self.raw) };
    }
}

impl fmt::Debug for NativeEngine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NativeEngine")
            .field("engine", &self.desc.name())
            .field("info", &self.info)
            .finish()
    }
}

impl NativeEngine {
    fn slot(&self, slot: usize) -> Result<i32, EngineError> {
        to_i32(slot, "slot")
    }
}

impl Engine for NativeEngine {
    fn info(&self) -> &ModelInfo {
        &self.info
    }

    fn prefill(
        &mut self,
        tokens: &[i32],
        start: usize,
        snaps: &[Snap],
        want_logits: bool,
    ) -> Result<Prefill, EngineError> {
        let n = to_i32(tokens.len(), "token count")?;
        let start = to_i32(start, "start")?;
        let raw_snaps = snaps
            .iter()
            .map(|s| {
                Ok(RawSnap {
                    pos: to_i32(s.pos, "snapshot pos")?,
                    slot: to_i32(s.slot, "slot")?,
                })
            })
            .collect::<Result<Vec<_>, EngineError>>()?;
        let n_snaps = to_i32(raw_snaps.len(), "snapshot count")?;
        let mut first = 0i32;
        let mut logits = if want_logits {
            vec![0f32; self.info.vocab]
        } else {
            Vec::new()
        };
        let logits_ptr = if want_logits {
            logits.as_mut_ptr()
        } else {
            ptr::null_mut()
        };
        let snaps_ptr = if raw_snaps.is_empty() {
            ptr::null()
        } else {
            raw_snaps.as_ptr()
        };
        // SAFETY: `tokens` holds `n` ints, `raw_snaps` holds `n_snaps` entries, `first` is a
        // valid out-parameter and `logits` holds `vocab` floats when its pointer is non-NULL.
        let st = unsafe {
            (self.desc.d().prefill)(
                self.raw,
                tokens.as_ptr(),
                n,
                start,
                snaps_ptr,
                n_snaps,
                &mut first,
                logits_ptr,
            )
        };
        self.desc.check(st)?;
        Ok(Prefill {
            first,
            logits: want_logits.then_some(logits),
        })
    }

    fn forward(&mut self, tokens: &[i32], pos: usize) -> Result<Vec<i32>, EngineError> {
        let n = to_i32(tokens.len(), "column count")?;
        let pos = to_i32(pos, "pos")?;
        let mut out = vec![0i32; tokens.len()];
        // SAFETY: `tokens` and `out` both hold `n` ints.
        let st =
            unsafe { (self.desc.d().forward)(self.raw, tokens.as_ptr(), n, pos, out.as_mut_ptr()) };
        self.desc.check(st)?;
        Ok(out)
    }

    fn round(&mut self, r: &RoundIn) -> Result<RoundOut, EngineError> {
        let k = to_i32(r.k, "k")?;
        let k_mtp = to_i32(r.k_mtp, "k_mtp")?;
        if r.kind != RoundKind::Mtp && r.lookup.len() < r.k {
            return Err(EngineError::host(
                Status::Invalid,
                format!("lookup holds {} tokens but k is {}", r.lookup.len(), r.k),
            ));
        }
        let input = RawRoundIn {
            g: r.g,
            kind: r.kind.raw(),
            k,
            k_mtp,
            lookup: slice_ptr(&r.lookup),
        };
        let mut out = RawRoundOut {
            k: 0,
            gate_rejected: 0,
            target: [0; MAX_ROUND_COLS],
            draft: [0; MAX_ROUND_COLS],
            first_ms: 0.0,
            chain_ms: 0.0,
            verify_ms: 0.0,
        };
        // SAFETY: `input` and `out` are valid; `input.lookup` holds at least `k` ints.
        let st = unsafe { (self.desc.d().round)(self.raw, &input, &mut out) };
        self.desc.check(st)?;
        let k = usize::try_from(out.k)
            .ok()
            .filter(|k| *k < MAX_ROUND_COLS)
            .ok_or_else(|| {
                EngineError::host(Status::Invalid, format!("engine returned k = {}", out.k))
            })?;
        Ok(RoundOut {
            k,
            gate_rejected: out.gate_rejected != 0,
            target: out.target[..=k].to_vec(),
            draft: out.draft[..=k].to_vec(),
            first_ms: out.first_ms,
            chain_ms: out.chain_ms,
            verify_ms: out.verify_ms,
        })
    }

    fn commit(&mut self, n: usize) -> Result<(), EngineError> {
        let n = to_i32(n, "accepted count")?;
        // SAFETY: plain call on a live engine.
        let st = unsafe { (self.desc.d().commit)(self.raw, n) };
        self.desc.check(st)
    }

    fn snapshot(&mut self, slot: usize) -> Result<(), EngineError> {
        let slot = self.slot(slot)?;
        // SAFETY: plain call on a live engine.
        let st = unsafe { (self.desc.d().snapshot)(self.raw, slot) };
        self.desc.check(st)
    }

    fn restore(&mut self, slot: usize) -> Result<(), EngineError> {
        let slot = self.slot(slot)?;
        // SAFETY: plain call on a live engine.
        let st = unsafe { (self.desc.d().restore)(self.raw, slot) };
        self.desc.check(st)
    }

    fn drop_slot(&mut self, slot: usize) -> Result<(), EngineError> {
        let slot = self.slot(slot)?;
        // SAFETY: plain call on a live engine.
        let st = unsafe { (self.desc.d().drop_slot)(self.raw, slot) };
        self.desc.check(st)
    }

    fn profile(&mut self) -> Result<Vec<(f32, i32)>, EngineError> {
        let mut ms = [0f32; PROFILE_KINDS];
        let mut count = [0i32; PROFILE_KINDS];
        // SAFETY: both arrays hold `PROFILE_KINDS` entries.
        let st = unsafe {
            (self.desc.d().profile)(
                self.raw,
                ms.as_mut_ptr(),
                count.as_mut_ptr(),
                PROFILE_KINDS as i32,
            )
        };
        self.desc.check(st)?;
        Ok(ms.into_iter().zip(count).collect())
    }

    fn expert_stats(&mut self) -> Result<ExpertStats, EngineError> {
        let Some(f) = self.desc.d().expert_stats else {
            return Err(EngineError::host(
                Status::Unsupported,
                format!("engine {} has no expert statistics", self.desc.name()),
            ));
        };
        let mut raw = RawExpertStats {
            hits: [0; 3],
            bytes_in: [0; 3],
            stall_ms: 0.0,
            cpu_ms: 0.0,
            cpu_uses: 0,
            promoted: 0,
            lookahead_runs: 0,
            predicted: 0,
            predicted_used: 0,
            direct_reads: 0,
            file_waits: 0,
            file_wait_ms: 0.0,
            ram_pinned_bytes: 0,
            ram_pageable_bytes: 0,
            n_layers: 0,
            n_experts: 0,
            layer_hits: ptr::null_mut(),
            expert_uses: ptr::null_mut(),
        };
        // SAFETY: `raw` is valid; with no buffers the engine only reports the counts.
        let st = unsafe { f(self.raw, &mut raw) };
        self.desc.check(st)?;
        let n = usize::try_from(raw.n_layers).unwrap_or(0);
        let n_experts = usize::try_from(raw.n_experts).unwrap_or(0);
        let mut flat = vec![0u64; n * 3];
        let mut expert_uses = vec![0u64; n * n_experts];
        if n > 0 {
            raw.layer_hits = flat.as_mut_ptr();
            raw.expert_uses = expert_uses.as_mut_ptr();
            // SAFETY: `flat` holds `n_layers` x 3 counters and `expert_uses` `n_layers` x `n_experts`,
            // the capacities declared in `raw`.
            let st = unsafe { f(self.raw, &mut raw) };
            self.desc.check(st)?;
        }
        let have = usize::try_from(raw.n_layers).unwrap_or(0).min(n);
        Ok(ExpertStats {
            hits: raw.hits,
            bytes_in: raw.bytes_in,
            stall_ms: raw.stall_ms,
            cpu_ms: raw.cpu_ms,
            cpu_uses: raw.cpu_uses,
            promoted: raw.promoted,
            lookahead_runs: raw.lookahead_runs,
            predicted: raw.predicted,
            predicted_used: raw.predicted_used,
            direct_reads: raw.direct_reads,
            file_waits: raw.file_waits,
            file_wait_ms: raw.file_wait_ms,
            ram_pinned_bytes: raw.ram_pinned_bytes,
            ram_pageable_bytes: raw.ram_pageable_bytes,
            layer_hits: (0..have)
                .map(|l| [flat[l * 3], flat[l * 3 + 1], flat[l * 3 + 2]])
                .collect(),
            n_experts,
            expert_uses,
        })
    }

    fn set_tunables(&mut self, values: &[i32]) -> Result<(), EngineError> {
        let Some(f) = self.desc.d().set_tunables else {
            return Err(EngineError::host(
                Status::Unsupported,
                format!(
                    "engine {} takes tunables only when it is created",
                    self.desc.name()
                ),
            ));
        };
        let values = self.desc.tunables_ptr(values)?;
        // SAFETY: a live engine; `values` is NULL or holds one value per tunable (`tunables_ptr`).
        let st = unsafe { f(self.raw, values) };
        self.desc.check(st)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::{Completion, ShardIo};

    #[test]
    fn file_reads_line_tells_both_rates_of_the_predictor() {
        let mut st = ExpertStats {
            predicted: 60,
            predicted_used: 30,
            direct_reads: 10,
            file_waits: 12,
            file_wait_ms: 3.25,
            ..Default::default()
        };
        assert_eq!(
            st.file_reads(),
            "file reads: 40 experts needed, 75.0% of them predicted; 60 read ahead, 50.0% of them used; \
             waited for 12 experts, 3.2 ms"
        );
        st.predicted = 0;
        st.predicted_used = 0;
        assert!(st.file_reads().contains("0 read ahead, 0.0% of them used"));
    }

    /// What an engine must never do comes back as `TORSION_ERR_INVALID`, and nothing is accepted.
    #[test]
    fn the_queue_refuses_bad_arguments() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("m.bin");
        std::fs::write(&path, [7u8; 100]).unwrap();
        let ctx = IoCtxOwner::new(Arc::new(ShardIo::open(&[path]).unwrap()));
        let ctx = ctx.as_ptr();
        let mut buf = [0u8; 10];
        let dst: *mut c_void = buf.as_mut_ptr().cast();
        let mut done = [const { RawReadDone { tag: 0, status: 0 } }; 2];
        let done = done.as_mut_ptr();
        let mut n = 5;
        // SAFETY: `ctx` lives to the end of the test, `buf` and `done` have the sizes given, and
        // every accepted request is polled.
        unsafe {
            for (ctx, file, len, dst) in [
                (ptr::null_mut(), 0, 10, dst),
                (ctx, -1, 10, dst),
                (ctx, 1, 10, dst),
                (ctx, 0, 10, ptr::null_mut()),
                (ctx, 0, u64::MAX, dst),
            ] {
                assert_eq!(submit_trampoline(ctx, file, 0, len, dst, 1), 1);
            }
            assert_eq!(poll_trampoline(ctx, 60_000, done, 2, &mut n), 0);
            assert_eq!(n, 0);
            for (ctx, wait, done, cap) in [
                (ptr::null_mut(), 0, done, 2),
                (ctx, -1, done, 2),
                (ctx, 0, done, -1),
                (ctx, 0, ptr::null_mut(), 2),
            ] {
                n = 5;
                assert_eq!(poll_trampoline(ctx, wait, done, cap, &mut n), 1);
                assert_eq!(n, 0);
            }
            assert_eq!(poll_trampoline(ctx, 0, done, 2, ptr::null_mut()), 1);
            cancel_trampoline(ptr::null_mut());

            // More completions than room for them: the rest comes with the next poll.
            for tag in 0..3 {
                assert_eq!(submit_trampoline(ctx, 0, 95, 10, dst, tag), 0);
            }
            assert_eq!(poll_trampoline(ctx, 60_000, done, 2, &mut n), 0);
            assert_eq!((n, (*done).status), (2, 4), "past the end");
            assert_eq!(poll_trampoline(ctx, 60_000, done, 2, &mut n), 0);
            assert_eq!((n, (*done).tag), (1, 2));
        }
    }

    /// Whatever kind of error a queued read ends with, the engine sees a failed read. (Windows' "invalid
    /// parameter" from a drive has the kind of a bad argument.)
    #[test]
    fn a_failed_completion_is_an_io_error() {
        struct Fails;
        impl HostIo for Fails {
            fn read_at(&self, _: i32, _: u64, _: &mut [u8]) -> std::io::Result<()> {
                Ok(())
            }
            unsafe fn submit(&self, _: Request) -> std::io::Result<()> {
                Ok(())
            }
            fn poll(&self, out: &mut Vec<Completion>, _: usize, _: Duration) -> usize {
                let kinds = [
                    std::io::ErrorKind::InvalidInput,
                    std::io::ErrorKind::Interrupted,
                ];
                out.extend(kinds.map(|k| Completion {
                    tag: 0,
                    result: Err(k.into()),
                }));
                2
            }
            fn cancel(&self) {}
        }
        let ctx = IoCtxOwner::new(Arc::new(Fails));
        let mut done = [const { RawReadDone { tag: 0, status: 0 } }; 2];
        let mut n = 0;
        // SAFETY: `ctx` lives to the end of the test and `done` has room for 2.
        let st = unsafe { poll_trampoline(ctx.as_ptr(), 0, done.as_mut_ptr(), 2, &mut n) };
        assert_eq!((st, n), (0, 2));
        assert_eq!(done.map(|d| d.status), [4, 4]);
    }
}
